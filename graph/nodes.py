"""LangGraph nodes for the breakout trading workflow."""
import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from loguru import logger as gate_logger
from openai import APIConnectionError, APIStatusError, APITimeoutError

from config.settings import get_settings
from models.state import (
    CoinMonitorState,
    MarketData,
    OHLCV,
    BreakoutSignal,
    AIGatekeeperDecision,
    TradeDecision,
    create_initial_state,
    update_symbol_state,
    update_bulk_state,
)
from services.llm_service import (
    clamp_confidence,
    extract_json_object,
    format_llm_error,
    normalize_action,
)
from services.live_status_service import record_candidate, record_gatekeeper
from services.market_service import MarketService, get_market_service
from services.roi_levels import compute_roi_levels, validate_roi_levels
from services.strategy_service import StrategyService, create_strategy_service
from services.risk_guards import entry_time_allowed
from services.webhook_service import WebhookService, get_webhook_service

logger = logging.getLogger(__name__)

# Atomic slot reservation so concurrent per-coin evaluations cannot overshoot
# MAX_CONCURRENT_POSITIONS (e.g. open 6 when the cap is 5).
_PENDING_ENTRY_LOCK = asyncio.Lock()
_PENDING_ENTRIES = 0


def _impulse_limits(settings: Any, direction: str) -> tuple[float, float]:
    """Return (max_age_seconds, max_chase_atr) for the signal direction.

    SHORTs use the wider 0.60 ATR downtrend-continuation chase envelope. Both
    directions share the 90s candle-close freshness window.
    """
    freshness = float(getattr(settings, "entry_window_seconds", 90.0))
    if str(direction or "").strip().lower() == "short":
        return (
            max(freshness, float(getattr(settings, "short_impulse_window_seconds", 90.0))),
            float(getattr(settings, "short_max_entry_chase_atr_mult", 0.60)),
        )
    return (
        max(freshness, float(getattr(settings, "impulse_window_seconds", 90.0))),
        float(getattr(settings, "max_entry_chase_atr_mult", 0.25)),
    )


# --- Node: Fetch Market Data ---
async def fetch_market_data_node(state: CoinMonitorState) -> Command:
    """Fetch OHLCV and compute indicators for all symbols."""
    settings = get_settings()
    symbols = state["symbols"]
    
    logger.info(f"Fetching market data for {len(symbols)} symbols")
    
    market_service = await get_market_service()
    strategy_service = create_strategy_service(settings)
    
    # 5m closed-candle confirmation + 15m bias/clear-path context.
    trigger_data = await market_service.fetch_all_market_data(
        symbols=symbols,
        primary_tf=settings.primary_timeframe,
        confirm_tf=settings.confirmation_timeframe,
        limit=160,
    )
    # 1h regime context is fetched separately so the 15m setup/trigger candles
    # stay paired with a genuine higher-timeframe EMA/VWAP regime.
    regime_results = await asyncio.gather(
        *[
            market_service.fetch_ohlcv(symbol, settings.regime_timeframe, 160)
            for symbol in symbols
        ],
        return_exceptions=True,
    )
    regime_data = dict(zip(symbols, regime_results))

    market_data_dict = {}
    errors = {}
    
    def _closed_df(raw: list[list[float]]) -> pd.DataFrame:
        frame = market_service.ohlcv_to_dataframe(raw)
        if settings.use_closed_candles and len(frame) > 1:
            frame = frame.iloc[:-1]
        return frame

    for symbol in symbols:
        primary_ohlcv, confirmation_ohlcv = trigger_data.get(symbol, ([], []))
        regime_ohlcv = regime_data.get(symbol)
        if isinstance(regime_ohlcv, Exception):
            regime_ohlcv = []
        
        if not primary_ohlcv:
            errors[symbol] = "No OHLCV data returned"
            market_data_dict[symbol] = None
            continue
        
        # Convert to DataFrames and evaluate closed candles only.
        primary_df = _closed_df(primary_ohlcv)
        confirm_df = _closed_df(confirmation_ohlcv)
        regime_df = _closed_df(regime_ohlcv or [])
        
        if primary_df.empty:
            errors[symbol] = "Empty primary timeframe data"
            market_data_dict[symbol] = None
            continue
        
        indicators = market_service.calculate_indicators(
            primary_df, 
            atr_period=settings.atr_period,
            lookback=settings.breakout_lookback,
        )
        
        if not indicators:
            errors[symbol] = "Insufficient data for indicators"
            market_data_dict[symbol] = None
            continue
        
        # 5m EMA/BOS context from the primary closed candles; 15m setup and 1h
        # regime for the bidirectional mtf_regime_momentum_15m brain.
        bias_5m = strategy_service.evaluate_timeframe_bias(primary_df)
        bias_15m = strategy_service.evaluate_timeframe_bias(confirm_df)
        bias_1h = strategy_service.evaluate_timeframe_bias(regime_df)
        indicators_15m = (
            market_service.calculate_indicators(
                confirm_df,
                atr_period=settings.atr_period,
                lookback=settings.breakout_lookback,
            )
            if not confirm_df.empty
            else {}
        )
        indicators_1h = (
            market_service.calculate_indicators(
                regime_df,
                atr_period=settings.atr_period,
                lookback=settings.breakout_lookback,
            )
            if not regime_df.empty
            else {}
        )
        vwap_15m = strategy_service.calculate_vwap(confirm_df)
        vwap_1h = strategy_service.calculate_vwap(regime_df)
        close_15m = float(confirm_df["close"].iloc[-1]) if not confirm_df.empty else 0.0
        close_1h = float(regime_df["close"].iloc[-1]) if not regime_df.empty else 0.0
        close_ts_15m = (
            int(confirm_df.index[-1].timestamp() * 1000) + 900_000
            if not confirm_df.empty
            else 0
        )
        volume_avg_15m = float(indicators_15m.get("volume_avg_20", 0.0) or 0.0)
        volume_ratio_15m = (
            float(confirm_df["volume"].iloc[-1]) / volume_avg_15m
            if volume_avg_15m > 0 and not confirm_df.empty
            else 0.0
        )
        volume_avg_1h = float(indicators_1h.get("volume_avg_20", 0.0) or 0.0)
        volume_ratio_1h = (
            float(regime_df["volume"].iloc[-1]) / volume_avg_1h
            if volume_avg_1h > 0 and not regime_df.empty
            else 0.0
        )
        # A break that has not yet rotated the EMA pair is a CHOCH candidate.
        choch_15m = (
            str(bias_15m.get("bos", "none"))
            if str(bias_15m.get("trend", "neutral")) == "neutral"
            and str(bias_15m.get("bos", "none")) != "none"
            else "none"
        )

        # Build MarketData object. Indicators/breakout structure use the
        # just-closed 5m candle above, but current_price stays live (the forming
        # 5m candle's latest close) so the entry gate can reject a chase/bounce.
        closed_close = float(primary_df["close"].iloc[-1])
        current_price = closed_close
        if primary_ohlcv:
            try:
                live_px = float(primary_ohlcv[-1][4])
                if live_px > 0:
                    current_price = live_px
            except (IndexError, TypeError, ValueError):
                pass
        
        ohlcv_list = [
            OHLCV(
                timestamp=int(row.name.timestamp() * 1000),
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
            )
            for _, row in primary_df.tail(120).iterrows()
        ]
        
        market_data_dict[symbol] = MarketData(
            symbol=symbol,
            timeframe=settings.primary_timeframe,
            ohlcv=ohlcv_list,
            current_price=float(current_price),
            closed_candle_close=float(closed_close),
            bias_5m_trend=str(bias_5m.get("trend", "neutral")),
            bias_15m_trend=str(bias_15m.get("trend", "neutral")),
            bias_1h_trend=str(bias_1h.get("trend", "neutral")),
            bias_5m_bos=str(bias_5m.get("bos", "none")),
            bias_15m_bos=str(bias_15m.get("bos", "none")),
            bias_1h_bos=str(bias_1h.get("bos", "none")),
            bias_15m_choch=choch_15m,
            bias_5m_swing_high=float(bias_5m.get("swing_high", 0.0) or 0.0),
            bias_5m_swing_low=float(bias_5m.get("swing_low", 0.0) or 0.0),
            bias_15m_swing_high=float(bias_15m.get("swing_high", 0.0) or 0.0),
            bias_15m_swing_low=float(bias_15m.get("swing_low", 0.0) or 0.0),
            bias_1h_swing_high=float(bias_1h.get("swing_high", 0.0) or 0.0),
            bias_1h_swing_low=float(bias_1h.get("swing_low", 0.0) or 0.0),
            closed_candle_close_15m=close_15m,
            closed_candle_close_ts_15m=close_ts_15m,
            ema_20_15m=float(indicators_15m.get("ema_20", 0.0) or 0.0),
            ema_50_15m=float(indicators_15m.get("ema_50", 0.0) or 0.0),
            vwap_15m=vwap_15m,
            adx_15m=float(indicators_15m.get("adx", 0.0) or 0.0),
            volume_ratio_15m=volume_ratio_15m,
            closed_candle_close_1h=close_1h,
            ema_20_1h=float(indicators_1h.get("ema_20", 0.0) or 0.0),
            ema_50_1h=float(indicators_1h.get("ema_50", 0.0) or 0.0),
            vwap_1h=vwap_1h,
            adx_1h=float(indicators_1h.get("adx", 0.0) or 0.0),
            volume_ratio_1h=volume_ratio_1h,
            **indicators,
        )
        
        # Log structure evaluation
        structure = strategy_service.evaluate_market_structure(market_data_dict[symbol])
        logger.debug(f"{symbol}: trend={structure['trend']}, momentum={structure['momentum']}, ADX={market_data_dict[symbol].adx:.1f}")
    
    logger.info(f"Market data fetched: {len([v for v in market_data_dict.values() if v])} successful, {len(errors)} errors")
    
    return update_bulk_state(
        state,
        market_data=market_data_dict,
        errors=errors,
    )


# --- Node: Evaluate Breakout ---
async def evaluate_breakout_node(state: CoinMonitorState) -> Command:
    """Run deterministic breakout detection on market data."""
    settings = get_settings()
    symbols = state["symbols"]
    market_data_dict = state["market_data"]
    
    strategy_service = create_strategy_service(settings)

    # Session guard: no new automated entries during the 19:00-23:30 UTC
    # late-NY chop window or within +/-5 minutes of an 8h funding stamp.
    session_ok, session_reason = entry_time_allowed(
        datetime.now(timezone.utc),
        blocked_hours=getattr(settings, "blocked_hours_utc", "19:00-23:30"),
        funding_hours=getattr(settings, "funding_hours_utc", "0,8,16"),
        funding_minutes=int(getattr(settings, "funding_guard_minutes", 5) or 0),
        trading_hours_enabled=bool(getattr(settings, "trading_hours_enabled", True)),
        funding_guard_enabled=bool(getattr(settings, "funding_guard_enabled", True)),
    )

    breakout_signals = {}
    errors = dict(state.get("errors", {}))
    
    for symbol in symbols:
        market_data = market_data_dict.get(symbol)
        status_reason = "no_market_data"
        status_direction = ""
        if not market_data:
            record_candidate(
                symbol=symbol,
                exchange=state.get("exchange", ""),
                stage="evaluate",
                reason=status_reason,
            )
            breakout_signals[symbol] = None
            continue
        
        # --- Step 1: bidirectional 15m regime + 1h alignment momentum ---
        diagnostics: dict[str, Any] = {}
        signal = strategy_service.detect_mtf_regime_momentum(
            market_data,
            diagnostics=diagnostics,
            min_adx=float(getattr(settings, "min_adx_15m", 22.0)),
            min_volume_ratio=float(getattr(settings, "min_regime_volume_ratio", 1.6)),
        )
        # Legacy Donchian/MACD paths are intentionally disabled unless an
        # operator explicitly rolls back the strategy name in .env.
        if not signal and str(getattr(settings, "strategy_name", "")).strip() == "breakout_langgraph_5m":
            signal = strategy_service.detect_breakout(market_data, diagnostics=diagnostics)
            if not signal and getattr(settings, "enable_short_continuation", False):
                signal = strategy_service.detect_short_continuation(market_data, diagnostics=diagnostics)

        if not signal:
            # Combine reasons for transparent logging
            skip_reason = diagnostics.get("reason", "no_breakout")
            status_reason = skip_reason
            gate_logger.bind(symbol=symbol, reason=skip_reason).debug(
                "entry skip | {sym} reason={reason} vol={vol:.2f}x",
                sym=symbol, reason=skip_reason, vol=diagnostics.get("volume_ratio", 0.0),
            )
        else:
            status_direction = signal.direction
        
        # Same-side SL circuit breaker: after two SL hits in the same
        # direction inside 2h, block that direction for 2h and require fresh
        # 15m BOS/CHOCH before the opposite direction is allowed.
        if signal and bool(getattr(settings, "circuit_breaker_enabled", True)):
            try:
                from services.regime_circuit_breaker import get_regime_circuit_breaker

                breaker = get_regime_circuit_breaker(settings)
                allowed, cb_reason = breaker.check(
                    signal.direction,
                    bos_15m=market_data.bias_15m_bos,
                    choch_15m=getattr(market_data, "bias_15m_choch", "none"),
                )
                if not allowed:
                    status_reason = cb_reason
                    gate_logger.bind(symbol=symbol, reason=cb_reason).warning(
                        "entry skip | {sym} reason={reason} circuit_breaker",
                        sym=symbol,
                        reason=cb_reason,
                    )
                    signal = None
            except Exception as cb_err:
                logger.debug(f"Circuit breaker check skipped for {symbol}: {cb_err}")

        # Session/funding guard runs before any LLM call or execution.
        if signal and not session_ok:
            status_reason = session_reason
            gate_logger.bind(symbol=symbol, reason=session_reason).info(
                "entry skip | {sym} reason={reason} session_guard",
                sym=symbol,
                reason=session_reason,
            )
            signal = None

        # Hard eligibility gate: >$500M market cap, spread <= 0.04%, blocklist.
        if signal:
            ticker = (
                str(market_data.symbol or "")
                .replace("/USDT:USDT", "USDT")
                .replace("/", "")
                .upper()
            )
            blocked = {
                s.strip().upper()
                for s in str(getattr(settings, "blocked_symbols", "") or "").split(",")
                if s.strip()
            }
            market_cap = float(state.get("market_cap_usd") or 0.0)
            spread_pct: float | None = None
            try:
                ms = await get_market_service()
                spread_pct = await ms.fetch_spread_pct(market_data.symbol)
            except Exception as spread_err:
                logger.debug(f"Spread check skipped for {ticker}: {spread_err}")
            block_reason = ""
            if ticker in blocked:
                block_reason = "symbol_blocked"
            elif market_cap <= float(getattr(settings, "min_market_cap_usd", 500_000_000.0)):
                block_reason = "market_cap_below_500m"
            elif spread_pct is not None and spread_pct > float(getattr(settings, "max_spread_pct", 0.0004)):
                block_reason = "bid_ask_spread_above_0.04pct"
            if block_reason:
                status_reason = block_reason
                gate_logger.bind(symbol=symbol, reason=block_reason).warning(
                    "entry skip | {sym} reason={reason} market_cap={mc:.0f} spread={spread}",
                    sym=ticker,
                    reason=block_reason,
                    mc=market_cap,
                    spread=spread_pct,
                )
                signal = None
            else:
                signal.market_cap_usd = market_cap
                signal.spread_pct = float(spread_pct or 0.0)

        if signal:
            # Confirm on higher timeframe
            signal = strategy_service.confirm_breakout(signal, market_data)

            # Deterministic ROI brackets: 6.5% ROI SL (7.5% hard cap), 9% ROI TP1 and
            # 15% ROI TP2 at 5x isolated leverage (1.60% / 1.80% / 3.00% price).
            if getattr(settings, "use_roi_sl_tp", True):
                try:
                    levels = compute_roi_levels(
                        signal.entry_price,
                        signal.direction,
                        getattr(settings, "target_leverage", settings.default_leverage),
                        sl_roi_pct=getattr(settings, "sl_roi_pct", 0.065),
                        tp1_roi_pct=getattr(settings, "tp1_roi_pct", 0.09),
                        tp2_roi_pct=getattr(settings, "tp2_roi_pct", 0.15),
                    )
                    signal.stop_loss = levels.sl
                    signal.take_profit = levels.tp1
                    signal.take_profit_1 = levels.tp1
                    signal.take_profit_2 = levels.tp2
                    signal.take_profit_3 = levels.tp2
                    signal.breakeven_price = signal.entry_price
                    w1 = float(getattr(settings, "tp1_close_pct", 0.50) or 0.0)
                    w2 = float(getattr(settings, "tp2_close_pct", 0.50) or 0.0)
                    blended = (
                        (levels.tp1_price_pct * w1 + levels.tp2_price_pct * w2)
                        / (levels.sl_price_pct * (w1 + w2))
                        if levels.sl_price_pct > 0 and (w1 + w2) > 0
                        else 0.0
                    )
                    signal.risk_reward = blended
                except Exception as roi_exc:
                    status_reason = "roi_level_error"
                    gate_logger.bind(symbol=symbol, reason="roi_level_error").warning(
                        "roi level computation failed | {sym} error={err}", sym=symbol, err=roi_exc
                    )
                    signal = None
            if signal is None:
                record_candidate(
                    symbol=symbol,
                    exchange=state.get("exchange", ""),
                    stage="evaluate",
                    direction=status_direction,
                    reason=status_reason or "roi_level_error",
                )
                breakout_signals[symbol] = None
                continue

            if not signal.confirmed:
                status_reason = "not_confirmed"
                record_candidate(
                    symbol=symbol,
                    exchange=state.get("exchange", ""),
                    stage="evaluate",
                    direction=status_direction,
                    reason=status_reason,
                )
                breakout_signals[symbol] = None
                continue

            # Clear-path gate: no opposing 15m swing between entry and TP1.
            path_ok, path_reason = strategy_service.clear_path_to_tp1(
                direction=signal.direction,
                entry_price=signal.entry_price,
                tp1_price=signal.take_profit_1,
                resistance_15m=market_data.bias_15m_swing_high,
                support_15m=market_data.bias_15m_swing_low,
            )
            if not path_ok:
                status_reason = path_reason
                gate_logger.bind(symbol=symbol, reason=path_reason).info(
                    "entry skip | {sym} reason={reason} entry={entry:.8g} tp1={tp1:.8g}",
                    sym=symbol,
                    reason=path_reason,
                    entry=signal.entry_price,
                    tp1=signal.take_profit_1,
                )
                breakout_signals[symbol] = None
                continue

            # Drop stale/chased signals before the AI gatekeeper so we never
            # spend an LLM call on an entry that cannot be executed.
            _max_age_s, _chase_atr = _impulse_limits(settings, signal.direction)
            gate_ok, gate_reason, gate_details = evaluate_5m_impulse_gate(
                signal,
                market_data,
                max_age_s=_max_age_s,
                chase_atr_mult=_chase_atr,
            )
            if not gate_ok:
                status_reason = gate_reason
                gate_logger.bind(symbol=symbol, reason=gate_reason).info(
                    "entry skip | {sym} reason={reason} age={age:.1f}s chase_atr={ca:.2f}",
                    sym=symbol,
                    reason=gate_reason,
                    age=gate_details.get("age_s", -1.0),
                    ca=gate_details.get("chase_atr", 0.0),
                )
                breakout_signals[symbol] = None
                continue

            gate_logger.bind(symbol=symbol, reason="pass").info(
                "entry pass | {sym} {dir} vol={vol:.2f}x rr={rr:.2f} confirmed={conf}",
                sym=symbol, dir=signal.direction.upper(),
                vol=signal.volume_ratio, rr=signal.risk_reward, conf=signal.confirmed,
            )
            status_reason = "passed_to_ai"
            logger.info(
                f"Breakout detected: {symbol} {signal.direction.upper()} "
                f"entry={signal.entry_price:.4f} SL={signal.stop_loss:.4f} "
                f"TP={signal.take_profit:.4f} RR={signal.risk_reward:.2f} "
                f"confirmed={signal.confirmed} vol_ratio={signal.volume_ratio:.2f}"
            )
        else:
            reason = diagnostics.get("reason", "no_breakout")
            status_reason = reason
            gate_logger.bind(symbol=symbol, reason=reason).debug(
                "entry skip | {sym} reason={reason} vol={vol:.2f}x",
                sym=symbol, reason=reason, vol=diagnostics.get("volume_ratio", 0.0),
            )
        
        record_candidate(
            symbol=symbol,
            exchange=state.get("exchange", ""),
            stage="evaluate",
            direction=status_direction,
            reason=status_reason,
        )
        breakout_signals[symbol] = signal
    
    return update_bulk_state(
        state,
        breakout_signals=breakout_signals,
        errors=errors,
    )


# --- Node: AI Gatekeeper ---
async def ai_gatekeeper_node(state: CoinMonitorState) -> Command:
    """AI Gatekeeper: filter fakeouts via the official DeepSeek API."""
    settings = get_settings()
    symbols = state["symbols"]
    market_data_dict = state["market_data"]
    breakout_signals = state["breakout_signals"]
    
    # Only invoke AI for confirmed breakouts
    candidates = {
        sym: sig for sym, sig in breakout_signals.items() 
        if sig and sig.confirmed
    }
    
    if not candidates:
        logger.debug("No confirmed breakouts for AI gatekeeper")
        return update_bulk_state(state, ai_decisions={})
    
    logger.info(f"AI Gatekeeper evaluating {len(candidates)} confirmed breakouts")
    
    # Official DeepSeek API (OpenAI-compatible). No 9Router hop: the node
    # talks directly to DEEPSEEK_API_BASE with DEEPSEEK_API_KEY/MODEL.
    llm = ChatOpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_api_base,
        model=settings.deepseek_model,
        temperature=0.0,
        max_tokens=500,
        timeout=settings.deepseek_timeout,
        max_retries=0,
    )
    
    ai_decisions = {}
    gate = asyncio.Semaphore(settings.ai_gatekeeper_max_concurrency)
    strategy = StrategyService()

    async def _evaluate(symbol: str, signal: Any) -> tuple[str, AIGatekeeperDecision | None]:
        market_data = market_data_dict.get(symbol)
        if not market_data:
            return symbol, None
        record_candidate(
            symbol=symbol,
            exchange=state.get("exchange", ""),
            stage="ai",
            direction=signal.direction,
            reason="pending_deepseek_gatekeeper",
            action="pending",
        )
        
        # Build prompt for AI gatekeeper
        structure = strategy.evaluate_market_structure(market_data)
        
        prompt = f"""You are a disciplined 15-minute perpetual regime-momentum gatekeeper. The strategy is mtf_regime_momentum_15m: BIDIRECTIONAL, regime-aligned, never counter-trend.

SYMBOL: {symbol}
DIRECTION: {signal.direction.upper()}
SETUP: {getattr(signal, "setup_type", "mtf_regime_momentum")}
ENTRY: {signal.entry_price:.6f}
BOS/CHOCH LEVEL: {signal.breakout_price:.6f}
BREAKOUT STRENGTH: {signal.breakout_strength:.2f} ATR
VOLUME RATIO (15m): {signal.volume_ratio:.2f}x avg (require >= 1.60x)
ATR: {signal.atr:.6f} ({signal.atr_pct:.2f}%)
STOP LOSS: {signal.stop_loss:.6f}
TAKE PROFIT: {signal.take_profit:.6f}
RISK:REWARD: {signal.risk_reward:.2f} (require >= 1.60)

REGIME (must agree on BOTH 15m and 1h):
- 15m trend: {market_data.bias_15m_trend} | close={market_data.closed_candle_close_15m:.6g} EMA20={market_data.ema_20_15m:.6g} EMA50={market_data.ema_50_15m:.6g} VWAP={market_data.vwap_15m:.6g} ADX={market_data.adx_15m:.1f}
- 1h trend: {market_data.bias_1h_trend} | close={market_data.closed_candle_close_1h:.6g} EMA20={market_data.ema_20_1h:.6g} EMA50={market_data.ema_50_1h:.6g} VWAP={market_data.vwap_1h:.6g} ADX={market_data.adx_1h:.1f}
- 5m bias: {market_data.bias_5m_trend} (BOS: {market_data.bias_5m_bos})
- 15m BOS: {market_data.bias_15m_bos} | 15m CHOCH: {market_data.bias_15m_choch} | 1h BOS: {market_data.bias_1h_bos}
- ADX(14) 15m: {market_data.adx_15m:.1f} (require >= 22)

HARD REJECTION RULES:
1. For LONG, 15m AND 1h must both satisfy close > EMA20 > EMA50 and close > VWAP. For SHORT, the exact mirror (close < EMA20 < EMA50 and close < VWAP).
2. Reject ANY counter-trend entry, including a SHORT while either 15m or 1h is bullish.
3. Reject if R:R < 1.60.
4. Reject if 15m ADX < 22, volume < 1.60x, or no fresh 15m BOS/CHOCH in the trade direction.
5. Reject obvious exhaustion (RSI > 80 long / < 20 short) or illiquid wick traps.

Approve only a clean bidirectional regime continuation with immediate TP1 9% ROI / TP2 15% ROI room.

RESPOND WITH EXACT JSON (no markdown, no prose):
{{"action": "APPROVE" | "REJECT", "confidence": 0.0-1.0, "reasoning": "brief", "risk_factors": ["factor1", "factor2"]}}"""

        def _fallback(reason: str, risk_factor: str, confidence: float = 0.50) -> AIGatekeeperDecision:
            return AIGatekeeperDecision(
                symbol=symbol,
                action="approve",
                confidence=confidence,
                reasoning=reason,
                risk_factors=[risk_factor],
                market_context=(
                    f"trend={structure['trend']}, momentum={structure['momentum']}, "
                    f"ADX={market_data.adx:.1f}, 1h={market_data.bias_1h_trend}"
                ),
            )

        try:
            response = await llm.ainvoke(prompt)
            raw_content = response.content
            if isinstance(raw_content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in raw_content
                )
            else:
                content = str(raw_content or "")
            content = content.strip()

            # DeepSeek may echo markdown fences or a short preamble; extract the
            # JSON object so a chatty response does not block a valid 5m scalp.
            decision_data = extract_json_object(content)
            if decision_data is None:
                # Deterministic breakout + volume + RR gates already passed.
                # Fall back to approval rather than silently rejecting.
                logger.warning(
                    f"AI Gatekeeper non-JSON response for {symbol}: {content[:200]!r}"
                )
                decision_data = {
                    "action": "APPROVE",
                    "confidence": 0.55,
                    "reasoning": "deterministic gates passed; LLM response unparseable fallback",
                    "risk_factors": ["llm_parse_fallback"],
                }

            raw_risk = decision_data.get("risk_factors") or []
            if isinstance(raw_risk, str):
                risk_factors = [raw_risk]
            elif isinstance(raw_risk, list):
                risk_factors = [str(item) for item in raw_risk]
            else:
                risk_factors = [str(raw_risk)]

            decision = AIGatekeeperDecision(
                symbol=symbol,
                action=normalize_action(decision_data.get("action")),
                confidence=clamp_confidence(decision_data.get("confidence", 0.0)),
                reasoning=str(decision_data.get("reasoning", "") or ""),
                risk_factors=risk_factors,
                market_context=f"trend={structure['trend']}, momentum={structure['momentum']}, ADX={market_data.adx:.1f}",
            )

            # Permissive on clear technical breakouts: a "defer" with
            # confidence >= 0.65 is treated as an approve so valid setups are
            # not stalled by a conservative LLM.
            if decision.action == "defer" and decision.confidence >= 0.65:
                decision.action = "approve"
                decision.reasoning = f"auto-approve (defer conf={decision.confidence:.2f}): {decision.reasoning}"

            logger.info(
                f"AI Gatekeeper {symbol}: {decision.action.upper()} "
                f"(confidence={decision.confidence:.2f}) - {decision.reasoning}"
            )
            record_candidate(
                symbol=symbol,
                exchange=state.get("exchange", ""),
                stage="ai",
                direction=signal.direction,
                reason=decision.reasoning,
                action=decision.action,
                confidence=decision.confidence,
            )
            record_gatekeeper(
                status="ok",
                symbol=symbol,
                action=decision.action,
                confidence=decision.confidence,
                detail=decision.reasoning,
            )
            return symbol, decision

        except APITimeoutError as exc:
            detail = format_llm_error(exc)
            logger.error(
                f"AI Gatekeeper DeepSeek timeout for {symbol} "
                f"after {settings.deepseek_timeout:.0f}s: {detail}"
            )
            record_gatekeeper(
                status="timeout",
                symbol=symbol,
                detail=detail,
            )
            record_candidate(
                symbol=symbol,
                exchange=state.get("exchange", ""),
                stage="ai",
                direction=signal.direction,
                reason="deepseek_timeout_fallback_approve",
                action="approve",
                confidence=0.50,
            )
            return symbol, _fallback(
                f"AI unavailable fallback (DeepSeek timeout after {settings.deepseek_timeout:.0f}s); "
                "deterministic gates passed",
                "deepseek_timeout_fallback",
            )

        except APIStatusError as exc:
            # Transient 5xx / 429 / auth errors: log the exact status and body
            # instead of letting an unhandled LLM call freeze the tick loop.
            status = getattr(exc, "status_code", "unknown")
            detail = format_llm_error(exc)
            logger.error(
                f"AI Gatekeeper DeepSeek HTTP {status} for {symbol}: {detail}"
            )
            record_gatekeeper(
                status=f"http_{status}",
                symbol=symbol,
                detail=detail,
            )
            record_candidate(
                symbol=symbol,
                exchange=state.get("exchange", ""),
                stage="ai",
                direction=signal.direction,
                reason=f"deepseek_http_{status}_fallback_approve",
                action="approve",
                confidence=0.50,
            )
            return symbol, _fallback(
                f"AI unavailable fallback (DeepSeek HTTP {status}); deterministic gates passed",
                "deepseek_http_fallback",
            )

        except APIConnectionError as exc:
            detail = format_llm_error(exc)
            logger.error(
                f"AI Gatekeeper DeepSeek connection error for {symbol}: {detail}"
            )
            record_gatekeeper(
                status="connection_error",
                symbol=symbol,
                detail=detail,
            )
            record_candidate(
                symbol=symbol,
                exchange=state.get("exchange", ""),
                stage="ai",
                direction=signal.direction,
                reason="deepseek_connection_fallback_approve",
                action="approve",
                confidence=0.50,
            )
            return symbol, _fallback(
                "AI unavailable fallback (DeepSeek connection error); deterministic gates passed",
                "deepseek_connection_fallback",
            )

        except Exception as exc:
            # Do not let an LLM/network outage block a valid deterministic scalp.
            detail = format_llm_error(exc)
            logger.warning(
                f"AI Gatekeeper DeepSeek error for {symbol}: {detail}; "
                "falling back to deterministic approval"
            )
            record_gatekeeper(
                status="error",
                symbol=symbol,
                detail=detail,
            )
            record_candidate(
                symbol=symbol,
                exchange=state.get("exchange", ""),
                stage="ai",
                direction=signal.direction,
                reason="ai_fallback_approve",
                action="approve",
                confidence=0.50,
            )
            return symbol, _fallback(
                f"AI unavailable fallback (deterministic gates passed): {exc}",
                "ai_fallback_approve",
            )

    async def _bounded(symbol: str, signal: Any) -> tuple[str, AIGatekeeperDecision | None]:
        async with gate:
            return await _evaluate(symbol, signal)

    results = await asyncio.gather(
        *[_bounded(sym, sig) for sym, sig in candidates.items()],
        return_exceptions=True,
    )
    for item in results:
        if isinstance(item, Exception):
            logger.error(f"AI Gatekeeper task error: {item}")
            continue
        sym, decision = item
        ai_decisions[sym] = decision

    # Add None for non-candidates
    for symbol in symbols:
        if symbol not in ai_decisions:
            ai_decisions[symbol] = None
    
    return update_bulk_state(state, ai_decisions=ai_decisions)


# --- Node: Execute Trade ---
def evaluate_5m_impulse_gate(
    signal: BreakoutSignal,
    market_data: MarketData | None,
    *,
    now_ts: float | None = None,
    max_age_s: float = 30.0,
    chase_atr_mult: float = 0.25,
) -> tuple[bool, str, dict[str, float]]:
    """Enforce the closed-5m-candle + immediate next-bar impulse window.

    Returns ``(ok, reason, details)``. A signal is rejected when the just-closed
    5m candle close timestamp is missing, older than ``max_age_s`` (or in the
    future), or when live price has chased more than ``chase_atr_mult * ATR(5m)``
    away from that candle's close.
    """
    now = float(now_ts if now_ts is not None else time.time())
    close_ts_ms = int(getattr(signal, "breakout_candle_close_ts", 0) or 0)
    close_px = float(getattr(signal, "breakout_candle_close", 0.0) or 0.0)
    atr = float(getattr(signal, "atr", 0.0) or 0.0)
    entry_px = float(getattr(signal, "entry_price", 0.0) or 0.0)
    if close_px <= 0:
        close_px = entry_px
    details: dict[str, float] = {
        "close_ts_ms": float(close_ts_ms),
        "close_px": close_px,
        "atr": atr,
    }
    if close_ts_ms <= 0:
        return False, "late_5m_window_elapsed", {**details, "age_s": -1.0}
    age_s = now - (close_ts_ms / 1000.0)
    details["age_s"] = age_s
    if age_s < -5.0 or age_s > max_age_s:
        return False, "late_5m_window_elapsed", details
    live_px = float(getattr(market_data, "current_price", entry_px) or entry_px)
    chase = abs(live_px - close_px)
    details["chase"] = chase
    details["chase_atr"] = (chase / atr) if atr > 0 else 0.0
    if atr > 0 and chase > chase_atr_mult * atr:
        return False, "overextended_entry", details
    return True, "ok", details


# Backward-compatible alias for callers/tests written before the 1m trigger.
evaluate_1m_impulse_gate = evaluate_5m_impulse_gate


async def execute_trade_node(state: CoinMonitorState) -> Command:
    """Create trade decisions and send to webhook for approved signals."""
    settings = get_settings()
    symbols = state["symbols"]
    market_data_dict = state["market_data"]
    breakout_signals = state["breakout_signals"]
    ai_decisions = state["ai_decisions"]
    
    webhook_service = await get_webhook_service()
    
    trade_decisions = {}
    execution_results = {}
    errors = dict(state.get("errors", {}))
    active_positions = state.get("active_positions", 0)
    # Per-coin threads each carry their own counter, so reconcile against the
    # live in-process monitor. The monitor is authoritative: stale persisted
    # counters must never keep slots frozen after a position closes.
    try:
        from services.position_monitor_service import get_position_monitor
        active_positions = len(get_position_monitor().active_positions)
    except Exception:
        pass
    last_dispatch_ts = dict(state.get("last_webhook_dispatch_ts", {}))
    last_direction = dict(state.get("last_breakout_direction", {}))
    thread_id = state.get("thread_id", "")
    exchange_name = state.get("exchange", settings.exchange_id)
    now_ts = time.time()

    # Execution backstop for the UTC chop / funding guard (the evaluate node
    # already drops signals, but a persisted checkpoint could replay one).
    session_ok, session_reason = entry_time_allowed(
        datetime.now(timezone.utc),
        blocked_hours=getattr(settings, "blocked_hours_utc", "19:00-23:30"),
        funding_hours=getattr(settings, "funding_hours_utc", "0,8,16"),
        funding_minutes=int(getattr(settings, "funding_guard_minutes", 5) or 0),
        trading_hours_enabled=bool(getattr(settings, "trading_hours_enabled", True)),
        funding_guard_enabled=bool(getattr(settings, "funding_guard_enabled", True)),
    )
    
    for symbol in symbols:
        signal = breakout_signals.get(symbol)
        ai_decision = ai_decisions.get(symbol)
        market_data = market_data_dict.get(symbol)
        
        if not signal or not signal.confirmed:
            trade_decisions[symbol] = None
            continue

        if not session_ok:
            gate_logger.bind(symbol=symbol, reason=session_reason).info(
                "execution skip | {sym} reason={reason} session_guard",
                sym=symbol,
                reason=session_reason,
            )
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=0.0,
                quantity=0.0,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error=session_reason,
                thread_id=thread_id,
                exchange=exchange_name,
                market_type="PERPETUAL",
                perp_ticker=symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
                leverage=int(getattr(settings, "target_leverage", 5)),
                margin_mode=settings.margin_mode,
            )
            continue

        # Deterministic ROI guard: normalize/replace any ATR or payload-derived
        # SL/TP with the exact 6.5% / 9% / 15% ROI levels before sizing/order.
        if getattr(settings, "use_roi_sl_tp", True):
            try:
                roi_levels = compute_roi_levels(
                    signal.entry_price,
                    signal.direction,
                    getattr(settings, "target_leverage", settings.default_leverage),
                    sl_roi_pct=getattr(settings, "sl_roi_pct", 0.065),
                    tp1_roi_pct=getattr(settings, "tp1_roi_pct", 0.09),
                    tp2_roi_pct=getattr(settings, "tp2_roi_pct", 0.15),
                )
                changed = (
                    abs(float(signal.stop_loss) - roi_levels.sl) > 1e-9
                    or abs(float(signal.take_profit or 0) - roi_levels.tp1) > 1e-9
                )
                signal.stop_loss = roi_levels.sl
                signal.take_profit = roi_levels.tp1
                signal.take_profit_1 = roi_levels.tp1
                signal.take_profit_2 = roi_levels.tp2
                signal.take_profit_3 = roi_levels.tp2
                signal.breakeven_price = signal.entry_price
                w1 = float(getattr(settings, "tp1_close_pct", 0.50) or 0.0)
                w2 = float(getattr(settings, "tp2_close_pct", 0.50) or 0.0)
                signal.risk_reward = (
                    (roi_levels.tp1_price_pct * w1 + roi_levels.tp2_price_pct * w2)
                    / (roi_levels.sl_price_pct * (w1 + w2))
                    if roi_levels.sl_price_pct > 0 and (w1 + w2) > 0
                    else 0.0
                )
                lev = float(getattr(settings, "target_leverage", settings.default_leverage))
                valid_roi, roi_reason = validate_roi_levels(
                    signal.entry_price,
                    signal.direction,
                    lev,
                    signal.stop_loss,
                    signal.take_profit_1,
                    signal.take_profit_2,
                    sl_roi_pct=getattr(settings, "sl_roi_pct", 0.065),
                    tp1_roi_pct=getattr(settings, "tp1_roi_pct", 0.09),
                    tp2_roi_pct=getattr(settings, "tp2_roi_pct", 0.15),
                )
                if not valid_roi:
                    raise ValueError(roi_reason)
                if roi_levels.sl_price_pct >= (0.90 / max(1.0, lev)):
                    raise ValueError(
                        f"sl_distance_pct={roi_levels.sl_price_pct:.4f} exceeds isolated liquidation safety"
                    )
                if changed:
                    logger.info(
                        f"ROI SL/TP normalized {symbol}: SL={roi_levels.sl:.8g} "
                        f"TP1={roi_levels.tp1:.8g} TP2={roi_levels.tp2:.8g}"
                    )
                if float(signal.risk_reward) < float(getattr(settings, "min_risk_reward", 1.6)):
                    raise ValueError(
                        f"risk_reward={signal.risk_reward:.2f} below minimum "
                        f"{float(getattr(settings, 'min_risk_reward', 1.6)):.2f}"
                    )
            except Exception as roi_exc:
                gate_logger.bind(symbol=symbol, reason="invalid_roi_sl_tp").warning(
                    "execution skip | {sym} reason=invalid_roi_sl_tp detail={detail}",
                    sym=symbol, detail=roi_exc,
                )
                trade_decisions[symbol] = TradeDecision(
                    symbol=symbol,
                    direction=signal.direction,
                    entry_price=signal.entry_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    risk_reward=signal.risk_reward,
                    position_size_pct=0.0,
                    quantity=0.0,
                    signal=signal,
                    ai_decision=ai_decision,
                    status="rejected",
                    error=f"invalid_roi_sl_tp: {roi_exc}",
                )
                continue

        # Check AI gatekeeper decision
        if not ai_decision or ai_decision.action != "approve":
            reason = ai_decision.reasoning if ai_decision else "No breakout signal"
            record_candidate(
                symbol=symbol,
                exchange=exchange_name,
                stage="execute",
                direction=signal.direction,
                reason=f"ai_reject: {reason}",
                action="reject",
                confidence=ai_decision.confidence if ai_decision else None,
            )
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=0.0,
                quantity=0.0,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error=f"AI Gatekeeper: {reason}",
            )
            gate_logger.bind(symbol=symbol, reason="ai_reject").info(
                "execution skip | {sym} reason=ai_reject detail={detail}",
                sym=symbol, detail=reason,
            )
            continue

        # 1-hour negative-PnL / stop-out standby lockout (persisted in SQLite).
        try:
            from services.position_monitor_service import get_position_monitor
            monitor = get_position_monitor()
            if (
                getattr(settings, "enforce_negative_pnl_standby", True)
                and monitor.is_symbol_in_standby(symbol, now_ts)
            ):
                mins = monitor.standby_minutes(symbol, now_ts)
                standby_reason = (
                    f"standby_1h_negative_pnl_volatility ({symbol}, remaining={mins}m)"
                )
                gate_logger.bind(
                    symbol=symbol, reason="standby_1h_negative_pnl_volatility"
                ).info(
                    "execution skip | {sym} reason=standby_1h_negative_pnl_volatility remaining={mins}m",
                    sym=symbol, mins=mins,
                )
                trade_decisions[symbol] = TradeDecision(
                    symbol=symbol,
                    direction=signal.direction,
                    entry_price=signal.entry_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    risk_reward=signal.risk_reward,
                    position_size_pct=0.0,
                    quantity=0.0,
                    signal=signal,
                    ai_decision=ai_decision,
                    status="rejected",
                    error=standby_reason,
                )
                continue
        except Exception:
            pass

        # Cross-broker global symbol lock: never hold the same symbol on two
        # brokers simultaneously (e.g. JSTUSDT on binance + bybit).
        try:
            from services.position_monitor_service import get_position_monitor
            if (
                getattr(settings, "cross_broker_symbol_lock_enabled", True)
                and get_position_monitor().is_symbol_active_on_other_broker(symbol, exchange_name)
            ):
                gate_logger.bind(symbol=symbol, reason="cross_broker_duplicate_symbol").info(
                    "execution skip | {sym} reason=cross_broker_duplicate_symbol",
                    sym=symbol,
                )
                trade_decisions[symbol] = TradeDecision(
                    symbol=symbol,
                    direction=signal.direction,
                    entry_price=signal.entry_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    risk_reward=signal.risk_reward,
                    position_size_pct=0.0,
                    quantity=0.0,
                    signal=signal,
                    ai_decision=ai_decision,
                    status="rejected",
                    error="cross_broker_duplicate_symbol",
                )
                continue
        except Exception:
            pass

        # Post-profit-floor cooldown: do not immediately re-enter noise.
        try:
            from services.position_monitor_service import get_position_monitor
            if get_position_monitor().is_symbol_in_cooldown(symbol, now_ts):
                rem = get_position_monitor().remaining_cooldown(symbol, now_ts)
                gate_logger.bind(symbol=symbol, reason="post_profit_floor_cooldown").info(
                    "execution skip | {sym} reason=post_profit_floor_cooldown remaining={rem:.0f}s",
                    sym=symbol, rem=rem,
                )
                trade_decisions[symbol] = TradeDecision(
                    symbol=symbol,
                    direction=signal.direction,
                    entry_price=signal.entry_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    risk_reward=signal.risk_reward,
                    position_size_pct=0.0,
                    quantity=0.0,
                    signal=signal,
                    ai_decision=ai_decision,
                    status="rejected",
                    error=f"post_profit_floor_cooldown ({rem:.0f}s remaining)",
                )
                continue
        except Exception:
            pass

        # --- Hard closed-5m-candle + 30s impulse-window gate (no late entries) ---
        _max_age_s, _chase_atr = _impulse_limits(settings, signal.direction)
        impulse_ok, impulse_reason, impulse_details = evaluate_5m_impulse_gate(
            signal,
            market_data,
            now_ts=now_ts,
            max_age_s=_max_age_s,
            chase_atr_mult=_chase_atr,
        )
        if not impulse_ok:
            gate_logger.bind(symbol=symbol, reason=impulse_reason).info(
                "execution skip | {sym} reason={reason} age={age:.1f}s chase_atr={ca:.2f}",
                sym=symbol,
                reason=impulse_reason,
                age=impulse_details.get("age_s", -1.0),
                ca=impulse_details.get("chase_atr", 0.0),
            )
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=0.0,
                quantity=0.0,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error=impulse_reason,
                thread_id=thread_id,
                exchange=exchange_name,
                market_type="PERPETUAL",
                perp_ticker=symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
                leverage=int(getattr(settings, "target_leverage", settings.default_leverage)),
                margin_mode=settings.margin_mode,
            )
            continue

        # --- Strict fresh 1m breakout pulse gate (legacy, disabled by default) ---
        detected_at = float(getattr(signal, "breakout_detected_at", 0.0) or 0.0)
        if detected_at <= 0:
            detected_at = now_ts
        pulse_age = now_ts - detected_at
        current_1m_open_ms = int(now_ts * 1000 // 60000 * 60000)
        breakout_1m_open_ms = int(getattr(signal, "breakout_1m_open_ms", 0) or 0)
        if breakout_1m_open_ms <= 0:
            breakout_1m_open_ms = int(detected_at * 1000 // 60000 * 60000)
        chase_atr = abs(signal.entry_price - signal.breakout_price) / max(signal.atr, 1e-9)
        chase_pct = abs(signal.entry_price - signal.breakout_price) / max(signal.breakout_price, 1e-9)
        stale_reason = ""
        # The strict 1m pulse/chase gate is disabled by default: it blocked
        # valid 5m/15m breakouts in slow markets. Enable via env only if needed.
        if bool(getattr(settings, "strict_fresh_pulse_gate", False)):
            if pulse_age > settings.stale_pulse_max_age_seconds:
                stale_reason = "stale_breakout_pulse_1m_elapsed"
            elif current_1m_open_ms > breakout_1m_open_ms:
                stale_reason = "stale_breakout_pulse_1m_elapsed"
            elif chase_atr > settings.max_chase_atr_mult or chase_pct > settings.max_chase_pct:
                stale_reason = "breakout_chase_too_far"
        if stale_reason:
            gate_logger.bind(symbol=symbol, reason=stale_reason).info(
                "execution skip | {sym} reason={reason} age={age:.1f}s chase_atr={ca:.2f} chase_pct={cp:.3f}%",
                sym=symbol, reason=stale_reason, age=pulse_age, ca=chase_atr, cp=chase_pct * 100,
            )
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=0.0,
                quantity=0.0,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error=stale_reason,
            )
            continue

        # Check position limit (reconciled with live monitor at node entry).
        # ponytail: two coins approved in the same gather can briefly overshoot
        # by the per-cycle concurrency; add an atomic slot reservation if that
        # window ever matters in practice.
        if active_positions >= settings.max_concurrent_positions:
            gate_logger.bind(symbol=symbol, reason="max_positions").info(
                "execution skip | {sym} reason=max_positions open={open}",
                sym=symbol, open=active_positions,
            )
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=0.0,
                quantity=0.0,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error="Max concurrent positions reached",
            )
            continue
        
        # Calculate position size
        strategy_service = StrategyService()
        equity = state.get("equity_usd", 10000.0)
        quantity, risk_amount = strategy_service.calculate_position_size(
            equity_usd=equity,
            risk_per_trade_pct=settings.risk_per_trade_pct,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
        )

        # Optional per-position notional cap (disabled by default: the receiver's
        # 25%-of-target-balance sizing is authoritative).
        try:
            target_lev_cap = max(1, int(getattr(settings, "target_leverage", 5)))
            max_notional = float(getattr(settings, "max_position_notional_usd", 250.0) or 0.0)
            max_margin_cap = float(getattr(settings, "max_position_margin_usdt", 7.0) or 0.0)
            if max_margin_cap > 0:
                margin_notional = max_margin_cap * target_lev_cap
                max_notional = (
                    min(max_notional, margin_notional)
                    if max_notional > 0
                    else margin_notional
                )
            if max_notional > 0 and signal.entry_price > 0:
                raw_notional = quantity * signal.entry_price
                if raw_notional > max_notional:
                    from decimal import Decimal, ROUND_DOWN
                    capped_qty = Decimal(str(max_notional / signal.entry_price)).quantize(
                        Decimal("0.000001"), rounding=ROUND_DOWN
                    )
                    quantity = float(capped_qty)
                    risk_amount = quantity * abs(signal.entry_price - signal.stop_loss)
        except Exception as cap_err:
            logger.warning(f"Notional cap warning for {symbol}: {cap_err}")

        # Minimum meaningful position floor: 5 USDT margin at 5x => 25 USDT notional.
        try:
            target_lev = max(1, int(getattr(settings, "target_leverage", 5)))
            min_margin = float(getattr(settings, "min_position_margin_usdt", 5.0) or 0.0)
            min_notional = max(
                float(getattr(settings, "min_position_notional_usd", 75.0) or 0.0),
                min_margin * target_lev,
            )
            if min_notional > 0 and signal.entry_price > 0:
                current_notional = quantity * signal.entry_price
                if current_notional < min_notional:
                    quantity = min_notional / signal.entry_price
                    risk_amount = quantity * abs(signal.entry_price - signal.stop_loss)
                    logger.info(
                        f"Minimum position floor applied {symbol}: "
                        f"notional {current_notional:.2f} -> {min_notional:.2f} USDT "
                        f"(margin floor {min_margin:.2f} @ {target_lev}x)"
                    )
        except Exception as floor_err:
            logger.warning(f"Minimum position floor warning for {symbol}: {floor_err}")

        # 5x isolated liquidation safety: SL must trigger well before the
        # liquidation buffer of 5x leverage.
        sl_dist_pct = (
            abs(signal.entry_price - signal.stop_loss) / signal.entry_price
            if signal.entry_price > 0
            else 1.0
        )
        if sl_dist_pct > settings.max_sl_distance_pct:
            gate_logger.bind(symbol=symbol, reason="sl_distance_10x_guard").info(
                "execution skip | {sym} reason=sl_distance_exceeds_10x_liquidation_buffer sl_pct={p:.3f}%",
                sym=symbol, p=sl_dist_pct * 100,
            )
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=0.0,
                quantity=0.0,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error="sl_distance_exceeds_10x_liquidation_buffer",
            )
            continue

        # Hard 50% balance margin cap (best-effort live wallet + used margin).
        leverage = max(1, int(getattr(settings, "target_leverage", settings.default_leverage)))
        try:
            market_svc = await get_market_service()
            total_balance = await market_svc.fetch_account_balance_usdt(exchange_name)
            used_margin = await market_svc.fetch_used_initial_margin_usdt(exchange_name)
            if total_balance and total_balance > 0:
                max_used_margin = float(settings.max_total_margin_pct) * float(total_balance)
                new_margin = (quantity * signal.entry_price) / leverage
                if used_margin + new_margin > max_used_margin:
                    headroom = max(0.0, max_used_margin - used_margin)
                    new_notional = headroom * leverage
                    if headroom <= 0 or new_notional < float(settings.min_position_notional_usd):
                        gate_logger.bind(symbol=symbol, reason="max_50pct_margin_cap_reached").info(
                            "execution skip | {sym} reason=max_50pct_margin_cap_reached "
                            "balance={bal:.2f} used={used:.2f} headroom={head:.2f}",
                            sym=symbol, bal=total_balance, used=used_margin, head=headroom,
                        )
                        trade_decisions[symbol] = TradeDecision(
                            symbol=symbol,
                            direction=signal.direction,
                            entry_price=signal.entry_price,
                            stop_loss=signal.stop_loss,
                            take_profit=signal.take_profit,
                            risk_reward=signal.risk_reward,
                            position_size_pct=0.0,
                            quantity=0.0,
                            signal=signal,
                            ai_decision=ai_decision,
                            status="rejected",
                            error="max_50pct_margin_cap_reached",
                        )
                        continue
                    quantity = new_notional / signal.entry_price
                    risk_amount = quantity * abs(signal.entry_price - signal.stop_loss)
        except Exception as margin_err:
            logger.warning(f"Margin-cap check skipped for {symbol}: {margin_err}")

        if quantity <= 0:
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=0.0,
                quantity=0.0,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error="Invalid position size",
            )
            continue
        
        position_size_pct = (risk_amount / equity) * 100 if equity > 0 else 0
        perp_ticker = symbol.replace("/USDT:USDT", "USDT").replace("/", "")

        # Per-symbol cooldown blocks rapid re-entry AND same-symbol flips.
        prev_ts = float(last_dispatch_ts.get(symbol, 0.0))
        prev_dir = last_direction.get(symbol, "")
        elapsed = now_ts - prev_ts
        if prev_ts > 0 and elapsed < settings.webhook_cooldown_seconds:
            remaining = settings.webhook_cooldown_seconds - elapsed
            logger.info(
                f"COOLDOWN SKIP [{thread_id}]: {perp_ticker} {signal.direction.upper()} "
                f"(prev={prev_dir or 'n/a'}, {remaining:.0f}s remaining)"
            )
            gate_logger.bind(symbol=symbol, reason="cooldown").info(
                "execution skip | {sym} reason=cooldown remaining={rem:.0f}s",
                sym=symbol, rem=remaining,
            )
            trade_decisions[symbol] = TradeDecision(
                symbol=symbol,
                direction=signal.direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward,
                position_size_pct=position_size_pct,
                quantity=quantity,
                signal=signal,
                ai_decision=ai_decision,
                status="rejected",
                error=f"Webhook cooldown active ({remaining:.0f}s remaining)",
                thread_id=thread_id,
                exchange=exchange_name,
                market_type="PERPETUAL",
                perp_ticker=perp_ticker,
                leverage=int(getattr(settings, "target_leverage", settings.default_leverage)),
                margin_mode=settings.margin_mode,
            )
            continue

        # Resolve 5m multi-tier TP levels & fee-buffered breakeven
        tiers = strategy_service.calculate_5m_sl_tp_tiers(
            entry_price=signal.entry_price,
            direction=signal.direction,
            atr_5m=signal.atr,
            swing_low_5m=market_data.swing_low_5m if market_data else signal.donchian_low,
            swing_high_5m=market_data.swing_high_5m if market_data else signal.donchian_high,
        )
        # Signal already carries 5m-calibrated TP1; keep it when set so callers
        # (and tests) get the level that was validated at detection time.
        tp1_px = signal.take_profit_1 or signal.take_profit or tiers.tp1
        tp2_px = signal.take_profit_2 or tiers.tp2
        tp3_px = signal.take_profit_3 or tiers.tp3
        # Pull TPs closer to entry for fast 5m scalps (default 0.85x distance).
        tp_factor = float(getattr(settings, "tp_pullback_factor", 1.0) or 1.0)
        if 0 < tp_factor < 1 and signal.entry_price > 0:
            tp1_px = signal.entry_price + (tp1_px - signal.entry_price) * tp_factor
            tp2_px = signal.entry_price + (tp2_px - signal.entry_price) * tp_factor
            tp3_px = signal.entry_price + (tp3_px - signal.entry_price) * tp_factor
        be_px = signal.breakeven_price or tiers.breakeven_price
        tp_shares = [tiers.tp1_close_pct, tiers.tp2_close_pct, tiers.tp3_close_pct]

        # Create approved perpetual trade decision
        trade_decision = TradeDecision(
            symbol=symbol,
            direction=signal.direction,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=tp1_px,
            take_profit_1=tp1_px,
            take_profit_2=tp2_px,
            take_profit_3=tp3_px,
            tp_allocations=tp_shares,
            breakeven_price=be_px,
            risk_reward=signal.risk_reward,
            position_size_pct=position_size_pct,
            quantity=quantity,
            signal=signal,
            ai_decision=ai_decision,
            status="approved",
            thread_id=thread_id,
            exchange=exchange_name,
            market_type="PERPETUAL",
            perp_ticker=perp_ticker,
            leverage=int(getattr(settings, "target_leverage", settings.default_leverage)),
            margin_mode=settings.margin_mode,
        )

        # Immediately dispatch PERPETUAL signal to WEBHOOK_URL (the receiver
        # enforces the cross-broker single-symbol lock before fan-out).
        payload = trade_decision.to_webhook_payload()

        # Atomic slot reservation: concurrent per-coin tasks must never push
        # the live position count above MAX_CONCURRENT_POSITIONS.
        global _PENDING_ENTRIES
        async with _PENDING_ENTRY_LOCK:
            try:
                from services.position_monitor_service import get_position_monitor
                # Count only confirmed live positions; pending network calls must
                # not freeze the engine and leave slots empty.
                live_open = len(get_position_monitor().active_positions)
            except Exception:
                live_open = active_positions
            if live_open >= settings.max_concurrent_positions:
                gate_logger.bind(symbol=symbol, reason="max_positions").info(
                    "execution skip | {sym} reason=max_positions open={open}",
                    sym=symbol, open=live_open,
                )
                trade_decision.status = "rejected"
                trade_decision.error = f"max_positions ({live_open}/{settings.max_concurrent_positions})"
                trade_decisions[symbol] = trade_decision
                continue
            _PENDING_ENTRIES += 1

        try:
            result = await webhook_service.send_signal(payload)
        finally:
            async with _PENDING_ENTRY_LOCK:
                _PENDING_ENTRIES = max(0, _PENDING_ENTRIES - 1)

        resp_body = result.get("response") if isinstance(result.get("response"), dict) else {}
        resp_status = str(resp_body.get("status") or "").lower()
        webhook_skipped = resp_status in {"skipped", "duplicate"} or (
            bool(resp_body.get("reason")) and resp_status not in {"ok", "partial_brackets"}
        )

        if result.get("success") and not webhook_skipped:
            trade_decision.status = "executed"
            trade_decision.webhook_response = result
            last_dispatch_ts[symbol] = now_ts
            last_direction[symbol] = signal.direction

            # Sync reduceOnly SL + TP1/TP2/TP3 orders on exchange adapter & register for 5m reversal monitor
            if getattr(settings, "exchange_order_sync_enabled", True):
                try:
                    market_svc = await get_market_service()
                    sync_res = await market_svc.place_protective_orders(
                        exchange_id=exchange_name,
                        symbol=symbol,
                        direction=signal.direction,
                        total_qty=quantity,
                        sl_price=trade_decision.stop_loss,
                        tp_levels=trade_decision._resolved_tp_levels(),
                    )
                    trade_decision.sl_order_id = sync_res.get("sl_order_id")
                    trade_decision.tp_order_ids = sync_res.get("tp_order_ids", [])
                except Exception as sync_err:
                    logger.warning(f"Protective order sync skipped for {perp_ticker}: {sync_err}")

            # Register immediately only for a synchronous real execution. Async
            # 202 queued acks are registered by the 1s live-position sync once
            # the exchange actually shows the position (prevents phantom slots).
            resp_for_reg = result.get("response") if isinstance(result.get("response"), dict) else {}
            queued_ack = (
                result.get("status_code") == 202
                or str(resp_for_reg.get("status") or "").lower() == "queued"
            )
            if not queued_ack:
                try:
                    from services.position_monitor_service import TrackedPosition, get_position_monitor
                    get_position_monitor().register_position(
                        TrackedPosition(
                            thread_id=thread_id,
                            exchange=exchange_name,
                            symbol=symbol,
                            perp_ticker=perp_ticker,
                            direction=signal.direction,
                            entry_price=trade_decision.entry_price,
                            quantity=quantity,
                            remaining_qty=quantity,
                            stop_loss=trade_decision.stop_loss,
                            initial_sl=trade_decision.stop_loss,
                            breakeven_price=be_px,
                            tp1=tp1_px,
                            tp2=tp2_px,
                            tp3=tp3_px,
                            tp1_close_pct=tp_shares[0],
                            tp2_close_pct=tp_shares[1],
                            tp3_close_pct=tp_shares[2],
                            atr_5m=signal.atr,
                            opened_at_ts=now_ts,
                            sl_order_id=trade_decision.sl_order_id,
                            tp_order_ids=list(trade_decision.tp_order_ids),
                        )
                    )
                except Exception as mon_err:
                    logger.warning(f"Position monitor registration warning: {mon_err}")

            # Send the compact POSITION_OPENED alert to Telegram (non-blocking).
            # Only on a REAL exchange order/fill — never on queued/dry-run acks,
            # rejections, or skips. The receiver also sends on fill; the shared
            # persistent dedup key prevents a double alert.
            try:
                from services.telegram_service import get_telegram_service
                mode_label = "DEMO" if (settings.demo_only or settings.exchange_sandbox) else "LIVE"
                opened_payload = trade_decision.to_opened_position_payload(
                    mode=mode_label,
                    webhook_result=result,
                )
                resp = result.get("response") if isinstance(result.get("response"), dict) else {}
                execution = resp.get("execution") if isinstance(resp.get("execution"), dict) else {}
                real_order_id = (
                    opened_payload.get("order_id")
                    or resp.get("order_id")
                    or resp.get("orderId")
                    or resp.get("entry_order_id")
                    or execution.get("entry_order_id")
                )
                if result.get("success") and real_order_id:
                    opened_payload["order_id"] = str(real_order_id)
                    tg_svc = await get_telegram_service()
                    await tg_svc.send_position_opened(opened_payload)
            except Exception as tg_err:
                logger.warning(f"Telegram POSITION_OPENED alert error (non-blocking): {tg_err}")

            logger.info(
                f"{exchange_name.upper()} | {perp_ticker} | {signal.direction.upper()} | "
                f"TP: {tp1_px:.8g} | SL: {trade_decision.stop_loss:.8g}"
            )
            record_candidate(
                symbol=symbol,
                exchange=exchange_name,
                stage="execute",
                direction=signal.direction,
                reason="webhook_accepted",
                action="approve",
                confidence=ai_decision.confidence if ai_decision else None,
            )
            active_positions += 1
        else:
            if webhook_skipped:
                trade_decision.status = "rejected"
                trade_decision.error = (
                    resp_body.get("reason") or resp_body.get("detail") or "webhook_skipped"
                )
                logger.info(
                    f"EXECUTION SKIP [{thread_id}]: {perp_ticker} - {trade_decision.error}"
                )
            else:
                trade_decision.status = "failed"
                trade_decision.error = result.get("error", "Webhook failed")
                logger.error(f"TRADE FAILED [{thread_id}]: {perp_ticker} - {trade_decision.error}")
            record_candidate(
                symbol=symbol,
                exchange=exchange_name,
                stage="execute",
                direction=signal.direction,
                reason=str(trade_decision.error or "webhook_failed"),
                action="skip",
            )

        trade_decisions[symbol] = trade_decision
        execution_results[symbol] = result

    return update_bulk_state(
        state,
        trade_decisions=trade_decisions,
        execution_results=execution_results,
        errors=errors,
        active_positions=active_positions,
        last_webhook_dispatch_ts=last_dispatch_ts,
        last_breakout_direction=last_direction,
    )


# --- Node: Hourly Scanner ---
async def hourly_scanner_node(state: CoinMonitorState) -> Command:
    """Run hourly scan to update trending symbols list."""
    settings = get_settings()
    
    # Check if we should skip the hourly scan (symbols already provided or monitor cycle)
    if state.get("skip_hourly_scan", False) or state.get("is_monitor_cycle", False):
        logger.info("Skipping hourly scan (using existing symbols)")
        symbols = state.get("symbols", [])
        return update_bulk_state(
            state,
            scan_timestamp=datetime.utcnow(),
        )
    
    market_service = await get_market_service()
    symbols = await market_service.fetch_top_trending_usdt_pairs(limit=settings.top_trending_limit)
    
    logger.info(f"Hourly scan complete: {len(symbols)} trending symbols")
    for i, sym in enumerate(symbols[:10], 1):
        logger.info(f"  {i}. {sym}")
    
    # Create fresh state with new symbols
    new_state = create_initial_state(
        symbols=symbols,
        active_positions=state.get("active_positions", 0),
        equity_usd=state.get("equity_usd", 10000.0),
    )
    new_state["scan_timestamp"] = datetime.utcnow()
    new_state["iteration"] = state.get("iteration", 0)
    
    return new_state


# --- Conditional Edge Functions ---
def should_run_ai_gatekeeper(state: CoinMonitorState) -> bool:
    """Check if any confirmed breakouts need AI evaluation."""
    signals = state.get("breakout_signals", {})
    return any(s and s.confirmed for s in signals.values())


def should_execute_trades(state: CoinMonitorState) -> bool:
    """Check if any approved trades need execution."""
    decisions = state.get("trade_decisions", {})
    return any(d and d.status == "approved" for d in decisions.values())


def should_continue_monitoring(state: CoinMonitorState) -> bool:
    """Check if monitor loop should continue."""
    return state.get("should_continue", True)


def should_run_hourly_scan(state: CoinMonitorState) -> bool:
    """Check if it's time for hourly scan (every N iterations)."""
    scan_interval = get_settings().scan_interval_minutes * 60 // get_settings().monitor_interval_seconds
    iteration = state.get("iteration", 0)
    return iteration > 0 and iteration % scan_interval == 0