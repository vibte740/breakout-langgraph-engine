"""LangGraph nodes for the breakout trading workflow."""
import asyncio
import logging
import os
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
    GATEKEEPER_MAX_TOKENS,
    SKIP_LLM_FOR_DEMO,
    USE_LLM_FOR_ENTRIES,
    build_chat_model,
    clamp_confidence,
    extract_json_object,
    format_llm_error,
    format_rag_bullets,
    normalize_action,
)
from services.live_status_service import record_candidate, record_gatekeeper
from services.market_service import MarketService, get_market_service
from services.roi_levels import compute_roi_levels, validate_roi_levels
from services.market_structure import atr_calibrated_levels, opposing_swing_blocks_tp1
from services.strategy_service import StrategyService, create_strategy_service
from services.risk_guards import (
    MIN_MARKET_CAP_USD,
    entry_time_allowed,
    is_low_cap_memecoin,
)
from services.strategy_brain import (
    build_context_from_market_data,
    get_strategy_brain,
)
from services.webhook_service import WebhookService, get_webhook_service
from services.a2a_orchestrator import AgentRegistry, build_a2a_registry

logger = logging.getLogger(__name__)

# Atomic slot reservation so concurrent per-coin evaluations cannot overshoot
# MAX_CONCURRENT_POSITIONS (e.g. open 6 when the cap is 5).
_PENDING_ENTRY_LOCK = asyncio.Lock()
_PENDING_ENTRIES = 0

# 60s per-(symbol, side) DeepSeek decision cache. Consecutive scan ticks for
# the same setup must not re-send an identical prompt.
_LLM_DECISION_CACHE: dict[tuple[str, ...], tuple[float, AIGatekeeperDecision]] = {}


def reset_llm_decision_cache() -> None:
    """Clear the gatekeeper decision cache (used by tests and manual resets)."""
    _LLM_DECISION_CACHE.clear()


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
        change_1h_pct = 0.0
        change_4h_pct = 0.0
        if not regime_df.empty and len(regime_df) >= 5:
            c_now = float(regime_df["close"].iloc[-1])
            c_1h = float(regime_df["close"].iloc[-2])
            c_4h = float(regime_df["close"].iloc[-5])
            if c_1h > 0:
                change_1h_pct = (c_now / c_1h - 1.0) * 100.0
            if c_4h > 0:
                change_4h_pct = (c_now / c_4h - 1.0) * 100.0
        ema20_slope_15m = 0.0
        if not confirm_df.empty and len(confirm_df) >= 4:
            ema20_series = confirm_df["close"].astype(float).ewm(span=20, adjust=False).mean()
            base = float(ema20_series.iloc[-4])
            if base > 0:
                ema20_slope_15m = ((float(ema20_series.iloc[-1]) - base) / base) * 100.0
        higher_highs_lows_15m = False
        if not confirm_df.empty and len(confirm_df) >= 2:
            higher_highs_lows_15m = bool(
                float(confirm_df["high"].iloc[-1]) > float(confirm_df["high"].iloc[-2])
                and float(confirm_df["low"].iloc[-1]) > float(confirm_df["low"].iloc[-2])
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
            change_1h_pct=change_1h_pct,
            change_4h_pct=change_4h_pct,
            rsi_15m=float(indicators_15m.get("rsi", 50.0) or 50.0),
            atr_pct_15m=float(indicators_15m.get("atr_pct", 0.0) or 0.0),
            ema20_slope_15m=ema20_slope_15m,
            higher_highs_lows_15m=higher_highs_lows_15m,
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
        session_agnostic=bool(getattr(settings, "micro_scalp_session_agnostic", True)),
    )

    breakout_signals = {}
    errors = dict(state.get("errors", {}))
    
    for symbol in symbols:
        from services.risk_guards import evaluate_symbol_prefilter

        pf_res = evaluate_symbol_prefilter(symbol)
        if not pf_res["approved"]:
            record_candidate(
                symbol=symbol,
                exchange=state.get("exchange", ""),
                stage="evaluate",
                reason=str(pf_res["reason"]),
            )
            breakout_signals[symbol] = None
            errors[symbol] = str(pf_res["reason"])
            continue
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
        
        # --- Step 1: bidirectional 15m regime + 1h alignment momentum + 5m breakout ---
        from services.strategy_d_scalper import (
            BREAKOUT_5M_STRATEGY_ID,
            MTF_15M_STRATEGY_ID,
            is_strict_two_strategy_whitelist_enabled,
        )

        diagnostics: dict[str, Any] = {}
        signal = strategy_service.detect_mtf_regime_momentum(
            market_data,
            diagnostics=diagnostics,
            min_adx=float(getattr(settings, "min_adx_15m", 22.0)),
            min_volume_ratio=float(getattr(settings, "min_regime_volume_ratio", 1.0)),
        )
        if signal:
            signal.strategy_id = MTF_15M_STRATEGY_ID
            signal.setup_type = MTF_15M_STRATEGY_ID
        elif (
            is_strict_two_strategy_whitelist_enabled(settings)
            or str(getattr(settings, "strategy_name", "")).strip() == BREAKOUT_5M_STRATEGY_ID
        ):
            signal = strategy_service.detect_breakout(market_data, diagnostics=diagnostics)
            if not signal and getattr(settings, "enable_short_continuation", False):
                signal = strategy_service.detect_short_continuation(market_data, diagnostics=diagnostics)
            if signal:
                signal.strategy_id = BREAKOUT_5M_STRATEGY_ID
                signal.setup_type = BREAKOUT_5M_STRATEGY_ID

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

        # Fast purely in-memory high-fluctuation / wick-spike entry guard (< 2ms, zero I/O).
        if signal and market_data and getattr(market_data, "ohlcv", None):
            from services.risk_guards import check_lightweight_fluctuation

            fluc_ok, fluc_reason = check_lightweight_fluctuation(
                market_data.ohlcv[-12:],
                atr=float(getattr(market_data, "atr", 0.0) or 0.0),
                side=str(signal.direction).upper(),
                stop_loss=float(getattr(signal, "stop_loss", 0.0) or 0.0),
            )
            if not fluc_ok:
                status_reason = fluc_reason
                logger.info(
                    "SKIP_HIGH_FLUCTUATION | %s | %s | reason=%s",
                    symbol,
                    str(signal.direction).upper(),
                    fluc_reason,
                )
                signal = None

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
            # Verified market cap comes from the signal (hunter path) or from
            # the per-coin state. Unverifiable (<=0) is a hard reject.
            signal_mc = float(getattr(signal, "market_cap_usd", 0.0) or 0.0)
            market_cap = signal_mc if signal_mc > 0 else float(state.get("market_cap_usd") or 0.0)
            spread_pct: float | None = None
            try:
                ms = await get_market_service()
                spread_pct = await ms.fetch_spread_pct(market_data.symbol)
            except Exception as spread_err:
                logger.debug(f"Spread check skipped for {ticker}: {spread_err}")
            block_reason = ""
            if ticker in blocked or is_low_cap_memecoin(ticker):
                block_reason = "symbol_blocked"
            elif market_cap <= float(getattr(settings, "min_market_cap_usd", MIN_MARKET_CAP_USD)):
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

            # ATR(14,15m)-calibrated stop and single 100% TP1. Formula:
            # sl_pct=clamp(1.8*ATR%,1.8%,2.4%), tp1_pct=clamp(1.5*sl_pct,2.6%,3.6%).
            if getattr(settings, "use_roi_sl_tp", True):
                try:
                    levels = atr_calibrated_levels(
                        entry_price=signal.entry_price,
                        direction=signal.direction,
                        atr_pct_15m=float(getattr(market_data, "atr_pct_15m", 0.0) or 0.0),
                        leverage=float(getattr(settings, "target_leverage", 5)),
                        min_risk_reward=float(getattr(settings, "min_risk_reward", 0.85) or 0.0),
                    )
                    if levels is None:
                        raise ValueError("atr_levels_unavailable")
                    if opposing_swing_blocks_tp1(
                        direction=signal.direction,
                        entry_price=signal.entry_price,
                        tp1_price=levels.tp1_price,
                        market_data=market_data,
                    ):
                        # Advisory only: 15m/1h EMA+VWAP alignment, BOS/volume
                        # and RAG already gate the entry. A 12% ROI TP1 often
                        # sits just beyond a minor swing; hard-rejecting here
                        # produced hours of zero entries.
                        logger.warning(
                            f"TP1 swing advisory {symbol}: opposing swing inside TP1; keeping aligned setup"
                        )
                    signal.stop_loss = levels.sl_price
                    signal.take_profit = levels.tp1_price
                    signal.take_profit_1 = levels.tp1_price
                    signal.take_profit_2 = levels.tp2_price
                    signal.take_profit_3 = 0.0
                    signal.breakeven_price = signal.entry_price
                    if levels.tp2_roi_pct > 0:
                        signal.risk_reward = (
                            0.5 * levels.tp1_roi_pct + 0.5 * levels.tp2_roi_pct
                        ) / max(levels.sl_roi_pct, 1e-9)
                    else:
                        signal.risk_reward = levels.tp1_roi_pct / max(levels.sl_roi_pct, 1e-9)
                except Exception as roi_exc:
                    status_reason = "atr_sl_tp_error"
                    gate_logger.bind(symbol=symbol, reason="atr_sl_tp_error").warning(
                        "ATR SL/TP computation failed | {sym} error={err}",
                        sym=symbol, err=roi_exc,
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
    
    # Official DeepSeek API (OpenAI-compatible). Constructed lazily so a
    # DEMO-only or already-full LIVE cycle never even instantiates the client.
    _llm_client: Any | None = None

    def _get_llm() -> Any:
        nonlocal _llm_client
        if _llm_client is None:
            _llm_client = build_chat_model(
                api_key=settings.deepseek_api_key,
                api_base=settings.deepseek_api_base,
                model=settings.deepseek_model,
                max_tokens=int(
                    getattr(settings, "deepseek_gatekeeper_max_tokens", GATEKEEPER_MAX_TOKENS)
                    or GATEKEEPER_MAX_TOKENS
                ),
                timeout=settings.deepseek_timeout,
                client_cls=ChatOpenAI,
            )
        return _llm_client

    skip_llm_for_demo = bool(
        getattr(settings, "skip_llm_for_demo", SKIP_LLM_FOR_DEMO)
    )
    max_live_slots = max(1, int(getattr(settings, "max_concurrent_positions", 3) or 3))
    active_positions = int(state.get("active_positions") or 0)
    cache_ttl = max(0.0, float(getattr(settings, "llm_decision_cache_seconds", 120.0) or 0.0))

    ai_decisions = {}
    gate = asyncio.Semaphore(settings.ai_gatekeeper_max_concurrency)
    strategy = StrategyService()

    async def _evaluate(symbol: str, signal: Any) -> tuple[str, AIGatekeeperDecision | None]:
        from services.risk_guards import evaluate_symbol_prefilter

        pf_res = evaluate_symbol_prefilter(
            symbol,
            side=getattr(signal, "direction", None) or getattr(signal, "side", None),
        )
        if not pf_res["approved"]:
            return symbol, AIGatekeeperDecision(
                symbol=symbol,
                action="reject",
                confidence=1.0,
                reasoning=str(pf_res["reason"]),
                risk_factors=[str(pf_res["reason"])],
            )
        market_data = market_data_dict.get(symbol)
        if not market_data:
            return symbol, None

        # ---- Deterministic pre-LLM gate (zero token spend on blocked sides) ----
        side = str(signal.direction).upper()
        exchange_name = str(state.get("exchange", "") or "")
        is_demo_trainer_state = (
            str(state.get("mode") or "").strip().upper() == "DEMO"
            and str(state.get("origin") or "").strip().lower() == "lg_demo_trainer"
        )

        try:
            from services.strategy_policy import effective_allowed_sides, load_policy

            allowed_sides = set(
                effective_allowed_sides(
                    load_policy(),
                    open_positions=int(state.get("active_positions") or 0),
                )
            )
        except Exception:
            allowed_sides = {"LONG", "SHORT"}
        if not is_demo_trainer_state and side not in allowed_sides:
            record_candidate(
                symbol=symbol, exchange=exchange_name, stage="ai",
                direction=signal.direction, reason="policy_side_blocked",
                action="reject",
            )
            return symbol, AIGatekeeperDecision(
                symbol=symbol, action="reject", confidence=1.0,
                reasoning=f"policy_side_blocked: {side} not in {sorted(allowed_sides)}",
                risk_factors=["allowed_sides"],
            )
        try:
            from services.position_monitor_service import get_position_monitor

            monitor = get_position_monitor()
            if monitor.is_symbol_in_cooldown(symbol):
                mins = max(1, int(monitor.remaining_cooldown(symbol) / 60.0))
                record_candidate(
                    symbol=symbol, exchange=exchange_name, stage="ai",
                    direction=signal.direction, reason="symbol_post_close_cooldown",
                    action="reject",
                )
                return symbol, AIGatekeeperDecision(
                    symbol=symbol, action="reject", confidence=1.0,
                    reasoning=f"symbol_post_close_cooldown: {mins}m remaining",
                    risk_factors=["post_close_cooldown"],
                )
            if monitor.is_symbol_active_on_other_broker(symbol, exchange_name):
                record_candidate(
                    symbol=symbol, exchange=exchange_name, stage="ai",
                    direction=signal.direction, reason="cross_broker_duplicate_symbol",
                    action="reject",
                )
                return symbol, AIGatekeeperDecision(
                    symbol=symbol, action="reject", confidence=1.0,
                    reasoning="cross_broker_duplicate_symbol: already open on another broker",
                    risk_factors=["cross_broker_symbol_lock"],
                )
        except Exception as gate_err:
            logger.debug(f"pre-LLM position gate skipped for {symbol}: {gate_err}")

        record_candidate(
            symbol=symbol,
            exchange=exchange_name,
            stage="ai",
            direction=signal.direction,
            reason="pending_deepseek_gatekeeper",
            action="pending",
        )
        
        # Build prompt for AI gatekeeper
        structure = strategy.evaluate_market_structure(market_data)
        rag_context = ""
        try:
            import os as _os

            if str(_os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() in {"0", "false", "no", "off"}:
                raise RuntimeError("Qdrant RAG disabled")
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            rag_candidate = {
                "symbol": symbol,
                "side": signal.direction.upper(),
                "strategy": getattr(signal, "setup_type", "mtf_regime_momentum"),
                "change_1h_pct": getattr(market_data, "change_1h_pct", 0.0),
                "atr_pct": getattr(market_data, "atr_pct_15m", 0.0),
                "bias_15m": getattr(market_data, "bias_15m_trend", "neutral"),
                "bias_1h": getattr(market_data, "bias_1h_trend", "neutral"),
            }
            rag = await asyncio.to_thread(
                get_qdrant_rag_memory().retrieve_similar_experiences, rag_candidate
            )
            rag_context = str(rag.get("context_block") or "")
            if rag.get("rag_risk_veto"):
                record_candidate(
                    symbol=symbol, exchange=exchange_name, stage="ai",
                    direction=signal.direction, reason="RAG_HISTORICAL_VETO",
                    action="reject",
                )
                return symbol, AIGatekeeperDecision(
                    symbol=symbol, action="reject", confidence=1.0,
                    reasoning=(
                        "RAG_HISTORICAL_VETO: "
                        + "; ".join(rag.get("veto_reasons") or [])
                        + " | loss_ids="
                        + ",".join(rag.get("matching_historical_loss_ids") or [])
                    ),
                    risk_factors=["rag_historical_veto"],
                )
        except Exception as rag_err:
            logger.debug(f"Qdrant RAG retrieval skipped for {symbol}: {rag_err}")

        # ---- Zero-token deterministic shortcuts (before any DeepSeek call) ----
        cache_key = (
            "demo" if is_demo_trainer_state else "live",
            str(state.get("mode") or "").strip().upper(),
            symbol,
            side,
        )
        now_mono = time.monotonic()
        cached = _LLM_DECISION_CACHE.get(cache_key)
        if cached and cache_ttl > 0 and (now_mono - cached[0]) < cache_ttl:
            logger.info(
                "AI Gatekeeper cache hit %s %s (%.0fs TTL); DeepSeek skipped",
                symbol, side, cache_ttl,
            )
            return symbol, cached[1]

        if is_demo_trainer_state and skip_llm_for_demo:
            decision = AIGatekeeperDecision(
                symbol=symbol,
                action="approve",
                confidence=0.9,
                reasoning="DEMO deterministic+RAG approve (DeepSeek skipped)",
                risk_factors=["demo_no_llm"],
                market_context=(
                    f"trend={structure['trend']}, momentum={structure['momentum']}, "
                    f"ADX={market_data.adx:.1f}"
                ),
            )
            record_candidate(
                symbol=symbol, exchange=exchange_name, stage="ai",
                direction=signal.direction, reason="demo_no_llm_approve",
                action="approve", confidence=0.9,
            )
            _LLM_DECISION_CACHE[cache_key] = (now_mono, decision)
            return symbol, decision

        if not is_demo_trainer_state and active_positions >= max_live_slots:
            decision = AIGatekeeperDecision(
                symbol=symbol, action="reject", confidence=1.0,
                reasoning=(
                    f"live_slots_full ({active_positions}/{max_live_slots}); "
                    "DeepSeek skipped"
                ),
                risk_factors=["live_slots_full_no_llm"],
            )
            record_candidate(
                symbol=symbol, exchange=exchange_name, stage="ai",
                direction=signal.direction, reason="live_slots_full_no_llm",
                action="reject",
            )
            return symbol, decision

        live_headroom = state.get("live_available_usdt")
        if not is_demo_trainer_state and live_headroom is not None:
            try:
                need_margin = float(
                    getattr(settings, "min_position_margin_usdt", 5.0) or 5.0
                )
                if float(live_headroom) < need_margin:
                    decision = AIGatekeeperDecision(
                        symbol=symbol, action="reject", confidence=1.0,
                        reasoning=(
                            f"insufficient_live_balance ({float(live_headroom):.2f} < "
                            f"{need_margin:.2f}); DeepSeek skipped"
                        ),
                        risk_factors=["live_balance_no_llm"],
                    )
                    record_candidate(
                        symbol=symbol, exchange=exchange_name, stage="ai",
                        direction=signal.direction, reason="live_balance_no_llm",
                        action="reject",
                    )
                    return symbol, decision
            except (TypeError, ValueError):
                pass

        # ---- Deterministic-first entry approval (zero DeepSeek cost) ----
        # Every deterministic gate above (market cap, trend/breakout, spread,
        # cooldown, slots, live balance, Qdrant RAG veto) has already passed.
        # There is no reason to spend tokens on a routine entry; approve it in
        # Python and keep the LLM strictly for emergency deadlocks.
        if not USE_LLM_FOR_ENTRIES:
            decision = AIGatekeeperDecision(
                symbol=symbol,
                action="approve",
                confidence=0.9,
                reasoning="deterministic gates passed; DeepSeek disabled for entries",
                risk_factors=["deterministic_entry_no_llm"],
                market_context=(
                    f"trend={structure['trend']}, momentum={structure['momentum']}, "
                    f"ADX={market_data.adx:.1f}"
                ),
            )
            record_candidate(
                symbol=symbol, exchange=exchange_name, stage="ai",
                direction=signal.direction, reason="deterministic_entry_no_llm",
                action="approve", confidence=0.9,
            )
            _LLM_DECISION_CACHE[cache_key] = (now_mono, decision)
            return symbol, decision

        rag_bullets = format_rag_bullets(rag_context, limit=3)
        prompt = f"""15m perp gatekeeper. Approve only a clean regime continuation.
{symbol} {side} entry={signal.entry_price:.6f} SL={signal.stop_loss:.6f} TP={signal.take_profit:.6f} RR={signal.risk_reward:.2f}
15m: close={market_data.closed_candle_close_15m:.6g} ema20={market_data.ema_20_15m:.6g} ema50={market_data.ema_50_15m:.6g} vwap={market_data.vwap_15m:.6g} adx={market_data.adx_15m:.1f} rsi={market_data.rsi_15m:.1f} bos={market_data.bias_15m_bos} vol={signal.volume_ratio:.2f}x
1h: close={market_data.closed_candle_close_1h:.6g} ema20={market_data.ema_20_1h:.6g} ema50={market_data.ema_50_1h:.6g} vwap={market_data.vwap_1h:.6g} adx={market_data.adx_1h:.1f} bias={market_data.bias_1h_trend}
5m={market_data.bias_5m_trend} change1h={market_data.change_1h_pct:+.2f}% atr%={market_data.atr_pct_15m:.2f}
RAG:
{rag_bullets}
REJECT if counter-trend, shorting a pump (change1h>+2%), no BOS, or RR<1.25.
JSON only: {{"action":"APPROVE"|"REJECT","confidence":0.85,"reason":"<12 words>"}}"""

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
            response = await _get_llm().ainvoke(prompt)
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
                reasoning=str(
                    decision_data.get("reasoning")
                    or decision_data.get("reason")
                    or ""
                ),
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
            if cache_ttl > 0:
                _LLM_DECISION_CACHE[cache_key] = (time.monotonic(), decision)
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
        session_agnostic=bool(getattr(settings, "micro_scalp_session_agnostic", True)),
    )
    
    for symbol in symbols:
        signal = breakout_signals.get(symbol)
        ai_decision = ai_decisions.get(symbol)
        market_data = market_data_dict.get(symbol)
        
        if not signal or not signal.confirmed:
            trade_decisions[symbol] = None
            continue

        from services.strategy_d_scalper import (
            BLOCKED_NON_STRATEGY_D,
            is_strategy_d_allowed,
            is_strategy_d_exclusive_enabled,
        )

        if is_strategy_d_exclusive_enabled(settings):
            sig_ok, sig_block = is_strategy_d_allowed(
                getattr(signal, "strategy_id", None) or state.get("strategy_id"),
                strategy=getattr(signal, "strategy", None) or getattr(signal, "setup_type", None),
                source=state.get("source"),
            )
            if not sig_ok:
                gate_logger.bind(symbol=symbol, reason=BLOCKED_NON_STRATEGY_D).warning(
                    "execution skip | {sym} reason={reason} strategy={st}",
                    sym=symbol,
                    reason=sig_block,
                    st=getattr(signal, "strategy_id", None) or getattr(signal, "setup_type", None),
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
                    error=sig_block,
                    exchange=exchange_name,
                    perp_ticker=symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
                )
                execution_results[symbol] = {"success": False, "error": sig_block}
                errors[symbol] = sig_block
                continue

        from services.risk_guards import evaluate_symbol_prefilter

        pf_res = evaluate_symbol_prefilter(
            symbol,
            side=getattr(signal, "direction", None) or getattr(signal, "side", None),
        )
        if not pf_res["approved"]:
            logger.info(
                "SYMBOL_HOUR_BLOCKLISTED | broker=%s | symbol=%s | hour_utc3=%02d:00 | remaining_min=%s | window=%s | reason=%s",
                str(exchange_name).upper(),
                pf_res["normalized_symbol"],
                int(pf_res.get("hour_utc3") or 0),
                pf_res.get("remaining_minutes", 0),
                pf_res.get("window", ""),
                pf_res["reason"],
            )
            trade_decisions[symbol] = None
            execution_results[symbol] = {"success": False, "error": str(pf_res["reason"])}
            errors[symbol] = str(pf_res["reason"])
            continue

        # CENTRAL STRATEGY BRAIN decision is evaluated at the final pre-dispatch
        # gate below, after the legacy policy/RAG/session rails have produced
        # their telemetry. The brain still has final ALLOW/SKIP authority.
        brain_decision = None

        # Single-source policy + Qdrant RAG gate: no LIVE entry path (scanner,
        # hunter, checkpoint replay) may bypass allowed_sides or a historical veto.
        # Authorized 1:1 DEMO practice trades (mode=DEMO, origin=lg_demo_trainer)
        # are allowed bidirectional practice even while LIVE is in standby.
        is_demo_trainer_exec = (
            str(state.get("mode") or "").strip().upper() == "DEMO"
            and str(state.get("origin") or "").strip().lower() == "lg_demo_trainer"
        )
        try:
            from services.strategy_policy import effective_allowed_sides, load_policy
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            policy = load_policy()
            side_policy = str(signal.direction).upper()
            if not is_demo_trainer_exec and side_policy not in set(
                effective_allowed_sides(policy, open_positions=active_positions)
            ):
                gate_logger.bind(symbol=symbol, reason="policy_side_blocked").warning(
                    "execution skip | {sym} reason=policy_side_blocked side={side}",
                    sym=symbol, side=side_policy,
                )
                trade_decisions[symbol] = TradeDecision(
                    symbol=symbol, direction=signal.direction,
                    entry_price=signal.entry_price, stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit, risk_reward=signal.risk_reward,
                    position_size_pct=0.0, quantity=0.0, signal=signal,
                    ai_decision=ai_decision, status="rejected",
                    error="policy_side_blocked",
                    exchange=exchange_name, perp_ticker=symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
                )
                continue
            rag_candidate = {
                "symbol": symbol,
                "side": side_policy,
                "strategy": getattr(signal, "setup_type", "mtf_regime_momentum"),
                "change_1h_pct": float(getattr(market_data, "change_1h_pct", 0.0) or 0.0),
                "atr_pct": float(getattr(market_data, "atr_pct_15m", 0.0) or 0.0),
                "market_regime_15m": getattr(market_data, "bias_15m_trend", "neutral"),
            }
            rag = await asyncio.to_thread(
                get_qdrant_rag_memory().retrieve_similar_experiences, rag_candidate
            ) if str(os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() not in {"0","false","no","off"} else {}
            if rag.get("rag_risk_veto"):
                gate_logger.bind(symbol=symbol, reason="RAG_HISTORICAL_VETO").warning(
                    "execution skip | {sym} reason=RAG_HISTORICAL_VETO details={d}",
                    sym=symbol, d=rag.get("veto_reasons"),
                )
                trade_decisions[symbol] = TradeDecision(
                    symbol=symbol, direction=signal.direction,
                    entry_price=signal.entry_price, stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit, risk_reward=signal.risk_reward,
                    position_size_pct=0.0, quantity=0.0, signal=signal,
                    ai_decision=ai_decision, status="rejected",
                    error=f"RAG_HISTORICAL_VETO: {rag.get('veto_reasons')}",
                    exchange=exchange_name, perp_ticker=symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
                )
                continue
        except Exception as policy_err:
            logger.debug(f"Policy/RAG gate warning for {symbol}: {policy_err}")

        # Post-SL lesson gate: hard-reject a side that recently stopped out in
        # the same structure (or is under a 60m symbol/side / direction lock).
        try:
            from services.post_sl_agent import get_post_sl_agent

            blocked, psl_reason = get_post_sl_agent().should_block(
                str(signal.direction).upper(), symbol, market_data
            )
            if blocked:
                gate_logger.bind(symbol=symbol, reason="BLOCKED_BY_POST_SL_LESSON").warning(
                    "execution skip | {sym} reason=BLOCKED_BY_POST_SL_LESSON details={d}",
                    sym=symbol, d=psl_reason,
                )
                trade_decisions[symbol] = TradeDecision(
                    symbol=symbol, direction=signal.direction,
                    entry_price=signal.entry_price, stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit, risk_reward=signal.risk_reward,
                    position_size_pct=0.0, quantity=0.0, signal=signal,
                    ai_decision=ai_decision, status="rejected",
                    error=f"BLOCKED_BY_POST_SL_LESSON: {psl_reason}",
                    exchange=exchange_name, perp_ticker=symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
                )
                continue
        except Exception as psl_err:
            logger.debug(f"post_sl gate skipped for {symbol}: {psl_err}")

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

        # ATR-calibrated stop and single 100% TP1, executed authoritatively at
        # order time so a stale checkpoint cannot restore fixed 6.5% brackets.
        if getattr(settings, "use_roi_sl_tp", True):
            try:
                lev = float(getattr(settings, "target_leverage", settings.default_leverage))
                atr_levels = atr_calibrated_levels(
                    entry_price=signal.entry_price,
                    direction=signal.direction,
                    atr_pct_15m=float(getattr(market_data, "atr_pct_15m", 0.0) or 0.0),
                    leverage=lev,
                    min_risk_reward=float(getattr(settings, "min_risk_reward", 1.25) or 0.0),
                )
                if atr_levels is None:
                    raise ValueError("atr_levels_unavailable")
                if opposing_swing_blocks_tp1(
                    direction=signal.direction,
                    entry_price=signal.entry_price,
                    tp1_price=atr_levels.tp1_price,
                    market_data=market_data,
                ):
                    logger.warning(
                        f"TP1 swing advisory {symbol}: opposing swing inside TP1; keeping aligned setup"
                    )
                signal.stop_loss = atr_levels.sl_price
                signal.take_profit = atr_levels.tp1_price
                signal.take_profit_1 = atr_levels.tp1_price
                signal.take_profit_2 = atr_levels.tp2_price
                signal.take_profit_3 = 0.0
                signal.breakeven_price = signal.entry_price
                if atr_levels.tp2_roi_pct > 0:
                    signal.risk_reward = (
                        0.5 * atr_levels.tp1_roi_pct + 0.5 * atr_levels.tp2_roi_pct
                    ) / max(atr_levels.sl_roi_pct, 1e-9)
                else:
                    signal.risk_reward = atr_levels.tp1_roi_pct / max(atr_levels.sl_roi_pct, 1e-9)
                if atr_levels.sl_price_pct >= (0.90 / max(1.0, lev)):
                    raise ValueError("sl_distance_exceeds_liquidation_safety")
                if float(signal.risk_reward) < float(getattr(settings, "min_risk_reward", 1.5)) - 1e-9:
                    raise ValueError(
                        f"risk_reward={signal.risk_reward:.2f} below minimum "
                        f"{float(getattr(settings, 'min_risk_reward', 1.5)):.2f}"
                    )
                logger.info(
                    f"ATR SL/TP applied {symbol}: ATR15m={atr_levels.atr_pct_15m:.2f}% "
                    f"SL={atr_levels.sl_price:.8g} ({atr_levels.sl_roi_pct:.1f}% ROI) "
                    f"TP1={atr_levels.tp1_price:.8g} ({atr_levels.tp1_roi_pct:.1f}% ROI) TP2=disabled"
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

        # Small-balance LIVE+DEMO sizing envelope: $2.20-$2.50 margin ($11-$12.50
        # notional at 5x isolated) unless overridden in Settings.
        target_lev_cap = max(1, int(getattr(settings, "target_leverage", 5)))
        broker_min_margin = max(
            1.0, float(getattr(settings, "min_position_margin_usdt", 2.2) or 2.2)
        )
        broker_max_margin = max(
            broker_min_margin,
            float(getattr(settings, "max_position_margin_usdt", 2.5) or 2.5),
        )
        broker_min_notional = max(
            broker_min_margin * target_lev_cap,
            float(
                getattr(
                    settings,
                    "min_position_notional_usd",
                    broker_min_margin * target_lev_cap,
                )
                or (broker_min_margin * target_lev_cap)
            ),
        )

        # Optional per-position notional cap (disabled by default: the receiver's
        # 25%-of-target-balance sizing is authoritative).
        try:
            max_notional = float(getattr(settings, "max_position_notional_usd", 250.0) or 0.0)
            max_margin_cap = broker_max_margin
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

        # Minimum meaningful position floor (OKX: 3.50 * 5 = 17.50 notional).
        try:
            target_lev = target_lev_cap
            min_margin = broker_min_margin
            min_notional = broker_min_notional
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
                max_used_margin = min(
                    float(settings.max_total_margin_pct) * float(total_balance),
                    broker_max_margin,
                )
                new_margin = (quantity * signal.entry_price) / leverage
                if used_margin + new_margin > max_used_margin:
                    headroom = max(0.0, max_used_margin - used_margin)
                    new_notional = headroom * leverage
                    if headroom <= 0 or new_notional < broker_min_notional:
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

        # ---- CENTRAL STRATEGY BRAIN: final pre-dispatch authority --------
        # Everything above is deterministic execution hygiene. The brain has
        # the final word on whether this position is opened, using the live
        # hot-reloaded policy (regime, side alignment, chase, per-symbol SL
        # cooldown, session weighting). DEMO 1:1 practice remains permissive.
        if not is_demo_trainer_exec:
            try:
                brain_decision = get_strategy_brain().evaluate(
                    build_context_from_market_data(
                        symbol,
                        signal.direction,
                        market_data,
                        entry_price=float(getattr(signal, "entry_price", 0.0) or 0.0),
                        trigger_price=float(getattr(signal, "breakout_price", 0.0) or 0.0),
                        setup_type=str(getattr(signal, "setup_type", "") or ""),
                        broker=exchange_name,
                    )
                )
                if not brain_decision.allowed:
                    gate_logger.bind(symbol=symbol, reason="strategy_brain_skip").info(
                        "execution skip | {sym} reason={reason} mode={mode}",
                        sym=symbol,
                        reason=brain_decision.reason,
                        mode=brain_decision.mode,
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
                        error=f"STRATEGY_BRAIN_SKIP: {brain_decision.reason}",
                        exchange=exchange_name,
                        perp_ticker=symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
                    )
                    continue
            except Exception as brain_err:
                logger.debug("StrategyBrain final gate skipped for %s: %s", symbol, brain_err)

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
        if os.getenv("MTF_FIXED_SL_TP_ENABLED", "true").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            single_tp = False
            tp1_close, tp2_close = 0.50, 0.50
        else:
            try:
                from services.strategy_policy import policy_get

                single_tp = bool(policy_get("single_tp_only", False))
                tp1_close = float(policy_get("tp1_close_pct", 0.50) or 0.50)
                tp2_close = float(policy_get("tp2_close_pct", 0.50) or 0.50)
            except Exception:
                single_tp = False
                tp1_close, tp2_close = 0.50, 0.50
        if single_tp:
            tp2_px = 0.0
            tp3_px = 0.0
            tp_shares = [1.0, 0.0, 0.0]
        else:
            tp2_px = signal.take_profit_2 or tiers.tp2
            tp3_px = 0.0
            tp_shares = [tp1_close, tp2_close, 0.0]
        # Pull TPs closer to entry for fast 5m scalps (default 0.85x distance).
        tp_factor = float(getattr(settings, "tp_pullback_factor", 1.0) or 1.0)
        if 0 < tp_factor < 1 and signal.entry_price > 0:
            tp1_px = signal.entry_price + (tp1_px - signal.entry_price) * tp_factor
        be_px = signal.breakeven_price or tiers.breakeven_price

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
        from services.strategy_d_scalper import (
            is_core_two_strategy_allowed,
            is_strict_two_strategy_whitelist_enabled,
        )

        if is_strict_two_strategy_whitelist_enabled(settings):
            core_ok, core_reason = is_core_two_strategy_allowed(
                payload.get("strategy_id"),
                strategy=payload.get("strategy"),
                source=payload.get("source"),
            )
            if not core_ok:
                gate_logger.bind(symbol=symbol, reason=core_reason).info(
                    "execution skip | {sym} reason={reason} strategy={strat}",
                    sym=symbol,
                    reason=core_reason,
                    strat=payload.get("strategy_id") or payload.get("strategy"),
                )
                trade_decision.status = "rejected"
                trade_decision.error = core_reason
                trade_decisions[symbol] = trade_decision
                continue
        if brain_decision is not None:
            payload["brain_mode"] = brain_decision.mode
            payload["brain_size_multiplier"] = brain_decision.size_multiplier
            payload["brain_require_stronger_setup"] = brain_decision.require_stronger_setup
            payload["brain_decision_reason"] = brain_decision.reason
            payload["brain_policy_version"] = brain_decision.policy_version
            payload["brain_session"] = brain_decision.session
            metadata_payload = payload.get("metadata")
            if isinstance(metadata_payload, dict):
                metadata_payload["brain"] = {
                    "mode": brain_decision.mode,
                    "size_multiplier": brain_decision.size_multiplier,
                    "require_stronger_setup": brain_decision.require_stronger_setup,
                    "reason": brain_decision.reason,
                    "policy_version": brain_decision.policy_version,
                    "session": brain_decision.session,
                }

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
            # Count in-flight dispatches too, otherwise two concurrent
            # approvals can both see the same pre-entry count and overshoot.
            if live_open + _PENDING_ENTRIES >= settings.max_concurrent_positions:
                gate_logger.bind(symbol=symbol, reason="max_positions").info(
                    "execution skip | {sym} reason=max_positions open={open}",
                    sym=symbol, open=live_open + _PENDING_ENTRIES,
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


# --- Multi-agent A2A nodes -------------------------------------------------
# These wrap the A2A orchestrator so the graph can run a three-stage
# pre-trade -> execution -> post-trade loop. All calls degrade to safe local
# behaviour when the agents are not configured/reachable.

_A2A_REGISTRY: AgentRegistry | None = None
_A2A_REGISTRY_LOCK = asyncio.Lock()


async def _get_a2a_registry() -> AgentRegistry | None:
    """Lazily build the A2A registry; return None when agents are not configured."""
    global _A2A_REGISTRY
    if _A2A_REGISTRY is not None:
        return _A2A_REGISTRY
    async with _A2A_REGISTRY_LOCK:
        if _A2A_REGISTRY is None:
            try:
                _A2A_REGISTRY = build_a2a_registry(get_settings())
            except Exception as exc:  # missing tokens/urls -> stay local-only
                logger.debug("A2A registry unavailable, using local guard: %s", exc)
                return None
    return _A2A_REGISTRY


def _first_executable_signal(state: CoinMonitorState):
    """Return (symbol, signal, market_data) for the first executable signal."""
    signals = state.get("breakout_signals", {}) or {}
    decisions = state.get("ai_decisions", {}) or {}
    market = state.get("market_data", {}) or {}
    for symbol, signal in signals.items():
        if not signal or not getattr(signal, "confirmed", False):
            continue
        decision = decisions.get(symbol)
        if decision is not None and getattr(decision, "action", "") == "reject":
            continue
        return symbol, signal, market.get(symbol)
    return None, None, None


async def agy_pretrade_gate_node(state: CoinMonitorState) -> Command:
    """Pre-trade microstructure consult with ``agy`` (1.2s hard timeout)."""
    symbol, signal, market_data = _first_executable_signal(state)
    if symbol is None or signal is None:
        return update_bulk_state(state, pretrade_decision={})

    registry = await _get_a2a_registry()
    if registry is None:
        return update_bulk_state(state, pretrade_decision={symbol: "APPROVE"})

    settings = get_settings()
    candidate = {
        "symbol": symbol,
        "side": str(getattr(signal, "direction", "LONG")).upper(),
        "timeframe": "15m",
        "spread_pct": float(getattr(market_data, "spread_pct", 0.0) or 0.0),
        "wick_ratio": float(getattr(signal, "wick_ratio", 0.0) or 0.0),
        "atr_pct": float(getattr(market_data, "atr_pct_15m", 0.0) or 0.0),
        "ema20_distance": float(getattr(market_data, "ema20_distance_pct", 0.0) or 0.0),
        "leverage": int(getattr(settings, "target_leverage", 5)),
        "margin_usdt": float(getattr(settings, "min_position_margin_usdt", 5.0) or 5.0),
        "sl_roi_pct": float(getattr(settings, "sl_roi_pct", 0.088) or 0.088),
        "tp1_roi_pct": (
            0.0
            if bool(getattr(settings, "disable_native_tp_orders", True))
            else float(getattr(settings, "tp1_roi_pct", 0.08) or 0.08)
        ),
        "tp2_roi_pct": (
            0.0
            if bool(getattr(settings, "disable_native_tp_orders", True))
            else float(getattr(settings, "tp2_roi_pct", 0.12) or 0.12)
        ),
    }

    try:
        response = await registry.consult_agy_pretrade(candidate)
    except Exception as exc:  # never block a valid scalp on agent failure
        logger.warning("AGY pre-trade consult failed for %s: %s", symbol, exc)
        return update_bulk_state(state, pretrade_decision={symbol: "APPROVE"})

    decision = str(getattr(response, "decision", "APPROVE")).upper()
    logger.info(
        "AGY pre-trade %s=%s confidence=%.2f reason=%s",
        symbol, decision, float(getattr(response, "confidence", 0.0) or 0.0),
        getattr(response, "reason", ""),
    )
    return update_bulk_state(state, pretrade_decision={symbol: decision})


async def opencode_anomaly_node(state: CoinMonitorState) -> Command:
    """Escalate an execution/SL-attachment anomaly to ``opencode`` (120s)."""
    if not state.get("execution_anomaly", False):
        return update_bulk_state(state)

    registry = await _get_a2a_registry()
    if registry is None:
        return update_bulk_state(state)

    anomaly_context = {
        "thread_id": state.get("thread_id", ""),
        "exchange": state.get("exchange", ""),
        "errors": dict(state.get("errors", {}) or {}),
        "execution_results": {
            k: v for k, v in (state.get("execution_results", {}) or {}).items()
        },
    }
    try:
        resp = await registry.escalate_opencode_anomaly(anomaly_context)
        logger.warning(
            "OpenCode anomaly severity=%s pause=%s root_cause=%s",
            getattr(resp, "severity", "?"),
            getattr(resp, "requires_pause", False),
            getattr(resp, "root_cause", ""),
        )
    except Exception as exc:
        logger.warning("OpenCode anomaly escalation failed: %s", exc)
    return update_bulk_state(state)


async def hermes_posttrade_evaluator_node(state: CoinMonitorState) -> Command:
    """Fire-and-forget post-trade evaluation with ``hermes``."""
    registry = await _get_a2a_registry()
    if registry is None:
        return update_bulk_state(state)

    results = state.get("execution_results", {}) or {}
    if not results:
        return update_bulk_state(state)

    # Evaluate the most recently recorded execution, if it looks closed.
    for symbol, payload in results.items():
        if not isinstance(payload, dict):
            continue
        closed_trade = {
            "symbol": symbol,
            "side": str(payload.get("side", "LONG")),
            "entry_price": float(payload.get("entry_price", 0.0) or 0.0),
            "exit_price": float(payload.get("exit_price", 0.0) or 0.0),
            "pnl_usdt": float(payload.get("pnl_usdt", 0.0) or 0.0),
            "fees_usdt": float(payload.get("fees_usdt", 0.0) or 0.0),
            "exit_reason": str(payload.get("exit_reason", "Manual")),
            "held_seconds": float(payload.get("held_seconds", 0.0) or 0.0),
        }
        try:
            await registry.delegate_hermes_posttrade(closed_trade, {})
        except Exception as exc:
            logger.debug("Hermes post-trade evaluation failed for %s: %s", symbol, exc)
        break
    return update_bulk_state(state)

# --- Node: position_checker (queue consumer + 60s lifecycle enforcer) ---
async def position_checker_node(state: CoinMonitorState) -> CoinMonitorState:
    """Pop ready orders, enforce the lifetime exit, never stay flat-idle."""
    settings = get_settings()
    if not bool(getattr(settings, "position_checker_enabled", True)):
        return update_bulk_state(state)

    try:
        import asyncio

        from services.position_checker import get_position_checker

        checker = get_position_checker(settings=settings)
        payload = await asyncio.wait_for(
            checker.check(trigger="graph_cycle"),
            timeout=max(
                1.0,
                float(
                    getattr(settings, "position_checker_cycle_timeout_seconds", 15.0)
                    or 15.0
                ),
            ),
        )
    except Exception as exc:
        logger.warning("POSITION_CHECKER node error: %s", exc)
        return update_bulk_state(state)

    open_count = int(payload.get("open_count") or 0)
    minimum = max(1, int(getattr(settings, "min_open_positions", 5) or 5))
    if open_count < minimum:
        # A closed slot must be reusable immediately: purge in-memory
        # entry/idempotency/scan locks (never exchange SL/TP or open positions).
        try:
            from services.risk_guards import clear_entry_inflight_locks

            clear_entry_inflight_locks()
        except Exception as exc:
            logger.debug("POSITION_CHECKER lock purge skipped: %s", exc)

    new_state = state.copy()
    new_state["position_checker_status"] = payload
    new_state["position_checker_open_count"] = open_count
    new_state["position_checker_action"] = str(payload.get("action") or "NONE")
    new_state["position_checker_llm_recovery"] = str(payload.get("llm_recovery") or "")
    return new_state


# --- Node: manage_positions (>= MIN_OPEN_POSITIONS) ---------------
async def manage_positions_node(state: CoinMonitorState) -> CoinMonitorState:
    """Fast monitoring pass when the book is already at/above the floor.

    The always-on 1s reaper and 1s guardian are the real exit enforcers; this
    node gives the graph an explicit monitoring hop instead of re-running the
    entry scanner on a full book. Errors never break the loop.
    """
    try:
        import asyncio

        from services.live_position_guardian import get_live_position_guardian

        guardian = await get_live_position_guardian(settings=get_settings())
        await asyncio.wait_for(guardian.tick(), timeout=5.0)
    except Exception as exc:
        logger.debug("MANAGE_POSITIONS guardian hop skipped: %s", exc)
    return update_bulk_state(state)


# --- Node: order_list (deterministic-first ready-order queue producer) ---
async def order_list_node(state: CoinMonitorState) -> CoinMonitorState:
    """Refresh the ``vibte:order_list_queue`` with ranked ready orders."""
    settings = get_settings()
    if not bool(getattr(settings, "order_list_enabled", True)):
        return update_bulk_state(state)

    try:
        from services.order_list_producer import get_order_list_producer

        producer = get_order_list_producer(settings=settings)
        payload = await producer.refresh()
    except Exception as exc:
        logger.warning("ORDER_LIST node error: %s", exc)
        return update_bulk_state(state)

    new_state = state.copy()
    new_state["order_list_status"] = payload
    new_state["order_list_depth"] = int(payload.get("depth") or 0)
    new_state["order_list_llm_status"] = str(payload.get("llm_status") or "")
    return new_state


async def strategy_d_session_monitor_node(
    state: CoinMonitorState, *, gateway: Any | None = None
) -> CoinMonitorState:
    """Tick StrategyDSessionManager across all active Strategy D sessions."""
    import time as _t

    from services.live_position_guardian import ReceiverGateway
    from services.market_service import get_market_service
    from services.strategy_d_session_manager import get_strategy_d_session_manager

    settings = get_settings()
    if gateway is None and not bool(
        getattr(settings, "adaptive_position_checker_enabled", False)
    ):
        new_state = state.copy()
        new_state["strategy_d_active_sessions"] = []
        new_state["strategy_d_session_actions"] = []
        return new_state
    mgr = get_strategy_d_session_manager()
    owns_gateway = gateway is None
    gw = gateway if gateway is not None else ReceiverGateway(settings=settings)
    live_positions: list[dict[str, Any]] | None = None
    try:
        try:
            live_positions = list(await gw.list_live_positions())
        except Exception as exc:
            logger.warning("STRATEGY_D_SESSION_LIVE_FETCH_ERROR: %s", exc)
            live_positions = None
    finally:
        if owns_gateway:
            await gw.close()

    actions: list[dict[str, Any]] = []
    try:
        ms = await get_market_service()
        actions = await mgr.tick_all(
            _t.time(),
            market_service=ms,
            live_positions=live_positions,
        )
    except Exception as exc:
        logger.warning("STRATEGY_D_SESSION_MONITOR_NODE_ERROR: %s", exc)

    new_state = state.copy()
    new_state["strategy_d_active_sessions"] = mgr.list_active_sessions()
    new_state["strategy_d_session_actions"] = actions
    return new_state


async def strategy_d_position_session_node(
    state: CoinMonitorState,
    *,
    session_id: str,
    gateway: Any | None = None,
    advisor: Any | None = None,
    live_positions: list[dict[str, Any]] | None = None,
) -> CoinMonitorState:
    """Tick exactly one Strategy D position session (dedicated 1s LangGraph node).

    Each open position owns a ``session_id`` of the form
    ``{broker}:{symbol}:{order_id}`` and is advanced by its own node invocation.
    The node is deliberately isolated: a slow exchange call for one symbol can
    never delay the exit of another, and the DeepSeek advisor is only used to
    soften a *soft* exit (hard stops always execute).
    """
    import time as _t

    from services.live_position_guardian import ReceiverGateway
    from services.market_service import get_market_service
    from services.strategy_d_session_manager import get_strategy_d_session_manager

    settings = get_settings()
    if gateway is None and not bool(
        getattr(settings, "adaptive_position_checker_enabled", False)
    ):
        new_state = state.copy()
        new_state["strategy_d_active_sessions"] = []
        new_state["strategy_d_session_actions"] = []
        return new_state
    mgr = get_strategy_d_session_manager()
    owns_gateway = gateway is None
    gw = gateway if gateway is not None else ReceiverGateway(settings=settings)
    if live_positions is None:
        try:
            try:
                live_positions = list(await gw.list_live_positions())
            except Exception as exc:
                logger.warning(
                    "STRATEGY_D_POSITION_LIVE_FETCH_ERROR | session=%s | %s", session_id, exc
                )
                live_positions = None
        finally:
            if owns_gateway:
                await gw.close()
    elif owns_gateway:
        await gw.close()

    if advisor is None:
        try:
            from services.strategy_d_exit_advisor import StrategyDExitAdvisor

            advisor = StrategyDExitAdvisor(settings=settings)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("STRATEGY_D_EXIT_ADVISOR_INIT_FAILED: %s", exc)
            advisor = None

    actions: list[dict[str, Any]] = []
    try:
        ms = await get_market_service()
        actions = await mgr.tick_one(
            session_id,
            _t.time(),
            market_service=ms,
            live_positions=live_positions,
            advisor=advisor,
        )
    except Exception as exc:
        logger.warning(
            "STRATEGY_D_POSITION_SESSION_NODE_ERROR | session=%s | %s", session_id, exc
        )

    for action in actions:
        try:
            logger.info(
                "STRATEGY_D_POSITION_ACTION | session=%s action=%s status=%s reason=%s",
                action.get("session_id"),
                action.get("action"),
                action.get("status"),
                action.get("reason"),
            )
        except Exception:
            pass

    new_state = state.copy()
    new_state["strategy_d_active_sessions"] = mgr.list_active_sessions()
    new_state["strategy_d_session_actions"] = actions
    return new_state
