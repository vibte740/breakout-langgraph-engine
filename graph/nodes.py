"""LangGraph nodes for the breakout trading workflow."""
import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Any

from langchain_openai import ChatOpenAI
from langgraph.types import Command
from loguru import logger as gate_logger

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
from services.market_service import MarketService, get_market_service
from services.strategy_service import StrategyService, create_strategy_service
from services.webhook_service import WebhookService, get_webhook_service

logger = logging.getLogger(__name__)


# --- Node: Fetch Market Data ---
async def fetch_market_data_node(state: CoinMonitorState) -> Command:
    """Fetch OHLCV and compute indicators for all symbols."""
    settings = get_settings()
    symbols = state["symbols"]
    
    logger.info(f"Fetching market data for {len(symbols)} symbols")
    
    market_service = await get_market_service()
    strategy_service = create_strategy_service(settings)
    
    # Confirmation candles are not consumed by confirm_breakout (price-hold only),
    # so skip the 15m fetch entirely and halve exchange round-trips.
    ohlcv_data = await market_service.fetch_all_market_data(
        symbols=symbols,
        primary_tf=settings.primary_timeframe,
        confirm_tf=None,
        limit=120,
    )
    
    market_data_dict = {}
    errors = {}
    
    for symbol in symbols:
        primary_ohlcv, _ = ohlcv_data.get(symbol, ([], []))
        
        if not primary_ohlcv:
            errors[symbol] = "No OHLCV data returned"
            market_data_dict[symbol] = None
            continue
        
        # Convert to DataFrame and evaluate closed candles only
        primary_df = market_service.ohlcv_to_dataframe(primary_ohlcv)
        if settings.use_closed_candles and len(primary_df) > 1:
            primary_df = primary_df.iloc[:-1]
        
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
        
        # Build MarketData object
        current_price = primary_df["close"].iloc[-1]
        
        ohlcv_list = [
            OHLCV(
                timestamp=int(row.name.timestamp() * 1000),
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
            )
            for _, row in primary_df.tail(20).iterrows()
        ]
        
        market_data_dict[symbol] = MarketData(
            symbol=symbol,
            timeframe=settings.primary_timeframe,
            ohlcv=ohlcv_list,
            current_price=float(current_price),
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
    
    breakout_signals = {}
    errors = dict(state.get("errors", {}))
    
    for symbol in symbols:
        market_data = market_data_dict.get(symbol)
        if not market_data:
            breakout_signals[symbol] = None
            continue
        
        # --- Step 1: Donchian channel breakout (existing logic) ---
        diagnostics: dict[str, Any] = {}
        signal = strategy_service.detect_breakout(market_data, diagnostics=diagnostics)
        
        # --- Step 2: If no Donchian breakout, try CM_MacD_Ult_MTF ---
        if not signal:
            macd_diags: dict[str, Any] = {}
            macd_signal = strategy_service.detect_macd_breakout(market_data, diagnostics=macd_diags)
            if macd_signal:
                # Log why Donchian didn't pass but MACD did
                gate_logger.bind(symbol=symbol, reason="macd_fallback").info(
                    "macd fallback | {sym} reason={reason} macd={macd:.3f} signal={signal:.3f} hist={hist:.3f}",
                    sym=symbol, reason=macd_diags.get("reason", "none"),
                    macd=macd_diags.get("macd", 0.0),
                    signal=macd_diags.get("signal", 0.0),
                    hist=macd_diags.get("hist", 0.0),
                )
                signal = macd_signal
            else:
                # Combine reasons for transparent logging
                skip_reason = diagnostics.get("reason", "no_breakout")
                macd_skip = macd_diags.get("reason", "")
                if macd_skip:
                    gate_logger.bind(symbol=symbol, reason="macd_skip").debug(
                        "macd skip | {sym} donchian_reason={don} macd_reason={macd}",
                        sym=symbol, don=skip_reason, macd=macd_skip,
                    )
                else:
                    gate_logger.bind(symbol=symbol, reason=skip_reason).debug(
                        "entry skip | {sym} reason={reason} vol={vol:.2f}x",
                        sym=symbol, reason=skip_reason, vol=diagnostics.get("volume_ratio", 0.0),
                    )
        
        if signal:
            # Confirm on higher timeframe
            signal = strategy_service.confirm_breakout(signal, market_data)
            gate_logger.bind(symbol=symbol, reason="pass").info(
                "entry pass | {sym} {dir} vol={vol:.2f}x rr={rr:.2f} confirmed={conf}",
                sym=symbol, dir=signal.direction.upper(),
                vol=signal.volume_ratio, rr=signal.risk_reward, conf=signal.confirmed,
            )
            logger.info(
                f"Breakout detected: {symbol} {signal.direction.upper()} "
                f"entry={signal.entry_price:.4f} SL={signal.stop_loss:.4f} "
                f"TP={signal.take_profit:.4f} RR={signal.risk_reward:.2f} "
                f"confirmed={signal.confirmed} vol_ratio={signal.volume_ratio:.2f}"
            )
        else:
            reason = diagnostics.get("reason", "no_breakout")
            gate_logger.bind(symbol=symbol, reason=reason).debug(
                "entry skip | {sym} reason={reason} vol={vol:.2f}x",
                sym=symbol, reason=reason, vol=diagnostics.get("volume_ratio", 0.0),
            )
        
        breakout_signals[symbol] = signal
    
    return update_bulk_state(
        state,
        breakout_signals=breakout_signals,
        errors=errors,
    )


# --- Node: AI Gatekeeper ---
async def ai_gatekeeper_node(state: CoinMonitorState) -> Command:
    """AI Gatekeeper: filter fakeouts using LLM via OpenRouter."""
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
    
    # Initialize LLM
    llm = ChatOpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        model=settings.openrouter_model,
        temperature=0.0,
        max_tokens=500,
        timeout=settings.openrouter_timeout,
    )
    
    ai_decisions = {}
    gate = asyncio.Semaphore(settings.ai_gatekeeper_max_concurrency)
    strategy = StrategyService()

    async def _evaluate(symbol: str, signal: Any) -> tuple[str, AIGatekeeperDecision | None]:
        market_data = market_data_dict.get(symbol)
        if not market_data:
            return symbol, None
        
        # Build prompt for AI gatekeeper
        structure = strategy.evaluate_market_structure(market_data)
        
        prompt = f"""You are a high-frequency breakout filter. Analyze this potential trade and respond with JSON only.

SYMBOL: {symbol}
DIRECTION: {signal.direction.upper()}
ENTRY: {signal.entry_price:.6f}
BREAKOUT LEVEL: {signal.breakout_price:.6f}
BREAKOUT STRENGTH: {signal.breakout_strength:.2f} ATR
VOLUME RATIO: {signal.volume_ratio:.2f}x avg
ATR: {signal.atr:.6f} ({signal.atr_pct:.2f}%)
STOP LOSS: {signal.stop_loss:.6f}
TAKE PROFIT: {signal.take_profit:.6f}
RISK:REWARD: {signal.risk_reward:.2f}

MARKET STRUCTURE:
- Trend: {structure['trend']} (ADX: {market_data.adx:.1f})
- Momentum: {structure['momentum']} (RSI: {market_data.rsi:.1f})
- Price vs EMA20: {structure['price_vs_ema20_pct']:.2f}%
- Price vs EMA50: {structure['price_vs_ema50_pct']:.2f}%

TASK: Identify if this is a LIQUIDITY TRAP / FAKEOUT. Consider:
1. Breakout strength vs ATR (weak breakouts < 0.5 ATR often fail)
2. Volume quality (spike on low liquidity = trap)
3. RSI extremes (>70 long / <30 short = exhaustion)
4. Trend alignment (counter-trend breakouts = higher failure)
5. ADX < 20 (no trend = chop/fakeout risk)
6. Distance to key levels (near resistance/support = rejection risk)

RESPOND WITH EXACT JSON:
{{"action": "approve|reject|defer", "confidence": 0.0-1.0, "reasoning": "brief", "risk_factors": ["factor1", "factor2"]}}"""

        try:
            response = await llm.ainvoke(prompt)
            content = response.content.strip()
            
            # Parse JSON from response
            decision_data = json.loads(content)
            
            decision = AIGatekeeperDecision(
                symbol=symbol,
                action=decision_data.get("action", "reject"),
                confidence=float(decision_data.get("confidence", 0.0)),
                reasoning=decision_data.get("reasoning", ""),
                risk_factors=decision_data.get("risk_factors", []),
                market_context=f"trend={structure['trend']}, momentum={structure['momentum']}, ADX={market_data.adx:.1f}",
            )
            
            logger.info(
                f"AI Gatekeeper {symbol}: {decision.action.upper()} "
                f"(confidence={decision.confidence:.2f}) - {decision.reasoning}"
            )
            return symbol, decision
            
        except Exception as e:
            logger.error(f"AI Gatekeeper error for {symbol}: {e}")
            return symbol, AIGatekeeperDecision(
                symbol=symbol,
                action="reject",
                confidence=0.0,
                reasoning=f"AI error: {str(e)}",
                risk_factors=["ai_unavailable"],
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
    # in-process monitor to keep the global max-position cap honest.
    try:
        from services.position_monitor_service import get_position_monitor
        active_positions = max(active_positions, len(get_position_monitor().active_positions))
    except Exception:
        pass
    last_dispatch_ts = dict(state.get("last_webhook_dispatch_ts", {}))
    last_direction = dict(state.get("last_breakout_direction", {}))
    thread_id = state.get("thread_id", "")
    exchange_name = state.get("exchange", settings.exchange_id)
    now_ts = time.time()
    
    for symbol in symbols:
        signal = breakout_signals.get(symbol)
        ai_decision = ai_decisions.get(symbol)
        market_data = market_data_dict.get(symbol)
        
        if not signal or not signal.confirmed:
            trade_decisions[symbol] = None
            continue
        
        # Check AI gatekeeper decision
        if not ai_decision or ai_decision.action != "approve":
            reason = ai_decision.reasoning if ai_decision else "No breakout signal"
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
                leverage=settings.default_leverage,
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
            leverage=settings.default_leverage,
            margin_mode=settings.margin_mode,
        )

        # Immediately dispatch PERPETUAL signal to WEBHOOK_URL
        payload = trade_decision.to_webhook_payload()
        result = await webhook_service.send_signal(payload)

        if result.get("success"):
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

            # Send complete POSITION_OPENED JSON payload to Telegram (non-blocking)
            # Only when the webhook succeeded / trade executed (skip rejections to avoid spam).
            try:
                from services.telegram_service import get_telegram_service
                mode_label = "DEMO" if (settings.demo_only or settings.exchange_sandbox) else "LIVE"
                opened_payload = trade_decision.to_opened_position_payload(
                    mode=mode_label,
                    webhook_result=result,
                )
                tg_svc = await get_telegram_service()
                if result.get("success"):
                    await tg_svc.send_position_opened(opened_payload)
            except Exception as tg_err:
                logger.warning(f"Telegram POSITION_OPENED alert error (non-blocking): {tg_err}")

            logger.info(
                f"PERPETUAL TRADE EXECUTED [{thread_id}]: {exchange_name} {perp_ticker} "
                f"{signal.direction.upper()} qty={quantity:.6f} "
                f"SL={trade_decision.stop_loss:.4f} TP1={tp1_px:.4f} TP2={tp2_px:.4f} TP3={tp3_px:.4f}"
            )
            active_positions += 1
        else:
            trade_decision.status = "failed"
            trade_decision.error = result.get("error", "Webhook failed")
            logger.error(f"TRADE FAILED [{thread_id}]: {perp_ticker} - {trade_decision.error}")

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