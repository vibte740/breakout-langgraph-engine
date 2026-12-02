"""LangGraph nodes for the breakout trading workflow."""
import asyncio
import logging
import time
from datetime import datetime
from typing import Any

from langchain_openai import ChatOpenAI
from langgraph.types import Command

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
    
    # Fetch OHLCV for all symbols concurrently
    ohlcv_data = await market_service.fetch_all_market_data(
        symbols=symbols,
        primary_tf=settings.primary_timeframe,
        confirm_tf=settings.confirmation_timeframe,
        limit=100,
    )
    
    market_data_dict = {}
    errors = {}
    
    for symbol in symbols:
        primary_ohlcv, confirm_ohlcv = ohlcv_data.get(symbol, ([], []))
        
        if not primary_ohlcv:
            errors[symbol] = "No OHLCV data returned"
            market_data_dict[symbol] = None
            continue
        
        # Convert to DataFrame and calculate indicators
        primary_df = market_service.ohlcv_to_dataframe(primary_ohlcv)
        confirm_df = market_service.ohlcv_to_dataframe(confirm_ohlcv)
        
        if primary_df.empty:
            errors[symbol] = "Empty primary timeframe data"
            market_data_dict[symbol] = None
            continue
        
        indicators = market_service.calculate_indicators(
            primary_df, 
            atr_period=settings.atr_period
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
        
        # Detect breakout
        signal = strategy_service.detect_breakout(market_data)
        
        if signal:
            # Confirm on higher timeframe
            signal = strategy_service.confirm_breakout(signal, market_data)
            logger.info(
                f"Breakout detected: {symbol} {signal.direction.upper()} "
                f"entry={signal.entry_price:.4f} SL={signal.stop_loss:.4f} "
                f"TP={signal.take_profit:.4f} RR={signal.risk_reward:.2f} "
                f"confirmed={signal.confirmed} vol_ratio={signal.volume_ratio:.2f}"
            )
        else:
            logger.debug(f"No breakout for {symbol}")
        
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
    
    for symbol, signal in candidates.items():
        market_data = market_data_dict.get(symbol)
        if not market_data:
            continue
        
        # Build prompt for AI gatekeeper
        structure = StrategyService().evaluate_market_structure(market_data)
        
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
            import json
            decision_data = json.loads(content)
            
            ai_decisions[symbol] = AIGatekeeperDecision(
                symbol=symbol,
                action=decision_data.get("action", "reject"),
                confidence=float(decision_data.get("confidence", 0.0)),
                reasoning=decision_data.get("reasoning", ""),
                risk_factors=decision_data.get("risk_factors", []),
                market_context=f"trend={structure['trend']}, momentum={structure['momentum']}, ADX={market_data.adx:.1f}",
            )
            
            logger.info(
                f"AI Gatekeeper {symbol}: {ai_decisions[symbol].action.upper()} "
                f"(confidence={ai_decisions[symbol].confidence:.2f}) - {ai_decisions[symbol].reasoning}"
            )
            
        except Exception as e:
            logger.error(f"AI Gatekeeper error for {symbol}: {e}")
            ai_decisions[symbol] = AIGatekeeperDecision(
                symbol=symbol,
                action="reject",
                confidence=0.0,
                reasoning=f"AI error: {str(e)}",
                risk_factors=["ai_unavailable"],
            )
    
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
            continue
        
        # Check position limit
        if active_positions >= settings.max_concurrent_positions:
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

        # Check per-coin thread_id cooldown to prevent duplicate webhook dispatches
        prev_ts = float(last_dispatch_ts.get(symbol, 0.0))
        prev_dir = last_direction.get(symbol, "")
        elapsed = now_ts - prev_ts
        if prev_ts > 0 and prev_dir == signal.direction and elapsed < settings.webhook_cooldown_seconds:
            remaining = settings.webhook_cooldown_seconds - elapsed
            logger.info(
                f"COOLDOWN SKIP [{thread_id}]: {perp_ticker} {signal.direction.upper()} "
                f"({remaining:.0f}s remaining)"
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

        # Create approved perpetual trade decision
        trade_decision = TradeDecision(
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
            logger.info(
                f"PERPETUAL TRADE EXECUTED [{thread_id}]: {exchange_name} {perp_ticker} "
                f"{signal.direction.upper()} qty={quantity:.6f}"
            )
        else:
            trade_decision.status = "failed"
            trade_decision.error = result.get("error", "Webhook failed")
            logger.error(f"TRADE FAILED [{thread_id}]: {perp_ticker} - {trade_decision.error}")

        trade_decisions[symbol] = trade_decision
        execution_results[symbol] = result
        active_positions += 1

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