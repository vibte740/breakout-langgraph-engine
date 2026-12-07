"""LangGraph state schema and Pydantic models for trade decisions."""
from datetime import datetime, timezone
from decimal import Decimal
import json
import time
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


class OHLCV(BaseModel):
    """Single OHLCV candle."""
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketData(BaseModel):
    """Aggregated market data for a symbol."""
    symbol: str
    timeframe: str
    ohlcv: list[OHLCV]
    current_price: float
    closed_candle_close: float = 0.0
    atr: float
    atr_pct: float
    volume_avg_20: float
    volume_current: float
    donchian_high: float
    donchian_low: float
    donchian_mid: float
    ema_20: float
    ema_50: float
    rsi: float
    adx: float
    ema_9: float = 0.0
    macd_hist: float = 0.0
    macd_hist_prev: float = 0.0
    swing_high_5m: float = 0.0
    swing_low_5m: float = 0.0
    # Hybrid-timeframe context: 5m/15m/1h bias, BOS/CHOCH and swing levels.
    bias_5m_trend: str = "neutral"
    bias_15m_trend: str = "neutral"
    bias_1h_trend: str = "neutral"
    bias_5m_bos: str = "none"
    bias_15m_bos: str = "none"
    bias_1h_bos: str = "none"
    bias_15m_choch: str = "none"
    bias_5m_swing_high: float = 0.0
    bias_5m_swing_low: float = 0.0
    bias_15m_swing_high: float = 0.0
    bias_15m_swing_low: float = 0.0
    bias_1h_swing_high: float = 0.0
    bias_1h_swing_low: float = 0.0
    # Closed 15m execution/regime structure used by mtf_regime_momentum_15m.
    closed_candle_close_15m: float = 0.0
    closed_candle_close_ts_15m: int = 0
    ema_20_15m: float = 0.0
    ema_50_15m: float = 0.0
    vwap_15m: float = 0.0
    adx_15m: float = 0.0
    volume_ratio_15m: float = 0.0
    # Closed 1h regime structure.
    closed_candle_close_1h: float = 0.0
    ema_20_1h: float = 0.0
    ema_50_1h: float = 0.0
    vwap_1h: float = 0.0
    adx_1h: float = 0.0
    volume_ratio_1h: float = 0.0
    change_1h_pct: float = 0.0
    change_4h_pct: float = 0.0
    rsi_15m: float = 50.0
    atr_pct_15m: float = 0.0
    ema20_slope_15m: float = 0.0
    higher_highs_lows_15m: bool = False
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BreakoutSignal(BaseModel):
    """Deterministic breakout detection result with 5m multi-tier TP levels."""
    symbol: str
    direction: Literal["long", "short"]
    entry_price: float
    breakout_price: float
    breakout_strength: float  # How far price broke the level (ATR multiples)
    volume_ratio: float  # Current volume / 20-bar average
    atr: float
    atr_pct: float
    stop_loss: float
    take_profit: float
    take_profit_1: float = 0.0
    take_profit_2: float = 0.0
    take_profit_3: float = 0.0
    breakeven_price: float = 0.0
    risk_reward: float
    donchian_high: float
    donchian_low: float
    confirmed: bool = False
    confirmation_candle_close: bool = False
    setup_type: str = "breakout"  # breakout | short_continuation | macd_fallback
    strategy_id: str | None = None
    # Fresh-pulse gate: epoch seconds when the breakout was detected and the
    # 1m candle bucket (ms) that was open at that moment. A signal is stale once
    # a newer 1m candle has opened (or age > STALE_PULSE_MAX_AGE_SECONDS).
    breakout_detected_at: float = Field(default_factory=time.time)
    breakout_1m_open_ms: int = 0
    # Closed 1m trigger candle metadata. The entry must occur in the first
    # 30 seconds of the bar immediately after this candle closes, and price must
    # not have chased more than 0.25 * ATR(1m) away from breakout_candle_close.
    breakout_candle_open: float = 0.0
    breakout_candle_close: float = 0.0
    breakout_candle_high: float = 0.0
    breakout_candle_low: float = 0.0
    breakout_candle_range: float = 0.0
    breakout_candle_volume: float = 0.0
    breakout_candle_wick_ratio: float = 0.0
    breakout_candle_close_ts: int = 0  # epoch milliseconds of the 5m bar close
    bias_5m_trend: str = "neutral"
    bias_15m_trend: str = "neutral"
    bias_1h_trend: str = "neutral"
    market_cap_usd: float = 0.0
    spread_pct: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("risk_reward")
    @classmethod
    def validate_rr(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Risk:reward must be positive")
        return v


class AIGatekeeperDecision(BaseModel):
    """AI Gatekeeper decision output."""
    symbol: str
    action: Literal["approve", "reject", "defer"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    risk_factors: list[str] = Field(default_factory=list)
    market_context: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class TradeDecision(BaseModel):
    """Final trade decision combining deterministic signal + AI gatekeeper."""
    symbol: str
    direction: Literal["long", "short"]
    entry_price: float
    stop_loss: float
    take_profit: float
    take_profit_1: float = 0.0
    take_profit_2: float = 0.0
    take_profit_3: float = 0.0
    tp_allocations: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])
    breakeven_price: float = 0.0
    risk_reward: float
    position_size_pct: float  # % of equity
    quantity: float  # Contract/coin quantity
    signal: BreakoutSignal
    ai_decision: AIGatekeeperDecision | None = None
    status: Literal["pending", "approved", "rejected", "executed", "failed"] = "pending"
    webhook_response: dict[str, Any] | None = None
    error: str | None = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    thread_id: str = ""
    exchange: str = ""
    market_type: Literal["PERPETUAL"] = "PERPETUAL"
    perp_ticker: str = ""
    leverage: int = 5
    margin_mode: str = "isolated"
    order_id: str | None = None
    position_id: str | None = None
    sl_order_id: str | None = None
    tp_order_ids: list[str] = Field(default_factory=list)

    def _resolved_tp_levels(self) -> list[dict[str, float]]:
        tp1 = self.take_profit_1 or self.signal.take_profit_1 or self.take_profit
        shares = list(self.tp_allocations or [1.0, 0.0, 0.0])
        if len(shares) < 3:
            shares = shares + [0.0] * (3 - len(shares))
        # Single-TP profile: a stale signal TP2 must never leak back into the
        # payload when its allocation is zero.
        tp2 = (
            (self.take_profit_2 or getattr(self.signal, "take_profit_2", 0.0) or 0.0)
            if float(shares[1]) > 0
            else 0.0
        )
        tp3 = self.take_profit_3 if float(shares[2]) > 0 else 0.0
        return [
            {"tier": "TP1", "price": tp1, "close_pct": shares[0]},
            {"tier": "TP2", "price": tp2, "close_pct": shares[1]},
            {"tier": "TP3", "price": tp3, "close_pct": shares[2]},
        ]

    def to_webhook_payload(self) -> dict[str, Any]:
        """Convert to perpetual webhook payload for external trading bot."""
        ticker = self.perp_ticker or self.symbol.replace("/USDT:USDT", "USDT").replace("/", "")
        tp_levels = self._resolved_tp_levels()
        entry = float(self.entry_price or 0.0)
        lev = max(1.0, float(self.leverage or 5))
        sl_roi_pct = (
            (abs(entry - float(self.stop_loss)) / entry) * lev * 100.0
            if entry > 0
            else 0.0
        )
        tp1_price = float(tp_levels[0]["price"] or 0.0)
        tp2_price = float(tp_levels[1]["price"] or 0.0)
        tp1_roi_pct = (abs(tp1_price - entry) / entry) * lev * 100.0 if entry > 0 and tp1_price > 0 else 0.0
        tp2_roi_pct = (abs(tp2_price - entry) / entry) * lev * 100.0 if entry > 0 and tp2_price > 0 else 0.0
        strat_hint = str(
            getattr(self.signal, "strategy_id", None)
            or getattr(self.signal, "setup_type", None)
            or ""
        ).strip()
        strat_hint_l = strat_hint.lower()
        if strat_hint_l in {"breakout_langgraph_5m", "mtf_regime_momentum_15m"}:
            resolved_strategy = strat_hint_l
        elif (
            "15m" in strat_hint_l
            or "mtf_regime" in strat_hint_l
            or "pullback" in strat_hint_l
            or "range" in strat_hint_l
        ):
            resolved_strategy = "mtf_regime_momentum_15m"
        elif (
            "breakout" in strat_hint_l
            or "short_continuation" in strat_hint_l
            or "_5m" in strat_hint_l
            or "5m" == strat_hint_l
        ):
            resolved_strategy = "breakout_langgraph_5m"
        else:
            resolved_strategy = "mtf_regime_momentum_15m"
        if resolved_strategy == "breakout_langgraph_5m":
            signal_tf = "5m"
            regime_tf = "15m"
        else:
            signal_tf = "15m"
            regime_tf = "1h"

        return {
            "session_id": self.thread_id,
            "thread_id": self.thread_id,
            "market_type": "PERPETUAL",
            "exchange": self.exchange,
            "symbol": ticker,
            "ccxt_symbol": self.symbol,
            "side": "LONG" if self.direction == "long" else "SHORT",
            "action": "buy" if self.direction == "long" else "sell",
            "entry": self.entry_price,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": tp_levels[0]["price"],
            "tp1": tp_levels[0]["price"],
            "tp2": tp_levels[1]["price"],
            "tp3": 0,
            "tp_levels": tp_levels,
            "single_tp": not bool(tp_levels[1]["price"]),
            "sl_roi_pct": round(sl_roi_pct, 4),
            "tp1_roi_pct": round(tp1_roi_pct, 4),
            "tp2_roi_pct": round(tp2_roi_pct, 4),
            "tp1_close_pct": tp_levels[0]["close_pct"],
            "tp2_close_pct": tp_levels[1]["close_pct"],
            "breakeven_price": self.breakeven_price or self.signal.breakeven_price,
            "confidence": self.ai_decision.confidence if self.ai_decision else 0.0,
            "quantity": self.quantity,
            "leverage": self.leverage,
            "margin_mode": self.margin_mode,
            "risk_reward": self.risk_reward,
            "strategy_id": resolved_strategy,
            "strategy": resolved_strategy,
            "setup_type": getattr(self.signal, "setup_type", "breakout"),
            "origin": "lg",
            "mode": "LIVE",
            "size_mode": "balance_pct",
            "balance_pct": 0.25,
            "timeframe": signal_tf,
            "trigger_timeframe": signal_tf,
            "regime_timeframe": regime_tf,
            "bias_5m": self.signal.bias_5m_trend,
            "bias_15m": self.signal.bias_15m_trend,
            "bias_1h": self.signal.bias_1h_trend,
            "market_cap_usd": self.signal.market_cap_usd,
            "spread_pct": self.signal.spread_pct,
            "breakout_level": self.signal.breakout_price,
            "breakout_candle_close": self.signal.breakout_candle_close,
            "breakout_candle_close_ts": self.signal.breakout_candle_close_ts,
            "breakout_candle_range": self.signal.breakout_candle_range,
            "timestamp": self.timestamp.isoformat(),
            "metadata": {
                "breakout_strength": self.signal.breakout_strength,
                "volume_ratio": self.signal.volume_ratio,
                "atr": self.signal.atr,
                "ai_confidence": self.ai_decision.confidence if self.ai_decision else None,
                "ai_reasoning": self.ai_decision.reasoning if self.ai_decision else None,
            },
        }

    def to_opened_position_payload(
        self,
        *,
        mode: str = "DEMO",
        webhook_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build complete structured POSITION_OPENED payload for Telegram & audit logging."""
        ticker = self.perp_ticker or self.symbol.replace("/USDT:USDT", "USDT").replace("/", "")
        tp_levels = self._resolved_tp_levels()
        resp_body = (webhook_result or {}).get("response")
        resp_dict = resp_body if isinstance(resp_body, dict) else {}

        resolved_order_id = (
            self.order_id
            or resp_dict.get("order_id")
            or resp_dict.get("orderId")
            or resp_dict.get("id")
        )
        resolved_pos_id = (
            self.position_id
            or resp_dict.get("position_id")
            or resp_dict.get("trade_id")
            or self.thread_id
        )
        ts_utc = (
            self.timestamp.replace(tzinfo=timezone.utc).isoformat()
            if self.timestamp.tzinfo is None
            else self.timestamp.astimezone(timezone.utc).isoformat()
        )
        notional_val = round(float(self.entry_price) * float(self.quantity), 4)

        strat_hint = str(
            getattr(self.signal, "strategy_id", None)
            or getattr(self.signal, "setup_type", None)
            or ""
        ).strip()
        strat_hint_l = strat_hint.lower()
        if strat_hint_l in {"breakout_langgraph_5m", "mtf_regime_momentum_15m"}:
            resolved_strategy = strat_hint_l
        elif (
            "15m" in strat_hint_l
            or "mtf_regime" in strat_hint_l
            or "pullback" in strat_hint_l
            or "range" in strat_hint_l
        ):
            resolved_strategy = "mtf_regime_momentum_15m"
        elif (
            "breakout" in strat_hint_l
            or "short_continuation" in strat_hint_l
            or "_5m" in strat_hint_l
            or "5m" == strat_hint_l
        ):
            resolved_strategy = "breakout_langgraph_5m"
        else:
            resolved_strategy = "mtf_regime_momentum_15m"
        if resolved_strategy == "breakout_langgraph_5m":
            signal_tf = "5m"
            regime_tf = "15m"
        else:
            signal_tf = "15m"
            regime_tf = "1h"

        return {
            "event": "POSITION_OPENED",
            "timestamp_utc": ts_utc,
            "opened_at": ts_utc,
            "exchange": self.exchange,
            "broker": self.exchange,
            "mode": mode.upper(),
            "market_type": self.market_type,
            "symbol": ticker,
            "ccxt_symbol": self.symbol,
            "thread_id": self.thread_id,
            "session_id": self.thread_id,
            "strategy_id": resolved_strategy,
            "strategy": resolved_strategy,
            "timeframe": signal_tf,
            "regime_timeframe": regime_tf,
            "origin": "lg",
            "side": "LONG" if self.direction == "long" else "SHORT",
            "leverage": self.leverage,
            "margin_mode": self.margin_mode,
            "entry_price": self.entry_price,
            "quantity": self.quantity,
            "filled_qty": self.quantity,
            "notional_value": notional_val,
            "stop_loss": self.stop_loss,
            "take_profit": tp_levels[0]["price"],
            "tp1": tp_levels[0]["price"],
            "tp2": tp_levels[1]["price"],
            "tp3": 0,
            "tp_levels": tp_levels,
            "single_tp": not bool(tp_levels[1]["price"]),
            "breakeven_price": self.breakeven_price or self.signal.breakeven_price,
            "order_id": resolved_order_id,
            "position_id": resolved_pos_id,
            "sl_order_id": self.sl_order_id,
            "tp_order_ids": self.tp_order_ids,
            "ai_decision": {
                "action": self.ai_decision.action if self.ai_decision else None,
                "confidence": self.ai_decision.confidence if self.ai_decision else None,
                "reasoning": self.ai_decision.reasoning if self.ai_decision else None,
                "risk_factors": self.ai_decision.risk_factors if self.ai_decision else [],
            },
            "metadata": {
                "risk_reward": self.risk_reward,
                "position_size_pct": self.position_size_pct,
                "breakout_price": self.signal.breakout_price,
                "breakout_strength_atr": self.signal.breakout_strength,
                "volume_ratio": self.signal.volume_ratio,
                "atr_5m": self.signal.atr,
                "atr_pct": self.signal.atr_pct,
                "webhook_status_code": (webhook_result or {}).get("status_code"),
            },
        }


def serialize_position_json(payload: dict[str, Any]) -> str:
    """Safely serialize any opened-position payload to indented JSON without TypeError."""
    return json.dumps(payload, indent=2, default=str)


# LangGraph State Schema (TypedDict for graph state)
class CoinMonitorState(TypedDict):
    """State for the breakout monitoring workflow."""
    # Input / Configuration
    symbols: list[str]                    # Symbols to monitor (from hourly scan)
    scan_timestamp: datetime              # When the hourly scan ran
    
    # Market Data (populated by fetch_market_data node)
    market_data: dict[str, MarketData]    # symbol -> MarketData
    
    # Deterministic Signals (populated by evaluate_breakout node)
    breakout_signals: dict[str, BreakoutSignal | None]  # symbol -> signal or None
    
    # AI Gatekeeper Results (populated by ai_gatekeeper node)
    ai_decisions: dict[str, AIGatekeeperDecision | None]
    
    # Final Trade Decisions (populated by execute_trade node)
    trade_decisions: dict[str, TradeDecision | None]
    
    # Execution Results
    execution_results: dict[str, dict[str, Any]]  # symbol -> webhook response
    
    # Errors & Metadata
    errors: dict[str, str]                # symbol -> error message
    active_positions: int                 # Current open positions count
    equity_usd: float                     # Current account equity
    
    # Control & Per-Coin Session
    should_continue: bool                 # Whether to continue monitoring loop
    iteration: int                        # Current monitor loop iteration
    skip_hourly_scan: bool                # Skip hourly scanner (use provided symbols)
    is_monitor_cycle: bool                # True for monitor cycles (skip hourly scan)
    thread_id: str                        # Deterministic per-coin LangGraph thread_id
    exchange: str                         # Target exchange for this perpetual coin
    market_type: str                      # Strictly "PERPETUAL"
    market_cap_usd: float                 # Verified USD market cap (> $500M)
    last_webhook_dispatch_ts: dict[str, float]      # symbol -> epoch seconds of last dispatch
    last_breakout_direction: dict[str, str]         # symbol -> last dispatched direction
    # Multi-agent A2A coordination
    execution_anomaly: bool                         # True when execution/SL attachment failed
    pretrade_decision: dict[str, str]               # symbol -> APPROVE | TIGHTEN_PARAMS | VETO
    # Zero-idle position_checker node (LLM-assisted recovery)
    position_checker_enabled: bool                  # Run the checker on this cycle
    position_checker_status: dict[str, Any]         # Full last cycle result
    position_checker_open_count: int                # Live open positions observed
    position_checker_action: str                    # MONITORING | ENTRY_DISPATCHED | ...
    position_checker_llm_recovery: str              # LLM root cause / recovery label
    # Ready-order queue producer node (deterministic-first)
    order_list_enabled: bool                        # Run the producer on this cycle
    order_list_status: dict[str, Any]               # Full last producer refresh result
    order_list_depth: int                           # Ready orders waiting in the queue
    order_list_llm_status: str                      # applied | bypassed | not_called
    # Strategy D Per-Position Session State Manager
    strategy_d_active_sessions: list[dict[str, Any]]
    strategy_d_session_actions: list[dict[str, Any]]


# Utility functions for state management
def create_initial_state(
    symbols: list[str],
    active_positions: int = 0,
    equity_usd: float = 10000.0,
    skip_hourly_scan: bool = False,
    is_monitor_cycle: bool = False,
    thread_id: str = "",
    exchange: str = "",
    market_type: str = "PERPETUAL",
    market_cap_usd: float = 0.0,
) -> CoinMonitorState:
    """Create initial workflow state."""
    return CoinMonitorState(
        symbols=symbols,
        scan_timestamp=datetime.utcnow(),
        market_data={},
        breakout_signals={},
        ai_decisions={},
        trade_decisions={},
        execution_results={},
        errors={},
        active_positions=active_positions,
        equity_usd=equity_usd,
        should_continue=True,
        iteration=0,
        skip_hourly_scan=skip_hourly_scan,
        is_monitor_cycle=is_monitor_cycle,
        thread_id=thread_id,
        exchange=exchange,
        market_type=market_type,
        market_cap_usd=market_cap_usd,
        last_webhook_dispatch_ts={},
        last_breakout_direction={},
        execution_anomaly=False,
        pretrade_decision={},
        position_checker_enabled=True,
        position_checker_status={},
        position_checker_open_count=0,
        position_checker_action="NONE",
        position_checker_llm_recovery="",
        order_list_enabled=True,
        order_list_status={},
        order_list_depth=0,
        order_list_llm_status="",
        strategy_d_active_sessions=[],
        strategy_d_session_actions=[],
    )


def update_symbol_state(
    state: CoinMonitorState,
    symbol: str,
    **updates: Any,
) -> CoinMonitorState:
    """Update state for a specific symbol (functional update)."""
    new_state = state.copy()
    for key, value in updates.items():
        if key in new_state and isinstance(new_state[key], dict):
            new_state[key] = {**new_state[key], symbol: value}
    return new_state


def update_bulk_state(
    state: CoinMonitorState,
    **updates: dict[str, Any],
) -> CoinMonitorState:
    """Update state with multiple symbol-keyed dicts at once."""
    new_state = state.copy()
    for key, value_dict in updates.items():
        if key in new_state and isinstance(new_state[key], dict):
            new_state[key] = {**new_state[key], **value_dict}
        elif key in new_state:
            new_state[key] = value_dict
    return new_state