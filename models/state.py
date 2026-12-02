"""LangGraph state schema and Pydantic models for trade decisions."""
from datetime import datetime
from decimal import Decimal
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
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BreakoutSignal(BaseModel):
    """Deterministic breakout detection result."""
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
    risk_reward: float
    donchian_high: float
    donchian_low: float
    confirmed: bool = False
    confirmation_candle_close: bool = False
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

    def to_webhook_payload(self) -> dict[str, Any]:
        """Convert to perpetual webhook payload for external trading bot."""
        ticker = self.perp_ticker or self.symbol.replace("/USDT:USDT", "USDT").replace("/", "")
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
            "take_profit": self.take_profit,
            "confidence": self.ai_decision.confidence if self.ai_decision else 0.0,
            "quantity": self.quantity,
            "leverage": self.leverage,
            "margin_mode": self.margin_mode,
            "risk_reward": self.risk_reward,
            "strategy": "breakout_langgraph",
            "timestamp": self.timestamp.isoformat(),
            "metadata": {
                "breakout_strength": self.signal.breakout_strength,
                "volume_ratio": self.signal.volume_ratio,
                "atr": self.signal.atr,
                "ai_confidence": self.ai_decision.confidence if self.ai_decision else None,
                "ai_reasoning": self.ai_decision.reasoning if self.ai_decision else None,
            },
        }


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