"""Configuration management using Pydantic BaseSettings."""
from functools import lru_cache
from pathlib import Path
from typing import Literal
import os

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.llm_service import (
    CORE_DECISION_MAX_TOKENS,
    CORE_DECISION_MODEL,
    CORE_DECISION_TIMEOUT_SECONDS,
    DEFAULT_DEEPSEEK_MODEL,
    SUBAGENT_MAX_TOKENS,
    SUBAGENT_MODEL,
    SUBAGENT_TIMEOUT_SECONDS,
    resolve_deepseek_model,
)

# Hard execution ceiling: automated signals may never request more than 5x,
# regardless of env overrides or inherited/legacy payload values.
HARD_MAX_LEVERAGE = 5
# Hard Stop-Loss ROI ceiling: never allow base or dynamic SL above 10.0% ROI.
HARD_MAX_SL_ROI = 0.12
MAX_SL_ROI = HARD_MAX_SL_ROI


def _resolve_env_files() -> tuple[Path, ...]:
    """Resolve readable env files in priority order (later overrides earlier)."""
    root_dir = Path(__file__).resolve().parents[1]
    candidates = [
        Path("/app/scanner.env"),
        Path("/root/crypto-market-scanner/.env"),
        root_dir / ".env",
    ]
    readable: list[Path] = []
    for p in candidates:
        try:
            if p.exists() and os.access(p, os.R_OK):
                readable.append(p)
        except OSError:
            continue
    return tuple(readable) or (root_dir / ".env",)


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=_resolve_env_files(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Exchange Configuration
    exchange_id: str = Field(default="bybit", description="CCXT exchange ID")
    exchange_api_key: str = Field(default="", description="Exchange API key")
    exchange_api_secret: str = Field(default="", description="Exchange API secret")
    exchange_password: str = Field(default="", description="Exchange password (if needed)")
    exchange_sandbox: bool = Field(default=False, description="Use sandbox/testnet")
    exchange_market_type: Literal["spot", "swap", "future", "option"] = Field(
        default="swap", description="Market type: spot or swap (perpetual)"
    )

    # DeepSeek AI Gatekeeper (official OpenAI-compatible API)
    deepseek_api_key: str = Field(
        default="", description="Official DeepSeek API key (DEEPSEEK_API_KEY)"
    )
    deepseek_api_base: str = Field(
        default="https://api.deepseek.com",
        description="Official DeepSeek OpenAI-compatible API base",
    )
    deepseek_model: str = Field(
        default=DEFAULT_DEEPSEEK_MODEL,
        description="Locked model: deepseek-chat only",
    )
    deepseek_timeout: float = Field(
        default=15.0, description="DeepSeek request timeout (seconds)"
    )
    # Two-tier Trading Intelligence Core model routing
    subagent_model: str = Field(
        default=SUBAGENT_MODEL,
        description="Specialist sub-agent model (deepseek-chat)",
    )
    core_decision_model: str = Field(
        default=CORE_DECISION_MODEL,
        description="Central Trading Intelligence Core supervisor/head model (deepseek/deepseek/deepseek-v4.1-flash)",
    )
    subagent_max_tokens: int = Field(
        default=SUBAGENT_MAX_TOKENS,
        description="Max output tokens for each specialist sub-agent (deepseek-chat)",
    )
    core_decision_max_tokens: int = Field(
        default=CORE_DECISION_MAX_TOKENS,
        description="Max output tokens for the Trading Intelligence Core (deepseek-reasoner)",
    )
    subagent_timeout_seconds: float = Field(
        default=SUBAGENT_TIMEOUT_SECONDS,
        description="Timeout guard in seconds for specialist sub-agents (12s)",
    )
    core_decision_timeout_seconds: float = Field(
        default=CORE_DECISION_TIMEOUT_SECONDS,
        description="Timeout guard in seconds for Trading Intelligence Core (20s)",
    )
    intelligence_core_enabled: bool = Field(
        default=True,
        description="Enable the 5-agent LangGraph Trading Intelligence Core for qualified LIVE trades",
    )
    intelligence_core_checkpoint_db: str = Field(
        default="data/intelligence_core_checkpoints.sqlite",
        description="SQLite checkpoint database for the 5-agent Trading Intelligence Core StateGraph",
    )
    telegram_heartbeat_enabled: bool = Field(
        default=True,
        description="Enable periodic non-blocking Telegram status heartbeat",
    )
    telegram_heartbeat_interval_seconds: float = Field(
        default=1200.0,
        description="Periodic Telegram status heartbeat interval in seconds (default 20 min / 1200s)",
    )

    # Webhook Configuration
    webhook_url: str = Field(default="", description="External trading bot webhook URL")
    webhook_secret: str = Field(default="", description="Webhook HMAC secret")
    webhook_timeout: float = Field(default=3.0, description="Webhook request timeout (seconds)")
    webhook_max_retries: int = Field(default=3, description="Max webhook retry attempts")
    webhook_retry_delay: float = Field(default=0.5, description="Base retry delay (seconds)")
    webhook_margin_usdt: float = Field(default=0.0, description="Deprecated fixed margin; receiver now sizes from balance_pct")
    position_balance_pct: float = Field(default=0.28, description="Fraction of target account balance used as initial margin per trade (28%)")
    live_webhook_mode: Literal["all", "broker"] = Field(default="all", description="Dispatch LIVE signals to /webhook/all (dual-mode) or /webhook/{broker}")

    # Broker-specific position sizing
    binance_balance_pct: float = Field(default=0.28, description="Fraction of Binance account balance used as initial margin per trade (28%)")
    binance_leverage: int = Field(default=5, description="Isolated leverage for Binance perpetual scalps (hard capped at 5x)")

    # --- 1s/5s micro-scalp (strategy_a/b/c) ---
    micro_scalp_enabled: bool = Field(default=True, description="Run the 1s/5s micro-scalp loop")
    micro_scalp_live: bool = Field(default=True, description="Dispatch real orders (False = paper/DEMO simulation only)")
    micro_scalp_exchange: str = Field(default="bybit", description="ccxt.pro exchange id for the micro feed")
    micro_scalp_timeframe: str = Field(default="5m", description="Micro-scalp primary timeframe (e.g. '5m', '1m')")
    micro_scalp_symbols: str = Field(
        default="AUTO",
        description="Comma-separated watchlist or AUTO to load the full tracked universe from the scalping DB",
    )
    micro_scalp_max_symbols: int = Field(
        default=60,
        description="Max symbols the legacy micro feed subscribes to when micro_scalp_symbols=AUTO",
    )
    micro_scalp_max_concurrent: int = Field(default=2, description="Max simultaneous micro positions")
    micro_scalp_block_htf_entries: bool = Field(default=False, description="Block legacy HTF entries (non micro_scalp origin)")
    micro_router_enabled: bool = Field(default=True, description="Deterministic strategy_a/b/c router (disables LLM strategy creation)")
    micro_router_interval_seconds: float = Field(default=15.0, description="Router evaluation cadence")
    micro_cascade_enabled: bool = Field(
        default=False,
        description="DORMANT (parallel-isolated architecture): enable the legacy zero-setup A->B->C cascade rotation",
    )
    micro_cascade_empty_cycles: int = Field(
        default=20,
        description="Empty router cycles required before a no-setup cascade switch (hard floor: 20)",
    )
    micro_cascade_min_dwell_seconds: float = Field(
        default=600.0,
        description="Minimum seconds an active strategy must stay before a no-setup cascade switch (hard floor: 600)",
    )

    # --- Isolated Parallel Scalping Graph (producer -> Redis -> broker) ---
    parallel_scalp_enabled: bool = Field(
        default=True,
        description="Run every ACTIVE scalp_* strategy as its own isolated parallel LangGraph node (zero switching)",
    )
    parallel_scalp_tick_seconds: float = Field(
        default=12.0,
        description="Parallel scalp graph tick cadence (each node scans its own slice per tick)",
    )
    redis_url: str = Field(
        default="",
        description="Deprecated (Redis removed; in-memory asyncio.Queue is used exclusively)",
    )

    # --- Deterministic micro-edge filter (1s/5s execution, 1m/5m structure) ---
    micro_min_edge_ratio: float = Field(default=1.15, description="Minimum net edge ratio over fees+spread for a micro entry")
    micro_min_imbalance: float = Field(default=0.10, description="Minimum order-book imbalance for a directional micro entry")
    micro_min_rr: float = Field(default=1.0, description="Minimum risk:reward for MICRO_SL/MICRO_TP levels")
    micro_min_ticks: float = Field(default=3.0, description="Minimum SL/TP distance in exchange ticks")
    micro_sl_atr_mult: float = Field(default=1.0, description="MICRO_SL distance as ATR multiple (tight micro stop)")
    micro_tp_atr_mult: float = Field(default=1.6, description="MICRO_TP distance as ATR multiple")

    # --- Micro-scalp adapter (fast 1s/5s execution window) ---
    micro_scalp_max_age_seconds: float = Field(default=90.0, description="Micro-scalp entry/impulse window (seconds)")
    micro_scalp_chase_atr_mult: float = Field(default=0.25, description="Maximum entry chase in ATR multiples for micro-scalps")

    # --- Micro-swing adapter (5m primary, 15m structure, 1h regime) ---
    micro_swing_timeframe: str = Field(default="5m", description="Micro-swing primary/confirmation timeframe")
    micro_swing_max_age_seconds: float = Field(default=300.0, description="Micro-swing entry/impulse window (one 5m candle, seconds)")
    micro_swing_chase_atr_mult: float = Field(default=0.25, description="Maximum entry chase in ATR multiples for micro-swings")
    micro_swing_max_concurrent: int = Field(default=2, description="Max simultaneous micro-swing positions")

    # --- LivePositionGuardian: 1-hour max-hold post-hour micro-profit / break-even exit ---
    guardian_allow_live_market_close: bool = Field(default=True, description="Allow the guardian to execute automated reduce-only market closes")
    guardian_stagnation_exit_seconds: float = Field(
        default=1500.0,
        description="Anti-consolidation stagnation timer: close any position held this long with positive ROI (25m)",
    )
    guardian_max_hold_seconds: float = Field(
        default=2700.0,
        validation_alias=AliasChoices(
            "MAX_POSITION_HOLD_SECONDS", "GUARDIAN_MAX_HOLD_SECONDS"
        ),
        description="Hard position timeout safety cap (2700s / 45m)",
    )
    guardian_instant_exit_min_roi_pct: float = Field(
        default=0.01,
        description="Instant hold-cap exit trigger: close the moment ROI >= this percentage (+0.01%)",
    )
    post_1h_max_hold_minutes: float = Field(default=60.0, description="Normal hold cap in minutes before POST_1H_FAST_EXIT_TIMER activates")
    post_1h_exit_net_usdt: float = Field(default=0.01, description="Net USDT micro-profit / break-even threshold that triggers an instant post-hour close")

    # Risk Parameters (1m trigger / 5m-15m structure)
    risk_per_trade_pct: float = Field(default=1.0, description="Risk per trade as % of equity")
    atr_period: int = Field(default=14, description="ATR calculation period")
    atr_multiplier_sl: float = Field(default=1.35, description="ATR(1m) multiplier for Stop Loss")
    atr_multiplier_tp: float = Field(default=2.8, description="ATR(1m) multiplier for runner TP2")
    min_risk_reward: float = Field(default=0.80, description="Minimum blended risk:reward ratio")
    # Deterministic ROI-based brackets (ROI measured on margin, 5x isolated).
    sl_roi_pct: float = Field(default=0.06, description="Stop-loss ROI fraction (6.0% of margin -> 1.20% price at 5x)")
    max_dynamic_sl_roi: float = Field(default=0.12, description="Absolute hard ceiling for ATR SL ROI (12% of margin max)")
    tp1_roi_pct: float = Field(default=0.05, description="TP1 ROI fraction (5.0% -> 1.00% price at 5x, close 50%)")
    tp2_roi_pct: float = Field(default=0.10, description="TP2 runner ROI fraction (10.0% -> 2.00% price at 5x, close 50%)")
    use_roi_sl_tp: bool = Field(default=True, description="Use deterministic ROI-based SL/TP instead of ATR brackets")
    tp1_r_mult: float = Field(default=1.0, description="TP1 R-multiple target (~1.0R)")
    tp2_r_mult: float = Field(default=1.8, description="TP2 R-multiple target (~1.8R)")
    tp3_r_mult: float = Field(default=2.8, description="TP3 R-multiple target (~2.8R)")
    tp1_atr_min_mult: float = Field(default=0.70, description="Minimum ATR(5m) multiple for TP1")
    tp2_atr_min_mult: float = Field(default=1.30, description="Minimum ATR(5m) multiple for TP2")
    tp3_atr_min_mult: float = Field(default=2.10, description="Minimum ATR(5m) multiple for TP3")
    tp1_close_pct: float = Field(default=0.50, description="Fraction closed at TP1 (50%)")
    tp2_close_pct: float = Field(default=0.40, description="Fraction closed at TP2 runner (40%)")
    tp3_close_pct: float = Field(default=0.0, description="TP3 disabled for LangGraph")
    sl_min_pct: float = Field(default=0.0035, description="Minimum SL distance as fraction of entry (0.35%)")
    sl_max_atr_mult: float = Field(default=2.0, description="Hard cap on SL distance in ATR(1m) multiples")
    sl_max_pct: float = Field(default=0.018, description="Hard cap on SL distance as fraction of entry (1.8%)")
    taker_fee_rate: float = Field(default=0.00055, description="Single-side taker fee rate (0.055%)")
    slippage_buffer_pct: float = Field(default=0.0005, description="Estimated round-trip spread/slippage buffer (0.05%)")
    min_tp_fee_mult: float = Field(default=2.5, description="Minimum TP1 multiple over round-trip fees + spread")
    reversal_grace_seconds: int = Field(default=300, description="Post-entry grace window before 5m reversal exit (1-2 bars)")
    trailing_atr_mult_5m: float = Field(default=0.75, description="5m ATR trailing distance when momentum weakens post-TP1")
    exchange_order_sync_enabled: bool = Field(default=True, description="Sync reduceOnly SL/TP orders on active demo exchange")
    breakout_lookback: int = Field(default=10, description="Donchian channel lookback period (fast 1m trigger)")
    volume_spike_multiplier: float = Field(default=1.0, description="Volume spike threshold multiplier (closed-candle volume); 1.0 lets normal-volume setups through")
    min_breakout_volume_multiplier: float = Field(default=1.0, description="Minimum closed-1m breakout volume (x 20-bar avg); 1.0 = no extra starvation")
    min_candle_body_ratio: float = Field(default=0.35, description="Min directional candle body / range ratio")
    require_candle_body: bool = Field(default=False, description="Require clean directional candle body (off to restore trade flow)")
    max_breakout_wick_ratio: float = Field(default=0.35, description="Max rejection wick as fraction of closed 5m candle range")
    exhaustion_atr_mult: float = Field(default=1.8, description="Reject 5m confirmation candles whose range exceeds this ATR(5m) multiple")
    max_single_bar_spike_pct: float = Field(default=0.01, description="Reject 5m confirmation candles with a single-bar range > 1.0%")
    impulse_window_seconds: float = Field(default=90.0, description="Max seconds after the 5m close to enter the impulse")
    max_entry_chase_atr_mult: float = Field(default=0.25, description="Max ATR(5m) chase from the 5m breakout candle close")
    entry_window_seconds: float = Field(default=90.0, description="Candle-close execution freshness window (seconds)")
    enable_macd_fallback: bool = Field(default=False, description="Allow MACD fallback signals (still must pass the closed-candle impulse gate)")
    # Position Sizing: uniform $5-$7 margin ($25-$35 notional) at 5x isolated.
    # Balance-pct sizing is bounded by these hard limits so a winner and a loser
    # always carry the same dollar weight on Binance, Bybit and OKX.
    max_position_notional_usd: float = Field(default=12.5, description="Hard cap per-position notional in USD ($12.50 at 5x = $2.50 margin)")
    min_position_notional_usd: float = Field(default=11.0, description="Minimum per-position notional in USD ($11.00 at 5x = $2.20 margin)")
    min_position_margin_usdt: float = Field(default=2.2, description="Minimum initial margin per position in USDT")
    max_position_margin_usdt: float = Field(default=2.5, description="Maximum initial margin per position in USDT")
    okx_min_margin_usdt: float = Field(
        default=2.2,
        description="OKX-specific minimum live margin floor (small-balance venue)",
    )
    okx_max_margin_usdt: float = Field(
        default=2.5,
        description="OKX-specific maximum live margin per position",
    )
    okx_max_open_positions: int = Field(
        default=1,
        description="Maximum concurrent LIVE positions on OKX",
    )
    okx_balance_allocation_pct: float = Field(
        default=0.72,
        description="Fraction of OKX available USDT used for the single live position",
    )
    min_positions_per_broker: int = Field(default=1, description="Wake the scanner when a broker drops below this many slots")
    blocked_symbols: str = Field(
        default=(
            "LIGHTUSDT,BARDUSDT,HANAUSDT,AGTUSDT,AKEUSDT,"
            "PIEVERSEUSDT,INITUSDT,XAUUSDT,XAUTUSDT,BLURUSDT"
        ),
        description="Comma-separated perpetual tickers blocked from entries (low-cap / thin liquidity)",
    )

    # Fresh 1m breakout pulse gate (no late entries)
    stale_pulse_max_age_seconds: int = Field(default=55, description="Max age of breakout pulse before entry is stale")
    strict_fresh_pulse_gate: bool = Field(default=False, description="Reject entries when the 1m breakout pulse is stale (disabled to restore flow)")
    max_chase_atr_mult: float = Field(default=0.25, description="Max entry distance past breakout level in ATR(5m)")
    max_chase_pct: float = Field(default=0.0015, description="Max entry distance past breakout level as fraction (0.15%)")
    tp_pullback_factor: float = Field(default=1.0, description="TP pullback factor (1.0 = exact ROI levels; <1 tightens)")

    # Downtrend continuation / pullback SHORT entries. These do not require a
    # fresh Donchian breakdown: a closed bearish 5m candle in a confirmed
    # 5m/15m downtrend is enough, with a wider 0.60 ATR anti-chase envelope and
    # a 45s post-close execution window.
    enable_short_continuation: bool = Field(default=True, description="Enable bearish trend-continuation/pullback SHORT entries")
    short_impulse_window_seconds: float = Field(default=90.0, description="Max seconds after the closed 5m candle for a SHORT entry")
    short_max_entry_chase_atr_mult: float = Field(default=0.60, description="Max ATR(5m) chase above the SHORT trigger candle close")
    short_continuation_min_volume_ratio: float = Field(default=1.0, description="Minimum volume ratio for trend-continuation SHORTs")
    short_continuation_min_rsi: float = Field(default=20.0, description="Reject SHORT continuation only at extreme RSI capitulation below this level")

    # Step-down profit floor monitor
    profit_floor_usdt: float = Field(default=0.80, description="Profit high-water floor (USDT)")
    use_net_pnl: bool = Field(default=True, description="Use net-of-fees PnL for profit floor")
    post_profit_floor_cooldown_seconds: int = Field(default=900, description="Per-symbol cooldown after a profit-floor close (15 min)")
    profit_floor_db: str = Field(default="", description="SQLite path for persistent peak-PnL state (defaults next to checkpoint DB)")
    profit_floor_check_seconds: float = Field(default=1.0, description="Fast profit-floor monitor tick interval (seconds)")
    post_sl_cooldown_seconds: int = Field(default=43200, description="Per-symbol cooldown after an exchange SL/close (12 hours)")
    protect_missing_tp_sl: bool = Field(default=True, description="Attach missing exchange-side TP/SL legs to live positions")
    cross_broker_symbol_lock_enabled: bool = Field(default=True, description="Never hold the same symbol on two brokers at once")

    # Negative-PnL volatility standby (leave losers to the exchange SL)
    enforce_negative_pnl_standby: bool = Field(default=True, description="Block new entries on negative-PnL / stopped-out symbols")
    negative_pnl_standby_seconds: int = Field(default=43200, description="Per-symbol standby lockout after negative PnL/SL (12 hours)")
    negative_pnl_standby_min_usdt: float = Field(default=1.0, description="Only arm negative-PnL standby after this unrealized loss (USDT); ignores entry spread")
    position_close_grace_seconds: int = Field(default=90, description="Grace after entry before the engine may market-close on a stale 5m SL/TP3 reading")
    symbol_standby_db: str = Field(default="", description="SQLite path for persistent symbol standby (defaults next to trade.db)")

    # Full-market live discovery (every universe_refresh_seconds)
    enable_live_market_discovery: bool = Field(default=True, description="Merge live exchange perpetual tickers beyond local DBs")
    min_live_quote_volume_usd: float = Field(default=5_000_000.0, description="Min 24h quote volume for broad perpetual discovery ($5M)")
    max_spread_pct: float = Field(default=0.0008, description="Max bid-ask spread for entries/discovery (0.08%)")
    min_orderbook_depth_usd: float = Field(default=100_000.0, description="Min top-5 orderbook notional for live-only discovery")
    live_discovery_max_depth_checks: int = Field(default=20, description="Max orderbook depth checks per discovery refresh")
    live_discovery_max_candidates: int = Field(default=0, description="Cap on live-discovered candidates per refresh (0 = all eligible)")

    # 5x isolated leverage guard + uniform margin envelope
    target_leverage: int = Field(default=5, description="Target isolated leverage for perpetual scalps (hard capped at 5x)")
    max_total_margin_pct: float = Field(default=0.85, description="Max total used margin as fraction of account balance")
    max_sl_distance_pct: float = Field(default=0.045, description="Max SL distance from entry for 5x safety (4.5%)")

    # Scanner Configuration
    scan_interval_minutes: int = Field(default=60, description="Hourly trending scan interval")
    tick_trigger_interval_seconds: int = Field(default=20, description="Continuous watchdog tick interval (seconds)")
    monitor_interval_seconds: int = Field(default=20, description="Monitor loop interval")
    iteration_seconds: int = Field(default=20, description="Per-coin loop iteration interval (seconds)")
    flat_rescan_seconds: int = Field(default=10, description="Fast re-scan interval while flat / no setups")
    universe_refresh_seconds: int = Field(default=60, description="Re-read DB coin universe interval")
    per_coin_max_concurrency: int = Field(default=10, description="Max concurrent per-coin LangGraph evaluations")
    ai_gatekeeper_max_concurrency: int = Field(default=3, description="Max concurrent AI gatekeeper calls")
    skip_llm_for_demo: bool = Field(
        default=True,
        description="DEMO practice trades use deterministic+RAG gating with zero DeepSeek calls",
    )
    llm_decision_cache_seconds: float = Field(
        default=120.0,
        description="Per-(symbol,side) cache TTL so consecutive ticks do not re-query DeepSeek",
    )
    deepseek_gatekeeper_max_tokens: int = Field(
        default=80,
        description="Hard max_tokens cap for the LIVE entry gatekeeper response",
    )
    guardian_ai_max_tokens: int = Field(
        default=80,
        description="Hard max_tokens cap for the LIVE position guardian confirmation",
    )
    self_improve_interval_seconds: float = Field(
        default=14400.0,
        description="Emergency LLM diagnosis cadence (4 hours)",
    )
    lesson_notifier_enabled: bool = Field(
        default=True,
        description="Enable scheduled & real-time Telegram notifications for newly learned trade lessons",
    )
    lesson_notify_interval_seconds: float = Field(
        default=3600.0,
        description="Recurring schedule interval (seconds) to mine older trades for newly learned lessons",
    )
    lesson_notify_lookback_trades: int = Field(
        default=100,
        description="Number of older closed trades scanned per scheduled lesson audit",
    )
    lesson_notify_max_per_tick: int = Field(
        default=5,
        description="Max individual Telegram lesson messages per tick before grouping into a digest",
    )
    webhook_cooldown_seconds: int = Field(default=900, description="Per-symbol cooldown between webhook dispatches (any direction)")
    use_closed_candles: bool = Field(default=True, description="Evaluate only fully closed candles (excludes forming candle)")
    default_leverage: int = Field(default=5, description="Default perpetual leverage (5x isolated, hard capped)")
    margin_mode: str = Field(default="isolated", description="Perpetual margin mode (isolated/cross)")
    top_trending_limit: int = Field(default=20, description="Number of trending coins to monitor")
    min_24h_volume_usd: float = Field(default=50_000_000, description="Minimum 24h quote volume in USD ($50M)")
    min_market_cap_usd: float = Field(default=500_000_000.0, description="Market cap used for ranking; enforcement is controlled by universe_require_market_cap")
    universe_require_market_cap: bool = Field(default=True, description="Hard-reject coins below min_market_cap_usd or TradFi/unverified tokens")
    restrict_major_perp_universe: bool = Field(default=True, description="Restrict scanning to verified high-liquidity major/mid-cap USDT perps")
    max_concurrent_positions: int = Field(default=2, description="Max concurrent open positions across all broker/mode slots")
    min_open_positions: int = Field(default=2, description="Target concurrent open positions")
    position_checker_loop_interval_seconds: float = Field(default=12.0, description="Monitor loop cadence while the book is at/above min_open_positions")
    position_checker_cycle_timeout_seconds: float = Field(default=90.0, description="Hard timeout for one position_checker cycle so the loop can never stall")
    position_checker_scan_timeout_seconds: float = Field(default=20.0, description="Hard timeout for the concurrent live-candidate scan")
    position_checker_scan_interval_seconds: float = Field(default=12.0, description="Cache/reuse live-scan candidates for this many seconds")
    position_checker_db_max_age_seconds: float = Field(default=900.0, description="Max age of canonical universe DB rows used as direct-scan candidates")

    # Session / funding guard: block late-NY chop and funding-window entries.
    trading_hours_enabled: bool = Field(default=True, description="Enable the UTC trading-hours guard")
    blocked_hours_utc: str = Field(default="19:00-23:30", description="UTC window with no new automated entries")
    funding_guard_enabled: bool = Field(default=True, description="Block entries near 8h funding timestamps")
    funding_hours_utc: str = Field(default="0,8,16", description="UTC funding hours (comma-separated)")
    funding_guard_minutes: int = Field(default=5, description="No-entry buffer before/after each funding timestamp")

    # Strategy / timeframes: 15m closed-candle regime setup confirmed by 1h.
    strategy_name: str = Field(default="mtf_regime_momentum_15m", description="Active deterministic strategy")
    primary_timeframe: str = Field(default="5m", description="Execution/ATR freshness timeframe")
    structure_timeframe: str = Field(default="15m", description="Signal/regime structure timeframe")
    confirmation_timeframe: str = Field(default="15m", description="Setup timeframe closed-candle trigger")
    regime_timeframe: str = Field(default="1h", description="Higher-timeframe EMA/VWAP regime confirmation")
    min_adx_15m: float = Field(default=18.0, description="Minimum ADX(14) on 15m for regime momentum entries")
    min_regime_volume_ratio: float = Field(default=1.0, description="Minimum 15m relative-volume multiple (1.0x = normal volume accepted)")

    # Zero-idle position_checker node (LLM-assisted recovery).
    position_checker_enabled: bool = Field(default=True, description="Enable the zero-idle position_checker graph node")
    position_checker_interval_seconds: float = Field(default=1.0, description="Background position_checker cadence (seconds)")
    position_checker_audit_seconds: float = Field(default=60.0, description="LLM audit/recovery pass cadence (seconds)")
    position_checker_target_positions: int = Field(default=2, description="Zero-idle target concurrent live positions")
    position_checker_max_scan: int = Field(default=12, description="Max scanner candidates evaluated per flat-book recovery")
    position_checker_scan_concurrency: int = Field(default=10, description="Concurrent candidate evaluations in position_checker")
    position_checker_scan_batch_size: int = Field(default=25, description="Broad universe symbols scanned per tick (rotating)")
    position_checker_entry_cooldown_seconds: float = Field(default=15.0, description="Minimum seconds between flat-book recovery dispatches")
    position_checker_symbol_cooldown_seconds: float = Field(default=120.0, description="Per-symbol re-entry cooldown inside position_checker")
    position_checker_max_dispatch_attempts: int = Field(default=3, description="Max deterministic entry attempts before LLM diagnosis")
    position_checker_max_entries_per_cycle: int = Field(default=2, description="Max new positions opened per position_checker cycle")
    position_checker_only_priority_universe: bool = Field(default=True, description="Restrict direct-scan DB candidates to the configured liquid universe")
    position_checker_live_universe: str = Field(
        default=(
            "BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,BNBUSDT,LINKUSDT,AVAXUSDT,SUIUSDT,"
            "AAVEUSDT,LTCUSDT,ETCUSDT,INJUSDT,JUPUSDT,WLDUSDT,ARBUSDT,NEARUSDT,"
            "FILUSDT,XMRUSDT,TRXUSDT,DOGEUSDT,DOTUSDT,ADAUSDT"
        ),
        description="Liquid symbols scanned directly when the ready-order queue is empty",
    )
    position_checker_min_rvol: float = Field(default=0.70, description="Zero-idle live-scan minimum RVOL (recovery gate)")
    position_checker_max_spread_pct: float = Field(default=0.0015, description="Zero-idle live-scan maximum spread fraction (0.15%)")
    position_checker_min_margin_usdt: float = Field(default=2.2, description="Minimum live margin per direct position (5x isolated)")
    position_checker_min_notional_usdt: float = Field(default=5.0, description="Minimum notional for a direct live position")
    position_checker_require_market_cap: bool = Field(default=True, description="Require a verified >$500M market cap for direct live entries")
    position_checker_direct_reject_cooldown_seconds: float = Field(default=90.0, description="Seconds to skip a direct-scan symbol after a rejected dispatch")
    position_checker_llm_max_candidates: int = Field(default=8, description="Top live candidates sent to the LLM selector")
    position_checker_profit_lock_seconds: float = Field(default=2700.0, description="45-minute max hold safety cap")
    position_checker_profit_lock_min_net_pnl_usdt: float = Field(default=0.0, description="Legacy field retained for settings compatibility")
    position_checker_safety_max_seconds: float = Field(default=2700.0, description="45-minute manual market close safety hold cap (seconds)")
    disable_native_tp_orders: bool = Field(default=False, description="When false, attach native reduce_only SL + TP1/TP2 orders")
    fast_momentum_entry_enabled: bool = Field(default=True, description="Approve 1m directional momentum entries immediately across strategy_a..e")
    position_checker_fee_pct: float = Field(default=0.055, description="Taker fee percent per side for net-profit locking")
    position_checker_sync_execution: bool = Field(default=True, description="Dispatch direct orders with POST /webhook/{broker}?sync=true")
    position_checker_a2a_failure_threshold: int = Field(default=3, description="Consecutive dispatch failures before Tier-3 A2A escalation")
    position_checker_a2a_zero_cycle_threshold: int = Field(default=5, description="Zero-position cycles (with balance) before A2A escalation")
    position_checker_llm_timeout_seconds: float = Field(default=4.0, description="Hard non-blocking timeout for position_checker DeepSeek assist")

    # Strategy D (1m Pure Momentum Scalper) settings
    strategy_d_exclusive_enabled: bool = Field(
        default=False,
        description="Hard-lock engine to Strategy D only (disable legacy scanners & block A/B/C)",
    )
    ccxt_universe_scheduler_enabled: bool = Field(
        default=True,
        description="Enable background CCXT universe scanner scheduler",
    )
    strategy_d_live_execution_enabled: bool = Field(default=False, description="Enable live execution for Strategy D (keep False until backtest approved)")
    strategy_d_min_score: float = Field(default=65.0, description="Minimum weighted 0-100 setup score for Strategy D entry")
    strategy_d_strong_score: float = Field(default=85.0, description="Minimum weighted score for STRONG_LONG/STRONG_SHORT")
    strategy_d_tp1_pct: float = Field(default=0.005, description="Strategy D TP1 price move (0.5%)")
    strategy_d_tp2_pct: float = Field(default=0.009, description="Strategy D TP2 price move (0.8%-1.0%)")
    strategy_d_sl_atr_mult: float = Field(default=1.5, description="Strategy D ATR14 stop-loss multiplier")
    strategy_d_max_sl_pct: float = Field(default=0.008, description="Strategy D maximum SL price risk cap (0.8%)")
    strategy_d_max_spread_pct: float = Field(default=0.15, description="Strategy D hard spread cap (%)")
    strategy_d_min_depth_usd: float = Field(default=500.0, description="Strategy D minimum L5 orderbook liquidity (USD)")
    strategy_d_stagnation_bars: int = Field(default=4, description="Strategy D closed 1m candles before stagnation exit (3-5)")
    strategy_d_max_hold_bars: int = Field(default=10, description="Strategy D max hold duration in 1m candles")
    strategy_d_loss_cooldown_seconds: float = Field(default=900.0, description="Strategy D post-loss symbol cooldown (seconds)")

    # Adaptive Net-Profit 1m Position Checker settings (keep disabled in LIVE until backtest reviewed)
    adaptive_position_checker_enabled: bool = Field(default=False, description="Enable live Adaptive Net-Profit Position Checker exits (False = shadow/audit only)")
    adaptive_pc_early_profit_seconds: float = Field(default=30.0, description="Early net profit evaluation window (seconds)")
    adaptive_pc_standard_profit_seconds: float = Field(default=60.0, description="Standard net profit evaluation window (seconds)")
    adaptive_pc_early_profit_target_usdt: float = Field(default=0.12, description="Net PnL target for early/standard capture (USDT)")
    adaptive_pc_protection_activation_usdt: float = Field(default=0.06, description="Peak net PnL activating profit floor (USDT)")
    adaptive_pc_trailing_ratio: float = Field(default=0.80, description="Trailing floor ratio above $0.50 peak net PnL")
    adaptive_pc_stagnation_seconds: float = Field(default=90.0, description="Stagnation exit timeout (seconds)")
    adaptive_pc_stagnation_min_pnl_usdt: float = Field(default=0.03, description="Minimum net PnL at stagnation timeout (USDT)")
    adaptive_pc_weak_momentum_seconds: float = Field(default=120.0, description="Weak momentum exit timeout (seconds)")
    adaptive_pc_time_stop_seconds: float = Field(default=180.0, description="Extended time-stop check (seconds)")
    adaptive_pc_time_stop_min_pnl_usdt: float = Field(default=0.05, description="Minimum net PnL at 180s time stop (USDT)")
    adaptive_pc_max_holding_seconds: float = Field(default=300.0, description="Absolute max holding time (seconds)")
    adaptive_pc_adaptive_protection: bool = Field(default=True, description="Enable stepped monotonic profit-floor protection")
    adaptive_pc_momentum_extension: bool = Field(default=True, description="Allow strong 1m momentum to extend past 30s/60s target")
    adaptive_pc_exchange_native_sl_required: bool = Field(default=True, description="Require and preserve exchange-native protective SL")
    adaptive_pc_reduce_only_exits: bool = Field(default=True, description="Use reduce-only orders for checker exits")

    # Ready-order queue producer (deterministic-first).
    order_list_enabled: bool = Field(default=True, description="Enable the order_list ready-order queue producer node")
    order_list_redis_key: str = Field(default="vibte:order_list_queue", description="Redis sorted-set key for ready orders")
    order_list_max_depth: int = Field(default=10, description="Maximum ready orders kept in the queue")
    order_list_ttl_seconds: float = Field(default=45.0, description="Per-order logical TTL before it is stale")
    order_list_refresh_seconds: float = Field(default=2.0, description="Minimum seconds between queue refreshes")
    order_list_max_candidates: int = Field(default=30, description="Max universe candidates considered per refresh")
    order_list_eval_limit: int = Field(default=16, description="Max candidates fully evaluated per refresh")
    order_list_scan_concurrency: int = Field(default=8, description="Concurrent candidate evaluation in order_list")
    order_list_min_rvol: float = Field(default=1.0, description="Minimum relative volume accepted into the queue")
    order_list_max_spread_pct: float = Field(default=0.003, description="Maximum spread fraction accepted into the queue")
    order_list_min_margin_usdt: float = Field(default=2.5, description="Minimum per-order margin (5x isolated)")
    order_list_max_margin_usdt: float = Field(default=10.0, description="Maximum per-order margin (5x isolated)")
    order_list_min_notional_usdt: float = Field(default=10.0, description="Global minimum order notional before queueing")
    order_list_sl_roi_pct: float = Field(default=7.5, description="Queued SL ROI percent (recomputed at execution)")
    order_list_tp1_roi_pct: float = Field(default=8.0, description="Queued TP1 ROI percent (recomputed at execution)")
    order_list_tp2_roi_pct: float = Field(default=12.0, description="Queued TP2 ROI percent (recomputed at execution)")
    order_list_leverage: int = Field(default=5, description="Queued leverage (isolated) for pre-sizing")
    order_list_llm_timeout_seconds: float = Field(default=4.0, description="Hard non-blocking timeout for order_list DeepSeek assist")
    order_list_priority_symbols: str = Field(
        default="SOLUSDT,ETHUSDT,XRPUSDT,DOGEUSDT,WLDUSDT,STRKUSDT,ZECUSDT,HYPEUSDT",
        description="Liquid symbols prioritised for the ready-order queue",
    )

    # A2A escalation (Tier 3) to local coding agents.
    a2a_escalation_enabled: bool = Field(default=True, description="Enable Tier-3 A2A escalation")
    a2a_agent_endpoints: str = Field(default="", description="Comma-separated A2A/JSON-RPC coding-agent endpoints")
    a2a_escalation_method: str = Field(default="tasks/send", description="A2A JSON-RPC method (tasks/send or message/send)")
    a2a_escalation_cooldown_seconds: float = Field(default=600.0, description="Deduplication cooldown for A2A escalations")
    a2a_escalation_timeout_seconds: float = Field(default=3.0, description="Per-endpoint A2A HTTP timeout")
    require_1h_vwap: bool = Field(default=True, description="Require 15m and 1h close on the VWAP side of the trade")

    # Same-side SL circuit breaker (2 hits inside 2h -> block direction 2h).
    circuit_breaker_db: str = Field(default="", description="SQLite path for the same-side SL circuit breaker")
    circuit_breaker_window_seconds: int = Field(default=7200, description="Same-side SL lookback window")
    circuit_breaker_block_seconds: int = Field(default=7200, description="Direction block duration after two same-side SLs")
    circuit_breaker_same_side_hits: int = Field(default=2, description="Same-side SL hits required to arm the breaker")
    circuit_breaker_enabled: bool = Field(default=True, description="Enable the same-side SL circuit breaker")
    symbol_post_close_cooldown_seconds: int = Field(default=1800, description="Block same-symbol re-entry after any LangGraph close")
    guardian_regime_flip_min_hold_seconds: float = Field(default=900.0, description="Minimum LIVE position age before a regime-flip market exit")
    guardian_regime_flip_min_loss_roi: float = Field(default=5.0, description="Minimum loss magnitude (ROI %) before a regime-flip market exit")

    # Always-on opportunity hunter (slot-aware, 3 regimes, 15s loop).
    hunter_enabled: bool = Field(default=True, description="Run the always-on multi-regime opportunity hunter")
    hunter_tick_seconds: float = Field(default=15.0, description="Autonomous opportunity hunter tick interval")
    hunter_watchdog_seconds: float = Field(default=30.0, description="Internal hunter watchdog check interval")
    hunter_max_tick_seconds: float = Field(default=45.0, description="Restart the hunter if one tick hangs beyond this")
    hunter_heartbeat_seconds: float = Field(default=60.0, description="SUBAGENT_HEARTBEAT log interval")
    hunter_universe_ttl_seconds: float = Field(default=60.0, description="Candidate universe cache TTL for the hunter")
    hunter_max_scan_candidates: int = Field(default=30, description="Candidates evaluated per hunter tick (rotating across the full universe)")
    hunter_flat_tick_seconds: float = Field(default=5.0, description="Fast aggressive scan tick interval while flat (0 open positions)")
    hunter_flat_max_scan_candidates: int = Field(default=60, description="Expanded rotating scan breadth while flat (0 open positions)")
    hunter_min_rr: float = Field(default=0.80, description="Minimum blended risk:reward ratio for autonomous supervisor execution")
    hunter_scan_concurrency: int = Field(default=10, description="Concurrent candidate evaluations per hunter tick")
    hunter_symbol_cooldown_seconds: float = Field(default=600.0, description="Do not re-enter the same hunter symbol within this window")
    target_positions_per_broker: int = Field(default=4, description="Hunter target open positions per broker (Binance/Bybit fallback)")

    # Persistence
    checkpoint_db: str = Field(default="data/breakout_checkpoints.sqlite", description="SQLite checkpoint database")
    guardian_checkpoint_db: str = Field(
        default="data/guardian_checkpoints.sqlite",
        description="SQLite checkpoint database for the LangGraph live-position guardian",
    )

    # Runtime mode – used by position controller and monitor to distinguish DEMO/LIVE/MONITOR behavior
    mode: str = Field(default="MONITOR", description="Runtime mode: DEMO / LIVE / MONITOR")

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    # Supertrend Scanner Configuration
    super_trend_period: int = Field(default=10, description="Supertrend ATR period")
    super_trend_multiplier: float = Field(default=3.0, description="Supertrend multiplier")
    super_trend_timeframe: str = Field(default="15m", description="Supertrend timeframe")
    super_trend_tp1_pct: float = Field(default=0.12, description="TP1 percentage (12%)")
    super_trend_tp2_pct: float = Field(default=0.16, description="TP2 percentage (16%)")
    super_trend_sl_pct: float = Field(default=0.075, description="SL percentage (7.5%)")
    super_trend_scan_interval: int = Field(default=300, description="Supertrend scan interval seconds")

    # Multi-Exchange Demo Configuration (Binance, Bybit, OKX)
    enabled_exchanges: str = Field(
        default="binance,bybit,okx",
        description="Comma-separated enabled exchanges",
    )
    demo_only: bool = Field(default=True, description="Enforce demo/sandbox trading")

    # 1:1 Live-Realistic 24/7 Demo Practice & Qdrant RAG Training Lab
    demo_training_lab_enabled: bool = Field(
        default=True,
        description="Run 24/7 1:1 LIVE-realistic Demo Practice & Training Lab",
    )
    demo_simulated_equity_usdt: float = Field(
        default=36.0,
        description="Simulated micro-account equity cap on DEMO (USDT, mirrors live account)",
    )
    demo_max_total_open_positions: int = Field(
        default=6,
        description="Max concurrent open DEMO practice positions total across all brokers",
    )
    demo_max_open_positions_per_broker: int = Field(
        default=2,
        description="Max concurrent open DEMO practice positions per broker",
    )
    demo_training_tick_seconds: float = Field(
        default=30.0,
        description="Demo Practice Lab scan interval (seconds)",
    )
    demo_symbol_cooldown_seconds: int = Field(
        default=1800,
        description="30-minute post-close per-symbol cooldown for DEMO practice trades",
    )

    binance_demo_enabled: bool = Field(default=True)
    binance_demo_api_key: str = Field(default="")
    binance_demo_api_secret: str = Field(default="")
    binance_demo_futures_base_url: str = Field(default="https://testnet.binancefuture.com")
    binance_demo_base_url: str = Field(default="https://demo-fapi.binance.com")

    bybit_demo_enabled: bool = Field(default=True)
    bybit_demo_execution_enabled: bool = Field(default=True)
    bybit_demo_api_key: str = Field(default="")
    bybit_demo_api_secret: str = Field(default="")
    bybit_demo_base_url: str = Field(default="https://api-demo.bybit.com")

    okx_demo_enabled: bool = Field(default=True)
    okx_demo_execution_enabled: bool = Field(default=True)
    okx_demo_api_key: str = Field(default="")
    okx_demo_api_secret: str = Field(default="")
    okx_demo_passphrase: str = Field(default="")
    okx_demo_base_url: str = Field(default="https://www.okx.com")

    # Telegram & Database Paths
    system_change_alerts_enabled: bool = Field(
        default=False,
        description="Send SYSTEM & STRATEGY CHANGE ALERT messages to Telegram",
    )
    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")
    telegram_dedup_db: str = Field(default="", description="SQLite path for persistent Telegram alert dedup")
    telegram_audit_url: str = Field(
        default="",
        description="Panel audit endpoint for outbound Telegram sends (defaults to WEBHOOK_URL host + /internal/telegram-audit)",
    )
    telegram_audit_db: str = Field(
        default="",
        description="Optional direct SQLite path for the Telegram audit table (overrides telegram_audit_url)",
    )
    telegram_audit_timeout: float = Field(default=2.0, description="Telegram audit request timeout (seconds)")
    trade_db_path: str = Field(default="/data/trade.db")
    scanner_db_path: str = Field(default="/scanner_data/momentum.db")

    @model_validator(mode="after")
    def resolve_deepseek_config(self) -> "Settings":
        """Resolve the official DeepSeek endpoint/key and standard aliases.

        Accepts either DEEPSEEK_API_KEY or OPENAI_API_KEY, and either
        DEEPSEEK_API_BASE or OPENAI_API_BASE. DEEPSEEK_* wins when both are set.
        """
        if not self.deepseek_api_key:
            self.deepseek_api_key = (os.getenv("OPENAI_API_KEY") or "").strip()

        if "deepseek_api_base" not in self.model_fields_set:
            openai_base = (os.getenv("OPENAI_API_BASE") or "").strip()
            if openai_base:
                self.deepseek_api_base = openai_base

        self.deepseek_api_base = (
            self.deepseek_api_base or "https://api.deepseek.com"
        ).strip().rstrip("/")
        # Permanent cost guard: every call is locked to deepseek-chat,
        # regardless of an inherited or stale env/config value.
        self.deepseek_model = resolve_deepseek_model(
            self.deepseek_api_base, self.deepseek_model or DEFAULT_DEEPSEEK_MODEL
        )
        # Lock sub-agent routing to deepseek-chat; honor CORE_DECISION_MODEL env override for supervisor head.
        self.subagent_model = SUBAGENT_MODEL
        self.core_decision_model = (self.core_decision_model or CORE_DECISION_MODEL).strip() or CORE_DECISION_MODEL
        if self.deepseek_timeout <= 0:
            self.deepseek_timeout = 15.0
        if self.subagent_timeout_seconds <= 0:
            self.subagent_timeout_seconds = SUBAGENT_TIMEOUT_SECONDS
        if self.core_decision_timeout_seconds <= 0:
            self.core_decision_timeout_seconds = CORE_DECISION_TIMEOUT_SECONDS
        if self.subagent_max_tokens <= 0:
            self.subagent_max_tokens = SUBAGENT_MAX_TOKENS
        if self.core_decision_max_tokens <= 0:
            self.core_decision_max_tokens = CORE_DECISION_MAX_TOKENS
        return self

    @model_validator(mode="after")
    def clamp_execution_leverage(self) -> "Settings":
        """Never allow automated leverage above 5x, even via env/legacy values."""
        self.default_leverage = max(1, min(HARD_MAX_LEVERAGE, int(self.default_leverage)))
        self.target_leverage = max(1, min(HARD_MAX_LEVERAGE, int(self.target_leverage)))
        self.binance_leverage = max(1, min(HARD_MAX_LEVERAGE, int(self.binance_leverage)))
        if self.max_position_margin_usdt > 0:
            self.max_position_margin_usdt = min(
                6.0, max(self.min_position_margin_usdt, self.max_position_margin_usdt)
            )
        if self.min_position_margin_usdt > self.max_position_margin_usdt:
            self.min_position_margin_usdt = self.max_position_margin_usdt
        # OKX small-balance lane: $3.50-$4.60 isolated, one slot only.
        self.okx_min_margin_usdt = min(
            6.0, max(1.0, float(self.okx_min_margin_usdt or 3.5))
        )
        self.okx_max_margin_usdt = min(
            6.0, max(self.okx_min_margin_usdt, float(self.okx_max_margin_usdt or 3.8))
        )
        self.okx_max_open_positions = max(1, int(self.okx_max_open_positions or 1))
        self.okx_balance_allocation_pct = min(
            1.0, max(0.05, float(self.okx_balance_allocation_pct or 0.72))
        )
        if self.max_position_notional_usd > 0:
            self.max_position_notional_usd = min(
                30.0,
                max(self.min_position_notional_usd, self.max_position_notional_usd),
            )
        if self.min_position_notional_usd > self.max_position_notional_usd:
            self.min_position_notional_usd = self.max_position_notional_usd
        # Zero-tolerance ISOLATED margin only — never allow cross margin.
        self.margin_mode = "isolated"
        # Hard-cap base and dynamic SL ROI at 7.5% (0.075) regardless of env overrides.
        self.sl_roi_pct = min(HARD_MAX_SL_ROI, max(0.01, float(self.sl_roi_pct)))
        self.max_dynamic_sl_roi = min(
            HARD_MAX_SL_ROI, max(self.sl_roi_pct, float(self.max_dynamic_sl_roi))
        )
        return self

    @field_validator("risk_per_trade_pct", "atr_multiplier_sl", "atr_multiplier_tp", "min_risk_reward")
    @classmethod
    def validate_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Must be positive")
        return v

    @field_validator("guardian_max_hold_seconds")
    @classmethod
    def _clamp_hard_hold_cap(cls, value: float) -> float:
        """Clamp max hold safety timeout within [1s, 2700s (45m)]."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 2700.0
        return max(1.0, min(2700.0, number))

    @field_validator("breakout_lookback", "atr_period", "top_trending_limit")
    @classmethod
    def validate_positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Must be positive integer")
        return v

    @field_validator("exchange_market_type")
    @classmethod
    def validate_market_type(cls, v: str) -> str:
        if v not in ("spot", "swap", "future", "option"):
            raise ValueError("Invalid market type")
        return v

    def get_enabled_exchanges(self) -> list[str]:
        """Return ordered list of enabled exchange IDs."""
        raw = [x.strip().lower() for x in self.enabled_exchanges.split(",") if x.strip()]
        flags = {
            "binance": self.binance_demo_enabled,
            "bybit": self.bybit_demo_enabled,
            "okx": self.okx_demo_enabled,
        }
        return [ex for ex in raw if flags.get(ex, True)]

    def has_any_exchange_credentials(self) -> bool:
        """Check whether legacy single-exchange or any demo exchange credentials exist."""
        if self.exchange_api_key and self.exchange_api_secret:
            return True
        return any([
            bool(self.binance_demo_api_key and self.binance_demo_api_secret),
            bool(self.bybit_demo_api_key and self.bybit_demo_api_secret),
            bool(self.okx_demo_api_key and self.okx_demo_api_secret and self.okx_demo_passphrase),
        ])


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Export for convenience
settings = get_settings()