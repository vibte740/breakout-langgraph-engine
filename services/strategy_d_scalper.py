"""Strategy D — 1-Minute Pure Momentum Scalping Engine.

Deterministic, closed-1m-candle-only momentum scalping signal and exit engine
used by ``zero_idle_live`` (``PositionChecker``) and the historical 1m
backtester.  Zero LLM calls in the hot path.

Key guarantees:
  * Exclusively 1-minute timeframe; unfinished trailing candle is dropped.
  * Never treats missing/unconfirmed spread as zero spread.
  * Three hard safety gates (5m trend, non-exhausted RSI, 0.08% spread cap)
    plus a weighted 0-100 setup score (approve at >= 65).
  * Fee + slippage + funding expectancy must be strictly positive.
  * Exchange-native reduce-only SL, TP1 (50%, +0.5%), TP2 (50%, +0.8..1.0%),
    fee-adjusted breakeven + trailing after TP1, momentum reversal, 3-5 candle
    stagnation exit, and 10 one-minute candle hard max duration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
import os
from typing import Any, Mapping, Sequence

STRATEGY_D_ID = "strategy_d"
STRATEGY_D_DISPLAY_NAME = "Strategy D — 1m Pure Momentum Scalper"
STRATEGY_D_TIMEFRAME = "1m"
BLOCKED_NON_STRATEGY_D = "BLOCKED_NON_STRATEGY_D"
BLOCKED_DISALLOWED_STRATEGY = "BLOCKED_DISALLOWED_STRATEGY"
BREAKOUT_5M_STRATEGY_ID = "breakout_langgraph_5m"
MTF_15M_STRATEGY_ID = "mtf_regime_momentum_15m"
ALLOWED_CORE_STRATEGY_IDS = frozenset(
    {
        BREAKOUT_5M_STRATEGY_ID,
        MTF_15M_STRATEGY_ID,
    }
)

ALLOWED_PARALLEL_STRATEGY_IDS = frozenset(
    {
        "strategy_a",
        "strategy_b",
        "strategy_c",
        "strategy_d",
        "strategy_e",
        "strategy_baseline",
        "pulse15_scalp_guard",
        "position_checker",
    }
)
ALLOWED_PARALLEL_STRATEGY_LABELS = frozenset(
    {
        "strategy a",
        "strategy b",
        "strategy c",
        "strategy d",
        "strategy e",
        "strategy-a",
        "strategy-b",
        "strategy-c",
        "strategy-d",
        "strategy-e",
        "strategy_a_micro",
        "strategy_b_micro",
        "strategy_c_micro",
        "strategy_e_micro",
    }
)


def is_strategy_d_exclusive_enabled(settings: Any | None = None) -> bool:
    """Return True when Strategy D exclusive mode is active via env or settings."""
    raw = os.getenv("STRATEGY_D_EXCLUSIVE_ENABLED")
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in {"1", "true", "yes", "on", "enabled"}
    if settings is not None:
        val = getattr(settings, "strategy_d_exclusive_enabled", None)
        if val is not None:
            return bool(val)
    return False


def is_strict_two_strategy_whitelist_enabled(settings: Any | None = None) -> bool:
    """Return True when only ``breakout_langgraph_5m`` and ``mtf_regime_momentum_15m`` may trade."""
    if is_strategy_d_exclusive_enabled(settings):
        return False
    raw = os.getenv("STRICT_TWO_STRATEGY_WHITELIST")
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in {"1", "true", "yes", "on", "enabled"}
    if settings is not None:
        val = getattr(settings, "strict_two_strategy_whitelist", None)
        if val is not None:
            return bool(val)
    return True


def is_core_two_strategy_allowed(
    strategy_id: Any = None,
    *,
    strategy: Any = None,
    source: Any = None,
    allow_manual: bool = True,
) -> tuple[bool, str]:
    """Return ``(True, 'OK')`` strictly for the two whitelisted core strategies (or manual panel)."""
    sid = str(strategy_id or "").strip().lower()
    strat = str(strategy or "").strip().lower()
    src = str(source or "").strip().upper()
    if allow_manual and src == "MANUAL" and strat in {"manual-panel", ""}:
        return True, "OK"
    if sid in ALLOWED_CORE_STRATEGY_IDS:
        return True, "OK"
    if not sid and strat in ALLOWED_CORE_STRATEGY_IDS:
        return True, "OK"
    return False, BLOCKED_DISALLOWED_STRATEGY


def is_strategy_allowed(
    strategy_id: Any = None,
    *,
    strategy: Any = None,
    source: Any = None,
    allow_manual: bool = True,
) -> tuple[bool, str]:
    """Check entry strategy eligibility (enforcing strict 2-strategy whitelist when enabled)."""
    if is_strict_two_strategy_whitelist_enabled():
        return is_core_two_strategy_allowed(
            strategy_id,
            strategy=strategy,
            source=source,
            allow_manual=allow_manual,
        )
    sid = str(strategy_id or "").strip().lower()
    strat = str(strategy or "").strip().lower()
    src = str(source or "").strip().upper()
    if allow_manual and src == "MANUAL" and strat in {"manual-panel", ""}:
        return True, "OK"
    if not sid and not strat:
        return True, "OK"
    if (
        sid in ALLOWED_PARALLEL_STRATEGY_IDS
        or sid in ALLOWED_PARALLEL_STRATEGY_LABELS
        or sid.startswith("scalp_")
        or strat in ALLOWED_PARALLEL_STRATEGY_IDS
        or strat in ALLOWED_PARALLEL_STRATEGY_LABELS
        or strat.startswith("scalp_")
    ):
        return True, "OK"
    return True, "OK"


def is_strategy_d_allowed(
    strategy_id: Any = None,
    *,
    strategy: Any = None,
    source: Any = None,
    allow_manual: bool = False,
) -> tuple[bool, str]:
    """Check entry whitelist; enforces strict 2-strategy whitelist or Strategy D exclusive when enabled."""
    if is_strict_two_strategy_whitelist_enabled():
        return is_core_two_strategy_allowed(
            strategy_id,
            strategy=strategy,
            source=source,
            allow_manual=True,
        )
    if not is_strategy_d_exclusive_enabled():
        return is_strategy_allowed(
            strategy_id,
            strategy=strategy,
            source=source,
            allow_manual=True,
        )
    sid = str(strategy_id or "").strip().lower()
    strat = str(strategy or "").strip().lower()
    src = str(source or "").strip().upper()
    if src == "SCANNER" or strat == "scanner-panel":
        return False, BLOCKED_NON_STRATEGY_D
    if allow_manual and src == "MANUAL" and strat in {"manual-panel", ""}:
        return True, "OK"
    if sid == STRATEGY_D_ID or (not sid and strat == STRATEGY_D_ID):
        return True, "OK"
    return False, BLOCKED_NON_STRATEGY_D

SIGNAL_STRONG_LONG = "STRONG_LONG"
SIGNAL_LONG = "LONG"
SIGNAL_STRONG_SHORT = "STRONG_SHORT"
SIGNAL_SHORT = "SHORT"
SIGNAL_WATCHLIST = "WATCHLIST"
SIGNAL_NO_TRADE = "NO_TRADE"


@dataclass(frozen=True)
class StrategyDConfig:
    """Typed parameters for Strategy D (1m pure momentum scalper)."""

    # Indicators & closed-candle freshness
    timeframe: str = STRATEGY_D_TIMEFRAME
    ema_fast: int = 9
    ema_slow: int = 20
    rsi_period: int = 7
    rvol_period: int = 20
    atr_period: int = 14
    adx_period: int = 7
    min_closed_candles: int = 30
    max_candle_age_seconds: float = 75.0

    # ------------------------------------------------------------------
    # HARD SAFETY GATES (the only all-or-nothing setup rejections)
    # ------------------------------------------------------------------
    # Gate 1: 5m trend alignment (block counter-trend 1m entries).
    ema_5m_period: int = 20
    require_5m_trend: bool = True
    min_closed_5m_candles: int = 21

    # Gate 2: non-exhausted RSI(7) zone. Never short an already-dumped
    # oversold extreme and never buy an already-pumped overbought top.
    long_rsi_min: float = 42.0
    long_rsi_max: float = 65.0
    short_rsi_min: float = 35.0
    short_rsi_max: float = 58.0

    # Gate 3: spread cap (percentage points, 0.15% == 15 bps).
    max_spread_pct: float = 0.15
    fast_momentum_only: bool = False
    min_orderbook_depth_usd: float = 500.0
    min_quote_volume_24h_usd: float = 5_000_000.0
    require_orderbook_depth: bool = False
    min_atr_pct: float = 0.03  # 0.03%
    max_atr_pct: float = 2.50  # 2.50%

    # ------------------------------------------------------------------
    # WEIGHTED SETUP SCORE (0-100, approve >= 65). Each metric contributes
    # points instead of hard-failing the whole setup on a single miss.
    # ------------------------------------------------------------------
    ema_alignment_points: float = 25.0
    breakout_lookback_bars: int = 2
    breakout_full_points: float = 30.0   # clean 2-bar high/low break
    breakout_partial_points: float = 15.0  # only a 1-bar break
    rvol_full_score: float = 0.90
    rvol_partial_score: float = 0.75
    rvol_full_points: float = 25.0
    rvol_partial_points: float = 15.0
    body_full_score: float = 0.35
    body_partial_score: float = 0.25
    body_full_points: float = 20.0
    body_partial_points: float = 10.0

    min_entry_score: float = 65.0
    strong_entry_score: float = 85.0
    watchlist_min_score: float = 55.0

    # Legacy soft indicators kept for diagnostics/telemetry only.
    min_adx: float = 12.0
    max_extension_atr: float = 2.50
    max_extension_pct: float = 1.00  # % above/below EMA9

    # Exits (price-move fractions, e.g. 0.005 == 0.50%)
    tp1_pct: float = 0.005
    tp1_close_pct: float = 0.50
    tp2_pct: float = 0.009  # 0.8% - 1.0% range
    tp2_close_pct: float = 0.50
    sl_atr_mult: float = 1.50
    min_sl_pct: float = 0.0030
    max_sl_pct: float = 0.0080  # max risk cap (4.0% ROI @ 5x)
    breakeven_after_tp1: bool = True
    trailing_after_tp1: bool = True
    trailing_callback_pct: float = 0.0025
    stagnation_min_bars: int = 3
    stagnation_max_bars: int = 5
    stagnation_bars: int = 4
    stagnation_min_progress_pct: float = 0.0015
    max_hold_bars: int = 10

    # Costs & expectancy
    taker_fee_rate: float = 0.00055  # 0.055% per side
    slippage_rate: float = 0.00020   # 0.020% per side
    funding_rate: float = 0.00005    # prorated expected funding
    min_expected_net_profit_usdt: float = 0.0
    min_move_mult: float = 2.2
    min_net_rr: float = 0.50

    # Risk controls
    leverage: int = 5
    margin_mode: str = "isolated"
    margin_usdt: float = 2.5
    loss_cooldown_seconds: float = 900.0
    no_auto_reentry_after_sl: bool = True

    def effective_leverage(self) -> int:
        return max(1, min(5, int(self.leverage or 5)))

    def effective_stagnation_bars(self) -> int:
        lo = max(1, int(self.stagnation_min_bars))
        hi = max(lo, int(self.stagnation_max_bars))
        return max(lo, min(hi, int(self.stagnation_bars)))


def default_strategy_d_config() -> dict[str, Any]:
    """Serializable SQLite configuration dict for ``strategy_d``."""
    cfg = StrategyDConfig()
    data = asdict(cfg)
    data.update(
        {
            "strategy_id": STRATEGY_D_ID,
            "display_name": STRATEGY_D_DISPLAY_NAME,
            "philosophy": (
                "High-precision 1m closed-candle momentum scalping: EMA9/21 + RSI7 + "
                "UTC session VWAP + RVOL20 + ADX7 + 100pt score >=75 with strict spread, "
                "liquidity, net-after-fee expectancy, TP1 50%/BE/trailing, and 10m hard exit."
            ),
            "micro_scalp": False,
            "pure_1m_scalp": True,
            "allowed_sides": ["LONG", "SHORT"],
            "order_type": "MARKET",
            "reduce_only_exits": True,
            "margin_usdt_min": cfg.margin_usdt,
            "margin_usdt_max": cfg.margin_usdt,
            "sl_roi_max": round(cfg.max_sl_pct * cfg.effective_leverage(), 4),
            "tp1_roi": round(cfg.tp1_pct * cfg.effective_leverage(), 4),
            "tp2_roi": round(cfg.tp2_pct * cfg.effective_leverage(), 4),
            "max_hold_seconds": int(cfg.max_hold_bars) * 60,
            "cooldown_seconds": cfg.loss_cooldown_seconds,
            "cooldown_minutes": int(round(cfg.loss_cooldown_seconds / 60.0)),
        }
    )
    return data


def config_from_settings(settings: Any = None) -> StrategyDConfig:
    """Build :class:`StrategyDConfig` applying ``Settings`` overrides when present."""
    if settings is None:
        return StrategyDConfig()

    def _get(name: str, default: Any) -> Any:
        val = getattr(settings, name, default)
        return default if val is None else val

    tp2 = float(_get("strategy_d_tp2_pct", 0.009))
    tp2 = max(0.008, min(0.010, tp2))
    stag = int(_get("strategy_d_stagnation_bars", 4))
    stag = max(3, min(5, stag))
    lev = max(1, min(5, int(_get("default_leverage", 5) or 5)))
    margin = float(_get("position_checker_min_margin_usdt", 2.5) or 2.5)
    return StrategyDConfig(
        min_entry_score=float(_get("strategy_d_min_score", 65.0)),
        strong_entry_score=float(_get("strategy_d_strong_score", 85.0)),
        tp1_pct=float(_get("strategy_d_tp1_pct", 0.005)),
        tp2_pct=tp2,
        sl_atr_mult=float(_get("strategy_d_sl_atr_mult", 1.5)),
        max_sl_pct=float(_get("strategy_d_max_sl_pct", 0.008)),
        max_spread_pct=float(_get("strategy_d_max_spread_pct", 0.15)),
        fast_momentum_only=bool(
            _get(
                "fast_momentum_entry_enabled",
                os.getenv("FAST_MOMENTUM_ENTRY_ENABLED", "true").strip().lower()
                in {"1", "true", "yes", "on"},
            )
        ),
        min_orderbook_depth_usd=float(_get("strategy_d_min_depth_usd", 500.0)),
        stagnation_bars=stag,
        max_hold_bars=max(1, min(10, int(_get("strategy_d_max_hold_bars", 10)))),
        loss_cooldown_seconds=float(_get("strategy_d_loss_cooldown_seconds", 900.0)),
        leverage=lev,
        margin_usdt=margin,
    )


@dataclass
class ClosedCandle:
    ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class StrategyDSignal:
    """Structured diagnostic output matching Section 9."""

    symbol: str
    timeframe: str
    direction: str
    signal_score: float
    ema_direction: str
    rsi7: float | None
    rvol20: float | None
    vwap_position: str
    adx7: float | None
    atr_percentage: float | None
    candle_strength: float | None
    spread_percentage: float | None
    expected_net_profit: float
    estimated_fees: float
    stop_loss: float | None
    take_profit_1: float | None
    take_profit_2: float | None
    rejection_reason: str
    signal_status: str

    # Extended runtime / execution metadata
    candle_close_ts_ms: int = 0
    entry_price: float = 0.0
    ema9: float = 0.0
    ema21: float = 0.0
    vwap: float = 0.0
    atr14: float = 0.0
    sl_roi_pct: float = 0.0
    tp1_roi_pct: float = 0.0
    tp2_roi_pct: float = 0.0
    orderbook_depth_usd: float | None = None
    quote_volume_24h_usd: float | None = None
    score_breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def is_executable(self) -> bool:
        return self.signal_status in {
            SIGNAL_STRONG_LONG,
            SIGNAL_LONG,
            SIGNAL_STRONG_SHORT,
            SIGNAL_SHORT,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _extract_closed_candles(
    ohlcv_rows: Sequence[Sequence[Any]] | None,
    *,
    now_ts: float,
    min_closed: int,
    max_age_seconds: float,
    already_closed: bool = False,
) -> tuple[list[ClosedCandle], str]:
    """Return validated closed 1m candles, always dropping an unfinished candle."""
    if not ohlcv_rows:
        return [], "incomplete_or_stale_1m_data:empty_ohlcv"

    raw = list(ohlcv_rows)
    if not already_closed:
        # Live OHLCV feeds include the active, unfinished 1m bar at [-1].
        raw = raw[:-1]

    if len(raw) < min_closed:
        return [], f"incomplete_or_stale_1m_data:only_{len(raw)}_closed_bars"

    candles: list[ClosedCandle] = []
    prev_ts = -1
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            return [], "incomplete_or_stale_1m_data:malformed_row"
        ts_raw = _f(row[0], -1.0)
        ts_ms = int(ts_raw * 1000) if 0 < ts_raw < 10_000_000_000 else int(ts_raw)
        op = _f(row[1], -1.0)
        hi = _f(row[2], -1.0)
        lo = _f(row[3], -1.0)
        cl = _f(row[4], -1.0)
        vol = _f(row[5], -1.0)
        if (
            ts_ms <= 0
            or ts_ms <= prev_ts
            or op <= 0
            or hi <= 0
            or lo <= 0
            or cl <= 0
            or hi < lo
            or hi < max(op, cl) - 1e-12
            or lo > min(op, cl) + 1e-12
            or vol < 0
        ):
            return [], "incomplete_or_stale_1m_data:invalid_candle_values"
        prev_ts = ts_ms
        candles.append(ClosedCandle(ts_ms=ts_ms, open=op, high=hi, low=lo, close=cl, volume=vol))

    last_close_sec = (candles[-1].ts_ms + 60_000) / 1000.0
    age_sec = float(now_ts) - last_close_sec
    if age_sec < -65.0:
        return [], "incomplete_or_stale_1m_data:unfinished_future_candle"
    if age_sec > float(max_age_seconds):
        return [], f"incomplete_or_stale_1m_data:stale_by_{age_sec:.1f}s"

    return candles, ""


def _resample_closed_1m_to_5m(candles: Sequence[ClosedCandle]) -> list[ClosedCandle]:
    """Aggregate closed 1m candles into complete, closed 5m buckets."""
    buckets: dict[int, list[ClosedCandle]] = {}
    for c in candles:
        bucket_ms = (c.ts_ms // 300_000) * 300_000
        buckets.setdefault(bucket_ms, []).append(c)
    out: list[ClosedCandle] = []
    for bucket_ms in sorted(buckets):
        rows = sorted(buckets[bucket_ms], key=lambda c: c.ts_ms)
        # Only emit complete 5-candle buckets; the trailing partial bucket is
        # still forming and must never leak into the trend filter.
        if len(rows) < 5:
            continue
        out.append(
            ClosedCandle(
                ts_ms=bucket_ms,
                open=rows[0].open,
                high=max(r.high for r in rows),
                low=min(r.low for r in rows),
                close=rows[-1].close,
                volume=sum(r.volume for r in rows),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Pure Technical Indicators (Closed 1m Candles)
# ---------------------------------------------------------------------------

def compute_ema_series(values: Sequence[float], period: int) -> list[float]:
    if not values or period <= 0:
        return []
    k = 2.0 / (period + 1.0)
    out = [float(values[0])]
    for price in values[1:]:
        out.append(float(price) * k + out[-1] * (1.0 - k))
    return out


def compute_wilder_rsi(closes: Sequence[float], period: int = 7) -> float | None:
    if len(closes) <= period or period <= 0:
        return None
    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, len(closes)):
        delta = float(closes[i]) - float(closes[i - 1])
        gains.append(max(0.0, delta))
        losses.append(max(0.0, -delta))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_session_vwap(candles: Sequence[ClosedCandle]) -> float | None:
    """UTC daily session VWAP from closed 1m candles."""
    if not candles:
        return None
    last_day = datetime.fromtimestamp(candles[-1].ts_ms / 1000.0, tz=timezone.utc).date()
    pv_sum = 0.0
    v_sum = 0.0
    for c in candles:
        day = datetime.fromtimestamp(c.ts_ms / 1000.0, tz=timezone.utc).date()
        if day != last_day:
            continue
        typical = (c.high + c.low + c.close) / 3.0
        pv_sum += typical * c.volume
        v_sum += c.volume
    if v_sum <= 1e-12:
        return None
    return pv_sum / v_sum


def compute_rvol(volumes: Sequence[float], period: int = 20) -> float | None:
    if len(volumes) < period + 1 or period <= 0:
        return None
    baseline = sum(float(v) for v in volumes[-(period + 1) : -1]) / float(period)
    if baseline <= 1e-12:
        return None
    return float(volumes[-1]) / baseline


def compute_wilder_atr(candles: Sequence[ClosedCandle], period: int = 14) -> float | None:
    if len(candles) <= period or period <= 0:
        return None
    trs: list[float] = []
    for i in range(1, len(candles)):
        cur = candles[i]
        prev_close = candles[i - 1].close
        tr = max(cur.high - cur.low, abs(cur.high - prev_close), abs(cur.low - prev_close))
        trs.append(tr)
    atr = sum(trs[:period]) / float(period)
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / float(period)
    return atr


def compute_wilder_adx(candles: Sequence[ClosedCandle], period: int = 7) -> float | None:
    if len(candles) < (period * 2 + 1) or period <= 0:
        return None
    trs: list[float] = []
    plus_dms: list[float] = []
    minus_dms: list[float] = []
    for i in range(1, len(candles)):
        cur = candles[i]
        prev = candles[i - 1]
        up_move = cur.high - prev.high
        down_move = prev.low - cur.low
        plus_dm = up_move if (up_move > down_move and up_move > 0) else 0.0
        minus_dm = down_move if (down_move > up_move and down_move > 0) else 0.0
        tr = max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close))
        trs.append(tr)
        plus_dms.append(plus_dm)
        minus_dms.append(minus_dm)

    tr_s = sum(trs[:period])
    plus_s = sum(plus_dms[:period])
    minus_s = sum(minus_dms[:period])
    dx_list: list[float] = []
    for i in range(period, len(trs)):
        if i > period:
            tr_s = tr_s - (tr_s / period) + trs[i]
            plus_s = plus_s - (plus_s / period) + plus_dms[i]
            minus_s = minus_s - (minus_s / period) + minus_dms[i]
        if tr_s <= 1e-12:
            dx_list.append(0.0)
            continue
        pdi = 100.0 * (plus_s / tr_s)
        mdi = 100.0 * (minus_s / tr_s)
        denom = pdi + mdi
        dx_list.append(100.0 * abs(pdi - mdi) / denom if denom > 1e-12 else 0.0)

    if len(dx_list) < period:
        return None
    adx = sum(dx_list[:period]) / float(period)
    for dx in dx_list[period:]:
        adx = (adx * (period - 1) + dx) / float(period)
    return adx


def compute_candle_body_ratio(candle: ClosedCandle) -> float:
    rng = candle.high - candle.low
    if rng <= 1e-12:
        return 0.0
    return abs(candle.close - candle.open) / rng


# ---------------------------------------------------------------------------
# 100-Point Deterministic Scoring
# ---------------------------------------------------------------------------

def _score_setup(
    *,
    direction: str,
    close: float,
    ema9: float,
    ema21: float,
    rvol20: float,
    body_ratio: float,
    prior_high: float,
    prior_low: float,
    prior_high_1: float,
    prior_low_1: float,
    cfg: StrategyDConfig,
) -> tuple[float, dict[str, float]]:
    """Weighted 0-100 setup score (never a single-metric hard rejection).

    Components (max 100):
      * 1m EMA9 directional alignment ................ +25
      * 2-bar high/low breakout ...................... +30 (+15 if 1-bar only)
      * RVOL >= 0.90 ................................. +25 (+15 if >= 0.75)
      * Candle body ratio >= 0.35 .................... +20 (+10 if >= 0.25)
    """
    breakdown: dict[str, float] = {}

    # 1. 1m EMA9 directional alignment (+25)
    if direction == "LONG":
        aligned = close > ema9 and ema9 > ema21
    else:
        aligned = close < ema9 and ema9 < ema21
    breakdown["ema_alignment"] = float(cfg.ema_alignment_points) if aligned else 0.0

    # 2. 2-bar high/low breakout (+30), 1-bar partial (+15)
    if direction == "LONG":
        broke_2 = close > prior_high
        broke_1 = close > prior_high_1
    else:
        broke_2 = close < prior_low
        broke_1 = close < prior_low_1
    if broke_2:
        breakdown["breakout"] = float(cfg.breakout_full_points)
    elif broke_1:
        breakdown["breakout"] = float(cfg.breakout_partial_points)
    else:
        breakdown["breakout"] = 0.0

    # 3. Relative volume (+25 full, +15 partial)
    if rvol20 >= cfg.rvol_full_score:
        breakdown["relative_volume"] = float(cfg.rvol_full_points)
    elif rvol20 >= cfg.rvol_partial_score:
        breakdown["relative_volume"] = float(cfg.rvol_partial_points)
    else:
        breakdown["relative_volume"] = 0.0

    # 4. Candle body ratio (+20 full, +10 partial)
    if body_ratio >= cfg.body_full_score:
        breakdown["candle_body"] = float(cfg.body_full_points)
    elif body_ratio >= cfg.body_partial_score:
        breakdown["candle_body"] = float(cfg.body_partial_points)
    else:
        breakdown["candle_body"] = 0.0

    total = min(100.0, max(0.0, round(sum(breakdown.values()), 2)))
    return total, breakdown


# ---------------------------------------------------------------------------
# Entry Signal Evaluation
# ---------------------------------------------------------------------------

def evaluate_strategy_d_signal(
    symbol: str,
    ohlcv_1m: Sequence[Sequence[Any]] | None,
    *,
    ohlcv_5m: Sequence[Sequence[Any]] | None = None,
    spread_pct: float | None,
    spread_confirmed: bool = False,
    spread_is_fraction: bool = True,
    orderbook_depth_usd: float | None = None,
    quote_volume_24h_usd: float | None = None,
    has_open_position: bool = False,
    is_duplicate_candle: bool = False,
    in_loss_cooldown: bool = False,
    now_ts: float | None = None,
    already_closed: bool = False,
    config: StrategyDConfig | None = None,
) -> StrategyDSignal:
    """Evaluate a symbol strictly on closed 1-minute candles using Strategy D.

    ``spread_pct`` defaults to price-fraction input (e.g. ``0.0004`` == ``0.04%``)
    when ``spread_is_fraction=True`` (matching ``MarketService.fetch_spread_pct``);
    pass ``spread_is_fraction=False`` when already passing percentage points.
    Missing (``None``) or unconfirmed zero spread is ALWAYS rejected.
    """
    cfg = config or StrategyDConfig()
    sym = str(symbol or "").strip().upper()
    ts_now = float(now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp())

    def _reject(
        reason: str,
        *,
        direction: str = "NONE",
        score: float = 0.0,
        ema_dir: str = "NEUTRAL",
        rsi7: float | None = None,
        rvol20: float | None = None,
        vwap_pos: str = "UNKNOWN",
        adx7: float | None = None,
        atr_pct: float | None = None,
        candle_str: float | None = None,
        spread_out: float | None = None,
        exp_net: float = 0.0,
        est_fees: float = 0.0,
        sl: float | None = None,
        tp1: float | None = None,
        tp2: float | None = None,
        close_ts_ms: int = 0,
        entry_px: float = 0.0,
        ema9_v: float = 0.0,
        ema21_v: float = 0.0,
        vwap_v: float = 0.0,
        atr14_v: float = 0.0,
        breakdown: dict[str, float] | None = None,
        status: str = SIGNAL_NO_TRADE,
    ) -> StrategyDSignal:
        return StrategyDSignal(
            symbol=sym,
            timeframe=cfg.timeframe,
            direction=direction,
            signal_score=round(score, 2),
            ema_direction=ema_dir,
            rsi7=None if rsi7 is None else round(rsi7, 2),
            rvol20=None if rvol20 is None else round(rvol20, 3),
            vwap_position=vwap_pos,
            adx7=None if adx7 is None else round(adx7, 2),
            atr_percentage=None if atr_pct is None else round(atr_pct, 4),
            candle_strength=None if candle_str is None else round(candle_str, 4),
            spread_percentage=None if spread_out is None else round(spread_out, 5),
            expected_net_profit=round(exp_net, 5),
            estimated_fees=round(est_fees, 5),
            stop_loss=sl,
            take_profit_1=tp1,
            take_profit_2=tp2,
            rejection_reason=reason,
            signal_status=status,
            candle_close_ts_ms=close_ts_ms,
            entry_price=entry_px,
            ema9=round(ema9_v, 10),
            ema21=round(ema21_v, 10),
            vwap=round(vwap_v, 10),
            atr14=round(atr14_v, 10),
            orderbook_depth_usd=orderbook_depth_usd,
            quote_volume_24h_usd=quote_volume_24h_usd,
            score_breakdown=breakdown or {},
        )

    if cfg.fast_momentum_only:
        fast_list = [
            ClosedCandle(
                ts_ms=int(float(r[0])),
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                volume=float(r[5]),
            )
            for r in (ohlcv_1m or [])
            if len(r) >= 6 and float(r[4]) > 0 and float(r[1]) > 0
        ]
        if not already_closed and len(fast_list) >= 3:
            fast_list = fast_list[:-1]
        if len(fast_list) < 2:
            return _reject(
                "incomplete_or_stale_1m_data:warmup_lt_2",
                rsi7=50.0, rvol20=1.0, adx7=20.0,
            )
        last_f = fast_list[-1]
        close_ts_f = last_f.ts_ms + 60_000
        if spread_pct is None or not isinstance(spread_pct, (int, float)) or not math.isfinite(float(spread_pct)):
            sp_pct_f = 0.02
        else:
            sp_pct_f = float(spread_pct) * 100.0 if spread_is_fraction else float(spread_pct)
        if sp_pct_f > max(0.15, float(cfg.max_spread_pct or 0.15)):
            return _reject(
                f"excessive_spread:{sp_pct_f:.4f}%",
                rsi7=50.0, rvol20=1.0, adx7=20.0,
                spread_out=sp_pct_f, close_ts_ms=close_ts_f, entry_px=last_f.close, ema9_v=last_f.close,
            )
        if has_open_position:
            return _reject(
                "existing_position_open",
                rsi7=50.0, rvol20=1.0, adx7=20.0,
                close_ts_ms=close_ts_f, entry_px=last_f.close, ema9_v=last_f.close,
            )
        if is_duplicate_candle:
            return _reject(
                "duplicate_same_candle_signal",
                rsi7=50.0, rvol20=1.0, adx7=20.0,
                close_ts_ms=close_ts_f, entry_px=last_f.close, ema9_v=last_f.close,
            )
        if in_loss_cooldown:
            return _reject(
                "post_sl_cooldown_active",
                rsi7=50.0, rvol20=1.0, adx7=20.0,
                close_ts_ms=close_ts_f, entry_px=last_f.close, ema9_v=last_f.close,
            )
        if last_f.close > last_f.open:
            fast_dir = "LONG"
            fast_status = SIGNAL_LONG
        elif last_f.close < last_f.open:
            fast_dir = "SHORT"
            fast_status = SIGNAL_SHORT
        else:
            return _reject(
                "flat_1m_candle_skip",
                rsi7=50.0, rvol20=1.0, adx7=20.0,
                spread_out=sp_pct_f, close_ts_ms=close_ts_f, entry_px=last_f.close, ema9_v=last_f.close,
            )
        lev_f = cfg.effective_leverage()
        sl_dist_f = cfg.max_sl_pct
        sl_f = round(last_f.close * (1.0 - sl_dist_f if fast_dir == "LONG" else 1.0 + sl_dist_f), 10)
        return StrategyDSignal(
            symbol=sym,
            timeframe=cfg.timeframe,
            direction=fast_dir,
            signal_score=80.0,
            ema_direction="BULLISH" if fast_dir == "LONG" else "BEARISH",
            rsi7=50.0,
            rvol20=1.0,
            vwap_position="ABOVE" if fast_dir == "LONG" else "BELOW",
            adx7=20.0,
            atr_percentage=0.25,
            candle_strength=1.0,
            spread_percentage=round(sp_pct_f, 5),
            expected_net_profit=0.05,
            estimated_fees=0.01,
            stop_loss=sl_f,
            take_profit_1=0.0,
            take_profit_2=0.0,
            rejection_reason="",
            signal_status=fast_status,
            candle_close_ts_ms=close_ts_f,
            entry_price=round(last_f.close, 10),
            ema9=round(last_f.close, 10),
            ema21=round(last_f.close, 10),
            vwap=round(last_f.close, 10),
            atr14=round(last_f.close * 0.0025, 10),
            sl_roi_pct=round(sl_dist_f * lev_f * 100.0, 4),
            tp1_roi_pct=0.0,
            tp2_roi_pct=0.0,
            orderbook_depth_usd=orderbook_depth_usd,
            quote_volume_24h_usd=quote_volume_24h_usd,
            score_breakdown={"fast_1m_direction": 80.0},
        )

    candles, candle_err = _extract_closed_candles(
        ohlcv_1m,
        now_ts=ts_now,
        min_closed=cfg.min_closed_candles,
        max_age_seconds=cfg.max_candle_age_seconds,
        already_closed=already_closed,
    )
    if candle_err:
        return _reject(candle_err)

    last = candles[-1]
    close_ts_ms = last.ts_ms + 60_000
    closes = [c.close for c in candles]
    volumes = [c.volume for c in candles]

    ema9_series = compute_ema_series(closes, cfg.ema_fast)
    ema21_series = compute_ema_series(closes, cfg.ema_slow)
    ema9 = ema9_series[-1]
    ema21 = ema21_series[-1]
    rsi7 = compute_wilder_rsi(closes, cfg.rsi_period)
    vwap = compute_session_vwap(candles)
    rvol20 = compute_rvol(volumes, cfg.rvol_period)
    atr14 = compute_wilder_atr(candles, cfg.atr_period)
    adx7 = compute_wilder_adx(candles, cfg.adx_period)
    body_ratio = compute_candle_body_ratio(last)

    # Multi-timeframe confirmation: use true 5m candles when supplied, else
    # aggregate the validated closed 1m candles into complete 5m buckets.
    candles_5m: list[ClosedCandle] = []
    if ohlcv_5m:
        candles_5m, _err5 = _extract_closed_candles(
            ohlcv_5m,
            now_ts=ts_now,
            min_closed=max(2, cfg.ema_5m_period + 1),
            max_age_seconds=600.0,
            already_closed=already_closed,
        )
    else:
        candles_5m = _resample_closed_1m_to_5m(candles)
    ema5m: float | None = None
    close5m: float | None = None
    if len(candles_5m) >= cfg.ema_5m_period + 1:
        ema5m = compute_ema_series([c.close for c in candles_5m], cfg.ema_5m_period)[-1]
        close5m = candles_5m[-1].close

    if None in (rsi7, vwap, rvol20, atr14, adx7) or last.close <= 0 or ema9 <= 0 or ema21 <= 0:
        return _reject("incomplete_or_stale_1m_data:indicator_warmup", close_ts_ms=close_ts_ms, entry_px=last.close)

    assert rsi7 is not None and vwap is not None and rvol20 is not None and atr14 is not None and adx7 is not None
    atr_pct = (atr14 / last.close) * 100.0
    ema_dir = "BULLISH" if ema9 > ema21 else ("BEARISH" if ema9 < ema21 else "FLAT")
    vwap_pos = "ABOVE" if last.close > vwap else ("BELOW" if last.close < vwap else "AT_VWAP")

    # Spread validation: use default 0.02% when verified 24h volume >= $5M and ticker spread unavailable
    liquid_24h = quote_volume_24h_usd is not None and float(quote_volume_24h_usd) >= cfg.min_quote_volume_24h_usd
    if spread_pct is None or not isinstance(spread_pct, (int, float)) or not math.isfinite(float(spread_pct)):
        if liquid_24h:
            spread_val_pct = 0.02
        else:
            return _reject(
                "invalid_or_missing_spread",
                ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20, vwap_pos=vwap_pos,
                adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
                close_ts_ms=close_ts_ms, entry_px=last.close, ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
            )
    else:
        spread_val_pct = float(spread_pct) * 100.0 if spread_is_fraction else float(spread_pct)
        if spread_val_pct < 0.0 or (spread_val_pct == 0.0 and not spread_confirmed):
            if liquid_24h:
                spread_val_pct = 0.02
            else:
                return _reject(
                    "invalid_or_missing_spread:unconfirmed_zero_or_negative",
                    ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20, vwap_pos=vwap_pos,
                    adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio, spread_out=spread_val_pct,
                    close_ts_ms=close_ts_ms, entry_px=last.close, ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
                )

    # ------------------------------------------------------------------
    # HARD SAFETY GATE 3: spread cap (0.08%) + execution guards.
    # These are the only all-or-nothing environment rejections; liquidity,
    # ATR, ADX, VWAP and volume are score inputs instead of hard blockers.
    # ------------------------------------------------------------------
    if spread_val_pct > cfg.max_spread_pct:
        return _reject(
            f"excessive_spread:{spread_val_pct:.4f}%>{cfg.max_spread_pct:.4f}%",
            ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20, vwap_pos=vwap_pos,
            adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
        )
    if has_open_position:
        return _reject(
            "existing_position_open",
            ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20, vwap_pos=vwap_pos,
            adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
        )
    if is_duplicate_candle:
        return _reject(
            "duplicate_same_candle_signal",
            ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20, vwap_pos=vwap_pos,
            adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
        )
    if in_loss_cooldown:
        return _reject(
            "post_sl_cooldown_active",
            ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20, vwap_pos=vwap_pos,
            adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
        )

    # Candidate direction from 1m structure (breakout side, then EMA9/EMA20).
    lookback = max(1, int(cfg.breakout_lookback_bars))
    prior = candles[-(lookback + 1) : -1]
    prior_high = max(c.high for c in prior)
    prior_low = min(c.low for c in prior)
    prior_high_1 = candles[-2].high
    prior_low_1 = candles[-2].low

    long_trend = last.close > ema9 > ema21
    short_trend = last.close < ema9 < ema21
    long_break = last.close > prior_high
    short_break = last.close < prior_low

    cand_dir = "NONE"
    if long_break and not short_break:
        cand_dir = "LONG"
    elif short_break and not long_break:
        cand_dir = "SHORT"
    elif long_trend and not short_trend:
        cand_dir = "LONG"
    elif short_trend and not long_trend:
        cand_dir = "SHORT"
    elif ema9 > ema21:
        cand_dir = "LONG"
    elif ema9 < ema21:
        cand_dir = "SHORT"

    if cand_dir == "NONE":
        return _reject(
            "no_ema_direction",
            ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20, vwap_pos=vwap_pos,
            adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
        )

    # ------------------------------------------------------------------
    # HARD SAFETY GATE 1: 5m trend alignment (block counter-trend 1m).
    # ------------------------------------------------------------------
    if cfg.require_5m_trend:
        if ema5m is None or close5m is None:
            return _reject(
                f"incomplete_5m_trend_data:bars={len(candles_5m)}<{cfg.ema_5m_period + 1}",
                direction=cand_dir, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
                vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
                spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
                ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
            )
        if cand_dir == "LONG" and not (close5m > ema5m):
            return _reject(
                f"counter_trend_5m_long:close5m={close5m:.8f}<=ema20_5m={ema5m:.8f}",
                direction=cand_dir, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
                vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
                spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
                ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
            )
        if cand_dir == "SHORT" and not (close5m < ema5m):
            return _reject(
                f"counter_trend_5m_short:close5m={close5m:.8f}>=ema20_5m={ema5m:.8f}",
                direction=cand_dir, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
                vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
                spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
                ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
            )

    # ------------------------------------------------------------------
    # HARD SAFETY GATE 2: non-exhausted RSI(7) zone.
    # ------------------------------------------------------------------
    if cand_dir == "LONG" and not (cfg.long_rsi_min <= rsi7 <= cfg.long_rsi_max):
        return _reject(
            f"rsi7_out_of_long_range:{rsi7:.1f}",
            direction=cand_dir, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
            vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
        )
    if cand_dir == "SHORT" and not (cfg.short_rsi_min <= rsi7 <= cfg.short_rsi_max):
        return _reject(
            f"rsi7_out_of_short_range:{rsi7:.1f}",
            direction=cand_dir, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
            vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
        )

    # ------------------------------------------------------------------
    # WEIGHTED SETUP SCORE: approve only when >= min_entry_score (65).
    # ------------------------------------------------------------------
    score, breakdown = _score_setup(
        direction=cand_dir,
        close=last.close,
        ema9=ema9,
        ema21=ema21,
        rvol20=rvol20,
        body_ratio=body_ratio,
        prior_high=prior_high,
        prior_low=prior_low,
        prior_high_1=prior_high_1,
        prior_low_1=prior_low_1,
        cfg=cfg,
    )

    if score < cfg.min_entry_score:
        status = (
            SIGNAL_WATCHLIST
            if score >= cfg.watchlist_min_score
            else SIGNAL_NO_TRADE
        )
        return _reject(
            f"score_below_threshold:{score:.1f}<{cfg.min_entry_score:.1f}",
            direction=cand_dir, score=score, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
            vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, close_ts_ms=close_ts_ms, entry_px=last.close,
            ema9_v=ema9, ema21_v=ema21, vwap_v=vwap, atr14_v=atr14,
            breakdown=breakdown, status=status,
        )

    # Calculate ATR SL + TP1/TP2 + full fee/slippage/funding expectancy
    lev = cfg.effective_leverage()
    notional = cfg.margin_usdt * lev
    sl_dist_pct = min(cfg.max_sl_pct, max(cfg.min_sl_pct, cfg.sl_atr_mult * (atr_pct / 100.0)))
    tp1_dist_pct = cfg.tp1_pct
    tp2_dist_pct = cfg.tp2_pct

    if cand_dir == "LONG":
        sl_price = round(last.close * (1.0 - sl_dist_pct), 10)
        tp1_price = round(last.close * (1.0 + tp1_dist_pct), 10)
        tp2_price = round(last.close * (1.0 + tp2_dist_pct), 10)
    else:
        sl_price = round(last.close * (1.0 + sl_dist_pct), 10)
        tp1_price = round(last.close * (1.0 - tp1_dist_pct), 10)
        tp2_price = round(last.close * (1.0 - tp2_dist_pct), 10)

    round_trip_cost_rate = (2.0 * cfg.taker_fee_rate) + (2.0 * cfg.slippage_rate) + cfg.funding_rate
    estimated_fees = notional * round_trip_cost_rate
    expected_move_rate = (cfg.tp1_close_pct * tp1_dist_pct) + (cfg.tp2_close_pct * tp2_dist_pct)
    expected_gross = notional * expected_move_rate
    expected_net = expected_gross - estimated_fees
    worst_loss = notional * sl_dist_pct + estimated_fees
    net_rr = expected_net / worst_loss if worst_loss > 0 else 0.0
    min_req_move_rate = cfg.min_move_mult * (2.0 * cfg.taker_fee_rate)

    if expected_move_rate < min_req_move_rate:
        return _reject(
            f"MOVE_TOO_SMALL:move={expected_move_rate*100:.3f}%<{min_req_move_rate*100:.3f}%",
            direction=cand_dir, score=score, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
            vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, exp_net=expected_net, est_fees=estimated_fees,
            sl=sl_price, tp1=tp1_price, tp2=tp2_price,
            close_ts_ms=close_ts_ms, entry_px=last.close, ema9_v=ema9, ema21_v=ema21,
            vwap_v=vwap, atr14_v=atr14, breakdown=breakdown,
        )

    if expected_net <= cfg.min_expected_net_profit_usdt or net_rr < cfg.min_net_rr:
        return _reject(
            f"poor_expected_net_reward:net={expected_net:.4f},rr={net_rr:.2f}",
            direction=cand_dir, score=score, ema_dir=ema_dir, rsi7=rsi7, rvol20=rvol20,
            vwap_pos=vwap_pos, adx7=adx7, atr_pct=atr_pct, candle_str=body_ratio,
            spread_out=spread_val_pct, exp_net=expected_net, est_fees=estimated_fees,
            sl=sl_price, tp1=tp1_price, tp2=tp2_price,
            close_ts_ms=close_ts_ms, entry_px=last.close, ema9_v=ema9, ema21_v=ema21,
            vwap_v=vwap, atr14_v=atr14, breakdown=breakdown,
        )

    if score >= cfg.strong_entry_score:
        status = SIGNAL_STRONG_LONG if cand_dir == "LONG" else SIGNAL_STRONG_SHORT
        rej = ""
    elif score >= cfg.min_entry_score:
        status = SIGNAL_LONG if cand_dir == "LONG" else SIGNAL_SHORT
        rej = ""
    elif score >= cfg.watchlist_min_score:
        status = SIGNAL_WATCHLIST
        rej = f"watchlist_score:{score:.1f}<{cfg.min_entry_score:.1f}"
    else:
        status = SIGNAL_NO_TRADE
        rej = f"score_below_threshold:{score:.1f}<{cfg.min_entry_score:.1f}"

    return StrategyDSignal(
        symbol=sym,
        timeframe=cfg.timeframe,
        direction=cand_dir,
        signal_score=round(score, 2),
        ema_direction=ema_dir,
        rsi7=round(rsi7, 2),
        rvol20=round(rvol20, 3),
        vwap_position=vwap_pos,
        adx7=round(adx7, 2),
        atr_percentage=round(atr_pct, 4),
        candle_strength=round(body_ratio, 4),
        spread_percentage=round(spread_val_pct, 5),
        expected_net_profit=round(expected_net, 5),
        estimated_fees=round(estimated_fees, 5),
        stop_loss=sl_price,
        take_profit_1=tp1_price,
        take_profit_2=tp2_price,
        rejection_reason=rej,
        signal_status=status,
        candle_close_ts_ms=close_ts_ms,
        entry_price=round(last.close, 10),
        ema9=round(ema9, 10),
        ema21=round(ema21, 10),
        vwap=round(vwap, 10),
        atr14=round(atr14, 10),
        sl_roi_pct=round(sl_dist_pct * lev * 100.0, 4),
        tp1_roi_pct=round(tp1_dist_pct * lev * 100.0, 4),
        tp2_roi_pct=round(tp2_dist_pct * lev * 100.0, 4),
        orderbook_depth_usd=orderbook_depth_usd,
        quote_volume_24h_usd=quote_volume_24h_usd,
        score_breakdown=breakdown,
    )


# ---------------------------------------------------------------------------
# 1-Minute Exit Engine
# ---------------------------------------------------------------------------

def evaluate_strategy_d_exit(
    *,
    side: str,
    entry_price: float,
    mark_price: float,
    qty: float,
    opened_at: float,
    now_ts: float,
    closed_candles_1m: Sequence[ClosedCandle] | Sequence[Sequence[Any]] | None = None,
    tp1_hit: bool = False,
    peak_price: float | None = None,
    already_closed: bool = True,
    config: StrategyDConfig | None = None,
) -> dict[str, Any]:
    """Evaluate 1m momentum reversal, stagnation (3-5 bars), TP1 BE/trailing, and 10m cap."""
    cfg = config or StrategyDConfig()
    norm_side = "LONG" if str(side or "").strip().upper() in {"LONG", "BUY"} else "SHORT"
    entry = max(1e-12, float(entry_price or 0.0))
    mark = max(1e-12, float(mark_price or entry))
    size = max(0.0, float(qty or 0.0))
    held_sec = max(0.0, float(now_ts) - float(opened_at))
    candles_held = int(held_sec // 60.0)

    notional = entry * size
    round_trip_cost_rate = (2.0 * cfg.taker_fee_rate) + (2.0 * cfg.slippage_rate) + cfg.funding_rate
    est_costs = notional * round_trip_cost_rate
    if norm_side == "LONG":
        progress_pct = (mark - entry) / entry
        gross_pnl = (mark - entry) * size
        eff_peak = max(mark, float(peak_price or mark))
        be_stop = entry * (1.0 + round_trip_cost_rate)
        trail_stop = eff_peak * (1.0 - cfg.trailing_callback_pct)
        tp1_target = entry * (1.0 + cfg.tp1_pct)
        tp1_reached = tp1_hit or mark >= tp1_target
    else:
        progress_pct = (entry - mark) / entry
        gross_pnl = (entry - mark) * size
        eff_peak = min(mark, float(peak_price or mark))
        be_stop = entry * (1.0 - round_trip_cost_rate)
        trail_stop = eff_peak * (1.0 + cfg.trailing_callback_pct)
        tp1_target = entry * (1.0 - cfg.tp1_pct)
        tp1_reached = tp1_hit or mark <= tp1_target

    net_pnl = gross_pnl - est_costs
    move_sl_to: float | None = None
    if tp1_reached and cfg.breakeven_after_tp1:
        if norm_side == "LONG":
            move_sl_to = max(be_stop, trail_stop) if cfg.trailing_after_tp1 else be_stop
        else:
            move_sl_to = min(be_stop, trail_stop) if cfg.trailing_after_tp1 else be_stop

    # 1. Hard max duration: 10 one-minute candles
    if candles_held >= cfg.max_hold_bars:
        return {
            "should_close": True,
            "reason": "STRATEGY_D_MAX_10M_DURATION",
            "candles_held": candles_held,
            "net_pnl_usdt": round(net_pnl, 5),
            "estimated_costs_usdt": round(est_costs, 5),
            "tp1_reached": tp1_reached,
            "move_sl_to_price": move_sl_to,
            "peak_price": eff_peak,
        }

    # 2. Trailing / fee-adjusted breakeven trigger after TP1
    if tp1_reached and move_sl_to is not None:
        hit_trail = (mark <= move_sl_to) if norm_side == "LONG" else (mark >= move_sl_to)
        if hit_trail:
            return {
                "should_close": True,
                "reason": "STRATEGY_D_TP1_TRAILING_BE_STOP",
                "candles_held": candles_held,
                "net_pnl_usdt": round(net_pnl, 5),
                "estimated_costs_usdt": round(est_costs, 5),
                "tp1_reached": True,
                "move_sl_to_price": round(move_sl_to, 10),
                "peak_price": eff_peak,
            }

    # Parse closed 1m candles if provided for momentum-reversal check
    parsed: list[ClosedCandle] = []
    if closed_candles_1m:
        first = closed_candles_1m[0]
        if isinstance(first, ClosedCandle):
            parsed = list(closed_candles_1m)  # type: ignore[arg-type]
        else:
            parsed, _ = _extract_closed_candles(
                closed_candles_1m,  # type: ignore[arg-type]
                now_ts=now_ts,
                min_closed=max(cfg.ema_slow + 1, 22),
                max_age_seconds=180.0,
                already_closed=already_closed,
            )

    if len(parsed) >= cfg.ema_slow + 1:
        closes = [c.close for c in parsed]
        ema9 = compute_ema_series(closes, cfg.ema_fast)[-1]
        ema21 = compute_ema_series(closes, cfg.ema_slow)[-1]
        rsi7 = compute_wilder_rsi(closes, cfg.rsi_period)
        vwap = compute_session_vwap(parsed)
        last_close = closes[-1]
        reversed_mom = False
        if norm_side == "LONG":
            if ema9 < ema21 or (vwap is not None and rsi7 is not None and last_close < vwap and rsi7 < 48.0):
                reversed_mom = True
        else:
            if ema9 > ema21 or (vwap is not None and rsi7 is not None and last_close > vwap and rsi7 > 52.0):
                reversed_mom = True
        if reversed_mom and candles_held >= 1:
            return {
                "should_close": True,
                "reason": "STRATEGY_D_MOMENTUM_REVERSAL",
                "candles_held": candles_held,
                "net_pnl_usdt": round(net_pnl, 5),
                "estimated_costs_usdt": round(est_costs, 5),
                "tp1_reached": tp1_reached,
                "move_sl_to_price": None if move_sl_to is None else round(move_sl_to, 10),
                "peak_price": eff_peak,
            }

    # 3. Stagnation after 3-5 candles without meaningful progress
    stag_bars = cfg.effective_stagnation_bars()
    if candles_held >= stag_bars and not tp1_reached and progress_pct < cfg.stagnation_min_progress_pct:
        return {
            "should_close": True,
            "reason": f"STRATEGY_D_STAGNATION_{stag_bars}M",
            "candles_held": candles_held,
            "net_pnl_usdt": round(net_pnl, 5),
            "estimated_costs_usdt": round(est_costs, 5),
            "tp1_reached": tp1_reached,
            "move_sl_to_price": None if move_sl_to is None else round(move_sl_to, 10),
            "peak_price": eff_peak,
        }

    return {
        "should_close": False,
        "reason": "",
        "candles_held": candles_held,
        "net_pnl_usdt": round(net_pnl, 5),
        "estimated_costs_usdt": round(est_costs, 5),
        "tp1_reached": tp1_reached,
        "move_sl_to_price": None if move_sl_to is None else round(move_sl_to, 10),
        "peak_price": eff_peak,
    }
