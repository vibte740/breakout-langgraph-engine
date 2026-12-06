"""Adaptive Net-Profit 1-Minute Scalping Position Checker.

Deterministic, configurable profit-taking and risk-protection engine for 1m
futures scalping.  Implements:
  * Per-position isolated state (``position_id``, monotonic ``peak_npnl`` &
    ``profit_floor``, MFE/MAE, idempotent ``exit_request_id``).
  * True net PnL using executable closing quotes (LONG->bid, SHORT->ask) minus
    entry fee, estimated exit fee, funding fee, and slippage, flagging missing
    inputs as ``uncertain=True`` rather than assuming zero cost.
  * Monotonic stepped profit-protection tiers ($0.06->0.02, $0.12->0.05,
    $0.20->0.10, $0.35->0.21, $0.50->0.35, and peak*0.80 above $0.50).
  * Closed 1m candle momentum evaluation (EMA9/21, RSI7, Session VWAP, RVOL20,
    ATR14, ADX7) for early profit extension, weak-momentum exits, and multi-bar
    confirmed directional reversal.
  * Strict 10-level priority decision order (emergency/SL -> reconciliation ->
    profit floor -> reversal -> 30s/60s early profit -> 90s stagnation ->
    120s weak momentum -> 180s time stop -> 300s hard timeout -> HOLD).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import time
from typing import Any, Mapping, Sequence

from services.strategy_d_scalper import (
    ClosedCandle,
    _extract_closed_candles,
    compute_ema_series,
    compute_rvol,
    compute_session_vwap,
    compute_wilder_adx,
    compute_wilder_atr,
    compute_wilder_rsi,
)

DEFAULT_POSITION_CHECKER: dict[str, Any] = {
    "timeframe": "1m",
    "early_profit_seconds": 30,
    "standard_profit_seconds": 60,
    "early_profit_target_usdt": 0.12,
    "profit_protection_activation_usdt": 0.06,
    "stagnation_seconds": 90,
    "stagnation_min_pnl_usdt": 0.03,
    "weak_momentum_seconds": 120,
    "time_stop_seconds": 180,
    "time_stop_min_pnl_usdt": 0.05,
    "max_holding_seconds": 300,
    "adaptive_profit_protection": True,
    "momentum_extension": True,
    "exchange_native_sl_required": True,
    "reduce_only_exits": True,
}

DEFAULT_PROFIT_FLOOR_TIERS: tuple[tuple[float, float], ...] = (
    (0.06, 0.02),
    (0.12, 0.05),
    (0.20, 0.10),
    (0.35, 0.21),
    (0.50, 0.35),
)

# Exit reasons (Section 4-10)
CLOSE_PROFIT_PROTECTION = "CLOSE_PROFIT_PROTECTION"
CLOSE_EARLY_PROFIT = "CLOSE_EARLY_PROFIT"
CLOSE_TAKE_PROFIT = "CLOSE_TAKE_PROFIT"
CLOSE_STAGNANT = "CLOSE_STAGNANT"
CLOSE_WEAK_MOMENTUM = "CLOSE_WEAK_MOMENTUM"
CLOSE_PROFIT_REVERSAL = "CLOSE_PROFIT_REVERSAL"
CLOSE_REVERSAL = "CLOSE_REVERSAL"
CLOSE_TIME_STOP = "CLOSE_TIME_STOP"
CLOSE_HARD_TIMEOUT = "CLOSE_HARD_TIMEOUT"
HOLD_POSITION = "HOLD"


@dataclass(frozen=True)
class AdaptivePositionCheckerConfig:
    timeframe: str = "1m"
    early_profit_seconds: float = 30.0
    standard_profit_seconds: float = 60.0
    early_profit_target_usdt: float = 0.12
    profit_protection_activation_usdt: float = 0.06
    profit_floor_tiers: tuple[tuple[float, float], ...] = DEFAULT_PROFIT_FLOOR_TIERS
    high_peak_threshold_usdt: float = 0.50
    high_peak_trailing_ratio: float = 0.80
    stagnation_seconds: float = 90.0
    stagnation_min_pnl_usdt: float = 0.03
    weak_momentum_seconds: float = 120.0
    time_stop_seconds: float = 180.0
    time_stop_min_pnl_usdt: float = 0.05
    max_holding_seconds: float = 300.0
    adaptive_profit_protection: bool = True
    momentum_extension: bool = True
    exchange_native_sl_required: bool = True
    reduce_only_exits: bool = True

    # Transaction cost & data freshness parameters
    entry_fee_rate: float = 0.00055
    exit_fee_rate: float = 0.00055
    slippage_rate: float = 0.00020
    default_funding_rate: float = 0.00000
    require_explicit_fees_or_rates: bool = True
    max_quote_age_seconds: float = 30.0
    max_candle_age_seconds: float = 120.0

    # 1m momentum confirmation thresholds
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_period: int = 7
    rvol_period: int = 20
    atr_period: int = 14
    adx_period: int = 7


def adaptive_config_from_settings(settings: Any = None) -> AdaptivePositionCheckerConfig:
    if settings is None:
        return AdaptivePositionCheckerConfig()

    def _g(name: str, default: Any) -> Any:
        val = getattr(settings, name, default)
        return default if val is None else val

    return AdaptivePositionCheckerConfig(
        early_profit_seconds=float(_g("adaptive_pc_early_profit_seconds", 30.0)),
        standard_profit_seconds=float(_g("adaptive_pc_standard_profit_seconds", 60.0)),
        early_profit_target_usdt=float(_g("adaptive_pc_early_profit_target_usdt", 0.12)),
        profit_protection_activation_usdt=float(_g("adaptive_pc_protection_activation_usdt", 0.06)),
        high_peak_trailing_ratio=float(_g("adaptive_pc_trailing_ratio", 0.80)),
        stagnation_seconds=float(_g("adaptive_pc_stagnation_seconds", 90.0)),
        stagnation_min_pnl_usdt=float(_g("adaptive_pc_stagnation_min_pnl_usdt", 0.03)),
        weak_momentum_seconds=float(_g("adaptive_pc_weak_momentum_seconds", 120.0)),
        time_stop_seconds=float(_g("adaptive_pc_time_stop_seconds", 180.0)),
        time_stop_min_pnl_usdt=float(_g("adaptive_pc_time_stop_min_pnl_usdt", 0.05)),
        max_holding_seconds=float(_g("adaptive_pc_max_holding_seconds", 300.0)),
        adaptive_profit_protection=bool(_g("adaptive_pc_adaptive_protection", True)),
        momentum_extension=bool(_g("adaptive_pc_momentum_extension", True)),
        exchange_native_sl_required=bool(_g("adaptive_pc_exchange_native_sl_required", True)),
        reduce_only_exits=bool(_g("adaptive_pc_reduce_only_exits", True)),
    )


@dataclass
class PositionRuntimeState:
    position_id: str
    broker: str
    mode: str
    symbol: str
    side: str
    opened_at: float
    entry_price: float
    initial_qty: float
    remaining_qty: float
    peak_npnl: float = 0.0
    profit_floor: float | None = None
    mfe_usdt: float = 0.0
    mae_usdt: float = 0.0
    state: str = "OPEN"  # OPEN, CLOSING, PARTIALLY_CLOSED, CLOSED
    exit_request_id: str = ""
    last_npnl: float | None = None
    last_updated_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _num(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def build_position_id(pos: Mapping[str, Any], *, opened_at: float | None = None) -> str:
    """Build a collision-free unique position ID isolated by broker/mode/symbol/side/id."""
    broker = str(pos.get("broker") or pos.get("exchange") or "unknown").strip().lower()
    mode = str(pos.get("mode") or pos.get("account_mode") or "live").strip().lower()
    symbol = str(pos.get("symbol") or "").strip().upper()
    side = str(pos.get("side") or "").strip().upper()
    ex_id = str(
        pos.get("position_id") or pos.get("posId") or pos.get("pos_id") or pos.get("id") or ""
    ).strip()
    if ex_id:
        return f"{broker}:{mode}:{symbol}:{side}:{ex_id}"
    ts_val = float(opened_at or _num(pos.get("opened_at")) or 0.0)
    entry_val = float(_num(pos.get("entry_price") or pos.get("avg_price")) or 0.0)
    return f"{broker}:{mode}:{symbol}:{side}:{int(round(ts_val))}:{entry_val:.8g}"


def build_idempotent_exit_request_id(position_id: str, exit_reason: str, remaining_qty: float) -> str:
    raw = f"{position_id}|{exit_reason}|{remaining_qty:.10f}"
    return "exit_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


# ---------------------------------------------------------------------------
# Section 2: True Net PnL Calculation
# ---------------------------------------------------------------------------

def compute_true_net_pnl(
    pos: Mapping[str, Any],
    *,
    bid_price: float | None = None,
    ask_price: float | None = None,
    quote_ts: float | None = None,
    now_ts: float | None = None,
    config: AdaptivePositionCheckerConfig | None = None,
) -> dict[str, Any]:
    """Compute true net unrealized PnL using executable bid (LONG) / ask (SHORT).

    Never relies solely on mark price when executable bid/ask are required, and
    never silently assumes zero transaction cost when required inputs are missing.
    """
    cfg = config or AdaptivePositionCheckerConfig()
    side = "LONG" if str(pos.get("side") or "").strip().upper() in {"LONG", "BUY"} else "SHORT"
    entry = _num(pos.get("entry_price") or pos.get("avg_price") or pos.get("entryPrice"))
    qty = _num(pos.get("qty") or pos.get("size") or pos.get("contracts"))
    if qty is not None:
        qty = abs(qty)

    bid = _num(bid_price if bid_price is not None else pos.get("bid_price") or pos.get("bid"))
    ask = _num(ask_price if ask_price is not None else pos.get("ask_price") or pos.get("ask"))

    now_val = float(now_ts if now_ts is not None else time.time())
    if quote_ts is not None and (now_val - float(quote_ts)) > cfg.max_quote_age_seconds:
        return {
            "uncertain": True,
            "uncertainty_reason": "stale_bid_ask_quote",
            "net_pnl": None,
            "gross_pnl": None,
            "entry_fee": None,
            "estimated_exit_fee": None,
            "funding_fee": None,
            "estimated_slippage": None,
            "exec_price": None,
        }

    if entry is None or entry <= 0 or qty is None or qty <= 0:
        return {
            "uncertain": True,
            "uncertainty_reason": "missing_entry_or_qty",
            "net_pnl": None,
            "gross_pnl": None,
            "entry_fee": None,
            "estimated_exit_fee": None,
            "funding_fee": None,
            "estimated_slippage": None,
            "exec_price": None,
        }

    exec_price = bid if side == "LONG" else ask
    if exec_price is None or exec_price <= 0:
        return {
            "uncertain": True,
            "uncertainty_reason": f"missing_executable_{'bid' if side == 'LONG' else 'ask'}_price",
            "net_pnl": None,
            "gross_pnl": None,
            "entry_fee": None,
            "estimated_exit_fee": None,
            "funding_fee": None,
            "estimated_slippage": None,
            "exec_price": None,
        }

    if bid is not None and ask is not None and ask < bid:
        return {
            "uncertain": True,
            "uncertainty_reason": "inverted_bid_ask_quote",
            "net_pnl": None,
            "gross_pnl": None,
            "entry_fee": None,
            "estimated_exit_fee": None,
            "funding_fee": None,
            "estimated_slippage": None,
            "exec_price": None,
        }

    gross_pnl = ((exec_price - entry) * qty) if side == "LONG" else ((entry - exec_price) * qty)
    entry_notional = entry * qty
    exit_notional = exec_price * qty

    reported_entry_fee = _num(pos.get("entry_fee") or pos.get("realized_entry_fee"))
    if reported_entry_fee is not None:
        entry_fee = abs(reported_entry_fee)
    elif cfg.entry_fee_rate > 0:
        entry_fee = entry_notional * cfg.entry_fee_rate
    else:
        return {
            "uncertain": True,
            "uncertainty_reason": "missing_entry_fee_rate",
            "net_pnl": None,
            "gross_pnl": gross_pnl,
            "entry_fee": None,
            "estimated_exit_fee": None,
            "funding_fee": None,
            "estimated_slippage": None,
            "exec_price": exec_price,
        }

    reported_exit_fee = _num(pos.get("estimated_exit_fee"))
    if reported_exit_fee is not None:
        est_exit_fee = abs(reported_exit_fee)
    elif cfg.exit_fee_rate > 0:
        est_exit_fee = exit_notional * cfg.exit_fee_rate
    else:
        return {
            "uncertain": True,
            "uncertainty_reason": "missing_exit_fee_rate",
            "net_pnl": None,
            "gross_pnl": gross_pnl,
            "entry_fee": entry_fee,
            "estimated_exit_fee": None,
            "funding_fee": None,
            "estimated_slippage": None,
            "exec_price": exec_price,
        }

    reported_funding = _num(
        pos.get("funding_fee")
        if pos.get("funding_fee") is not None
        else pos.get("funding_fee_usdt")
    )
    if reported_funding is not None:
        # Positive funding_fee reduces net PnL; negative (received) increases it unless already signed.
        funding_fee = reported_funding
    else:
        funding_fee = exit_notional * cfg.default_funding_rate

    est_slippage = exit_notional * max(0.0, cfg.slippage_rate)
    net_pnl = gross_pnl - entry_fee - est_exit_fee - funding_fee - est_slippage

    return {
        "uncertain": False,
        "uncertainty_reason": "",
        "exec_price": round(exec_price, 10),
        "gross_pnl": round(gross_pnl, 6),
        "entry_fee": round(entry_fee, 6),
        "estimated_exit_fee": round(est_exit_fee, 6),
        "funding_fee": round(funding_fee, 6),
        "estimated_slippage": round(est_slippage, 6),
        "net_pnl": round(net_pnl, 6),
    }


# ---------------------------------------------------------------------------
# Section 4: Adaptive Monotonic Profit Floor
# ---------------------------------------------------------------------------

def compute_adaptive_profit_floor(
    peak_npnl: float,
    previous_floor: float | None = None,
    config: AdaptivePositionCheckerConfig | None = None,
) -> float | None:
    """Compute stepped monotonic profit floor; never lowers an existing floor."""
    cfg = config or AdaptivePositionCheckerConfig()
    if not cfg.adaptive_profit_protection:
        return previous_floor

    peak = float(peak_npnl)
    computed: float | None = None
    if peak >= cfg.profit_protection_activation_usdt:
        for threshold, floor_val in sorted(cfg.profit_floor_tiers, key=lambda kv: kv[0]):
            if peak >= float(threshold):
                computed = float(floor_val)
        if peak >= cfg.high_peak_threshold_usdt:
            base_high = computed if computed is not None else 0.35
            computed = max(base_high, peak * float(cfg.high_peak_trailing_ratio))

    if previous_floor is None:
        return None if computed is None else round(computed, 6)
    if computed is None:
        return round(float(previous_floor), 6)
    return round(max(float(previous_floor), computed), 6)


# ---------------------------------------------------------------------------
# Section 6, 8, 9: 1-Minute Closed-Candle Momentum Evaluation
# ---------------------------------------------------------------------------

def evaluate_1m_momentum_state(
    side: str,
    ohlcv_1m: Sequence[ClosedCandle] | Sequence[Sequence[Any]] | None,
    *,
    now_ts: float | None = None,
    already_closed: bool = False,
    config: AdaptivePositionCheckerConfig | None = None,
) -> dict[str, Any]:
    """Evaluate 1m directional confirmation, weakness, and confirmed reversal."""
    cfg = config or AdaptivePositionCheckerConfig()
    norm_side = "LONG" if str(side or "").strip().upper() in {"LONG", "BUY"} else "SHORT"
    ts_val = float(now_ts if now_ts is not None else time.time())

    if not ohlcv_1m:
        return {
            "valid": False,
            "reason": "missing_1m_candles",
            "momentum_confirmed": False,
            "momentum_strong": False,
            "momentum_weak": False,
            "confirmed_reversal": False,
        }

    if isinstance(ohlcv_1m[0], ClosedCandle):
        candles: list[ClosedCandle] = list(ohlcv_1m)  # type: ignore[arg-type]
        if not already_closed and len(candles) > 1:
            candles = candles[:-1]
        last_close_sec = (candles[-1].ts_ms + 60_000) / 1000.0
        if (ts_val - last_close_sec) > cfg.max_candle_age_seconds:
            return {
                "valid": False,
                "reason": "stale_1m_candles",
                "momentum_confirmed": False,
                "momentum_strong": False,
                "momentum_weak": False,
                "confirmed_reversal": False,
            }
    else:
        candles, err = _extract_closed_candles(
            ohlcv_1m,  # type: ignore[arg-type]
            now_ts=ts_val,
            min_closed=max(cfg.ema_slow + 3, 25),
            max_age_seconds=cfg.max_candle_age_seconds,
            already_closed=already_closed,
        )
        if err:
            return {
                "valid": False,
                "reason": err,
                "momentum_confirmed": False,
                "momentum_strong": False,
                "momentum_weak": False,
                "confirmed_reversal": False,
            }

    if len(candles) < cfg.ema_slow + 3:
        return {
            "valid": False,
            "reason": "insufficient_closed_1m_candles",
            "momentum_confirmed": False,
            "momentum_strong": False,
            "momentum_weak": False,
            "confirmed_reversal": False,
        }

    closes = [c.close for c in candles]
    volumes = [c.volume for c in candles]
    ema9_s = compute_ema_series(closes, cfg.ema_fast)
    ema21_s = compute_ema_series(closes, cfg.ema_slow)
    rsi7 = compute_wilder_rsi(closes, cfg.rsi_period)
    rsi7_prev = compute_wilder_rsi(closes[:-1], cfg.rsi_period)
    vwap = compute_session_vwap(candles)
    rvol20 = compute_rvol(volumes, cfg.rvol_period)
    atr14 = compute_wilder_atr(candles, cfg.atr_period)
    adx7 = compute_wilder_adx(candles, cfg.adx_period)

    if None in (rsi7, rsi7_prev, vwap, rvol20, atr14, adx7):
        return {
            "valid": False,
            "reason": "indicator_warmup_incomplete",
            "momentum_confirmed": False,
            "momentum_strong": False,
            "momentum_weak": False,
            "confirmed_reversal": False,
        }

    assert rsi7 is not None and rsi7_prev is not None and vwap is not None
    assert rvol20 is not None and atr14 is not None and adx7 is not None

    c_last = candles[-1]
    c_prev = candles[-2]
    ema9 = ema9_s[-1]
    ema21 = ema21_s[-1]
    gap_now = abs(ema9 - ema21)
    gap_prev = abs(ema9_s[-2] - ema21_s[-2])
    gap_prev2 = abs(ema9_s[-3] - ema21_s[-3])

    if norm_side == "LONG":
        # Multi-bar confirmed reversal (never a single noisy tick)
        sustained_below_vwap = c_last.close < vwap and c_prev.close < vwap
        ema_bearish_cross = ema9 < ema21 and ema9_s[-2] <= ema21_s[-2]
        neg_mom_confirm = ema9 < ema21 and c_last.close < vwap and rsi7 < 45.0 and c_last.close < c_last.open
        confirmed_reversal = bool(
            (ema_bearish_cross and sustained_below_vwap)
            or neg_mom_confirm
        )
        momentum_confirmed = bool(
            not confirmed_reversal
            and ema9 > ema21
            and rsi7 >= 53.0
            and c_last.close > vwap
        )
        momentum_strong = bool(
            momentum_confirmed
            and rsi7 >= 58.0
            and adx7 >= 20.0
            and rvol20 >= 1.10
        )
        # Weak momentum: deterministic 2-bar contraction + loss of impulse
        gap_shrinking = gap_now < gap_prev < gap_prev2
        momentum_weak = bool(
            not confirmed_reversal
            and (
                (gap_shrinking and (rsi7 < rsi7_prev - 2.0 or c_last.close < ema9))
                or (rsi7 < 50.0 and c_last.close <= ema9)
                or (adx7 < 15.0 and rsi7 < 53.0)
            )
        )
    else:
        sustained_above_vwap = c_last.close > vwap and c_prev.close > vwap
        ema_bullish_cross = ema9 > ema21 and ema9_s[-2] >= ema21_s[-2]
        pos_mom_confirm = ema9 > ema21 and c_last.close > vwap and rsi7 > 55.0 and c_last.close > c_last.open
        confirmed_reversal = bool(
            (ema_bullish_cross and sustained_above_vwap)
            or pos_mom_confirm
        )
        momentum_confirmed = bool(
            not confirmed_reversal
            and ema9 < ema21
            and rsi7 <= 47.0
            and c_last.close < vwap
        )
        momentum_strong = bool(
            momentum_confirmed
            and rsi7 <= 42.0
            and adx7 >= 20.0
            and rvol20 >= 1.10
        )
        gap_shrinking = gap_now < gap_prev < gap_prev2
        momentum_weak = bool(
            not confirmed_reversal
            and (
                (gap_shrinking and (rsi7 > rsi7_prev + 2.0 or c_last.close > ema9))
                or (rsi7 > 50.0 and c_last.close >= ema9)
                or (adx7 < 15.0 and rsi7 > 47.0)
            )
        )

    return {
        "valid": True,
        "reason": "",
        "momentum_confirmed": momentum_confirmed,
        "momentum_strong": momentum_strong,
        "momentum_weak": momentum_weak,
        "confirmed_reversal": confirmed_reversal,
        "ema9": round(ema9, 10),
        "ema21": round(ema21, 10),
        "rsi7": round(rsi7, 2),
        "vwap": round(vwap, 10),
        "rvol20": round(rvol20, 3),
        "atr14": round(atr14, 10),
        "adx7": round(adx7, 2),
    }


# ---------------------------------------------------------------------------
# Section 12: Strict 10-Level Priority Exit Evaluation
# ---------------------------------------------------------------------------

def evaluate_adaptive_exit(
    *,
    pos: Mapping[str, Any],
    state: PositionRuntimeState,
    bid_price: float | None,
    ask_price: float | None,
    quote_ts: float | None = None,
    ohlcv_1m: Sequence[ClosedCandle] | Sequence[Sequence[Any]] | None = None,
    already_closed: bool = False,
    now_ts: float | None = None,
    exchange_sl_triggered: bool = False,
    connectivity_lost: bool = False,
    state_inconsistent: bool = False,
    unexpected_exposure: bool = False,
    config: AdaptivePositionCheckerConfig | None = None,
) -> tuple[dict[str, Any], PositionRuntimeState]:
    """Evaluate Sections 1-12 exit priority strictly in order and update state."""
    cfg = config or AdaptivePositionCheckerConfig()
    ts_now = float(now_ts if now_ts is not None else time.time())
    t_sec = max(0.0, ts_now - float(state.opened_at))

    # Update True Net PnL from executable quotes
    pnl_info = compute_true_net_pnl(
        pos,
        bid_price=bid_price,
        ask_price=ask_price,
        quote_ts=quote_ts,
        now_ts=ts_now,
        config=cfg,
    )
    mom = evaluate_1m_momentum_state(
        state.side,
        ohlcv_1m,
        now_ts=ts_now,
        already_closed=already_closed,
        config=cfg,
    )

    npnl = pnl_info.get("net_pnl")
    updated = PositionRuntimeState(**asdict(state))
    updated.last_updated_ts = ts_now
    if npnl is not None:
        npnl_f = float(npnl)
        updated.last_npnl = npnl_f
        updated.peak_npnl = max(float(updated.peak_npnl), npnl_f)
        updated.mfe_usdt = max(float(updated.mfe_usdt), npnl_f)
        updated.mae_usdt = min(float(updated.mae_usdt), npnl_f)
        updated.profit_floor = compute_adaptive_profit_floor(
            updated.peak_npnl,
            updated.profit_floor,
            cfg,
        )

    def _result(
        action: str,
        reason: str,
        *,
        should_close: bool,
        priority: int,
        emergency_preserve_sl: bool = False,
    ) -> tuple[dict[str, Any], PositionRuntimeState]:
        return (
            {
                "position_id": updated.position_id,
                "action": action,
                "should_close": should_close,
                "exit_reason": reason,
                "priority": priority,
                "t_seconds": round(t_sec, 2),
                "npnl": npnl,
                "peak": round(updated.peak_npnl, 6),
                "profit_floor": updated.profit_floor,
                "mfe_usdt": round(updated.mfe_usdt, 6),
                "mae_usdt": round(updated.mae_usdt, 6),
                "momentum_confirmed": bool(mom.get("momentum_confirmed")),
                "momentum_strong": bool(mom.get("momentum_strong")),
                "momentum_weak": bool(mom.get("momentum_weak")),
                "confirmed_reversal": bool(mom.get("confirmed_reversal")),
                "momentum_valid": bool(mom.get("valid")),
                "pnl_uncertain": bool(pnl_info.get("uncertain")),
                "uncertainty_reason": str(pnl_info.get("uncertainty_reason") or ""),
                "pnl_breakdown": pnl_info,
                "momentum_detail": mom,
                "reduce_only": cfg.reduce_only_exits,
                "emergency_preserve_sl": emergency_preserve_sl,
            },
            updated,
        )

    # Priority 1: Exchange-native SL & Emergency Protection
    if exchange_sl_triggered:
        return _result("EMERGENCY_SL_TRIGGERED", "EXCHANGE_NATIVE_SL_TRIGGERED", should_close=True, priority=1, emergency_preserve_sl=True)
    if connectivity_lost or state_inconsistent or pnl_info.get("uncertain"):
        # Preserve exchange-native protection and prevent unverified local exit decisions
        why = (
            "connectivity_lost"
            if connectivity_lost
            else ("state_inconsistent" if state_inconsistent else str(pnl_info.get("uncertainty_reason") or "pnl_uncertain"))
        )
        return _result("EMERGENCY_HOLD_PRESERVE_SL", f"EMERGENCY_PRESERVE_SL:{why}", should_close=False, priority=1, emergency_preserve_sl=True)

    # Priority 2: Position-state reconciliation / unexpected exposure
    if unexpected_exposure:
        return _result("RECONCILE_EXPOSURE", "UNEXPECTED_EXPOSURE_RECONCILE", should_close=False, priority=2, emergency_preserve_sl=True)

    assert npnl is not None
    npnl_val = float(npnl)

    # Priority 3: Adaptive profit-floor violation (NEVER overridden by strong momentum)
    if cfg.adaptive_profit_protection and updated.profit_floor is not None:
        if npnl_val <= float(updated.profit_floor):
            return _result(CLOSE_PROFIT_PROTECTION, CLOSE_PROFIT_PROTECTION, should_close=True, priority=3)

    # Priority 4: Confirmed directional reversal (needs valid 1m candle state)
    if mom.get("valid") and mom.get("confirmed_reversal"):
        r_reason = CLOSE_PROFIT_REVERSAL if npnl_val > 0.0 else CLOSE_REVERSAL
        return _result(r_reason, r_reason, should_close=True, priority=4)

    # Priority 5: Early (30s) and standard (60s) profit capture
    strong_cont = bool(cfg.momentum_extension and mom.get("valid") and mom.get("momentum_strong"))
    if npnl_val >= cfg.early_profit_target_usdt:
        if t_sec >= cfg.standard_profit_seconds and not strong_cont:
            return _result(CLOSE_TAKE_PROFIT, CLOSE_TAKE_PROFIT, should_close=True, priority=5)
        if t_sec >= cfg.early_profit_seconds and t_sec < cfg.standard_profit_seconds and not strong_cont:
            return _result(CLOSE_EARLY_PROFIT, CLOSE_EARLY_PROFIT, should_close=True, priority=5)

    # Priority 6: Stagnation exit (90s, net PnL < $0.03)
    if t_sec >= cfg.stagnation_seconds and npnl_val < cfg.stagnation_min_pnl_usdt:
        return _result(CLOSE_STAGNANT, CLOSE_STAGNANT, should_close=True, priority=6)

    # Priority 7: Weak momentum exit (120s, confirmed weak momentum)
    if t_sec >= cfg.weak_momentum_seconds and mom.get("valid") and mom.get("momentum_weak"):
        return _result(CLOSE_WEAK_MOMENTUM, CLOSE_WEAK_MOMENTUM, should_close=True, priority=7)

    # Priority 8: Extended time stop (180s, net PnL < $0.05)
    if t_sec >= cfg.time_stop_seconds and npnl_val < cfg.time_stop_min_pnl_usdt:
        return _result(CLOSE_TIME_STOP, CLOSE_TIME_STOP, should_close=True, priority=8)

    # Priority 9: Absolute maximum holding duration (300s — never extended)
    if t_sec >= cfg.max_holding_seconds:
        return _result(CLOSE_HARD_TIMEOUT, CLOSE_HARD_TIMEOUT, should_close=True, priority=9)

    # Priority 10: HOLD
    return _result(HOLD_POSITION, "", should_close=False, priority=10)
