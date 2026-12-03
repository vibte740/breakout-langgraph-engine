"""Deterministic ROI-based SL/TP price levels.

Formula (ROI is measured on margin, 5x isolated default):
    price_move_pct = roi_pct / leverage

Current live profile (5x isolated):
    SL  = 6.5% ROI -> 1.30% price move (hard cap 7.5% ROI)
    TP1 = 9% ROI -> 1.80% price move (close 50%)
    TP2 = disabled for LangGraph (single 100% TP1 only)

LONG:
    sl  = entry * (1 - 0.065 / L)
    tp1 = entry * (1 + 0.09 / L)
    tp2 = 0 (disabled)

SHORT:
    sl  = entry * (1 + 0.065 / L)
    tp1 = entry * (1 - 0.09 / L)
    tp2 = 0 (disabled)
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math

SL_ROI_PCT = 0.08
MAX_SL_ROI = 0.10
MAX_SL_ROI = 0.075
TP1_ROI_PCT = 0.10
TP2_ROI_PCT = 0.0


@dataclass(frozen=True)
class RoiLevels:
    sl: float
    tp1: float
    tp2: float
    sl_price_pct: float
    tp1_price_pct: float
    tp2_price_pct: float


def _round_to_tick(price: float, tick_size: float | None) -> float:
    if not tick_size or tick_size <= 0:
        return float(price)
    tick = Decimal(str(tick_size))
    px = Decimal(str(price))
    steps = (px / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float(steps * tick)


def _is_long(side: str) -> bool:
    return str(side or "").strip().lower() in {"long", "buy"}


def compute_roi_levels(
    entry_price: float,
    side: str,
    leverage: float,
    *,
    sl_roi_pct: float = SL_ROI_PCT,
    tp1_roi_pct: float = TP1_ROI_PCT,
    tp2_roi_pct: float = TP2_ROI_PCT,
    tick_size: float | None = None,
) -> RoiLevels:
    """Compute exact SL/TP1/TP2 prices from entry, side and confirmed leverage."""
    entry = float(entry_price)
    lev = float(leverage)
    if not math.isfinite(entry) or entry <= 0:
        raise ValueError("entry_price must be a positive finite number")
    if not math.isfinite(lev) or lev < 1:
        raise ValueError("leverage must be >= 1")
    if not (0 < float(sl_roi_pct) and 0 < tp1_roi_pct):
        raise ValueError("ROI targets must satisfy SL > 0 and TP1 > 0")
    if float(tp2_roi_pct) > 0 and float(tp2_roi_pct) <= float(tp1_roi_pct):
        raise ValueError("TP2 must be greater than TP1 when enabled")

    sl_move = float(sl_roi_pct) / lev
    tp1_move = float(tp1_roi_pct) / lev
    tp2_move = max(0.0, float(tp2_roi_pct)) / lev

    if _is_long(side):
        sl_raw = entry * (1.0 - sl_move)
        tp1_raw = entry * (1.0 + tp1_move)
        tp2_raw = entry * (1.0 + tp2_move) if tp2_move > 0 else 0.0
    else:
        sl_raw = entry * (1.0 + sl_move)
        tp1_raw = entry * (1.0 - tp1_move)
        tp2_raw = entry * (1.0 - tp2_move) if tp2_move > 0 else 0.0

    if sl_raw <= 0 or tp1_raw <= 0:
        raise ValueError("computed ROI levels must be > 0")

    return RoiLevels(
        sl=_round_to_tick(sl_raw, tick_size),
        tp1=_round_to_tick(tp1_raw, tick_size),
        tp2=_round_to_tick(tp2_raw, tick_size) if tp2_raw > 0 else 0.0,
        sl_price_pct=sl_move,
        tp1_price_pct=tp1_move,
        tp2_price_pct=tp2_move,
    )


def validate_roi_levels(
    entry_price: float,
    side: str,
    leverage: float,
    sl: float | None,
    tp1: float | None,
    tp2: float | None,
    *,
    sl_roi_pct: float = SL_ROI_PCT,
    tp1_roi_pct: float = TP1_ROI_PCT,
    tp2_roi_pct: float = TP2_ROI_PCT,
    tick_size: float | None = None,
    tolerance_ticks: int = 1,
) -> tuple[bool, str]:
    """Return ``(ok, reason)``; reject missing, wrong-side, or mismatched levels."""
    try:
        expected = compute_roi_levels(
            entry_price,
            side,
            leverage,
            sl_roi_pct=sl_roi_pct,
            tp1_roi_pct=tp1_roi_pct,
            tp2_roi_pct=tp2_roi_pct,
            tick_size=tick_size,
        )
    except ValueError as exc:
        return False, f"invalid_roi_sl_tp: {exc}"

    entry = float(entry_price)
    is_long = _is_long(side)
    tick = float(tick_size) if tick_size and tick_size > 0 else max(entry * 1e-6, 1e-9)
    tolerance = tick * max(1, tolerance_ticks) * 1.01

    required = (("sl", sl, expected.sl), ("tp1", tp1, expected.tp1))
    optional = (("tp2", tp2, expected.tp2),) if expected.tp2 > 0 else ()
    for name, got, want in required + optional:
        if got is None or not math.isfinite(float(got)) or float(got) <= 0:
            return False, f"invalid_roi_sl_tp: {name}_missing"
        if abs(float(got) - float(want)) > tolerance:
            return False, (
                f"invalid_roi_sl_tp: {name}_mismatch expected={want:.8g} "
                f"got={float(got):.8g} tolerance={tolerance:.8g}"
            )

    if is_long:
        if not (float(sl) < entry < float(tp1)):
            return False, "invalid_roi_sl_tp: LONG levels must satisfy SL < entry < TP1"
        if tp2 is not None and float(tp2) > 0 and not (float(tp1) < float(tp2)):
            return False, "invalid_roi_sl_tp: LONG TP2 must be above TP1"
    else:
        if not (float(sl) > entry > float(tp1)):
            return False, "invalid_roi_sl_tp: SHORT levels must satisfy SL > entry > TP1"
        if tp2 is not None and float(tp2) > 0 and not (float(tp1) > float(tp2)):
            return False, "invalid_roi_sl_tp: SHORT TP2 must be below TP1"
    return True, "ok"
