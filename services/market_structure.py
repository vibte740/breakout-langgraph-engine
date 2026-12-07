"""Anti-pump / trend-exhaustion and ATR-calibrated entry structure helpers.

These are deterministic, side-aware gates used before any LangGraph entry:

* Never SHORT a coin that is pumping (15m/1h trend and VWAP agreement plus
  1h/4h return, RSI and higher-high/higher-low exhaustion checks).
* Never LONG a coin that is dumping.
* Convert 15m ATR into a realistic stop and single take-profit at 5x.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

from services.strategy_policy import load_policy, policy_get


@dataclass(frozen=True)
class AtrRiskLevels:
    sl_price: float
    tp1_price: float
    sl_price_pct: float
    tp1_price_pct: float
    sl_roi_pct: float
    tp1_roi_pct: float
    atr_pct_15m: float
    tp2_price: float = 0.0
    tp2_price_pct: float = 0.0
    tp2_roi_pct: float = 0.0


def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _is_long(direction: str) -> bool:
    return str(direction or "").strip().upper() in {"LONG", "BUY"}


def anti_pump_rejection(market_data: Any, direction: str) -> str | None:
    """Return a hard-reject reason, or ``None`` when the entry is allowed."""
    if market_data is None:
        return "no_market_data"
    long = _is_long(direction)
    policy = load_policy()
    allowed = set(policy.get("allowed_sides") or ["LONG", "SHORT"])
    if ("LONG" if long else "SHORT") not in allowed:
        return "side_blocked_by_policy"
    close15 = _f(getattr(market_data, "closed_candle_close_15m", 0.0))
    close1h = _f(getattr(market_data, "closed_candle_close_1h", 0.0))
    ema20_15 = _f(getattr(market_data, "ema_20_15m", 0.0))
    ema50_15 = _f(getattr(market_data, "ema_50_15m", 0.0))
    ema20_1h = _f(getattr(market_data, "ema_20_1h", 0.0))
    ema50_1h = _f(getattr(market_data, "ema_50_1h", 0.0))
    vwap15 = _f(getattr(market_data, "vwap_15m", 0.0))
    change_1h = _f(getattr(market_data, "change_1h_pct", 0.0))
    change_4h = _f(getattr(market_data, "change_4h_pct", 0.0))
    rsi15 = _f(getattr(market_data, "rsi_15m", 50.0), 50.0)
    slope15 = _f(getattr(market_data, "ema20_slope_15m", 0.0))
    hh_hl = bool(getattr(market_data, "higher_highs_lows_15m", False))
    bos15 = str(getattr(market_data, "bias_15m_bos", "none") or "none").lower()
    vol15 = _f(getattr(market_data, "volume_ratio_15m", 0.0))

    if min(close15, close1h, ema20_15, ema50_15, ema20_1h, ema50_1h, vwap15) <= 0:
        return "mtf_structure_data_missing"

    require_alignment = bool(policy.get("require_htf_ema_vwap_alignment", True))
    if long:
        if change_1h <= -2.5:
            return "active_pump_detected"
        if require_alignment and (
            close15 <= ema20_15
            or ema20_15 <= ema50_15
            or close1h <= ema20_1h
            or ema20_1h <= ema50_1h
            or close15 <= vwap15
            or slope15 < 0
        ):
            return "counter_trend_pump_blocked"
        min_rvol = float(policy_get("min_volume_ratio", 1.0) or 1.0)
        if bos15 != "bullish" or vol15 < min_rvol:
            return "no_confirmed_bullish_bos"
        return None

    # SHORT: never short a pump.
    pump_threshold = float(policy.get("block_short_if_1h_pump_above_pct", 2.0) or 2.0)
    if change_1h >= pump_threshold or change_4h >= max(5.0, pump_threshold * 2):
        return "active_pump_detected"
    if rsi15 > 58.0 or hh_hl:
        return "active_pump_detected"
    if require_alignment and (
        close15 >= ema20_15
        or ema20_15 >= ema50_15
        or close1h >= ema20_1h
        or ema20_1h >= ema50_1h
        or close15 >= vwap15
        or slope15 >= 0
    ):
        return "counter_trend_pump_blocked"
    min_rvol = float(policy_get("min_volume_ratio", 1.0) or 1.0)
    if bos15 != "bearish" or vol15 < min_rvol:
        return "no_confirmed_bearish_bos"
    return None


def atr_calibrated_levels(
    *,
    entry_price: float,
    direction: str,
    atr_pct_15m: float,
    leverage: float = 5.0,
    tick_size: float = 0.0,
    min_risk_reward: float = 0.0,
) -> AtrRiskLevels | None:
    """Calibrate SL (-1.2% / -6% ROI), TP1 (+1.0% / +5% ROI), TP2 (+2.0% / +10% ROI).

    Defaults to the explicit 5x-normalized swing targets when
    ``MTF_FIXED_SL_TP_ENABLED`` is true (default), while preserving policy
    overrides when disabled.
    """
    entry = _f(entry_price)
    lev = _f(leverage, 5.0) or 5.0
    if entry <= 0 or lev <= 0:
        return None
    atr_pct = _f(atr_pct_15m)
    atr_frac = (atr_pct / 100.0) if atr_pct > 0 else 0.012
    fixed_bracket = os.getenv("MTF_FIXED_SL_TP_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if fixed_bracket:
        sl_pct = 0.012
        tp_pct = 0.010
        tp2_pct = 0.020
    else:
        multiplier = float(policy_get("sl_atr_multiplier", 1.8) or 1.8)
        sl_roi_min = float(policy_get("sl_roi_min", 0.06) or 0.06)
        sl_roi_max = float(policy_get("sl_roi_max", 0.12) or 0.12)
        tp1_roi_target = float(policy_get("tp1_roi", 0.05) or 0.05)
        single_tp_only = bool(policy_get("single_tp_only", False))
        tp2_roi_target = 0.0 if single_tp_only else float(
            policy_get("tp2_roi", 0.10) or 0.10
        )
        sl_pct = min(
            sl_roi_max / lev,
            max(sl_roi_min / lev, multiplier * atr_frac),
        )
        tp_pct = min(0.036, max(0.0, tp1_roi_target / lev))
        tp2_pct = 0.0 if single_tp_only else min(0.048, max(0.0, tp2_roi_target / lev))
        if min_risk_reward > 0 and tp_pct > 0:
            sl_pct = max(sl_roi_min / lev, min(sl_pct, tp_pct / min_risk_reward))
    long = _is_long(direction)
    sl_raw = entry * (1.0 - sl_pct) if long else entry * (1.0 + sl_pct)
    tp_raw = entry * (1.0 + tp_pct) if long else entry * (1.0 - tp_pct)
    tp2_raw = entry * (1.0 + tp2_pct) if long else entry * (1.0 - tp2_pct)
    tick = _f(tick_size)
    if tick > 0:
        sl_price = round(sl_raw / tick) * tick
        tp_price = round(tp_raw / tick) * tick
        tp2_price = (
            round(tp2_raw / tick) * tick if tp2_pct > 0 else 0.0
        )
    else:
        sl_price, tp_price = sl_raw, tp_raw
        tp2_price = tp2_raw if tp2_pct > 0 else 0.0
    return AtrRiskLevels(
        sl_price=float(sl_price),
        tp1_price=float(tp_price),
        sl_price_pct=sl_pct,
        tp1_price_pct=tp_pct,
        sl_roi_pct=sl_pct * lev * 100.0,
        tp1_roi_pct=tp_pct * lev * 100.0,
        atr_pct_15m=atr_pct,
        tp2_price=float(tp2_price),
        tp2_price_pct=tp2_pct,
        tp2_roi_pct=tp2_pct * lev * 100.0,
    )


def opposing_swing_blocks_tp1(
    *,
    direction: str,
    entry_price: float,
    tp1_price: float,
    market_data: Any,
) -> bool:
    """True if a 15m/1h swing sits between entry and TP1."""
    entry = _f(entry_price)
    tp = _f(tp1_price)
    if entry <= 0 or tp <= 0:
        return False
    if _is_long(direction):
        resistance = max(
            _f(getattr(market_data, "bias_15m_swing_high", 0.0)),
            _f(getattr(market_data, "bias_1h_swing_high", 0.0)),
        )
        return entry < resistance < tp
    support = min(
        _f(getattr(market_data, "bias_15m_swing_low", 0.0)) or 1e18,
        _f(getattr(market_data, "bias_1h_swing_low", 0.0)) or 1e18,
    )
    return tp < support < entry


__all__ = [
    "AtrRiskLevels",
    "anti_pump_rejection",
    "atr_calibrated_levels",
    "opposing_swing_blocks_tp1",
]
