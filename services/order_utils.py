"""Shared helpers for the order_list producer and position_checker consumer."""
from __future__ import annotations

import math
import time
from typing import Any

from services.roi_levels import compute_roi_levels

CONFIRMED_LONG_BIAS = {"bullish", "long", "up", "uptrend"}
CONFIRMED_SHORT_BIAS = {"bearish", "short", "down", "downtrend"}


def f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def confirmed_direction(market_data: Any, signal: Any) -> str | None:
    """Return the confirmed ``LONG``/``SHORT`` direction, or ``None``.

    The setup is already trend/momentum gated upstream; this extra EMA/price
    alignment check guarantees the queue never carries a random/counter-trend
    order. SL and TP must also already be present.
    """
    side = str(getattr(signal, "direction", "") or "").strip().upper()
    if side not in {"LONG", "SHORT"}:
        return None
    if f(getattr(signal, "stop_loss", 0.0)) <= 0:
        return None
    if f(getattr(signal, "take_profit_1", 0.0)) <= 0 and f(
        getattr(signal, "take_profit", 0.0)
    ) <= 0:
        return None

    close = f(
        getattr(market_data, "closed_candle_close_15m", 0.0)
        or getattr(market_data, "current_price", 0.0)
    )
    ema20 = f(getattr(market_data, "ema_20_15m", 0.0))
    ema50 = f(getattr(market_data, "ema_50_15m", 0.0))
    bias = str(getattr(market_data, "bias_15m_trend", "") or "").strip().lower()

    if side == "LONG":
        if bias in CONFIRMED_SHORT_BIAS:
            return None
        if close > 0 and ema20 > 0 and ema50 > 0:
            if not (close >= ema20 and ema20 >= ema50):
                return None
        elif bias and bias not in CONFIRMED_LONG_BIAS:
            return None
    else:
        if bias in CONFIRMED_LONG_BIAS:
            return None
        if close > 0 and ema20 > 0 and ema50 > 0:
            if not (close <= ema20 and ema20 <= ema50):
                return None
        elif bias and bias not in CONFIRMED_SHORT_BIAS:
            return None
    return side


def reprice_signal_to_market(
    signal: Any,
    *,
    side: str,
    live_price: float,
    leverage: float,
    sl_roi_pct: float,
    tp1_roi_pct: float,
    tp2_roi_pct: float,
    tick_size: float | None = None,
    now_ts: float | None = None,
) -> Any:
    """Re-anchor an order's entry/SL/TP to the live market price.

    ``sl_roi_pct`` / ``tp1_roi_pct`` are expressed in ROI percent (7.5, 8.0);
    ``compute_roi_levels`` expects fractions, so they are divided by 100.
    """
    live = float(live_price)
    if not math.isfinite(live) or live <= 0:
        raise ValueError("live_market_price must be positive")
    now = float(now_ts if now_ts is not None else time.time())
    levels = compute_roi_levels(
        live,
        side,
        5.0 if leverage <= 0 else float(leverage),
        sl_roi_pct=max(0.0001, float(sl_roi_pct) / 100.0),
        tp1_roi_pct=max(0.0001, float(tp1_roi_pct) / 100.0),
        tp2_roi_pct=max(0.0, float(tp2_roi_pct) / 100.0),
        tick_size=tick_size,
    )

    signal.entry_price = live
    signal.breakout_price = live
    signal.stop_loss = levels.sl
    signal.take_profit = levels.tp1
    signal.take_profit_1 = levels.tp1
    signal.take_profit_2 = levels.tp2
    signal.risk_reward = _risk_reward(live, levels.sl, levels.tp1, side)
    signal.confirmed = True
    # Refresh the pulse so the immediate market order can never be rejected
    # as a stale 5m signal between the producer write and the consumer pop.
    signal.breakout_detected_at = now
    signal.breakout_candle_close_ts = int(now * 1000)
    signal.breakout_candle_close = live
    signal.breakout_candle_open = live
    signal.breakout_candle_high = live
    signal.breakout_candle_low = live
    signal.breakout_candle_range = 0.0
    return levels


def _risk_reward(entry: float, sl: float, tp: float, side: str) -> float:
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    if risk <= 0 or reward <= 0:
        return 0.0
    return round(reward / risk, 4)
