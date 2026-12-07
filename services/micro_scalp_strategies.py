"""Deterministic 1s/5s micro-scalp strategies (A/B/C): configs, signals, orders, exits.

Zero LLM calls and zero I/O in any function here; every function is pure and
operates on a snapshot dict produced by :mod:`services.micro_timeframe_feed`.

Units: all ``*_roi`` values are fractions of margin (0.035 == 3.5% ROI); price
move == ROI / leverage. ``max_spread_pct`` is a price fraction (0.0003 == 3 bps).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from services.micro_strategy import round_to_tick
from services.strategy_d_scalper import (
    STRATEGY_D_ID,
    default_strategy_d_config,
)

STRATEGY_A_ID = "strategy_a"
STRATEGY_B_ID = "strategy_b"
STRATEGY_C_ID = "strategy_c"
STRATEGY_E_ID = "strategy_e"
MICRO_STRATEGY_IDS = (STRATEGY_A_ID, STRATEGY_B_ID, STRATEGY_C_ID)
ALL_FIVE_STRATEGY_IDS = (
    STRATEGY_A_ID,
    STRATEGY_B_ID,
    STRATEGY_C_ID,
    STRATEGY_D_ID,
    STRATEGY_E_ID,
)
ALL_STRATEGY_SLOT_IDS = ALL_FIVE_STRATEGY_IDS

TIMED_POSITIVE_PNL_EXIT = "TIMED_POSITIVE_PNL_EXIT"
MAX_HOLD_TIMEOUT_EXIT = "MAX_HOLD_TIMEOUT_EXIT"

MAKER_FEE_RATE = 0.0002
TAKER_FEE_RATE = 0.00055
MAJORS = (
    "BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "LINK", "AVAX", "LTC", "TON", "TRX",
)


def _common(strategy_id: str, name: str, philosophy: str, **kw: Any) -> dict[str, Any]:
    secs = float(kw["timed_positive_seconds"])
    cfg: dict[str, Any] = {
        "strategy_id": strategy_id,
        "display_name": name,
        "philosophy": philosophy,
        "micro_scalp": True,
        "leverage": 5,
        "margin_mode": "isolated",
        "margin_usdt": 6.0,
        "margin_usdt_min": 5.0,
        "margin_usdt_max": 10.0,
        "order_type": "LIMIT",
        "post_only_entries": True,
        "allow_market_fallback": False,
        "maker_fee_rate": MAKER_FEE_RATE,
        "taker_fee_rate": TAKER_FEE_RATE,
        "slippage_buffer_pct": 0.0001,
        "max_breakeven_winrate": 0.60,
        "reduce_only_exits": True,
        "allowed_sides": ["LONG", "SHORT"],
        "entry_timeout_seconds": 5.0,
        "cooldown_seconds": 15.0,
        "timed_positive_exit_enabled": True,
        "timed_positive_max_minutes": round(secs / 60.0, 4),
        "timed_positive_max_bars": 0,
        "llm_in_hot_path": False,
    }
    cfg.update(kw)
    cfg["sl_roi_min"] = cfg["sl_roi"]
    cfg["sl_roi_max"] = cfg["sl_roi"]
    return cfg


def default_strategy_a_config() -> dict[str, Any]:
    return _common(
        STRATEGY_A_ID,
        "1s Liquidity Sweep Grab",
        "Catch 1s stop-hunt wicks beyond a 1m micro swing and fade the reclaim.",
        timeframe="1s",
        structure_timeframe="1m",
        max_spread_pct=0.0003,
        sl_roi=0.035,
        tp1_roi=0.040,
        tp1_close_pct=1.0,
        tp2_roi=0.0,
        tp2_close_pct=0.0,
        timed_positive_seconds=30,
        timed_positive_min_pnl_usdt=0.03,
        max_hold_seconds=90,
        sweep_lookback_1m=10,
        wick_ratio_min=0.60,
        spike_atr_1m_min=1.2,
    )


def default_strategy_b_micro_config() -> dict[str, Any]:
    return _common(
        STRATEGY_B_ID,
        "5s Micro-Impulse Burst",
        "Ride the first 5s volume burst aligned with 1m/5m EMA9/21 slope; exit before a 5m reversal.",
        timeframe="5s",
        structure_timeframe="1m,5m",
        max_spread_pct=0.0003,
        sl_roi=0.045,
        tp1_roi=0.050,
        tp1_close_pct=0.70,
        tp2_roi=0.080,
        tp2_close_pct=0.30,
        be_after_tp1=True,
        be_roi_after_tp1=0.005,
        timed_positive_seconds=60,
        timed_positive_min_pnl_usdt=0.04,
        max_hold_seconds=180,
        volume_ratio_min=1.0,
        volume_ratio_bars=20,
        max_chase_atr_5s=0.30,
        breakout_lookback_5s=12,
    )


def default_strategy_c_config() -> dict[str, Any]:
    return _common(
        STRATEGY_C_ID,
        "5s Safe Spread-Reversion & Loss-Recovery Scalp",
        "Defensive maker-only RSI-extreme reversion at 1m VWAP/Bollinger on liquid majors.",
        timeframe="5s",
        structure_timeframe="1m",
        max_spread_pct=0.0002,
        sl_roi=0.030,
        tp1_roi=0.035,
        tp1_close_pct=1.0,
        tp2_roi=0.0,
        tp2_close_pct=0.0,
        timed_positive_seconds=45,
        timed_positive_min_pnl_usdt=0.03,
        max_hold_seconds=120,
        rsi_long_max=25.0,
        rsi_short_min=75.0,
        atr_pct_1m_max=0.015,
        majors_only=True,
    )


def default_strategy_e_config() -> dict[str, Any]:
    return _common(
        STRATEGY_E_ID,
        "Strategy E — 1m EMA Ribbon Pullback & Volume Reclaim",
        "Enter 1m EMA9/EMA21 trend pullbacks with volume reclaim, 5x isolated and reduce-only brackets.",
        timeframe="1m",
        structure_timeframe="5m",
        max_spread_pct=0.0010,
        margin_usdt=2.5,
        margin_usdt_min=2.5,
        margin_usdt_max=6.0,
        sl_roi=0.045,
        tp1_roi=0.055,
        tp1_close_pct=1.0,
        tp2_roi=0.0,
        tp2_close_pct=0.0,
        timed_positive_seconds=10,
        timed_positive_min_pnl_usdt=0.0,
        max_hold_seconds=60,
        ema_fast=9,
        ema_slow=21,
        confirm_volume_ratio=1.05,
    )


DEFAULT_CONFIGS = {
    STRATEGY_A_ID: default_strategy_a_config,
    STRATEGY_B_ID: default_strategy_b_micro_config,
    STRATEGY_C_ID: default_strategy_c_config,
    STRATEGY_E_ID: default_strategy_e_config,
}


# --------------------------------------------------------------------------- #
# Fee-positive net-edge gate
# --------------------------------------------------------------------------- #
def net_edge_after_fees(cfg: Mapping[str, Any], spread_pct: float) -> dict[str, Any]:
    """Net TP/SL price moves after fees+spread and the break-even win rate."""
    lev = max(1.0, float(cfg.get("leverage") or 5))
    maker = float(cfg.get("maker_fee_rate") or MAKER_FEE_RATE)
    taker = float(cfg.get("taker_fee_rate") or TAKER_FEE_RATE)
    slip = float(cfg.get("slippage_buffer_pct") or 0.0)
    tp_move = float(cfg.get("tp1_roi") or 0.0) / lev
    sl_move = float(cfg.get("sl_roi") or 0.0) / lev
    net_tp = tp_move - 2.0 * maker - spread_pct - slip          # entry+TP both maker
    loss_sl = sl_move + maker + taker + spread_pct + slip        # SL fills as taker
    denom = net_tp + loss_sl
    be_wr = (loss_sl / denom) if denom > 0 else 1.0
    return {
        "tp_move": tp_move,
        "sl_move": sl_move,
        "net_tp_move": net_tp,
        "net_sl_loss": loss_sl,
        "breakeven_winrate": be_wr,
        "positive": net_tp > 0 and be_wr <= float(cfg.get("max_breakeven_winrate") or 0.60),
    }


def _reject(reason: str) -> dict[str, Any]:
    return {"signal": False, "reason": reason}


def _ok(side: str, cfg: Mapping[str, Any], snap: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    edge = net_edge_after_fees(cfg, float(snap.get("spread_pct") or 0.0))
    if not edge["positive"]:
        return _reject(f"net_edge_negative:be_wr={edge['breakeven_winrate']:.3f}")
    allowed = {str(x).upper() for x in (cfg.get("allowed_sides") or ["LONG", "SHORT"])}
    if side not in allowed:
        return _reject(f"side_disabled:{side}")
    return {
        "signal": True,
        "side": side,
        "strategy_id": cfg.get("strategy_id"),
        "reason": "ok",
        "edge": edge,
        **extra,
    }


def _spread_ok(cfg: Mapping[str, Any], snap: Mapping[str, Any]) -> str | None:
    sp = snap.get("spread_pct")
    if sp is None:
        return "no_spread"
    if float(sp) > float(cfg.get("max_spread_pct") or 0.0003):
        return "spread_too_wide"
    return None


# --------------------------------------------------------------------------- #
# Strategy A - 1s liquidity sweep grab
# --------------------------------------------------------------------------- #
def signal_strategy_a(snap: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or default_strategy_a_config()
    bad = _spread_ok(cfg, snap)
    if bad:
        return _reject(bad)
    spike = snap.get("spike_1s")   # second-last closed 1s bar (o,h,l,c)
    reclaim = snap.get("reclaim_1s")  # last closed 1s bar
    atr1m = snap.get("atr_1m")
    sh, sl_ = snap.get("swing_high_1m"), snap.get("swing_low_1m")
    if not spike or not reclaim or not atr1m or sh is None or sl_ is None:
        return _reject("warmup")
    o, h, l, c = spike
    rng = h - l
    if rng <= 0:
        return _reject("flat_spike")
    spike_atr = rng / atr1m
    wick_min = float(cfg.get("wick_ratio_min", 0.60))
    atr_min = float(cfg.get("spike_atr_1m_min", 1.2))
    upper_wick = (h - max(o, c)) / rng
    lower_wick = (min(o, c) - l) / rng
    if h > sh and upper_wick >= wick_min and spike_atr >= atr_min and reclaim[3] <= sh:
        return _ok("SHORT", cfg, snap, wick_ratio=upper_wick, spike_atr_1m=spike_atr, swept_level=sh)
    if l < sl_ and lower_wick >= wick_min and spike_atr >= atr_min and reclaim[3] >= sl_:
        return _ok("LONG", cfg, snap, wick_ratio=lower_wick, spike_atr_1m=spike_atr, swept_level=sl_)
    return _reject("no_sweep")


# --------------------------------------------------------------------------- #
# Strategy B - 5s micro-impulse burst
# --------------------------------------------------------------------------- #
def signal_strategy_b(snap: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or default_strategy_b_micro_config()
    bad = _spread_ok(cfg, snap)
    if bad:
        return _reject(bad)
    vr = snap.get("volume_ratio_5s")
    chase = snap.get("chase_atr_5s")
    brk = snap.get("breakout_5s")  # "UP" | "DOWN" | None for the last closed 5s bar
    if vr is None or brk is None:
        return _reject("warmup" if vr is None else "no_breakout")
    if vr < float(cfg.get("volume_ratio_min", 1.0)):
        return _reject("volume_ratio_low")
    if chase is None or chase > float(cfg.get("max_chase_atr_5s", 0.30)):
        return _reject("chase_extended")
    s1, s5 = snap.get("ema_slope_1m"), snap.get("ema_slope_5m")
    want = 1 if brk == "UP" else -1
    if s1 != want or s5 != want:
        return _reject("htf_slope_misaligned")
    return _ok("LONG" if want == 1 else "SHORT", cfg, snap, volume_ratio=vr, chase_atr_5s=chase)


# --------------------------------------------------------------------------- #
# Strategy C - 5s safe spread reversion
# --------------------------------------------------------------------------- #
def signal_strategy_c(snap: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or default_strategy_c_config()
    bad = _spread_ok(cfg, snap)
    if bad:
        return _reject(bad)
    base = str(snap.get("base") or "").upper()
    if cfg.get("majors_only", True) and base not in MAJORS:
        return _reject("not_major")
    rsi, atrp = snap.get("rsi_5s"), snap.get("atr_pct_1m")
    if rsi is None or atrp is None:
        return _reject("warmup")
    if atrp > float(cfg.get("atr_pct_1m_max", 0.015)):
        return _reject("volatility_chaos")
    px = snap.get("price")
    vwap, bb_lo, bb_hi = snap.get("vwap_1m"), snap.get("bb_lower_1m"), snap.get("bb_upper_1m")
    if px is None or vwap is None or bb_lo is None or bb_hi is None:
        return _reject("warmup")
    if rsi < float(cfg.get("rsi_long_max", 25.0)) and (px <= bb_lo or px <= vwap * (1 - 0.0005)):
        return _ok("LONG", cfg, snap, rsi=rsi)
    if rsi > float(cfg.get("rsi_short_min", 75.0)) and (px >= bb_hi or px >= vwap * (1 + 0.0005)):
        return _ok("SHORT", cfg, snap, rsi=rsi)
    return _reject("no_reversion_setup")


SIGNAL_FUNCS = {
    STRATEGY_A_ID: signal_strategy_a,
    STRATEGY_B_ID: signal_strategy_b,
    STRATEGY_C_ID: signal_strategy_c,
}


def evaluate_signal(strategy_id: str, snap: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    fn = SIGNAL_FUNCS.get(strategy_id)
    if fn is None:
        return _reject("unknown_strategy")
    return fn(snap, cfg)


# --------------------------------------------------------------------------- #
# Orders
# --------------------------------------------------------------------------- #
def build_micro_order(
    cfg: Mapping[str, Any],
    side: str,
    snap: Mapping[str, Any],
    *,
    tick_size: float = 0.0,
) -> dict[str, Any]:
    """Maker-first post_only LIMIT entry + reduce_only SL / TP1 / TP2 brackets."""
    lev = float(cfg.get("leverage") or 5)
    side = side.upper()
    d = 1.0 if side == "LONG" else -1.0
    bid, ask = float(snap["bid"]), float(snap["ask"])
    entry = bid if side == "LONG" else ask  # sit on our own side of the book => maker
    tick = tick_size if tick_size > 0 else max(entry * 1e-6, 1e-9)
    entry = round_to_tick(entry, tick, mode="down" if side == "LONG" else "up")

    # SL rounds away from entry, TP toward entry: for both that is "down" on LONG, "up" on SHORT
    # (LONG SL below entry -> down is away; LONG TP above entry -> down is toward entry).
    rmode = "down" if side == "LONG" else "up"

    def _lvl(roi: float, *, is_sl: bool) -> float:
        raw = entry * (1.0 + d * (-1.0 if is_sl else 1.0) * roi / lev)
        return round_to_tick(raw, tick, mode=rmode)

    margin = min(float(cfg.get("margin_usdt_max", 10.0)), max(float(cfg.get("margin_usdt_min", 5.0)), float(cfg.get("margin_usdt", 6.0))))
    sl = _lvl(float(cfg["sl_roi"]), is_sl=True)
    tp1 = _lvl(float(cfg["tp1_roi"]), is_sl=False)
    tp2 = _lvl(float(cfg["tp2_roi"]), is_sl=False) if float(cfg.get("tp2_roi") or 0) > 0 else None
    notional = margin * lev
    return {
        "symbol": snap.get("symbol"),
        "side": side,
        "order_type": "LIMIT",
        "post_only": bool(cfg.get("post_only_entries", True)),
        "limit_price": entry,
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp1_close_pct": float(cfg.get("tp1_close_pct") or 1.0),
        "tp2_close_pct": float(cfg.get("tp2_close_pct") or 0.0),
        "leverage": int(lev),
        "margin_mode": "isolated",
        "margin_usdt": margin,
        "notional": notional,
        "qty": notional / entry if entry > 0 else 0.0,
        "reduce_only_exits": True,
        "strategy_id": cfg.get("strategy_id"),
        "timeframe": cfg.get("timeframe"),
        "max_hold_seconds": float(cfg.get("max_hold_seconds") or 0),
        "origin": "lg",
        "source_detail": "micro_scalp",
    }


# --------------------------------------------------------------------------- #
# Exits (seconds-based)
# --------------------------------------------------------------------------- #
def evaluate_micro_hold_exit(
    cfg: Mapping[str, Any],
    *,
    elapsed_seconds: float,
    pnl_usdt: float,
) -> dict[str, Any]:
    """Timed Positive-PnL Exit + hard max-hold timer for micro positions."""
    elapsed = float(elapsed_seconds)
    pnl = float(pnl_usdt)
    max_hold = float(cfg.get("max_hold_seconds") or 0)
    t_pos = float(cfg.get("timed_positive_seconds") or 0)
    min_pnl = max(0.0, float(cfg.get("timed_positive_min_pnl_usdt") or 0.0))
    if cfg.get("timed_positive_exit_enabled", True) and t_pos > 0 and elapsed >= t_pos and pnl > 0 and pnl >= min_pnl:
        return {"triggered": True, "exit_reason": TIMED_POSITIVE_PNL_EXIT, "reduce_only": True}
    if max_hold > 0 and elapsed >= max_hold:
        return {"triggered": True, "exit_reason": MAX_HOLD_TIMEOUT_EXIT, "reduce_only": True}
    return {"triggered": False, "exit_reason": None}


def position_pnl_usdt(side: str, entry: float, price: float, qty: float) -> float:
    d = 1.0 if side.upper() == "LONG" else -1.0
    v = d * (price - entry) * qty
    return v if math.isfinite(v) else 0.0
