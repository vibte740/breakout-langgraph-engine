"""Adaptive price-movement and micro-profit engine.

The engine converts raw market movement into a *net* edge after spread, fees,
slippage and tick-size costs, then derives tick-rounded MICRO_SL / MICRO_TP
levels. Low-edge setups are rejected before any execution path is reached.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import math
from typing import Any


@dataclass(frozen=True)
class MicroEdge:
    symbol: str
    direction: str
    entry_price: float
    tick_size: float
    atr: float
    atr_pct: float
    spread_pct: float
    depth_usdt: float
    imbalance: float
    momentum_pct: float
    expected_move: float
    gross_move: float
    fee_cost: float
    spread_cost: float
    slippage_cost: float
    net_move: float
    edge_ratio: float
    approved: bool
    reason: str


@dataclass(frozen=True)
class MicroLevels:
    stop_loss: float
    take_profit: float
    risk: float
    reward: float
    risk_reward: float
    net_edge: float
    tick_size: float


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _tick(value: Any, entry: float) -> float:
    tick = _f(value)
    if tick > 0:
        return tick
    return max(entry * 1e-6, 1e-9)


def round_to_tick(price: float, tick_size: float, *, mode: str = "nearest") -> float:
    """Round a price to tick precision.

    ``mode`` is ``nearest``, ``up`` or ``down``. MICRO_SL is rounded away from
    entry and MICRO_TP is rounded toward entry by callers to avoid promising
    an unattainable target.
    """
    tick = _tick(tick_size, price)
    value = Decimal(str(price)) / Decimal(str(tick))
    rounding = {"nearest": None, "up": ROUND_CEILING, "down": ROUND_FLOOR}.get(mode)
    if rounding is None:
        units = value.quantize(Decimal("1"))
    else:
        units = value.quantize(Decimal("1"), rounding=rounding)
    return float(units * Decimal(str(tick)))


def compute_micro_edge(
    *,
    symbol: str,
    direction: str,
    entry_price: float,
    tick_size: float,
    atr: float,
    spread_pct: float,
    depth_usdt: float,
    imbalance: float,
    momentum_pct: float,
    taker_fee_rate: float,
    slippage_buffer_pct: float,
    min_edge_ratio: float,
    min_imbalance: float,
    max_spread_pct: float,
    min_depth_usdt: float,
) -> MicroEdge:
    """Compute net expected movement and decide whether a micro setup trades."""
    entry = _f(entry_price)
    tick = _tick(tick_size, entry)
    atr_abs = max(0.0, _f(atr))
    spread = max(0.0, _f(spread_pct))
    depth = max(0.0, _f(depth_usdt))
    imbalance_v = max(-1.0, min(1.0, _f(imbalance)))
    momentum = _f(momentum_pct)
    fee_rate = max(0.0, _f(taker_fee_rate))
    slippage = max(0.0, _f(slippage_buffer_pct))

    atr_pct = (atr_abs / entry * 100.0) if entry > 0 else 0.0
    absolute_move = abs(momentum) / 100.0 * entry
    expected_move = max(atr_abs, absolute_move * 0.50, tick * 3.0)
    gross_move = expected_move
    fee_cost = entry * fee_rate * 2.0
    spread_cost = entry * spread
    slippage_cost = entry * slippage
    net_move = gross_move - fee_cost - spread_cost - slippage_cost
    edge_ratio = net_move / atr_abs if atr_abs > 0 else 0.0

    reason = ""
    if entry <= 0 or atr_abs <= 0:
        reason = "invalid_price_or_atr"
    elif depth < min_depth_usdt:
        reason = "insufficient_orderbook_depth"
    elif spread > max_spread_pct:
        reason = "spread_too_wide"
    elif (
        (direction.lower() == "long" and imbalance_v < min_imbalance)
        or (direction.lower() == "short" and imbalance_v > -min_imbalance)
    ):
        reason = "orderbook_imbalance_against_direction"
    elif edge_ratio < min_edge_ratio:
        reason = "net_edge_below_threshold"

    return MicroEdge(
        symbol=symbol,
        direction=direction,
        entry_price=entry,
        tick_size=tick,
        atr=atr_abs,
        atr_pct=atr_pct,
        spread_pct=spread,
        depth_usdt=depth,
        imbalance=imbalance_v,
        momentum_pct=momentum,
        expected_move=expected_move,
        gross_move=gross_move,
        fee_cost=fee_cost,
        spread_cost=spread_cost,
        slippage_cost=slippage_cost,
        net_move=net_move,
        edge_ratio=edge_ratio,
        approved=not reason,
        reason=reason or "ok",
    )


def compute_micro_levels(
    edge: MicroEdge,
    *,
    sl_atr_mult: float,
    tp_atr_mult: float,
    min_risk_reward: float,
    min_ticks: float,
) -> MicroLevels:
    """Derive tick-rounded MICRO_SL and MICRO_TP from an approved edge."""
    if not edge.approved:
        raise ValueError(f"micro_edge_not_approved: {edge.reason}")

    long = edge.direction.lower() == "long"
    min_risk = max(edge.tick_size * min_ticks, edge.spread_cost * 1.5)
    risk = max(edge.atr * sl_atr_mult, min_risk)
    reward = max(edge.atr * tp_atr_mult, risk * min_risk_reward, edge.net_move * 1.25)

    if long:
        sl_raw = edge.entry_price - risk
        tp_raw = edge.entry_price + reward
        sl = round_to_tick(sl_raw, edge.tick_size, mode="down")
        tp = round_to_tick(tp_raw, edge.tick_size, mode="down")
    else:
        sl_raw = edge.entry_price + risk
        tp_raw = edge.entry_price - reward
        sl = round_to_tick(sl_raw, edge.tick_size, mode="up")
        tp = round_to_tick(tp_raw, edge.tick_size, mode="up")

    actual_risk = abs(edge.entry_price - sl)
    actual_reward = abs(tp - edge.entry_price)
    rr = actual_reward / actual_risk if actual_risk > 0 else 0.0
    return MicroLevels(
        stop_loss=sl,
        take_profit=tp,
        risk=actual_risk,
        reward=actual_reward,
        risk_reward=rr,
        net_edge=edge.net_move,
        tick_size=edge.tick_size,
    )


class MicroRiskManager:
    """In-memory daily loss and consecutive-loss circuit breaker."""

    def __init__(self, daily_loss_pct: float, max_consecutive_losses: int):
        self.daily_loss_pct = max(0.0, _f(daily_loss_pct))
        self.max_consecutive_losses = max(1, int(max_consecutive_losses))
        self.day = ""
        self.start_equity = 0.0
        self.consecutive_losses = 0

    def _roll_day(self, day: str, equity: float) -> None:
        if day != self.day:
            self.day = day
            self.start_equity = equity
            self.consecutive_losses = 0

    def can_open(self, *, day: str, equity: float) -> tuple[bool, str]:
        self._roll_day(day, equity)
        if self.start_equity > 0 and equity <= self.start_equity * (1.0 - self.daily_loss_pct):
            return False, "daily_loss_cap"
        if self.consecutive_losses >= self.max_consecutive_losses:
            return False, "consecutive_loss_limit"
        return True, "ok"

    def record_close(self, *, day: str, equity: float, pnl_usdt: float) -> None:
        self._roll_day(day, equity)
        if pnl_usdt < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0


__all__ = [
    "MicroEdge",
    "MicroLevels",
    "MicroRiskManager",
    "compute_micro_edge",
    "compute_micro_levels",
    "round_to_tick",
]
