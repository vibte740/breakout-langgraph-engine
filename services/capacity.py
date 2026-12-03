"""Dynamic per-broker position capacity from free USDT headroom.

The old hard-coded 3-slot cap is replaced with a balance-derived capacity:
``max_slots = floor(available_usdt * MAX_TOTAL_MARGIN_PCT / min_margin)``.
The 15% remainder is the fee/funding safety buffer.
"""
from __future__ import annotations

from typing import Any, Mapping

GLOBAL_MAX_POSITIONS = 15
MAX_TOTAL_MARGIN_PCT = 0.85

# (min_margin_usdt, target_margin_usdt) per broker, 5x isolated.
BROKER_MARGIN_PROFILE: dict[str, tuple[float, float]] = {
    "binance": (5.00, 5.20),
    "bybit": (5.00, 5.20),
    "okx": (3.50, 4.00),
}


def broker_max_slots(
    broker: str,
    available_usdt: float,
    *,
    max_total_margin_pct: float = MAX_TOTAL_MARGIN_PCT,
) -> int:
    """Maximum concurrent slots a broker can fund at its minimum margin."""
    key = str(broker or "").strip().lower()
    minimum, _target = BROKER_MARGIN_PROFILE.get(key, (5.0, 5.2))
    try:
        available = float(available_usdt or 0.0)
    except (TypeError, ValueError):
        available = 0.0
    headroom = max(0.0, available * float(max_total_margin_pct))
    if headroom < minimum:
        return 0
    return min(GLOBAL_MAX_POSITIONS, int(headroom // minimum))


def _balance_available(balance: Any) -> float:
    if not isinstance(balance, Mapping):
        return 0.0
    for key in ("available", "free", "available_usdt"):
        try:
            value = float(balance.get(key) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    try:
        equity = float(balance.get("equity") or balance.get("total") or 0.0)
        used = float(balance.get("used_margin") or 0.0)
        return max(0.0, equity - used)
    except (TypeError, ValueError):
        return 0.0


def dynamic_capacity(
    balances: Mapping[str, Any] | None,
    open_counts: Mapping[str, int] | None = None,
    *,
    max_total_margin_pct: float = MAX_TOTAL_MARGIN_PCT,
) -> dict[str, dict[str, Any]]:
    """Return per-broker max/open/free slots derived from live free USDT."""
    balances = balances or {}
    open_counts = open_counts or {}
    out: dict[str, dict[str, Any]] = {}
    for broker in BROKER_MARGIN_PROFILE:
        available = _balance_available(balances.get(broker))
        maximum = broker_max_slots(
            broker, available, max_total_margin_pct=max_total_margin_pct
        )
        opened = max(0, int(open_counts.get(broker) or 0))
        out[broker] = {
            "available_usdt": round(available, 4),
            "max_slots": maximum,
            "open": opened,
            "free_slots": max(0, maximum - opened),
        }
    return out


def total_max_slots(capacity: Mapping[str, Mapping[str, Any]]) -> int:
    return min(
        GLOBAL_MAX_POSITIONS,
        sum(int(v.get("max_slots") or 0) for v in capacity.values()),
    )


__all__ = [
    "BROKER_MARGIN_PROFILE",
    "GLOBAL_MAX_POSITIONS",
    "MAX_TOTAL_MARGIN_PCT",
    "broker_max_slots",
    "dynamic_capacity",
    "total_max_slots",
]
