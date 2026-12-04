"""Dynamic per-broker position capacity from free USDT headroom.

Calibrated for small live balances so 5-6 concurrent isolated positions fit:
``max_slots = floor(available_usdt * MAX_TOTAL_MARGIN_PCT / min_margin)``,
capped by a per-broker safety maximum. The 15% remainder is the fee/funding
buffer.
"""
from __future__ import annotations

from typing import Any, Mapping

GLOBAL_MAX_POSITIONS = 10
MAX_TOTAL_MARGIN_PCT = 0.85
MIN_OPEN_POSITIONS = 5
TARGET_MIN_OPEN_POSITIONS = 6

# (min_margin_usdt, target_margin_usdt) per broker, 5x isolated.
BROKER_MARGIN_PROFILE: dict[str, tuple[float, float]] = {
    "binance": (3.80, 4.20),
    "bybit": (3.50, 4.00),
    "okx": (3.50, 3.80),
}

# Hard per-broker safety ceilings (balance-derived capacity can only lower).
MAX_POSITIONS_PER_BROKER: dict[str, int] = {
    "binance": 4,
    "bybit": 4,
    "okx": 3,
}


def broker_max_slots(
    broker: str,
    available_usdt: float,
    *,
    max_total_margin_pct: float = MAX_TOTAL_MARGIN_PCT,
) -> int:
    """Maximum concurrent slots a broker can fund at its minimum margin."""
    key = str(broker or "").strip().lower()
    minimum, _target = BROKER_MARGIN_PROFILE.get(key, (3.50, 4.00))
    try:
        available = float(available_usdt or 0.0)
    except (TypeError, ValueError):
        available = 0.0
    headroom = max(0.0, available * float(max_total_margin_pct))
    if headroom < minimum:
        return 0
    slots = int(headroom // minimum)
    slots = min(
        slots,
        MAX_POSITIONS_PER_BROKER.get(key, 4),
        GLOBAL_MAX_POSITIONS,
    )
    return slots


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


def broker_target_total_slots(
    broker: str,
    available_usdt: float,
    open_count: int = 0,
    *,
    max_total_margin_pct: float = MAX_TOTAL_MARGIN_PCT,
) -> int:
    """Total concurrent slots a broker can hold = open_count + additional slots from free USDT.

    ``available_usdt`` already excludes margin locked by open positions, so adding
    ``open_count`` avoids double-subtracting active positions while still respecting
    ``MAX_POSITIONS_PER_BROKER`` and ``GLOBAL_MAX_POSITIONS``.
    """
    key = str(broker or "").strip().lower()
    opened = max(0, int(open_count or 0))
    additional = broker_max_slots(
        key, available_usdt, max_total_margin_pct=max_total_margin_pct
    )
    ceiling = min(MAX_POSITIONS_PER_BROKER.get(key, 4), GLOBAL_MAX_POSITIONS)
    return min(ceiling, opened + additional)


def dynamic_capacity(
    balances: Mapping[str, Any] | None,
    open_counts: Mapping[str, int] | None = None,
    *,
    max_total_margin_pct: float = MAX_TOTAL_MARGIN_PCT,
) -> dict[str, dict[str, Any]]:
    """Return per-broker max/open/free slots derived from live free USDT without double-subtracting."""
    balances = balances or {}
    open_counts = open_counts or {}
    out: dict[str, dict[str, Any]] = {}
    for broker in BROKER_MARGIN_PROFILE:
        available = _balance_available(balances.get(broker))
        opened = max(0, int(open_counts.get(broker) or 0))
        maximum = broker_target_total_slots(
            broker, available, open_count=opened, max_total_margin_pct=max_total_margin_pct
        )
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
    "MAX_POSITIONS_PER_BROKER",
    "MAX_TOTAL_MARGIN_PCT",
    "MIN_OPEN_POSITIONS",
    "TARGET_MIN_OPEN_POSITIONS",
    "broker_max_slots",
    "broker_target_total_slots",
    "dynamic_capacity",
    "total_max_slots",
]
