"""Unconditional lifetime + net-PnL exit rule shared by the engine paths.

The receiver's 1s reaper is the authoritative closer; the engine's
``position_checker`` and ``live_position_guardian`` run the same pure rule as a
belt-and-suspenders layer. Keeping the math here makes the thresholds and exit
reasons identical everywhere.

Rule (strictly greater-than):

* ``lifetime > 60s`` **and** ``net_pnl_usdt > +0.50`` ->
  ``LIFETIME_60S_PROFIT_EXIT``
* ``lifetime > 300s`` (regardless of PnL) ->
  ``LIFETIME_300S_MAX_HOLD_EXIT``

Net PnL is gross unrealized PnL minus estimated round-trip taker fees and any
funding fee exposed on the position row. When the position row does not carry a
funding field the funding component is treated as zero rather than inventing a
rate.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping

FAST_PROFIT_LOCK_SECONDS = 60.0
HARD_MAX_HOLD_SECONDS = 300.0
PROFIT_LOCK_MIN_NET_PNL_USDT = 0.12
GIVEBACK_PEAK_USDT = 0.06
GIVEBACK_FLOOR_USDT = 0.02
TIME_STOP_SECONDS = 180.0
TIME_STOP_MIN_NET_PNL_USDT = 0.03
DEFAULT_TAKER_FEE_PCT = 0.055

REASON_FAST_PROFIT = "LIFETIME_60S_PROFIT_EXIT"
REASON_MAX_HOLD = "LIFETIME_300S_MAX_HOLD_EXIT"
REASON_OUT_OF_SCOPE = "NOT_SCALP_SCOPE"
REASON_GIVEBACK = "LIFETIME_GIVEBACK_GUARD"
REASON_TIME_STOP = "LIFETIME_180S_TIME_STOP"

# Only the short-lived scalp lanes take the lifetime exit. Multi-timeframe
# regime momentum keeps its own exchange-side TP/SL and must never be
# force-closed by this rule.
SCALP_STRATEGY_MARKERS = (
    "parallel_scalp",
    "scalp_momentum_burst",
    "micro_scalp",
    "position_checker",
    "strategy_b",
    "strategy_e",
    "scalp",
)
NON_SCALP_STRATEGY_MARKERS = (
    "mtf_regime_momentum",
    "regime_momentum_15m",
    "strategy_d",
)


def _num(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _parse_time(value: Any) -> float:
    """Return an epoch-seconds timestamp from a float/ISO8601 value."""
    if value is None or value == "":
        return 0.0
    raw = _num(value)
    if raw > 0:
        return raw / 1000.0 if raw > 100_000_000_000 else raw
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def position_opened_at(pos: Mapping[str, Any]) -> float:
    """Best-effort epoch-seconds entry time from the broker/receiver row."""
    for key in (
        "opened_at",
        "opened_at_utc",
        "entry_time",
        "entry_ts",
        "entry_time_ms",
        "opened_at_ms",
        "created_at",
        "timestamp",
    ):
        opened = _parse_time(pos.get(key))
        if opened > 0:
            return opened
    return 0.0


def position_lifetime_seconds(
    pos: Mapping[str, Any], *, now: float | None = None
) -> float | None:
    opened = position_opened_at(pos)
    if opened <= 0:
        return None
    current = float(now) if now is not None else datetime.now(timezone.utc).timestamp()
    return max(0.0, current - opened)


def position_net_pnl_usdt(
    pos: Mapping[str, Any], *, fee_pct: float = DEFAULT_TAKER_FEE_PCT
) -> float | None:
    """Net unrealized PnL in USDT after the estimated exit fee (and funding)."""
    qty = abs(_num(pos.get("qty") or pos.get("size") or pos.get("contracts")))
    if qty <= 0:
        return None
    entry = _num(pos.get("entry_price") or pos.get("entry"))
    mark = _num(
        pos.get("mark_price")
        or pos.get("last_price")
        or pos.get("current_price")
        or pos.get("price")
    )
    side = str(pos.get("side") or "").strip().upper()
    gross: float | None = None
    if entry > 0 and mark > 0:
        gross = (mark - entry) * qty if side in {"LONG", "BUY"} else (entry - mark) * qty
    else:
        raw = pos.get("unrealized_pnl")
        if raw is not None and raw != "":
            gross = _num(raw)
    if gross is None:
        return None
    exit_px = mark if mark > 0 else entry
    # Entry fee is already paid; the decision rule only needs the estimated
    # exit fee removed from the exchange-reported unrealized PnL.
    fees = max(0.0, _num(fee_pct)) / 100.0 * (exit_px * qty)
    funding = _num(
        pos.get("funding_fee")
        or pos.get("funding_fees")
        or pos.get("funding_paid")
        or pos.get("funding")
    )
    return gross - fees - funding


def position_strategy_text(pos: Mapping[str, Any]) -> str:
    parts = [
        pos.get("strategy"),
        pos.get("strategy_id"),
        pos.get("strategy_detail"),
        pos.get("source"),
        pos.get("source_detail"),
        pos.get("alert"),
    ]
    return " ".join(str(part or "") for part in parts).strip().lower()


def is_scalp_position(pos: Mapping[str, Any]) -> bool:
    text = position_strategy_text(pos)
    if not text:
        return False
    if any(marker in text for marker in NON_SCALP_STRATEGY_MARKERS):
        return False
    return any(marker in text for marker in SCALP_STRATEGY_MARKERS)


def evaluate_lifetime_exit(
    pos: Mapping[str, Any],
    *,
    now: float | None = None,
    fee_pct: float = DEFAULT_TAKER_FEE_PCT,
    profit_lock_seconds: float = FAST_PROFIT_LOCK_SECONDS,
    max_hold_seconds: float = HARD_MAX_HOLD_SECONDS,
    min_net_pnl_usdt: float = PROFIT_LOCK_MIN_NET_PNL_USDT,
    peak_net_pnl_usdt: float | None = None,
    scalp_only: bool = True,
) -> dict[str, Any]:
    """Return the exit decision for one scalp position row.

    Exact rule:
        t = lifetime seconds, npnl = unrealized PnL - estimated exit fee
        peak = highest npnl seen so far
        if   t > 60  and npnl >= 0.12: close (take profit)
        elif peak >= 0.06 and npnl <= 0.02: close (give-back guard)
        elif t >= 180 and npnl < 0.03: close (time stop)
        elif t >= 300: close (hard cap)
    """
    lifetime = position_lifetime_seconds(pos, now=now)
    net_pnl = position_net_pnl_usdt(pos, fee_pct=fee_pct)
    peak = peak_net_pnl_usdt
    if peak is None:
        peak = net_pnl
    if net_pnl is not None and (peak is None or net_pnl > peak):
        peak = net_pnl
    decision: dict[str, Any] = {
        "should_close": False,
        "reason": "",
        "lifetime_seconds": lifetime,
        "net_pnl_usdt": net_pnl,
        "peak_net_pnl_usdt": peak,
    }
    if scalp_only and not is_scalp_position(pos):
        decision["reason"] = REASON_OUT_OF_SCOPE
        return decision
    if lifetime is None:
        decision["reason"] = "LIFETIME_UNKNOWN"
        return decision
    if lifetime > profit_lock_seconds and net_pnl is not None and net_pnl >= min_net_pnl_usdt:
        decision.update(should_close=True, reason=REASON_FAST_PROFIT)
    elif peak is not None and peak >= GIVEBACK_PEAK_USDT and net_pnl is not None and net_pnl <= GIVEBACK_FLOOR_USDT:
        decision.update(should_close=True, reason=REASON_GIVEBACK)
    elif lifetime >= TIME_STOP_SECONDS and net_pnl is not None and net_pnl < TIME_STOP_MIN_NET_PNL_USDT:
        decision.update(should_close=True, reason=REASON_TIME_STOP)
    elif lifetime >= max_hold_seconds:
        decision.update(should_close=True, reason=REASON_MAX_HOLD)
    return decision
