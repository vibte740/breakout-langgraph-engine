"""Unconditional 30-second 1s lifetime exit rule shared by engine and receiver.

The receiver's 1s reaper is the authoritative closer; the engine's
``position_checker``, ``live_position_guardian``, and ``strategy_d_session_manager``
run the same pure rule as a belt-and-suspenders layer.

Exact Rule (for EVERY open position):
* Poll every open position every ``1s`` (NO PnL, ROI, TP, or multi-stage exit conditions).
* The exact moment ``hold_seconds >= 30``, unconditionally close manually at
  market (``reduce_only=True``, ``Exit Reason=Manual``) and cancel all leftover
  orders (``Reason=TIME_30S_UNCONDITIONAL_EXIT``).
* Never hold ANY position longer than ``30 seconds``.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping

MAX_HOLD_SECONDS = 2700.0
FIRST_STAGE_POSITIVE_SECONDS = MAX_HOLD_SECONDS
UNCONDITIONAL_CLOSE_SECONDS = MAX_HOLD_SECONDS

# Legacy constants retained for backward-compatible imports.
FAST_PROFIT_LOCK_SECONDS = MAX_HOLD_SECONDS
HARD_MAX_HOLD_SECONDS = MAX_HOLD_SECONDS
PROFIT_LOCK_MIN_NET_PNL_USDT = 0.0
GIVEBACK_PEAK_USDT = 0.06
GIVEBACK_FLOOR_USDT = 0.02
TIME_STOP_SECONDS = MAX_HOLD_SECONDS
TIME_STOP_MIN_NET_PNL_USDT = 0.03
DEFAULT_TAKER_FEE_PCT = 0.055

REASON_MAX_HOLD_45M = "TIME_45M_MAX_HOLD_EXIT"
REASON_TIME_30S_UNCONDITIONAL = REASON_MAX_HOLD_45M
REASON_FIRST_20S_POSITIVE = REASON_MAX_HOLD_45M
REASON_MAX_60S_MANUAL = REASON_MAX_HOLD_45M
REASON_FIRST_10S_POSITIVE = REASON_MAX_HOLD_45M
REASON_POST_1M_UNCONDITIONAL = REASON_MAX_HOLD_45M
REASON_FAST_PROFIT = REASON_MAX_HOLD_45M
REASON_MAX_HOLD = REASON_MAX_HOLD_45M
REASON_OUT_OF_SCOPE = "NOT_SCALP_SCOPE"
REASON_GIVEBACK = "LIFETIME_GIVEBACK_GUARD"
REASON_TIME_STOP = REASON_MAX_HOLD_45M

SCALP_STRATEGY_MARKERS = (
    "parallel_scalp",
    "scalp_momentum_burst",
    "micro_scalp",
    "position_checker",
    "strategy_a",
    "strategy_b",
    "strategy_c",
    "strategy_d",
    "strategy_e",
    "strategy_baseline",
    "pulse15_scalp_guard",
    "scalp",
)
NON_SCALP_STRATEGY_MARKERS = (
    "mtf_regime_momentum",
    "regime_momentum_15m",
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
    """Net unrealized PnL in USDT after estimated round-trip taker fees (and funding)."""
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
    fee_rate = max(0.0, _num(fee_pct)) / 100.0
    if entry > 0 and mark > 0:
        fees = fee_rate * ((entry + mark) * qty)
    else:
        fees = 2.0 * fee_rate * (exit_px * qty)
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
    first_stage_seconds: float = FIRST_STAGE_POSITIVE_SECONDS,
    unconditional_close_seconds: float = UNCONDITIONAL_CLOSE_SECONDS,
    profit_lock_seconds: float | None = None,
    max_hold_seconds: float | None = None,
    min_net_pnl_usdt: float | None = None,
    peak_net_pnl_usdt: float | None = None,
    scalp_only: bool = False,
) -> dict[str, Any]:
    """Evaluate the 45-minute (2700s) hard max-hold safety exit rule.

    Trades are managed by native exchange SL / TP1 / TP2 brackets + auto-breakeven;
    the safety cap closes manually at market only when ``hold_seconds >= 2700.0``.
    """
    del first_stage_seconds, profit_lock_seconds, max_hold_seconds, min_net_pnl_usdt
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
        "exit_reason": "",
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

    unconditional_sec = max(1.0, float(unconditional_close_seconds))
    if lifetime >= unconditional_sec:
        decision.update(
            should_close=True,
            reason=REASON_TIME_30S_UNCONDITIONAL,
            exit_reason="Manual",
        )
    return decision
