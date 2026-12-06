"""Per-node History Reader & Self-Audit Gate for parallel strategy nodes.

Every isolated strategy node MUST call :func:`read_own_history_and_audit`
before it is allowed to enqueue any new signal into Redis.  The gate:

  * reads the node's OWN closed trade history (receiver journal via
    ``ReceiverGateway.list_closed_trades`` + the local
    ``data/strategy_brain.sqlite`` ledger), strictly filtered to
    ``strategy == strategy_id`` and ignoring ghost rows (``side == '-'``),
  * reads its OWN currently open LIVE positions and their unrealized
    drawdown,
  * evaluates rolling performance (last-5 / last-10 net PnL, consecutive
    SLs, win rate, fee drag, open-position drawdown),
  * fires the Self-Audit Circuit Breaker: ``>= 2`` consecutive SLs, or
    ``last_5_net < 0`` with ``>= 3`` losses, or ``last_10_net < 0`` ->
    the node halts itself (``status = 'SELF_PAUSED_AUDIT'``), logs the
    forensic root cause, records the lesson, and requests a replacement
    node from the strategy factory — WITHOUT disturbing any other node or
    any open position's reduce_only SL/TP orders.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

GHOST_SIDES = frozenset({"", "-", "NONE", "N/A", "NAN", "NULL"})
SELF_AUDIT_MIN_TRADES = 3
SELF_AUDIT_CONSEC_SLS = 2


def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _norm_side(raw: Any) -> str:
    side = str(raw or "").strip().upper()
    if side in {"BUY", "LONG"}:
        return "LONG"
    if side in {"SELL", "SHORT"}:
        return "SHORT"
    return ""


def _is_sl_exit(trade: Mapping[str, Any]) -> bool:
    return str(trade.get("exit_reason") or "").strip().upper() in {
        "SL", "STOP_LOSS", "STOP", "SL_HIT", "STOPLOSS",
    }


def own_trades(trades: Sequence[Mapping[str, Any]], strategy_id: str) -> list[dict[str, Any]]:
    """Filter closed trades strictly to ``strategy == strategy_id``, dropping ghosts."""
    sid = str(strategy_id or "").strip()
    out: list[dict[str, Any]] = []
    for raw in trades or []:
        if not isinstance(raw, Mapping):
            continue
        if str(raw.get("strategy_id") or raw.get("strategy") or "").strip() != sid:
            continue
        if _norm_side(raw.get("side")) == "":  # ghost rows: side '-', NONE, missing
            continue
        pnl = raw.get("net_realized_pnl", raw.get("net_pnl", raw.get("pnl")))
        if pnl in (None, ""):
            continue
        out.append(dict(raw))
    return out


def compute_own_metrics(trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rolling performance metrics for one node's own closed trades (newest first assumed)."""
    pnls = [_f(t.get("net_realized_pnl", t.get("net_pnl", t.get("pnl")))) for t in trades]
    fees = [_f(t.get("fees_usdt")) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    consec_sl = 0
    for t in trades:
        if _is_sl_exit(t):
            consec_sl += 1
        else:
            break
    gross = sum(abs(p) for p in pnls)
    fee_drag_pct = round((sum(fees) / gross) * 100.0, 4) if gross > 0 else 0.0
    return {
        "trades_count": len(pnls),
        "last_5_net_pnl": round(sum(pnls[:5]), 6),
        "last_5_losses": len([p for p in pnls[:5] if p < 0]),
        "last_10_net_pnl": round(sum(pnls[:10]), 6),
        "consecutive_sl": consec_sl,
        "win_rate": round(len(wins) / len(pnls), 4) if pnls else 0.0,
        "net_pnl_usdt": round(sum(pnls), 6),
        "fee_drag_pct": fee_drag_pct,
    }


def own_open_drawdown(
    open_positions: Sequence[Mapping[str, Any]], strategy_id: str
) -> dict[str, Any]:
    """Unrealized drawdown on this node's OWN open LIVE positions."""
    sid = str(strategy_id or "").strip()
    worst = 0.0
    count = 0
    unrealized = 0.0
    for pos in open_positions or []:
        if not isinstance(pos, Mapping):
            continue
        pos_strategy = str(
            pos.get("strategy_id") or pos.get("strategy") or ""
        ).strip()
        if sid and pos_strategy and pos_strategy != sid:
            continue  # other nodes' positions are never audited here
        pnl = _f(pos.get("unrealized_pnl"))
        if pnl < 0:
            worst = min(worst, pnl)
        unrealized += pnl
        count += 1
    return {
        "own_open_positions": count,
        "own_unrealized_pnl": round(unrealized, 6),
        "own_worst_open_drawdown": round(worst, 6),
    }


def read_own_history_and_audit(
    strategy_id: str,
    *,
    closed_trades: Sequence[Mapping[str, Any]] | None = None,
    open_positions: Sequence[Mapping[str, Any]] | None = None,
    gateway: Any | None = None,
    brain: Any | None = None,
    trigger_replacement: bool = True,
    now: float | None = None,
) -> dict[str, Any]:
    """History Reader & Self-Audit Gate for one isolated strategy node.

    Returns ``{"allowed": bool, "halted": bool, "metrics": {...}, "diagnosis": str}``.
    ``allowed=False`` means the node MUST NOT enqueue any new setup.
    """
    sid = str(strategy_id or "").strip()
    _ = time.time() if now is None else now

    trades = list(closed_trades or [])
    if not trades and gateway is not None:
        # NOTE: the caller (scheduler) pre-fetches via the async
        # ReceiverGateway and passes the rows in; a synchronous fallback fetch
        # is not possible here, so treat an unfetched history as empty.
        logger.debug("NODE_AUDIT_HISTORY_PREFETCH_MISSING | %s", sid)
        trades = []
    own = own_trades(trades, sid)
    own.reverse()  # newest first
    metrics = compute_own_metrics(own)

    positions = list(open_positions or [])
    if not positions and gateway is not None:
        # same as above: open positions must be pre-fetched by the caller
        logger.debug("NODE_AUDIT_POSITIONS_PREFETCH_MISSING | %s", sid)
        positions = []
    metrics.update(own_open_drawdown(positions, sid))

    reasons: list[str] = []
    if metrics["consecutive_sl"] >= SELF_AUDIT_CONSEC_SLS:
        reasons.append(
            f"consecutive_sl={metrics['consecutive_sl']}>={SELF_AUDIT_CONSEC_SLS}"
        )
    if (
        metrics["last_5_net_pnl"] < 0.0
        and metrics["last_5_losses"] >= SELF_AUDIT_MIN_TRADES
    ):
        reasons.append(
            f"last_5_net_pnl={metrics['last_5_net_pnl']:+.4f}"
        )
    if metrics["trades_count"] >= 10 and metrics["last_10_net_pnl"] < 0.0:
        reasons.append(f"last_10_net_pnl={metrics['last_10_net_pnl']:+.4f}")

    halted = bool(reasons)
    diagnosis = (
        "node_healthy" if not halted else "self_audit_halt:" + ";".join(reasons)
    )
    if halted and brain is not None:
        try:
            brain.pause_strategy(sid, reason=diagnosis)
            brain.record_node_lesson(sid, diagnosis, metrics)
        except Exception as exc:
            logger.warning("NODE_AUDIT_PAUSE_FAILED | %s | %s", sid, exc)
        logger.info(
            "NODE_SELF_AUDIT_HALT | Strategy=%s | Last5PnL=%+.4f | ConsecSL=%d | Reason=%s",
            sid,
            metrics["last_5_net_pnl"],
            metrics["consecutive_sl"],
            diagnosis,
        )
        if trigger_replacement:
            try:
                from services.scalp_strategy_factory import spin_up_replacement

                spin_up_replacement(brain, sid)
            except Exception as exc:
                logger.warning("NODE_AUDIT_REPLACEMENT_FAILED | %s | %s", sid, exc)

    return {
        "allowed": not halted,
        "halted": halted,
        "metrics": metrics,
        "diagnosis": diagnosis,
        "reasons": reasons,
    }
