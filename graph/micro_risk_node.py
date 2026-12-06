"""Daily loss and consecutive-loss risk gate for micro strategies."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
from typing import Any

from langgraph.types import Command

from config.settings import get_settings
from models.state import CoinMonitorState, update_bulk_state
from services.live_status_service import record_candidate

logger = logging.getLogger(__name__)


def _trade_db_paths() -> list[Path]:
    settings = get_settings()
    return [
        Path(str(getattr(settings, "trade_db_path", "") or "")),
        Path("data/trading.db"),
        Path("data/trade.db"),
        Path("/data/trade.db"),
    ]


def _recent_closed_trades(limit: int = 200) -> list[dict[str, Any]]:
    for path in _trade_db_paths():
        if not str(path) or not path.exists():
            continue
        try:
            conn = sqlite3.connect(str(path), timeout=2.0)
            conn.row_factory = sqlite3.Row
            try:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "trades" not in tables:
                    continue
                columns = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(trades)").fetchall()
                }
                pnl_col = "net_realized_pnl" if "net_realized_pnl" in columns else "net_pnl"
                time_col = next(
                    (c for c in ("time_ms", "timestamp_ms", "closed_at_ms", "close_time_ms") if c in columns),
                    None,
                )
                if pnl_col not in columns:
                    continue
                select_time = f", {time_col} AS time_ms" if time_col else ", 0 AS time_ms"
                rows = conn.execute(
                    f"SELECT symbol, side, {pnl_col} AS net_realized_pnl, exit_reason"
                    f"{select_time} FROM trades ORDER BY rowid DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("micro risk trade-db read failed for %s: %s", path, exc)
    return []


def _risk_snapshot() -> dict[str, Any]:
    settings = get_settings()
    trades = _recent_closed_trades()
    now = datetime.now(timezone.utc)
    day_start_ms = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
    day_pnl = 0.0
    consecutive_losses = 0
    for trade in trades:
        pnl = float(trade.get("net_realized_pnl") or 0.0)
        ts = int(trade.get("time_ms") or 0)
        if ts >= day_start_ms:
            day_pnl += pnl
        if consecutive_losses == 0 and pnl < 0:
            consecutive_losses += 1
        elif consecutive_losses > 0:
            if pnl < 0:
                consecutive_losses += 1
            else:
                consecutive_losses = 0
                break
    return {
        "day_pnl_usdt": day_pnl,
        "consecutive_losses": consecutive_losses,
        "daily_loss_pct": float(settings.micro_daily_loss_pct),
        "max_consecutive_losses": int(settings.micro_max_consecutive_losses),
    }


async def micro_risk_gate_node(state: CoinMonitorState) -> Command:
    settings = get_settings()
    snapshot = _risk_snapshot()
    equity = float(state.get("equity_usd") or 10000.0)
    daily_loss_limit = equity * float(snapshot["daily_loss_pct"])
    reason = ""
    if snapshot["day_pnl_usdt"] <= -daily_loss_limit:
        reason = "daily_loss_cap"
    elif snapshot["consecutive_losses"] >= int(snapshot["max_consecutive_losses"]):
        reason = "consecutive_loss_limit"

    decisions = dict(state.get("ai_decisions") or {})
    if reason:
        for symbol, decision in decisions.items():
            if decision is None or getattr(decision, "action", "") != "approve":
                continue
            decision.action = "reject"
            decision.reasoning = f"MICRO_RISK_GATE: {reason}"
            decision.risk_factors = list(getattr(decision, "risk_factors", []) or []) + [reason]
            signal = (state.get("breakout_signals") or {}).get(symbol)
            record_candidate(
                symbol=symbol,
                exchange=str(state.get("exchange") or ""),
                stage="execute",
                direction=str(getattr(signal, "direction", "") or ""),
                reason=f"micro_risk_gate: {reason}",
                action="reject",
            )

    return update_bulk_state(
        state,
        ai_decisions=decisions,
        micro_risk_snapshot=snapshot,
    )
