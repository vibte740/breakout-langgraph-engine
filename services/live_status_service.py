"""Plain-text live telemetry for the breakout engine.

The tracker records per-candidate gate outcomes from the LangGraph nodes and
the writer renders a human-readable snapshot on every scan tick.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DEFAULT_NAME = "live_bot_status.txt"
_records: dict[str, dict[str, Any]] = {}
_last_gatekeeper: dict[str, Any] = {}
_lock = threading.Lock()


def resolve_status_path() -> Path:
    """Resolve the live status file path (env override, container logs, local logs)."""
    env_path = os.getenv("LIVE_BOT_STATUS_PATH", "").strip()
    if env_path:
        return Path(env_path)
    container_logs = Path("/app/logs")
    if container_logs.exists() and os.access(container_logs, os.W_OK):
        return container_logs / _DEFAULT_NAME
    return Path("logs") / _DEFAULT_NAME


def reset_cycle() -> None:
    with _lock:
        _records.clear()


def record_candidate(
    *,
    symbol: str,
    exchange: str = "",
    stage: str,
    reason: str,
    direction: str = "",
    action: str = "",
    detail: str = "",
    confidence: float | None = None,
    strategy: str = "",
) -> None:
    # Keyed per (exchange, symbol, strategy) so every parallel node keeps its
    # OWN evaluation row — a later node must never overwrite another's verdict
    # (this is what hid STRATEGY_B from the Last-25 evaluations).
    key = f"{str(exchange).lower()}:{symbol}" + (f":{strategy}" if strategy else "")
    with _lock:
        row = dict(_records.get(key) or {})
        row.update(
            {
                "symbol": str(symbol),
                "exchange": str(exchange).lower(),
                "stage": str(stage),
                "reason": str(reason or ""),
                "direction": str(direction or row.get("direction") or "").lower(),
                "detail": str(detail or ""),
                "ts": time.time(),
            }
        )
        if action:
            row["action"] = str(action).lower()
        if confidence is not None:
            row["confidence"] = float(confidence)
        if strategy:
            row["strategy"] = str(strategy)
        _records[key] = row
        if len(_records) > 200:
            oldest = sorted(_records.items(), key=lambda kv: float(kv[1].get("ts") or 0.0))[: len(_records) - 200]
            for old_k, _ in oldest:
                _records.pop(old_k, None)


def record_gatekeeper(
    *,
    status: str,
    symbol: str = "",
    action: str = "",
    confidence: float | None = None,
    detail: str = "",
) -> None:
    with _lock:
        _last_gatekeeper.clear()
        _last_gatekeeper.update(
            {
                "status": str(status),
                "symbol": str(symbol),
                "action": str(action or "").lower(),
                "confidence": confidence,
                "detail": str(detail or ""),
                "ts": time.time(),
            }
        )


def gatekeeper_snapshot() -> dict[str, Any]:
    with _lock:
        return dict(_last_gatekeeper)


def candidate_snapshot(limit: int = 15, direction: str = "short") -> list[dict[str, Any]]:
    with _lock:
        rows = [dict(r) for r in _records.values()]
    wanted = str(direction or "").lower()
    if wanted:
        rows = [r for r in rows if str(r.get("direction") or "").lower() == wanted or not r.get("direction")]
    rows.sort(key=lambda r: float(r.get("ts") or 0.0), reverse=True)
    return rows[: max(1, int(limit))]


def _fmt_price(value: Any) -> str:
    try:
        px = float(value)
    except (TypeError, ValueError):
        return "-"
    if px <= 0:
        return "-"
    if px >= 1000:
        return f"{px:,.2f}"
    if px >= 1:
        return f"{px:.4f}"
    return f"{px:.8g}"


def _fmt_money(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "-"


def write_live_status(
    *,
    open_positions: list[dict[str, Any]] | None = None,
    balances: dict[str, dict[str, Any]] | None = None,
    counts: dict[str, dict[str, int]] | None = None,
    max_positions: int = 15,
    short_brokers: list[str] | None = None,
    engine_mode: str = "",
    deepseek_model: str = "deepseek-chat",
    note: str = "",
) -> Path:
    """Overwrite the human-readable live status file. Never raises to callers."""
    path = resolve_status_path()
    now = datetime.now(timezone.utc)
    positions = list(open_positions or [])
    balances = balances or {}
    counts = counts or {}
    short_brokers = list(short_brokers or [])
    gate = gatekeeper_snapshot()

    by_broker: dict[str, list[dict[str, Any]]] = {}
    for pos in positions:
        broker = str(pos.get("broker") or pos.get("exchange") or "unknown").lower()
        by_broker.setdefault(broker, []).append(pos)

    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"LIVE BOT STATUS | {now.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    lines.append("=" * 78)
    try:
        from services.strategy_policy import load_policy

        policy = load_policy()
    except Exception:
        policy = {}
    allowed_sides = [str(x).upper() for x in (policy.get("allowed_sides") or ["LONG", "SHORT"])]
    strategy_mode = str(policy.get("strategy_mode") or "TREND_PULLBACK_15M")
    sl_min = float(policy.get("sl_roi_min", 0.088) or 0.088) * 100.0
    sl_max = float(policy.get("sl_roi_max", 0.088) or 0.088) * 100.0
    tp1_roi = float(policy.get("tp1_roi", 0.08) or 0.08) * 100.0
    tp2_roi = float(policy.get("tp2_roi", 0.12) or 0.12) * 100.0
    tp1_close = float(policy.get("tp1_close_pct", 0.60) or 0.60) * 100.0
    tp2_close = float(policy.get("tp2_close_pct", 0.40) or 0.40) * 100.0
    max_margin = float(policy.get("max_margin_usdt", 6.0) or 6.0)
    cooldown_min = int(float(policy.get("post_close_symbol_cooldown_minutes", 30) or 30))
    lines.append("STRATEGY")
    lines.append(f"  Strategy        : mtf_regime_momentum_15m | mode={strategy_mode}")
    lines.append(f"  Side focus      : {' + '.join(allowed_sides)} (policy allowed_sides, 15m & 1h EMA/VWAP aligned)")
    lines.append("  Leverage        : 5x isolated")
    lines.append(
        f"  SL              : ATR-calibrated {sl_min:.1f}%-{sl_max:.1f}% ROI "
        f"(Hard SL Cap: {sl_max:.1f}% ROI MAX)"
    )
    lines.append(
        f"  TP1             : {tp1_roi:.1f}% ROI ({tp1_close:.0f}% close)"
    )
    lines.append(
        f"  TP2             : {tp2_roi:.1f}% ROI ({tp2_close:.0f}% runner)"
    )
    lines.append(
        f"  Margin          : max {max_margin:.2f} USDT per position; "
        f"{cooldown_min}m post-close symbol cooldown"
    )
    lines.append("  Max broker slots: dynamic per-broker 85% headroom; 15 global")
    if engine_mode:
        lines.append(f"  Engine mode     : {engine_mode}")
    lines.append("")
    lines.append("DEEPSEEK GATEKEEPER")
    lines.append(f"  Model           : {deepseek_model}")
    if gate:
        ts = datetime.fromtimestamp(float(gate.get("ts") or 0), tz=timezone.utc).strftime("%H:%M:%S")
        gs = str(gate.get("status") or "unknown").upper()
        bits = [f"last={gs} at {ts}Z"]
        if gate.get("symbol"):
            bits.append(f"symbol={gate['symbol']}")
        if gate.get("action"):
            bits.append(f"action={str(gate['action']).upper()}")
        if gate.get("confidence") is not None:
            bits.append(f"confidence={float(gate['confidence']):.2f}")
        if gate.get("detail"):
            bits.append(f"detail={gate['detail'][:160]}")
        lines.append("  Status          : " + " | ".join(bits))
    else:
        lines.append("  Status          : idle (no confirmed candidate this cycle)")
    lines.append("")
    lines.append(f"OPEN POSITIONS ({len(positions)}/{max_positions})")
    for broker in ("binance", "bybit", "okx"):
        bal = balances.get(broker) or {}
        c = counts.get(broker) or {}
        avail = _fmt_money(bal.get("available"))
        equity = _fmt_money(bal.get("equity"))
        used = _fmt_money(bal.get("used_margin"))
        mode = str(bal.get("mode") or "").upper()
        mode_tag = f" [{mode}]" if mode else ""
        demo_n = int(c.get("demo") or 0)
        live_n = int(c.get("live") or 0)
        total_n = int(c.get("total") or (demo_n + live_n))
        lines.append(
            f"  {broker.upper():7s}{mode_tag}: open={total_n} "
            f"(demo={demo_n}, live={live_n}) | available={avail} equity={equity} used_margin={used}"
        )
        rows = by_broker.get(broker, [])
        if not rows:
            lines.append("    (none)")
        for pos in rows[:10]:
            side = str(pos.get("side") or "").upper()
            sym = str(pos.get("symbol") or pos.get("perp_ticker") or "-")
            entry_raw = pos.get("entry") or pos.get("entry_price")
            entry = _fmt_price(entry_raw)
            sl = _fmt_price(pos.get("stop_loss") or pos.get("sl"))
            tp1 = _fmt_price(pos.get("tp1") or pos.get("take_profit"))
            tp2 = _fmt_price(pos.get("tp2"))
            pmode = str(pos.get("mode") or "").upper()
            ptag = f" [{pmode}]" if pmode else ""
            pnl = pos.get("unrealized_pnl")
            pnl_txt = f" pnl={_fmt_money(pnl)}" if pnl is not None else ""
            try:
                entry_f = float(entry_raw or 0.0)
                lev_f = float(pos.get("leverage") or 5.0)
                sl_roi = abs(entry_f - float(pos.get("stop_loss") or 0.0)) / entry_f * lev_f * 100.0
                tp1_roi = abs(float(pos.get("tp1") or pos.get("take_profit") or 0.0) - entry_f) / entry_f * lev_f * 100.0
                tp2_roi = abs(float(pos.get("tp2") or 0.0) - entry_f) / entry_f * lev_f * 100.0
            except (TypeError, ValueError, ZeroDivisionError):
                sl_roi = tp1_roi = tp2_roi = 0.0
            lines.append(
                f"    - {sym} {side} entry={entry} SL={sl}({sl_roi:.1f}% ROI) "
                f"TP1={tp1}({tp1_roi:.1f}% ROI) TP2={tp2}({tp2_roi:.1f}% ROI){ptag}{pnl_txt}"
            )
    lines.append("")
    lines.append("BROKER REPLENISHMENT")
    lines.append(
        "  Below 3-open minimum: "
        + (", ".join(b.upper() for b in short_brokers) if short_brokers else "none")
    )
    lines.append("")
    lines.append("TOP SCANNED SHORT CANDIDATES")
    candidates = candidate_snapshot(limit=15, direction="short")
    if not candidates:
        lines.append("  (no candidate records this cycle)")
    for idx, row in enumerate(candidates, 1):
        ex = str(row.get("exchange") or "-").upper()
        sym = str(row.get("symbol") or "-")
        stage = str(row.get("stage") or "-")
        reason = str(row.get("reason") or "-")
        action = str(row.get("action") or "").upper()
        conf = row.get("confidence")
        conf_txt = f" conf={float(conf):.2f}" if conf is not None else ""
        action_txt = f" action={action}" if action else ""
        lines.append(
            f"  {idx:2d}. {sym:16s} [{ex:7s}] stage={stage:10s}{action_txt}{conf_txt} "
            f"reason={reason}"
        )
    if note:
        lines.append("")
        lines.append(f"NOTE: {note}")
    lines.append("")
    lines.append("Generated automatically every engine tick. No mock orders are recorded here.")
    lines.append("")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        return path
    return path
