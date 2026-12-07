"""Real-time system telemetry for the Breakout LangGraph Engine.

Exposes a single :class:`TelemetryHub` that:

* builds a comprehensive snapshot from the engine's SQLite state, status files
  and in-memory candidate tracker,
* records a rolling rich activity feed, and
* fans snapshots out to aiohttp WebSocket / SSE subscribers every ~1.5s.

The HTTP routes are installed by ``services.internal_control_server`` so the
engine only needs the aiohttp server it already starts in ``monitor`` mode.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

UTC3 = timezone(timedelta(hours=3))
_SNAPSHOT_INTERVAL_SEC = 1.5
_MAX_EVENTS = 250


def _utc3(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), timezone.utc)
    return dt.astimezone(UTC3).isoformat(timespec="seconds")


def _data_dir() -> Path:
    raw = os.getenv("ENGINE_DATA_DIR", "").strip()
    if raw:
        return Path(raw)
    if Path("/app/data").exists():
        return Path("/app/data")
    return Path(__file__).resolve().parent.parent / "data"


def _logs_dir() -> Path:
    raw = os.getenv("ENGINE_LOG_DIR", "").strip()
    if raw:
        return Path(raw)
    if Path("/app/logs").exists():
        return Path("/app/logs")
    return Path(__file__).resolve().parent.parent / "logs"


def _read_rows(db_path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Read-only SQLite query that never blocks the engine loop for long."""
    if not db_path.is_file():
        return []
    try:
        conn = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, timeout=1.0, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()
    except Exception:
        return []


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _file_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (int(st.st_mtime), int(st.st_size))
    except Exception:
        return (0, 0)


def _num(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if v == v and abs(v) != float("inf") else default
    except (TypeError, ValueError):
        return default


def _slot_of(strategy_id: str) -> str | None:
    sid = str(strategy_id or "").lower()
    if sid in {"strategy_a", "micro_strategy_a", "a"}:
        return "A"
    if sid in {"strategy_b", "micro_strategy_b", "b"}:
        return "B"
    if sid in {"strategy_c", "micro_strategy_c", "c"}:
        return "C"
    if sid in {"strategy_d", "micro_strategy_d", "d"}:
        return "D"
    match = re.search(r"(?:^|[_\s])strategy_?([abcd])(?:$|[_\s])", sid)
    return match.group(1).upper() if match else None


def strategy_label(raw: Any) -> str:
    """Normalize any strategy id to its canonical scanner display label."""
    sid = str(raw or "").strip()
    low = sid.lower()
    if not low:
        return ""
    slot = _slot_of(low)
    if slot == "A":
        return "STRATEGY_A"
    if slot == "B":
        return "STRATEGY_B"
    if slot == "D":
        return "STRATEGY_D"
    if "pulse15" in low or low in {"legacy_strategy_b", "legacy strategy b"}:
        return "STRATEGY_B"
    if slot == "C" or "burst" in low or low.endswith("strategy_c"):
        return "STRATEGY_C / BURST"
    return sid.upper().replace(" ", "_")


def _norm_symbol(raw: Any) -> str:
    """Normalize any ticker notation to a dedupe key: ``UNI/USDT:USDT`` -> ``UNIUSDT``."""
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    if "/" in s:
        base, rest = s.split("/", 1)
        quote = rest.split(":", 1)[0].strip()
        return (base.strip() + quote.strip()).replace("-", "").replace("_", "")
    if s.endswith(":USDT"):
        s = s[: -len(":USDT")]
    s = s.replace("-SWAP", "").replace("_", "").replace("-", "").replace(":", "")
    return s


def _warm_atr_pair(atr_1m: Any, atr_5m: Any, atr_15m: Any) -> tuple[float, float]:
    """Never render a tracked coin as ``0.00% / 0.00%`` when any timeframe has data.

    ATR scales with the square root of time, so a real 5m/15m ATR warms the
    shorter display buckets while the dedicated 1m feed is still preloading.
    """
    a1, a5, a15 = _num(atr_1m), _num(atr_5m), _num(atr_15m)
    if a1 <= 0 and a5 > 0:
        a1 = a5 / 2.2360679775
    if a1 <= 0 and a15 > 0:
        a1 = a15 / 3.8729833462
    if a5 <= 0 and a1 > 0:
        a5 = a1 * 2.2360679775
    if a5 <= 0 and a15 > 0:
        a5 = a15 / 1.7320508076
    if a1 <= 0 and a5 > 0:
        a1 = a5 / 2.2360679775
    return a1, a5


def _fallback_scalp_score(atr_1m_pct: float, spread_pct: float, quote_volume: float) -> float:
    """Deterministic non-zero score when a legacy row has no persisted score."""
    if atr_1m_pct <= 0:
        return 0.0
    try:
        liquidity = min(1.0, max(0.0, math.log10(max(float(quote_volume or 1.0), 1.0)) / 10.0))
    except Exception:
        liquidity = 0.0
    spread_quality = max(0.0, min(1.0, 1.0 - float(spread_pct or 0.0) / 0.20))
    volatility = max(0.0, min(1.0, float(atr_1m_pct) / 0.60))
    return round(min(10.0, 1.0 + 2.5 * liquidity + 1.5 * spread_quality + 2.0 * volatility), 4)


def _merge_tracked_rows(prev: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """Merge duplicate symbol rows, keeping the richer/non-zero metrics."""
    if _num(item.get("scalp_score")) > _num(prev.get("scalp_score")):
        base, other = dict(item), prev
    else:
        base, other = dict(prev), item
    for field in (
        "price", "atr_1m_pct", "atr_5m_pct", "spread_pct", "scalp_score",
        "volume_24h_usd", "updated_at_utc3",
    ):
        if _num(base.get(field)) <= 0 and _num(other.get(field)) > 0:
            base[field] = other.get(field)
    if not str(base.get("strategy_id") or "").strip() and other.get("strategy_id"):
        base["strategy_id"] = other.get("strategy_id")
        base["strategy"] = other.get("strategy") or base.get("strategy")
        base["strategy_label"] = other.get("strategy_label") or base.get("strategy_label")
    base["scalp_score"] = max(_num(base.get("scalp_score")), _num(other.get("scalp_score")))
    return base



class TelemetryHub:
    """In-memory telemetry hub shared by all telemetry routes."""

    def __init__(self) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=_MAX_EVENTS)
        self._subscribers: set[Any] = set()
        self._seq = 0
        self._startup_wall = time.time()
        self._watch_sigs: dict[str, tuple[int, int]] = {}
        self._seen_guardian_actions: set[str] = set()
        self._seen_switch_ids: set[int] = set()
        self._last_tick_event = 0.0
        self._broadcaster_task: asyncio.Task[Any] | None = None

    # -- event feed ---------------------------------------------------------
    def publish(
        self,
        category: str,
        event_type: str,
        message: str,
        *,
        severity: str = "info",
        **fields: Any,
    ) -> dict[str, Any]:
        self._seq += 1
        event: dict[str, Any] = {
            "id": self._seq,
            "timestamp_utc3": _utc3(),
            "ts_ms": int(time.time() * 1000),
            "category": str(category or "SYSTEM").upper(),
            "event_type": str(event_type or "INFO").upper(),
            "severity": severity,
            "message": str(message or ""),
        }
        event.update(fields)
        self._events.append(event)
        return event

    def events(self, limit: int = 50, category: str = "") -> list[dict[str, Any]]:
        rows = list(self._events)
        if category and category.upper() != "ALL":
            rows = [e for e in rows if str(e.get("category", "")).upper() == category.upper()]
        return list(reversed(rows[-max(1, min(int(limit), _MAX_EVENTS)) :]))

    # -- snapshot -----------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        data_dir = _data_dir()
        logs_dir = _logs_dir()
        now = time.time()
        hb_file = data_dir / "engine_heartbeat.txt"
        hb_sig = _file_sig(hb_file)
        last_tick = hb_sig[0] if hb_sig[0] > 0 else 0
        since_tick = max(0.0, now - last_tick) if last_tick else None
        brain_db = data_dir / "strategy_brain.sqlite"
        scalp_db = data_dir / "scalping_system.sqlite"
        universe_db = data_dir / "canonical_strategy_universe.sqlite"

        # --- strategy brain / cascade ---------------------------------------
        control_rows = _read_rows(
            brain_db,
            "SELECT execution_mode, active_strategy_id, ab_ends_at_utc3, updated_at_utc3 "
            "FROM strategy_brain_control WHERE id=1",
        )
        control = control_rows[0] if control_rows else {}
        strategy_rows = _read_rows(
            brain_db,
            "SELECT strategy_id, display_name, status, trades_count, wins, losses, "
            "net_pnl_usdt, gross_pnl_usdt, fees_usdt FROM strategies",
        )
        slots: dict[str, dict[str, Any]] = {
            key: {
                "slot": key,
                "strategy_id": f"strategy_{key.lower()}",
                "display_name": "Not registered",
                "status": "MISSING",
                "active": False,
                "trades_count": 0,
                "wins": 0,
                "losses": 0,
                "net_pnl_usdt": 0.0,
            }
            for key in ("A", "B", "C", "D")
        }
        strategies: list[dict[str, Any]] = []
        for row in strategy_rows:
            item = {
                "strategy_id": row.get("strategy_id"),
                "display_name": row.get("display_name"),
                "status": row.get("status"),
                "trades_count": int(_num(row.get("trades_count"))),
                "wins": int(_num(row.get("wins"))),
                "losses": int(_num(row.get("losses"))),
                "net_pnl_usdt": round(_num(row.get("net_pnl_usdt")), 4),
                "gross_pnl_usdt": round(_num(row.get("gross_pnl_usdt")), 4),
                "fees_usdt": round(_num(row.get("fees_usdt")), 4),
            }
            strategies.append(item)
            key = _slot_of(str(row.get("strategy_id") or ""))
            if key:
                slots[key].update(item)
                slots[key]["slot"] = key

        active_id = str(control.get("active_strategy_id") or "")
        active_key = _slot_of(active_id)
        if active_key:
            slots[active_key]["active"] = True
            slots[active_key]["status"] = "ACTIVE"
        for key, slot in slots.items():
            if key != active_key and slot["status"] == "ACTIVE":
                slot["status"] = "STANDBY"
                slot["active"] = False

        switch_rows = _read_rows(
            brain_db,
            "SELECT from_strategy_id, to_strategy_id, reason, switched_at_utc3 "
            "FROM strategy_switch_audit ORDER BY id DESC LIMIT 1",
        )
        last_switch = switch_rows[0] if switch_rows else {}
        micro_rows = _read_rows(
            brain_db, "SELECT last_decision_json, last_reason FROM micro_switch_state WHERE id=1"
        )
        micro_decision: dict[str, Any] = {}
        if micro_rows:
            try:
                parsed = json.loads(micro_rows[0].get("last_decision_json") or "{}")
                if isinstance(parsed, dict):
                    micro_decision = parsed
            except Exception:
                pass
        empty_cycles = int(_num(micro_decision.get("empty_scan_cycles")))

        # --- tracked universe / scanner -------------------------------------
        scalp_rows = _read_rows(
            scalp_db,
            "SELECT exchange, symbol, base_asset, last_price, atr_1m_pct, atr_5m_pct, "
            "atr_15m_pct, spread_pct, volume_24h_usd, scalp_score, bias, active_strategy_id, updated_at_utc3 "
            "FROM scalp_universe_tickers ORDER BY scalp_score DESC LIMIT 2000",
        )
        canonical_rows = _read_rows(
            universe_db,
            "SELECT exchange, symbol, base_asset, matched_strategy, last_price, "
            "atr_pct_15m, atr_1m_pct, atr_5m_pct, spread_pct, score, quote_volume_24h, "
            "updated_at_utc3 "
            "FROM active_strategy_tickers ORDER BY score DESC LIMIT 2000",
        )
        if not canonical_rows:
            # Older DBs may not yet have the 1m/5m ATR columns; fall back to
            # the legacy projection so the panel still renders.
            canonical_rows = _read_rows(
                universe_db,
                "SELECT exchange, symbol, base_asset, matched_strategy, last_price, "
                "atr_pct_15m, spread_pct, score, updated_at_utc3 "
                "FROM active_strategy_tickers ORDER BY score DESC LIMIT 2000",
            )
        tracked: list[dict[str, Any]] = []
        for row in scalp_rows:
            atr_1m, atr_5m = _warm_atr_pair(
                row.get("atr_1m_pct"), row.get("atr_5m_pct"), row.get("atr_15m_pct")
            )
            score = _num(row.get("scalp_score"))
            if score <= 0:
                score = _fallback_scalp_score(
                    atr_1m, _num(row.get("spread_pct")), _num(row.get("volume_24h_usd"))
                )
            tracked.append(
                {
                    "symbol": str(row.get("symbol") or ""),
                    "exchange": str(row.get("exchange") or "").upper(),
                    "price": _num(row.get("last_price")),
                    "atr_1m_pct": round(atr_1m, 4),
                    "atr_5m_pct": round(atr_5m, 4),
                    "spread_pct": round(_num(row.get("spread_pct")), 5),
                    "scalp_score": round(score, 4),
                    "volume_24h_usd": _num(row.get("volume_24h_usd")),
                    "strategy": strategy_label(row.get("active_strategy_id")),
                    "strategy_id": str(row.get("active_strategy_id") or ""),
                    "bias": str(row.get("bias") or ""),
                    "updated_at_utc3": row.get("updated_at_utc3"),
                }
            )
        for row in canonical_rows:
            atr_15m = _num(row.get("atr_pct_15m")) * 100.0
            atr_1m, atr_5m = _warm_atr_pair(
                row.get("atr_1m_pct"), row.get("atr_5m_pct"), atr_15m
            )
            score = _num(row.get("score"))
            if score <= 0:
                score = _fallback_scalp_score(
                    atr_1m, _num(row.get("spread_pct")), _num(row.get("quote_volume_24h"))
                )
            tracked.append(
                {
                    "symbol": str(row.get("symbol") or ""),
                    "exchange": str(row.get("exchange") or "").upper(),
                    "price": _num(row.get("last_price")),
                    "atr_1m_pct": round(atr_1m, 4),
                    "atr_5m_pct": round(atr_5m, 4),
                    "spread_pct": round(_num(row.get("spread_pct")), 5),
                    "scalp_score": round(score, 4),
                    "volume_24h_usd": _num(row.get("quote_volume_24h")),
                    "strategy": strategy_label(row.get("matched_strategy")),
                    "strategy_id": str(row.get("matched_strategy") or ""),
                    "bias": "",
                    "updated_at_utc3": row.get("updated_at_utc3"),
                }
            )

        # Deduplicate by normalized symbol (``UNI/USDT:USDT`` == ``UNIUSDT``):
        # merge the richer row so a zero-ATR mirror can never overwrite a
        # canonical row (or vice versa) and hide live metrics.
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        exclusive_d = is_strategy_d_exclusive_enabled()
        by_sym: dict[str, dict[str, Any]] = {}
        for item in tracked:
            if exclusive_d:
                item["strategy_id"] = "strategy_d"
                item["strategy"] = "STRATEGY_D"
                item["strategy_label"] = "STRATEGY_D"
            key = _norm_symbol(item["symbol"])
            if not key:
                continue
            prev = by_sym.get(key)
            by_sym[key] = item if prev is None else _merge_tracked_rows(prev, item)
        tracked = sorted(by_sym.values(), key=lambda r: r["scalp_score"], reverse=True)[:500]

        scan_runs = _read_rows(
            universe_db,
            "SELECT run_id, tickers_ingested, tickers_qualified, strategy_a_count, "
            "strategy_b_count, status, completed_at_utc3 FROM universe_scan_runs "
            "ORDER BY completed_at_utc3 DESC LIMIT 5",
        )
        total_subscribed = int(_num(scan_runs[0].get("tickers_ingested"))) if scan_runs else len(tracked)

        # Live tick count: prefer the real micro-feed trade/book message counter
        # (aggregators stream ~10x/s when ticks are flowing); fall back to the
        # opportunity-hunter heartbeat regime counts when the hunter owns the loop.
        live_tick_count = 0
        try:
            from services.micro_timeframe_feed import live_tick_count as _micro_ticks

            live_tick_count = int(_micro_ticks())
        except Exception:
            live_tick_count = 0
        if live_tick_count <= 0:
            hunter_state = logs_dir / "opportunity_hunter_state.json"
            hunter_text = ""
            try:
                hunter_text = hunter_state.read_text(encoding="utf-8").strip()
            except Exception:
                pass
            regime_match = re.search(r"RegimeCounts=\(([^)]*)\)", hunter_text)
            if regime_match:
                live_tick_count = sum(
                    int(_num(v)) for v in re.findall(r":(\d+)", regime_match.group(1))
                )

        # --- last 25 scan evaluations --------------------------------------
        evaluations: list[dict[str, Any]] = []
        try:
            from services.live_status_service import candidate_snapshot

            candidates = candidate_snapshot(limit=40, direction="")
        except Exception:
            candidates = []
        for row in candidates:
            action = str(row.get("action") or "").lower()
            reason = str(row.get("reason") or "")
            stage = str(row.get("stage") or "")
            rejected = any(
                token in action or token in reason.lower()
                for token in ("reject", "skip", "block", "deny", "duplicate")
            )
            approved = any(token in action for token in ("execute", "open", "approved", "dispatch"))
            verdict = "REJECTED" if rejected else ("APPROVED" if approved else "EVALUATED")
            _eval_sid = str(row.get("strategy") or active_id or "")
            try:
                from services.strategy_labels import strategy_display_label

                _eval_label = strategy_display_label(_eval_sid)
            except Exception:
                _eval_label = _eval_sid.upper()
            evaluations.append(
                {
                    "symbol": str(row.get("symbol") or ""),
                    "exchange": str(row.get("exchange") or "").upper(),
                    "strategy": _eval_sid,
                    "strategy_label": _eval_label,
                    "signal_side": str(row.get("direction") or "").upper() or None,
                    "verdict": verdict,
                    "exact_reason": reason or str(row.get("detail") or stage or ""),
                    "stage": stage,
                    "timestamp_utc3": _utc3(_num(row.get("ts"))) if row.get("ts") else None,
                }
            )
            if len(evaluations) >= 25:
                break

        if len(evaluations) < 25 and exclusive_d:
            sig_rows = _read_rows(
                scalp_db,
                "SELECT symbol, broker, direction, signal_status, signal_score, "
                "rejection_reason, rsi7, rvol20, adx7, created_at_utc3 "
                "FROM strategy_d_signals ORDER BY id DESC LIMIT 25",
            )
            seen_eval_syms = {_norm_symbol(e.get("symbol")) for e in evaluations}
            for srow in sig_rows:
                sym = str(srow.get("symbol") or "")
                nsym = _norm_symbol(sym)
                if not nsym or nsym in seen_eval_syms:
                    continue
                seen_eval_syms.add(nsym)
                st = str(srow.get("signal_status") or "").upper()
                verdict = "APPROVED" if st in {"LONG", "SHORT", "STRONG_LONG", "STRONG_SHORT"} else "REJECTED"
                reason = str(srow.get("rejection_reason") or "").strip() or (
                    f"score={_num(srow.get('signal_score')):.1f} rsi7={_num(srow.get('rsi7')):.1f} "
                    f"rvol={_num(srow.get('rvol20')):.2f} adx7={_num(srow.get('adx7')):.1f}"
                )
                evaluations.append(
                    {
                        "symbol": sym,
                        "exchange": str(srow.get("broker") or "").upper() or "ALL",
                        "strategy": "strategy_d",
                        "strategy_label": "STRATEGY_D",
                        "signal_side": str(srow.get("direction") or "").upper() or None,
                        "verdict": verdict,
                        "exact_reason": reason,
                        "stage": "strategy_d_1m",
                        "timestamp_utc3": srow.get("created_at_utc3"),
                    }
                )
                if len(evaluations) >= 25:
                    break

        # Enrich tracked coins with the strategy that evaluated them most
        # recently (falls back to the row's own strategy tag).  A coin with no
        # evaluation yet renders as UNSCANNED rather than a misleading label.
        try:
            from services.strategy_labels import strategy_display_label as _label

            _latest_by_sym: dict[str, str] = {}
            for _ev in evaluations:
                _k = _norm_symbol(str(_ev.get("symbol") or ""))
                if _k and _k not in _latest_by_sym:
                    _latest_by_sym[_k] = str(_ev.get("strategy") or "")
            for _item in tracked:
                _k = _norm_symbol(str(_item.get("symbol") or ""))
                _sid = _latest_by_sym.get(_k) or str(_item.get("strategy") or "")
                _item["strategy_id"] = _sid
                _item["strategy_label"] = _label(_sid) if _sid else "UNSCANNED"
                _item["strategy"] = _item["strategy_label"]
        except Exception:
            pass

        # --- guardian / positions ------------------------------------------
        guardian = _read_json(data_dir / "live_guardian_state.json")
        guardian_positions = guardian.get("positions") or {}
        positions: list[dict[str, Any]] = []
        for key, gp in guardian_positions.items():
            if not isinstance(gp, dict):
                continue
            parts = str(key).split(":")
            broker = parts[0].upper() if parts else ""
            symbol = parts[1] if len(parts) > 1 else ""
            side = parts[2].upper() if len(parts) > 2 else ""
            positions.append(
                {
                    "broker": broker,
                    "symbol": symbol,
                    "side": side,
                    "status": gp.get("status"),
                    "badge": gp.get("badge"),
                    "last_action": gp.get("last_action"),
                    "last_reason": gp.get("last_reason"),
                    "peak_roi_pct": round(_num(gp.get("peak_roi_pct")), 4),
                    "entry": None,
                    "mark": None,
                    "unrealized_pnl": None,
                    "roi_pct": None,
                    "held_minutes": None,
                    "remaining_before_1h_cap": None,
                    "sl": None,
                    "tp": None,
                }
            )

        # Merge active Strategy D Per-Position Session State Manager rows
        sd_sessions: list[dict[str, Any]] = []
        try:
            from services.strategy_d_session_manager import get_strategy_d_session_manager

            sd_sessions = get_strategy_d_session_manager().list_active_sessions()
        except Exception:
            sd_sessions = []
        if not sd_sessions:
            sd_db = data_dir / "strategy_d_sessions.sqlite"
            if sd_db.exists():
                sd_sessions = _read_rows(
                    sd_db,
                    "SELECT * FROM strategy_d_sessions WHERE status != 'CLOSED' ORDER BY opened_at DESC",
                )

        pos_by_key = {
            (str(p.get("broker") or "").upper(), str(p.get("symbol") or "").upper(), str(p.get("side") or "").upper()): p
            for p in positions
        }
        for sess in sd_sessions:
            b = str(sess.get("broker") or "").upper()
            sym = str(sess.get("symbol") or "").upper()
            side = str(sess.get("side") or "").upper()
            sd_entry = {
                "session_id": sess.get("session_id"),
                "broker": b,
                "symbol": sym,
                "side": side,
                "strategy": "STRATEGY_D",
                "strategy_id": "strategy_d",
                "strategy_label": "STRATEGY_D",
                "status": sess.get("status") or "ARMED_OPEN",
                "hold_seconds": round(_num(sess.get("hold_seconds")), 1),
                "hold_s": round(_num(sess.get("hold_seconds")), 1),
                "entry": _num(sess.get("entry_price")),
                "mark": _num(sess.get("current_price")),
                "unrealized_pnl": round(_num(sess.get("net_pnl_usdt")), 4),
                "gross_pnl_usdt": round(_num(sess.get("gross_pnl_usdt")), 4),
                "fees_usdt": round(_num(sess.get("fees_usdt")), 4),
                "net_pnl_usdt": round(_num(sess.get("net_pnl_usdt")), 4),
                "net_pnl_pct": round(_num(sess.get("net_pnl_pct")), 4),
                "npnl_pct": round(_num(sess.get("net_pnl_pct")), 4),
                "peak_net_pnl_pct": round(_num(sess.get("peak_net_pnl_pct")), 4),
                "peak_npnl_pct": round(_num(sess.get("peak_net_pnl_pct")), 4),
                "trough_net_pnl_pct": round(_num(sess.get("trough_net_pnl_pct")), 4),
                "trail_floor_pct": round(_num(sess.get("trail_floor_pct")), 4),
                "maker_since": _num(sess.get("maker_since")),
                "backstop_price": _num(sess.get("backstop_price")),
                "sl": _num(sess.get("backstop_price")),
                "tp": None,
                "exchange_backstop_order_id": sess.get("exchange_backstop_order_id") or "",
                "maker_exit_order_id": sess.get("maker_exit_order_id") or "",
            }
            existing_pos = pos_by_key.get((b, sym, side))
            if existing_pos is not None:
                existing_pos.update(sd_entry)
            else:
                positions.append(sd_entry)
                pos_by_key[(b, sym, side)] = sd_entry

        stale = bool(since_tick is not None and since_tick > 15)
        if positions:
            loop_status = "MANAGING_POSITIONS"
        elif stale:
            loop_status = "IDLE"
        else:
            loop_status = "SCANNING"

        try:
            from config.settings import get_settings

            execution_mode = "DEMO" if get_settings().dry_run else "LIVE"
        except Exception:
            execution_mode = str(os.getenv("ENGINE_MODE", "LIVE")).upper()

        active_parallel = [
            item["strategy_id"]
            for item in strategies
            if str(item.get("strategy_id") or "").startswith("scalp_")
            and str(item.get("status") or "").upper() == "ACTIVE"
        ]

        # --- ready-order queue producer / checker consumer -----------------
        order_list_state = _read_json(data_dir / "order_list_state.json")
        checker_state = _read_json(data_dir / "position_checker_state.json")
        if live_tick_count <= 0:
            live_tick_count = int(_num(checker_state.get("tick")))
        try:
            from services.in_memory_queue import get_in_memory_execution_queue

            mem_q = get_in_memory_execution_queue().status()
        except Exception:
            mem_q = {"queue_mode": "in-memory", "status": "in-memory", "connected": True, "depth": 0, "in_flight": 0}
        order_queue = {
            "queue_mode": "in-memory",
            "queue_key": "inmemory:execution_queue",
            "status": mem_q.get("status", "in-memory"),
            "updated_at_utc": order_list_state.get("updated_at_utc"),
            "llm_status": order_list_state.get("llm_status", ""),
            "depth": int(mem_q.get("depth") or order_list_state.get("depth") or 0),
            "queued": int(mem_q.get("enqueued_total") or order_list_state.get("queued") or 0),
            "in_flight": int(mem_q.get("in_flight") or 0),
            "orders": list(order_list_state.get("orders") or [])[:10],
        }
        checker_block = {
            "status": checker_state.get("status", "IDLE"),
            "action": checker_state.get("action", "NONE"),
            "updated_at_utc": checker_state.get("updated_at_utc"),
            "open_count": int(_num(checker_state.get("open_count"))),
            "closed_60s": int(_num(checker_state.get("closed_60s"))),
            "llm_recovery": checker_state.get("llm_recovery", ""),
            "llm_reason": checker_state.get("llm_reason", ""),
            "a2a_escalated": bool(checker_state.get("a2a_escalated")),
            "rejections": list(checker_state.get("rejections") or [])[-8:],
        }
        return {
            "generated_at_utc3": _utc3(),
            "engine_alive": True,
            "uptime_seconds": int(max(0.0, now - self._startup_wall)),
            "last_tick_utc3": _utc3(last_tick) if last_tick else None,
            "seconds_since_last_tick": int(since_tick) if since_tick is not None else None,
            "stale": stale,
            "execution_mode": execution_mode,
            "loop_status": loop_status,
            "strategy": {
                "active_strategy_id": active_id,
                "active_slot": active_key,
                "execution_mode": control.get("execution_mode", "SINGLE_ACTIVE"),
                "slots": slots,
                "strategies": strategies,
                "empty_scan_cycles": empty_cycles,
                "active_parallel_count": len(active_parallel),
                "active_parallel_ids": active_parallel,
                "last_switch": {
                    "from": last_switch.get("from_strategy_id"),
                    "to": last_switch.get("to_strategy_id"),
                    "reason": last_switch.get("reason"),
                    "timestamp_utc3": last_switch.get("switched_at_utc3"),
                },
                "last_decision": micro_decision,
            },
            "universe": {
                "total_subscribed_symbols": total_subscribed,
                "live_tick_count": live_tick_count,
                "syms_active_count": len(tracked),
                "top_tracked": tracked,
                "scan_runs": scan_runs,
            },
            "scans": evaluations,
            "positions": positions,
            "strategy_d_sessions": sd_sessions,
            "order_list": order_queue,
            "position_checker": checker_block,
            "guardian": {
                "updated_at": guardian.get("updated_at"),
                "tick_seconds": guardian.get("tick_seconds"),
                "anti_hunt_sl": guardian.get("anti_hunt_sl"),
                "recent_actions": guardian.get("recent_actions") or [],
                "errors": guardian.get("errors") or [],
                "positions_count": len(guardian_positions),
            },
            "activity": self.events(limit=50),
        }

    # -- file watchers -> rich events --------------------------------------
    def _detect_file_events(self) -> None:
        data_dir = _data_dir()
        logs_dir = _logs_dir()
        watched = {
            "guardian": data_dir / "live_guardian_state.json",
            "demo_lab": data_dir / "demo_training_lab_state.json",
            "opportunity": logs_dir / "opportunity_hunter_state.json",
            "status": logs_dir / "live_bot_status.txt",
            "brain": data_dir / "strategy_brain.sqlite",
        }
        for name, path in watched.items():
            sig = _file_sig(path)
            if self._watch_sigs.get(name) == sig:
                continue
            first = name not in self._watch_sigs
            self._watch_sigs[name] = sig
            if first:
                continue
            if name == "guardian":
                state = _read_json(path)
                for action in state.get("recent_actions") or []:
                    if not isinstance(action, dict):
                        continue
                    key = json.dumps(action, sort_keys=True, default=str)
                    if key in self._seen_guardian_actions:
                        continue
                    self._seen_guardian_actions.add(key)
                    self.publish(
                        "GUARDIAN",
                        action.get("action") or "GUARDIAN_ACTION",
                        f"{str(action.get('broker') or '').upper()} {action.get('symbol') or ''}: "
                        f"{action.get('action') or 'guardian action'} — {action.get('reason') or ''}",
                        broker=action.get("broker"),
                        symbol=action.get("symbol"),
                        roi_pct=action.get("roi_pct"),
                        details=action,
                    )
            elif name == "demo_lab":
                state = _read_json(path)
                for row in state.get("dispatch_rejected") or []:
                    if not isinstance(row, dict):
                        continue
                    self.publish(
                        "SCANNER",
                        "SETUP_REJECTED",
                        f"{str(row.get('symbol') or '')} rejected on "
                        f"{str(row.get('broker') or '').upper()}: {row.get('error') or 'unknown filter'}",
                        symbol=row.get("symbol"),
                        broker=row.get("broker"),
                        exact_reason=str(row.get("error") or ""),
                    )
                for row in state.get("opened") or []:
                    if isinstance(row, dict):
                        self.publish(
                            "TRADES",
                            "ENTRY",
                            f"Entry opened: {row.get('symbol')} {row.get('side')} on "
                            f"{str(row.get('broker') or '').upper()}",
                            symbol=row.get("symbol"),
                            side=row.get("side"),
                            broker=row.get("broker"),
                        )
            elif name == "opportunity":
                text = ""
                try:
                    text = path.read_text(encoding="utf-8").strip()
                except Exception:
                    pass
                now = time.time()
                if now - self._last_tick_event > 5.0:
                    self._last_tick_event = now
                    self.publish(
                        "SCANNER",
                        "SCAN_TICK",
                        text.split("|", 1)[1].strip() if "|" in text else text or "scan tick",
                    )
            elif name == "status":
                text = ""
                try:
                    text = path.read_text(encoding="utf-8")
                except Exception:
                    pass
                for line in text.splitlines():
                    if "stage=" in line and ("SKIP" in line or "EXECUTE" in line):
                        self.publish(
                            "SCANNER",
                            "SCAN_DISCOVERY",
                            line.strip(" \t:.-"),
                        )
            elif name == "brain":
                rows = _read_rows(
                    path,
                    "SELECT id, from_strategy_id, to_strategy_id, reason, switched_at_utc3 "
                    "FROM strategy_switch_audit ORDER BY id DESC LIMIT 5",
                )
                for row in rows:
                    rid = int(_num(row.get("id")))
                    if rid in self._seen_switch_ids:
                        continue
                    self._seen_switch_ids.add(rid)
                    self.publish(
                        "STRATEGY",
                        "STRATEGY_SWITCH",
                        f"Strategy switched {row.get('from_strategy_id')} → "
                        f"{row.get('to_strategy_id')}: {row.get('reason')}",
                        from_strategy=row.get("from_strategy_id"),
                        to_strategy=row.get("to_strategy_id"),
                        reason=row.get("reason"),
                        at=row.get("switched_at_utc3"),
                        severity="warn",
                    )

    # -- fan-out ------------------------------------------------------------
    async def broadcast_loop(self) -> None:
        while True:
            try:
                self._detect_file_events()
                if self._subscribers:
                    payload = json.dumps(
                        {"type": "snapshot", "timestamp_utc3": _utc3(), "data": self.snapshot()},
                        default=str,
                    )
                    for ws in list(self._subscribers):
                        try:
                            if not ws.closed:
                                await ws.send_str(payload)
                        except Exception:
                            self._subscribers.discard(ws)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                self.publish("SYSTEM", "TELEMETRY_ERROR", f"telemetry broadcast error: {exc}", severity="error")
            await asyncio.sleep(_SNAPSHOT_INTERVAL_SEC)

    def add_subscriber(self, ws: Any) -> None:
        self._subscribers.add(ws)

    def remove_subscriber(self, ws: Any) -> None:
        self._subscribers.discard(ws)

    def start(self) -> None:
        if self._broadcaster_task is None or self._broadcaster_task.done():
            self._broadcaster_task = asyncio.create_task(self.broadcast_loop(), name="telemetry-broadcaster")

    async def stop(self) -> None:
        if self._broadcaster_task is not None:
            self._broadcaster_task.cancel()
            try:
                await self._broadcaster_task
            except (asyncio.CancelledError, Exception):
                pass
            self._broadcaster_task = None


_HUB: TelemetryHub | None = None


def get_telemetry_hub() -> TelemetryHub:
    global _HUB
    if _HUB is None:
        _HUB = TelemetryHub()
    return _HUB
