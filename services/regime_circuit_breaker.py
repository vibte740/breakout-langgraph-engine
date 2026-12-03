"""Persistent same-side stop-loss circuit breaker.

The 2026-12-03 live session lost three consecutive SHORT positions after the
market flipped bullish.  This store detects **two same-direction SL hits inside
a two-hour window** and then:

* blocks that direction for two hours, and
* requires a fresh 15m BOS/CHOCH confirmation before any opposite-direction
  entry is allowed.

Rows live in SQLite on the shared data volume so a container restart cannot
forget the lockout.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_WINDOW_SECONDS = 2 * 3600
DEFAULT_BLOCK_SECONDS = 2 * 3600
DEFAULT_SAME_SIDE_HITS = 2


def _normalize_direction(value: Any) -> str:
    raw = str(value or "").strip().upper()
    if raw in {"LONG", "BUY", "BULLISH"}:
        return "LONG"
    if raw in {"SHORT", "SELL", "BEARISH"}:
        return "SHORT"
    return ""


def resolve_circuit_breaker_db(settings: Any) -> str:
    explicit = str(getattr(settings, "circuit_breaker_db", "") or "").strip()
    if explicit:
        return explicit
    checkpoint = str(getattr(settings, "checkpoint_db", "") or "").strip()
    if checkpoint:
        try:
            return str(Path(checkpoint).parent / "regime_circuit_breaker.sqlite")
        except OSError:
            pass
    return ":memory:"


class RegimeCircuitBreaker:
    """Two-strike same-side SL block with opposite-direction confirmation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        block_seconds: float = DEFAULT_BLOCK_SECONDS,
        same_side_hits: int = DEFAULT_SAME_SIDE_HITS,
    ) -> None:
        self.db_path = str(db_path) if db_path else ":memory:"
        self.window_seconds = float(window_seconds)
        self.block_seconds = float(block_seconds)
        self.same_side_hits = max(1, int(same_side_hits))
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        if self.db_path != ":memory:":
            try:
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.db_path = ":memory:"
        try:
            conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.DatabaseError:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sl_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    direction TEXT NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS breaker_state (
                    blocked_direction TEXT PRIMARY KEY,
                    blocked_until REAL NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()
            self._conn = conn
        except sqlite3.DatabaseError:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sl_events "
                "(id INTEGER PRIMARY KEY AUTOINCREMENT, direction TEXT NOT NULL, ts REAL NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS breaker_state "
                "(blocked_direction TEXT PRIMARY KEY, blocked_until REAL NOT NULL, "
                "reason TEXT NOT NULL DEFAULT '', updated_at REAL NOT NULL)"
            )
            conn.commit()
            self._conn = conn

    # ------------------------------------------------------------------
    # Event ingestion
    # ------------------------------------------------------------------
    def record_sl(
        self,
        direction: str,
        *,
        now: float | None = None,
        reason: str = "stop_loss",
    ) -> dict[str, Any]:
        """Record one SL hit and arm the block on the second same-side hit."""
        side = _normalize_direction(direction)
        if not side or self._conn is None:
            return {"blocked": False, "reason": "invalid_direction"}
        now_ts = float(now if now is not None else time.time())
        with self._lock:
            self._conn.execute(
                "INSERT INTO sl_events (direction, ts) VALUES (?, ?)", (side, now_ts)
            )
            self._conn.execute(
                "DELETE FROM sl_events WHERE ts < ?", (now_ts - self.window_seconds * 4,)
            )
            rows = self._conn.execute(
                "SELECT ts FROM sl_events WHERE direction = ? AND ts >= ? ORDER BY ts",
                (side, now_ts - self.window_seconds),
            ).fetchall()
            blocked = False
            if len(rows) >= self.same_side_hits:
                expires = now_ts + self.block_seconds
                self._conn.execute(
                    """
                    INSERT INTO breaker_state
                    (blocked_direction, blocked_until, reason, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(blocked_direction) DO UPDATE SET
                        blocked_until = excluded.blocked_until,
                        reason = excluded.reason,
                        updated_at = excluded.updated_at
                    """,
                    (
                        side,
                        expires,
                        f"{len(rows)} same-side SL hits within "
                        f"{self.window_seconds / 3600:.0f}h",
                        now_ts,
                    ),
                )
                blocked = True
            self._conn.commit()
        return {
            "blocked": blocked,
            "direction": side,
            "hits": len(rows),
            "blocked_until": now_ts + self.block_seconds if blocked else 0.0,
            "reason": reason,
        }

    # ------------------------------------------------------------------
    # Query / gate
    # ------------------------------------------------------------------
    def status(self, *, now: float | None = None) -> dict[str, Any]:
        now_ts = float(now if now is not None else time.time())
        if self._conn is None:
            return {"blocked_direction": "", "blocked_until": 0.0, "active": False}
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM breaker_state WHERE blocked_until > ? "
                "ORDER BY blocked_until DESC LIMIT 1",
                (now_ts,),
            ).fetchone()
        if row is None:
            return {"blocked_direction": "", "blocked_until": 0.0, "active": False}
        return {
            "blocked_direction": str(row["blocked_direction"]),
            "blocked_until": float(row["blocked_until"]),
            "reason": str(row["reason"]),
            "active": True,
            "remaining_seconds": max(0.0, float(row["blocked_until"]) - now_ts),
        }

    def check(
        self,
        direction: str,
        *,
        bos_15m: str = "none",
        choch_15m: str = "none",
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for a proposed entry direction."""
        side = _normalize_direction(direction)
        state = self.status(now=now)
        if not state.get("active"):
            return True, "ok"
        blocked = str(state.get("blocked_direction") or "")
        if side == blocked:
            mins = float(state.get("remaining_seconds", 0.0)) / 60.0
            return False, f"circuit_breaker_{blocked.lower()}_blocked_{mins:.0f}m"
        opposite = "SHORT" if blocked == "LONG" else "LONG"
        if side == opposite:
            bos = _normalize_direction(bos_15m)
            choch = _normalize_direction(choch_15m)
            if bos == side or choch == side:
                return True, "circuit_breaker_opposite_confirmed_15m_bos_choch"
            return False, f"circuit_breaker_{opposite.lower()}_requires_15m_bos_choch"
        return True, "ok"

    def reset(self) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute("DELETE FROM sl_events")
            self._conn.execute("DELETE FROM breaker_state")
            self._conn.commit()


_breaker: RegimeCircuitBreaker | None = None


def get_regime_circuit_breaker(settings: Any) -> RegimeCircuitBreaker:
    """Process-wide breaker singleton using the configured SQLite path."""
    global _breaker
    if _breaker is None:
        _breaker = RegimeCircuitBreaker(
            resolve_circuit_breaker_db(settings),
            window_seconds=float(getattr(settings, "circuit_breaker_window_seconds", DEFAULT_WINDOW_SECONDS)),
            block_seconds=float(getattr(settings, "circuit_breaker_block_seconds", DEFAULT_BLOCK_SECONDS)),
            same_side_hits=int(getattr(settings, "circuit_breaker_same_side_hits", DEFAULT_SAME_SIDE_HITS)),
        )
    return _breaker


def reset_regime_circuit_breaker() -> None:
    global _breaker
    if _breaker is not None:
        _breaker.reset()
    _breaker = None


__all__ = [
    "DEFAULT_BLOCK_SECONDS",
    "DEFAULT_SAME_SIDE_HITS",
    "DEFAULT_WINDOW_SECONDS",
    "RegimeCircuitBreaker",
    "get_regime_circuit_breaker",
    "reset_regime_circuit_breaker",
    "resolve_circuit_breaker_db",
]
