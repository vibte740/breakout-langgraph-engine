"""Persistent per-symbol standby lockout for negative-PnL / stop-loss volatility.

When a symbol is holding a losing position (``unrealized_pnl < 0``) or has just
been stopped out, new entries for that symbol are blocked for one hour so the
engine does not churn the same volatile name. The lockout is stored in SQLite on
the shared ``trade_database`` volume so container restarts and the webhook
receiver see the same state.

Symbol formats are normalized so ``JSTUSDT``, ``JST-USDT-SWAP`` and
``JST/USDT:USDT`` all map to the same key.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_STANDBY_SECONDS = 3600


def normalize_symbol(symbol: str) -> str:
    """Normalize a symbol/ticker to a cross-format key (JSTUSDT)."""
    raw = str(symbol or "").strip().upper()
    raw = raw.replace("-USDT-SWAP", "USDT").replace("-USDT", "USDT")
    return raw.replace("/USDT:USDT", "USDT").replace("/", "").replace(":USDT", "")


def resolve_standby_db(settings: Any) -> str:
    """Resolve the standby SQLite path, preferring the shared trade DB volume."""
    explicit = str(getattr(settings, "symbol_standby_db", "") or "").strip()
    if explicit:
        return explicit
    trade_db = str(getattr(settings, "trade_db_path", "") or "").strip()
    if trade_db:
        try:
            return str(Path(trade_db).parent / "symbol_standby.sqlite")
        except OSError:
            pass
    checkpoint = str(getattr(settings, "checkpoint_db", "") or "").strip()
    if checkpoint:
        try:
            return str(Path(checkpoint).parent / "symbol_standby.sqlite")
        except OSError:
            pass
    return ":memory:"


class SymbolStandbyStore:
    """Thread-safe SQLite store for per-symbol 1-hour standby lockouts."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        ttl_seconds: int = DEFAULT_STANDBY_SECONDS,
    ) -> None:
        self.db_path = str(db_path) if db_path else ":memory:"
        self.ttl_seconds = int(ttl_seconds or DEFAULT_STANDBY_SECONDS)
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
                conn.execute("PRAGMA synchronous=NORMAL;")
            except sqlite3.DatabaseError:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS symbol_standby (
                    symbol TEXT PRIMARY KEY,
                    reason TEXT NOT NULL DEFAULT '',
                    expires_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()
            self._conn = conn
        except sqlite3.DatabaseError:
            # Read-only shared volume: open read-only for lookups.
            try:
                conn = sqlite3.connect(
                    f"file:{self.db_path}?mode=ro", uri=True, timeout=5.0, check_same_thread=False
                )
                conn.row_factory = sqlite3.Row
                self._conn = conn
            except sqlite3.DatabaseError:
                self.db_path = ":memory:"
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS symbol_standby ("
                    "symbol TEXT PRIMARY KEY, reason TEXT NOT NULL DEFAULT '', "
                    "expires_at REAL NOT NULL, updated_at REAL NOT NULL)"
                )
                conn.commit()
                self._conn = conn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set(
        self,
        symbol: str,
        seconds: int | None = None,
        reason: str = "negative_pnl_volatility",
        now: float | None = None,
    ) -> float:
        """Arm (or refresh) the standby lockout for *symbol*; returns expiry epoch."""
        key = normalize_symbol(symbol)
        if not key:
            return 0.0
        now_ts = now if now is not None else time.time()
        ttl = int(seconds if seconds is not None else self.ttl_seconds)
        expires = now_ts + max(0, ttl)
        if self._conn is None:
            return expires
        try:
            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO symbol_standby (symbol, reason, expires_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(symbol) DO UPDATE SET
                        reason = excluded.reason,
                        expires_at = MAX(symbol_standby.expires_at, excluded.expires_at),
                        updated_at = excluded.updated_at
                    """,
                    (key, str(reason), expires, now_ts),
                )
                self._conn.commit()
        except sqlite3.DatabaseError:
            # Read-only store cannot write; ignore.
            pass
        return expires

    def get(self, symbol: str) -> dict[str, Any] | None:
        key = normalize_symbol(symbol)
        if not key or self._conn is None:
            return None
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT symbol, reason, expires_at, updated_at "
                    "FROM symbol_standby WHERE symbol = ?",
                    (key,),
                ).fetchone()
        except sqlite3.DatabaseError:
            return None
        if row is None:
            return None
        return {
            "symbol": row["symbol"],
            "reason": row["reason"],
            "expires_at": float(row["expires_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def is_active(self, symbol: str, now: float | None = None) -> bool:
        rec = self.get(symbol)
        if rec is None:
            return False
        now_ts = now if now is not None else time.time()
        return float(rec["expires_at"]) > now_ts

    def remaining(self, symbol: str, now: float | None = None) -> float:
        rec = self.get(symbol)
        if rec is None:
            return 0.0
        now_ts = now if now is not None else time.time()
        return max(0.0, float(rec["expires_at"]) - now_ts)

    def remaining_minutes(self, symbol: str, now: float | None = None) -> int:
        """Ceiling minutes left, minimum 1 while active (for log readability)."""
        rem = self.remaining(symbol, now)
        if rem <= 0:
            return 0
        return max(1, int((rem + 59) // 60))

    def clear(self, symbol: str) -> None:
        key = normalize_symbol(symbol)
        if not key or self._conn is None:
            return
        try:
            with self._lock:
                self._conn.execute("DELETE FROM symbol_standby WHERE symbol = ?", (key,))
                self._conn.commit()
        except sqlite3.DatabaseError:
            pass

    def active_records(self, now: float | None = None) -> list[dict[str, Any]]:
        if self._conn is None:
            return []
        now_ts = now if now is not None else time.time()
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT symbol, reason, expires_at, updated_at "
                    "FROM symbol_standby WHERE expires_at > ? ORDER BY expires_at ASC",
                    (now_ts,),
                ).fetchall()
        except sqlite3.DatabaseError:
            return []
        return [
            {
                "symbol": r["symbol"],
                "reason": r["reason"],
                "expires_at": float(r["expires_at"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def prune(self, now: float | None = None) -> int:
        """Delete expired records; returns number removed."""
        if self._conn is None:
            return 0
        now_ts = now if now is not None else time.time()
        try:
            with self._lock:
                cur = self._conn.execute(
                    "DELETE FROM symbol_standby WHERE expires_at <= ?", (now_ts,)
                )
                self._conn.commit()
                return int(cur.rowcount or 0)
        except sqlite3.DatabaseError:
            return 0

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
