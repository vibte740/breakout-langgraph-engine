"""Persistent Telegram alert deduplication for opened positions.

The alert key is stable for a position epoch:

* ``order:<broker>:<order_id>`` when the exchange returned a real entry order id.
* ``pos:<broker>:<symbol>:<side>:<entry_price>`` otherwise.

Using the per-cycle ``timestamp_utc`` as part of the key caused the same live
position to be re-alerted every scan; this store keeps the key in SQLite so
container restarts cannot replay an alert either.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_DEDUP_TTL_SECONDS = 7 * 24 * 3600


def normalize_symbol(symbol: str) -> str:
    raw = str(symbol or "").strip().upper()
    raw = raw.replace("-USDT-SWAP", "USDT").replace("-USDT", "USDT")
    return raw.replace("/USDT:USDT", "USDT").replace("/", "").replace(":USDT", "")


def resolve_dedup_db(settings: Any) -> str:
    explicit = str(getattr(settings, "telegram_dedup_db", "") or "").strip()
    if explicit:
        return explicit
    trade_db = str(getattr(settings, "trade_db_path", "") or "").strip()
    if trade_db:
        try:
            return str(Path(trade_db).parent / "telegram_alert_dedup.sqlite")
        except OSError:
            pass
    checkpoint = str(getattr(settings, "checkpoint_db", "") or "").strip()
    if checkpoint:
        try:
            return str(Path(checkpoint).parent / "telegram_alert_dedup.sqlite")
        except OSError:
            pass
    return ":memory:"


class TelegramDedupStore:
    """Thread-safe SQLite store of already-sent Telegram alert keys."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        ttl_seconds: int = DEFAULT_DEDUP_TTL_SECONDS,
    ) -> None:
        self.db_path = str(db_path) if db_path else ":memory:"
        self.ttl_seconds = int(ttl_seconds or DEFAULT_DEDUP_TTL_SECONDS)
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
                CREATE TABLE IF NOT EXISTS telegram_alert_dedup (
                    key TEXT PRIMARY KEY,
                    sent_at REAL NOT NULL
                )
                """
            )
            conn.commit()
            self._conn = conn
        except sqlite3.DatabaseError:
            self.db_path = ":memory:"
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute(
                "CREATE TABLE IF NOT EXISTS telegram_alert_dedup (key TEXT PRIMARY KEY, sent_at REAL NOT NULL)"
            )
            conn.commit()
            self._conn = conn

    @staticmethod
    def position_key(payload: dict[str, Any]) -> str:
        """Build a stable dedup key for a POSITION_OPENED payload."""
        broker = str(payload.get("exchange") or payload.get("broker") or "").strip().lower()
        order_id = payload.get("order_id") or payload.get("entry_order_id")
        if order_id:
            return f"order:{broker}:{order_id}"
        symbol = normalize_symbol(
            payload.get("symbol") or payload.get("perp_ticker") or payload.get("ccxt_symbol") or ""
        )
        side = str(payload.get("side") or "").strip().upper()
        try:
            entry = round(float(payload.get("entry_price") or payload.get("entry") or 0.0), 6)
        except (TypeError, ValueError):
            entry = 0.0
        return f"pos:{broker}:{symbol}:{side}:{entry}"

    def was_sent(self, key: str, now: float | None = None) -> bool:
        if not key or self._conn is None:
            return False
        now_ts = now if now is not None else time.time()
        cutoff = now_ts - self.ttl_seconds
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT sent_at FROM telegram_alert_dedup WHERE key = ?", (key,)
                ).fetchone()
        except sqlite3.DatabaseError:
            return False
        return bool(row and float(row["sent_at"]) >= cutoff)

    def mark_sent(self, key: str, now: float | None = None) -> None:
        if not key or self._conn is None:
            return
        now_ts = now if now is not None else time.time()
        try:
            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO telegram_alert_dedup (key, sent_at) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET sent_at = excluded.sent_at
                    """,
                    (key, now_ts),
                )
                self._conn.commit()
                # Opportunistic prune.
                self._conn.execute(
                    "DELETE FROM telegram_alert_dedup WHERE sent_at < ?",
                    (now_ts - self.ttl_seconds,),
                )
                self._conn.commit()
        except sqlite3.DatabaseError:
            pass

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
