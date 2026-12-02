"""SQLite-backed profit high-water-mark state for cross-broker positions.

The store survives restarts and fast wicks so the ``$0.80`` profit floor cannot
be reset by a container restart or a transient price spike. Records are keyed by
``(broker, symbol, side, entry_price)`` so a brand-new position at a different
entry price starts with a fresh, unarmed floor.

Example
-------
>>> store = ProfitFloorStore(":memory:")
>>> store.upsert("binance", "BTC/USDT:USDT", "long", 60000.0, 0.95, True)
>>> rec = store.get("binance", "BTC/USDT:USDT", "long", 60000.0)
>>> rec["peak_pnl_usdt"] >= 0.80 and rec["armed"]
True
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class ProfitFloorStore:
    """Thread-safe SQLite persistence for per-position peak PnL / armed state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path) if db_path else ":memory:"
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._ensure_schema()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _ensure_schema(self) -> None:
        if self.db_path != ":memory:":
            try:
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                # Fall back to an in-memory store if the path is not writable.
                self.db_path = ":memory:"
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        except sqlite3.DatabaseError:
            pass
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profit_floor_state (
                broker TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                peak_pnl_usdt REAL NOT NULL DEFAULT 0,
                armed INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (broker, symbol, side, entry_price)
            )
            """
        )
        conn.commit()
        self._conn = conn

    @staticmethod
    def _entry_key(entry_price: float) -> float:
        """Round the entry price so tiny float drift does not split a position."""
        try:
            return round(float(entry_price or 0.0), 8)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _norm_side(side: str) -> str:
        raw = str(side or "").strip().lower()
        if raw in {"buy", "long"}:
            return "long"
        if raw in {"sell", "short"}:
            return "short"
        return raw

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(
        self,
        broker: str,
        symbol: str,
        side: str,
        entry_price: float,
    ) -> dict[str, Any] | None:
        """Return the persisted record for a position, or ``None``."""
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT broker, symbol, side, entry_price, peak_pnl_usdt, armed, updated_at
                FROM profit_floor_state
                WHERE broker = ? AND symbol = ? AND side = ? AND entry_price = ?
                """,
                (
                    str(broker).strip().lower(),
                    str(symbol).strip(),
                    self._norm_side(side),
                    self._entry_key(entry_price),
                ),
            ).fetchone()
        if row is None:
            return None
        return {
            "broker": row["broker"],
            "symbol": row["symbol"],
            "side": row["side"],
            "entry_price": float(row["entry_price"]),
            "peak_pnl_usdt": float(row["peak_pnl_usdt"]),
            "armed": bool(row["armed"]),
            "updated_at": float(row["updated_at"]),
        }

    def upsert(
        self,
        broker: str,
        symbol: str,
        side: str,
        entry_price: float,
        peak_pnl_usdt: float,
        armed: bool,
    ) -> None:
        """Insert or update the peak PnL / armed flag for a position."""
        if self._conn is None:
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO profit_floor_state (
                    broker, symbol, side, entry_price, peak_pnl_usdt, armed, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(broker, symbol, side, entry_price) DO UPDATE SET
                    peak_pnl_usdt = MAX(profit_floor_state.peak_pnl_usdt, excluded.peak_pnl_usdt),
                    armed = MAX(profit_floor_state.armed, excluded.armed),
                    updated_at = excluded.updated_at
                """,
                (
                    str(broker).strip().lower(),
                    str(symbol).strip(),
                    self._norm_side(side),
                    self._entry_key(entry_price),
                    float(peak_pnl_usdt or 0.0),
                    1 if armed else 0,
                    now,
                ),
            )
            self._conn.commit()

    def delete(
        self,
        broker: str,
        symbol: str,
        side: str,
        entry_price: float,
    ) -> None:
        """Remove a position record once it has been closed."""
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                """
                DELETE FROM profit_floor_state
                WHERE broker = ? AND symbol = ? AND side = ? AND entry_price = ?
                """,
                (
                    str(broker).strip().lower(),
                    str(symbol).strip(),
                    self._norm_side(side),
                    self._entry_key(entry_price),
                ),
            )
            self._conn.commit()

    def all_records(self) -> list[dict[str, Any]]:
        """Return every persisted record (used by reconciliation / diagnostics)."""
        if self._conn is None:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT broker, symbol, side, entry_price, peak_pnl_usdt, armed, updated_at "
                "FROM profit_floor_state"
            ).fetchall()
        return [
            {
                "broker": r["broker"],
                "symbol": r["symbol"],
                "side": r["side"],
                "entry_price": float(r["entry_price"]),
                "peak_pnl_usdt": float(r["peak_pnl_usdt"]),
                "armed": bool(r["armed"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None


def resolve_profit_floor_db(settings: Any) -> str:
    """Resolve the SQLite path for the profit floor store from settings.

    Priority:
      1. ``PROFIT_FLOOR_DB`` when explicitly configured.
      2. ``<checkpoint_db parent>/profit_floor_state.sqlite``.
      3. ``:memory:`` (tests / no persistence configured).
    """
    explicit = str(getattr(settings, "profit_floor_db", "") or "").strip()
    if explicit:
        return explicit
    checkpoint = str(getattr(settings, "checkpoint_db", "") or "").strip()
    if checkpoint:
        try:
            return str(Path(checkpoint).parent / "profit_floor_state.sqlite")
        except OSError:
            return ":memory:"
    return ":memory:"
