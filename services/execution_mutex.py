"""Atomic cross-node execution mutex for the parallel scalp graph.

The ONLY shared guardrail across parallel strategy nodes:

* ``claim(broker, symbol, strategy_id)`` — atomic SQLite ``INSERT OR IGNORE``
  on ``PRIMARY KEY (broker, symbol)`` so two nodes can never open a duplicate
  position on the exact same ticker simultaneously (claims expire after
  ``claim_ttl_seconds`` so a failed/unfilled entry does not lock forever).
* ``release(broker, symbol)`` — free the slot when the entry is done/failed.
* ``mark_symbol_sl_cooldown(broker, symbol)`` / ``symbol_cooldown_active`` —
  per-symbol post-SL cooldown (default 15m) so no node revenge-trades a
  recently stopped-out ticker.
* ``approve_open_slot(open_positions)`` — global cap
  (``max_concurrent_live_positions``) with minimum free-margin headroom.

Everything lives in ``data/execution_mutex.sqlite`` (WAL, ``BEGIN IMMEDIATE``
atomic claims) so it works across nodes, tasks and container restarts without
Redis.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/execution_mutex.sqlite")
DEFAULT_CLAIM_TTL_SECONDS = 90.0        # entry fill window before a claim self-expires
DEFAULT_SYMBOL_SL_COOLDOWN_SECONDS = 900.0  # 15m post-SL revenge-trading block
DEFAULT_MAX_CONCURRENT_LIVE_POSITIONS = 6
DEFAULT_MIN_FREE_MARGIN_USDT = 5.0      # headroom for one more $5-6 margin entry


class ExecutionMutex:
    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        claim_ttl_seconds: float = DEFAULT_CLAIM_TTL_SECONDS,
        symbol_sl_cooldown_seconds: float = DEFAULT_SYMBOL_SL_COOLDOWN_SECONDS,
        max_concurrent_live_positions: int = DEFAULT_MAX_CONCURRENT_LIVE_POSITIONS,
        min_free_margin_usdt: float = DEFAULT_MIN_FREE_MARGIN_USDT,
    ) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.claim_ttl_seconds = float(claim_ttl_seconds)
        self.symbol_sl_cooldown_seconds = float(symbol_sl_cooldown_seconds)
        self.max_concurrent_live_positions = int(max_concurrent_live_positions)
        self.min_free_margin_usdt = float(min_free_margin_usdt)
        self._init_schema()

    # ------------------------------------------------------------------ #
    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=8000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS execution_claims (
                    broker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    claimed_at REAL NOT NULL,
                    PRIMARY KEY (broker, symbol)
                );
                CREATE TABLE IF NOT EXISTS symbol_sl_cooldowns (
                    broker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    until_ts REAL NOT NULL,
                    PRIMARY KEY (broker, symbol)
                );
                """
            )

    @staticmethod
    def _norm(broker: Any, symbol: Any) -> tuple[str, str]:
        return (
            str(broker or "").strip().lower(),
            str(symbol or "").strip().upper().replace("/", "").replace(":USDT", ""),
        )

    # ------------------------------------------------------------------ #
    def claim(self, broker: str, symbol: str, strategy_id: str, *, now: float | None = None) -> dict[str, Any]:
        """Atomically claim ``(broker, symbol)`` for one strategy node.

        Returns ``{"claimed": bool, "reason": str}``.  A stale claim (older
        than the TTL) is treated as free and re-claimable.
        """
        ts = float(now if now is not None else time.time())
        b, s = self._norm(broker, symbol)
        if not b or not s:
            return {"claimed": False, "reason": "invalid_broker_or_symbol"}
        if self.symbol_cooldown_active(b, s, now=ts):
            return {"claimed": False, "reason": "symbol_sl_cooldown"}
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT strategy_id, claimed_at FROM execution_claims WHERE broker=? AND symbol=?",
                    (b, s),
                ).fetchone()
                if row is not None:
                    age = ts - float(row[1] or 0.0)
                    if age < self.claim_ttl_seconds:
                        conn.execute("ROLLBACK;")
                        return {
                            "claimed": False,
                            "reason": f"already_claimed_by:{row[0]}",
                            "claimed_age_seconds": round(age, 1),
                        }
                    # stale claim: replace atomically
                    conn.execute(
                        "DELETE FROM execution_claims WHERE broker=? AND symbol=?", (b, s)
                    )
                conn.execute(
                    "INSERT INTO execution_claims (broker, symbol, strategy_id, claimed_at) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT(broker, symbol) DO NOTHING",
                    (b, s, str(strategy_id), ts),
                )
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
        return {"claimed": True, "reason": "ok"}

    def release(self, broker: str, symbol: str) -> None:
        b, s = self._norm(broker, symbol)
        with self._connect() as conn:
            conn.execute("DELETE FROM execution_claims WHERE broker=? AND symbol=?", (b, s))

    def claimed_by(self, broker: str, symbol: str) -> str | None:
        b, s = self._norm(broker, symbol)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT strategy_id, claimed_at FROM execution_claims WHERE broker=? AND symbol=?",
                (b, s),
            ).fetchone()
        if row is None or (time.time() - float(row[1] or 0.0)) >= self.claim_ttl_seconds:
            return None
        return str(row[0])

    # ------------------------------------------------------------------ #
    def mark_symbol_sl_cooldown(
        self, broker: str, symbol: str, *, now: float | None = None
    ) -> None:
        ts = float(now if now is not None else time.time())
        b, s = self._norm(broker, symbol)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO symbol_sl_cooldowns (broker, symbol, until_ts) VALUES (?, ?, ?) "
                "ON CONFLICT(broker, symbol) DO UPDATE SET until_ts=excluded.until_ts",
                (b, s, ts + self.symbol_sl_cooldown_seconds),
            )

    def symbol_cooldown_active(
        self, broker: str, symbol: str, *, now: float | None = None
    ) -> bool:
        ts = float(now if now is not None else time.time())
        b, s = self._norm(broker, symbol)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT until_ts FROM symbol_sl_cooldowns WHERE broker=? AND symbol=?",
                (b, s),
            ).fetchone()
        return bool(row and ts < float(row[0]))

    # ------------------------------------------------------------------ #
    def approve_open_slot(
        self,
        open_positions: list[dict[str, Any]],
        *,
        free_margin_usdt: float | None = None,
    ) -> dict[str, Any]:
        """Global cap + minimum free-margin headroom for one more LIVE entry."""
        open_count = len(open_positions or [])
        if open_count >= self.max_concurrent_live_positions:
            return {
                "approved": False,
                "reason": f"max_concurrent_live_positions:{open_count}>={self.max_concurrent_live_positions}",
                "open_positions": open_count,
            }
        if free_margin_usdt is not None and float(free_margin_usdt) < self.min_free_margin_usdt:
            return {
                "approved": False,
                "reason": f"insufficient_free_margin:{free_margin_usdt:.2f}<{self.min_free_margin_usdt:.2f}",
                "open_positions": open_count,
            }
        return {"approved": True, "reason": "ok", "open_positions": open_count}


_default_mutex: ExecutionMutex | None = None


def get_execution_mutex() -> ExecutionMutex:
    global _default_mutex
    if _default_mutex is None:
        import os

        db = os.getenv("EXECUTION_MUTEX_DB", "") or DEFAULT_DB_PATH
        _default_mutex = ExecutionMutex(
            db,
            claim_ttl_seconds=float(os.getenv("EXECUTION_CLAIM_TTL_SECONDS", DEFAULT_CLAIM_TTL_SECONDS) or DEFAULT_CLAIM_TTL_SECONDS),
            symbol_sl_cooldown_seconds=float(
                os.getenv("SYMBOL_SL_COOLDOWN_SECONDS", DEFAULT_SYMBOL_SL_COOLDOWN_SECONDS)
                or DEFAULT_SYMBOL_SL_COOLDOWN_SECONDS
            ),
            max_concurrent_live_positions=int(
                os.getenv("MAX_CONCURRENT_LIVE_POSITIONS", DEFAULT_MAX_CONCURRENT_LIVE_POSITIONS)
                or DEFAULT_MAX_CONCURRENT_LIVE_POSITIONS
            ),
            min_free_margin_usdt=float(
                os.getenv("MIN_FREE_MARGIN_USDT", DEFAULT_MIN_FREE_MARGIN_USDT)
                or DEFAULT_MIN_FREE_MARGIN_USDT
            ),
        )
    return _default_mutex
