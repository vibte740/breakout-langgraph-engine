"""Dedicated scalping SQLite database.

All 24/7 perpetual-scalping state lives in ``data/scalping_system.sqlite`` and is
kept completely isolated from legacy session/scan databases. The live strategy
selection is mirrored into ``data/strategy_brain.sqlite`` so that only the active
scalping strategy can execute.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Dedicated scalping database (isolated from every legacy DB).
SCALPING_DB_PATH = Path(
    os.getenv("SCALPING_DB_PATH", str(DATA_DIR / "scalping_system.sqlite"))
)
# Strategy registry / control database (existing scalping/strategy DB).
STRATEGY_BRAIN_DB_PATH = Path(
    os.getenv("STRATEGY_BRAIN_DB_PATH", str(DATA_DIR / "strategy_brain.sqlite"))
)

# The scalping strategy that should be the single active strategy.
ACTIVE_SCALPING_STRATEGY_ID = os.getenv(
    "SCALPING_ACTIVE_STRATEGY_ID", "strategy_b"
)

_UTC3 = timezone(timedelta(hours=3))


def utc3_now() -> str:
    """Current timestamp in UTC+3 (the convention used by the existing DBs)."""
    return datetime.now(timezone.utc).astimezone(_UTC3).isoformat()


def _connect(db_path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


_SCHEMA_OK: set[str] = set()


def _ensure_last_price_column(conn: sqlite3.Connection, db_path: Path | str) -> None:
    """One-shot migration: add ``last_price`` to legacy scalp_universe_tickers.

    The /panel/status telemetry reads ``last_price`` from every scalping DB
    snapshot; on a legacy schema that query fails silently and the scanner
    collapses to the canonical A/B universe only. Writers call this before
    inserting so the column always exists, even without ``init_db``.
    """
    key = str(db_path)
    if key in _SCHEMA_OK:
        return
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(scalp_universe_tickers)").fetchall()}
        if cols and "last_price" not in cols:
            conn.execute("ALTER TABLE scalp_universe_tickers ADD COLUMN last_price REAL NOT NULL DEFAULT 0.0")
        _SCHEMA_OK.add(key)
    except sqlite3.Error:
        pass


# --------------------------------------------------------------------------- #
# Dedicated scalping schema
# --------------------------------------------------------------------------- #
def init_db(db_path: Path | str | None = None) -> Path:
    """Create the dedicated scalping DB + tables if they do not exist."""
    path = Path(db_path or SCALPING_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS scalp_universe_tickers (
            id TEXT PRIMARY KEY,
            exchange TEXT NOT NULL,
            symbol TEXT NOT NULL,
            base_asset TEXT NOT NULL,
            volume_24h_usd REAL NOT NULL,
            spread_pct REAL NOT NULL,
            atr_1m_pct REAL NOT NULL,
            atr_5m_pct REAL NOT NULL,
            atr_15m_pct REAL NOT NULL,
            scalp_score REAL NOT NULL,
            bias TEXT NOT NULL,
            active_strategy_id TEXT NOT NULL,
            last_price REAL NOT NULL DEFAULT 0.0,
            updated_at_utc3 TEXT NOT NULL
        )
        """
    )
    # Migration: older deployments have no ``last_price`` column, which made
    # the /panel/status telemetry scalp-universe query fail silently (no such
    # column) and fall back to the canonical A/B DB only — hiding every
    # strategy-B/C row from the Tracked Coins scanner.
    cols = {r[1] for r in cur.execute("PRAGMA table_info(scalp_universe_tickers)").fetchall()}
    if cols and "last_price" not in cols:
        cur.execute("ALTER TABLE scalp_universe_tickers ADD COLUMN last_price REAL NOT NULL DEFAULT 0.0")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS scalp_scan_runs (
            run_id TEXT PRIMARY KEY,
            trigger_source TEXT NOT NULL,
            exchanges_scanned TEXT NOT NULL,
            total_ccxt_markets INTEGER NOT NULL,
            eligible_scalp_tickers INTEGER NOT NULL,
            signals_dispatched INTEGER NOT NULL,
            duration_ms INTEGER NOT NULL,
            completed_at_utc3 TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS scalp_trade_sessions (
            session_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            exchange TEXT NOT NULL,
            strategy_id TEXT NOT NULL,
            trades_count INTEGER NOT NULL DEFAULT 0,
            wins INTEGER NOT NULL DEFAULT 0,
            losses INTEGER NOT NULL DEFAULT 0,
            net_pnl_usdt REAL NOT NULL DEFAULT 0.0,
            fees_usdt REAL NOT NULL DEFAULT 0.0,
            exit_reason TEXT NOT NULL DEFAULT '',
            updated_at_utc3 TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()
    return path


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
def insert_universe_tickers(
    tickers: list[dict], db_path: Path | str | None = None
) -> int:
    """Upsert ranked scalping candidates into ``scalp_universe_tickers``."""
    if not tickers:
        return 0
    now = utc3_now()
    rows = [
        (
            t["id"],
            t["exchange"],
            t["symbol"],
            t["base_asset"],
            float(t.get("volume_24h_usd", 0.0)),
            float(t.get("spread_pct", 0.0)),
            float(t.get("atr_1m_pct", 0.0)),
            float(t.get("atr_5m_pct", 0.0)),
            float(t.get("atr_15m_pct", 0.0)),
            float(t.get("scalp_score", 0.0)),
            t.get("bias", "neutral"),
            t.get("active_strategy_id", ACTIVE_SCALPING_STRATEGY_ID),
            float(t.get("last_price", 0.0)),
            t.get("updated_at_utc3", now),
        )
        for t in tickers
    ]
    init_db(db_path or SCALPING_DB_PATH)
    conn = _connect(db_path or SCALPING_DB_PATH)
    _ensure_last_price_column(conn, str(db_path or SCALPING_DB_PATH))
    conn.executemany(
        """
        INSERT OR REPLACE INTO scalp_universe_tickers
        (id, exchange, symbol, base_asset, volume_24h_usd, spread_pct,
         atr_1m_pct, atr_5m_pct, atr_15m_pct, scalp_score, bias,
         active_strategy_id, last_price, updated_at_utc3)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def replace_universe_tickers(
    tickers: list[dict], db_path: Path | str | None = None
) -> int:
    """Atomically mirror the *current* scanner universe into ``scalp_universe_tickers``.

    Unlike :func:`insert_universe_tickers` (pure upsert), this replaces the
    whole table so it always reflects the exact universe the scanner just
    ingested — the micro-scalp feed loads its watchlist exclusively from
    here, so stale symbols must drop out atomically with the fresh scan.
    """
    if not tickers:
        return 0
    now = utc3_now()
    rows = [
        (
            t["id"],
            t["exchange"],
            t["symbol"],
            t["base_asset"],
            float(t.get("volume_24h_usd", 0.0)),
            float(t.get("spread_pct", 0.0)),
            float(t.get("atr_1m_pct", 0.0)),
            float(t.get("atr_5m_pct", 0.0)),
            float(t.get("atr_15m_pct", 0.0)),
            float(t.get("scalp_score", 0.0)),
            t.get("bias", "neutral"),
            t.get("active_strategy_id", ACTIVE_SCALPING_STRATEGY_ID),
            float(t.get("last_price", 0.0)),
            t.get("updated_at_utc3", now),
        )
        for t in tickers
    ]
    init_db(db_path or SCALPING_DB_PATH)
    conn = _connect(db_path or SCALPING_DB_PATH)
    try:
        _ensure_last_price_column(conn, str(db_path or SCALPING_DB_PATH))
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute("DELETE FROM scalp_universe_tickers;")
        conn.executemany(
            """
            INSERT INTO scalp_universe_tickers
            (id, exchange, symbol, base_asset, volume_24h_usd, spread_pct,
             atr_1m_pct, atr_5m_pct, atr_15m_pct, scalp_score, bias,
             active_strategy_id, last_price, updated_at_utc3)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute("COMMIT;")
    except Exception:
        try:
            conn.execute("ROLLBACK;")
        except Exception:
            pass
        raise
    finally:
        conn.close()
    return len(rows)


def insert_scan_run(run_data: dict, db_path: Path | str | None = None) -> str:
    """Record one Watch&Scan / scheduled sweep in ``scalp_scan_runs``."""
    run_id = run_data["run_id"]
    exchanges = run_data.get("exchanges_scanned", [])
    if isinstance(exchanges, (list, tuple, set)):
        exchanges = ",".join(str(e) for e in exchanges)
    conn = _connect(db_path or SCALPING_DB_PATH)
    conn.execute(
        """
        INSERT OR REPLACE INTO scalp_scan_runs
        (run_id, trigger_source, exchanges_scanned, total_ccxt_markets,
         eligible_scalp_tickers, signals_dispatched, duration_ms, completed_at_utc3)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            run_data["trigger_source"],
            exchanges,
            int(run_data.get("total_ccxt_markets", 0)),
            int(run_data.get("eligible_scalp_tickers", 0)),
            int(run_data.get("signals_dispatched", 0)),
            int(run_data.get("duration_ms", 0)),
            run_data.get("completed_at_utc3", utc3_now()),
        ),
    )
    conn.commit()
    conn.close()
    return run_id


def insert_trade_session(
    session_data: dict, db_path: Path | str | None = None
) -> str:
    """Upsert per-symbol scalping performance into ``scalp_trade_sessions``."""
    session_id = session_data["session_id"]
    conn = _connect(db_path or SCALPING_DB_PATH)
    conn.execute(
        """
        INSERT OR REPLACE INTO scalp_trade_sessions
        (session_id, symbol, exchange, strategy_id, trades_count, wins, losses,
         net_pnl_usdt, fees_usdt, exit_reason, updated_at_utc3)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            session_data["symbol"],
            session_data["exchange"],
            session_data.get("strategy_id", ACTIVE_SCALPING_STRATEGY_ID),
            int(session_data.get("trades_count", 0)),
            int(session_data.get("wins", 0)),
            int(session_data.get("losses", 0)),
            float(session_data.get("net_pnl_usdt", 0.0)),
            float(session_data.get("fees_usdt", 0.0)),
            str(session_data.get("exit_reason", "")),
            session_data.get("updated_at_utc3", utc3_now()),
        ),
    )
    conn.commit()
    conn.close()
    return session_id


# --------------------------------------------------------------------------- #
# Strategy sync (strategy_brain.sqlite)
# --------------------------------------------------------------------------- #
def sync_active_scalping_strategy(
    strategy_id: str | None = None,
    brain_db_path: Path | str | None = None,
) -> dict:
    """Make ``strategy_id`` the SINGLE_ACTIVE strategy and STOP everything else.

    Mirrors the request in ``strategy_brain_control`` and updates the
    ``strategies`` table so only the scalping strategy may execute.
    """
    strategy_id = strategy_id or ACTIVE_SCALPING_STRATEGY_ID
    path = Path(brain_db_path or STRATEGY_BRAIN_DB_PATH)
    if not path.exists():
        raise FileNotFoundError(f"strategy brain DB not found: {path}")

    now = utc3_now()
    conn = _connect(path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT strategy_id FROM strategies WHERE strategy_id = ?", (strategy_id,))
        if cur.fetchone() is None:
            raise ValueError(f"strategy '{strategy_id}' not present in {path}")

        cur.execute(
            "UPDATE strategies SET status = 'ACTIVE', stopped_at_utc3 = NULL, "
            "stop_reason = NULL, updated_at_utc3 = ? WHERE strategy_id = ?",
            (now, strategy_id),
        )
        cur.execute(
            "UPDATE strategies SET status = 'STOPPED', stopped_at_utc3 = ?, "
            "updated_at_utc3 = ? WHERE strategy_id <> ? AND status <> 'STOPPED'",
            (now, now, strategy_id),
        )
        cur.execute("SELECT id FROM strategy_brain_control LIMIT 1")
        row = cur.fetchone()
        if row is None:
            cur.execute(
                "INSERT INTO strategy_brain_control "
                "(execution_mode, active_strategy_id, updated_at_utc3) "
                "VALUES ('SINGLE_ACTIVE', ?, ?)",
                (strategy_id, now),
            )
        else:
            cur.execute(
                "UPDATE strategy_brain_control SET execution_mode = 'SINGLE_ACTIVE', "
                "active_strategy_id = ?, updated_at_utc3 = ? WHERE id = ?",
                (strategy_id, now, row[0]),
            )
        conn.commit()
    finally:
        conn.close()
    return {"active_strategy_id": strategy_id, "execution_mode": "SINGLE_ACTIVE"}


def get_active_strategy(brain_db_path: Path | str | None = None) -> str | None:
    """Return the SINGLE_ACTIVE strategy id (or None)."""
    path = Path(brain_db_path or STRATEGY_BRAIN_DB_PATH)
    if not path.exists():
        return None
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT active_strategy_id FROM strategy_brain_control "
            "WHERE execution_mode = 'SINGLE_ACTIVE' LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def table_counts(db_path: Path | str | None = None) -> dict[str, int]:
    """Return row counts for the dedicated scalping tables."""
    path = Path(db_path or SCALPING_DB_PATH)
    if not path.exists():
        return {}
    conn = _connect(path)
    counts: dict[str, int] = {}
    try:
        for table in (
            "scalp_universe_tickers",
            "scalp_scan_runs",
            "scalp_trade_sessions",
        ):
            counts[table] = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
    finally:
        conn.close()
    return counts
