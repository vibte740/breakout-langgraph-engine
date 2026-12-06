"""Tests for the dedicated 24/7 scalping SQLite database."""
import sqlite3
from datetime import datetime, timezone

import pytest

from services import scalping_db as sdb


@pytest.fixture()
def scalp_db(tmp_path):
    path = tmp_path / "scalping_system.sqlite"
    sdb.init_db(path)
    return path


@pytest.fixture()
def brain_db(tmp_path):
    path = tmp_path / "strategy_brain.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE strategies (
            strategy_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'STANDBY',
            config_json TEXT NOT NULL DEFAULT '{}',
            is_ab_candidate INTEGER NOT NULL DEFAULT 0,
            trades_count INTEGER NOT NULL DEFAULT 0,
            wins INTEGER NOT NULL DEFAULT 0,
            losses INTEGER NOT NULL DEFAULT 0,
            gross_pnl_usdt REAL NOT NULL DEFAULT 0.0,
            net_pnl_usdt REAL NOT NULL DEFAULT 0.0,
            fees_usdt REAL NOT NULL DEFAULT 0.0,
            max_drawdown_usdt REAL NOT NULL DEFAULT 0.0,
            exit_reasons_json TEXT NOT NULL DEFAULT '{}',
            started_at_utc3 TEXT,
            stopped_at_utc3 TEXT,
            stop_reason TEXT,
            updated_at_utc3 TEXT NOT NULL
        );
        CREATE TABLE strategy_brain_control (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            execution_mode TEXT NOT NULL DEFAULT 'SINGLE_ACTIVE',
            active_strategy_id TEXT,
            ab_window_hours REAL,
            ab_started_at_utc3 TEXT,
            ab_ends_at_utc3 TEXT,
            updated_at_utc3 TEXT NOT NULL
        );
        """
    )
    now = "2026-01-01T00:00:00+03:00"
    conn.executemany(
        "INSERT INTO strategies (strategy_id, display_name, status, updated_at_utc3) "
        "VALUES (?, ?, ?, ?)",
        [
            ("strategy_b", "Strategy B", "STOPPED", now),
            ("strategy_a", "Legacy breakout", "ACTIVE", now),
            ("strategy_c", "Legacy evolution", "ACTIVE", now),
        ],
    )
    conn.execute(
        "INSERT INTO strategy_brain_control (execution_mode, active_strategy_id, updated_at_utc3) "
        "VALUES ('SINGLE_ACTIVE', 'strategy_a', ?)",
        (now,),
    )
    conn.commit()
    conn.close()
    return path


def test_initialization_creates_all_tables(scalp_db):
    conn = sqlite3.connect(scalp_db)
    tables = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    conn.close()
    assert {"scalp_universe_tickers", "scalp_scan_runs", "scalp_trade_sessions"} <= tables


def test_insert_universe_tickers(scalp_db):
    inserted = sdb.insert_universe_tickers(
        [
            {
                "id": "binance:BTC/USDT",
                "exchange": "BINANCE",
                "symbol": "BTC/USDT",
                "base_asset": "BTC",
                "volume_24h_usd": 1_000_000_000.0,
                "spread_pct": 0.001,
                "atr_1m_pct": 0.5,
                "atr_5m_pct": 0.3,
                "atr_15m_pct": 0.2,
                "scalp_score": 0.8,
                "bias": "bullish",
                "active_strategy_id": "strategy_b",
            }
        ],
        db_path=scalp_db,
    )
    assert inserted == 1
    conn = sqlite3.connect(scalp_db)
    row = conn.execute(
        "SELECT symbol, active_strategy_id FROM scalp_universe_tickers"
    ).fetchone()
    conn.close()
    assert row == ("BTC/USDT", "strategy_b")


def test_insert_scan_run(scalp_db):
    run_id = sdb.insert_scan_run(
        {
            "run_id": "run-1",
            "trigger_source": "WATCH_AND_SCAN_BUTTON",
            "exchanges_scanned": ["BINANCE", "BYBIT", "OKX"],
            "total_ccxt_markets": 500,
            "eligible_scalp_tickers": 50,
            "signals_dispatched": 10,
            "duration_ms": 1234,
        },
        db_path=scalp_db,
    )
    assert run_id == "run-1"
    conn = sqlite3.connect(scalp_db)
    row = conn.execute(
        "SELECT trigger_source, exchanges_scanned, total_ccxt_markets "
        "FROM scalp_scan_runs WHERE run_id = 'run-1'"
    ).fetchone()
    conn.close()
    assert row == ("WATCH_AND_SCAN_BUTTON", "BINANCE,BYBIT,OKX", 500)


def test_insert_trade_session(scalp_db):
    sdb.insert_trade_session(
        {
            "session_id": "sess-1",
            "symbol": "ETH/USDT",
            "exchange": "BYBIT",
            "strategy_id": "strategy_b",
            "trades_count": 5,
            "wins": 3,
            "losses": 2,
            "net_pnl_usdt": 15.5,
            "fees_usdt": 0.5,
            "exit_reason": "TP1",
        },
        db_path=scalp_db,
    )
    conn = sqlite3.connect(scalp_db)
    row = conn.execute(
        "SELECT wins, losses, net_pnl_usdt FROM scalp_trade_sessions "
        "WHERE session_id = 'sess-1'"
    ).fetchone()
    conn.close()
    assert row == (3, 2, 15.5)


def test_sync_sets_single_active_scalping_strategy(brain_db):
    result = sdb.sync_active_scalping_strategy("strategy_b", brain_db_path=brain_db)
    assert result == {
        "active_strategy_id": "strategy_b",
        "execution_mode": "SINGLE_ACTIVE",
    }

    conn = sqlite3.connect(brain_db)
    statuses = dict(
        conn.execute("SELECT strategy_id, status FROM strategies").fetchall()
    )
    control = conn.execute(
        "SELECT execution_mode, active_strategy_id FROM strategy_brain_control"
    ).fetchone()
    conn.close()

    assert statuses["strategy_b"] == "ACTIVE"
    assert statuses["strategy_a"] == "STOPPED"
    assert statuses["strategy_c"] == "STOPPED"
    assert control == ("SINGLE_ACTIVE", "strategy_b")


def test_isolation_from_legacy_databases(scalp_db):
    """The dedicated DB must not contain legacy session tables."""
    conn = sqlite3.connect(scalp_db)
    tables = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    conn.close()
    for legacy in ("trade", "sessions", "london", "new_york", "asia"):
        assert legacy not in tables
