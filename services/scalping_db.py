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
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS strategy_d_signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at_utc3 TEXT NOT NULL,
            broker TEXT NOT NULL DEFAULT '',
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL DEFAULT '1m',
            candle_close_ts_ms INTEGER NOT NULL DEFAULT 0,
            direction TEXT NOT NULL DEFAULT 'NONE',
            signal_status TEXT NOT NULL,
            signal_score REAL NOT NULL DEFAULT 0.0,
            ema_direction TEXT NOT NULL DEFAULT 'NEUTRAL',
            rsi7 REAL,
            rvol20 REAL,
            vwap_position TEXT NOT NULL DEFAULT 'UNKNOWN',
            adx7 REAL,
            atr_percentage REAL,
            candle_strength REAL,
            spread_percentage REAL,
            expected_net_profit REAL NOT NULL DEFAULT 0.0,
            estimated_fees REAL NOT NULL DEFAULT 0.0,
            stop_loss REAL,
            take_profit_1 REAL,
            take_profit_2 REAL,
            rejection_reason TEXT NOT NULL DEFAULT '',
            dispatched INTEGER NOT NULL DEFAULT 0,
            diagnostics_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_strategy_d_signals_sym_ts "
        "ON strategy_d_signals (symbol, candle_close_ts_ms DESC)"
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS strategy_d_backtests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at_utc3 TEXT NOT NULL,
            symbols_json TEXT NOT NULL,
            timeframe TEXT NOT NULL DEFAULT '1m',
            bars_per_symbol INTEGER NOT NULL DEFAULT 0,
            total_trades INTEGER NOT NULL DEFAULT 0,
            wins INTEGER NOT NULL DEFAULT 0,
            losses INTEGER NOT NULL DEFAULT 0,
            win_rate_pct REAL NOT NULL DEFAULT 0.0,
            profit_factor REAL NOT NULL DEFAULT 0.0,
            total_net_pnl_usdt REAL NOT NULL DEFAULT 0.0,
            total_fees_usdt REAL NOT NULL DEFAULT 0.0,
            max_drawdown_usdt REAL NOT NULL DEFAULT 0.0,
            avg_hold_bars REAL NOT NULL DEFAULT 0.0,
            config_json TEXT NOT NULL DEFAULT '{}',
            summary_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS adaptive_position_states (
            position_id TEXT PRIMARY KEY,
            broker TEXT NOT NULL,
            mode TEXT NOT NULL DEFAULT 'live',
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            opened_at REAL NOT NULL,
            entry_price REAL NOT NULL,
            initial_qty REAL NOT NULL,
            remaining_qty REAL NOT NULL,
            peak_npnl REAL NOT NULL DEFAULT 0.0,
            profit_floor REAL,
            mfe_usdt REAL NOT NULL DEFAULT 0.0,
            mae_usdt REAL NOT NULL DEFAULT 0.0,
            state TEXT NOT NULL DEFAULT 'OPEN',
            exit_request_id TEXT NOT NULL DEFAULT '',
            last_npnl REAL,
            last_updated_ts REAL NOT NULL DEFAULT 0.0,
            updated_at_utc3 TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS adaptive_exit_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at_utc3 TEXT NOT NULL,
            position_id TEXT NOT NULL,
            broker TEXT NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            t_seconds REAL NOT NULL DEFAULT 0.0,
            npnl REAL,
            peak_npnl REAL NOT NULL DEFAULT 0.0,
            profit_floor REAL,
            giveback_usdt REAL NOT NULL DEFAULT 0.0,
            exit_reason TEXT NOT NULL,
            shadow_only INTEGER NOT NULL DEFAULT 1,
            reconciled_flat INTEGER NOT NULL DEFAULT 0,
            details_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS adaptive_checker_backtests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at_utc3 TEXT NOT NULL,
            symbols_json TEXT NOT NULL,
            bars_per_symbol INTEGER NOT NULL DEFAULT 0,
            best_variant TEXT NOT NULL DEFAULT '',
            summary_json TEXT NOT NULL DEFAULT '{}'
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
            "strategy_d_signals",
            "strategy_d_backtests",
            "adaptive_position_states",
            "adaptive_exit_audit",
            "adaptive_checker_backtests",
        ):
            counts[table] = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
    finally:
        conn.close()
    return counts


def record_strategy_d_signal(
    signal: dict,
    *,
    broker: str = "",
    dispatched: bool = False,
    db_path: Path | str | None = None,
) -> int:
    """Persist one Strategy D evaluation diagnostic row to ``scalping_system.sqlite``."""
    target = Path(db_path or SCALPING_DB_PATH)
    init_db(target)
    conn = _connect(target)
    try:
        cur = conn.execute(
            """
            INSERT INTO strategy_d_signals (
                recorded_at_utc3, broker, symbol, timeframe, candle_close_ts_ms,
                direction, signal_status, signal_score, ema_direction, rsi7, rvol20,
                vwap_position, adx7, atr_percentage, candle_strength, spread_percentage,
                expected_net_profit, estimated_fees, stop_loss, take_profit_1, take_profit_2,
                rejection_reason, dispatched, diagnostics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc3_now(),
                str(broker or ""),
                str(signal.get("symbol") or ""),
                str(signal.get("timeframe") or "1m"),
                int(signal.get("candle_close_ts_ms") or 0),
                str(signal.get("direction") or "NONE"),
                str(signal.get("signal_status") or "NO_TRADE"),
                float(signal.get("signal_score") or 0.0),
                str(signal.get("ema_direction") or "NEUTRAL"),
                signal.get("rsi7"),
                signal.get("rvol20"),
                str(signal.get("vwap_position") or "UNKNOWN"),
                signal.get("adx7"),
                signal.get("atr_percentage"),
                signal.get("candle_strength"),
                signal.get("spread_percentage"),
                float(signal.get("expected_net_profit") or 0.0),
                float(signal.get("estimated_fees") or 0.0),
                signal.get("stop_loss"),
                signal.get("take_profit_1"),
                signal.get("take_profit_2"),
                str(signal.get("rejection_reason") or ""),
                1 if dispatched else 0,
                json.dumps(signal, ensure_ascii=False, default=str),
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)
    finally:
        conn.close()


def record_strategy_d_backtest(
    report: dict,
    *,
    db_path: Path | str | None = None,
) -> int:
    """Persist one Strategy D historical 1m backtest run to ``scalping_system.sqlite``."""
    target = Path(db_path or SCALPING_DB_PATH)
    init_db(target)
    conn = _connect(target)
    try:
        cur = conn.execute(
            """
            INSERT INTO strategy_d_backtests (
                run_at_utc3, symbols_json, timeframe, bars_per_symbol,
                total_trades, wins, losses, win_rate_pct, profit_factor,
                total_net_pnl_usdt, total_fees_usdt, max_drawdown_usdt,
                avg_hold_bars, config_json, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc3_now(),
                json.dumps(report.get("symbols") or []),
                str(report.get("timeframe") or "1m"),
                int(report.get("bars_per_symbol") or 0),
                int(report.get("total_trades") or 0),
                int(report.get("wins") or 0),
                int(report.get("losses") or 0),
                float(report.get("win_rate_pct") or 0.0),
                float(report.get("profit_factor") or 0.0),
                float(report.get("total_net_pnl_usdt") or 0.0),
                float(report.get("total_fees_usdt") or 0.0),
                float(report.get("max_drawdown_usdt") or 0.0),
                float(report.get("avg_hold_bars") or 0.0),
                json.dumps(report.get("config") or {}, default=str),
                json.dumps(report, ensure_ascii=False, default=str),
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)
    finally:
        conn.close()


def load_adaptive_position_state(
    position_id: str,
    *,
    db_path: Path | str | None = None,
) -> dict | None:
    """Load persisted per-position adaptive state (survives checker restarts)."""
    target = Path(db_path or SCALPING_DB_PATH)
    init_db(target)
    conn = _connect(target)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT * FROM adaptive_position_states WHERE position_id = ?",
            (str(position_id),),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def upsert_adaptive_position_state(
    state: dict,
    *,
    db_path: Path | str | None = None,
) -> None:
    """Persist per-position peak PnL, monotonic floor, and reconciliation status."""
    target = Path(db_path or SCALPING_DB_PATH)
    init_db(target)
    conn = _connect(target)
    try:
        conn.execute(
            """
            INSERT INTO adaptive_position_states (
                position_id, broker, mode, symbol, side, opened_at, entry_price,
                initial_qty, remaining_qty, peak_npnl, profit_floor, mfe_usdt,
                mae_usdt, state, exit_request_id, last_npnl, last_updated_ts, updated_at_utc3
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(position_id) DO UPDATE SET
                remaining_qty = excluded.remaining_qty,
                peak_npnl = MAX(adaptive_position_states.peak_npnl, excluded.peak_npnl),
                profit_floor = CASE
                    WHEN adaptive_position_states.profit_floor IS NULL THEN excluded.profit_floor
                    WHEN excluded.profit_floor IS NULL THEN adaptive_position_states.profit_floor
                    ELSE MAX(adaptive_position_states.profit_floor, excluded.profit_floor)
                END,
                mfe_usdt = MAX(adaptive_position_states.mfe_usdt, excluded.mfe_usdt),
                mae_usdt = MIN(adaptive_position_states.mae_usdt, excluded.mae_usdt),
                state = excluded.state,
                exit_request_id = CASE
                    WHEN excluded.exit_request_id != '' THEN excluded.exit_request_id
                    ELSE adaptive_position_states.exit_request_id
                END,
                last_npnl = excluded.last_npnl,
                last_updated_ts = excluded.last_updated_ts,
                updated_at_utc3 = excluded.updated_at_utc3
            """,
            (
                str(state["position_id"]),
                str(state.get("broker") or ""),
                str(state.get("mode") or "live"),
                str(state.get("symbol") or ""),
                str(state.get("side") or ""),
                float(state.get("opened_at") or 0.0),
                float(state.get("entry_price") or 0.0),
                float(state.get("initial_qty") or 0.0),
                float(state.get("remaining_qty") or 0.0),
                float(state.get("peak_npnl") or 0.0),
                state.get("profit_floor"),
                float(state.get("mfe_usdt") or 0.0),
                float(state.get("mae_usdt") or 0.0),
                str(state.get("state") or "OPEN"),
                str(state.get("exit_request_id") or ""),
                state.get("last_npnl"),
                float(state.get("last_updated_ts") or 0.0),
                utc3_now(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def mark_adaptive_position_closed(
    position_id: str,
    *,
    remaining_qty: float = 0.0,
    db_path: Path | str | None = None,
) -> None:
    target = Path(db_path or SCALPING_DB_PATH)
    init_db(target)
    conn = _connect(target)
    try:
        new_state = "CLOSED" if remaining_qty <= 0 else "PARTIALLY_CLOSED"
        conn.execute(
            "UPDATE adaptive_position_states SET state = ?, remaining_qty = ?, updated_at_utc3 = ? "
            "WHERE position_id = ?",
            (new_state, float(remaining_qty), utc3_now(), str(position_id)),
        )
        conn.commit()
    finally:
        conn.close()


def record_adaptive_exit_audit(
    decision: dict,
    *,
    broker: str,
    symbol: str,
    side: str,
    shadow_only: bool = True,
    reconciled_flat: bool = False,
    db_path: Path | str | None = None,
) -> int:
    target = Path(db_path or SCALPING_DB_PATH)
    init_db(target)
    conn = _connect(target)
    try:
        npnl = decision.get("npnl")
        peak = float(decision.get("peak") or 0.0)
        giveback = max(0.0, peak - float(npnl)) if npnl is not None else 0.0
        cur = conn.execute(
            """
            INSERT INTO adaptive_exit_audit (
                recorded_at_utc3, position_id, broker, symbol, side,
                t_seconds, npnl, peak_npnl, profit_floor, giveback_usdt,
                exit_reason, shadow_only, reconciled_flat, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc3_now(),
                str(decision.get("position_id") or ""),
                str(broker or ""),
                str(symbol or ""),
                str(side or ""),
                float(decision.get("t_seconds") or 0.0),
                npnl,
                peak,
                decision.get("profit_floor"),
                round(giveback, 6),
                str(decision.get("exit_reason") or decision.get("action") or ""),
                1 if shadow_only else 0,
                1 if reconciled_flat else 0,
                json.dumps(decision, ensure_ascii=False, default=str),
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)
    finally:
        conn.close()


def record_adaptive_checker_backtest(
    report: dict,
    *,
    db_path: Path | str | None = None,
) -> int:
    target = Path(db_path or SCALPING_DB_PATH)
    init_db(target)
    conn = _connect(target)
    try:
        cur = conn.execute(
            """
            INSERT INTO adaptive_checker_backtests (
                run_at_utc3, symbols_json, bars_per_symbol, best_variant, summary_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                utc3_now(),
                json.dumps(report.get("symbols") or []),
                int(report.get("bars_per_symbol") or 0),
                str(report.get("best_variant") or ""),
                json.dumps(report, ensure_ascii=False, default=str),
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)
    finally:
        conn.close()
