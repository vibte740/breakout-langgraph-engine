"""Dedicated SQLite Strategy Brain & Registry Database.

Acts as the central reference brain for:
  * Active strategy control & multi-hour A/B test window (`strategy_brain_control`)
  * Structured strategy definitions & isolated runtime metrics (`strategies`)
  * Sub-agent role, model-tier, and table reference map (`sub_agent_references`)
  * Atomic switch & A/B snapshot audit trail (`strategy_switch_audit`)

Keeps Qdrant strictly for vector RAG workloads while providing WAL-safe,
foreign-key-enforced SQLite persistence with last-valid-snapshot fallback so
transient DB locks never crash scan or evaluation ticks.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable

try:
    from loguru import logger
except Exception:  # pragma: no cover - fallback when loguru is unavailable
    import logging

    logger = logging.getLogger(__name__)

UTC3_TZ = timezone(timedelta(hours=3))

VALID_EXECUTION_MODES = frozenset({"SINGLE_ACTIVE", "AB_TEST_WINDOW"})
VALID_STRATEGY_STATUSES = frozenset({"ACTIVE", "STANDBY", "STOPPED", "SELF_PAUSED_AUDIT"})
VALID_EXECUTION_MODES = frozenset({"SINGLE_ACTIVE", "AB_TEST_WINDOW", "PARALLEL_ISOLATED"})

DEFAULT_BASELINE_STRATEGY_ID = "strategy_baseline"
PULSE15_STRATEGY_ID = "pulse15_scalp_guard"
STRATEGY_B_ID = "strategy_b"
STRATEGY_D_ID = "strategy_d"
TIMED_POSITIVE_PNL_EXIT = "TIMED_POSITIVE_PNL_EXIT"
DEPRECATED_BY_STRATEGY_D_REASON = "deprecated_replaced_by_strategy_d"


def now_utc3_iso(now_utc: datetime | None = None) -> str:
    """Return ISO-8601 timestamp normalized to UTC+3 (Europe/Istanbul)."""
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(UTC3_TZ).isoformat(timespec="seconds")


def default_pulse15_config() -> dict[str, Any]:
    """Default configuration payload for ``pulse15_scalp_guard``."""
    return {
        "strategy_id": PULSE15_STRATEGY_ID,
        "timeframe": "15m",
        "htf_timeframes": ["1h", "4h"],
        "leverage": 5,
        "margin_mode": "isolated",
        "margin_usdt": 20.0,
        "max_balance_margin_fraction": 0.35,
        "prefer_limit_orders": True,
        "post_only_entries": True,
        "allow_market_fallback": True,
        "maker_fee_rate": 0.0002,
        "taker_fee_rate": 0.0005,
        "allow_counter_htf": False,
        "counter_htf_min_volume_ratio": 1.8,
        "counter_htf_min_momentum_score": 0.80,
        "min_atr_pct": 0.0035,
        "max_atr_pct": 0.045,
        "min_volume_ratio": 1.20,
        "min_momentum_score": 0.55,
        "max_extension_atr": 2.2,
        "min_sl_roi": 0.05,
        "max_sl_roi": 0.06,
        "sl_structure_buffer_pct": 0.001,
        "tp1_roi": 0.09,
        "tp1_close_pct": 0.50,
        "tp2_roi": 0.15,
        "tp2_close_pct": 0.50,
        "be_activation_roi": 0.06,
        "be_after_tp1": True,
        "be_fee_buffer_roi": 0.006,
        "trailing_activation_roi": 0.08,
        "trailing_after_tp1": True,
        "trailing_step_roi": 0.03,
        "max_stagnation_bars": 5,
        "max_stagnation_minutes": 75,
        "stagnation_min_roi": 0.04,
        "max_bars_in_trade": 8,
        "max_minutes_in_trade": 120,
        "choch_require_close": True,
        "choch_cut_drawdown_roi": -0.015,
        "cooldown_minutes": 15,
        "sub_agent_overrides": {
            "strategy_agent": {"timeframe": "15m", "require_htf_bias": True},
            "guardian_agent": {"enforce_timers": True, "enforce_choch_guard": True},
        },
    }


def default_strategy_b_config() -> dict[str, Any]:
    """Default configuration payload for ``strategy_b`` with Timed Positive-PnL Exit Guard."""
    cfg = default_pulse15_config()
    cfg.update(
        {
            "strategy_id": STRATEGY_B_ID,
            "allowed_sides": ["LONG", "SHORT"],
            "timed_positive_exit_enabled": True,
            "timed_positive_max_minutes": 45.0,
            "timed_positive_max_bars": 3,
            "timed_positive_min_pnl_usdt": 0.05,
        }
    )
    return cfg


def evaluate_timed_positive_pnl_exit(
    *,
    strategy_config: dict[str, Any] | None,
    elapsed_minutes: float,
    pnl_usdt: float,
    bars_in_trade: int = 0,
    broker: str = "",
    symbol: str = "",
    strategy_id: str = STRATEGY_B_ID,
    now_utc: datetime | None = None,
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    """Evaluate dual-condition Timed Positive-PnL Exit (elapsed time AND positive PnL).

    ``elapsed_seconds`` (optional) overrides ``elapsed_minutes`` for micro-scalps and
    ``timed_positive_seconds`` in the config overrides ``timed_positive_max_minutes``.

    Safety rules:
      * If time threshold is met BUT ``pnl_usdt <= 0`` (or ``< min_pnl_usdt``), do NOT trigger.
      * If ``pnl_usdt > 0`` BEFORE time threshold is met, do NOT trigger (let trade run to TP).
    """
    cfg = strategy_config if isinstance(strategy_config, dict) else {}
    ts = now_utc3_iso(now_utc)
    if elapsed_seconds is not None:
        elapsed_minutes = float(elapsed_seconds) / 60.0
    if not bool(cfg.get("timed_positive_exit_enabled", False)):
        return {
            "triggered": False,
            "exit_reason": None,
            "elapsed_minutes": float(elapsed_minutes),
            "pnl_usdt": float(pnl_usdt),
            "timestamp_utc3": ts,
        }

    max_min = float(cfg.get("timed_positive_max_minutes", 45.0) or 45.0)
    if cfg.get("timed_positive_seconds"):
        max_min = float(cfg["timed_positive_seconds"]) / 60.0
    max_bars = int(cfg.get("timed_positive_max_bars", 0) or 0)
    min_pnl = max(0.0, float(cfg.get("timed_positive_min_pnl_usdt", 0.05) or 0.0))

    time_reached = (float(elapsed_minutes) >= max_min) or (
        max_bars > 0 and int(bars_in_trade) >= max_bars
    )
    pnl_val = float(pnl_usdt)
    pnl_positive = (pnl_val > 0.0) and (pnl_val >= min_pnl)

    if time_reached and pnl_positive:
        logger.info(
            "TIMED_POSITIVE_EXIT | Strategy={} | {} | {} | Held={:.1f}m | PnL=+{:.4f} USDT | ts={}",
            strategy_id,
            str(broker or "LIVE").upper(),
            str(symbol or ""),
            float(elapsed_minutes),
            pnl_val,
            ts,
        )
        return {
            "triggered": True,
            "exit_reason": TIMED_POSITIVE_PNL_EXIT,
            "strategy_id": strategy_id,
            "elapsed_minutes": round(float(elapsed_minutes), 2),
            "pnl_usdt": round(pnl_val, 6),
            "reduce_only": True,
            "cancel_leftover_orders": True,
            "timestamp_utc3": ts,
        }

    return {
        "triggered": False,
        "exit_reason": None,
        "elapsed_minutes": round(float(elapsed_minutes), 2),
        "pnl_usdt": round(pnl_val, 6),
        "timestamp_utc3": ts,
    }


# Non-negotiable system-wide hard position timeout (LIVE + DEMO, all venues).
SCALP_STAGNATION_EXIT_SECONDS = 1500.0   # >= 25m anti-consolidation timer
SCALP_MAX_HOLD_SECONDS = 60.0            # hard 60s ceiling: no position ever held longer
SCALP_INSTANT_EXIT_MIN_ROI_PCT = 0.01    # instant exit trigger: ROI >= +0.01%
SCALP_INSTANT_EXIT_MIN_PNL_USDT = 0.01   # ... or net PnL >= +0.01 USDT
SCALP_BREAKEVEN_TARGET_ROI = 0.008       # fee-covered breakeven (+0.8% ROI at 5x)

SCALP_CONSOLIDATION_EXIT = "SCALP_CONSOLIDATION_EXIT_PLUS_0.01_ROI"
MAX_1H_TIMER_POSITIVE_EXIT = "MAX_1H_TIMER_POSITIVE_EXIT"
POST_1H_BREAKEVEN_HUNT_GUARD = "POST_1H_BREAKEVEN_HUNT_GUARD"
MAX_POSITION_HOLD_60S_EXIT = "MAX_POSITION_HOLD_60S_EXIT"


def evaluate_hold_cap_exit(
    *,
    age_seconds: float,
    roi_pct: float,
    pnl_usdt: float,
    current_sl_roi: float | None = None,
    stagnation_seconds: float = SCALP_STAGNATION_EXIT_SECONDS,
    max_hold_seconds: float = SCALP_MAX_HOLD_SECONDS,
    min_roi_pct: float = SCALP_INSTANT_EXIT_MIN_ROI_PCT,
    min_pnl_usdt: float = SCALP_INSTANT_EXIT_MIN_PNL_USDT,
    breakeven_target_roi: float = SCALP_BREAKEVEN_TARGET_ROI,
) -> dict[str, Any]:
    """Non-negotiable 60-second hard position timeout (LIVE + DEMO).

    Every position is force-closed once ``age_seconds >= max_hold_seconds``
    (default and maximum ``60``), regardless of profit, loss or breakeven.
    The 25-minute stagnation rule remains available only when an explicit
    larger cap is supplied by an older caller.

    Returns ``{"triggered": bool, "rule": str, "zone": str, "exit_reason": str,
    "sl_target_roi": float | None, "reason": str}``.  ``triggered=False``
    means the position stays under its normal strategy rules.
    """
    age = max(0.0, float(age_seconds or 0.0))
    roi = float(roi_pct or 0.0)
    pnl = float(pnl_usdt or 0.0)
    held_min = age / 60.0
    out = {
        "triggered": False,
        "rule": "",
        "zone": "",
        "exit_reason": None,
        "sl_target_roi": None,
        "age_seconds": round(age, 1),
        "roi_pct": round(roi, 4),
        "pnl_usdt": round(pnl, 6),
    }

    # 1. Unbreakable hard ceiling: default and maximum 60 seconds.
    cap = max(1.0, min(60.0, float(max_hold_seconds or SCALP_MAX_HOLD_SECONDS)))
    if age >= cap:
        out.update(
            triggered=True,
            rule="max_hold_hard_close",
            zone="MAX_POSITION_HOLD_60S_EXIT",
            exit_reason=MAX_POSITION_HOLD_60S_EXIT,
            reason=(
                f"[POSITION_TIMEOUT_60S_CLOSED] Held={age:.1f}s >= {cap:.0f}s hard cap | "
                f"ROI={roi:+.2f}% | PnL={pnl:+.4f} USDT | instant reduce_only market close, "
                "leftover SL/TP cancelled"
            ),
        )
        return out

    # 2. Anti-consolidation stagnation timer (only reachable with a >25m cap).
    if (
        age >= max(60.0, float(stagnation_seconds or SCALP_STAGNATION_EXIT_SECONDS))
        and (roi >= float(min_roi_pct) or pnl > 0.0)
    ):
        out.update(
            triggered=True,
            rule="stagnation_positive",
            zone="SCALP_CONSOLIDATION_EXIT",
            exit_reason=SCALP_CONSOLIDATION_EXIT,
            reason=(
                f"SCALP_CONSOLIDATION_EXIT_PLUS_0.01_ROI | Held={held_min:.1f}m | "
                f"ROI={roi:+.2f}% | PnL={pnl:+.4f} USDT | stagnation exit before a "
                "stop-hunt reversal (reduce_only close, leftover SL/TP cancelled)"
            ),
        )
        return out

    return out


def default_baseline_config() -> dict[str, Any]:
    """Default configuration payload for ``strategy_baseline``."""
    return {
        "strategy_id": DEFAULT_BASELINE_STRATEGY_ID,
        "timeframe": "15m",
        "leverage": 5,
        "margin_mode": "isolated",
        "margin_usdt": 6.0,
        "sl_roi_min": 0.088,
        "sl_roi_max": 0.088,
        "tp1_roi": 0.08,
        "tp2_roi": 0.12,
        "tp1_close_pct": 0.60,
        "tp2_close_pct": 0.40,
        "cooldown_minutes": 15,
        "allowed_sides": ["LONG", "SHORT"],
        "sub_agent_overrides": {},
    }


DEFAULT_SUB_AGENT_REFERENCES: tuple[dict[str, Any], ...] = (
    {
        "agent_name": "market_agent",
        "enabled": 1,
        "model_tier": "deepseek-chat",
        "reads_from_table": "strategies",
        "role_scope": {
            "reads": ["timeframe", "htf_timeframes", "min_atr_pct", "min_volume_ratio"],
            "permissions": ["fetch_market_data", "compute_regime", "rank_candidates"],
        },
    },
    {
        "agent_name": "strategy_agent",
        "enabled": 1,
        "model_tier": "deepseek-chat",
        "reads_from_table": "strategies",
        "role_scope": {
            "reads": ["config_json", "status"],
            "permissions": ["evaluate_entry", "evaluate_exit", "emit_signal"],
        },
    },
    {
        "agent_name": "backtest_rag_agent",
        "enabled": 1,
        "model_tier": "deepseek-reasoner",
        "reads_from_table": "strategies",
        "role_scope": {
            "reads": ["config_json", "trades_count", "net_pnl_usdt"],
            "permissions": ["query_qdrant_rag", "score_setup_expectancy"],
        },
    },
    {
        "agent_name": "risk_auditor",
        "enabled": 1,
        "model_tier": "deepseek-chat",
        "reads_from_table": "strategy_brain_control",
        "role_scope": {
            "reads": ["active_strategy_id", "execution_mode", "max_sl_roi", "leverage", "margin_usdt"],
            "permissions": ["approve_or_veto_entry", "enforce_stopped_strategy_block"],
        },
    },
    {
        "agent_name": "guardian_agent",
        "enabled": 1,
        "model_tier": "deepseek-chat",
        "reads_from_table": "strategies",
        "role_scope": {
            "reads": ["tp1_roi", "tp2_roi", "be_activation_roi", "trailing_activation_roi", "timers", "choch"],
            "permissions": ["manage_open_positions", "update_reduce_only_sl_tp", "execute_protective_exit"],
        },
    },
    {
        "agent_name": "trading_intelligence_core",
        "enabled": 1,
        "model_tier": "deepseek-reasoner",
        "reads_from_table": "sub_agent_references",
        "role_scope": {
            "reads": ["control", "active_strategy", "sub_agent_references"],
            "permissions": ["orchestrate_sub_agents", "record_ab_metrics", "audit_switches"],
        },
    },
)


def resolve_strategy_brain_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = str(os.getenv("STRATEGY_BRAIN_DB_PATH", "") or "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "strategy_brain.sqlite"


class StrategyBrainDB:
    """Thread-safe SQLite Strategy Brain with WAL mode and snapshot fallback."""

    def __init__(self, db_path: str | Path | None = None, *, auto_init: bool = True) -> None:
        self.db_path = resolve_strategy_brain_db_path(db_path)
        self._lock = threading.RLock()
        self._last_snapshot: dict[str, Any] | None = None
        self._switch_callbacks: list[Callable[[str | None, str, str], None]] = []
        if auto_init:
            self.init_db()
            self.seed_baseline()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def register_switch_callback(self, callback: Callable[[str | None, str, str], None]) -> None:
        """Register a callback invoked as ``callback(old_id, new_id, mode)`` after a switch."""
        with self._lock:
            if callback not in self._switch_callbacks:
                self._switch_callbacks.append(callback)

    def init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS strategies (
                        strategy_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'STANDBY'
                            CHECK (status IN ('ACTIVE', 'STANDBY', 'STOPPED', 'SELF_PAUSED_AUDIT')),
                        config_json TEXT NOT NULL DEFAULT '{}',
                        is_ab_candidate INTEGER NOT NULL DEFAULT 0 CHECK (is_ab_candidate IN (0, 1)),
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

                    CREATE TABLE IF NOT EXISTS strategy_brain_control (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        execution_mode TEXT NOT NULL DEFAULT 'SINGLE_ACTIVE'
                            CHECK (execution_mode IN ('SINGLE_ACTIVE', 'AB_TEST_WINDOW', 'PARALLEL_ISOLATED')),
                        active_strategy_id TEXT REFERENCES strategies(strategy_id),
                        ab_window_hours REAL,
                        ab_started_at_utc3 TEXT,
                        ab_ends_at_utc3 TEXT,
                        updated_at_utc3 TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS sub_agent_references (
                        agent_name TEXT PRIMARY KEY,
                        enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
                        model_tier TEXT NOT NULL,
                        reads_from_table TEXT NOT NULL
                            CHECK (reads_from_table IN ('strategies', 'strategy_brain_control', 'sub_agent_references')),
                        role_scope_json TEXT NOT NULL DEFAULT '{}'
                    );

                    CREATE TABLE IF NOT EXISTS micro_switch_state (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        last_switch_ts REAL NOT NULL DEFAULT 0,
                        last_reason TEXT,
                        cooldown_until REAL NOT NULL DEFAULT 0,
                        last_decision_json TEXT NOT NULL DEFAULT '{}'
                    );

                    CREATE TABLE IF NOT EXISTS strategy_switch_audit (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        switched_at_utc3 TEXT NOT NULL,
                        from_strategy_id TEXT,
                        to_strategy_id TEXT NOT NULL,
                        execution_mode TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        snapshot_json TEXT NOT NULL DEFAULT '{}'
                    );
                    """
                )
                # Ensure backward-compatible migration if exit_reasons_json wasn't present
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(strategies)").fetchall()}
                if "exit_reasons_json" not in cols:
                    conn.execute("ALTER TABLE strategies ADD COLUMN exit_reasons_json TEXT NOT NULL DEFAULT '{}';")
            finally:
                conn.close()
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled():
            self.enforce_strategy_d_exclusive()

    def seed_baseline(self) -> None:
        """Idempotently seed baseline strategy, Pulse15_Scalp_Guard candidate, control row, and sub-agents."""
        ts = now_utc3_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                existing = conn.execute("SELECT COUNT(*) AS cnt FROM strategies").fetchone()["cnt"]
                if existing == 0:
                    conn.execute(
                        """
                        INSERT INTO strategies (
                            strategy_id, display_name, status, config_json, is_ab_candidate,
                            started_at_utc3, updated_at_utc3
                        ) VALUES (?, ?, 'ACTIVE', ?, 1, ?, ?)
                        """,
                        (
                            DEFAULT_BASELINE_STRATEGY_ID,
                            "Baseline Multi-Broker Momentum",
                            json.dumps(default_baseline_config(), sort_keys=True),
                            ts,
                            ts,
                        ),
                    )
                # Always ensure pulse15_scalp_guard & strategy_b are registered (non-destructive)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO strategies (
                        strategy_id, display_name, status, config_json, is_ab_candidate, updated_at_utc3
                    ) VALUES (?, ?, 'STANDBY', ?, 1, ?)
                    """,
                    (
                        PULSE15_STRATEGY_ID,
                        "Pulse15_Scalp_Guard",
                        json.dumps(default_pulse15_config(), sort_keys=True),
                        ts,
                    ),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO strategies (
                        strategy_id, display_name, status, config_json, is_ab_candidate, updated_at_utc3
                    ) VALUES (?, ?, 'STANDBY', ?, 1, ?)
                    """,
                    (
                        STRATEGY_B_ID,
                        "Strategy B (Timed Positive-PnL Guard)",
                        json.dumps(default_strategy_b_config(), sort_keys=True),
                        ts,
                    ),
                )
                ctrl = conn.execute("SELECT id FROM strategy_brain_control WHERE id = 1").fetchone()
                if ctrl is None:
                    active_row = conn.execute(
                        "SELECT strategy_id FROM strategies WHERE status = 'ACTIVE' LIMIT 1"
                    ).fetchone()
                    active_id = (
                        active_row["strategy_id"] if active_row is not None else DEFAULT_BASELINE_STRATEGY_ID
                    )
                    conn.execute(
                        """
                        INSERT INTO strategy_brain_control (
                            id, execution_mode, active_strategy_id, ab_window_hours,
                            ab_started_at_utc3, ab_ends_at_utc3, updated_at_utc3
                        ) VALUES (1, 'SINGLE_ACTIVE', ?, NULL, NULL, NULL, ?)
                        """,
                        (active_id, ts),
                    )
                for ref in DEFAULT_SUB_AGENT_REFERENCES:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO sub_agent_references (
                            agent_name, enabled, model_tier, reads_from_table, role_scope_json
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            ref["agent_name"],
                            int(ref["enabled"]),
                            ref["model_tier"],
                            ref["reads_from_table"],
                            json.dumps(ref["role_scope"], sort_keys=True),
                        ),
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
        self._migrate_parallel_isolated()
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled():
            self.enforce_strategy_d_exclusive()
            return
        self.get_brain_snapshot()

    def _migrate_parallel_isolated(self) -> None:
        """Rebuild legacy tables whose CHECK constraints predate the parallel
        architecture (``PARALLEL_ISOLATED`` execution mode + ``SELF_PAUSED_AUDIT``
        strategy status).  SQLite CHECKs are baked into the table DDL, so the
        widen is an introspected, FK-safe, idempotent rebuild (create new ->
        copy -> drop old -> rename)."""
        import re as _re

        with self._lock:
            conn = self._connect()
            try:
                # --- strategies: widen status CHECK --------------------------
                srow = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='strategies'"
                ).fetchone()
                if srow is not None and "SELF_PAUSED_AUDIT" not in str(srow["sql"] or ""):
                    ddl = str(srow["sql"] or "")
                    ddl_new = _re.sub(
                        r"CHECK \(status IN \('ACTIVE', 'STANDBY', 'STOPPED'\)\)",
                        "CHECK (status IN ('ACTIVE', 'STANDBY', 'STOPPED', 'SELF_PAUSED_AUDIT'))",
                        ddl,
                        count=1,
                    )
                    ddl_new = _re.sub(
                        r"CREATE TABLE\s+strategies\s*\(",
                        "CREATE TABLE strategies_new (",
                        ddl_new,
                        count=1,
                    )
                    cols = [r["name"] for r in conn.execute("PRAGMA table_info(strategies)")]
                    col_list = ", ".join(cols)
                    conn.execute("PRAGMA foreign_keys=OFF;")
                    conn.execute("DROP TABLE IF EXISTS strategies_new;")  # recover orphans
                    conn.execute(ddl_new)
                    conn.execute(f"INSERT INTO strategies_new ({col_list}) SELECT {col_list} FROM strategies;")
                    conn.execute("DROP TABLE strategies;")
                    conn.execute("ALTER TABLE strategies_new RENAME TO strategies;")
                    conn.execute("PRAGMA foreign_keys=ON;")
                    logger.info("STRATEGY_BRAIN_MIGRATED | strategies -> SELF_PAUSED_AUDIT aware")

                # --- strategy_brain_control: widen execution_mode CHECK ------
                crow = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='strategy_brain_control'"
                ).fetchone()
                if crow is not None and "PARALLEL_ISOLATED" not in str(crow["sql"] or ""):
                    ddl = str(crow["sql"] or "")
                    ddl_new = _re.sub(
                        r"CHECK \(execution_mode IN \('SINGLE_ACTIVE', 'AB_TEST_WINDOW'\)\)",
                        "CHECK (execution_mode IN ('SINGLE_ACTIVE', 'AB_TEST_WINDOW', 'PARALLEL_ISOLATED'))",
                        ddl,
                        count=1,
                    )
                    ddl_new = _re.sub(
                        r"CREATE TABLE\s+strategy_brain_control\s*\(",
                        "CREATE TABLE strategy_brain_control_new (",
                        ddl_new,
                        count=1,
                    )
                    cols = [r["name"] for r in conn.execute("PRAGMA table_info(strategy_brain_control)")]
                    col_list = ", ".join(cols)
                    conn.execute("PRAGMA foreign_keys=OFF;")
                    conn.execute("DROP TABLE IF EXISTS strategy_brain_control_new;")
                    conn.execute(ddl_new)
                    conn.execute(
                        f"INSERT INTO strategy_brain_control_new ({col_list}) "
                        f"SELECT {col_list} FROM strategy_brain_control;"
                    )
                    conn.execute("DROP TABLE strategy_brain_control;")
                    conn.execute("ALTER TABLE strategy_brain_control_new RENAME TO strategy_brain_control;")
                    conn.execute("PRAGMA foreign_keys=ON;")
                    logger.info("STRATEGY_BRAIN_MIGRATED | strategy_brain_control -> PARALLEL_ISOLATED aware")
            except Exception:
                raise
            finally:
                try:
                    conn.execute("PRAGMA foreign_keys=ON;")
                except Exception:
                    pass
                conn.close()

    def register_strategy(
        self,
        strategy_id: str,
        display_name: str,
        config: dict[str, Any],
        *,
        status: str = "STANDBY",
        is_ab_candidate: bool = True,
        reset_metrics: bool = False,
        notify_change: bool = True,
    ) -> dict[str, Any]:
        sid = str(strategy_id or "").strip()
        if not sid:
            raise ValueError("strategy_id is required")
        st = str(status or "STANDBY").strip().upper()
        if st not in VALID_STRATEGY_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        ts = now_utc3_iso()
        cfg_json = json.dumps(config or {}, sort_keys=True)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                existing = conn.execute(
                    "SELECT strategy_id, status, config_json FROM strategies "
                    "WHERE strategy_id = ?",
                    (sid,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO strategies (
                            strategy_id, display_name, status, config_json, is_ab_candidate,
                            started_at_utc3, updated_at_utc3
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sid,
                            str(display_name or sid),
                            st,
                            cfg_json,
                            1 if is_ab_candidate else 0,
                            ts if st == "ACTIVE" else None,
                            ts,
                        ),
                    )
                elif reset_metrics:
                    conn.execute(
                        """
                        UPDATE strategies
                        SET display_name = ?, status = ?, config_json = ?, is_ab_candidate = ?,
                            trades_count = 0, wins = 0, losses = 0,
                            gross_pnl_usdt = 0.0, net_pnl_usdt = 0.0, fees_usdt = 0.0,
                            max_drawdown_usdt = 0.0, exit_reasons_json = '{}',
                            updated_at_utc3 = ?
                        WHERE strategy_id = ?
                        """,
                        (str(display_name or sid), st, cfg_json, 1 if is_ab_candidate else 0, ts, sid),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE strategies
                        SET display_name = ?, status = ?, config_json = ?, is_ab_candidate = ?,
                            updated_at_utc3 = ?
                        WHERE strategy_id = ?
                        """,
                        (str(display_name or sid), st, cfg_json, 1 if is_ab_candidate else 0, ts, sid),
                    )
                if st == "ACTIVE":
                    conn.execute(
                        """
                        UPDATE strategy_brain_control
                        SET active_strategy_id = ?, updated_at_utc3 = ?
                        WHERE id = 1
                        """,
                        (sid, ts),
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
        self.get_brain_snapshot()
        if notify_change:
            try:
                from services.system_change_alerts import (
                    build_param_diff,
                    notify_system_change,
                )

                prev_status = str(existing["status"] or "") if existing is not None else None
                try:
                    prev_cfg = (
                        json.loads(existing["config_json"] or "{}")
                        if existing is not None
                        else {}
                    )
                except Exception:
                    prev_cfg = {}
                new_cfg = dict(config or {})
                behaviour_changed = (
                    prev_status is not None
                    and (prev_status != st or prev_cfg != new_cfg)
                ) or (prev_status is None and st == "ACTIVE")
                if behaviour_changed:
                    notify_system_change(
                        event_type=(
                            "STRATEGY_REGISTERED_ACTIVE"
                            if prev_status is None
                            else "STRATEGY_CONFIG_UPDATED"
                        ),
                        trigger_source="Strategy Brain Registry",
                        old_strategy=sid if prev_status else "n/a",
                        new_strategy=sid,
                        status=st,
                        impact_summary=(
                            f"Strategy {sid} is now {st}; behaviour changes only "
                            "for new entries, open positions keep Guardian SL/TP."
                        ),
                        param_diff=build_param_diff(prev_cfg, new_cfg, max_items=24),
                        reason=(
                            f"Strategy registry {('created' if prev_status is None else 'updated')} "
                            f"with status {st}."
                        ),
                        metadata={"display_name": display_name, "prior_status": prev_status},
                    )
            except Exception as exc:  # pragma: no cover - never block registration
                logger.debug("strategy registration change alert skipped: %s", exc)

        try:
            from services.system_change_alerts import notify_panel_strategy_change

            notify_panel_strategy_change(
                active_strategy_id=sid if st == "ACTIVE" else "",
                from_strategy_id=None,
                reason=f"strategy registry {('created' if existing is None else 'updated')} (status={st})",
                event_type=(
                    "STRATEGY_REGISTERED_ACTIVE" if st == "ACTIVE" else "STRATEGY_REGISTRY_UPDATED"
                ),
                source="strategy_brain_db.register_strategy",
            )
        except Exception as exc:  # pragma: no cover - never block registration
            logger.debug("panel strategy registration ping skipped: %s", exc)
        return self.get_strategy(sid) or {}

    # ------------------------------------------------------------------ #
    # Micro-scalp (strategy_a/b/c) registration + router state
    # ------------------------------------------------------------------ #
    def register_micro_scalp_strategies(
        self,
        *,
        start_strategy_id: str = "strategy_c",
        force: bool = False,
    ) -> dict[str, Any]:
        """Idempotently register ``strategy_a/b/c`` micro-scalpers.

        First run archives the previous ``strategy_b`` / ``strategy_c`` rows (with their
        stats) as ``legacy_strategy_b`` / ``legacy_strategy_c`` (STOPPED) and activates
        ``start_strategy_id``. Later runs only refresh configs and keep live stats / status.
        """
        from services.micro_scalp_strategies import DEFAULT_CONFIGS
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled():
            summary = self.enforce_strategy_d_exclusive()
            return {"migrated": False, "locked": True, "active_strategy_id": summary.get("active_strategy_id")}

        ts = now_utc3_iso()
        migrated = False
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                rows = {
                    r["strategy_id"]: r
                    for r in conn.execute("SELECT * FROM strategies").fetchall()
                }

                def _is_micro(r: sqlite3.Row | None) -> bool:
                    if r is None:
                        return False
                    try:
                        return bool(json.loads(r["config_json"] or "{}").get("micro_scalp"))
                    except Exception:
                        return False

                need = force or not all(_is_micro(rows.get(k)) for k in DEFAULT_CONFIGS)
                if need:
                    for sid in ("strategy_b", "strategy_c"):
                        old = rows.get(sid)
                        if old is not None and not _is_micro(old):
                            legacy = f"legacy_{sid}"
                            if legacy not in rows:
                                conn.execute(
                                    """
                                    INSERT INTO strategies (
                                        strategy_id, display_name, status, config_json, is_ab_candidate,
                                        trades_count, wins, losses, gross_pnl_usdt, net_pnl_usdt, fees_usdt,
                                        max_drawdown_usdt, exit_reasons_json, started_at_utc3, stopped_at_utc3,
                                        stop_reason, updated_at_utc3
                                    ) VALUES (?, ?, 'STOPPED', ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        legacy, f"[legacy] {old['display_name']}", old["config_json"],
                                        old["trades_count"], old["wins"], old["losses"],
                                        old["gross_pnl_usdt"], old["net_pnl_usdt"], old["fees_usdt"],
                                        old["max_drawdown_usdt"], old["exit_reasons_json"],
                                        old["started_at_utc3"], ts,
                                        "archived: replaced by micro-scalp " + sid, ts,
                                    ),
                                )
                    prev_active = conn.execute(
                        "SELECT active_strategy_id FROM strategy_brain_control WHERE id = 1"
                    ).fetchone()
                    prev_active_id = prev_active["active_strategy_id"] if prev_active else None
                    for sid, factory in DEFAULT_CONFIGS.items():
                        cfg = factory()
                        status = "ACTIVE" if sid == start_strategy_id else "STANDBY"
                        if rows.get(sid) is None:
                            conn.execute(
                                """INSERT INTO strategies (strategy_id, display_name, status, config_json,
                                   is_ab_candidate, started_at_utc3, updated_at_utc3)
                                   VALUES (?, ?, ?, ?, 1, ?, ?)""",
                                (sid, cfg["display_name"], status, json.dumps(cfg, sort_keys=True),
                                 ts if status == "ACTIVE" else None, ts),
                            )
                        else:
                            conn.execute(
                                """UPDATE strategies SET display_name = ?, status = ?, config_json = ?,
                                   is_ab_candidate = 1, trades_count = 0, wins = 0, losses = 0,
                                   gross_pnl_usdt = 0.0, net_pnl_usdt = 0.0, fees_usdt = 0.0,
                                   max_drawdown_usdt = 0.0, exit_reasons_json = '{}',
                                   started_at_utc3 = ?, stopped_at_utc3 = NULL, stop_reason = NULL,
                                   updated_at_utc3 = ? WHERE strategy_id = ?""",
                                (cfg["display_name"], status, json.dumps(cfg, sort_keys=True),
                                 ts if status == "ACTIVE" else None, ts, sid),
                            )
                    if prev_active_id and prev_active_id not in DEFAULT_CONFIGS:
                        conn.execute(
                            "UPDATE strategies SET status = 'STOPPED', stopped_at_utc3 = ?, stop_reason = ?, "
                            "updated_at_utc3 = ? WHERE strategy_id = ? AND status = 'ACTIVE'",
                            (ts, "micro-scalp migration", ts, prev_active_id),
                        )
                    conn.execute(
                        "UPDATE strategy_brain_control SET execution_mode = 'SINGLE_ACTIVE', "
                        "active_strategy_id = ?, ab_window_hours = NULL, ab_started_at_utc3 = NULL, "
                        "ab_ends_at_utc3 = NULL, updated_at_utc3 = ? WHERE id = 1",
                        (start_strategy_id, ts),
                    )
                    conn.execute(
                        """INSERT INTO strategy_switch_audit (switched_at_utc3, from_strategy_id,
                           to_strategy_id, execution_mode, reason, snapshot_json)
                           VALUES (?, ?, ?, 'SINGLE_ACTIVE', ?, '{}')""",
                        (ts, prev_active_id, start_strategy_id,
                         "micro-scalp registration: legacy strategy_b/c archived"),
                    )
                    migrated = True
                else:
                    # refresh params only (keeps stats + status)
                    for sid, factory in DEFAULT_CONFIGS.items():
                        cfg = factory()
                        conn.execute(
                            "UPDATE strategies SET config_json = ?, display_name = ?, updated_at_utc3 = ? "
                            "WHERE strategy_id = ?",
                            (json.dumps(cfg, sort_keys=True), cfg["display_name"], ts, sid),
                        )
                self._upsert_strategy_d_row(conn, ts=ts)
                conn.execute(
                    "INSERT OR IGNORE INTO micro_switch_state (id, last_switch_ts, last_reason, cooldown_until) "
                    "VALUES (1, ?, ?, 0)",
                    (datetime.now(timezone.utc).timestamp() if migrated else 0.0,
                     "registration" if migrated else None),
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
        snap = self.get_brain_snapshot()
        logger.info("MICRO_STRATEGIES_REGISTERED | migrated={} active={}", migrated, snap.get("active_strategy_id"))
        return {"migrated": migrated, "active_strategy_id": snap.get("active_strategy_id")}

    @staticmethod
    def _upsert_strategy_d_row(conn: sqlite3.Connection, *, ts: str) -> None:
        from services.strategy_d_scalper import (
            STRATEGY_D_DISPLAY_NAME,
            STRATEGY_D_ID as _SD_ID,
            default_strategy_d_config,
        )

        d_cfg = default_strategy_d_config()
        d_json = json.dumps(d_cfg, sort_keys=True)
        existing = conn.execute(
            "SELECT strategy_id FROM strategies WHERE strategy_id = ?",
            (_SD_ID,),
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO strategies (
                    strategy_id, display_name, status, config_json, is_ab_candidate,
                    started_at_utc3, updated_at_utc3
                ) VALUES (?, ?, 'STANDBY', ?, 1, NULL, ?)
                """,
                (_SD_ID, STRATEGY_D_DISPLAY_NAME, d_json, ts),
            )
        else:
            conn.execute(
                "UPDATE strategies SET display_name = ?, config_json = ?, is_ab_candidate = 1, "
                "updated_at_utc3 = ? WHERE strategy_id = ?",
                (STRATEGY_D_DISPLAY_NAME, d_json, ts, _SD_ID),
            )

    def ensure_strategy_d_registered(self) -> dict[str, Any]:
        """Idempotently register Strategy D (1m Pure Momentum Scalper) in SQLite."""
        ts = now_utc3_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                self._upsert_strategy_d_row(conn, ts=ts)
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
        return self.get_strategy(STRATEGY_D_ID) or {}

    def enforce_strategy_d_exclusive(self) -> dict[str, Any]:
        """Atomically lock SQLite control and strategies so ONLY ``strategy_d`` is ACTIVE."""
        ts = now_utc3_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                self._upsert_strategy_d_row(conn, ts=ts)
                conn.execute(
                    """
                    UPDATE strategies
                    SET status = 'ACTIVE',
                        started_at_utc3 = COALESCE(started_at_utc3, ?),
                        stopped_at_utc3 = NULL,
                        stop_reason = NULL,
                        updated_at_utc3 = ?
                    WHERE strategy_id = ?
                    """,
                    (ts, ts, STRATEGY_D_ID),
                )
                stop_cur = conn.execute(
                    """
                    UPDATE strategies
                    SET status = 'STOPPED',
                        stop_reason = ?,
                        stopped_at_utc3 = COALESCE(stopped_at_utc3, ?),
                        updated_at_utc3 = ?
                    WHERE strategy_id != ?
                    """,
                    (DEPRECATED_BY_STRATEGY_D_REASON, ts, ts, STRATEGY_D_ID),
                )
                stopped_count = int(stop_cur.rowcount or 0)
                ctrl = conn.execute(
                    "SELECT execution_mode, active_strategy_id FROM strategy_brain_control WHERE id = 1"
                ).fetchone()
                prev_mode = str(ctrl["execution_mode"]) if ctrl is not None else ""
                prev_active = str(ctrl["active_strategy_id"] or "") if ctrl is not None else ""
                if ctrl is None:
                    conn.execute(
                        """
                        INSERT INTO strategy_brain_control (
                            id, execution_mode, active_strategy_id, ab_window_hours,
                            ab_started_at_utc3, ab_ends_at_utc3, updated_at_utc3
                        ) VALUES (1, 'SINGLE_ACTIVE', ?, NULL, NULL, NULL, ?)
                        """,
                        (STRATEGY_D_ID, ts),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE strategy_brain_control
                        SET execution_mode = 'SINGLE_ACTIVE',
                            active_strategy_id = ?,
                            ab_window_hours = NULL,
                            ab_started_at_utc3 = NULL,
                            ab_ends_at_utc3 = NULL,
                            updated_at_utc3 = ?
                        WHERE id = 1
                        """,
                        (STRATEGY_D_ID, ts),
                    )
                if prev_active != STRATEGY_D_ID or prev_mode != "SINGLE_ACTIVE":
                    conn.execute(
                        """
                        INSERT INTO strategy_switch_audit (
                            switched_at_utc3, from_strategy_id, to_strategy_id,
                            execution_mode, reason, snapshot_json
                        ) VALUES (?, ?, ?, 'SINGLE_ACTIVE', ?, '{}')
                        """,
                        (ts, prev_active or None, STRATEGY_D_ID, DEPRECATED_BY_STRATEGY_D_REASON),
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
        self.get_brain_snapshot()
        return {
            "active_strategy_id": STRATEGY_D_ID,
            "execution_mode": "SINGLE_ACTIVE",
            "stopped_count": stopped_count,
        }

    def enforce_two_core_strategies(self) -> dict[str, Any]:
        """Atomically lock SQLite so ONLY ``breakout_langgraph_5m`` and ``mtf_regime_momentum_15m`` are ACTIVE."""
        from services.strategy_d_scalper import (
            ALLOWED_CORE_STRATEGY_IDS,
            BLOCKED_DISALLOWED_STRATEGY,
            BREAKOUT_5M_STRATEGY_ID,
            MTF_15M_STRATEGY_ID,
        )

        ts = now_utc3_iso()
        core_rows = [
            (
                BREAKOUT_5M_STRATEGY_ID,
                "Breakout LangGraph 5m",
                {
                    "strategy_id": BREAKOUT_5M_STRATEGY_ID,
                    "timeframe": "5m",
                    "regime_timeframe": "15m",
                    "execution_mode": "PARALLEL_ISOLATED",
                    "isolated": True,
                },
            ),
            (
                MTF_15M_STRATEGY_ID,
                "MTF Regime Momentum 15m",
                {
                    "strategy_id": MTF_15M_STRATEGY_ID,
                    "timeframe": "15m",
                    "regime_timeframe": "1h",
                    "execution_mode": "PARALLEL_ISOLATED",
                    "isolated": True,
                },
            ),
        ]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                for sid, display_name, cfg in core_rows:
                    cfg_json = json.dumps(cfg, sort_keys=True)
                    exists = conn.execute(
                        "SELECT 1 FROM strategies WHERE strategy_id = ?",
                        (sid,),
                    ).fetchone()
                    if exists is None:
                        conn.execute(
                            """
                            INSERT INTO strategies (
                                strategy_id, display_name, status, config_json,
                                is_ab_candidate, started_at_utc3, stopped_at_utc3,
                                stop_reason, updated_at_utc3
                            ) VALUES (?, ?, 'ACTIVE', ?, 1, ?, NULL, NULL, ?)
                            """,
                            (sid, display_name, cfg_json, ts, ts),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE strategies
                            SET display_name = ?,
                                status = 'ACTIVE',
                                config_json = ?,
                                is_ab_candidate = 1,
                                started_at_utc3 = COALESCE(started_at_utc3, ?),
                                stopped_at_utc3 = NULL,
                                stop_reason = NULL,
                                updated_at_utc3 = ?
                            WHERE strategy_id = ?
                            """,
                            (display_name, cfg_json, ts, ts, sid),
                        )

                placeholders = ",".join("?" for _ in ALLOWED_CORE_STRATEGY_IDS)
                stop_cur = conn.execute(
                    f"""
                    UPDATE strategies
                    SET status = 'STOPPED',
                        stop_reason = ?,
                        stopped_at_utc3 = COALESCE(stopped_at_utc3, ?),
                        updated_at_utc3 = ?
                    WHERE LOWER(strategy_id) NOT IN ({placeholders})
                    """,
                    (
                        BLOCKED_DISALLOWED_STRATEGY,
                        ts,
                        ts,
                        *sorted(ALLOWED_CORE_STRATEGY_IDS),
                    ),
                )
                stopped_count = int(stop_cur.rowcount or 0)
                ctrl = conn.execute(
                    "SELECT execution_mode, active_strategy_id FROM strategy_brain_control WHERE id = 1"
                ).fetchone()
                prev_mode = str(ctrl["execution_mode"]) if ctrl is not None else ""
                prev_active = str(ctrl["active_strategy_id"] or "") if ctrl is not None else ""
                if ctrl is None:
                    conn.execute(
                        """
                        INSERT INTO strategy_brain_control (
                            id, execution_mode, active_strategy_id, ab_window_hours,
                            ab_started_at_utc3, ab_ends_at_utc3, updated_at_utc3
                        ) VALUES (1, 'PARALLEL_ISOLATED', ?, NULL, NULL, NULL, ?)
                        """,
                        (MTF_15M_STRATEGY_ID, ts),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE strategy_brain_control
                        SET execution_mode = 'PARALLEL_ISOLATED',
                            active_strategy_id = ?,
                            ab_window_hours = NULL,
                            ab_started_at_utc3 = NULL,
                            ab_ends_at_utc3 = NULL,
                            updated_at_utc3 = ?
                        WHERE id = 1
                        """,
                        (MTF_15M_STRATEGY_ID, ts),
                    )
                if prev_mode != "PARALLEL_ISOLATED" or prev_active not in ALLOWED_CORE_STRATEGY_IDS:
                    conn.execute(
                        """
                        INSERT INTO strategy_switch_audit (
                            switched_at_utc3, from_strategy_id, to_strategy_id,
                            execution_mode, reason, snapshot_json
                        ) VALUES (?, ?, ?, 'PARALLEL_ISOLATED', ?, '{}')
                        """,
                        (
                            ts,
                            prev_active or None,
                            ",".join(sorted(ALLOWED_CORE_STRATEGY_IDS)),
                            BLOCKED_DISALLOWED_STRATEGY,
                        ),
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
        self.get_brain_snapshot()
        activated = sorted(ALLOWED_CORE_STRATEGY_IDS)
        logger.info(
            "TWO_CORE_STRATEGIES_LOCKED | mode=PARALLEL_ISOLATED | active={} | stopped={}",
            ",".join(activated),
            stopped_count,
        )
        return {
            "execution_mode": "PARALLEL_ISOLATED",
            "activated": activated,
            "stopped_count": stopped_count,
        }

    def activate_all_five_parallel_strategies(self) -> dict[str, Any]:
        """Register/activate all 5 strategies (A/B/C/D/E) in ``PARALLEL_ISOLATED`` mode."""
        from services.strategy_d_scalper import is_strict_two_strategy_whitelist_enabled

        if is_strict_two_strategy_whitelist_enabled():
            return self.enforce_two_core_strategies()
        from services.micro_scalp_strategies import (
            ALL_FIVE_STRATEGY_IDS,
            default_strategy_a_config,
            default_strategy_b_micro_config,
            default_strategy_c_config,
            default_strategy_e_config,
        )
        from services.strategy_d_scalper import (
            STRATEGY_D_DISPLAY_NAME,
            default_strategy_d_config,
        )

        ts = now_utc3_iso()
        defs = [
            ("strategy_a", "Strategy A — 1m/1s Liquidity Sweep Grab", default_strategy_a_config()),
            ("strategy_b", "Strategy B — 1m/5s Micro-Impulse Burst", default_strategy_b_micro_config()),
            ("strategy_c", "Strategy C — 1m/5s Spread-Reversion Scalp", default_strategy_c_config()),
            ("strategy_d", STRATEGY_D_DISPLAY_NAME, default_strategy_d_config()),
            ("strategy_e", "Strategy E — 1m EMA Ribbon Pullback & Reclaim", default_strategy_e_config()),
        ]
        activated: list[str] = []
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                for sid, display_name, raw_cfg in defs:
                    cfg = dict(raw_cfg)
                    cfg.setdefault("strategy_id", sid)
                    cfg["execution_mode"] = "PARALLEL_ISOLATED"
                    cfg["leverage"] = 5
                    cfg["margin_mode"] = "isolated"
                    cfg["reduce_only_exits"] = True
                    cfg["allowed_sides"] = ["LONG", "SHORT"]
                    cfg["margin_usdt"] = float(cfg.get("margin_usdt") or 2.5)
                    cfg["margin_usdt_min"] = float(cfg.get("margin_usdt_min") or 2.5)
                    cfg["margin_usdt_max"] = min(6.0, float(cfg.get("margin_usdt_max") or 6.0))
                    cfg_json = json.dumps(cfg, sort_keys=True, default=str)
                    existing = conn.execute(
                        "SELECT strategy_id FROM strategies WHERE strategy_id = ?",
                        (sid,),
                    ).fetchone()
                    if existing is None:
                        conn.execute(
                            """
                            INSERT INTO strategies (
                                strategy_id, display_name, status, config_json, is_ab_candidate,
                                started_at_utc3, stopped_at_utc3, stop_reason, updated_at_utc3
                            ) VALUES (?, ?, 'ACTIVE', ?, 0, ?, NULL, NULL, ?)
                            """,
                            (sid, display_name, cfg_json, ts, ts),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE strategies
                            SET display_name = ?,
                                status = 'ACTIVE',
                                config_json = ?,
                                started_at_utc3 = COALESCE(started_at_utc3, ?),
                                stopped_at_utc3 = NULL,
                                stop_reason = NULL,
                                updated_at_utc3 = ?
                            WHERE strategy_id = ?
                            """,
                            (display_name, cfg_json, ts, ts, sid),
                        )
                    activated.append(sid)

                # Clear stale Strategy-D-only deprecation on baseline/pulse aliases.
                conn.execute(
                    """
                    UPDATE strategies
                    SET status = 'ACTIVE',
                        stop_reason = NULL,
                        stopped_at_utc3 = NULL,
                        started_at_utc3 = COALESCE(started_at_utc3, ?),
                        updated_at_utc3 = ?
                    WHERE strategy_id IN ('strategy_baseline', 'pulse15_scalp_guard')
                      AND (stop_reason = ? OR status = 'STOPPED')
                    """,
                    (ts, ts, DEPRECATED_BY_STRATEGY_D_REASON),
                )

                ctrl = conn.execute(
                    "SELECT execution_mode, active_strategy_id FROM strategy_brain_control WHERE id = 1"
                ).fetchone()
                prev_mode = str(ctrl["execution_mode"]) if ctrl is not None else ""
                prev_active = str(ctrl["active_strategy_id"] or "") if ctrl is not None else ""
                if ctrl is None:
                    conn.execute(
                        """
                        INSERT INTO strategy_brain_control (
                            id, execution_mode, active_strategy_id, ab_window_hours,
                            ab_started_at_utc3, ab_ends_at_utc3, updated_at_utc3
                        ) VALUES (1, 'PARALLEL_ISOLATED', 'strategy_d', NULL, NULL, NULL, ?)
                        """,
                        (ts,),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE strategy_brain_control
                        SET execution_mode = 'PARALLEL_ISOLATED',
                            ab_window_hours = NULL,
                            ab_started_at_utc3 = NULL,
                            ab_ends_at_utc3 = NULL,
                            updated_at_utc3 = ?
                        WHERE id = 1
                        """,
                        (ts,),
                    )
                if prev_mode != "PARALLEL_ISOLATED":
                    conn.execute(
                        """
                        INSERT INTO strategy_switch_audit (
                            switched_at_utc3, from_strategy_id, to_strategy_id,
                            execution_mode, reason, snapshot_json
                        ) VALUES (?, ?, ?, 'PARALLEL_ISOLATED', 'enable_all_five_parallel_strategies', '{}')
                        """,
                        (ts, prev_active or None, ",".join(ALL_FIVE_STRATEGY_IDS)),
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
        self.get_brain_snapshot()
        logger.info(
            "PARALLEL_FIVE_STRATEGIES_ACTIVATED | mode=PARALLEL_ISOLATED | active={}",
            ",".join(activated),
        )
        return {
            "execution_mode": "PARALLEL_ISOLATED",
            "activated": activated,
            "count": len(activated),
        }

    def get_micro_switch_state(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute("SELECT * FROM micro_switch_state WHERE id = 1").fetchone()
                return dict(r) if r else {"last_switch_ts": 0.0, "last_reason": None, "cooldown_until": 0.0}
            finally:
                conn.close()

    def save_micro_switch_state(
        self, *, last_switch_ts: float, last_reason: str, cooldown_until: float, decision: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO micro_switch_state (id, last_switch_ts, last_reason, cooldown_until, last_decision_json)
                       VALUES (1, ?, ?, ?, ?)
                       ON CONFLICT(id) DO UPDATE SET last_switch_ts = excluded.last_switch_ts,
                         last_reason = excluded.last_reason, cooldown_until = excluded.cooldown_until,
                         last_decision_json = excluded.last_decision_json""",
                    (float(last_switch_ts), str(last_reason), float(cooldown_until),
                     json.dumps(decision or {}, sort_keys=True, default=str)),
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _row_to_strategy(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["config"] = json.loads(d.get("config_json") or "{}")
        except Exception:
            d["config"] = {}
        try:
            d["exit_reasons"] = json.loads(d.get("exit_reasons_json") or "{}")
        except Exception:
            d["exit_reasons"] = {}
        d["is_ab_candidate"] = bool(d.get("is_ab_candidate"))
        return d

    @staticmethod
    def _row_to_sub_agent(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["role_scope"] = json.loads(d.get("role_scope_json") or "{}")
        except Exception:
            d["role_scope"] = {}
        d["enabled"] = bool(d.get("enabled"))
        return d

    def get_brain_snapshot(self) -> dict[str, Any]:
        """Read full brain state dynamically; falls back to last valid snapshot on transient DB errors."""
        try:
            with self._lock:
                conn = self._connect()
                try:
                    ctrl_row = conn.execute("SELECT * FROM strategy_brain_control WHERE id = 1").fetchone()
                    strat_rows = conn.execute("SELECT * FROM strategies ORDER BY strategy_id ASC").fetchall()
                    agent_rows = conn.execute("SELECT * FROM sub_agent_references ORDER BY agent_name ASC").fetchall()
                    audit_rows = conn.execute(
                        "SELECT * FROM strategy_switch_audit ORDER BY id DESC LIMIT 20"
                    ).fetchall()
                finally:
                    conn.close()

                control = dict(ctrl_row) if ctrl_row is not None else {}
                strategies = {r["strategy_id"]: self._row_to_strategy(r) for r in strat_rows}
                sub_agents = {r["agent_name"]: self._row_to_sub_agent(r) for r in agent_rows}
                active_id = control.get("active_strategy_id")
                active_strategy = strategies.get(active_id) if active_id else None
                audits = []
                for ar in audit_rows:
                    ad = dict(ar)
                    try:
                        ad["snapshot"] = json.loads(ad.get("snapshot_json") or "{}")
                    except Exception:
                        ad["snapshot"] = {}
                    audits.append(ad)

                snap = {
                    "control": control,
                    "active_strategy_id": active_id,
                    "active_strategy": active_strategy,
                    "strategies": strategies,
                    "sub_agent_references": sub_agents,
                    "recent_switches": audits,
                    "from_fallback": False,
                }
                self._last_snapshot = copy.deepcopy(snap)
                return snap
        except sqlite3.Error as exc:
            logger.warning(f"BRAIN_SQLITE_READ_FALLBACK | error={exc}")
            with self._lock:
                if self._last_snapshot is not None:
                    fallback = copy.deepcopy(self._last_snapshot)
                    fallback["from_fallback"] = True
                    return fallback
            return {
                "control": {},
                "active_strategy_id": None,
                "active_strategy": None,
                "strategies": {},
                "sub_agent_references": {},
                "recent_switches": [],
                "from_fallback": True,
            }

    def get_control(self) -> dict[str, Any]:
        return dict(self.get_brain_snapshot().get("control") or {})

    def get_active_strategy(self) -> dict[str, Any] | None:
        return self.get_brain_snapshot().get("active_strategy")

    def get_strategy(self, strategy_id: str) -> dict[str, Any] | None:
        return (self.get_brain_snapshot().get("strategies") or {}).get(str(strategy_id or "").strip())

    def get_sub_agent_references(self) -> dict[str, dict[str, Any]]:
        return dict(self.get_brain_snapshot().get("sub_agent_references") or {})

    def is_strategy_allowed_for_entry(
        self,
        strategy_id: str | None,
        *,
        side: str | None = None,
    ) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for opening a NEW entry under ``strategy_id`` and ``side``."""
        from services.strategy_d_scalper import (
            ALLOWED_CORE_STRATEGY_IDS,
            ALLOWED_PARALLEL_STRATEGY_IDS,
            BLOCKED_DISALLOWED_STRATEGY,
            BLOCKED_NON_STRATEGY_D,
            is_strict_two_strategy_whitelist_enabled,
            is_strategy_d_exclusive_enabled,
        )

        snap = self.get_brain_snapshot()
        control = snap.get("control") or {}
        execution_mode = str(control.get("execution_mode") or "").strip().upper()
        parallel_mode = execution_mode == "PARALLEL_ISOLATED"
        active_id = str(snap.get("active_strategy_id") or "").strip()
        strategies = snap.get("strategies") or {}
        req_id = str(strategy_id or "").strip() or active_id
        req_l = req_id.lower()
        if is_strict_two_strategy_whitelist_enabled():
            if req_l not in ALLOWED_CORE_STRATEGY_IDS:
                return False, BLOCKED_DISALLOWED_STRATEGY
        if is_strategy_d_exclusive_enabled() and req_id != STRATEGY_D_ID:
            return False, BLOCKED_NON_STRATEGY_D
        if req_id:
            row = strategies.get(req_id)
            if row is not None:
                status = str(row.get("status") or "").upper()
                if status == "SELF_PAUSED_AUDIT":
                    return False, f"strategy_self_paused_audit:{req_id}"
                if status == "STOPPED":
                    return False, f"strategy_stopped:{req_id}"
                if parallel_mode:
                    if status != "ACTIVE" and req_l not in ALLOWED_PARALLEL_STRATEGY_IDS:
                        return False, f"strategy_not_active:{req_id}:status={status}"
                elif active_id and req_id != active_id:
                    return False, f"strategy_not_active:{req_id}:active={active_id}"

        s_raw = str(side or "").strip().upper()
        s_norm = "LONG" if s_raw in {"LONG", "BUY"} else "SHORT" if s_raw in {"SHORT", "SELL"} else ""
        if s_norm:
            target_row = (strategies.get(req_id) if (parallel_mode and req_id in strategies) else None) or (snap.get("active_strategy") or {})
            cfg = target_row.get("config") if isinstance(target_row, dict) else {}
            if isinstance(cfg, dict) and isinstance(cfg.get("allowed_sides"), list) and cfg["allowed_sides"]:
                allowed_set = {str(x).strip().upper() for x in cfg["allowed_sides"]}
                if s_norm not in allowed_set:
                    if s_norm == "LONG":
                        return False, str(cfg.get("long_entries_block_reason") or "long_entries_disabled_downtrend")
                    return False, f"side_disabled:{s_norm}"
        return True, "OK"

    def set_execution_mode(self, mode: str) -> None:
        """Update ``strategy_brain_control.execution_mode`` (e.g. PARALLEL_ISOLATED)."""
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        m = str(mode or "").strip().upper()
        if m not in VALID_EXECUTION_MODES:
            raise ValueError(f"Invalid execution_mode: {mode}")
        if is_strategy_d_exclusive_enabled() and m != "SINGLE_ACTIVE":
            logger.warning("STRATEGY_EXECUTION_MODE_BLOCKED | mode={} | reason=BLOCKED_NON_STRATEGY_D", m)
            return
        ts = now_utc3_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE strategy_brain_control SET execution_mode = ?, updated_at_utc3 = ? WHERE id = 1",
                    (m, ts),
                )
                conn.commit()
            finally:
                conn.close()
        logger.info("STRATEGY_EXECUTION_MODE_SET | mode={} | ts={}", m, ts)

    def set_strategy_status(
        self,
        strategy_id: str,
        status: str,
        *,
        reason: str = "",
    ) -> None:
        """Set one strategy's lifecycle status without touching any other row."""
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        sid = str(strategy_id or "").strip()
        st = str(status or "").strip().upper()
        if not sid:
            raise ValueError("strategy_id is required")
        if st not in VALID_STRATEGY_STATUSES:
            raise ValueError(f"Invalid strategy status: {status}")
        if is_strategy_d_exclusive_enabled() and sid != STRATEGY_D_ID and st != "STOPPED":
            logger.warning("STRATEGY_STATUS_BLOCKED | {} -> {} | reason=BLOCKED_NON_STRATEGY_D", sid, st)
            return
        ts = now_utc3_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE strategies SET status = ?, stop_reason = ?, updated_at_utc3 = ? "
                    "WHERE strategy_id = ?",
                    (st, str(reason or "")[:500], ts, sid),
                )
                conn.commit()
            finally:
                conn.close()
        logger.info("STRATEGY_STATUS_SET | {} -> {} | reason={}", sid, st, reason or "")

    def pause_strategy(self, strategy_id: str, *, reason: str = "") -> None:
        """Mark ONE strategy node SELF_PAUSED_AUDIT (never touches other nodes)."""
        sid = str(strategy_id or "").strip()
        if not sid:
            raise ValueError("strategy_id is required")
        ts = now_utc3_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT status FROM strategies WHERE strategy_id = ?", (sid,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown strategy_id: {sid}")
                conn.execute(
                    "UPDATE strategies SET status = 'SELF_PAUSED_AUDIT', "
                    "stopped_at_utc3 = ?, stop_reason = ?, updated_at_utc3 = ? WHERE strategy_id = ?",
                    (ts, str(reason or "self_audit_halt")[:500], ts, sid),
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
        logger.info("STRATEGY_NODE_PAUSED | {} | reason={}", sid, reason)

    def record_node_lesson(
        self, strategy_id: str, diagnosis: str, metrics: dict[str, Any] | None = None
    ) -> None:
        """Persist a forensic self-audit lesson for one node (isolated lessons table)."""
        sid = str(strategy_id or "").strip()
        ts = now_utc3_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS node_audit_lessons (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        strategy_id TEXT NOT NULL,
                        diagnosis TEXT NOT NULL,
                        metrics_json TEXT NOT NULL DEFAULT '{}',
                        recorded_at_utc3 TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO node_audit_lessons (strategy_id, diagnosis, metrics_json, recorded_at_utc3) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        sid,
                        str(diagnosis or "")[:1000],
                        json.dumps(metrics or {}, sort_keys=True, default=str),
                        ts,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def record_trade_result(
        self,
        strategy_id: str,
        *,
        gross_pnl_usdt: float,
        fees_usdt: float = 0.0,
        net_pnl_usdt: float | None = None,
        is_win: bool | None = None,
        exit_reason: str | None = None,
    ) -> dict[str, Any]:
        """Atomically record an isolated closed trade result for ``strategy_id``."""
        sid = str(strategy_id or "").strip()
        if not sid:
            raise ValueError("strategy_id is required")
        gross = float(gross_pnl_usdt)
        fees = abs(float(fees_usdt))
        net = float(net_pnl_usdt) if net_pnl_usdt is not None else (gross - fees)
        win = (net > 0.0) if is_win is None else bool(is_win)
        ts = now_utc3_iso()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute("SELECT * FROM strategies WHERE strategy_id = ?", (sid,)).fetchone()
                if row is None:
                    raise KeyError(f"Unknown strategy_id: {sid}")
                new_trades = int(row["trades_count"]) + 1
                new_wins = int(row["wins"]) + (1 if win else 0)
                new_losses = int(row["losses"]) + (0 if win else 1)
                new_gross = float(row["gross_pnl_usdt"]) + gross
                new_net = float(row["net_pnl_usdt"]) + net
                new_fees = float(row["fees_usdt"]) + fees
                cur_dd = float(row["max_drawdown_usdt"])
                new_dd = min(cur_dd, new_net) if new_net < 0.0 else cur_dd
                if net < 0.0:
                    new_dd = min(new_dd, net)
                try:
                    er_map = json.loads(row["exit_reasons_json"] or "{}")
                    if not isinstance(er_map, dict):
                        er_map = {}
                except Exception:
                    er_map = {}
                if exit_reason:
                    er_key = str(exit_reason).strip().upper()
                    er_map[er_key] = int(er_map.get(er_key, 0)) + 1

                conn.execute(
                    """
                    UPDATE strategies
                    SET trades_count = ?, wins = ?, losses = ?,
                        gross_pnl_usdt = ?, net_pnl_usdt = ?, fees_usdt = ?,
                        max_drawdown_usdt = ?, exit_reasons_json = ?, updated_at_utc3 = ?
                    WHERE strategy_id = ?
                    """,
                    (
                        new_trades,
                        new_wins,
                        new_losses,
                        round(new_gross, 6),
                        round(new_net, 6),
                        round(new_fees, 6),
                        round(new_dd, 6),
                        json.dumps(er_map, sort_keys=True),
                        ts,
                        sid,
                    ),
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
        self.get_brain_snapshot()
        return self.get_strategy(sid) or {}

    def stop_and_switch_strategy(
        self,
        stop_strategy_id: str | None,
        start_strategy_id: str,
        reason: str,
        *,
        ab_window_hours: float | None = None,
        now_utc: datetime | None = None,
        notify_change: bool = True,
    ) -> dict[str, Any]:
        """Atomically stop ``stop_strategy_id`` and activate ``start_strategy_id``.

        - Zero new entries can be opened under ``stop_strategy_id`` once marked ``STOPPED``.
        - Existing open positions and their protective ``reduce_only`` SL/TP orders are NOT touched.
        - Per-strategy metrics remain isolated for multi-hour A/B comparison.
        - Registered entry-scan-lock reset callbacks fire cleanly after commit.
        """
        stop_id = str(stop_strategy_id or "").strip() or None
        start_id = str(start_strategy_id or "").strip()
        if not start_id:
            raise ValueError("start_strategy_id is required")
        from services.strategy_d_scalper import BLOCKED_NON_STRATEGY_D, is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled() and start_id != STRATEGY_D_ID:
            logger.warning(
                "BRAIN_SQLITE_SWITCH_BLOCKED | stop={} | start={} | reason={}",
                stop_id or "NONE",
                start_id,
                BLOCKED_NON_STRATEGY_D,
            )
            return {
                "switched": False,
                "error": BLOCKED_NON_STRATEGY_D,
                "active_strategy_id": STRATEGY_D_ID,
            }
        dt_now = now_utc or datetime.now(timezone.utc)
        if dt_now.tzinfo is None:
            dt_now = dt_now.replace(tzinfo=timezone.utc)
        ts = now_utc3_iso(dt_now)
        exec_mode = "AB_TEST_WINDOW" if (ab_window_hours is not None and float(ab_window_hours) > 0) else "SINGLE_ACTIVE"
        ab_start = ts if exec_mode == "AB_TEST_WINDOW" else None
        ab_end = (
            now_utc3_iso(dt_now + timedelta(hours=float(ab_window_hours)))
            if exec_mode == "AB_TEST_WINDOW" and ab_window_hours is not None
            else None
        )

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                target_row = conn.execute(
                    "SELECT * FROM strategies WHERE strategy_id = ?", (start_id,)
                ).fetchone()
                if target_row is None:
                    raise KeyError(f"Unknown start_strategy_id: {start_id}")

                if stop_id and stop_id != start_id:
                    conn.execute(
                        """
                        UPDATE strategies
                        SET status = 'STOPPED', stopped_at_utc3 = ?, stop_reason = ?, updated_at_utc3 = ?
                        WHERE strategy_id = ?
                        """,
                        (ts, str(reason or "strategy_switch"), ts, stop_id),
                    )

                conn.execute(
                    """
                    UPDATE strategies
                    SET status = 'ACTIVE', started_at_utc3 = ?, stopped_at_utc3 = NULL,
                        stop_reason = NULL, updated_at_utc3 = ?
                    WHERE strategy_id = ?
                    """,
                    (ts, ts, start_id),
                )

                conn.execute(
                    """
                    UPDATE strategy_brain_control
                    SET execution_mode = ?, active_strategy_id = ?, ab_window_hours = ?,
                        ab_started_at_utc3 = ?, ab_ends_at_utc3 = ?, updated_at_utc3 = ?
                    WHERE id = 1
                    """,
                    (exec_mode, start_id, ab_window_hours, ab_start, ab_end, ts),
                )

                snap_rows = conn.execute(
                    """
                    SELECT strategy_id, status, trades_count, wins, losses,
                           gross_pnl_usdt, net_pnl_usdt, fees_usdt, max_drawdown_usdt, exit_reasons_json
                    FROM strategies
                    WHERE strategy_id IN (?, ?)
                    """,
                    (stop_id or "", start_id),
                ).fetchall()
                snapshot_payload = {
                    r["strategy_id"]: {
                        "status": r["status"],
                        "trades_count": r["trades_count"],
                        "wins": r["wins"],
                        "losses": r["losses"],
                        "gross_pnl_usdt": r["gross_pnl_usdt"],
                        "net_pnl_usdt": r["net_pnl_usdt"],
                        "fees_usdt": r["fees_usdt"],
                        "max_drawdown_usdt": r["max_drawdown_usdt"],
                        "exit_reasons": json.loads(r["exit_reasons_json"] or "{}"),
                    }
                    for r in snap_rows
                }

                conn.execute(
                    """
                    INSERT INTO strategy_switch_audit (
                        switched_at_utc3, from_strategy_id, to_strategy_id,
                        execution_mode, reason, snapshot_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        stop_id,
                        start_id,
                        exec_mode,
                        str(reason or "strategy_switch"),
                        json.dumps(snapshot_payload, sort_keys=True),
                    ),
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

            callbacks = list(self._switch_callbacks)

        # Refresh cached snapshot & clear stale entry-scan locks outside the DB transaction.
        snap = self.get_brain_snapshot()
        for cb in callbacks:
            try:
                cb(stop_id, start_id, exec_mode)
            except Exception as exc:
                logger.warning(f"BRAIN_SQLITE_SWITCH_CALLBACK_ERROR | error={exc}")

        logger.info(
            "BRAIN_SQLITE_SWITCH | Stopped={} | Active={} | Mode={}",
            stop_id or "NONE",
            start_id,
            exec_mode,
        )

        # Immediately refresh the panel's live strategy banner.
        try:
            from services.system_change_alerts import notify_panel_strategy_change

            notify_panel_strategy_change(
                active_strategy_id=start_id,
                from_strategy_id=stop_id,
                reason=str(reason or "strategy switch"),
                event_type="STRATEGY_SWITCH",
                source="strategy_brain_db.stop_and_switch_strategy",
                execution_mode=exec_mode,
                timestamp_utc3=ts,
            )
        except Exception as exc:  # pragma: no cover - never block a switch
            logger.debug("panel strategy switch ping skipped: %s", exc)

        if notify_change:
            try:
                from services.system_change_alerts import (
                    build_param_diff,
                    notify_system_change,
                )

                strategies = snap.get("strategies") or {}
                from_cfg = (strategies.get(stop_id or "") or {}).get("config") or {}
                to_cfg = (strategies.get(start_id) or {}).get("config") or {}
                notify_system_change(
                    event_type="STRATEGY_SWITCH",
                    trigger_source="Strategy Brain | Manual/Callback Switch",
                    old_strategy=stop_id or "n/a",
                    new_strategy=start_id,
                    status="ACTIVE",
                    impact_summary=(
                        f"New entries now follow {start_id}; existing open positions "
                        "and their reduce-only SL/TP remain untouched."
                    ),
                    param_diff=build_param_diff(from_cfg, to_cfg, max_items=24),
                    reason=str(reason or "strategy switch"),
                    metadata={
                        "execution_mode": exec_mode,
                        "ab_window_hours": ab_window_hours,
                    },
                )
            except Exception as exc:  # pragma: no cover - never block a switch
                logger.debug("strategy switch change alert skipped: %s", exc)
        return snap


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_DB: StrategyBrainDB | None = None


def get_strategy_brain_db(db_path: str | Path | None = None) -> StrategyBrainDB:
    """Return process-wide StrategyBrainDB singleton (or a dedicated instance when db_path is supplied)."""
    if db_path is not None:
        return StrategyBrainDB(db_path=db_path)
    global _SINGLETON_DB
    with _SINGLETON_LOCK:
        if _SINGLETON_DB is None:
            _SINGLETON_DB = StrategyBrainDB()
        return _SINGLETON_DB
