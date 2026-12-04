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
VALID_STRATEGY_STATUSES = frozenset({"ACTIVE", "STANDBY", "STOPPED"})

DEFAULT_BASELINE_STRATEGY_ID = "strategy_baseline"
PULSE15_STRATEGY_ID = "pulse15_scalp_guard"
STRATEGY_B_ID = "strategy_b"
TIMED_POSITIVE_PNL_EXIT = "TIMED_POSITIVE_PNL_EXIT"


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
            "allowed_sides": ["SHORT"],
            "long_entries_block_reason": "long_entries_disabled_downtrend",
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
) -> dict[str, Any]:
    """Evaluate dual-condition Timed Positive-PnL Exit (elapsed time AND positive PnL).

    Safety rules:
      * If time threshold is met BUT ``pnl_usdt <= 0`` (or ``< min_pnl_usdt``), do NOT trigger.
      * If ``pnl_usdt > 0`` BEFORE time threshold is met, do NOT trigger (let trade run to TP).
    """
    cfg = strategy_config if isinstance(strategy_config, dict) else {}
    ts = now_utc3_iso(now_utc)
    if not bool(cfg.get("timed_positive_exit_enabled", False)):
        return {
            "triggered": False,
            "exit_reason": None,
            "elapsed_minutes": float(elapsed_minutes),
            "pnl_usdt": float(pnl_usdt),
            "timestamp_utc3": ts,
        }

    max_min = float(cfg.get("timed_positive_max_minutes", 45.0) or 45.0)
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
                            CHECK (status IN ('ACTIVE', 'STANDBY', 'STOPPED')),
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
                            CHECK (execution_mode IN ('SINGLE_ACTIVE', 'AB_TEST_WINDOW')),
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
        self.get_brain_snapshot()

    def register_strategy(
        self,
        strategy_id: str,
        display_name: str,
        config: dict[str, Any],
        *,
        status: str = "STANDBY",
        is_ab_candidate: bool = True,
        reset_metrics: bool = False,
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
                    "SELECT strategy_id FROM strategies WHERE strategy_id = ?", (sid,)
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
        return self.get_strategy(sid) or {}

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
            logger.warning("BRAIN_SQLITE_READ_FALLBACK | error={}", exc)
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
        snap = self.get_brain_snapshot()
        active_id = str(snap.get("active_strategy_id") or "").strip()
        strategies = snap.get("strategies") or {}
        req_id = str(strategy_id or "").strip() or active_id
        if req_id:
            row = strategies.get(req_id)
            if row is not None:
                status = str(row.get("status") or "").upper()
                if status == "STOPPED":
                    return False, f"strategy_stopped:{req_id}"
                if active_id and req_id != active_id:
                    return False, f"strategy_not_active:{req_id}:active={active_id}"

        s_raw = str(side or "").strip().upper()
        s_norm = "LONG" if s_raw in {"LONG", "BUY"} else "SHORT" if s_raw in {"SHORT", "SELL"} else ""
        if s_norm:
            active_row = snap.get("active_strategy") or {}
            cfg = active_row.get("config") if isinstance(active_row, dict) else {}
            if isinstance(cfg, dict) and isinstance(cfg.get("allowed_sides"), list) and cfg["allowed_sides"]:
                allowed_set = {str(x).strip().upper() for x in cfg["allowed_sides"]}
                if s_norm not in allowed_set:
                    if s_norm == "LONG":
                        return False, str(cfg.get("long_entries_block_reason") or "long_entries_disabled_downtrend")
                    return False, f"side_disabled:{s_norm}"
        return True, "OK"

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
                logger.warning("BRAIN_SQLITE_SWITCH_CALLBACK_ERROR | error={}", exc)

        logger.info(
            "BRAIN_SQLITE_SWITCH | Stopped={} | Active={} | Mode={}",
            stop_id or "NONE",
            start_id,
            exec_mode,
        )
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
