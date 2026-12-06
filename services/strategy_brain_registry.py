"""Compatibility alias for the Strategy Brain registry.

The canonical implementation lives in :mod:`services.strategy_brain_db`.
Several architecture documents refer to a ``strategy_brain_registry`` module;
this thin re-export keeps both import paths working without duplicating the
SQLite registry or its switching/entry-gating logic.
"""
from __future__ import annotations

from services.strategy_brain_db import (  # noqa: F401
    DEFAULT_BASELINE_STRATEGY_ID,
    STRATEGY_B_ID,
    TIMED_POSITIVE_PNL_EXIT,
    VALID_EXECUTION_MODES,
    VALID_STRATEGY_STATUSES,
    StrategyBrainDB,
    default_baseline_config,
    default_pulse15_config,
    default_strategy_b_config,
    evaluate_timed_positive_pnl_exit,
    get_strategy_brain_db,
    now_utc3_iso,
    resolve_strategy_brain_db_path,
)

__all__ = [
    "DEFAULT_BASELINE_STRATEGY_ID",
    "STRATEGY_B_ID",
    "TIMED_POSITIVE_PNL_EXIT",
    "VALID_EXECUTION_MODES",
    "VALID_STRATEGY_STATUSES",
    "StrategyBrainDB",
    "default_baseline_config",
    "default_pulse15_config",
    "default_strategy_b_config",
    "evaluate_timed_positive_pnl_exit",
    "get_strategy_brain_db",
    "now_utc3_iso",
    "resolve_strategy_brain_db_path",
]
