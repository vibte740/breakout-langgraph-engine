"""Shared deterministic test environment.

The production session/funding guards are intentionally active, but wall-clock
tests must not start failing merely because pytest runs near a funding stamp
(00/08/16 UTC) or inside the 19:00-23:30 UTC chop window.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _disable_wall_clock_session_guards(monkeypatch):
    monkeypatch.setenv("TRADING_HOURS_ENABLED", "false")
    monkeypatch.setenv("TRADING_HOURS_GUARD_ENABLED", "false")
    monkeypatch.setenv("FUNDING_GUARD_ENABLED", "false")
    # Tests must be hermetic from the live Strategy D exclusive lockdown;
    # Strategy D-specific tests opt in explicitly via monkeypatch.setenv.
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    monkeypatch.setenv("STRATEGY_D_LIVE_EXECUTION_ENABLED", "false")
    from config.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _isolate_strategy_d_sessions(tmp_path, monkeypatch):
    """Prevent Strategy D session cooldowns/positions leaking across tests."""
    import json

    control_path = tmp_path / "trading_control.json"
    control_path.write_text(
        json.dumps({"halted": False, "reason": "", "source": "test"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("TRADING_CONTROL_FILE", str(control_path))
    monkeypatch.setenv(
        "STRATEGY_D_SESSIONS_DB", str(tmp_path / "strategy_d_sessions.sqlite")
    )
    monkeypatch.setenv(
        "TINY_PROFIT_JOURNAL_CSV", str(tmp_path / "tiny_profit_journal.csv")
    )
    from services.in_memory_queue import reset_in_memory_execution_queue
    from services.strategy_d_session_manager import reset_strategy_d_session_manager

    reset_strategy_d_session_manager()
    reset_in_memory_execution_queue()
    yield
    reset_strategy_d_session_manager()
    reset_in_memory_execution_queue()


@pytest.fixture(autouse=True)
def _clear_llm_decision_cache():
    """Keep the 60s DeepSeek dedup cache from leaking across tests."""
    from graph import nodes

    nodes.reset_llm_decision_cache()
    yield
    nodes.reset_llm_decision_cache()


@pytest.fixture(autouse=True)
def _isolate_strategy_policy(tmp_path, monkeypatch):
    """Keep tests deterministic from the live self-improved policy file."""
    import json

    from services.strategy_policy import DEFAULT_POLICY

    path = tmp_path / "live_strategy_policy.json"
    path.write_text(json.dumps(DEFAULT_POLICY, indent=2), encoding="utf-8")
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(path))

    from services.strategy_brain import DEFAULT_BRAIN_POLICY, reset_brain_cache

    brain_path = tmp_path / "brain_policy.json"
    brain_path.write_text(json.dumps(DEFAULT_BRAIN_POLICY, indent=2), encoding="utf-8")
    monkeypatch.setenv("BRAIN_POLICY_PATH", str(brain_path))
    monkeypatch.setenv("BRAIN_TRADE_DB_PATH", str(tmp_path / "no-trade-history.db"))
    monkeypatch.setenv(
        "STRATEGY_BRAIN_DB_PATH", str(tmp_path / "missing_strategy_brain.sqlite")
    )
    import services.strategy_brain_db as _strategy_brain_db

    monkeypatch.setattr(_strategy_brain_db, "_SINGLETON_DB", None)
    reset_brain_cache()
    monkeypatch.setenv("QDRANT_RAG_ENABLED", "false")
    yield
    monkeypatch.setattr(_strategy_brain_db, "_SINGLETON_DB", None)
    reset_brain_cache()
