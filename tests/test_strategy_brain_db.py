import sqlite3
from pathlib import Path

from services.strategy_brain_db import (
    DEFAULT_BASELINE_STRATEGY_ID,
    PULSE15_STRATEGY_ID,
    STRATEGY_B_ID,
    TIMED_POSITIVE_PNL_EXIT,
    StrategyBrainDB,
    evaluate_timed_positive_pnl_exit,
)


def test_init_seed_register_and_sub_agent_references(tmp_path: Path):
    db_file = tmp_path / "strategy_brain.sqlite"
    brain = StrategyBrainDB(db_path=db_file)

    # Verify WAL mode and foreign keys
    conn = sqlite3.connect(str(db_file))
    journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert str(journal_mode).lower() == "wal"

    snap = brain.get_brain_snapshot()
    assert snap["control"]["id"] == 1
    assert snap["control"]["execution_mode"] == "SINGLE_ACTIVE"
    assert snap["active_strategy_id"] == DEFAULT_BASELINE_STRATEGY_ID
    assert DEFAULT_BASELINE_STRATEGY_ID in snap["strategies"]
    assert PULSE15_STRATEGY_ID in snap["strategies"]
    assert snap["strategies"][PULSE15_STRATEGY_ID]["status"] == "STANDBY"
    assert snap["strategies"][PULSE15_STRATEGY_ID]["is_ab_candidate"] is True

    # Sub-agent references seeded cleanly
    refs = brain.get_sub_agent_references()
    for expected in (
        "market_agent",
        "strategy_agent",
        "backtest_rag_agent",
        "risk_auditor",
        "guardian_agent",
        "trading_intelligence_core",
    ):
        assert expected in refs
        assert refs[expected]["enabled"] is True

    # Register custom strategies for A/B testing
    brain.register_strategy("strategy_a", "Strategy A", {"timeframe": "15m", "leverage": 5}, status="ACTIVE")
    brain.register_strategy("strategy_b", "Strategy B", {"timeframe": "15m", "leverage": 5}, status="STANDBY")
    assert brain.get_active_strategy()["strategy_id"] == "strategy_a"


def test_stop_and_switch_isolates_metrics_audits_and_handles_transient_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "false")
    db_file = tmp_path / "strategy_brain.sqlite"
    brain = StrategyBrainDB(db_path=db_file)
    brain.register_strategy("strategy_a", "Strategy A", {"timeframe": "15m"}, status="ACTIVE")
    brain.register_strategy("strategy_b", "Strategy B", {"timeframe": "15m"}, status="STANDBY")

    # Record isolated stats for strategy_a before switching
    brain.record_trade_result("strategy_a", gross_pnl_usdt=2.5, fees_usdt=0.2, exit_reason="TP1")
    brain.record_trade_result("strategy_a", gross_pnl_usdt=-1.0, fees_usdt=0.2, exit_reason="SL_INITIAL")

    callback_events = []
    brain.register_switch_callback(lambda old_id, new_id, mode: callback_events.append((old_id, new_id, mode)))

    # Atomic switch from strategy_a -> strategy_b in a 4h A/B test window
    snap = brain.stop_and_switch_strategy(
        "strategy_a",
        "strategy_b",
        reason="Start 4h A/B window phase B",
        ab_window_hours=4,
    )
    assert snap["control"]["execution_mode"] == "AB_TEST_WINDOW"
    assert snap["control"]["ab_window_hours"] == 4.0
    assert snap["control"]["ab_started_at_utc3"] is not None
    assert snap["control"]["ab_ends_at_utc3"] is not None
    assert snap["active_strategy_id"] == "strategy_b"

    # Zero new entries allowed under stopped strategy_a; strategy_b allowed
    allowed_a, reason_a = brain.is_strategy_allowed_for_entry("strategy_a")
    allowed_b, reason_b = brain.is_strategy_allowed_for_entry("strategy_b")
    assert allowed_a is False
    assert "strategy_stopped:strategy_a" in reason_a
    assert allowed_b is True
    assert reason_b == "OK"

    # Callback fired to clear stale entry-scan locks
    assert callback_events == [("strategy_a", "strategy_b", "AB_TEST_WINDOW")]

    # Record isolated stats for strategy_b and confirm strategy_a metrics remain untouched
    brain.record_trade_result("strategy_b", gross_pnl_usdt=4.0, fees_usdt=0.25, exit_reason="TP2")
    sa = brain.get_strategy("strategy_a")
    sb = brain.get_strategy("strategy_b")
    assert sa["trades_count"] == 2
    assert sa["wins"] == 1
    assert sa["losses"] == 1
    assert round(sa["net_pnl_usdt"], 4) == 1.1
    assert sb["trades_count"] == 1
    assert sb["wins"] == 1
    assert sb["losses"] == 0
    assert round(sb["net_pnl_usdt"], 4) == 3.75
    assert sb["exit_reasons"]["TP2"] == 1

    # Audit trail recorded
    switches = brain.get_brain_snapshot()["recent_switches"]
    assert len(switches) >= 1
    assert switches[0]["from_strategy_id"] == "strategy_a"
    assert switches[0]["to_strategy_id"] == "strategy_b"
    assert switches[0]["execution_mode"] == "AB_TEST_WINDOW"
    assert "strategy_a" in switches[0]["snapshot"]

    # Transient SQLite lock / OperationalError falls back gracefully to last valid snapshot
    def _boom():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(brain, "_connect", _boom)
    fallback_snap = brain.get_brain_snapshot()
    assert fallback_snap["from_fallback"] is True
    assert fallback_snap["active_strategy_id"] == "strategy_b"
    assert brain.is_strategy_allowed_for_entry("strategy_a")[0] is False


def test_strategy_b_timed_positive_pnl_exit_dual_condition_and_switch(tmp_path: Path):
    db_file = tmp_path / "strategy_brain.sqlite"
    brain = StrategyBrainDB(db_path=db_file)

    # Switch cleanly from baseline to strategy_b
    snap = brain.stop_and_switch_strategy(
        DEFAULT_BASELINE_STRATEGY_ID,
        STRATEGY_B_ID,
        reason="Activate strategy_b with Timed Positive-PnL Exit Guard",
    )
    assert snap["active_strategy_id"] == STRATEGY_B_ID
    assert snap["strategies"][STRATEGY_B_ID]["status"] == "ACTIVE"
    assert snap["strategies"][DEFAULT_BASELINE_STRATEGY_ID]["status"] == "STOPPED"
    cfg = snap["active_strategy"]["config"]
    assert cfg["timed_positive_exit_enabled"] is True

    # 1. Dual condition met: elapsed >= 45m AND pnl > 0 (>= 0.05 USDT) -> triggers TIMED_POSITIVE_PNL_EXIT
    res_trigger = evaluate_timed_positive_pnl_exit(
        strategy_config=cfg,
        elapsed_minutes=46.0,
        pnl_usdt=0.55,
        broker="BINANCE",
        symbol="SOLUSDT",
        strategy_id=STRATEGY_B_ID,
    )
    assert res_trigger["triggered"] is True
    assert res_trigger["exit_reason"] == TIMED_POSITIVE_PNL_EXIT
    assert res_trigger["reduce_only"] is True
    assert res_trigger["cancel_leftover_orders"] is True

    # 2. Time met BUT pnl <= 0 -> MUST NOT trigger TIMED_POSITIVE_PNL_EXIT
    res_neg = evaluate_timed_positive_pnl_exit(
        strategy_config=cfg,
        elapsed_minutes=60.0,
        pnl_usdt=-0.40,
        broker="BINANCE",
        symbol="SOLUSDT",
        strategy_id=STRATEGY_B_ID,
    )
    assert res_neg["triggered"] is False
    assert res_neg["exit_reason"] is None

    res_zero = evaluate_timed_positive_pnl_exit(
        strategy_config=cfg,
        elapsed_minutes=60.0,
        pnl_usdt=0.0,
        broker="BINANCE",
        symbol="SOLUSDT",
        strategy_id=STRATEGY_B_ID,
    )
    assert res_zero["triggered"] is False

    # 3. PnL positive BEFORE time threshold -> MUST NOT trigger early (let trade run to TP)
    res_early = evaluate_timed_positive_pnl_exit(
        strategy_config=cfg,
        elapsed_minutes=20.0,
        pnl_usdt=0.65,
        broker="BINANCE",
        symbol="SOLUSDT",
        strategy_id=STRATEGY_B_ID,
    )
    assert res_early["triggered"] is False
