"""Tests enforcing the strict two-strategy whitelist (breakout_langgraph_5m & mtf_regime_momentum_15m)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from models.state import BreakoutSignal, TradeDecision
from services.in_memory_queue import (
    InMemoryExecutionQueue,
    reset_in_memory_execution_queue,
)
from services.strategy_brain_db import StrategyBrainDB
from services.strategy_d_scalper import (
    ALLOWED_CORE_STRATEGY_IDS,
    BLOCKED_DISALLOWED_STRATEGY,
    BREAKOUT_5M_STRATEGY_ID,
    MTF_15M_STRATEGY_ID,
    is_core_two_strategy_allowed,
    is_strict_two_strategy_whitelist_enabled,
)


def test_whitelist_flags_and_core_id_checks(monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "true")
    assert is_strict_two_strategy_whitelist_enabled() is True

    for ok_id in (BREAKOUT_5M_STRATEGY_ID, MTF_15M_STRATEGY_ID):
        ok, reason = is_core_two_strategy_allowed(ok_id)
        assert ok is True
        assert reason == "OK"

    for blocked_id in (
        "strategy_a",
        "strategy_b",
        "strategy_c",
        "strategy_d",
        "strategy_e",
        "scalp_momentum_burst",
        "scalp_ema_pullback",
        "strategy_baseline",
        "pulse15_scalp_guard",
        "POSITION_CHECKER",
        "",
    ):
        ok, reason = is_core_two_strategy_allowed(blocked_id, strategy=blocked_id)
        assert ok is False, f"{blocked_id!r} unexpectedly allowed"
        assert reason == BLOCKED_DISALLOWED_STRATEGY

    manual_ok, _ = is_core_two_strategy_allowed(None, strategy="manual-panel", source="MANUAL")
    assert manual_ok is True

    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "false")
    assert is_strict_two_strategy_whitelist_enabled() is False


def test_strategy_brain_enforce_two_core_strategies(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "true")
    db = StrategyBrainDB(tmp_path / "brain.sqlite")
    # Simulate legacy parallel registration first via direct SQL insert / helper.
    from services.scalp_strategy_factory import built_in_strategies, register_parallel_strategies

    register_parallel_strategies(db, strategies=built_in_strategies())
    summary = db.enforce_two_core_strategies()
    assert summary["execution_mode"] == "PARALLEL_ISOLATED"
    assert set(summary["activated"]) == set(ALLOWED_CORE_STRATEGY_IDS)

    # Even if a startup hook invokes activate_all_five_parallel_strategies, only the 2 remain ACTIVE.
    db.activate_all_five_parallel_strategies()
    snap = db.get_brain_snapshot()
    strategies = snap["strategies"]
    active_ids = {sid for sid, row in strategies.items() if row["status"] == "ACTIVE"}
    assert active_ids == {BREAKOUT_5M_STRATEGY_ID, MTF_15M_STRATEGY_ID}

    for sid, row in strategies.items():
        if sid not in ALLOWED_CORE_STRATEGY_IDS:
            assert row["status"] == "STOPPED"
            assert row["stop_reason"] == BLOCKED_DISALLOWED_STRATEGY

    for ok_id in (BREAKOUT_5M_STRATEGY_ID, MTF_15M_STRATEGY_ID):
        allowed, reason = db.is_strategy_allowed_for_entry(ok_id, side="LONG")
        assert allowed is True, reason

    for bad_id in ("strategy_a", "strategy_d", "scalp_momentum_burst", "strategy_baseline"):
        allowed, reason = db.is_strategy_allowed_for_entry(bad_id, side="LONG")
        assert allowed is False
        assert reason == BLOCKED_DISALLOWED_STRATEGY


@pytest.mark.asyncio
async def test_in_memory_queue_and_parallel_graph_enforce_two_core_whitelist(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "true")
    reset_in_memory_execution_queue()
    q = InMemoryExecutionQueue()

    for bad_id in ("strategy_a", "strategy_b", "strategy_c", "strategy_d", "strategy_e", "scalp_ema_pullback", "POSITION_CHECKER"):
        ok, err = await q.enqueue(
            {
                "broker": "binance",
                "symbol": "BTCUSDT",
                "side": "LONG",
                "strategy_id": bad_id,
                "strategy": bad_id,
                "source": bad_id,
            }
        )
        assert ok is False
        assert err == BLOCKED_DISALLOWED_STRATEGY

    ok_5m, err_5m = await q.enqueue(
        {
            "broker": "binance",
            "symbol": "BTCUSDT",
            "side": "LONG",
            "strategy_id": BREAKOUT_5M_STRATEGY_ID,
            "strategy": BREAKOUT_5M_STRATEGY_ID,
            "source": "langgraph",
        },
        _trigger_instant=False,
    )
    assert ok_5m is True, err_5m

    ok_15m, err_15m = await q.enqueue(
        {
            "broker": "bybit",
            "symbol": "ETHUSDT",
            "side": "SHORT",
            "strategy_id": MTF_15M_STRATEGY_ID,
            "strategy": MTF_15M_STRATEGY_ID,
            "source": "langgraph",
        },
        _trigger_instant=False,
    )
    assert ok_15m is True, err_15m

    from graph.parallel_scalp_graph import load_active_parallel_strategies

    db = StrategyBrainDB(tmp_path / "parallel.sqlite")
    assert load_active_parallel_strategies(db) == []


def test_trade_decision_payload_preserves_5m_and_15m_strategy_ids():
    sig_5m = BreakoutSignal(
        symbol="BTC/USDT:USDT",
        direction="long",
        entry_price=100.0,
        breakout_price=99.5,
        breakout_strength=1.2,
        volume_ratio=1.5,
        atr=1.0,
        atr_pct=1.0,
        stop_loss=98.0,
        take_profit=103.0,
        take_profit_1=103.0,
        take_profit_2=105.0,
        risk_reward=2.0,
        donchian_high=99.5,
        donchian_low=97.0,
        setup_type="breakout_langgraph_5m",
        strategy_id="breakout_langgraph_5m",
    )
    td_5m = TradeDecision(
        symbol="BTC/USDT:USDT",
        direction="long",
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=103.0,
        risk_reward=2.0,
        position_size_pct=10.0,
        quantity=1.0,
        signal=sig_5m,
        status="approved",
        thread_id="t1",
        exchange="binance",
        timestamp=datetime.now(timezone.utc),
    )
    p5 = td_5m.to_webhook_payload()
    assert p5["strategy_id"] == "breakout_langgraph_5m"
    assert p5["strategy"] == "breakout_langgraph_5m"
    assert p5["timeframe"] == "5m"

    sig_15m = sig_5m.model_copy(
        update={
            "setup_type": "mtf_regime_momentum_15m",
            "strategy_id": "mtf_regime_momentum_15m",
        }
    )
    td_15m = td_5m.model_copy(update={"signal": sig_15m})
    p15 = td_15m.to_webhook_payload()
    assert p15["strategy_id"] == "mtf_regime_momentum_15m"
    assert p15["strategy"] == "mtf_regime_momentum_15m"
    assert p15["timeframe"] == "15m"
