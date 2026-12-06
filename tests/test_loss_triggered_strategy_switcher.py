"""Tests for the loss-streak triggered strategy evolution sub-agent."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from services.loss_triggered_strategy_switcher import (
    LossSwitchStore,
    LossTriggerConfig,
    LossTriggeredStrategySwitcher,
    compute_loss_window_metrics,
    dedupe_closed_trades,
    evaluate_loss_trigger,
    next_strategy_id,
    sanitize_strategy_config,
)
from services.strategy_brain_db import StrategyBrainDB


def _trade(
    symbol: str,
    side: str,
    pnl: float,
    ts: int,
    *,
    exit_order_id: str | None = None,
    mode: str = "live",
    exit_reason: str = "SL",
) -> dict:
    return {
        "symbol": symbol,
        "side": side,
        "broker": "binance",
        "mode": mode,
        "net_realized_pnl": pnl,
        "roi_pct": pnl,
        "entry_price": 100.0,
        "exit_price": 99.0,
        "time_ms": ts,
        "exit_reason": exit_reason,
        "exit_order_id": exit_order_id or f"exit-{symbol}-{ts}",
    }


class FakeGateway:
    def __init__(self, trades: list[dict]) -> None:
        self.trades = trades

    async def list_closed_trades(self, limit: int, mode: str | None = None):
        return list(self.trades[:limit])

    async def list_live_positions(self):
        return []


def _window_rows() -> list[dict]:
    # Newest first by time_ms.
    return [
        _trade("BTCUSDT", "LONG", -2.0, 12000),
        _trade("ETHUSDT", "SHORT", 3.0, 11000),
        _trade("SOLUSDT", "LONG", -1.0, 10000),
        _trade("XRPUSDT", "LONG", -0.5, 9000),
        _trade("ADAUSDT", "SHORT", -0.7, 8000),
        _trade("DOGEUSDT", "LONG", 1.0, 7000),
        _trade("LTCUSDT", "LONG", -1.5, 6000),
        _trade("LINKUSDT", "SHORT", -0.8, 5000),
        _trade("AVAXUSDT", "LONG", 0.4, 4000),
        _trade("DOTUSDT", "LONG", -0.9, 3000),
        _trade("TRXUSDT", "LONG", 0.2, 2000),
        _trade("ATOMUSDT", "LONG", -0.3, 1000),
    ]


def test_metrics_dedupe_and_ghost_filtering():
    rows = _window_rows()
    # Ghost/incomplete rows must never enter the metrics.
    rows.append({"symbol": "GHOSTUSDT", "side": "-", "net_pnl": -99, "time_ms": 13000})
    rows.append({"symbol": "NOPNLUSDT", "side": "LONG", "time_ms": 13001})
    # Duplicate of the newest trade but older timestamp -> dedup keeps newest.
    rows.append(_trade("BTCUSDT", "LONG", -2.0, 11999, exit_order_id="exit-BTCUSDT-12000"))

    metrics = compute_loss_window_metrics(rows)

    assert metrics["trades_available"] == 12
    assert metrics["last_5"]["trades"] == 5
    assert metrics["last_5"]["losses"] == 4
    assert metrics["last_5"]["wins"] == 1
    assert metrics["last_5_count"] == 5
    assert metrics["last_5_losses"] == 4
    assert metrics["last_5_wins"] == 1
    assert metrics["last_5_net_pnl"] == pytest.approx(-1.2)
    assert metrics["last_5_win_rate"] == pytest.approx(0.2)
    assert metrics["last_10"]["trades"] == 10
    assert metrics["last_10"]["losses"] == 7
    assert metrics["last_10_count"] == 10
    assert metrics["last_10_losses"] == 7
    assert metrics["last_10_wins"] == 3
    assert metrics["last_10_net_pnl"] == pytest.approx(-3.0)
    # Newest trade is a loss, second is a win -> streak of exactly 1.
    assert metrics["consecutive_losses"] == 1
    assert metrics["by_side"]["LONG"]["losses"] >= 1


def test_dedupe_prefers_newest_duplicate():
    older = _trade("BTCUSDT", "LONG", -1.0, 1000, exit_order_id="same")
    newer = _trade("BTCUSDT", "LONG", 2.0, 2000, exit_order_id="same")
    clean = dedupe_closed_trades([older, newer])
    assert len(clean) == 1
    assert clean[0]["net_pnl"] == pytest.approx(2.0)


def test_evaluate_loss_trigger_variants():
    config = LossTriggerConfig()
    triggered = compute_loss_window_metrics(_window_rows()[:5])
    result = evaluate_loss_trigger(triggered, config)
    assert result["triggered"] is True
    assert any("last_5_losses" in r for r in result["reasons"])

    # All winners -> no trigger.
    winners = [
        _trade(f"WIN{i}USDT", "LONG", 1.0, 10000 + i) for i in range(10)
    ]
    calm = evaluate_loss_trigger(compute_loss_window_metrics(winners), config)
    assert calm["triggered"] is False

    # Consecutive-loss trigger only needs a confirmed streak.
    streak = [
        _trade(f"LOSS{i}USDT", "LONG", -1.0, 10000 + i) for i in range(5)
    ]
    streak_metrics = compute_loss_window_metrics(streak)
    assert streak_metrics["consecutive_losses"] == 5
    assert evaluate_loss_trigger(streak_metrics, config)["triggered"] is True


def test_next_strategy_id_skips_used_letters():
    assert next_strategy_id({"strategy_baseline", "pulse15_scalp_guard", "strategy_b"}) == "strategy_c"
    assert next_strategy_id({"strategy_c", "strategy_d"}) == "strategy_e"


def test_sanitize_strategy_config_clamps_hard_envelope():
    cfg = sanitize_strategy_config(
        {
            "leverage": 20,
            "margin_mode": "cross",
            "margin_usdt": 100,
            "max_margin_usdt": 200,
            "sl_roi_min": 0.5,
            "sl_roi_max": 0.9,
            "tp1_roi": 0.02,
            "tp2_roi": 0.01,
            "post_close_symbol_cooldown_minutes": 1,
            "allowed_sides": ["LONG", "BUY", "nonsense"],
            "strategy_mode": "CAPITAL_PROTECTION_STANDBY",
        },
        strategy_id="strategy_c",
        display_name="Evolution C",
    )
    assert cfg["strategy_id"] == "strategy_c"
    assert cfg["leverage"] == 5
    assert cfg["margin_mode"] == "isolated"
    assert cfg["margin_usdt"] <= 6.0
    assert cfg["max_margin_usdt"] <= 6.0
    assert 0.03 <= cfg["sl_roi_min"] <= cfg["sl_roi_max"] <= 0.12
    assert cfg["post_close_symbol_cooldown_minutes"] == 15
    assert cfg["allowed_sides"] == ["LONG"]
    assert cfg["strategy_mode"] == "ACTIVE_LIVE_AND_DEMO"


def test_sanitize_nested_deepseek_schema():
    cfg = sanitize_strategy_config(
        {
            "strategy_id": "strategy_c",
            "display_name": "Strategy C - Adaptive Loss-Recovery Regime",
            "diagnosis": "Counter-trend shorts bled during a BTC uptrend.",
            "timeframe_rules": {
                "primary_tf": "15m",
                "htf_tf": "1h",
                "require_closed_candle": True,
            },
            "entry_rules": {
                "allowed_sides": ["LONG"],
                "min_adx": 24.0,
                "max_extension_atr": 0.45,
                "block_counter_trend_pump_shorts": True,
                "symbol_cooldown_minutes": 30,
            },
            "exit_and_risk_rules": {
                "leverage": 5,
                "margin_usdt": 5.5,
                "max_margin_usdt": 6.0,
                "sl_roi_pct": 0.075,
                "tp1_roi_pct": 0.11,
                "tp2_roi_pct": 0.16,
                "single_tp_only": False,
                "max_concurrent_positions": 3,
            },
            "sub_agent_bindings": {
                "market_agent": {"enabled": True},
                "strategy_agent": {"enabled": True},
                "backtest_rag_agent": {"enabled": True},
                "risk_auditor": {"enabled": True},
                "guardian_agent": {"enabled": True},
            },
        },
        strategy_id="strategy_c",
        display_name="Strategy C - Adaptive Loss-Recovery Regime",
    )
    assert cfg["allowed_sides"] == ["LONG"]
    assert cfg["min_adx"] == pytest.approx(24.0)
    assert cfg["max_extension_atr"] == pytest.approx(0.45)
    assert cfg["require_closed_candle"] is True
    assert cfg["sl_roi_min"] == pytest.approx(0.075)
    assert cfg["sl_roi_max"] == pytest.approx(0.075)
    assert cfg["tp1_roi"] == pytest.approx(0.11)
    assert cfg["tp2_roi"] == pytest.approx(0.16)
    assert cfg["post_close_symbol_cooldown_minutes"] == 30
    assert cfg["cooldown_minutes"] == 30
    assert cfg["block_counter_trend_pump_shorts"] is True
    assert cfg["block_short_if_1h_pump_above_pct"] == pytest.approx(2.0)
    assert cfg["max_concurrent_positions"] == 3
    assert cfg["margin_usdt"] == pytest.approx(5.5)
    assert cfg["sub_agent_bindings"]["guardian_agent"]["enabled"] is True
    assert cfg["sub_agent_overrides"]["guardian_agent"]["enabled"] is True
    assert cfg["diagnosis"].startswith("Counter-trend shorts")
    assert cfg["rationale"].startswith("Counter-trend shorts")


def test_sanitize_accepts_percentage_point_roi():
    cfg = sanitize_strategy_config(
        {"exit_and_risk_rules": {"sl_roi_pct": 7.5, "tp1_roi_pct": 11}},
        strategy_id="strategy_d",
        display_name="Strategy D",
    )
    assert cfg["sl_roi_min"] == pytest.approx(0.075)
    assert cfg["tp1_roi"] == pytest.approx(0.11)


def test_guardrails_cooldown_circuit_and_new_trades():
    store = LossSwitchStore(":memory:")
    now = 1_000_000.0
    switcher = LossTriggeredStrategySwitcher(
        settings=SimpleNamespace(),
        brain_db=object(),
        state_db_path=":memory:",
        enable_llm=False,
        clock=lambda: now,
    )
    trades = [_trade("BTCUSDT", "LONG", -1.0, int(now * 1000) - 1000)]

    cooling = switcher.evaluate_guardrails(
        {"last_switch_ts": now - 60.0}, {}, trades, now=now
    )
    assert cooling["allowed"] is False
    assert "cooldown" in cooling["reason"]

    circuited = switcher.evaluate_guardrails(
        {"circuit_open_until": now + 600.0}, {}, trades, now=now
    )
    assert circuited["allowed"] is False
    assert "circuit" in circuited["reason"]

    awaiting = switcher.evaluate_guardrails(
        {"last_switch_trade_ts_ms": int(now * 1000)},
        {},
        trades,
        now=now,
    )
    assert awaiting["allowed"] is False
    assert "awaiting_new_trades" in awaiting["reason"]

    fresh = switcher.evaluate_guardrails(
        {"last_switch_trade_ts_ms": int(now * 1000) - 5000,
         "switches": [now - 30.0]},
        {},
        [_trade("ETHUSDT", "LONG", -1.0, int(now * 1000) - 100)],
        now=now,
    )
    # Cooldown still blocks because the last switch was 30s ago.
    assert fresh["allowed"] is False


class FakeLLM:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[str] = []

    async def ainvoke(self, prompt: str):
        self.calls.append(prompt)
        return SimpleNamespace(content=json.dumps(self.payload))


@pytest.mark.asyncio
async def test_design_strategy_uses_deepseek_nested_schema(tmp_path: Path):
    brain = StrategyBrainDB(db_path=tmp_path / "strategy_brain.sqlite")
    payload = {
        "strategy_id": "strategy_c",
        "display_name": "Strategy C - Adaptive Loss-Recovery Regime",
        "diagnosis": "SHORT entries failed during a BTC uptrend.",
        "timeframe_rules": {
            "primary_tf": "15m",
            "htf_tf": "1h",
            "require_closed_candle": True,
        },
        "entry_rules": {
            "allowed_sides": ["SHORT"],
            "min_adx": 22.0,
            "max_extension_atr": 0.4,
            "block_counter_trend_pump_shorts": True,
            "symbol_cooldown_minutes": 30,
        },
        "exit_and_risk_rules": {
            "leverage": 5,
            "margin_usdt": 5.5,
            "max_margin_usdt": 6.0,
            "sl_roi_pct": 0.075,
            "tp1_roi_pct": 0.11,
            "tp2_roi_pct": 0.16,
            "single_tp_only": False,
            "max_concurrent_positions": 3,
        },
        "sub_agent_bindings": {"guardian_agent": {"enabled": True}},
    }
    llm = FakeLLM(payload)
    switcher = LossTriggeredStrategySwitcher(
        settings=SimpleNamespace(),
        llm=llm,
        brain_db=brain,
        state_db_path=tmp_path / "strategy_brain.sqlite",
        enable_llm=True,
    )
    metrics = compute_loss_window_metrics(_window_rows())
    design = await switcher.design_strategy(
        metrics=metrics,
        trades=_window_rows(),
        regime={"symbols": {}},
        current_strategy=brain.get_brain_snapshot(),
        trigger_reasons=["last_5_losses=4>=3"],
    )

    assert design["ai_used"] is True
    assert design["model_used"] == "deepseek-reasoner"
    cfg = design["config"]
    assert cfg["strategy_id"] == "strategy_c"
    assert cfg["allowed_sides"] == ["SHORT"]
    assert cfg["sl_roi_min"] == pytest.approx(0.075)
    assert cfg["tp1_roi"] == pytest.approx(0.11)
    assert cfg["tp2_roi"] == pytest.approx(0.16)
    assert cfg["post_close_symbol_cooldown_minutes"] == 30
    assert cfg["diagnosis"].startswith("SHORT entries")
    assert cfg["sub_agent_overrides"]["guardian_agent"]["enabled"] is True
    assert llm.calls and "Return ONE JSON object only" in llm.calls[0]
    assert "diagnosis" in llm.calls[0]


async def _run_switcher(tmp_path: Path, monkeypatch, *, enable_llm: bool = True):
    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    # Keep the qdrant lesson write off the network.
    fake_qdrant = SimpleNamespace(record_lesson=lambda lesson: "ok")
    monkeypatch.setattr(
        "services.qdrant_rag_memory.get_qdrant_rag_memory", lambda: fake_qdrant
    )

    brain = StrategyBrainDB(db_path=tmp_path / "strategy_brain.sqlite")
    losing = [
        _trade(f"LOSS{i}USDT", "LONG", -1.0, 100_000 + i) for i in range(6)
    ]
    switcher = LossTriggeredStrategySwitcher(
        settings=SimpleNamespace(),
        gateway=FakeGateway(losing),
        brain_db=brain,
        state_db_path=tmp_path / "strategy_brain.sqlite",
        enable_llm=enable_llm,
    )
    # Do not read production journals during the test.
    switcher._candidate_trade_db_paths = lambda: []  # type: ignore[assignment]
    result = await switcher.run_once("test")
    return switcher, brain, result, policy_path


@pytest.mark.asyncio
async def test_run_once_switches_strategy_with_deterministic_fallback(
    tmp_path: Path, monkeypatch
):
    switcher, brain, result, policy_path = await _run_switcher(
        tmp_path, monkeypatch, enable_llm=False
    )

    assert result["status"] == "switched"
    assert result["applied"] is True
    new_id = result["switch"]["to_strategy_id"]
    assert new_id == "strategy_c"
    assert brain.get_brain_snapshot()["active_strategy_id"] == new_id

    snap = brain.get_brain_snapshot()
    assert snap["strategies"][new_id]["status"] == "ACTIVE"
    assert snap["strategies"]["strategy_baseline"]["status"] == "STOPPED"

    # Policy overlay applied atomically to the hot path.
    assert policy_path.exists()
    policy = json.loads(policy_path.read_text())
    assert policy["policy_updated"] is True

    # Audit + guardrail state persisted.
    conn = sqlite3.connect(str(tmp_path / "strategy_brain.sqlite"))
    conn.row_factory = sqlite3.Row
    audit = conn.execute(
        "SELECT * FROM loss_switch_audit ORDER BY id DESC LIMIT 1"
    ).fetchone()
    state = conn.execute("SELECT * FROM loss_switch_state WHERE id=1").fetchone()
    conn.close()
    assert audit is not None
    assert audit["to_strategy_id"] == new_id
    assert audit["ai_used"] == 0
    assert state["last_switch_strategy_id"] == new_id

    history = policy_path.parent / "strategy_evolution_history.jsonl"
    assert history.exists()
    assert new_id in history.read_text()

    # Second immediate run is blocked by cooldown or the new-trades gate.
    second = await switcher.run_once("test")
    assert second["status"] in {"guard_blocked", "no_loss_trigger"}
    assert brain.get_brain_snapshot()["active_strategy_id"] == new_id


@pytest.mark.asyncio
async def test_run_once_no_trigger_when_profitable(tmp_path: Path, monkeypatch):
    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    monkeypatch.setattr(
        "services.qdrant_rag_memory.get_qdrant_rag_memory",
        lambda: SimpleNamespace(record_lesson=lambda lesson: "ok"),
    )
    brain = StrategyBrainDB(db_path=tmp_path / "strategy_brain.sqlite")
    winners = [
        _trade(f"WIN{i}USDT", "LONG", 1.0, 100_000 + i) for i in range(10)
    ]
    switcher = LossTriggeredStrategySwitcher(
        settings=SimpleNamespace(),
        gateway=FakeGateway(winners),
        brain_db=brain,
        state_db_path=tmp_path / "strategy_brain.sqlite",
        enable_llm=False,
    )
    switcher._candidate_trade_db_paths = lambda: []  # type: ignore[assignment]
    result = await switcher.run_once("test")

    assert result["status"] == "no_loss_trigger"
    assert result["applied"] is False
    assert brain.get_brain_snapshot()["active_strategy_id"] == "strategy_baseline"


@pytest.mark.asyncio
async def test_graph_routes_and_switches(tmp_path: Path, monkeypatch):
    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    monkeypatch.setattr(
        "services.qdrant_rag_memory.get_qdrant_rag_memory",
        lambda: SimpleNamespace(record_lesson=lambda lesson: "ok"),
    )
    from graph.strategy_evolution_subagent import StrategyEvolutionGraphRunner

    brain = StrategyBrainDB(db_path=tmp_path / "strategy_brain.sqlite")
    losing = [
        _trade(f"LOSS{i}USDT", "SHORT", -1.0, 100_000 + i) for i in range(6)
    ]
    switcher = LossTriggeredStrategySwitcher(
        settings=SimpleNamespace(),
        gateway=FakeGateway(losing),
        brain_db=brain,
        state_db_path=tmp_path / "strategy_brain.sqlite",
        enable_llm=False,
    )
    switcher._candidate_trade_db_paths = lambda: []  # type: ignore[assignment]
    runner = StrategyEvolutionGraphRunner(switcher=switcher)
    try:
        result = await runner.run(trigger="test")
    finally:
        await runner.close()

    applied = result.get("applied") or {}
    assert applied.get("applied") is True
    assert applied.get("to_strategy_id") == "strategy_c"
    assert brain.get_brain_snapshot()["active_strategy_id"] == "strategy_c"
