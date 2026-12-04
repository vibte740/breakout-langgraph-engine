"""Tests for the LangGraph self-improvement policy loop."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from config.settings import Settings
from graph.self_improvement_graph import (
    SelfImprovementGraphRunner,
    compute_trade_metrics,
    create_self_improvement_graph,
    diagnose_failures,
    fallback_policy_mutation,
)
from services.market_structure import anti_pump_rejection
from services.strategy_policy import load_policy, save_policy


def _trade(**overrides):
    data = {
        "broker": "bybit",
        "mode": "live",
        "symbol": "TAOUSDT",
        "side": "SHORT",
        "entry_price": 170.3,
        "exit_price": 172.7,
        "net_realized_pnl": -1.2,
        "roi_pct": -4.2,
        "time_ms": int(time.time() * 1000),
        "exit_reason": "SL",
        "change_1h_pct": 3.1,
        "close_15m": 172.0,
        "ema_20_15m": 170.5,
        "vwap_15m": 171.2,
        "tp2": 164.92,
        "source": "LANGGRAPH",
    }
    data.update(overrides)
    return data


def test_self_improvement_graph_compiles_with_four_nodes():
    workflow = create_self_improvement_graph(
        settings=Settings(_env_file=None), gateway=None, llm=None
    )
    assert set(workflow.nodes) == {
        "collect_telemetry_and_outcomes_node",
        "diagnose_failures_node",
        "deepseek_strategy_optimizer_node",
        "apply_policy_and_notify_node",
    }


def test_metrics_diagnosis_and_fallback_mutation(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(tmp_path / "policy.json"))
    trades = [
        _trade(time_ms=1_796_328_000_000),
        _trade(symbol="JSTUSDT", net_realized_pnl=-0.4, roi_pct=-0.2, time_ms=1_796_328_900_000),
        _trade(symbol="JSTUSDT", net_realized_pnl=-0.3, roi_pct=-0.1, time_ms=1_796_329_200_000),
    ]
    report = {"closed_trades": trades, "open_positions": [], "metrics": compute_trade_metrics(trades)}
    failures = diagnose_failures(report, load_policy(force=True))
    assert "COUNTER_TREND_PUMP_SHORTS" in failures
    assert "REVENGE_REENTRY_BLEED" in failures
    assert "INVERTED_RISK_REWARD" in failures
    mutated = fallback_policy_mutation(report, failures, load_policy(force=True))
    assert mutated["require_htf_ema_vwap_alignment"] is False
    assert mutated["block_short_if_1h_pump_above_pct"] <= 2.5
    assert mutated["single_tp_only"] is False
    assert mutated["tp1_roi"] == pytest.approx(0.08)
    assert mutated["tp2_roi"] == pytest.approx(0.12)
    assert 0.08 <= mutated["sl_roi_min"] <= mutated["sl_roi_max"] <= 0.12
    assert mutated["post_close_symbol_cooldown_minutes"] == 15


def test_self_improvement_run_mutates_policy(tmp_path, monkeypatch):
    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    monkeypatch.setenv(
        "LLM_DIAGNOSIS_STATE_PATH", str(tmp_path / "llm_diag_state.json")
    )
    save_policy(
        {
            "single_tp_only": False,
            "require_htf_ema_vwap_alignment": False,
            "post_close_symbol_cooldown_minutes": 5,
            "block_short_if_1h_pump_above_pct": 5.0,
            "max_margin_usdt": 6.0,
        }
    )
    now_ms = int(time.time() * 1000)
    trades = [
        _trade(time_ms=now_ms),
        _trade(symbol="TAOUSDT", net_realized_pnl=-0.8, roi_pct=-3.0, time_ms=now_ms + 900_000),
    ]
    report = {
        "closed_trades": trades,
        "open_positions": [
            {
                "broker": "bybit",
                "symbol": "TAOUSDT",
                "side": "SHORT",
                "unrealized_roi": -6.2,
                "close_15m": 172.0,
                "ema_20_15m": 170.5,
                "vwap_15m": 171.2,
                "change_1h_pct": 3.2,
            }
        ],
        "metrics": compute_trade_metrics(trades),
    }

    async def _loader():
        return report

    async def _run():
        runner = SelfImprovementGraphRunner(
            settings=Settings(_env_file=None),
            telemetry_loader=_loader,
            use_memory=True,
        )
        try:
            return await runner.run(trigger="test")
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["proposed_policy"]["single_tp_only"] is False
    policy = load_policy(force=True)
    assert policy["single_tp_only"] is False
    assert policy["tp1_roi"] == pytest.approx(0.08)
    assert policy["tp2_roi"] == pytest.approx(0.12)
    assert policy["require_htf_ema_vwap_alignment"] is False
    assert policy["post_close_symbol_cooldown_minutes"] == 15
    assert policy["block_short_if_1h_pump_above_pct"] <= 2.5
    assert (tmp_path / "strategy_evolution_history.jsonl").is_file()


def test_trading_gate_obeys_hot_reloaded_policy_immediately(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(tmp_path / "policy.json"))
    save_policy(
        {
            "allowed_sides": ["LONG", "SHORT"],
            "require_htf_ema_vwap_alignment": True,
            "block_short_if_1h_pump_above_pct": 1.0,
            "single_tp_only": True,
        }
    )
    md = SimpleNamespace(
        closed_candle_close_15m=101.0,
        closed_candle_close_1h=100.5,
        ema_20_15m=100.0,
        ema_50_15m=99.0,
        ema_20_1h=99.5,
        ema_50_1h=98.5,
        vwap_15m=100.2,
        change_1h_pct=1.2,
        change_4h_pct=2.0,
        rsi_15m=60.0,
        ema20_slope_15m=0.2,
        higher_highs_lows_15m=True,
        bias_15m_bos="bullish",
        volume_ratio_15m=2.0,
    )
    assert anti_pump_rejection(md, "SHORT") in {
        "active_pump_detected",
        "counter_trend_pump_blocked",
    }
