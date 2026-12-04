"""Qdrant RAG memory ingestion/retrieval and LangGraph wiring tests."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from qdrant_client import QdrantClient

from graph.self_improvement_graph import SelfImprovementGraphRunner
from models.state import AIGatekeeperDecision, BreakoutSignal, MarketData, create_initial_state
from services.qdrant_rag_memory import (
    LESSONS_COLLECTION,
    LOGS_COLLECTION,
    TRADE_COLLECTION,
    QdrantRAGMemory,
    _HashedEmbedder,
    _regime_key,
)


def _rag() -> QdrantRAGMemory:
    return QdrantRAGMemory(
        client=QdrantClient(":memory:"),
        embedder=_HashedEmbedder(),
        dim=384,
    )


def _trade(**overrides):
    data = {
        "broker": "bybit",
        "mode": "live",
        "symbol": "TAOUSDT",
        "side": "SHORT",
        "strategy": "mtf_regime_momentum_15m",
        "leverage": 5,
        "entry_price": 170.3,
        "exit_price": 172.7,
        "entry_order_id": "entry-1",
        "exit_order_id": "exit-1",
        "net_realized_pnl": -1.2,
        "roi_pct": -4.2,
        "exit_reason": "SL",
        "change_1h_pct": 3.2,
        "atr_pct": 2.0,
        "market_regime_15m": _regime_key(3.2, 2.0, "SHORT"),
        "time_ms": 1_796_328_000_000,
    }
    data.update(overrides)
    return data


def test_collections_upsert_and_dedup():
    rag = _rag()
    rag.ensure_collections()
    assert rag.count_points() == {
        TRADE_COLLECTION: 0,
        LESSONS_COLLECTION: 0,
        LOGS_COLLECTION: 0,
    }
    assert rag.upsert_trade(_trade())
    assert rag.upsert_trade(_trade())  # same deterministic UUID
    counts = rag.count_points()
    assert counts[TRADE_COLLECTION] == 1


def test_counter_trend_short_retrieves_matching_sl_lessons():
    rag = _rag()
    rag.upsert_trade(_trade())
    rag.record_lesson(
        {
            "narrative": "SHORT into a >2% 1h pump on TAOUSDT caused stop-hunt",
            "diagnosis_summary": "COUNTER_TREND_PUMP_SHORTS",
            "failures": ["COUNTER_TREND_PUMP_SHORTS"],
        }
    )
    result = rag.retrieve_similar_experiences(
        {
            "symbol": "TAOUSDT",
            "side": "SHORT",
            "strategy": "mtf_regime_momentum_15m",
            "change_1h_pct": 3.1,
            "atr_pct": 2.1,
            "market_regime_15m": "pump_short",
        }
    )
    assert result["historical_win_rate_similar"] == 0.0
    assert result["avg_pnl_similar"] < 0
    assert any("TAOUSDT" in warning or "pump" in warning.lower() for warning in result["matching_failure_warnings"])
    assert any("pump" in lesson.lower() for lesson in result["relevant_lessons"])
    assert "QDRANT RAG MEMORY" in result["context_block"]


def _market_data() -> MarketData:
    return MarketData(
        symbol="TAO/USDT:USDT",
        timeframe="5m",
        ohlcv=[],
        current_price=171.8,
        atr=3.0,
        atr_pct=1.75,
        volume_avg_20=1000.0,
        volume_current=1800.0,
        donchian_high=171.0,
        donchian_low=165.0,
        donchian_mid=168.0,
        ema_20=171.0,
        ema_50=168.0,
        rsi=66.0,
        adx=30.0,
        bias_5m_trend="bullish",
        bias_15m_trend="bullish",
        bias_1h_trend="bullish",
        closed_candle_close_15m=172.0,
        ema_20_15m=170.5,
        ema_50_15m=168.0,
        vwap_15m=171.2,
        adx_15m=28.0,
        volume_ratio_15m=1.8,
        rsi_15m=66.0,
        atr_pct_15m=2.0,
        change_1h_pct=3.2,
        closed_candle_close_1h=171.8,
        ema_20_1h=169.0,
        ema_50_1h=166.0,
        vwap_1h=170.0,
    )


def test_gatekeeper_prompt_contains_qdrant_rag_context(monkeypatch):
    monkeypatch.setenv("QDRANT_RAG_ENABLED", "true")
    rag = _rag()
    rag.record_lesson(
        {
            "narrative": "Never SHORT TAOUSDT while 1h pump > +2%: repeated SL",
            "diagnosis_summary": "COUNTER_TREND_PUMP_SHORTS",
        }
    )

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        async def ainvoke(self, prompt):
            FakeLLM.prompt = prompt
            return type("Resp", (), {"content": '{"action":"REJECT","confidence":0.95,"reasoning":"pump short","risk_factors":[]}'})()

    state = create_initial_state(symbols=["TAO/USDT:USDT"], exchange="bybit")
    state["market_data"]["TAO/USDT:USDT"] = _market_data()
    state["breakout_signals"]["TAO/USDT:USDT"] = BreakoutSignal(
        symbol="TAO/USDT:USDT",
        direction="short",
        entry_price=171.8,
        breakout_price=171.0,
        breakout_strength=0.5,
        volume_ratio=1.8,
        atr=3.0,
        atr_pct=1.75,
        stop_loss=174.0,
        take_profit=169.0,
        risk_reward=1.5,
        donchian_high=171.0,
        donchian_low=165.0,
        confirmed=True,
    )

    with patch("services.qdrant_rag_memory._memory", rag), patch(
        "graph.nodes.ChatOpenAI", FakeLLM
    ), patch("graph.nodes.USE_LLM_FOR_ENTRIES", True), patch(
        "graph.nodes.get_market_service", AsyncMock(return_value=SimpleNamespace())
    ):
        result = asyncio.run(
            __import__("graph.nodes", fromlist=["ai_gatekeeper_node"]).ai_gatekeeper_node(state)
        )

    assert "QDRANT RAG MEMORY" in FakeLLM.prompt
    assert "Never SHORT TAOUSDT" in FakeLLM.prompt
    decision = result["ai_decisions"]["TAO/USDT:USDT"]
    assert decision.action == "reject"


def test_self_improvement_loop_writes_lessons_to_qdrant(tmp_path, monkeypatch):
    monkeypatch.setenv("QDRANT_RAG_ENABLED", "true")
    monkeypatch.setenv(
        "LLM_DIAGNOSIS_STATE_PATH", str(tmp_path / "llm_diag_state.json")
    )
    rag = _rag()
    monkeypatch.setattr("services.qdrant_rag_memory._memory", rag, raising=False)
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(tmp_path / "policy.json"))
    now_ms = int(time.time() * 1000)
    report = {
        "closed_trades": [
            _trade(time_ms=now_ms),
            _trade(exit_order_id="exit-2", time_ms=now_ms + 900_000),
        ],
        "open_positions": [],
        "metrics": {
            "wins": 0,
            "losses": 2,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl_last_15": -2.4,
            "avg_win_usdt": 0.0,
            "avg_loss_usdt": 1.2,
            "consecutive_losses": 2,
            "losing_sides": ["SHORT", "SHORT"],
            "revenge_reentry_losses": 1,
            "premature_manual_exits": 0,
            "pump_short_losses": 2,
            "tp2_runner_losses": 1,
        },
    }

    async def _loader():
        return report

    async def _run():
        runner = SelfImprovementGraphRunner(
            telemetry_loader=_loader,
            use_memory=True,
        )
        try:
            return await runner.run(trigger="test")
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["proposed_policy"]["single_tp_only"] is False
    counts = asyncio.run(asyncio.to_thread(rag.count_points))
    assert counts[LESSONS_COLLECTION] >= 1
