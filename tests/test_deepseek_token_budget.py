"""DeepSeek token-budget tests: DEMO is zero-token, LIVE is pre-filtered."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from graph import nodes
from graph.nodes import ai_gatekeeper_node
from models.state import BreakoutSignal, MarketData, create_initial_state

SYM = "BTC/USDT:USDT"


def _market_data() -> MarketData:
    return MarketData(
        symbol=SYM,
        timeframe="5m",
        ohlcv=[],
        current_price=60_100.0,
        atr=200.0,
        atr_pct=0.33,
        volume_avg_20=1000.0,
        volume_current=2400.0,
        donchian_high=60_000.0,
        donchian_low=59_000.0,
        donchian_mid=59_500.0,
        ema_20=59_800.0,
        ema_50=59_400.0,
        rsi=61.0,
        adx=28.0,
        bias_5m_trend="bullish",
        bias_15m_trend="bullish",
        bias_5m_bos="bullish",
        bias_15m_bos="bullish",
        bias_5m_swing_high=60_000.0,
        bias_5m_swing_low=59_000.0,
        bias_15m_swing_high=62_000.0,
        bias_15m_swing_low=58_000.0,
    )


def _signal() -> BreakoutSignal:
    return BreakoutSignal(
        symbol=SYM,
        direction="long",
        entry_price=60_100.0,
        breakout_price=60_000.0,
        atr=200.0,
        atr_pct=0.33,
        volume_ratio=2.4,
        breakout_strength=0.5,
        stop_loss=59_800.0,
        take_profit=60_700.0,
        risk_reward=2.0,
        donchian_high=60_000.0,
        donchian_low=59_000.0,
        confirmed=True,
        breakout_candle_close=60_100.0,
        breakout_candle_close_ts=int(time.time() * 1000),
    )


def _state(*, mode: str, origin: str, active_positions: int) -> dict:
    state = create_initial_state(symbols=[SYM])
    state["market_data"][SYM] = _market_data()
    state["breakout_signals"][SYM] = _signal()
    state["mode"] = mode
    state["origin"] = origin
    state["active_positions"] = active_positions
    return state


@pytest.mark.asyncio
async def test_demo_candidates_never_construct_or_call_deepseek():
    state = _state(mode="DEMO", origin="lg_demo_trainer", active_positions=0)

    with patch("graph.nodes.ChatOpenAI") as fake_cls:
        result = await ai_gatekeeper_node(state)

    fake_cls.assert_not_called()
    decision = result["ai_decisions"][SYM]
    assert decision.action == "approve"
    assert decision.risk_factors == ["demo_no_llm"]


@pytest.mark.asyncio
async def test_live_calls_deepseek_with_120_token_cap_and_60s_dedup():
    state = _state(mode="LIVE", origin="lg", active_positions=1)
    calls = {"construct": 0, "invoke": 0, "kwargs": None}

    class FakeLLM:
        def __init__(self, **kwargs):
            calls["construct"] += 1
            calls["kwargs"] = kwargs

        async def ainvoke(self, prompt: str):
            calls["invoke"] += 1
            return SimpleNamespace(
                content='{"action":"APPROVE","confidence":0.85,"reason":"clean 15m continuation"}'
            )

    with patch("graph.nodes.ChatOpenAI", FakeLLM), patch(
        "graph.nodes.USE_LLM_FOR_ENTRIES", True
    ):
        first = await ai_gatekeeper_node(state)
        second = await ai_gatekeeper_node(state)

    assert calls["construct"] == 1
    assert calls["invoke"] == 1  # second tick served from the 60s cache
    assert calls["kwargs"]["max_tokens"] <= 120
    assert first["ai_decisions"][SYM].action == "approve"
    assert second["ai_decisions"][SYM].action == "approve"


@pytest.mark.asyncio
async def test_live_slots_full_skips_deepseek_entirely():
    state = _state(mode="LIVE", origin="lg", active_positions=15)

    with patch("graph.nodes.ChatOpenAI") as fake_cls:
        result = await ai_gatekeeper_node(state)

    fake_cls.assert_not_called()
    decision = result["ai_decisions"][SYM]
    assert decision.action == "reject"
    assert decision.risk_factors == ["live_slots_full_no_llm"]


def test_rag_bullets_are_compacted_to_three_lines():
    from services.llm_service import format_rag_bullets

    context = "\n".join(f"- lesson {i}" for i in range(10))
    rendered = format_rag_bullets(context, limit=3)
    assert rendered.count("\n") == 2
    assert rendered.startswith("- lesson 0")
    assert "lesson 3" not in rendered
