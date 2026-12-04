"""Tests for the official DeepSeek AI Gatekeeper wiring."""
from __future__ import annotations

import asyncio
import logging
import time
from unittest.mock import patch

import httpx
import pytest
from openai import APIStatusError

from config.settings import Settings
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


def _state() -> dict:
    state = create_initial_state(symbols=[SYM])
    state["market_data"][SYM] = _market_data()
    state["breakout_signals"][SYM] = _signal()
    return state


def test_deepseek_settings_accept_openai_aliases(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.deepseek.com/v1")
    settings = Settings(_env_file=None)

    assert settings.deepseek_api_base == "https://api.deepseek.com/v1"
    assert settings.deepseek_model == "deepseek-chat"
    assert settings.deepseek_timeout == 15.0


def test_deepseek_base_wins_over_openai_alias(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/custom")
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.deepseek.com/v1")
    settings = Settings(_env_file=None)

    assert settings.deepseek_api_base == "https://api.deepseek.com/custom"


@pytest.mark.asyncio
async def test_gatekeeper_accepts_uppercase_deepseek_action():
    class FakeLLM:
        def __init__(self, **kwargs):
            assert kwargs["base_url"] == "https://api.deepseek.com"
            assert kwargs["timeout"] == 15.0

        async def ainvoke(self, prompt: str):
            return type(
                "Response",
                (),
                {
                    "content": (
                        '{"action":"APPROVE","confidence":0.88,'
                        '"reasoning":"clean breakout","risk_factors":[]}'
                    )
                },
            )()

    with patch("graph.nodes.ChatOpenAI", FakeLLM), patch(
        "graph.nodes.USE_LLM_FOR_ENTRIES", True
    ):
        result = await ai_gatekeeper_node(_state())

    decision = result["ai_decisions"][SYM]
    assert decision.action == "approve"
    assert decision.confidence == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_gatekeeper_logs_http_status_and_body_then_falls_back(caplog):
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    response = httpx.Response(
        503, request=request, json={"error": {"message": "upstream busy"}}
    )
    error = APIStatusError(
        "Service unavailable", response=response, body={"error": {"message": "upstream busy"}}
    )

    class FailingLLM:
        def __init__(self, **kwargs):
            pass

        async def ainvoke(self, prompt: str):
            raise error

    with caplog.at_level(logging.ERROR, logger="graph.nodes"):
        with patch("graph.nodes.ChatOpenAI", FailingLLM), patch(
            "graph.nodes.USE_LLM_FOR_ENTRIES", True
        ):
            result = await ai_gatekeeper_node(_state())

    decision = result["ai_decisions"][SYM]
    assert decision.action == "approve"
    assert decision.risk_factors == ["deepseek_http_fallback"]
    assert "DeepSeek HTTP 503" in caplog.text
    assert "upstream busy" in caplog.text
