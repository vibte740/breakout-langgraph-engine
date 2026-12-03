"""Tests for faster scan/evaluation cadence and preserved risk guardrails."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from config.settings import Settings
from graph.nodes import ai_gatekeeper_node, execute_trade_node
from models.state import (
    AIGatekeeperDecision,
    BreakoutSignal,
    MarketData,
    create_initial_state,
)
from services.market_service import MarketService
from services.strategy_service import StrategyService


def _market_data(symbol: str, price: float = 60_100.0) -> MarketData:
    return MarketData(
        symbol=symbol,
        timeframe="5m",
        ohlcv=[],
        current_price=price,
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


def _signal(symbol: str, direction: str = "long") -> BreakoutSignal:
    return BreakoutSignal(
        symbol=symbol,
        direction=direction,
        entry_price=60_100.0,
        breakout_price=60_100.0,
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


def test_faster_cadence_defaults_keep_risk_guardrails():
    settings = Settings(_env_file=None)

    # Faster cadence
    assert settings.iteration_seconds <= 20
    assert settings.flat_rescan_seconds < settings.iteration_seconds
    assert settings.universe_refresh_seconds <= 60
    assert settings.per_coin_max_concurrency >= 10
    assert settings.ai_gatekeeper_max_concurrency >= 2
    assert settings.volume_spike_multiplier <= 1.75
    assert settings.use_closed_candles is True

    # Guardrails must stay strict
    assert settings.max_concurrent_positions == 15
    assert settings.webhook_cooldown_seconds >= 300
    assert settings.default_leverage >= 1


def test_closed_candle_filter_ignores_partial_volume_spike():
    rows = []
    for i in range(60):
        vol = 5000.0 if i == 59 else 100.0
        rows.append(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": vol,
            }
        )
    df = pd.DataFrame(rows)

    closed = MarketService.calculate_indicators(df, closed_only=True)
    forming = MarketService.calculate_indicators(df, closed_only=False)

    assert closed["volume_current"] == 100.0
    assert forming["volume_current"] == 5000.0
    assert closed["volume_avg_20"] < forming["volume_avg_20"]


def test_detect_breakout_reports_skip_and_pass_diagnostics():
    strategy = StrategyService(volume_spike_multiplier=1.75)

    weak = _market_data("WEAK/USDT:USDT")
    weak.volume_current = 500.0  # 0.5x avg
    diag: dict = {}
    assert strategy.detect_breakout(weak, diagnostics=diag) is None
    assert diag["reason"] == "volume"
    assert diag["volume_ratio"] == pytest.approx(0.5)

    strong = _market_data("STRONG/USDT:USDT")
    strong.volume_current = 2400.0
    diag2: dict = {}
    signal = strategy.detect_breakout(strong, diagnostics=diag2)
    assert signal is not None
    assert diag2["reason"] == "signal"


@pytest.mark.asyncio
async def test_ai_gatekeeper_evaluates_candidates_concurrently():
    symbols = ["AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT"]
    state = create_initial_state(symbols=symbols)
    for sym in symbols:
        state["market_data"][sym] = _market_data(sym)
        state["breakout_signals"][sym] = _signal(sym)

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        async def ainvoke(self, prompt: str):
            await asyncio.sleep(0.15)
            return SimpleNamespace(
                content='{"action":"approve","confidence":0.9,"reasoning":"ok","risk_factors":[]}'
            )

    started = time.monotonic()
    with patch("graph.nodes.ChatOpenAI", FakeLLM):
        result = await ai_gatekeeper_node(state)
    elapsed = time.monotonic() - started

    # Sequential would be >= 0.45s; bounded concurrency should finish near one call.
    assert elapsed < 0.35
    assert all(
        result["ai_decisions"][sym].action == "approve" for sym in symbols
    )


@pytest.mark.asyncio
async def test_cooldown_blocks_same_symbol_flip():
    tid = "perp_breakout:binance:BTC/USDT:USDT:5m"
    sym = "BTC/USDT:USDT"
    state = create_initial_state(symbols=[sym], thread_id=tid, exchange="binance")
    state["market_data"][sym] = _market_data(sym)
    state["breakout_signals"][sym] = _signal(sym, direction="short")
    state["ai_decisions"][sym] = AIGatekeeperDecision(
        symbol=sym, action="approve", confidence=0.9, reasoning="ok"
    )
    state["last_webhook_dispatch_ts"][sym] = time.time()
    state["last_breakout_direction"][sym] = "long"

    webhook = AsyncMock()
    webhook.send_signal = AsyncMock(return_value={"success": True, "status_code": 200})
    monitor = SimpleNamespace(active_positions={})

    with patch("graph.nodes.get_webhook_service", return_value=webhook), patch(
        "services.position_monitor_service.get_position_monitor", return_value=monitor
    ), patch(
        "graph.nodes.get_market_service",
        AsyncMock(return_value=SimpleNamespace(
            fetch_account_balance_usdt=AsyncMock(return_value=None),
            fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
        )),
    ):
        result = await execute_trade_node(state)

    assert webhook.send_signal.await_count == 0
    assert result["trade_decisions"][sym].status == "rejected"
    assert "cooldown" in result["trade_decisions"][sym].error.lower()


@pytest.mark.asyncio
async def test_max_concurrent_positions_still_enforced():
    tid = "perp_breakout:binance:ETH/USDT:USDT:5m"
    sym = "ETH/USDT:USDT"
    state = create_initial_state(symbols=[sym], thread_id=tid, exchange="binance")
    state["active_positions"] = 15
    state["market_data"][sym] = _market_data(sym)
    state["breakout_signals"][sym] = _signal(sym)
    state["ai_decisions"][sym] = AIGatekeeperDecision(
        symbol=sym, action="approve", confidence=0.9, reasoning="ok"
    )

    webhook = AsyncMock()
    webhook.send_signal = AsyncMock(return_value={"success": True, "status_code": 200})
    monitor = SimpleNamespace(active_positions={f"pos{i}": object() for i in range(15)})

    with patch("graph.nodes.get_webhook_service", return_value=webhook), patch(
        "services.position_monitor_service.get_position_monitor", return_value=monitor
    ), patch(
        "graph.nodes.get_market_service",
        AsyncMock(return_value=SimpleNamespace(
            fetch_account_balance_usdt=AsyncMock(return_value=None),
            fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
        )),
    ):
        result = await execute_trade_node(state)

    assert webhook.send_signal.await_count == 0
    assert result["trade_decisions"][sym].status == "rejected"
    assert "max concurrent" in result["trade_decisions"][sym].error.lower()
