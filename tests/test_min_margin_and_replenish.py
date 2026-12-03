"""Minimum live margin floor + per-broker close-to-replenish tests."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from config.settings import Settings
from graph.nodes import execute_trade_node
from models.state import AIGatekeeperDecision, BreakoutSignal, MarketData, create_initial_state
from services.replenishment import ReplenishTracker, broker_open_counts

SYM = "BTC/USDT:USDT"


def _signal() -> BreakoutSignal:
    return BreakoutSignal(
        symbol=SYM,
        direction="long",
        entry_price=100.0,
        breakout_price=100.0,
        breakout_strength=0.2,
        volume_ratio=2.0,
        atr=1.0,
        atr_pct=1.0,
        stop_loss=98.4,
        take_profit=101.6,
        take_profit_1=101.6,
        take_profit_2=102.4,
        take_profit_3=102.4,
        risk_reward=1.25,
        donchian_high=100.0,
        donchian_low=99.0,
        confirmed=True,
        breakout_candle_close=100.0,
        breakout_candle_close_ts=int(time.time() * 1000),
        bias_5m_trend="bullish",
        bias_15m_trend="bullish",
    )


def _market() -> MarketData:
    return MarketData(
        symbol=SYM,
        timeframe="1m",
        ohlcv=[],
        current_price=100.0,
        atr=1.0,
        atr_pct=1.0,
        volume_avg_20=1000.0,
        volume_current=2000.0,
        donchian_high=100.0,
        donchian_low=99.0,
        donchian_mid=99.5,
        ema_20=100.0,
        ema_50=99.5,
        rsi=60.0,
        adx=30.0,
        bias_5m_trend="bullish",
        bias_15m_trend="bullish",
    )


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        target_leverage=5,
        default_leverage=5,
        position_balance_pct=0.25,
        max_total_margin_pct=0.80,
        min_position_margin_usdt=5.0,
        min_position_notional_usd=25.0,
        max_position_notional_usd=0.0,
        use_roi_sl_tp=True,
        sl_roi_pct=0.065,
        tp1_roi_pct=0.10,
        tp2_roi_pct=0.16,
        tp1_close_pct=0.50,
        tp2_close_pct=0.50,
        tp3_close_pct=0.0,
        max_sl_distance_pct=0.045,
        max_concurrent_positions=15,
        webhook_cooldown_seconds=0,
        cross_broker_symbol_lock_enabled=False,
        enforce_negative_pnl_standby=False,
        tp_pullback_factor=1.0,
        margin_mode="isolated",
        trading_hours_enabled=False,
        funding_guard_enabled=False,
    )


def _fake_monitor() -> SimpleNamespace:
    return SimpleNamespace(
        active_positions={},
        is_symbol_in_cooldown=lambda *a, **k: False,
        remaining_cooldown=lambda *a, **k: 0.0,
        is_symbol_active_on_other_broker=lambda *a, **k: False,
        is_symbol_in_standby=lambda *a, **k: False,
        standby_minutes=lambda *a, **k: 0,
        register_position=lambda *a, **k: None,
    )


@pytest.mark.asyncio
async def test_tiny_risk_sizing_is_bumped_to_minimum_25_notional():
    state = create_initial_state(
        symbols=[SYM],
        thread_id="perp_breakout:binance:BTC/USDT:USDT:1m",
        exchange="binance",
        equity_usd=100.0,  # 1% risk / 1.6 SL => ~62.5 USDT notional before floor
    )
    state["market_data"][SYM] = _market()
    state["breakout_signals"][SYM] = _signal()
    state["ai_decisions"][SYM] = AIGatekeeperDecision(
        symbol=SYM, action="approve", confidence=0.9, reasoning="ok"
    )
    webhook = SimpleNamespace(
        send_signal=AsyncMock(
            return_value={"success": True, "status_code": 200, "response": {"order_id": "x"}}
        )
    )
    fake_market = SimpleNamespace(
        fetch_account_balance_usdt=AsyncMock(return_value=10_000.0),
        fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
    )
    with (
        patch("graph.nodes.get_settings", return_value=_settings()),
        patch("graph.nodes.get_webhook_service", AsyncMock(return_value=webhook)),
        patch("graph.nodes.get_market_service", AsyncMock(return_value=fake_market)),
        patch(
            "services.position_monitor_service.get_position_monitor",
            return_value=_fake_monitor(),
        ),
    ):
        result = await execute_trade_node(state)

    decision = result["trade_decisions"][SYM]
    assert decision.status == "executed", decision.error
    payload = webhook.send_signal.call_args[0][0]
    assert payload["quantity"] * payload["entry"] >= 25.0 - 1e-9
    assert payload["leverage"] == 5


def test_three_to_two_positions_fires_immediate_replenish_event():
    tracker = ReplenishTracker(min_positions=3, brokers=("bybit",))
    three = [
        SimpleNamespace(exchange="bybit", symbol="BTCUSDT"),
        SimpleNamespace(exchange="bybit", symbol="ETHUSDT"),
        SimpleNamespace(exchange="bybit", symbol="SOLUSDT"),
    ]
    demo, total = tracker.observe(three)
    assert demo["bybit"] == 3
    assert total["bybit"] == 3
    assert tracker.event.is_set() is False

    two = three[:2]
    demo, total = tracker.observe(two)
    assert demo["bybit"] == 2
    assert total["bybit"] == 2
    assert tracker.event.is_set() is True
    assert tracker.short_brokers(total) == ["bybit"]


def test_live_positions_count_toward_per_broker_minimum():
    tracker = ReplenishTracker(min_positions=3, brokers=("okx",))
    two_demo = [
        SimpleNamespace(exchange="okx", symbol="BTCUSDT"),
        SimpleNamespace(exchange="okx", symbol="ETHUSDT"),
    ]
    _, total = tracker.observe(two_demo, live_counts={"okx": 1})
    assert total["okx"] == 3
    assert tracker.short_brokers(total) == []


def test_per_broker_counts_group_by_exchange():
    counts = broker_open_counts(
        {
            "a": SimpleNamespace(exchange="binance", symbol="BTCUSDT"),
            "b": SimpleNamespace(exchange="bybit", symbol="ETHUSDT"),
            "c": SimpleNamespace(exchange="bybit", symbol="SOLUSDT"),
        }
    )
    assert counts == {"binance": 1, "bybit": 2}
