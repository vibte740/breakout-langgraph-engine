"""Tests for fresh 1m pulse gating, profit high-water floor, and margin/leverage guards."""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from graph.nodes import execute_trade_node
from models.state import (
    AIGatekeeperDecision,
    BreakoutSignal,
    MarketData,
    create_initial_state,
)
from services.market_service import MarketService
from services.position_monitor_service import PositionMonitorService, TrackedPosition


def _market_data(symbol: str, price: float = 60_050.0) -> MarketData:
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
    )


def _signal(*, entry: float = 60_050.0, detected_at: float, sl: float = 59_800.0) -> BreakoutSignal:
    return BreakoutSignal(
        symbol="BTC/USDT:USDT",
        direction="long",
        entry_price=entry,
        breakout_price=60_000.0,
        breakout_strength=0.25,
        volume_ratio=2.0,
        atr=200.0,
        atr_pct=0.33,
        stop_loss=sl,
        take_profit=60_400.0,
        risk_reward=2.0,
        donchian_high=60_000.0,
        donchian_low=59_000.0,
        confirmed=True,
        breakout_detected_at=detected_at,
        breakout_candle_close=entry,
        breakout_candle_close_ts=int(time.time() * 1000),
    )


def _state(signal: BreakoutSignal) -> object:
    sym = signal.symbol
    state = create_initial_state(
        symbols=[sym],
        thread_id=f"perp_breakout:binance:{sym}:5m",
        exchange="binance",
    )
    state["market_data"][sym] = _market_data(sym, signal.entry_price)
    state["breakout_signals"][sym] = signal
    state["ai_decisions"][sym] = AIGatekeeperDecision(
        symbol=sym, action="approve", confidence=0.9, reasoning="ok"
    )
    return state


def _fake_monitor() -> SimpleNamespace:
    return SimpleNamespace(
        active_positions={},
        is_symbol_in_cooldown=lambda *a, **k: False,
        remaining_cooldown=lambda *a, **k: 0.0,
        register_position=lambda *a, **k: None,
    )


class _FakeMarket:
    def __init__(self, balance: float = 10_000.0, used_margin: float = 0.0):
        self.balance = balance
        self.used_margin = used_margin
        self.closed: list[dict] = []

    def ohlcv_to_dataframe(self, ohlcv):
        return MarketService.ohlcv_to_dataframe(ohlcv)

    async def fetch_account_balance_usdt(self, exchange_id: str):
        return self.balance

    async def fetch_used_initial_margin_usdt(self, exchange_id: str):
        return self.used_margin

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 40):
        mark = getattr(self, "mark", 100.0)
        now = int(time.time() * 1000)
        return [[now + i * 60_000, mark, mark, mark, mark, 1000.0] for i in range(5)]

    async def close_position_reduce_only(self, **kwargs):
        self.closed.append(kwargs)
        return {"success": True}


@pytest.mark.asyncio
async def test_stale_pulse_is_allowed_when_strict_gate_disabled():
    """The old 1m pulse gate is disabled so valid breakouts are not stalled."""
    signal = _signal(detected_at=time.time() - 120)  # >55s stale
    state = _state(signal)
    webhook = SimpleNamespace(send_signal=AsyncMock(return_value={"success": True}))
    fake_market = _FakeMarket()

    with patch("graph.nodes.get_webhook_service", AsyncMock(return_value=webhook)), \
         patch("graph.nodes.get_market_service", AsyncMock(return_value=fake_market)), \
         patch("services.position_monitor_service.get_position_monitor", return_value=_fake_monitor()):
        result = await execute_trade_node(state)

    decision = result["trade_decisions"][signal.symbol]
    assert decision.status == "executed"
    assert "stale_breakout_pulse_1m_elapsed" not in (decision.error or "")
    webhook.send_signal.assert_awaited_once()


@pytest.mark.asyncio
async def test_fresh_pulse_is_dispatched():
    signal = _signal(detected_at=time.time())
    state = _state(signal)
    webhook = SimpleNamespace(
        send_signal=AsyncMock(return_value={"success": True, "status_code": 200, "response": {"order_id": "abc"}})
    )
    fake_market = _FakeMarket(balance=10_000.0, used_margin=0.0)

    with patch("graph.nodes.get_webhook_service", AsyncMock(return_value=webhook)), \
         patch("graph.nodes.get_market_service", AsyncMock(return_value=fake_market)), \
         patch("services.position_monitor_service.get_position_monitor", return_value=_fake_monitor()):
        result = await execute_trade_node(state)

    decision = result["trade_decisions"][signal.symbol]
    assert decision.status == "executed"
    webhook.send_signal.assert_awaited_once()
    payload = webhook.send_signal.await_args.args[0]
    assert payload["leverage"] == 10
    # Deterministic ROI levels: exact TP1 (12% ROI) / SL (8% ROI), no pullback.
    assert payload["take_profit"] == pytest.approx(signal.take_profit)
    assert payload["stop_loss"] == pytest.approx(signal.stop_loss)


@pytest.mark.asyncio
async def test_50pct_margin_cap_rejects_when_headroom_too_small():
    signal = _signal(detected_at=time.time())
    state = _state(signal)
    webhook = SimpleNamespace(send_signal=AsyncMock(return_value={"success": True}))
    # Balance 1000 => cap 500; used 490 leaves only 10 margin => 100 notional < $250 min.
    fake_market = _FakeMarket(balance=1_000.0, used_margin=490.0)

    with patch("graph.nodes.get_webhook_service", AsyncMock(return_value=webhook)), \
         patch("graph.nodes.get_market_service", AsyncMock(return_value=fake_market)), \
         patch("services.position_monitor_service.get_position_monitor", return_value=_fake_monitor()):
        result = await execute_trade_node(state)

    decision = result["trade_decisions"][signal.symbol]
    assert decision.status == "rejected"
    assert "max_50pct_margin_cap_reached" in decision.error
    webhook.send_signal.assert_not_awaited()


def _pos(*, peak: float, armed: bool, opened_at: float | None = None) -> TrackedPosition:
    return TrackedPosition(
        thread_id="t",
        exchange="binance",
        symbol="BTC/USDT:USDT",
        perp_ticker="BTCUSDT",
        direction="long",
        entry_price=100.0,
        quantity=1.0,
        remaining_qty=1.0,
        stop_loss=1.0,
        initial_sl=1.0,
        breakeven_price=100.0,
        tp1=200.0,
        tp2=300.0,
        tp3=400.0,
        peak_pnl_usdt=peak,
        profit_floor_armed=armed,
        opened_at_ts=opened_at if opened_at is not None else time.time(),
    )


def _settings(**overrides):
    base = dict(
        use_net_pnl=False,
        profit_floor_usdt=0.80,
        post_profit_floor_cooldown_seconds=180,
        taker_fee_rate=0.00055,
        slippage_buffer_pct=0.0005,
        reversal_grace_seconds=300,
        trailing_atr_mult_5m=0.75,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.asyncio
async def test_profit_floor_closes_when_armed_and_dips_below_080():
    settings = _settings()
    monitor = PositionMonitorService(settings=settings)
    monitor._positions["binance:BTC/USDT:USDT"] = _pos(peak=0.95, armed=True)
    market = _FakeMarket()
    market.mark = 100.78  # gross +0.78 < 0.80

    events = await monitor.check_open_positions(market)

    assert market.closed, "expected reduce_only close"
    assert not monitor.active_positions
    assert any(e.get("reason") == "PROFIT_FLOOR_BREACH" for e in events)
    assert monitor.is_symbol_in_cooldown("BTC/USDT:USDT")
    assert monitor.remaining_cooldown("BTC/USDT:USDT") > 0


@pytest.mark.asyncio
async def test_profit_floor_does_not_close_unarmed_or_negative():
    settings = _settings()
    monitor = PositionMonitorService(settings=settings)
    monitor._positions["binance:BTC/USDT:USDT"] = _pos(peak=0.0, armed=False)
    market = _FakeMarket()
    market.mark = 100.50  # +0.50, never armed
    await monitor.check_open_positions(market)
    assert not market.closed
    assert monitor.active_positions

    market.mark = 99.60  # -0.40, never armed
    await monitor.check_open_positions(market)
    assert not market.closed
    assert monitor.active_positions
