"""Tests for the strict closed-5m breakout + 30s impulse-window entry rule."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from config.settings import Settings
from graph.nodes import evaluate_5m_impulse_gate, execute_trade_node
from models.state import (
    AIGatekeeperDecision,
    OHLCV,
    MarketData,
    create_initial_state,
)
from services.strategy_service import StrategyService

SYM = "BTC/USDT:USDT"


def _candle(ts_ms: int, o: float, h: float, l: float, c: float, v: float) -> OHLCV:
    return OHLCV(timestamp=ts_ms, open=o, high=h, low=l, close=c, volume=v)


def _market_data(
    *,
    direction: str,
    age_s: float = 10.0,
    live_price: float | None = None,
    candle_range_mult: float = 1.8,
    atr: float = 1.0,
) -> MarketData:
    now_ms = int(time.time() * 1000)
    close_ts = now_ms - int(age_s * 1000)
    open_ts = close_ts - 300_000
    if direction == "long":
        o, c = 100.1, 101.5
        h = o + candle_range_mult
        l = o
        dh, dl = 100.0, 99.0
    else:
        o, c = 100.1, 98.5
        l = o - candle_range_mult
        h = o
        dh, dl = 101.0, 100.0
    last = _candle(open_ts, o, h, l, c, 2000.0)
    prior = [
        _candle(open_ts - 600_000, 100.0, 100.2, 99.8, 100.0, 1000.0),
        _candle(open_ts - 300_000, 100.0, 100.2, 99.8, 100.0, 1000.0),
    ]
    return MarketData(
        symbol=SYM,
        timeframe="5m",
        ohlcv=prior + [last],
        current_price=float(live_price if live_price is not None else c),
        closed_candle_close=c,
        atr=atr,
        atr_pct=(atr / c) * 100,
        volume_avg_20=1000.0,
        volume_current=2000.0,
        donchian_high=dh,
        donchian_low=dl,
        donchian_mid=(dh + dl) / 2,
        ema_20=100.0,
        ema_50=99.5,
        rsi=60.0,
        adx=30.0,
        swing_high_5m=dh,
        swing_low_5m=dl,
    )


def _strategy() -> StrategyService:
    return StrategyService(
        min_risk_reward=0.1,
        volume_spike_multiplier=1.6,
        min_breakout_volume_multiplier=1.6,
        exhaustion_atr_mult=2.2,
        max_breakout_wick_ratio=0.35,
    )


def _fast_settings() -> Settings:
    return Settings(
        _env_file=None,
        use_roi_sl_tp=True,
        sl_roi_pct=0.08,
        tp1_roi_pct=0.12,
        tp2_roi_pct=0.14,
        target_leverage=10,
        default_leverage=10,
        use_closed_candles=True,
        max_sl_distance_pct=0.045,
        max_total_margin_pct=0.50,
        max_position_notional_usd=500.0,
        min_position_notional_usd=250.0,
        risk_per_trade_pct=1.0,
        max_concurrent_positions=5,
        webhook_cooldown_seconds=0,
        cross_broker_symbol_lock_enabled=False,
        enforce_negative_pnl_standby=False,
        tp_pullback_factor=1.0,
        margin_mode="isolated",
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


def _fake_market() -> SimpleNamespace:
    return SimpleNamespace(
        fetch_account_balance_usdt=AsyncMock(return_value=10_000.0),
        fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
    )


async def _run_execute(signal, market_data):
    state = create_initial_state(
        symbols=[SYM],
        thread_id="perp_breakout:binance:BTC/USDT:USDT:5m",
        exchange="binance",
    )
    state["market_data"][SYM] = market_data
    state["breakout_signals"][SYM] = signal
    state["ai_decisions"][SYM] = AIGatekeeperDecision(
        symbol=SYM, action="approve", confidence=0.9, reasoning="clean impulse"
    )
    webhook = SimpleNamespace(
        send_signal=AsyncMock(
            return_value={
                "success": True,
                "status_code": 200,
                "response": {"status": "ok", "order_id": "ord-5m"},
            }
        )
    )
    with (
        patch("graph.nodes.get_settings", return_value=_fast_settings()),
        patch("graph.nodes.get_webhook_service", AsyncMock(return_value=webhook)),
        patch("graph.nodes.get_market_service", AsyncMock(return_value=_fake_market())),
        patch(
            "services.position_monitor_service.get_position_monitor",
            return_value=_fake_monitor(),
        ),
    ):
        result = await execute_trade_node(state)
    return result, webhook


@pytest.mark.asyncio
async def test_valid_long_and_short_closed_5m_entries_dispatch_exact_roi_levels():
    strategy = _strategy()
    lev = 10.0
    for direction in ("long", "short"):
        md = _market_data(direction=direction)
        signal = strategy.detect_breakout(md)
        assert signal is not None, direction
        assert signal.direction == direction
        assert signal.breakout_candle_close_ts > 0
        assert signal.breakout_candle_close == pytest.approx(md.closed_candle_close)
        signal.confirmed = True

        result, webhook = await _run_execute(signal, md)
        decision = result["trade_decisions"][SYM]
        assert decision is not None, direction
        assert decision.status == "executed", (direction, decision.error)
        assert webhook.send_signal.await_count == 1

        payload = webhook.send_signal.call_args[0][0]
        entry = float(signal.entry_price)
        if direction == "long":
            assert payload["stop_loss"] == pytest.approx(entry * (1 - 0.08 / lev))
            assert payload["tp1"] == pytest.approx(entry * (1 + 0.12 / lev))
            assert payload["tp2"] == pytest.approx(entry * (1 + 0.14 / lev))
        else:
            assert payload["stop_loss"] == pytest.approx(entry * (1 + 0.08 / lev))
            assert payload["tp1"] == pytest.approx(entry * (1 - 0.12 / lev))
            assert payload["tp2"] == pytest.approx(entry * (1 - 0.14 / lev))
        assert payload["origin"] == "lg"
        assert payload["breakout_candle_close_ts"] == signal.breakout_candle_close_ts
        assert payload["breakout_candle_close"] == pytest.approx(signal.breakout_candle_close)


def test_late_entry_after_30s_is_rejected():
    md = _market_data(direction="long", age_s=10.0)
    signal = _strategy().detect_breakout(md)
    assert signal is not None
    close_ts_s = signal.breakout_candle_close_ts / 1000.0
    ok, reason, details = evaluate_5m_impulse_gate(
        signal, md, now_ts=close_ts_s + 31.0
    )
    assert ok is False
    assert reason == "late_5m_window_elapsed"
    assert details["age_s"] > 30


def test_exhausted_blowoff_candle_is_rejected():
    md = _market_data(direction="long", candle_range_mult=3.0, atr=1.0)
    diag: dict = {}
    signal = _strategy().detect_breakout(md, diagnostics=diag)
    assert signal is None
    assert diag["reason"] == "exhausted_5m_candle"
    assert diag["range_atr"] > 2.2


def test_rejection_wick_beyond_35pct_is_rejected():
    md = _market_data(direction="long")
    # Upper rejection wick > 35% while the total range stays <= 2.2 * ATR.
    md.ohlcv[-1].high = 102.28
    diag: dict = {}
    signal = _strategy().detect_breakout(md, diagnostics=diag)
    assert signal is None
    assert diag["reason"] == "excessive_rejection_wick"
    assert diag["wick_ratio"] > 0.35


def test_bounce_back_inside_channel_is_rejected():
    md = _market_data(direction="short", live_price=100.2)
    diag: dict = {}
    signal = _strategy().detect_breakout(md, diagnostics=diag)
    assert signal is None
    assert diag["reason"] == "price_reentered_channel"


def test_chase_beyond_025_atr_is_rejected():
    md = _market_data(direction="short", age_s=5.0)
    signal = _strategy().detect_breakout(md)
    assert signal is not None
    md.current_price = signal.breakout_candle_close - (0.25 * signal.atr) - 0.01
    ok, reason, details = evaluate_5m_impulse_gate(signal, md)
    assert ok is False
    assert reason == "overextended_entry"
    assert details["chase_atr"] > 0.25


@pytest.mark.asyncio
async def test_execute_node_rejects_late_signal_without_dispatch():
    md = _market_data(direction="long", age_s=40.0)
    signal = _strategy().detect_breakout(md)
    assert signal is not None
    signal.confirmed = True
    result, webhook = await _run_execute(signal, md)
    decision = result["trade_decisions"][SYM]
    assert decision.status == "rejected"
    assert decision.error == "late_5m_window_elapsed"
    assert webhook.send_signal.await_count == 0
