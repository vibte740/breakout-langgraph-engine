"""Closed 5m confirmation + 15m structure entry tests (5x)."""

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
    age_s: float = 5.0,
    live_price: float | None = None,
    range_size: float = 0.8,
    atr: float = 0.6,
    bias_5m: str | None = None,
    bias_15m: str | None = None,
    swing_15m_high: float = 105.0,
    swing_15m_low: float = 95.0,
) -> MarketData:
    now_ms = int(time.time() * 1000)
    close_ts = now_ms - int(age_s * 1000)
    open_ts = close_ts - 300_000
    if direction == "long":
        o, c = 100.2, 100.9
        h, l = c + 0.1, o
        dh, dl = 100.0, 99.0
    else:
        o, c = 99.8, 99.1
        h, l = o, c - 0.1
        dh, dl = 101.0, 100.0
    last = _candle(open_ts, o, h, l, c, 1750.0)
    prior = [
        _candle(open_ts - 120_000, 100.0, 100.2, 99.8, 100.0, 1000.0),
        _candle(open_ts - 60_000, 100.0, 100.2, 99.8, 100.0, 1000.0),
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
        volume_current=1750.0,
        donchian_high=dh,
        donchian_low=dl,
        donchian_mid=(dh + dl) / 2,
        ema_20=100.0,
        ema_50=99.5,
        rsi=60.0,
        adx=30.0,
        swing_high_5m=dh,
        swing_low_5m=dl,
        bias_5m_trend=bias_5m or ("bullish" if direction == "long" else "bearish"),
        bias_15m_trend=bias_15m or ("bullish" if direction == "long" else "bearish"),
        bias_5m_bos="bullish" if direction == "long" else "bearish",
        bias_15m_bos="bullish" if direction == "long" else "bearish",
        bias_5m_swing_high=dh,
        bias_5m_swing_low=dl,
        bias_15m_swing_high=swing_15m_high,
        bias_15m_swing_low=swing_15m_low,
    )


def _strategy() -> StrategyService:
    return StrategyService(
        min_risk_reward=0.1,
        volume_spike_multiplier=1.75,
        min_breakout_volume_multiplier=1.75,
        exhaustion_atr_mult=1.8,
        max_breakout_wick_ratio=0.35,
        max_single_bar_spike_pct=0.01,
        require_htf_alignment=True,
    )


def _fast_settings() -> Settings:
    return Settings(
        _env_file=None,
        use_roi_sl_tp=True,
        min_risk_reward=0.85,
        trading_hours_enabled=False,
        funding_guard_enabled=False,
        sl_roi_pct=0.065,
        tp1_roi_pct=0.08,
        tp2_roi_pct=0.12,
        tp1_close_pct=0.50,
        tp2_close_pct=0.50,
        tp3_close_pct=0.0,
        target_leverage=5,
        default_leverage=5,
        use_closed_candles=True,
        max_sl_distance_pct=0.045,
        max_total_margin_pct=0.50,
        max_position_notional_usd=500.0,
        min_position_notional_usd=250.0,
        risk_per_trade_pct=1.0,
        max_concurrent_positions=5,
        # Pin the window: _env_file=None still reads os.environ, and the
        # production .env now sets 120s.
        impulse_window_seconds=30.0,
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
        symbol=SYM, action="approve", confidence=0.9, reasoning="clean 5m impulse"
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
async def test_valid_long_and_short_5m_breakouts_dispatch_exact_5x_roi_levels():
    strategy = _strategy()
    lev = 5.0
    for direction in ("long", "short"):
        md = _market_data(direction=direction)
        signal = strategy.detect_breakout(md)
        assert signal is not None, direction
        assert signal.direction == direction
        assert signal.breakout_candle_close_ts > 0
        assert signal.bias_5m_trend == ("bullish" if direction == "long" else "bearish")
        assert signal.bias_15m_trend == signal.bias_5m_trend
        signal.confirmed = True

        result, webhook = await _run_execute(signal, md)
        decision = result["trade_decisions"][SYM]
        assert decision is not None, direction
        assert decision.status == "executed", (direction, decision.error)
        assert webhook.send_signal.await_count == 1

        payload = webhook.send_signal.call_args[0][0]
        entry = float(signal.entry_price)
        # Preferred brackets: 8.8% SL, 8.0% TP1 (60%), 12.0% TP2 (40%).
        assert 8.0 <= payload["sl_roi_pct"] <= 12.0 + 1e-6
        assert payload["tp1_roi_pct"] >= 8.0 - 1e-6
        assert payload["tp2"] > 0
        assert payload["tp2_roi_pct"] >= 12.0 - 1e-6
        assert payload["tp3"] == 0
        if direction == "long":
            assert payload["stop_loss"] == pytest.approx(entry * (1 - payload["sl_roi_pct"] / 100 / lev))
            assert payload["tp1"] == pytest.approx(entry * (1 + payload["tp1_roi_pct"] / 100 / lev))
        else:
            assert payload["stop_loss"] == pytest.approx(entry * (1 + payload["sl_roi_pct"] / 100 / lev))
            assert payload["tp1"] == pytest.approx(entry * (1 - payload["tp1_roi_pct"] / 100 / lev))
        assert payload["leverage"] == 5
        assert payload["origin"] == "lg"
        assert payload["timeframe"] == "15m"
        assert payload["single_tp"] is False
        assert payload["tp_levels"][0]["close_pct"] == pytest.approx(0.6)
        assert payload["tp_levels"][1]["close_pct"] == pytest.approx(0.4)
        assert payload["tp_levels"][2]["close_pct"] == pytest.approx(0.0)


def test_htf_bias_misalignment_is_rejected():
    md = _market_data(direction="long", bias_15m="bearish")
    diag: dict = {}
    signal = _strategy().detect_breakout(md, diagnostics=diag)
    assert signal is None
    assert diag["reason"] == "htf_bias_misaligned"
    assert diag["bias_15m"] == "bearish"


def test_late_entry_after_30s_is_rejected():
    md = _market_data(direction="long", age_s=5.0)
    signal = _strategy().detect_breakout(md)
    assert signal is not None
    close_ts_s = signal.breakout_candle_close_ts / 1000.0
    ok, reason, details = evaluate_5m_impulse_gate(signal, md, now_ts=close_ts_s + 31.0)
    assert ok is False
    assert reason == "late_5m_window_elapsed"
    assert details["age_s"] > 30


def test_exhausted_5m_spike_is_rejected():
    md = _market_data(direction="long")
    md.ohlcv[-1].high = md.ohlcv[-1].close + 1.2  # range 1.3 > 1.8 * 0.6
    diag: dict = {}
    signal = _strategy().detect_breakout(md, diagnostics=diag)
    assert signal is None
    assert diag["reason"] == "exhausted_5m_candle"
    assert diag["range_atr"] > 1.8


def test_single_bar_pct_spike_is_rejected_even_with_low_atr():
    md = _market_data(direction="long", atr=10.0)
    md.ohlcv[-1].high = md.ohlcv[-1].close + 1.2  # > 1.0% single-bar range
    diag: dict = {}
    signal = _strategy().detect_breakout(md, diagnostics=diag)
    assert signal is None
    assert diag["reason"] == "single_bar_spike_exhausted"
    assert diag["spike_pct"] > 0.01


def test_rejection_wick_beyond_35pct_is_rejected():
    md = _market_data(direction="long")
    # Small body (0.30) + long upper wick (0.40): wick ratio 57%, range 0.70
    # stays below both the 1.8*ATR exhaustion and the 1.0% single-bar spike.
    md.ohlcv[-1].open = 100.2
    md.ohlcv[-1].close = 100.5
    md.ohlcv[-1].high = 100.9
    md.ohlcv[-1].low = 100.2
    md.current_price = 100.5
    diag: dict = {}
    signal = _strategy().detect_breakout(md, diagnostics=diag)
    assert signal is None
    assert diag["reason"] == "excessive_rejection_wick"
    assert diag["wick_ratio"] > 0.35


def test_clear_path_gate_rejects_opposing_15m_swing():
    strategy = _strategy()
    md = _market_data(direction="long", swing_15m_high=101.5)
    signal = strategy.detect_breakout(md)
    assert signal is not None
    # ROI TP1 at 5x sits above 101.5, so the 15m swing blocks the path.
    tp1 = signal.entry_price * (1 + 0.08 / 5)
    ok, reason = strategy.clear_path_to_tp1(
        direction="long",
        entry_price=signal.entry_price,
        tp1_price=tp1,
        resistance_15m=md.bias_15m_swing_high,
        support_15m=md.bias_15m_swing_low,
    )
    assert ok is False
    assert reason == "opposing_15m_resistance_before_tp1"


def test_chase_beyond_025_atr_is_rejected():
    md = _market_data(direction="short", age_s=3.0)
    signal = _strategy().detect_breakout(md)
    assert signal is not None
    md.current_price = signal.breakout_candle_close - (0.25 * signal.atr) - 0.01
    ok, reason, details = evaluate_5m_impulse_gate(signal, md)
    assert ok is False
    assert reason == "overextended_entry"
    assert details["chase_atr"] > 0.25


@pytest.mark.asyncio
async def test_execute_node_rejects_late_signal_without_dispatch():
    md = _market_data(direction="long", age_s=100.0)
    signal = _strategy().detect_breakout(md)
    assert signal is not None
    signal.confirmed = True
    result, webhook = await _run_execute(signal, md)
    decision = result["trade_decisions"][SYM]
    assert decision.status == "rejected"
    assert decision.error == "late_5m_window_elapsed"
    assert webhook.send_signal.await_count == 0
