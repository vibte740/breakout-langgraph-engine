"""Anti-pump entry rejection and ATR-calibrated single-TP sizing tests."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from models.state import MarketData
from services.market_structure import anti_pump_rejection, atr_calibrated_levels
from services.strategy_service import StrategyService


def _pumping_market() -> MarketData:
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
        bias_5m_bos="bullish",
        bias_15m_bos="bullish",
        bias_1h_bos="bullish",
        closed_candle_close_15m=172.0,
        closed_candle_close_ts_15m=1_796_328_000_000,
        ema_20_15m=170.5,
        ema_50_15m=168.0,
        vwap_15m=171.2,
        adx_15m=28.0,
        volume_ratio_15m=1.8,
        rsi_15m=66.0,
        atr_pct_15m=2.0,
        change_1h_pct=3.0,
        change_4h_pct=4.0,
        ema20_slope_15m=0.3,
        higher_highs_lows_15m=True,
        closed_candle_close_1h=171.8,
        ema_20_1h=169.0,
        ema_50_1h=166.0,
        vwap_1h=170.0,
        adx_1h=26.0,
        volume_ratio_1h=1.5,
    )


def test_short_into_pumping_tao_is_hard_rejected():
    md = _pumping_market()
    reason = anti_pump_rejection(md, "SHORT")
    assert reason in {"active_pump_detected", "counter_trend_pump_blocked"}

    diag: dict = {}
    signal = StrategyService(min_risk_reward=1.5).detect_mtf_regime_momentum(
        md, diagnostics=diag
    )
    # A SHORT is never produced into this pump (a LONG may be valid instead).
    assert signal is None or signal.direction != "short"
    # Even if structure were bearish, the pump-return gate blocks it directly.
    bearish_but_pumping = SimpleNamespace(
        closed_candle_close_15m=100.0, closed_candle_close_1h=100.0,
        ema_20_15m=101.0, ema_50_15m=102.0,
        ema_20_1h=101.0, ema_50_1h=102.0,
        vwap_15m=101.5, change_1h_pct=3.0, change_4h_pct=4.0,
        rsi_15m=55.0, ema20_slope_15m=-0.2,
        higher_highs_lows_15m=False, bias_15m_bos="bearish", volume_ratio_15m=2.0,
    )
    assert anti_pump_rejection(bearish_but_pumping, "SHORT") == "active_pump_detected"


def test_high_atr_coin_gets_atr_stop_and_single_tp_only():
    levels = atr_calibrated_levels(
        entry_price=170.30,
        direction="short",
        atr_pct_15m=2.0,
        leverage=5,
        tick_size=0.01,
        min_risk_reward=0.90,
    )
    assert levels is not None
    # ~1:1 primary: SL 8.8%, TP1 8.0% (60%), TP2 12.0% runner (40%).
    assert levels.sl_roi_pct == pytest.approx(8.8, abs=0.05)
    assert levels.tp1_roi_pct == pytest.approx(8.0, abs=0.05)
    assert levels.tp2_roi_pct == pytest.approx(12.0, abs=0.05)
    assert levels.tp2_price < levels.tp1_price < 170.30 < levels.sl_price


def test_low_atr_coin_respects_minimum_atr_stop_band():
    levels = atr_calibrated_levels(
        entry_price=100.0,
        direction="short",
        atr_pct_15m=0.7,
        leverage=5,
        tick_size=0.01,
    )
    assert levels is not None
    assert levels.sl_roi_pct == pytest.approx(8.8, abs=0.05)
    assert levels.tp1_roi_pct == pytest.approx(8.0, abs=0.05)
    assert levels.tp2_roi_pct == pytest.approx(12.0, abs=0.05)
