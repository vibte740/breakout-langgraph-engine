"""Tests for mtf_regime_momentum_15m, risk caps and the same-side SL breaker."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from config.settings import Settings
from graph.guardian_graph import MAX_DYNAMIC_SL_ROI
from models.state import MarketData
from services.regime_circuit_breaker import (
    DEFAULT_BLOCK_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    RegimeCircuitBreaker,
)
from services.risk_guards import (
    MAX_MARGIN_USDT,
    MAX_NOTIONAL_USDT,
    MIN_MARGIN_USDT,
    MIN_NOTIONAL_USDT,
    clamp_trade_margin,
    clamp_trade_notional,
)
from services.roi_levels import compute_roi_levels
from services.strategy_service import StrategyService
from services.webhook_service import WebhookService


def _market(**overrides) -> MarketData:
    data = dict(
        symbol="XRP/USDT:USDT",
        timeframe="5m",
        ohlcv=[],
        current_price=1.05,
        atr=0.01,
        atr_pct=1.0,
        volume_avg_20=1000.0,
        volume_current=1800.0,
        donchian_high=1.04,
        donchian_low=0.98,
        donchian_mid=1.01,
        ema_20=1.03,
        ema_50=1.0,
        rsi=60.0,
        adx=30.0,
        bias_5m_trend="bullish",
        bias_15m_trend="bullish",
        bias_1h_trend="bullish",
        bias_5m_bos="bullish",
        bias_15m_bos="bullish",
        bias_1h_bos="bullish",
        bias_15m_swing_high=1.045,
        bias_15m_swing_low=0.99,
        closed_candle_close_15m=1.05,
        closed_candle_close_ts_15m=1_796_310_000_000,
        ema_20_15m=1.04,
        ema_50_15m=1.0,
        vwap_15m=1.02,
        adx_15m=25.0,
        volume_ratio_15m=1.8,
        closed_candle_close_1h=1.055,
        ema_20_1h=1.03,
        ema_50_1h=0.99,
        vwap_1h=1.01,
        adx_1h=24.0,
        volume_ratio_1h=1.7,
    )
    data.update(overrides)
    return MarketData(**data)


def _bearish_market(**overrides) -> MarketData:
    data = dict(
        current_price=0.94,
        bias_5m_trend="bearish",
        bias_15m_trend="bearish",
        bias_1h_trend="bearish",
        bias_5m_bos="bearish",
        bias_15m_bos="bearish",
        bias_1h_bos="bearish",
        closed_candle_close_15m=0.95,
        ema_20_15m=0.97,
        ema_50_15m=1.0,
        vwap_15m=0.98,
        adx_15m=26.0,
        closed_candle_close_1h=0.95,
        ema_20_1h=0.98,
        ema_50_1h=1.0,
        vwap_1h=0.99,
        adx_1h=23.0,
        ema20_slope_15m=-0.2,
        rsi_15m=50.0,
        change_1h_pct=0.0,
        change_4h_pct=0.0,
        higher_highs_lows_15m=False,
    )
    data.update(overrides)
    return _market(**data)


def test_long_allowed_only_with_aligned_15m_and_1h_structure():
    strategy = StrategyService(min_risk_reward=1.6)
    diag: dict = {}
    signal = strategy.detect_mtf_regime_momentum(_market(), diagnostics=diag)
    assert signal is not None
    assert signal.direction == "long"
    assert signal.setup_type == "mtf_regime_momentum"
    assert diag["reason"] == "mtf_regime_momentum_signal"


def test_short_is_rejected_when_1h_regime_is_bullish():
    strategy = StrategyService(min_risk_reward=1.6)
    diag: dict = {}
    # 15m bearish but 1h still bullish -> never allow a counter-trend SHORT.
    signal = strategy.detect_mtf_regime_momentum(
        _bearish_market(bias_1h_trend="bullish"), diagnostics=diag
    )
    assert signal is None
    assert diag["reason"] == "regime_not_aligned_both_timeframes"


def test_short_allowed_when_both_timeframes_are_bearish():
    strategy = StrategyService(min_risk_reward=1.6)
    diag: dict = {}
    signal = strategy.detect_mtf_regime_momentum(_bearish_market(), diagnostics=diag)
    assert signal is not None
    assert signal.direction == "short"


def test_adx_and_volume_are_hard_regime_gates():
    strategy = StrategyService(min_risk_reward=1.6)
    low_adx: dict = {}
    assert strategy.detect_mtf_regime_momentum(
        _market(adx_15m=18.0), diagnostics=low_adx
    ) is None
    assert low_adx["reason"] == "regime_adx_below_22"

    low_vol: dict = {}
    assert strategy.detect_mtf_regime_momentum(
        _market(volume_ratio_15m=1.2), diagnostics=low_vol
    ) is not None, "1.2x volume is normal volume and must pass the 1.0x gate"

    thin_vol: dict = {}
    assert strategy.detect_mtf_regime_momentum(
        _market(volume_ratio_15m=0.5), diagnostics=thin_vol
    ) is None
    assert thin_vol["reason"] == "regime_volume_below_1_0x"


def test_two_same_side_sls_block_direction_and_require_opposite_bos(tmp_path):
    breaker = RegimeCircuitBreaker(tmp_path / "breaker.sqlite")
    now = 1_800_000_000.0

    assert breaker.check("SHORT", now=now) == (True, "ok")
    breaker.record_sl("SHORT", now=now)
    assert breaker.check("SHORT", now=now + 60) == (True, "ok")

    result = breaker.record_sl("SHORT", now=now + 120)
    assert result["blocked"] is True
    assert result["hits"] == 2

    # Same direction blocked for 2h.
    allowed, reason = breaker.check("SHORT", now=now + 180)
    assert allowed is False
    assert "short_blocked" in reason
    # Opposite direction needs a fresh 15m BOS/CHOCH.
    allowed, reason = breaker.check("LONG", now=now + 180)
    assert allowed is False
    assert "requires_15m_bos_choch" in reason
    allowed, reason = breaker.check("LONG", bos_15m="bullish", now=now + 180)
    assert allowed is True
    # Block expires after two hours.
    assert breaker.check("SHORT", now=now + DEFAULT_BLOCK_SECONDS + 121) == (True, "ok")
    assert DEFAULT_WINDOW_SECONDS == 7200


def test_new_roi_profile_and_guardian_cap():
    levels = compute_roi_levels(100.0, "long", 5)
    assert levels.sl == pytest.approx(98.24)
    assert levels.tp1 == pytest.approx(101.60)
    assert levels.tp2 == pytest.approx(102.40)
    assert levels.sl_price_pct == pytest.approx(0.0176)
    assert MAX_DYNAMIC_SL_ROI == 0.12


def test_uniform_five_to_seven_margin_across_brokers():
    assert MIN_MARGIN_USDT == 5.0
    assert MAX_MARGIN_USDT == 6.0
    assert MIN_NOTIONAL_USDT == 25.0
    assert MAX_NOTIONAL_USDT == 30.0
    assert clamp_trade_margin(3.0) == 5.0
    assert clamp_trade_margin(5.5) == 5.5
    assert clamp_trade_margin(15.0) == 6.0
    assert clamp_trade_notional(75.0) == 30.0

    settings = Settings(
        _env_file=None,
        webhook_url="https://receiver.example/webhook/all",
        webhook_secret="secret",
        binance_balance_pct=0.28,
        position_balance_pct=0.28,
    )
    assert settings.max_position_margin_usdt == 6.0
    assert settings.max_position_notional_usd == 30.0
    assert settings.sl_roi_pct == 0.088
    assert settings.tp1_roi_pct == 0.08
    assert settings.tp2_roi_pct == 0.12


def test_mtf_regime_handles_missing_15m_volume_ratio_without_attribute_error():
    """Regression: live MarketData has no ``volume_ratio`` attribute.

    When the 15m aggregate is zero the detector must fall back to the raw
    5m volume multiple instead of raising AttributeError mid coin-cycle.
    """
    strategy = StrategyService(min_risk_reward=1.6)
    diag: dict = {}
    market = _market(volume_ratio_15m=0.0, volume_current=1800.0, volume_avg_20=1000.0)
    # Must not raise AttributeError; absence of the 15m aggregate may still
    # cause the downstream anti-pump gate to reject, which is fail-safe.
    strategy.detect_mtf_regime_momentum(market, diagnostics=diag)
    assert diag.get("reason")
    assert diag["volume_ratio_15m"] == pytest.approx(1.8)
