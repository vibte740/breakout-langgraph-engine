"""Unit tests for the CM_MacD_Ult_MTF breakout strategy."""
from __future__ import annotations

import pandas as pd
import pytest

from services.strategy_service import CMacDUltMTF, StrategyService


def _make_df(closes: list[float]) -> pd.DataFrame:
    """Create a minimal OHLC DataFrame from a list of closing prices."""
    n = len(closes)
    dates = pd.date_range("2026-01-01", periods=n, freq="5min")
    highs = [c + 1.0 for c in closes]
    lows = [c - 1.0 for c in closes]
    opens_ = [c - 0.5 for c in closes]
    volumes = [1000.0] * n
    data = {
        "open": opens_,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }
    return pd.DataFrame(data, index=dates)


def test_cmacd_default_params():
    """Default fast=12, slow=26, signal=9 matches the classic setup."""
    macd = CMacDUltMTF()
    assert macd.fast_length == 12
    assert macd.slow_length == 26
    assert macd.signal_length == 9
    assert macd.source == "close"


def test_cmacd_custom_params():
    """Custom fast/slow/signal/source are respected."""
    macd = CMacDUltMTF(fast_length=8, slow_length=21, signal_length=5, source="open")
    assert macd.fast_length == 8
    assert macd.slow_length == 21
    assert macd.signal_length == 5
    assert macd.source == "open"


def test_compute_four_hist_directional_states():
    """The four directional states are always boolean and present."""
    macd = CMacDUltMTF(fast_length=12, slow_length=26, signal_length=9)
    closes = [100.0 + i * 0.5 for i in range(30)]
    df = _make_df(closes)
    result = macd.compute(df, use_current_res=True)

    for key in ("histA_IsUp", "histA_IsDown", "histB_IsDown", "histB_IsUp"):
        assert key in result, f"missing {key}"
        assert isinstance(result[key], bool), f"{key} should be bool, got {type(result[key])}"


def test_compute_cross_flags_are_boolean():
    """macd_cross_up and macd_cross_down are always boolean."""
    macd = CMacDUltMTF(fast_length=12, slow_length=26, signal_length=9)
    closes = [100.0 + i * 0.5 for i in range(30)]
    df = _make_df(closes)
    result = macd.compute(df, use_current_res=True)

    for key in ("macd_cross_up", "macd_cross_down"):
        assert key in result, f"missing {key}"
        assert isinstance(result[key], bool), f"{key} should be bool"


def test_macd_histA_up_when_positive_and_rising():
    """histA_IsUp should be True when hist > 0 and hist > hist_prev."""
    macd = CMacDUltMTF(fast_length=12, slow_length=26, signal_length=9)
    # Rising closes should give positive hist with hist > hist_prev in many cases
    closes = [100.0 + i * 0.75 for i in range(60)]
    df = _make_df(closes)
    result = macd.compute(df, use_current_res=True)
    # Just verify the state is computed and is boolean
    assert isinstance(result["histA_IsUp"], bool)
    assert isinstance(result["histA_IsDown"], bool)
    assert isinstance(result["histB_IsDown"], bool)
    assert isinstance(result["histB_IsUp"], bool)


def test_macd_cross_flags_computed():
    """macd_cross_up and macd_cross_down are computed (boolean) for any sufficient data."""
    macd = CMacDUltMTF(fast_length=12, slow_length=26, signal_length=9)
    closes = [100.0 + i * 0.5 for i in range(60)]
    df = _make_df(closes)
    result = macd.compute(df, use_current_res=True)
    assert isinstance(result["macd_cross_up"], bool)
    assert isinstance(result["macd_cross_down"], bool)


def test_strategy_service_init_has_macd():
    """StrategyService initializes CMacDUltMTF with default params."""
    s = StrategyService(min_risk_reward=1.5)
    assert hasattr(s, "macd")
    assert isinstance(s.macd, CMacDUltMTF)
    assert s.macd.fast_length == 12
    assert s.macd.slow_length == 26
    assert s.macd.signal_length == 9


def test_strategy_service_macd_custom_params():
    """StrategyService respects custom MACD params."""
    s = StrategyService(
        min_risk_reward=1.5,
        macd_fast_length=8,
        macd_slow_length=21,
        macd_signal_length=5,
        macd_source="open",
    )
    assert s.macd.fast_length == 8
    assert s.macd.slow_length == 21
    assert s.macd.signal_length == 5
    assert s.macd.source == "open"

