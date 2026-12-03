"""Grid scalper regime/geometry + hard notional/market-cap/manual-close caps."""

from __future__ import annotations

import pytest

from services.grid_scalper import (
    GridRegime,
    build_grid_plan,
    classify_regime,
    geometric_step_pct,
    should_recalibrate,
)
from services.risk_guards import (
    clamp_trade_margin,
    clamp_trade_notional,
    is_symbol_eligible,
    manual_close_allowed,
    MIN_NOTIONAL_USDT,
    MIN_MARGIN_USDT,
)


def _regime(mode: str, *, ema50: float = 101.0, ema200: float = 100.0, atr_pct: float = 0.005) -> GridRegime:
    return GridRegime(mode=mode, adx=20.0 if mode == "range" else 30.0, atr_pct=atr_pct, ema50=ema50, ema200=ema200)


def test_notional_and_margin_floor_only():
    # clamp_trade_notional now only enforces floor (MIN_NOTIONAL_USDT=75), no ceiling
    assert clamp_trade_notional(18_960.0) == 18_960.0
    assert clamp_trade_notional(75.0) == 75.0
    with pytest.raises(ValueError):
        clamp_trade_notional(25.0)
    # clamp_trade_margin now only enforces floor (MIN_MARGIN_USDT=15), no ceiling
    assert clamp_trade_margin(2.5) == 15.0
    assert clamp_trade_margin(3_792.0) == 3_792.0
    assert clamp_trade_margin(1.0) == 15.0


def test_range_grid_uses_atr_step_no_notional_cap():
    regime = _regime("range", atr_pct=0.005)
    plan = build_grid_plan(
        broker="bybit",
        symbol="BTCUSDT",
        current_price=100.0,
        regime=regime,
        market_cap_usd=1_000_000_000.0,
        spread_pct=0.0002,
        max_notional_usdt=10000.0,
    )
    assert plan.mode == "range"
    assert plan.step_pct == pytest.approx(geometric_step_pct(0.005))
    assert plan.step_pct >= 0.0045
    # No hard notional cap - total notional is determined by balance_pct sizing
    assert plan.total_notional_usdt > 0
    assert plan.total_margin_usdt > 0
    assert len(plan.entry_rungs) == 2
    assert len(plan.take_profit_rungs) == 2
    for rung in plan.entry_rungs:
        assert rung.notional_usdt >= MIN_NOTIONAL_USDT
        assert rung.post_only is True
        assert rung.reduce_only is False
    for rung in plan.take_profit_rungs:
        assert rung.reduce_only is True
        assert rung.post_only is True
    assert plan.stop_price > 0


def test_adx_regime_selection_and_counter_trend_block():
    assert classify_regime(20.0, 0.005, 101.0, 100.0) == "range"
    assert classify_regime(30.0, 0.005, 101.0, 100.0) == "trend_long"
    assert classify_regime(30.0, 0.005, 99.0, 100.0) == "trend_short"
    assert classify_regime(20.0, 0.030, 101.0, 100.0) == "inactive"

    regime = _regime("trend_long", ema50=101.0, ema200=100.0)
    plan = build_grid_plan(
        broker="binance",
        symbol="ETHUSDT",
        current_price=100.5,
        regime=regime,
        market_cap_usd=1_000_000_000.0,
        spread_pct=0.0001,
        max_notional_usdt=10000.0,
    )
    # Uptrend: every new entry is a buy above EMA50/EMA200; no sell entries.
    for rung in plan.entry_rungs:
        assert rung.side == "buy"
        assert rung.price >= 101.0

    short_regime = _regime("trend_short", ema50=99.0, ema200=100.0)
    short_plan = build_grid_plan(
        broker="okx",
        symbol="SOLUSDT",
        current_price=99.5,
        regime=short_regime,
        market_cap_usd=1_000_000_000.0,
        spread_pct=0.0001,
        max_notional_usdt=10000.0,
    )
    for rung in short_plan.entry_rungs:
        assert rung.side == "sell"
        assert rung.price <= 99.0


def test_sub_500m_and_wide_spread_are_blocked():
    assert is_symbol_eligible("LIGHTUSDT", 2_000_000_000.0)[1] == "symbol_blocked"
    assert is_symbol_eligible("BTCUSDT", 400_000_000.0)[1] == "market_cap_below_500m"
    assert is_symbol_eligible("BTCUSDT", 1_000_000_000.0, 0.0005)[1] == "bid_ask_spread_above_0.04pct"
    with pytest.raises(ValueError, match="market_cap_below_500m"):
        build_grid_plan(
            broker="bybit",
            symbol="FOOUSDT",
            current_price=1.0,
            regime=_regime("range"),
            market_cap_usd=100_000_000.0,
        )


def test_negative_pnl_manual_close_is_blocked():
    assert manual_close_allowed(-12.0) is False
    assert manual_close_allowed(0.0) is False
    assert manual_close_allowed(0.79) is False
    assert manual_close_allowed(0.81) is True


def test_recalibrate_only_with_zero_inventory_after_2_5_steps():
    assert should_recalibrate(
        current_price=100.3, last_center=100.0, step_pct=0.0045, open_inventory=0
    ) is False
    assert should_recalibrate(
        current_price=101.2, last_center=100.0, step_pct=0.0045, open_inventory=0
    ) is True
    assert should_recalibrate(
        current_price=101.2, last_center=100.0, step_pct=0.0045, open_inventory=1
    ) is False
