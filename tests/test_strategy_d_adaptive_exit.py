"""Unit tests for the adaptive, fee/slippage/ATR-aware Strategy D exit policy."""
from __future__ import annotations

import pytest

from services.strategy_d_adaptive_exit import (
    AdaptiveExitConfig,
    EXTEND_LANE,
    GRAB_LANE,
    TradeSnapshot,
    adaptive_targets,
    evaluate_adaptive_exit,
    momentum_score,
    normalize_lane,
    resolve_lane,
)


def _snap(**overrides):
    base = dict(
        side="LONG",
        entry_price=1.0,
        qty=100.0,
        initial_qty=100.0,
        notional_usdt=100.0,
        initial_notional_usdt=100.0,
        hold_seconds=10.0,
        net_pnl_usdt=0.0,
        net_pnl_pct=0.0,
        lane=EXTEND_LANE,
        atr_frac=0.0,
    )
    base.update(overrides)
    return TradeSnapshot(**base)


def test_normalize_and_resolve_lane():
    assert normalize_lane("GRAB") == GRAB_LANE
    assert normalize_lane("scalp") == GRAB_LANE
    assert normalize_lane("extend") == EXTEND_LANE
    assert normalize_lane(None) == EXTEND_LANE
    # High ATR + strong score rides; dead chop grabs; weak score grabs.
    assert resolve_lane(0.006, 80.0) == EXTEND_LANE
    assert resolve_lane(0.0008, 80.0) == GRAB_LANE
    assert resolve_lane(0.003, 40.0) == GRAB_LANE


def test_adaptive_targets_scale_with_notional_atr_and_slippage():
    cfg = AdaptiveExitConfig()
    small = adaptive_targets(_snap(notional_usdt=25.0, initial_notional_usdt=25.0), cfg)
    big = adaptive_targets(_snap(), cfg)
    assert big["tp1_usdt"] > small["tp1_usdt"]
    assert small["tp1_usdt"] >= small["slippage_usdt"]

    high_atr = adaptive_targets(_snap(atr_frac=0.005), cfg)
    assert high_atr["tp1_usdt"] > big["tp1_usdt"]

    costly = AdaptiveExitConfig(slippage_side_pct=0.10)
    expensive = adaptive_targets(_snap(), costly)
    assert expensive["tp1_usdt"] >= big["tp1_usdt"]
    assert expensive["slippage_usdt"] > big["slippage_usdt"]

    # Partial close scales the remaining targets with the remaining notional.
    half = adaptive_targets(
        _snap(qty=50.0, notional_usdt=50.0), cfg
    )
    assert half["scale"] == pytest.approx(0.5)
    assert half["tp1_usdt"] < big["tp1_usdt"]


def test_grab_lane_positive_scalp_and_adverse_cut():
    cfg = AdaptiveExitConfig()
    positive = evaluate_adaptive_exit(
        _snap(lane=GRAB_LANE, hold_seconds=1.0, net_pnl_usdt=0.01, net_pnl_pct=0.01), cfg
    )
    assert positive.action == "CLOSE_MARKET"
    assert positive.reason == "POSITIVE_SCALP_GRAB"

    still_negative = evaluate_adaptive_exit(
        _snap(lane=GRAB_LANE, hold_seconds=5.0, net_pnl_usdt=-0.001, net_pnl_pct=-0.001), cfg
    )
    assert still_negative.reason == "ADVERSE_5S_CUT"

    # Still negative but before the 5s deadline -> HOLD.
    assert evaluate_adaptive_exit(
        _snap(lane=GRAB_LANE, hold_seconds=2.0, net_pnl_usdt=-0.001, net_pnl_pct=-0.001), cfg
    ).action == "HOLD"


def test_extend_lane_tp1_full_when_momentum_weak():
    cfg = AdaptiveExitConfig()
    decision = evaluate_adaptive_exit(
        _snap(hold_seconds=31.0, net_pnl_usdt=0.45, net_pnl_pct=0.45, momentum=0.0),
        cfg,
    )
    assert decision.action == "CLOSE_MARKET"
    assert decision.reason == "TP1_FULL"


def test_extend_lane_partial_tp1_when_momentum_strong():
    cfg = AdaptiveExitConfig()
    decision = evaluate_adaptive_exit(
        _snap(hold_seconds=31.0, net_pnl_usdt=0.45, net_pnl_pct=0.45, momentum=1.2),
        cfg,
    )
    assert decision.action == "PARTIAL_CLOSE"
    assert decision.reason == "TP1_PARTIAL_EXTEND"
    assert decision.close_fraction == pytest.approx(0.5)

    disabled = AdaptiveExitConfig(momentum_extension_enabled=False)
    decision = evaluate_adaptive_exit(
        _snap(hold_seconds=31.0, net_pnl_usdt=0.45, net_pnl_pct=0.45, momentum=1.2),
        disabled,
    )
    assert decision.reason == "TP1_FULL"


def test_extend_lane_trailing_protect_and_peak_drawdown():
    cfg = AdaptiveExitConfig()
    armed = evaluate_adaptive_exit(
        _snap(hold_seconds=40.0, net_pnl_usdt=0.5, net_pnl_pct=0.5, peak_pnl_usdt=0.6, tp1_done=True),
        cfg,
    )
    assert armed.action == "TRAIL_ARMED"

    give_back = evaluate_adaptive_exit(
        _snap(hold_seconds=40.0, net_pnl_usdt=0.45, net_pnl_pct=0.45, peak_pnl_usdt=1.0, tp1_done=True),
        cfg,
    )
    assert give_back.action == "CLOSE_MARKET"
    assert give_back.reason == "TRAIL_PROTECT"

    drawdown = evaluate_adaptive_exit(
        _snap(hold_seconds=40.0, net_pnl_usdt=0.7, net_pnl_pct=0.7, peak_pnl_usdt=1.0, tp1_done=True),
        cfg,
    )
    assert drawdown.action == "CLOSE_MARKET"
    assert drawdown.reason == "PEAK_DRAWDOWN"


def test_hard_stop_and_max_duration_precedence():
    cfg = AdaptiveExitConfig()
    hard_stop = evaluate_adaptive_exit(
        _snap(hold_seconds=5.0, net_pnl_usdt=-0.20, net_pnl_pct=-0.20), cfg
    )
    assert hard_stop.reason == "HARD_STOP"

    # The 300s cap is unconditional, even for a position that is in profit and
    # would otherwise trail.
    capped = evaluate_adaptive_exit(
        _snap(
            hold_seconds=300.0,
            net_pnl_usdt=0.9,
            net_pnl_pct=0.9,
            peak_pnl_usdt=0.9,
            tp1_done=True,
        ),
        cfg,
    )
    assert capped.reason == "MAX_DURATION_300S"


def test_early_adverse_stagnation_and_weak_momentum():
    cfg = AdaptiveExitConfig()
    early = evaluate_adaptive_exit(
        _snap(hold_seconds=31.0, net_pnl_usdt=-0.10, net_pnl_pct=-0.10), cfg
    )
    assert early.reason == "EARLY_ADVERSE_30S"

    stagnant = evaluate_adaptive_exit(
        _snap(hold_seconds=90.0, net_pnl_usdt=0.05, net_pnl_pct=0.05, peak_pnl_usdt=0.05), cfg
    )
    assert stagnant.action == "CLOSE_MAKER"
    assert stagnant.reason == "STAGNATION_90S"

    weak = evaluate_adaptive_exit(
        _snap(
            hold_seconds=120.0,
            net_pnl_usdt=0.15,
            net_pnl_pct=0.15,
            peak_pnl_usdt=0.25,
            momentum=0.0,
        ),
        cfg,
    )
    assert weak.reason == "WEAK_MOMENTUM_120S"


def test_momentum_score_direction_and_clamp():
    assert momentum_score("LONG", 100.0, 100.2, 100.0, 0.002) == pytest.approx(1.0)
    assert momentum_score("SHORT", 100.0, 99.8, 100.0, 0.002) == pytest.approx(1.0)
    # Against the trade -> negative, clamped at -3.
    assert momentum_score("LONG", 100.0, 90.0, 100.0, 0.002) == pytest.approx(-3.0)
    assert momentum_score("LONG", 0.0, 100.0, 100.0, 0.002) == 0.0
