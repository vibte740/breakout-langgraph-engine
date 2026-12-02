"""Deterministic 8% ROI SL / 12% ROI TP1 / 14% ROI TP2 tests."""
from __future__ import annotations

import pytest

from services.roi_levels import (
    compute_roi_levels,
    validate_roi_levels,
)


@pytest.mark.parametrize(
    "side,leverage,expected_sl,expected_tp1,expected_tp2",
    [
        # LONG 10x: 0.8% / 1.2% / 1.4% price moves
        ("long", 10, 99.20, 101.20, 101.40),
        # LONG 5x: 1.6% / 2.4% / 2.8%
        ("long", 5, 98.40, 102.40, 102.80),
        # SHORT 10x
        ("short", 10, 100.80, 98.80, 98.60),
        # SHORT 5x
        ("short", 5, 101.60, 97.60, 97.20),
    ],
)
def test_exact_roi_levels(side, leverage, expected_sl, expected_tp1, expected_tp2):
    levels = compute_roi_levels(100.0, side, leverage)
    assert levels.sl == pytest.approx(expected_sl, abs=1e-9)
    assert levels.tp1 == pytest.approx(expected_tp1, abs=1e-9)
    assert levels.tp2 == pytest.approx(expected_tp2, abs=1e-9)
    assert levels.sl_price_pct == pytest.approx(0.08 / leverage)
    assert levels.tp1_price_pct == pytest.approx(0.12 / leverage)
    assert levels.tp2_price_pct == pytest.approx(0.14 / leverage)


def test_roi_levels_round_to_tick():
    levels = compute_roi_levels(123.456, "long", 10, tick_size=0.01)
    assert round(levels.sl, 2) == levels.sl
    assert round(levels.tp1, 2) == levels.tp1
    assert round(levels.tp2, 2) == levels.tp2
    assert levels.sl < 123.456 < levels.tp1 < levels.tp2


def test_sui_example_at_10x():
    # The live SUIUSDT complaint: 10x must give 0.8% / 1.2% / 1.4% price moves.
    entry = 1.50
    levels = compute_roi_levels(entry, "long", 10)
    assert levels.sl == pytest.approx(entry * 0.992)
    assert levels.tp1 == pytest.approx(entry * 1.012)
    assert levels.tp2 == pytest.approx(entry * 1.014)


@pytest.mark.parametrize("side", ["long", "short"])
def test_btc_okx_5x_exact_roi_with_tick_0_1(side):
    """BTC-USDT-SWAP 5x: exact 8% ROI SL / 12% ROI TP1 / 14% ROI TP2, tick 0.1."""
    entry = 59421.94875
    levels = compute_roi_levels(entry, side, 5, tick_size=0.1)
    if side == "long":
        expected_sl = round(entry * (1 - 0.08 / 5), 1)
        expected_tp1 = round(entry * (1 + 0.12 / 5), 1)
        expected_tp2 = round(entry * (1 + 0.14 / 5), 1)
    else:
        expected_sl = round(entry * (1 + 0.08 / 5), 1)
        expected_tp1 = round(entry * (1 - 0.12 / 5), 1)
        expected_tp2 = round(entry * (1 - 0.14 / 5), 1)
    assert levels.sl == pytest.approx(expected_sl, abs=1e-9)
    assert levels.tp1 == pytest.approx(expected_tp1, abs=1e-9)
    assert levels.tp2 == pytest.approx(expected_tp2, abs=1e-9)
    # No static 59000/61000 BTC values anywhere in the calculator.
    assert levels.sl != 59000 and levels.tp1 != 61000

    ok, reason = validate_roi_levels(
        entry, side, 5, levels.sl, levels.tp1, levels.tp2, tick_size=0.1
    )
    assert ok is True, reason


def test_validate_accepts_exact_levels():
    levels = compute_roi_levels(100.0, "long", 10)
    ok, reason = validate_roi_levels(100.0, "long", 10, levels.sl, levels.tp1, levels.tp2)
    assert ok is True, reason


def test_validate_rejects_random_mismatched_levels():
    # e.g. a 4.0% ROI SL and 3.26% ROI TP1 instead of 8% / 12% / 14%.
    ok, reason = validate_roi_levels(100.0, "long", 10, 96.0, 103.26, 104.0)
    assert ok is False
    assert "invalid_roi_sl_tp" in reason


def test_validate_rejects_missing_levels():
    ok, reason = validate_roi_levels(100.0, "long", 10, None, 101.2, 101.4)
    assert ok is False
    assert "sl_missing" in reason


def test_validate_rejects_wrong_side_levels():
    # SHORT with SL below entry is invalid.
    ok, reason = validate_roi_levels(100.0, "short", 10, 99.2, 98.8, 98.6)
    assert ok is False
    assert "invalid_roi_sl_tp" in reason
