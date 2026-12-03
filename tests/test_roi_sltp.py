"""Deterministic 6.5% ROI SL / 10% ROI TP1 / 16% ROI TP2 tests (5x isolated)."""
from __future__ import annotations

import pytest

from services.roi_levels import (
    compute_roi_levels,
    validate_roi_levels,
)


@pytest.mark.parametrize(
    "side,leverage,expected_sl,expected_tp1,expected_tp2",
    [
        # LONG 5x: 1.30% / 2.00% / 3.20% price moves
        ("long", 5, 98.70, 102.00, 103.20),
        # SHORT 5x
        ("short", 5, 101.30, 98.00, 96.80),
        # LONG 10x: 0.65% / 1.00% / 1.60%
        ("long", 10, 99.35, 101.00, 101.60),
        # SHORT 10x
        ("short", 10, 100.65, 99.00, 98.40),
    ],
)
def test_exact_roi_levels(side, leverage, expected_sl, expected_tp1, expected_tp2):
    levels = compute_roi_levels(100.0, side, leverage)
    assert levels.sl == pytest.approx(expected_sl, abs=1e-9)
    assert levels.tp1 == pytest.approx(expected_tp1, abs=1e-9)
    assert levels.tp2 == pytest.approx(expected_tp2, abs=1e-9)
    assert levels.sl_price_pct == pytest.approx(0.065 / leverage)
    assert levels.tp1_price_pct == pytest.approx(0.10 / leverage)
    assert levels.tp2_price_pct == pytest.approx(0.16 / leverage)


def test_roi_levels_round_to_tick():
    levels = compute_roi_levels(123.456, "long", 5, tick_size=0.01)
    assert round(levels.sl, 2) == levels.sl
    assert round(levels.tp1, 2) == levels.tp1
    assert round(levels.tp2, 2) == levels.tp2
    assert levels.sl < 123.456 < levels.tp1 < levels.tp2


def test_sui_example_at_5x():
    entry = 1.50
    levels = compute_roi_levels(entry, "long", 5)
    assert levels.sl == pytest.approx(entry * (1 - 0.065 / 5))
    assert levels.tp1 == pytest.approx(entry * (1 + 0.10 / 5))
    assert levels.tp2 == pytest.approx(entry * (1 + 0.16 / 5))


@pytest.mark.parametrize("side", ["long", "short"])
def test_btc_okx_5x_exact_roi_with_tick_0_1(side):
    """BTC-USDT-SWAP 5x: exact 6.5% ROI SL / 10% ROI TP1 / 16% ROI TP2, tick 0.1."""
    entry = 59421.94875
    levels = compute_roi_levels(entry, side, 5, tick_size=0.1)
    if side == "long":
        expected_sl = round(entry * (1 - 0.065 / 5), 1)
        expected_tp1 = round(entry * (1 + 0.10 / 5), 1)
        expected_tp2 = round(entry * (1 + 0.16 / 5), 1)
    else:
        expected_sl = round(entry * (1 + 0.065 / 5), 1)
        expected_tp1 = round(entry * (1 - 0.10 / 5), 1)
        expected_tp2 = round(entry * (1 - 0.16 / 5), 1)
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
    levels = compute_roi_levels(100.0, "long", 5)
    ok, reason = validate_roi_levels(100.0, "long", 5, levels.sl, levels.tp1, levels.tp2)
    assert ok is True, reason


def test_validate_rejects_random_mismatched_levels():
    # e.g. a 4.0% ROI SL and 3.26% ROI TP1 instead of 6.5% / 10% / 16%.
    ok, reason = validate_roi_levels(100.0, "long", 5, 96.0, 103.26, 104.0)
    assert ok is False
    assert "invalid_roi_sl_tp" in reason


def test_validate_rejects_missing_levels():
    ok, reason = validate_roi_levels(100.0, "long", 5, None, 101.6, 102.4)
    assert ok is False
    assert "sl_missing" in reason


def test_validate_rejects_wrong_side_levels():
    # SHORT with SL below entry is invalid.
    ok, reason = validate_roi_levels(100.0, "short", 5, 98.4, 101.6, 102.4)
    assert ok is False
    assert "invalid_roi_sl_tp" in reason
