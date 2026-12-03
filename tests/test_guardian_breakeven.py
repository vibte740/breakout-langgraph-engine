"""Guardian breakeven-arm and uniform SL profile tests."""

from __future__ import annotations

from graph.guardian_graph import (
    ACTION_HOLD,
    ACTION_TIGHTEN_BREAKEVEN,
    BREAKEVEN_ARM_ROI,
    MAX_DYNAMIC_SL_ROI,
    deterministic_ai_fallback,
)


def _state(**over):
    state = {
        "unrealized_roi": 0.10,
        "peak_roi_pct": 0.10,
        "regime_flipped": True,
        "flip_reason": "confirmed 15m flip",
        "side": "LONG",
        "hunt_detected": False,
        "position_age_seconds": 1200.0,
        "regime_flip_min_hold_seconds": 900.0,
        "regime_flip_min_loss_roi": -5.0,
    }
    state.update(over)
    return state


def test_breakeven_not_locked_before_5pct_peak():
    decision = deterministic_ai_fallback(_state(unrealized_roi=0.12, peak_roi_pct=0.12))
    assert decision["action"] == ACTION_HOLD


def test_breakeven_locked_after_5pct_peak():
    decision = deterministic_ai_fallback(
        _state(unrealized_roi=1.0, peak_roi_pct=BREAKEVEN_ARM_ROI + 1.0)
    )
    assert decision["action"] == ACTION_TIGHTEN_BREAKEVEN


def test_uniform_8_8pct_sl_cap():
    assert MAX_DYNAMIC_SL_ROI == 0.088
    assert BREAKEVEN_ARM_ROI == 4.5
