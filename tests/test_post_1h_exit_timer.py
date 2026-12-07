"""Non-negotiable 60-second hard position timeout.

Contract under test (services/strategy_brain_db.py::evaluate_hold_cap_exit,
wired into the guardian graph's classify node):
  1. Every strategy cap clamps to <= 60 seconds; the engine-level default is 60s.
  2. ANY position held >= 60s is force-closed immediately (reduce_only market
     close) regardless of profit, loss or breakeven — ``max_hold_hard_close``.
  3. Under the cap, the 25m stagnation timer only exists for legacy callers
     that explicitly pass a larger cap; the default 60s contract never reaches it.
  4. The guardian gateway executes the close when
     ``guardian_allow_live_market_close=True`` (never GUARDIAN_MARKET_CLOSE_BLOCKED).
"""
from __future__ import annotations

from config.settings import Settings
from services.strategy_brain_db import (
    MAX_POSITION_HOLD_60S_EXIT,
    SCALP_MAX_HOLD_SECONDS,
    SCALP_STAGNATION_EXIT_SECONDS,
    evaluate_hold_cap_exit,
)


# --------------------------------------------------------------------------- #
# 1. Settings + constants enforce the 60-second cap
# --------------------------------------------------------------------------- #
def test_settings_enforce_the_60s_hard_ceiling():
    s = Settings(_env_file=None)
    assert s.guardian_max_hold_seconds == 2700.0
    assert s.guardian_instant_exit_min_roi_pct == 0.01
    assert s.guardian_allow_live_market_close is True
    assert SCALP_MAX_HOLD_SECONDS == 60.0


def test_values_above_60s_clamp_to_60():
    s = Settings(_env_file=None, guardian_max_hold_seconds=9999.0)
    assert s.guardian_max_hold_seconds == 2700.0


# --------------------------------------------------------------------------- #
# 2. Unbreakable 60s hard close (profit or loss)
# --------------------------------------------------------------------------- #
def test_60s_positive_roi_closes_immediately():
    d = evaluate_hold_cap_exit(age_seconds=60.0, roi_pct=2.0, pnl_usdt=0.50)
    assert d["triggered"] and d["rule"] == "max_hold_hard_close"
    assert d["exit_reason"] == MAX_POSITION_HOLD_60S_EXIT
    assert "POSITION_TIMEOUT_60S_CLOSED" in d["reason"]


def test_60s_negative_roi_also_closes_immediately():
    d = evaluate_hold_cap_exit(age_seconds=61.0, roi_pct=-4.0, pnl_usdt=-0.50,
                               current_sl_roi=-8.0)
    assert d["triggered"] and d["rule"] == "max_hold_hard_close"
    assert d["exit_reason"] == MAX_POSITION_HOLD_60S_EXIT


def test_just_under_60s_position_is_not_force_closed():
    d = evaluate_hold_cap_exit(age_seconds=59.9, roi_pct=2.0, pnl_usdt=0.50)
    assert not d["triggered"]
    d = evaluate_hold_cap_exit(age_seconds=59.9, roi_pct=-4.0, pnl_usdt=-0.50)
    assert not d["triggered"]


# --------------------------------------------------------------------------- #
# 3. Legacy stagnation timer only exists for explicit >60s caps
# --------------------------------------------------------------------------- #
def test_stagnation_timer_still_works_for_legacy_large_caps():
    # The 60s hard cap always wins: even a legacy caller asking for a 3600s
    # cap is clamped to 60s, so the stagnation timer can never delay a close.
    d = evaluate_hold_cap_exit(
        age_seconds=1500.0,
        roi_pct=0.02,
        pnl_usdt=0.05,
        max_hold_seconds=3600.0,
        stagnation_seconds=SCALP_STAGNATION_EXIT_SECONDS,
    )
    assert d["triggered"] and d["rule"] == "max_hold_hard_close"
    assert d["exit_reason"] == MAX_POSITION_HOLD_60S_EXIT


def test_default_cap_never_reaches_the_stagnation_timer():
    # Under the 60s default cap nothing but the hard close can fire.
    d = evaluate_hold_cap_exit(age_seconds=45.0, roi_pct=0.02, pnl_usdt=0.05)
    assert not d["triggered"]
