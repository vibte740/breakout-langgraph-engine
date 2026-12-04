"""Unit tests for the fast (<2ms), purely in-memory High-Fluctuation & Wick-Spike Entry Guard."""
from __future__ import annotations

import time

from models.state import OHLCV
from services.risk_guards import check_lightweight_fluctuation


def _clean_bars(n: int = 12, start: float = 100.0, step: float = 0.25) -> list[OHLCV]:
    """Structured directional bars with small controlled wicks (<25% of range)."""
    out: list[OHLCV] = []
    px = start
    for i in range(n):
        o = px
        c = px + step
        h = c + abs(step) * 0.12 if step > 0 else o + abs(step) * 0.12
        l = o - abs(step) * 0.12 if step > 0 else c - abs(step) * 0.12
        out.append(
            OHLCV(
                timestamp=1_700_000_000_000 + i * 300_000,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=1000.0,
            )
        )
        px = c
    return out


def test_clean_trending_setups_pass_in_under_2ms():
    bull = _clean_bars(12, start=100.0, step=0.25)
    t0 = time.perf_counter()
    ok, reason = check_lightweight_fluctuation(
        bull,
        atr=0.35,
        side="LONG",
        stop_loss=99.0,
        spread_pct=0.0002,
        volume_24h_usd=85_000_000.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert ok is True
    assert reason == "ok"
    assert elapsed_ms < 2.0

    bear = _clean_bars(12, start=100.0, step=-0.25)
    ok_s, reason_s = check_lightweight_fluctuation(
        bear,
        atr=0.35,
        side="SHORT",
        stop_loss=101.0,
        spread_pct=0.0002,
        volume_24h_usd=85_000_000.0,
    )
    assert ok_s is True
    assert reason_s == "ok"


def test_recent_candle_range_gt_3p2_atr_or_2p5_pct_jump_skipped():
    bars = _clean_bars(12, start=100.0, step=0.25)
    # Normal 2.0x ATR bar passes (no longer starved)
    last = bars[-1]
    bars[-1] = OHLCV(
        timestamp=last.timestamp,
        open=102.5,
        high=103.1,
        low=102.5,
        close=103.0,
        volume=2000.0,
    )
    ok_norm, _ = check_lightweight_fluctuation(bars, atr=0.30, side="LONG")
    assert ok_norm is True

    # Extreme 3.5x ATR bar (> 3.2 * 0.30) is skipped
    bars[-1] = OHLCV(
        timestamp=last.timestamp,
        open=102.5,
        high=103.6,
        low=102.5,
        close=103.4,
        volume=2000.0,
    )
    ok, reason = check_lightweight_fluctuation(bars, atr=0.30, side="LONG")
    assert ok is False
    assert reason == "high_fluctuation_wick_chaos"

    # Single-candle spike > 2.5% price jump even without ATR
    bars2 = _clean_bars(12, start=100.0, step=0.25)
    bars2[-1] = OHLCV(
        timestamp=last.timestamp,
        open=100.0,
        high=103.0,  # 3.0% > 2.5%
        low=100.0,
        close=102.5,
        volume=2000.0,
    )
    ok2, reason2 = check_lightweight_fluctuation(bars2, atr=0.0, side="LONG")
    assert ok2 is False
    assert reason2 == "high_fluctuation_wick_chaos"


def test_heavy_wicks_on_60pct_of_last_10_bars_skipped():
    bars: list[OHLCV] = []
    for i in range(12):
        o = 100.0 + i * 0.05
        c = o + 0.08
        h = c + 0.30
        l = o - 0.30  # wick = 0.60, range = 0.68 -> 88% > 55%
        bars.append(
            OHLCV(
                timestamp=1_700_000_000_000 + i * 300_000,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=1000.0,
            )
        )
    ok, reason = check_lightweight_fluctuation(bars, atr=0.80, side="LONG")
    assert ok is False
    assert reason == "high_fluctuation_wick_chaos"


def test_opposite_side_spike_near_sl_skipped_for_short_and_long():
    # SHORT: sharp upward wick on last 3 bars reaching near/above SL
    bear = _clean_bars(12, start=100.0, step=-0.25)
    prev = bear[-2]
    bear[-2] = OHLCV(
        timestamp=prev.timestamp,
        open=97.5,
        high=98.35,  # upper_wick = 0.85 > 0.50 * 0.95; reaches above SL=98.3
        low=97.4,
        close=97.45,
        volume=1500.0,
    )
    ok_s, reason_s = check_lightweight_fluctuation(bear, atr=0.60, side="SHORT", stop_loss=98.3)
    assert ok_s is False
    assert reason_s == "opposite_side_spike_near_sl"

    # LONG: sharp downward wick on last 3 bars reaching near/below SL
    bull = _clean_bars(12, start=100.0, step=0.25)
    prev_b = bull[-2]
    bull[-2] = OHLCV(
        timestamp=prev_b.timestamp,
        open=102.5,
        high=102.6,
        low=101.65,  # lower_wick = 0.85 > 0.50 * 0.95; reaches below SL=101.7
        close=102.55,
        volume=1500.0,
    )
    ok_l, reason_l = check_lightweight_fluctuation(bull, atr=0.60, side="LONG", stop_loss=101.7)
    assert ok_l is False
    assert reason_l == "opposite_side_spike_near_sl"


def test_wide_spread_and_thin_volume_skipped():
    bull = _clean_bars(12)
    # 0.08% spread is within 0.10% tolerance -> passes
    assert check_lightweight_fluctuation(bull, spread_pct=0.0008) == (True, "ok")
    assert check_lightweight_fluctuation(bull, spread_pct=0.0015) == (
        False,
        "wide_spread_above_0.10pct",
    )
    assert check_lightweight_fluctuation(bull, volume_24h_usd=10_000_000.0) == (
        False,
        "thin_24h_volume_below_15m",
    )
