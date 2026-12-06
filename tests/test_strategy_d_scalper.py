"""Unit and integration tests for Strategy D (1m Pure Momentum Scalper)."""
from __future__ import annotations

import sqlite3
import time

from services.scalping_db import (
    init_db as init_scalping_db,
    record_strategy_d_backtest,
    record_strategy_d_signal,
    table_counts,
)
from services.strategy_brain_db import StrategyBrainDB
from services.strategy_d_backtest import run_strategy_d_backtest
from services.strategy_d_scalper import (
    SIGNAL_LONG,
    SIGNAL_NO_TRADE,
    SIGNAL_SHORT,
    SIGNAL_STRONG_LONG,
    SIGNAL_STRONG_SHORT,
    STRATEGY_D_ID,
    StrategyDConfig,
    evaluate_strategy_d_exit,
    evaluate_strategy_d_signal,
)

REQUIRED_OUTPUT_KEYS = {
    "symbol",
    "timeframe",
    "direction",
    "signal_score",
    "ema_direction",
    "rsi7",
    "rvol20",
    "vwap_position",
    "adx7",
    "atr_percentage",
    "candle_strength",
    "spread_percentage",
    "expected_net_profit",
    "estimated_fees",
    "stop_loss",
    "take_profit_1",
    "take_profit_2",
    "rejection_reason",
    "signal_status",
}


def _make_trend_candles(
    *,
    direction: str = "LONG",
    bars: int = 45,
    base_ts_ms: int = 1_796_500_000_000,
    include_unfinished_tail: bool = True,
    last_body_ratio: float = 0.85,
    last_rvol_mult: float = 2.2,
    step_pct: float = 0.0009,
) -> tuple[list[list[float]], float]:
    """Build deterministic 1m OHLCV candles that align EMA9/21, RSI7, VWAP, ADX7."""
    rows: list[list[float]] = []
    px = 100.0
    sign = 1.0 if direction == "LONG" else -1.0
    # Realistic stair-stepped trend with balanced pullbacks so RSI7 stays ~63-68 (or ~32-37)
    # and price tracks cleanly near EMA9 without triggering anti-chase overextension.
    pattern = (0.0012, -0.0007, 0.0011, -0.0007, 0.0009)
    for i in range(bars):
        ts = base_ts_ms + i * 60_000
        if i < 16:
            op = px
            cl = px * (1.0 + sign * (0.0002 if i % 2 == 0 else -0.0001))
            hi = max(op, cl) * 1.0008
            lo = min(op, cl) * 0.9992
            vol = 1000.0
        else:
            op = px
            if i in (bars - 3, bars - 2):
                move = -0.0006
            elif i == bars - 1:
                move = step_pct
            else:
                move = pattern[(i - 16) % len(pattern)]
            cl = op * (1.0 + sign * move)
            body = abs(cl - op)
            is_last = i == bars - 1
            ratio = last_body_ratio if is_last else 0.72
            total_rng = max(body / max(0.05, ratio), op * 0.0006)
            wick = max(0.0, (total_rng - body) / 2.0)
            hi = max(op, cl) + wick
            lo = min(op, cl) - wick
            vol = 1000.0 * (last_rvol_mult if is_last else 1.0)
        px = cl
        rows.append([ts, round(op, 6), round(hi, 6), round(lo, 6), round(cl, 6), vol])

    last_closed_close_ts = (rows[-1][0] + 60_000) / 1000.0
    if include_unfinished_tail:
        # Unfinished candle that tries to fake a bearish/reversal bar — MUST be ignored
        ts_u = base_ts_ms + bars * 60_000
        rows.append([ts_u, px, px * 1.01, px * 0.96, px * 0.97, 5000.0])
    return rows, last_closed_close_ts + 5.0


def test_long_signal_uses_closed_candles_and_scores_strong() -> None:
    rows, now_ts = _make_trend_candles(direction="LONG", include_unfinished_tail=True)
    sig = evaluate_strategy_d_signal(
        "SOLUSDT",
        rows,
        spread_pct=0.0002,
        spread_confirmed=True,
        orderbook_depth_usd=250_000.0,
        quote_volume_24h_usd=100_000_000.0,
        now_ts=now_ts,
    )
    out = sig.to_dict()
    assert REQUIRED_OUTPUT_KEYS.issubset(out.keys())
    assert sig.timeframe == "1m"
    assert sig.direction == "LONG"
    assert sig.signal_status in {SIGNAL_LONG, SIGNAL_STRONG_LONG}
    assert sig.signal_score >= 75.0
    assert sig.rsi7 is not None and 55.0 <= sig.rsi7 <= 75.0
    assert sig.rvol20 is not None and sig.rvol20 >= 1.30
    assert sig.adx7 is not None and sig.adx7 >= 18.0
    assert sig.candle_strength is not None and sig.candle_strength >= 0.55
    assert sig.expected_net_profit > 0.0
    assert sig.estimated_fees > 0.0
    assert sig.stop_loss is not None and sig.stop_loss < sig.entry_price
    assert sig.take_profit_1 is not None and sig.take_profit_1 > sig.entry_price
    assert sig.take_profit_2 is not None and sig.take_profit_2 > sig.take_profit_1


def test_short_signal_passes_strict_1m_gates() -> None:
    rows, now_ts = _make_trend_candles(direction="SHORT", include_unfinished_tail=True)
    sig = evaluate_strategy_d_signal(
        "ETHUSDT",
        rows,
        spread_pct=0.0002,
        spread_confirmed=True,
        orderbook_depth_usd=300_000.0,
        quote_volume_24h_usd=150_000_000.0,
        now_ts=now_ts,
    )
    assert sig.direction == "SHORT"
    assert sig.signal_status in {SIGNAL_SHORT, SIGNAL_STRONG_SHORT}
    assert sig.signal_score >= 75.0
    assert sig.rsi7 is not None and 25.0 <= sig.rsi7 <= 45.0
    assert sig.vwap_position == "BELOW"
    assert sig.stop_loss is not None and sig.stop_loss > sig.entry_price
    assert sig.take_profit_1 is not None and sig.take_profit_1 < sig.entry_price
    assert sig.take_profit_2 is not None and sig.take_profit_2 < sig.take_profit_1


def test_hard_rejections_override_score() -> None:
    rows, now_ts = _make_trend_candles(direction="LONG", include_unfinished_tail=True)

    # 1. Missing spread NEVER treated as 0
    s_miss = evaluate_strategy_d_signal(
        "SOLUSDT", rows, spread_pct=None, orderbook_depth_usd=200_000.0, now_ts=now_ts
    )
    assert s_miss.signal_status == SIGNAL_NO_TRADE
    assert "invalid_or_missing_spread" in s_miss.rejection_reason

    # 2. Unconfirmed 0.0 spread rejected
    s_zero = evaluate_strategy_d_signal(
        "SOLUSDT", rows, spread_pct=0.0, spread_confirmed=False, orderbook_depth_usd=200_000.0, now_ts=now_ts
    )
    assert s_zero.signal_status == SIGNAL_NO_TRADE
    assert "invalid_or_missing_spread" in s_zero.rejection_reason

    # 3. Excessive spread rejected even when momentum is strong
    s_wide = evaluate_strategy_d_signal(
        "SOLUSDT", rows, spread_pct=0.0025, spread_confirmed=True, orderbook_depth_usd=200_000.0, now_ts=now_ts
    )
    assert s_wide.signal_status == SIGNAL_NO_TRADE
    assert "excessive_spread" in s_wide.rejection_reason

    # 4. Low orderbook depth rejected
    s_liq = evaluate_strategy_d_signal(
        "SOLUSDT", rows, spread_pct=0.0002, spread_confirmed=True, orderbook_depth_usd=5_000.0, now_ts=now_ts
    )
    assert s_liq.signal_status == SIGNAL_NO_TRADE
    assert "low_orderbook_liquidity" in s_liq.rejection_reason

    # 5. Stale candle rejected
    s_stale = evaluate_strategy_d_signal(
        "SOLUSDT", rows, spread_pct=0.0002, spread_confirmed=True, orderbook_depth_usd=200_000.0, now_ts=now_ts + 300.0
    )
    assert s_stale.signal_status == SIGNAL_NO_TRADE
    assert "incomplete_or_stale_1m_data" in s_stale.rejection_reason

    # 6. Duplicate same-candle rejected
    s_dup = evaluate_strategy_d_signal(
        "SOLUSDT", rows, spread_pct=0.0002, spread_confirmed=True, orderbook_depth_usd=200_000.0, is_duplicate_candle=True, now_ts=now_ts
    )
    assert s_dup.signal_status == SIGNAL_NO_TRADE
    assert "duplicate_same_candle_signal" in s_dup.rejection_reason

    # 7. Existing position rejected
    s_open = evaluate_strategy_d_signal(
        "SOLUSDT", rows, spread_pct=0.0002, spread_confirmed=True, orderbook_depth_usd=200_000.0, has_open_position=True, now_ts=now_ts
    )
    assert s_open.signal_status == SIGNAL_NO_TRADE
    assert "existing_position_open" in s_open.rejection_reason


def test_rvol_only_and_neutral_rsi_rejected() -> None:
    # Flat sideways market with RSI ~50 and huge RVOL spike -> must NOT enter
    base_ts = 1_796_500_000_000
    rows = []
    for i in range(40):
        op = 100.0 + (0.01 if i % 2 == 0 else -0.01)
        cl = 100.0 + (-0.01 if i % 2 == 0 else 0.01)
        vol = 9000.0 if i == 39 else 1000.0
        rows.append([base_ts + i * 60_000, op, max(op, cl) + 0.02, min(op, cl) - 0.02, cl, vol])
    now_ts = (rows[-1][0] + 60_000) / 1000.0
    sig = evaluate_strategy_d_signal(
        "BTCUSDT",
        rows,
        spread_pct=0.0001,
        spread_confirmed=True,
        orderbook_depth_usd=500_000.0,
        already_closed=True,
        now_ts=now_ts,
    )
    assert sig.signal_status == SIGNAL_NO_TRADE


def test_exit_engine_tp1_be_trailing_stagnation_reversal_and_10m_cap() -> None:
    cfg = StrategyDConfig()
    rows, now_ts = _make_trend_candles(direction="LONG", include_unfinished_tail=False)
    opened = now_ts - 600.0  # 10 candles held
    ex_cap = evaluate_strategy_d_exit(
        side="LONG",
        entry_price=100.0,
        mark_price=100.2,
        qty=0.125,
        opened_at=opened,
        now_ts=now_ts,
        already_closed=True,
        config=cfg,
    )
    assert ex_cap["should_close"] is True
    assert ex_cap["reason"] == "STRATEGY_D_MAX_10M_DURATION"

    # Stagnation after 4 bars without meaningful progress
    ex_stag = evaluate_strategy_d_exit(
        side="LONG",
        entry_price=100.0,
        mark_price=100.02,
        qty=0.125,
        opened_at=now_ts - 240.0,
        now_ts=now_ts,
        already_closed=True,
        config=cfg,
    )
    assert ex_stag["should_close"] is True
    assert "STAGNATION" in ex_stag["reason"]

    # Post-TP1 fee-adjusted breakeven & trailing stop
    ex_trail = evaluate_strategy_d_exit(
        side="LONG",
        entry_price=100.0,
        mark_price=100.20,
        qty=0.0625,
        opened_at=now_ts - 120.0,
        now_ts=now_ts,
        tp1_hit=True,
        peak_price=100.60,
        already_closed=True,
        config=cfg,
    )
    assert ex_trail["move_sl_to_price"] is not None
    assert ex_trail["move_sl_to_price"] > 100.0
    assert ex_trail["should_close"] is True
    assert ex_trail["reason"] == "STRATEGY_D_TP1_TRAILING_BE_STOP"


def test_sqlite_registration_and_backtest_persistence(tmp_path) -> None:
    brain_path = tmp_path / "strategy_brain.sqlite"
    scalp_path = tmp_path / "scalping_system.sqlite"

    brain = StrategyBrainDB(brain_path)
    reg = brain.register_micro_scalp_strategies(start_strategy_id="strategy_c")
    assert reg["active_strategy_id"] == "strategy_c"
    row_d = brain.get_strategy(STRATEGY_D_ID)
    assert row_d is not None
    assert row_d["status"] == "STANDBY"
    assert row_d["config"]["timeframe"] == "1m"

    init_scalping_db(scalp_path)
    rows, now_ts = _make_trend_candles(direction="LONG", bars=80, include_unfinished_tail=False)
    sig = evaluate_strategy_d_signal(
        "SOLUSDT",
        rows,
        spread_pct=0.0002,
        spread_confirmed=True,
        orderbook_depth_usd=200_000.0,
        already_closed=True,
        now_ts=now_ts,
    )
    sig_id = record_strategy_d_signal(sig.to_dict(), broker="binance", db_path=scalp_path)
    assert sig_id > 0

    report = run_strategy_d_backtest(
        {"SOLUSDT": rows},
        default_spread_pct=0.0002,
        default_depth_usd=200_000.0,
    )
    bt_id = record_strategy_d_backtest(report, db_path=scalp_path)
    assert bt_id > 0

    counts = table_counts(scalp_path)
    assert counts["strategy_d_signals"] == 1
    assert counts["strategy_d_backtests"] == 1
