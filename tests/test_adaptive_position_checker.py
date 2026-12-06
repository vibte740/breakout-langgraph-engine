"""Tests for the Adaptive Net-Profit 1-Minute Scalping Position Checker."""
from __future__ import annotations

from services.adaptive_checker_backtest import run_adaptive_checker_comparison
from services.adaptive_position_checker import (
    CLOSE_EARLY_PROFIT,
    CLOSE_HARD_TIMEOUT,
    CLOSE_PROFIT_PROTECTION,
    CLOSE_PROFIT_REVERSAL,
    CLOSE_REVERSAL,
    CLOSE_STAGNANT,
    CLOSE_TAKE_PROFIT,
    CLOSE_TIME_STOP,
    CLOSE_WEAK_MOMENTUM,
    AdaptivePositionCheckerConfig,
    PositionRuntimeState,
    build_idempotent_exit_request_id,
    build_position_id,
    compute_adaptive_profit_floor,
    compute_true_net_pnl,
    evaluate_adaptive_exit,
)
from services.scalping_db import (
    load_adaptive_position_state,
    mark_adaptive_position_closed,
    record_adaptive_checker_backtest,
    record_adaptive_exit_audit,
    table_counts,
    upsert_adaptive_position_state,
)
from tests.test_strategy_d_scalper import _make_trend_candles


def _pos(side: str = "LONG", entry: float = 100.0, qty: float = 0.25) -> dict:
    return {
        "broker": "binance",
        "mode": "live",
        "symbol": "SOLUSDT",
        "side": side,
        "entry_price": entry,
        "qty": qty,
        "position_id": "pos-123",
    }


def _state(side: str = "LONG", entry: float = 100.0, qty: float = 0.25, opened_at: float = 1000.0) -> PositionRuntimeState:
    p = _pos(side=side, entry=entry, qty=qty)
    return PositionRuntimeState(
        position_id=build_position_id(p, opened_at=opened_at),
        broker="binance",
        mode="live",
        symbol="SOLUSDT",
        side=side,
        opened_at=opened_at,
        entry_price=entry,
        initial_qty=qty,
        remaining_qty=qty,
    )


def test_true_net_pnl_uses_bid_ask_and_flags_uncertain() -> None:
    # LONG closes using bid (NOT ask/mark)
    res_l = compute_true_net_pnl(
        _pos("LONG", 100.0, 1.0),
        bid_price=101.0,
        ask_price=101.5,
        quote_ts=100.0,
        now_ts=102.0,
    )
    assert res_l["uncertain"] is False
    assert res_l["exec_price"] == 101.0
    assert res_l["gross_pnl"] == 1.0
    assert res_l["net_pnl"] < 1.0

    # SHORT closes using ask
    res_s = compute_true_net_pnl(
        _pos("SHORT", 100.0, 1.0),
        bid_price=98.5,
        ask_price=99.0,
        quote_ts=100.0,
        now_ts=102.0,
    )
    assert res_s["uncertain"] is False
    assert res_s["exec_price"] == 99.0
    assert res_s["gross_pnl"] == 1.0

    # Missing executable price -> uncertain=True (never assumes zero cost)
    res_miss = compute_true_net_pnl(_pos("LONG", 100.0, 1.0), bid_price=None, ask_price=101.0)
    assert res_miss["uncertain"] is True
    assert "missing_executable_bid_price" in res_miss["uncertainty_reason"]


def test_adaptive_profit_floor_tiers_and_monotonic_persistence(tmp_path) -> None:
    cfg = AdaptivePositionCheckerConfig()
    assert compute_adaptive_profit_floor(0.05, None, cfg) is None
    f1 = compute_adaptive_profit_floor(0.06, None, cfg)
    assert f1 == 0.02
    f2 = compute_adaptive_profit_floor(0.12, f1, cfg)
    assert f2 == 0.05
    f3 = compute_adaptive_profit_floor(0.20, f2, cfg)
    assert f3 == 0.10
    f4 = compute_adaptive_profit_floor(0.35, f3, cfg)
    assert f4 == 0.21
    f5 = compute_adaptive_profit_floor(0.50, f4, cfg)
    assert f5 == 0.40  # max(0.35, 0.50 * 0.80) = 0.40
    f6 = compute_adaptive_profit_floor(1.00, f5, cfg)
    assert f6 == 0.80
    # Pullback must NEVER lower an established floor
    assert compute_adaptive_profit_floor(0.10, f6, cfg) == 0.80

    # SQLite persistence survives checker restart without resetting peak or floor
    db = tmp_path / "scalping_system.sqlite"
    st = _state()
    st.peak_npnl = 0.60
    st.profit_floor = 0.48
    upsert_adaptive_position_state(st.to_dict(), db_path=db)
    # Even if an out-of-order smaller update tries to write, SQLite MAX keeps 0.60 / 0.48
    st_low = _state()
    st_low.peak_npnl = 0.10
    st_low.profit_floor = 0.02
    upsert_adaptive_position_state(st_low.to_dict(), db_path=db)
    loaded = load_adaptive_position_state(st.position_id, db_path=db)
    assert loaded is not None
    assert loaded["peak_npnl"] == 0.60
    assert loaded["profit_floor"] == 0.48

    # Partial fill leaves PARTIALLY_CLOSED; zero remaining marks CLOSED
    mark_adaptive_position_closed(st.position_id, remaining_qty=0.10, db_path=db)
    assert load_adaptive_position_state(st.position_id, db_path=db)["state"] == "PARTIALLY_CLOSED"
    mark_adaptive_position_closed(st.position_id, remaining_qty=0.0, db_path=db)
    assert load_adaptive_position_state(st.position_id, db_path=db)["state"] == "CLOSED"


def test_exit_priority_floor_overrides_momentum_and_300s_hard_cap() -> None:
    rows, candle_now = _make_trend_candles(direction="LONG", bars=45, include_unfinished_tail=False)
    opened = candle_now - 45.0
    st = _state("LONG", entry=100.0, qty=1.0, opened_at=opened)
    st.peak_npnl = 0.35
    st.profit_floor = 0.21
    pos = _pos("LONG", entry=100.0, qty=1.0)

    # Even with strong bullish 1m momentum, npnl <= 0.21 triggers CLOSE_PROFIT_PROTECTION
    dec, st2 = evaluate_adaptive_exit(
        pos=pos,
        state=st,
        bid_price=100.30,  # ~0.30 - ~0.13 fees = ~0.17 <= 0.21 floor
        ask_price=100.32,
        quote_ts=candle_now,
        ohlcv_1m=rows,
        already_closed=True,
        now_ts=candle_now,
    )
    assert dec["should_close"] is True
    assert dec["exit_reason"] == CLOSE_PROFIT_PROTECTION
    assert dec["priority"] == 3

    # At 300s, even strong momentum + profit cannot extend past max_holding_seconds
    st_cap = _state("LONG", entry=100.0, qty=1.0, opened_at=candle_now - 300.0)
    dec_cap, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st_cap,
        bid_price=100.25,
        ask_price=100.27,
        quote_ts=candle_now,
        ohlcv_1m=rows,
        already_closed=True,
        now_ts=candle_now,
    )
    assert dec_cap["should_close"] is True
    assert dec_cap["exit_reason"] == CLOSE_HARD_TIMEOUT
    assert dec_cap["priority"] == 9


def test_early_profit_stagnation_time_stop_reversal_and_emergency_hold() -> None:
    rows_bull, now_b = _make_trend_candles(direction="LONG", bars=45, include_unfinished_tail=False)
    rows_bear, now_s = _make_trend_candles(direction="SHORT", bars=45, include_unfinished_tail=False)
    pos = _pos("LONG", entry=100.0, qty=1.0)

    # 1. Early profit capture at 35s when strong continuation is absent (stale/neutral mom)
    st35 = _state("LONG", entry=100.0, qty=1.0, opened_at=now_b - 35.0)
    dec_early, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st35,
        bid_price=100.35,  # net ~0.22 >= 0.12
        ask_price=100.37,
        quote_ts=now_b,
        ohlcv_1m=rows_bull,
        already_closed=True,
        now_ts=now_b,
        config=AdaptivePositionCheckerConfig(momentum_extension=False),
    )
    assert dec_early["should_close"] is True
    assert dec_early["exit_reason"] == CLOSE_EARLY_PROFIT

    # Standard profit capture at 65s when extension off
    st65 = _state("LONG", entry=100.0, qty=1.0, opened_at=now_b - 65.0)
    dec_std, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st65,
        bid_price=100.35,
        ask_price=100.37,
        quote_ts=now_b,
        ohlcv_1m=rows_bull,
        already_closed=True,
        now_ts=now_b,
        config=AdaptivePositionCheckerConfig(momentum_extension=False),
    )
    assert dec_std["should_close"] is True
    assert dec_std["exit_reason"] == CLOSE_TAKE_PROFIT

    # 2. Stagnation at 95s when net PnL < $0.03
    st95 = _state("LONG", entry=100.0, qty=1.0, opened_at=now_b - 95.0)
    dec_stag, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st95,
        bid_price=100.12,  # gross 0.12 - ~0.13 cost = -0.01 < 0.03
        ask_price=100.14,
        quote_ts=now_b,
        ohlcv_1m=rows_bull,
        already_closed=True,
        now_ts=now_b,
    )
    assert dec_stag["should_close"] is True
    assert dec_stag["exit_reason"] == CLOSE_STAGNANT

    # 3. Time stop at 185s when net PnL is $0.04 (< $0.05) and momentum is confirmed
    st185 = _state("LONG", entry=100.0, qty=1.0, opened_at=now_b - 185.0)
    dec_tstop, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st185,
        bid_price=100.17,  # net ~0.04 in [0.03, 0.05)
        ask_price=100.19,
        quote_ts=now_b,
        ohlcv_1m=rows_bull,
        already_closed=True,
        now_ts=now_b,
    )
    assert dec_tstop["should_close"] is True
    assert dec_tstop["exit_reason"] == CLOSE_TIME_STOP

    # 4. Confirmed reversal on LONG (bearish 1m regime) closes as CLOSE_PROFIT_REVERSAL or CLOSE_REVERSAL
    st_rev = _state("LONG", entry=100.0, qty=1.0, opened_at=now_s - 40.0)
    dec_rev_p, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st_rev,
        bid_price=100.30,
        ask_price=100.32,
        quote_ts=now_s,
        ohlcv_1m=rows_bear,
        already_closed=True,
        now_ts=now_s,
    )
    assert dec_rev_p["should_close"] is True
    assert dec_rev_p["exit_reason"] == CLOSE_PROFIT_REVERSAL

    dec_rev_l, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st_rev,
        bid_price=99.90,
        ask_price=99.92,
        quote_ts=now_s,
        ohlcv_1m=rows_bear,
        already_closed=True,
        now_ts=now_s,
    )
    assert dec_rev_l["should_close"] is True
    assert dec_rev_l["exit_reason"] == CLOSE_REVERSAL

    # 5. Invalid/missing market data -> emergency preserve SL, NO unverified exit
    dec_emerg, _ = evaluate_adaptive_exit(
        pos=pos,
        state=st35,
        bid_price=None,
        ask_price=None,
        now_ts=now_b,
    )
    assert dec_emerg["should_close"] is False
    assert dec_emerg["emergency_preserve_sl"] is True
    assert dec_emerg["priority"] == 1


def test_idempotency_and_head_to_head_backtester(tmp_path) -> None:
    req1 = build_idempotent_exit_request_id("p1", CLOSE_STAGNANT, 0.25)
    req2 = build_idempotent_exit_request_id("p1", CLOSE_STAGNANT, 0.25)
    assert req1 == req2

    rows, _ = _make_trend_candles(direction="LONG", bars=120, include_unfinished_tail=False)
    report = run_adaptive_checker_comparison(
        {"SOLUSDT": rows},
        spread_pct_by_symbol={"SOLUSDT": 0.0002},
    )
    assert len(report["variants"]) == 4
    for v in report["variants"]:
        for key in (
            "total_net_pnl_usdt",
            "avg_net_pnl_usdt",
            "profit_factor",
            "win_rate_pct",
            "avg_hold_seconds",
            "avg_profit_giveback_usdt",
            "avg_mfe_usdt",
            "avg_mae_usdt",
            "max_drawdown_usdt",
            "pct_profits_retained",
            "stagnation_exits",
            "early_profit_exits",
            "reversal_exits",
        ):
            assert key in v

    db = tmp_path / "scalping_system.sqlite"
    assert record_adaptive_checker_backtest(report, db_path=db) > 0
    assert record_adaptive_exit_audit(
        {
            "position_id": "p1",
            "t_seconds": 95.0,
            "npnl": 0.01,
            "peak": 0.04,
            "profit_floor": None,
            "exit_reason": CLOSE_STAGNANT,
        },
        broker="binance",
        symbol="SOLUSDT",
        side="LONG",
        shadow_only=True,
        db_path=db,
    ) > 0
    assert table_counts(db)["adaptive_checker_backtests"] == 1
    assert table_counts(db)["adaptive_exit_audit"] == 1
