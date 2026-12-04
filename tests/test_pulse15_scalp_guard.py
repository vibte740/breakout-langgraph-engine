from services.pulse15_scalp_guard import (
    EXIT_BREAK_EVEN,
    EXIT_CHOCH_REVERSAL,
    EXIT_SL_INITIAL,
    EXIT_TIMER_MAX_DURATION,
    EXIT_TIMER_STAGNATION,
    EXIT_TP1,
    EXIT_TP2,
    EXIT_TRAILING_STOP,
    Pulse15ScalpGuardStrategy,
)
from services.strategy_brain_db import StrategyBrainDB


def test_sizing_leverage_and_order_preferences():
    strat = Pulse15ScalpGuardStrategy()
    # Normal balance -> $20 margin at 5x isolated leverage
    s_ok = strat.compute_position_sizing(entry_price=100.0, available_balance_usdt=200.0)
    assert s_ok["approved"] is True
    assert s_ok["leverage"] == 5
    assert s_ok["margin_usdt"] == 20.0
    assert s_ok["notional_usdt"] == 100.0
    assert s_ok["entry_order_type"] == "LIMIT"
    assert s_ok["post_only"] is True
    assert s_ok["allow_market_fallback"] is True

    # Smaller balance -> caps margin safely without ever escalating leverage
    s_small = strat.compute_position_sizing(entry_price=100.0, available_balance_usdt=30.0)
    assert s_small["approved"] is True
    assert s_small["leverage"] == 5
    assert s_small["margin_usdt"] == 10.5  # 35% of $30


def test_entry_gates_htf_atr_and_structural_sl():
    strat = Pulse15ScalpGuardStrategy()

    # Counter-HTF rejected by default
    res_htf = strat.evaluate_entry(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=100.0,
        available_balance_usdt=200.0,
        htf_bias="SHORT",
        atr_pct_15m=0.008,
        volume_ratio_15m=1.5,
        momentum_score=0.75,
        structure_swing_price=99.0,
    )
    assert res_htf["approved"] is False
    assert res_htf["reason"] == "counter_htf_blocked"

    # Low ATR dead chop rejected
    res_chop = strat.evaluate_entry(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=100.0,
        available_balance_usdt=200.0,
        htf_bias="LONG",
        atr_pct_15m=0.001,
        volume_ratio_15m=1.5,
        momentum_score=0.75,
        structure_swing_price=99.0,
    )
    assert res_chop["approved"] is False
    assert res_chop["reason"] == "low_atr_chop"

    # Structural SL too wide (> 6% ROI at 5x -> > 1.2% price move) rejected
    res_wide_sl = strat.evaluate_entry(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=100.0,
        available_balance_usdt=200.0,
        htf_bias="LONG",
        atr_pct_15m=0.008,
        volume_ratio_15m=1.5,
        momentum_score=0.75,
        structure_swing_price=97.5,  # 2.5% move -> 12.5% ROI > 6% max
    )
    assert res_wide_sl["approved"] is False
    assert res_wide_sl["reason"] == "structural_sl_exceeds_max_risk"

    # Valid HTF-aligned setup approved with fee-aware TP1/TP2
    res_ok = strat.evaluate_entry(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=100.0,
        available_balance_usdt=200.0,
        htf_bias="LONG",
        atr_pct_15m=0.008,
        volume_ratio_15m=1.5,
        momentum_score=0.75,
        structure_swing_price=99.0,
    )
    assert res_ok["approved"] is True
    assert res_ok["leverage"] == 5
    assert res_ok["tp1_close_pct"] == 0.50
    assert res_ok["tp2_close_pct"] == 0.50
    assert res_ok["tp1_price"] > 101.8  # +9% ROI at 5x (+1.8%) + fee buffer
    assert res_ok["tp2_price"] > 103.0  # +15% ROI at 5x (+3.0%) + fee buffer


def test_tp1_tp2_breakeven_trailing_timers_and_choch():
    strat = Pulse15ScalpGuardStrategy()
    entry = 100.0
    init_sl = 98.8  # -6% ROI at 5x

    # 1. No premature BE move at +2.5% ROI (+0.5% price move)
    r_noise = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=100.5,
        current_sl_price=init_sl,
        bars_in_trade=1,
    )
    assert r_noise["action"] == "HOLD"

    # 2. BE activates at +6.0% ROI (+1.2% price move) with fee buffer above entry
    r_be = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=101.25,
        current_sl_price=init_sl,
        bars_in_trade=2,
    )
    assert r_be["action"] == "UPDATE_SL"
    assert r_be["exit_reason"] == EXIT_BREAK_EVEN
    assert r_be["new_sl_price"] > entry

    # 3. TP1 partial close (50%) at >= +9.0% ROI + fee
    r_tp1 = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=101.9,  # +9.5% ROI
        current_sl_price=init_sl,
        tp1_filled=False,
        bars_in_trade=2,
    )
    assert r_tp1["action"] == "CLOSE_PARTIAL"
    assert r_tp1["close_pct"] == 0.50
    assert r_tp1["exit_reason"] == EXIT_TP1
    assert r_tp1["new_sl_price"] > entry

    # 4. Trailing stop activates post-TP1 / >= +8% ROI
    r_trail = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=102.4,  # +12% ROI
        current_sl_price=r_be["new_sl_price"],
        tp1_filled=True,
        peak_roi=0.12,
        bars_in_trade=3,
    )
    assert r_trail["action"] == "UPDATE_SL"
    assert r_trail["exit_reason"] == EXIT_TRAILING_STOP
    assert r_trail["new_sl_price"] > r_be["new_sl_price"]

    # 5. TP2 full close at >= +15.0% ROI + fee
    r_tp2 = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=103.1,  # +15.5% ROI
        current_sl_price=r_trail["new_sl_price"],
        tp1_filled=True,
        bars_in_trade=4,
    )
    assert r_tp2["action"] == "CLOSE_FULL"
    assert r_tp2["exit_reason"] == EXIT_TP2

    # 6. Stagnation timer at bar 5 with < +4.0% peak ROI
    r_stag = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=100.3,
        current_sl_price=init_sl,
        peak_roi=0.02,
        bars_in_trade=5,
        minutes_in_trade=75,
    )
    assert r_stag["action"] == "CLOSE_FULL"
    assert r_stag["exit_reason"] == EXIT_TIMER_STAGNATION

    # 7. Max trade duration cap at bar 8 (120m)
    r_max = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=101.0,
        current_sl_price=init_sl,
        peak_roi=0.05,
        bars_in_trade=8,
        minutes_in_trade=120,
    )
    assert r_max["action"] == "CLOSE_FULL"
    assert r_max["exit_reason"] == EXIT_TIMER_MAX_DURATION

    # 8. Opposing ChoCH ignored intra-bar (on_tick) when choch_require_close=True, triggered on bar close (on_bar)
    r_tick_choch = strat.on_tick(
        {
            "symbol": "SOLUSDT",
            "side": "LONG",
            "entry_price": entry,
            "price": 99.6,  # -2% ROI drawdown
            "current_sl_price": init_sl,
            "bars_in_trade": 2,
            "opposing_choch_detected": True,
        }
    )
    assert r_tick_choch["action"] == "HOLD"

    r_bar_choch = strat.on_bar(
        {
            "symbol": "SOLUSDT",
            "close": 99.6,
            "opposing_choch_detected": True,
            "position": {
                "symbol": "SOLUSDT",
                "side": "LONG",
                "entry_price": entry,
                "current_sl_price": init_sl,
                "bars_in_trade": 2,
            },
        }
    )
    assert r_bar_choch["action"] == "CLOSE_FULL"
    assert r_bar_choch["exit_reason"] == EXIT_CHOCH_REVERSAL

    # 9. Initial SL hit emits SL_INITIAL
    r_sl = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=entry,
        current_price=98.7,
        current_sl_price=init_sl,
    )
    assert r_sl["action"] == "CLOSE_FULL"
    assert r_sl["exit_reason"] == EXIT_SL_INITIAL


def test_pulse15_loads_from_strategy_brain_db(tmp_path):
    brain = StrategyBrainDB(db_path=tmp_path / "brain.sqlite")
    strat = Pulse15ScalpGuardStrategy.from_brain_db(brain)
    assert strat.cfg.leverage == 5
    assert strat.cfg.margin_usdt == 20.0
    assert strat.cfg.tp1_roi == 0.09
    assert strat.cfg.tp2_roi == 0.15


def test_pulse15_timed_positive_pnl_exit_rule():
    from services.pulse15_scalp_guard import EXIT_TIMED_POSITIVE_PNL
    from services.strategy_brain_db import default_strategy_b_config

    strat = Pulse15ScalpGuardStrategy(default_strategy_b_config())
    # Both time >= 45m AND pnl > 0 -> TIMED_POSITIVE_PNL_EXIT
    res_hit = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=100.0,
        current_price=100.6,  # +3.0% ROI at 5x -> +$0.60 USDT on $20 margin
        current_sl_price=98.8,
        bars_in_trade=3,
        minutes_in_trade=45.0,
        unrealized_pnl_usdt=0.60,
    )
    assert res_hit["action"] == "CLOSE_FULL"
    assert res_hit["exit_reason"] == EXIT_TIMED_POSITIVE_PNL
    assert res_hit["reduce_only"] is True
    assert res_hit["cancel_leftover_orders"] is True

    # Time >= 45m BUT pnl <= 0 -> does NOT trigger TIMED_POSITIVE_PNL_EXIT
    res_neg = strat.evaluate_exit(
        symbol="SOLUSDT",
        side="LONG",
        entry_price=100.0,
        current_price=99.6,
        current_sl_price=98.8,
        bars_in_trade=3,
        minutes_in_trade=45.0,
        unrealized_pnl_usdt=-0.40,
    )
    assert res_neg["exit_reason"] != EXIT_TIMED_POSITIVE_PNL
