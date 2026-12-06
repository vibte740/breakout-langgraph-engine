"""Unconditional lifetime + net-PnL exit rule (engine-side parity)."""

from __future__ import annotations

import time

import pytest

from services.lifetime_exit import (
    REASON_FAST_PROFIT,
    REASON_GIVEBACK,
    REASON_MAX_HOLD,
    REASON_TIME_STOP,
    evaluate_lifetime_exit,
    position_net_pnl_usdt,
)


def _pos(lifetime: float, net_pnl: float, **extra):
    return {
        "broker": "binance",
        "symbol": "BTCUSDT",
        "side": "LONG",
        "strategy": "parallel_scalp_node",
        "qty": 1.0,
        "unrealized_pnl": net_pnl,
        "opened_at": time.time() - lifetime,
        **extra,
    }


def test_under_60s_never_profit_exits():
    decision = evaluate_lifetime_exit(_pos(55.0, 0.25))
    assert decision["should_close"] is False
    assert decision["reason"] == ""


def test_61s_below_twelve_cents_stays_open():
    decision = evaluate_lifetime_exit(_pos(61.0, 0.08))
    assert decision["should_close"] is False
    assert decision["reason"] == ""


def test_61s_at_twelve_cents_closes_on_fast_profit_lock():
    decision = evaluate_lifetime_exit(_pos(61.0, 0.12))
    assert decision["should_close"] is True
    assert decision["reason"] == REASON_FAST_PROFIT


def test_giveback_guard_closes_after_peak_fades():
    decision = evaluate_lifetime_exit(
        _pos(30.0, 0.01), peak_net_pnl_usdt=0.07
    )
    assert decision["should_close"] is True
    assert decision["reason"] == REASON_GIVEBACK


def test_180s_time_stop_closes_not_clearly_green():
    decision = evaluate_lifetime_exit(_pos(181.0, 0.02))
    assert decision["should_close"] is True
    assert decision["reason"] == REASON_TIME_STOP


def test_301s_negative_hits_time_stop_before_hard_cap():
    decision = evaluate_lifetime_exit(_pos(301.0, -0.35))
    assert decision["should_close"] is True
    assert decision["reason"] == REASON_TIME_STOP


def test_301s_clearly_green_still_hits_hard_cap():
    decision = evaluate_lifetime_exit(_pos(301.0, 0.04))
    assert decision["should_close"] is True
    assert decision["reason"] == REASON_MAX_HOLD


def test_mtf_regime_momentum_is_out_of_scope():
    pos = _pos(400.0, 1.00, strategy="mtf_regime_momentum_15m")
    decision = evaluate_lifetime_exit(pos)
    assert decision["should_close"] is False
    assert decision["reason"] == "NOT_SCALP_SCOPE"


def test_unknown_strategy_is_not_force_closed():
    pos = _pos(400.0, 1.00)
    pos.pop("strategy", None)
    decision = evaluate_lifetime_exit(pos)
    assert decision["should_close"] is False
    assert decision["reason"] == "NOT_SCALP_SCOPE"


def test_net_pnl_subtracts_exit_fee_and_funding():
    pos = {
        "side": "LONG",
        "strategy": "STRATEGY_B",
        "qty": 2.0,
        "entry_price": 100.0,
        "mark_price": 101.0,
        "funding_fee": 0.05,
    }
    # gross +2.00, exit-only fee 0.055% * 202 = 0.1111, funding 0.05
    assert position_net_pnl_usdt(pos, fee_pct=0.055) == pytest.approx(1.8389)


class _Gateway:
    def __init__(self):
        self.calls = []

    async def apply_action(self, position, action, *, sl_roi_pct, reason, **kw):
        self.calls.append(
            {
                "symbol": position.symbol,
                "action": action,
                "reason": reason,
            }
        )
        return {"ok": True, "closed": True}


@pytest.mark.asyncio
async def test_position_checker_uses_lifetime_rule():
    from config.settings import Settings
    from services.order_list_queue import OrderListQueue
    from services.position_checker import CheckerResult, PositionChecker

    settings = Settings(
        _env_file=None,
        position_checker_enabled=True,
        position_checker_profit_lock_seconds=60.0,
        position_checker_safety_max_seconds=300.0,
        position_checker_profit_lock_min_net_pnl_usdt=0.12,
        position_checker_fee_pct=0.055,
        position_checker_entry_cooldown_seconds=0.0,
    )
    gateway = _Gateway()
    checker = PositionChecker(
        settings=settings,
        gateway=gateway,
        hunter=object(),
        market_service=object(),
        queue=OrderListQueue(settings=settings, use_memory=True),
        llm=None,
        state_path="/tmp/lifetime_exit_state.json",
    )
    positions = [
        _pos(61.0, 0.08),
        _pos(61.0, 0.12),
        _pos(301.0, -0.35),
    ]
    for index, row in enumerate(positions):
        row["symbol"] = f"T{index}USDT"

    result = CheckerResult()
    survivors = await checker._enforce_exits(positions, result)

    assert [row["symbol"] for row in survivors] == ["T0USDT"]
    assert [row["reason"] for row in result.closed] == [
        REASON_FAST_PROFIT,
        REASON_TIME_STOP,
    ]
    assert len(gateway.calls) == 2
