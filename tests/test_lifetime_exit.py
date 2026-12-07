"""Two-stage 1s lifetime + net-PnL exit rule (engine-side parity)."""

from __future__ import annotations

import time

import pytest

from services.lifetime_exit import (
    REASON_FIRST_20S_POSITIVE,
    REASON_MAX_60S_MANUAL,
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


def test_first_20s_positive_net_pnl_closes_immediately():
    for held in (5.0, 18.0):
        pos = {
            "broker": "binance",
            "symbol": "BTCUSDT",
            "side": "LONG",
            "strategy": "strategy_a",
            "qty": 1.0,
            "entry_price": 100.0,
            "mark_price": 100.5,  # gross +0.50, round-trip fee ~0.1103 -> net +0.3897
            "opened_at": time.time() - held,
        }
        decision = evaluate_lifetime_exit(pos)
        assert decision["should_close"] is True
        assert decision["reason"] == REASON_FIRST_20S_POSITIVE
        assert decision["exit_reason"] == "Manual"


def test_first_10s_negative_or_fee_eroded_holds():
    pos = {
        "broker": "binance",
        "symbol": "BTCUSDT",
        "side": "LONG",
        "strategy": "strategy_b",
        "qty": 1.0,
        "entry_price": 100.0,
        "mark_price": 100.05,  # gross +0.05, round-trip fee ~0.11 -> net negative
        "opened_at": time.time() - 5.0,
    }
    decision = evaluate_lifetime_exit(pos)
    assert decision["should_close"] is False
    assert decision["reason"] == ""


def test_between_20s_and_60s_never_closes_early():
    for t in (21.0, 35.0, 45.0, 59.0):
        neg = evaluate_lifetime_exit(_pos(t, -0.50))
        assert neg["should_close"] is False
        pos = evaluate_lifetime_exit(_pos(t, 0.40))
        assert pos["should_close"] is False


def test_60s_and_above_unconditionally_closes_any_strategy_or_pnl():
    for strat in ("strategy_a", "strategy_d", "strategy_e", "mtf_regime_momentum_15m", ""):
        for net_pnl in (-1.25, 0.0, 0.50):
            row = _pos(60.0, net_pnl, strategy=strat)
            if strat == "":
                row.pop("strategy", None)
            decision = evaluate_lifetime_exit(row)
            assert decision["should_close"] is True
            assert decision["reason"] == REASON_MAX_60S_MANUAL
            assert decision["exit_reason"] == "Manual"


def test_net_pnl_subtracts_round_trip_fees_and_funding():
    pos = {
        "side": "LONG",
        "strategy": "STRATEGY_B",
        "qty": 2.0,
        "entry_price": 100.0,
        "mark_price": 101.0,
        "funding_fee": 0.05,
    }
    # gross +2.00, round-trip fee 0.055% * (200 + 202) = 0.2211, funding 0.05
    assert position_net_pnl_usdt(pos, fee_pct=0.055) == pytest.approx(1.7289)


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
async def test_position_checker_uses_two_stage_20s_60s_rule():
    from config.settings import Settings
    from services.order_list_queue import OrderListQueue
    from services.position_checker import CheckerResult, PositionChecker

    settings = Settings(
        _env_file=None,
        position_checker_enabled=True,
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
    now = time.time()
    positions = [
        {
            "broker": "binance",
            "symbol": "T0USDT",
            "side": "LONG",
            "strategy": "strategy_a",
            "qty": 1.0,
            "entry_price": 100.0,
            "mark_price": 100.6,
            "opened_at": now - 15.0,  # <= 20s positive -> close
        },
        {
            "broker": "binance",
            "symbol": "T1USDT",
            "side": "LONG",
            "strategy": "strategy_b",
            "qty": 1.0,
            "entry_price": 100.0,
            "mark_price": 99.0,
            "opened_at": now - 25.0,  # 20s..60s negative -> hold
        },
        {
            "broker": "binance",
            "symbol": "T2USDT",
            "side": "LONG",
            "strategy": "strategy_d",
            "qty": 1.0,
            "entry_price": 100.0,
            "mark_price": 98.5,
            "opened_at": now - 61.0,  # >= 60s negative -> unconditional close
        },
    ]

    result = CheckerResult()
    survivors = await checker._enforce_exits(positions, result)

    assert [row["symbol"] for row in survivors] == ["T1USDT"]
    assert [row["reason"] for row in result.closed] == [
        REASON_FIRST_20S_POSITIVE,
        REASON_MAX_60S_MANUAL,
    ]
    assert [row["exit_reason"] for row in result.closed] == ["Manual", "Manual"]
    assert len(gateway.calls) == 2
