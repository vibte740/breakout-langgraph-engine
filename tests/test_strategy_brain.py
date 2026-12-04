"""Unit tests for the central StrategyBrain decision authority.

Covers:
  * the brain is the single hot-reloadable entry authority,
  * valid LONG/SHORT setups in trend/pullback/range conditions are not
    over-filtered into zero trades,
  * late / over-extended and obvious counter-trend entries are filtered,
  * post-SL per-symbol cooldown and session/hour weighting work in UTC and UTC+3.
"""
from __future__ import annotations

import copy
import json
import os
import time
from datetime import datetime, timezone

import pytest

from services.strategy_brain import (
    DEFAULT_BRAIN_POLICY,
    StrategyBrain,
    build_context_from_market_data,
    build_context_from_payload,
    get_strategy_brain,
    load_brain_policy,
    normalize_side,
    reset_brain_cache,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def _policy(tmp_path, **overrides):
    policy = copy.deepcopy(DEFAULT_BRAIN_POLICY)
    for dotted, value in overrides.items():
        cursor = policy
        keys = dotted.split(".")
        for key in keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[keys[-1]] = value
    path = tmp_path / "brain_policy.json"
    path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return path, policy


def _brain(tmp_path, **overrides):
    path, policy = _policy(tmp_path, **overrides)
    trade_db = tmp_path / "missing-trades.db"
    return StrategyBrain(policy_path=path, trade_db_path=trade_db), path, policy


def _ctx(side="LONG", **overrides):
    base = {
        "symbol": "ADAUSDT",
        "side": side,
        "entry_price": 104.8,
        "trigger_price": 104.5,
        "close_15m": 105.0,
        "ema20_15m": 104.0,
        "ema50_15m": 103.0,
        "vwap_15m": 103.5,
        "rsi_15m": 58.0,
        "adx_15m": 26.0,
        "atr_15m": 2.0,
        "atr_pct_15m": 1.9,
        "setup_type": "mtf_regime_momentum_15m",
        "bias_15m": "bullish",
        "now": NOW,
    }
    if side == "SHORT":
        base.update(
            {
                "entry_price": 95.2,
                "trigger_price": 95.5,
                "close_15m": 95.0,
                "ema20_15m": 96.0,
                "ema50_15m": 97.0,
                "vwap_15m": 96.5,
                "rsi_15m": 42.0,
                "bias_15m": "bearish",
            }
        )
    base.update(overrides)
    return base


def _trade(symbol, minutes_ago, *, pnl, reason, base=NOW):
    ts = int(base.timestamp() * 1000) - int(minutes_ago * 60_000)
    return {
        "symbol": symbol,
        "side": "LONG",
        "net_realized_pnl": pnl,
        "exit_reason": reason,
        "time_ms": ts,
    }


def test_brain_is_central_authority_and_hot_reloads(tmp_path, monkeypatch):
    brain, path, _ = _brain(tmp_path)
    monkeypatch.setenv("BRAIN_POLICY_PATH", str(path))
    reset_brain_cache()

    # Module-level accessor sees the same hot-reloaded authority.
    shared = get_strategy_brain()
    assert shared.load_policy()["authority"] == "SINGLE_SOURCE_OF_TRUTH"
    assert "YOUR BRAIN" in __import__("services.strategy_brain", fromlist=["x"]).__doc__

    ctx = _ctx(entry_price=101.0, trigger_price=100.0, atr_15m=5.0, rsi_15m=60.0)
    first = brain.evaluate(ctx)
    assert first.allowed, first.reason
    assert first.mode == "TREND_FOLLOW"

    # Edit only the JSON policy (no code change) => new gate applies immediately.
    updated = brain.load_policy()
    updated["version"] = 2
    updated["guardrails"]["max_chase_atr"] = 0.10
    path.write_text(json.dumps(updated), encoding="utf-8")
    future = time.time() + 2
    os.utime(path, (future, future))

    second = brain.evaluate(ctx)
    assert not second.allowed
    assert "entry_extended" in second.reason
    assert brain.load_policy()["version"] == 2
    assert load_brain_policy().get("version") in {1, 2}


def test_valid_long_and_short_setups_pass_in_three_modes(tmp_path):
    brain, _, _ = _brain(tmp_path)

    trend_long = brain.evaluate(_ctx("LONG"))
    assert trend_long.allowed, trend_long.reason
    assert trend_long.mode == "TREND_FOLLOW"

    trend_short = brain.evaluate(_ctx("SHORT"))
    assert trend_short.allowed, trend_short.reason
    assert trend_short.mode == "TREND_FOLLOW"

    pullback_long = brain.evaluate(
        _ctx(
            "LONG",
            entry_price=104.1,
            trigger_price=104.0,
            close_15m=104.1,
            ema20_15m=104.0,
            ema50_15m=103.0,
            vwap_15m=103.4,
            adx_15m=18.0,
            rsi_15m=55.0,
        )
    )
    assert pullback_long.allowed, pullback_long.reason
    assert pullback_long.mode == "PULLBACK_BOUNCE"

    pullback_short = brain.evaluate(
        _ctx(
            "SHORT",
            entry_price=95.9,
            trigger_price=96.0,
            close_15m=95.9,
            ema20_15m=96.0,
            ema50_15m=97.0,
            vwap_15m=96.6,
            adx_15m=18.0,
            rsi_15m=45.0,
        )
    )
    assert pullback_short.allowed, pullback_short.reason
    assert pullback_short.mode == "PULLBACK_BOUNCE"

    range_long = brain.evaluate(
        _ctx(
            "LONG",
            entry_price=99.95,
            trigger_price=99.9,
            close_15m=99.95,
            ema20_15m=100.0,
            ema50_15m=100.02,
            vwap_15m=100.0,
            adx_15m=10.0,
            rsi_15m=32.0,
            setup_type="range_scalp",
            bias_15m="neutral",
        )
    )
    assert range_long.allowed, range_long.reason
    assert range_long.mode == "RANGE_SCALP"

    range_short = brain.evaluate(
        _ctx(
            "SHORT",
            entry_price=100.05,
            trigger_price=100.1,
            close_15m=100.05,
            ema20_15m=100.0,
            ema50_15m=99.98,
            vwap_15m=100.0,
            adx_15m=10.0,
            rsi_15m=68.0,
            setup_type="range_scalp",
            bias_15m="neutral",
        )
    )
    assert range_short.allowed, range_short.reason
    assert range_short.mode == "RANGE_SCALP"


def test_late_overextended_and_counter_trend_entries_are_filtered(tmp_path):
    brain, _, _ = _brain(tmp_path)

    late = brain.evaluate(_ctx(entry_price=105.0, trigger_price=100.0, atr_15m=5.0))
    assert not late.allowed
    assert "entry_extended" in late.reason

    hot_long = brain.evaluate(_ctx("LONG", rsi_15m=80.0))
    assert not hot_long.allowed
    assert "rsi_overbought_long" in hot_long.reason

    cold_short = brain.evaluate(_ctx("SHORT", rsi_15m=20.0))
    assert not cold_short.allowed
    assert "rsi_oversold_short" in cold_short.reason

    # SHORT into an upward 15m push (ADA/ETC/XRP-style mistake).
    short_into_push = brain.evaluate(
        _ctx("SHORT", close_15m=105.0, bias_15m="bullish")
    )
    assert not short_into_push.allowed
    assert "counter_trend_short" in short_into_push.reason

    # LONG into a downward 15m push (VVV/ENA/ARB-style mistake).
    long_into_drop = brain.evaluate(
        _ctx("LONG", close_15m=95.0, entry_price=95.2, bias_15m="bearish")
    )
    assert not long_into_drop.allowed
    assert "counter_trend_long" in long_into_drop.reason


def test_post_sl_per_symbol_cooldown(tmp_path):
    brain, _, _ = _brain(tmp_path)
    ctx = _ctx(entry_price=104.8, trigger_price=104.5)

    same_symbol_recent = [_trade("ADAUSDT", 5, pnl=-0.30, reason="SL")]
    blocked = brain.evaluate(ctx, trades=same_symbol_recent)
    assert not blocked.allowed
    assert "post_sl_cooldown_symbol_ADAUSDT" in blocked.reason
    assert blocked.cooldown_remaining_min >= 9

    other_symbol_recent = [_trade("XRPUSDT", 5, pnl=-0.30, reason="SL")]
    allowed_other = brain.evaluate(ctx, trades=other_symbol_recent)
    assert allowed_other.allowed, allowed_other.reason

    older_sl = [_trade("ADAUSDT", 20, pnl=-0.30, reason="SL")]
    allowed_older = brain.evaluate(ctx, trades=older_sl)
    assert allowed_older.allowed, allowed_older.reason

    take_profit_recent = [_trade("ADAUSDT", 5, pnl=0.20, reason="TP")]
    allowed_tp = brain.evaluate(ctx, trades=take_profit_recent)
    assert allowed_tp.allowed, allowed_tp.reason


def test_session_and_hour_weighting_reduces_size_without_freezing(tmp_path):
    brain, _, _ = _brain(tmp_path)
    # The candidate symbol must differ from the losing history symbols so the
    # post-SL cooldown does not mask the session-weighting assertion.
    ctx = _ctx("LONG", symbol="SOLUSDT", entry_price=104.8, trigger_price=104.5)
    hour_10 = datetime(2026, 12, 4, 10, 5, tzinfo=UTC)
    now_10 = datetime(2026, 12, 4, 10, 30, tzinfo=UTC)

    # Three trades at 10:00 UTC = 13:00 UTC+3; two are SLs => weak hour.
    weak_trades = [
        _trade("ADAUSDT", 1, pnl=-0.30, reason="SL", base=hour_10),
        _trade("ETCUSDT", 2, pnl=-0.25, reason="SL", base=hour_10),
        _trade("XRPUSDT", 3, pnl=0.20, reason="TP", base=hour_10),
    ]

    decision = brain.evaluate(ctx, trades=weak_trades, now=now_10)
    assert decision.allowed, decision.reason
    assert decision.weak_session is True
    assert decision.size_multiplier == 0.5
    assert decision.require_stronger_setup is True
    assert decision.hour_utc == 10
    assert decision.hour_utc3 == 13
    assert decision.session == "LONDON"

    perf = brain.performance_summary(trades=weak_trades, now=now_10)
    assert 10 in perf["hours_utc"]
    assert 13 in perf["hours_utc3"]
    assert 10 in perf["weak_hours_utc"]
    assert 13 in perf["weak_hours_utc3"]

    # A single losing trade is not enough: the hour stays full-size.
    strong_trades = weak_trades[2:]
    strong = brain.evaluate(ctx, trades=strong_trades, now=now_10)
    assert strong.allowed
    assert strong.weak_session is False
    assert strong.size_multiplier == 1.0


def test_context_builders_and_side_normalization():
    assert normalize_side("buy") == "LONG"
    assert normalize_side("sell") == "SHORT"

    class FakeMarketData:
        current_price = 104.8
        closed_candle_close_15m = 105.0
        ema_20_15m = 104.0
        ema_50_15m = 103.0
        vwap_15m = 103.5
        rsi_15m = 58.0
        adx_15m = 26.0
        atr = 2.0
        atr_pct_15m = 1.9
        bias_15m_trend = "bullish"
        bias_5m_trend = "bullish"
        volume_ratio_15m = 1.4
        ema_20 = 104.5
        ema_50 = 103.5
        rsi = 57.0

    ctx = build_context_from_market_data(
        "ADAUSDT", "long", FakeMarketData(), entry_price=104.8, trigger_price=104.5
    )
    assert ctx["side"] == "long"
    assert ctx["ema20_15m"] == 104.0
    assert ctx["bias_15m"] == "bullish"

    payload_ctx = build_context_from_payload(
        {
            "symbol": "ADAUSDT",
            "side": "SHORT",
            "entry": 1.23,
            "breakout_level": 1.22,
            "bias_15m": "bullish",
            "metadata": {"atr": 0.01},
        }
    )
    assert payload_ctx["symbol"] == "ADAUSDT"
    assert payload_ctx["trigger_price"] == 1.22
