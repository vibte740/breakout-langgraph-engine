"""Unit tests for the UTC+3 Hour-of-Day & Rolling Hourly Loss/SL Symbol Guardrail."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from services.risk_guards import (
    SYMBOL_HOUR_BLOCKLISTED,
    clear_hourly_loss_tracker,
    evaluate_symbol_prefilter,
    normalize_base_asset,
    parse_symbol_blocked_hours_utc3,
    record_symbol_trade_outcome,
)


def _utc_for_utc3(hour: int, minute: int = 15) -> datetime:
    """Build a UTC datetime corresponding to ``hour:minute`` in UTC+3."""
    dt_utc3 = datetime(2026, 12, 4, hour, minute, tzinfo=timezone(timedelta(hours=3)))
    return dt_utc3.astimezone(timezone.utc)


def setup_function():
    clear_hourly_loss_tracker()


def test_base_asset_normalization():
    assert normalize_base_asset("BTCUSDT") == "BTC"
    assert normalize_base_asset("BTC/USDT:USDT") == "BTC"
    assert normalize_base_asset("BTC-USDT-SWAP") == "BTC"
    assert normalize_base_asset("XRP-PERP") == "XRP"
    assert normalize_base_asset("init_usdt") == "INIT"


@pytest.mark.parametrize(
    "symbol,blocked_hour,open_hour",
    [
        ("INIT-USDT-SWAP", 22, 14),
        ("PIEVERSE/USDT:USDT", 19, 11),
        ("XRPUSDT", 1, 15),
        ("XRP-USDT-SWAP", 17, 15),
        ("FILUSDT", 23, 10),
        ("FIL/USDT:USDT", 0, 10),
        ("HYPEUSDT", 8, 2),
        ("HYPE-USDT-SWAP", 16, 2),
        ("HYPE/USDT:USDT", 17, 2),
        ("AVAXUSDT", 0, 12),
        ("AVAX-USDT-SWAP", 16, 12),
        ("AVAX/USDT:USDT", 18, 12),
    ],
)
def test_symbol_blocked_in_utc3_bad_hour_and_allowed_in_healthy_hour(symbol, blocked_hour, open_hour):
    res_blocked = evaluate_symbol_prefilter(symbol, now_utc=_utc_for_utc3(blocked_hour, 15))
    assert res_blocked["approved"] is False
    assert res_blocked["reason"] == SYMBOL_HOUR_BLOCKLISTED
    assert res_blocked["hour_utc3"] == blocked_hour
    assert int(res_blocked["remaining_minutes"]) >= 45
    assert "UTC+3" in str(res_blocked["window"])

    res_open = evaluate_symbol_prefilter(symbol, now_utc=_utc_for_utc3(open_hour, 15))
    assert res_open["approved"] is True
    assert res_open["reason"] == "OK"
    assert res_open["hour_utc3"] == open_hour


@pytest.mark.parametrize("symbol", ["BTCUSDT", "ETH-USDT-SWAP", "SOL/USDT:USDT", "LINKUSDT", "ARBUSDT"])
def test_non_blocked_symbols_pass_across_hours(symbol):
    for hour in (0, 2, 8, 15, 17, 22):
        res = evaluate_symbol_prefilter(symbol, now_utc=_utc_for_utc3(hour, 20))
        assert res["approved"] is True
        assert res["reason"] == "OK"


def test_hard_blacklisted_symbols_are_always_rejected():
    # SUI/ADA live on the permanent zero-bypass hard blacklist.
    res = evaluate_symbol_prefilter("SUIUSDT", now_utc=_utc_for_utc3(15, 20))
    assert res["approved"] is False
    assert res["reason"] == "BLOCKED_BLACKLIST"


def test_env_override_symbol_blocked_hours_utc3():
    rules = parse_symbol_blocked_hours_utc3("SOL:10,14-15;DOGE:21")
    assert rules["SOL"] == frozenset({10, 14, 15})
    assert rules["DOGE"] == frozenset({21})

    res_block = evaluate_symbol_prefilter("SOLUSDT", now_utc=_utc_for_utc3(14, 10), blocked_hours_map=rules)
    assert res_block["approved"] is False
    assert res_block["reason"] == SYMBOL_HOUR_BLOCKLISTED
    # Contiguous 14-15 window -> 50 min left in hour 14 + 60 min in hour 15 = 110 min
    assert res_block["remaining_minutes"] == 110
    assert res_block["window"] == "14:00-16:00 UTC+3"

    res_ok = evaluate_symbol_prefilter("SOLUSDT", now_utc=_utc_for_utc3(16, 5), blocked_hours_map=rules)
    assert res_ok["approved"] is True


def test_rolling_hourly_loss_standby_blocks_remainder_of_hour_and_clears_next_hour():
    t1 = _utc_for_utc3(13, 10)
    t2 = _utc_for_utc3(13, 25)
    t_check_same_hour = _utc_for_utc3(13, 40)
    t_next_hour = _utc_for_utc3(14, 5)

    # First SL does not block yet (threshold = 2)
    record_symbol_trade_outcome("SOLUSDT", -1.10, "SL", now_utc=t1)
    assert evaluate_symbol_prefilter("SOL/USDT:USDT", now_utc=t1)["approved"] is True

    # Second SL in same UTC+3 hour triggers remainder-of-hour standby
    record_symbol_trade_outcome("SOL-USDT-SWAP", -1.20, "SL", now_utc=t2)
    blocked = evaluate_symbol_prefilter("SOLUSDT", now_utc=t_check_same_hour)
    assert blocked["approved"] is False
    assert blocked["reason"] == SYMBOL_HOUR_BLOCKLISTED
    assert blocked["hour_utc3"] == 13
    assert blocked["remaining_minutes"] == 20

    # Automatically clears at the next UTC+3 hour
    reopened = evaluate_symbol_prefilter("SOLUSDT", now_utc=t_next_hour)
    assert reopened["approved"] is True
    assert reopened["reason"] == "OK"
