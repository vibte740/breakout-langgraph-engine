"""Dynamic per-broker balance-headroom slot capacity tests."""

from __future__ import annotations

from types import SimpleNamespace

from services.capacity import broker_max_slots, dynamic_capacity, total_max_slots
from services.position_monitor_service import PositionMonitorService


def test_dynamic_capacity_binance3_bybit2_okx1():
    capacity = dynamic_capacity(
        {
            "binance": {"available": 22.0},
            "bybit": {"available": 12.0},
            "okx": {"available": 6.0},
        },
        {},
    )
    assert capacity["binance"]["max_slots"] == 3   # 22*0.85/5.00 = 3.74
    assert capacity["bybit"]["max_slots"] == 2     # 12*0.85/5.00 = 2.04
    assert capacity["okx"]["max_slots"] == 1       # 6*0.85/3.50 = 1.45
    assert total_max_slots(capacity) == 6


def test_broker_without_minimum_margin_has_zero_slots():
    assert broker_max_slots("okx", 4.00) == 0      # headroom 3.40 < 3.50
    assert broker_max_slots("bybit", 5.80) == 0    # headroom 4.93 < 5.00
    assert broker_max_slots("okx", 4.20) == 1      # headroom 3.57 >= 3.50


def test_open_positions_reduce_free_slots():
    capacity = dynamic_capacity(
        {"binance": {"available": 22.0}},
        {"binance": 2},
    )
    assert capacity["binance"]["max_slots"] == 3
    assert capacity["binance"]["open"] == 2
    assert capacity["binance"]["free_slots"] == 1


def test_duplicate_symbol_across_brokers_is_blocked():
    monitor = object.__new__(PositionMonitorService)
    monitor._positions = {
        "binance:ETHUSDT": SimpleNamespace(
            perp_ticker="ETHUSDT", symbol="ETH/USDT:USDT", exchange="binance"
        )
    }
    assert monitor.is_symbol_active_on_other_broker("ETHUSDT", "bybit") is True
    assert monitor.is_symbol_active_on_other_broker("ETHUSDT", "okx") is True
    assert monitor.is_symbol_active_on_other_broker("ETHUSDT", "binance") is False
    assert monitor.is_symbol_active_on_other_broker("SOLUSDT", "bybit") is False
