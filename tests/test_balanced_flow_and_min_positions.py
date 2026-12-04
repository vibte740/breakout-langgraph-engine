"""Tests verifying balanced fluctuation thresholds and 5-6 concurrent open slot capacity."""
from __future__ import annotations

from models.state import OHLCV
from services.capacity import (
    MAX_POSITIONS_PER_BROKER,
    MIN_OPEN_POSITIONS,
    TARGET_MIN_OPEN_POSITIONS,
    broker_target_total_slots,
    dynamic_capacity,
    total_max_slots,
)
from services.risk_guards import check_lightweight_fluctuation


def test_capacity_does_not_double_subtract_open_positions_and_sustains_5_to_6_slots():
    assert MIN_OPEN_POSITIONS == 5
    assert TARGET_MIN_OPEN_POSITIONS == 6
    assert MAX_POSITIONS_PER_BROKER["okx"] >= 3

    # Each broker already has open positions AND still has free available USDT:
    # free_slots must reflect additional positions fundable by free USDT without double-subtracting open!
    balances = {
        "binance": {"available": 10.0},  # can fund +2 more (10 * 0.85 / 3.80 = 2) -> total 2+2 = 4
        "bybit": {"available": 10.0},    # can fund +2 more (10 * 0.85 / 3.50 = 2) -> total 1+2 = 3
        "okx": {"available": 9.0},       # can fund +2 more (9 * 0.85 / 3.50 = 2)  -> total 1+2 = 3
    }
    open_counts = {"binance": 2, "bybit": 1, "okx": 1}

    cap = dynamic_capacity(balances, open_counts)
    assert cap["binance"]["max_slots"] == 4
    assert cap["binance"]["free_slots"] == 2
    assert cap["bybit"]["max_slots"] == 3
    assert cap["bybit"]["free_slots"] == 2
    assert cap["okx"]["max_slots"] == 3
    assert cap["okx"]["free_slots"] == 2
    assert total_max_slots(cap) >= TARGET_MIN_OPEN_POSITIONS

    # Direct helper check
    assert broker_target_total_slots("binance", 10.0, open_count=2) == 4
    assert broker_target_total_slots("okx", 9.0, open_count=1) == 3


def test_normal_moderate_wick_crypto_candles_are_not_starved():
    # Normal 5m crypto candles with ~55% wick ratio (previously over-blocked at 0.55)
    bars = [
        OHLCV(
            timestamp=1_700_000_000_000 + i * 300_000,
            open=100.0 + i * 0.1,
            high=100.0 + i * 0.1 + 0.35,
            low=100.0 + i * 0.1 - 0.15,
            close=100.0 + i * 0.1 + 0.22,
            volume=1500.0,
        )
        for i in range(12)
    ]
    ok, reason = check_lightweight_fluctuation(
        bars,
        atr=0.35,
        side="LONG",
        stop_loss=99.0,
        spread_pct=0.0007,
        volume_24h_usd=30_000_000.0,
    )
    assert ok is True
    assert reason == "ok"
