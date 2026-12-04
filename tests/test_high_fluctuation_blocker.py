"""Unit tests for High-Fluctuation / Anti-Whipsaw / Stop-Hunt Coin Blocker & Quarantine."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pytest

from config.blacklist import is_blacklisted
from models.state import OHLCV
from services.volatility_guard import (
    BLOCKED_SHORT_STOP_HUNT_REASON,
    BLOCKED_WHIPSAW_REASON,
    evaluate_whipsaw_and_stop_hunt,
    is_whipsaw_quarantined,
    log_whipsaw_block,
    quarantine_whipsaw_symbol,
)


def _make_clean_trending_candles(n: int = 25, start: float = 100.0, step: float = 0.4) -> list[OHLCV]:
    """Structured bullish trend bars with small controlled wicks (<25% of range)."""
    out: list[OHLCV] = []
    px = start
    for i in range(n):
        o = px
        c = px + step
        h = c + step * 0.12
        l = o - step * 0.12
        out.append(OHLCV(timestamp=1_700_000_000_000 + i * 300_000, open=o, high=h, low=l, close=c, volume=1000.0))
        px = c
    return out


def _make_clean_downtrend_candles(n: int = 25, start: float = 100.0, step: float = 0.4) -> list[OHLCV]:
    """Structured bearish trend bars with small controlled wicks (<25% of range)."""
    out: list[OHLCV] = []
    px = start
    for i in range(n):
        o = px
        c = px - step
        h = o + step * 0.12
        l = c - step * 0.12
        out.append(OHLCV(timestamp=1_700_000_000_000 + i * 300_000, open=o, high=h, low=l, close=c, volume=1000.0))
        px = c
    return out


def test_clean_structured_candles_pass_long_and_short():
    bull = _make_clean_trending_candles(25)
    res_long = evaluate_whipsaw_and_stop_hunt(bull, side="LONG", stop_loss=99.0)
    assert res_long.allowed is True
    assert res_long.reason == "ok"
    assert res_long.wick_ratio < 0.30

    bear = _make_clean_downtrend_candles(25)
    res_short = evaluate_whipsaw_and_stop_hunt(
        bear,
        side="SHORT",
        stop_loss=92.0,
        current_atr_pct=0.5,
        rolling_24h_atr_pct=0.45,
    )
    assert res_short.allowed is True
    assert res_short.reason == "ok"


def test_heavy_two_sided_wicks_blocked_as_whipsaw():
    candles: list[OHLCV] = []
    for i in range(25):
        # Tiny body 0.1, long upper wick 0.8 and lower wick 0.8 => wick_ratio ~ 0.94 > 0.55
        o = 100.0 + i * 0.05
        c = o + 0.10
        h = c + 0.80
        l = o - 0.80
        candles.append(OHLCV(timestamp=1_700_000_000_000 + i * 300_000, open=o, high=h, low=l, close=c, volume=1000.0))

    res = evaluate_whipsaw_and_stop_hunt(candles, side="LONG")
    assert res.allowed is False
    assert res.reason == BLOCKED_WHIPSAW_REASON
    assert res.wick_ratio > 0.55


def test_alternating_green_red_overlapping_chop_blocked_as_whipsaw():
    candles: list[OHLCV] = []
    for i in range(25):
        # Solid bodies (low wick ratio) that alternate green/red every bar with overlapping ranges
        if i % 2 == 0:
            o, c = 100.0, 100.8
            h, l = 100.85, 99.95
        else:
            o, c = 100.8, 100.0
            h, l = 100.85, 99.95
        candles.append(OHLCV(timestamp=1_700_000_000_000 + i * 300_000, open=o, high=h, low=l, close=c, volume=1000.0))

    res = evaluate_whipsaw_and_stop_hunt(candles, side="SHORT")
    assert res.allowed is False
    assert res.reason == BLOCKED_WHIPSAW_REASON
    assert res.flip_rate >= 0.65


def test_abnormal_range_spike_blocked_as_whipsaw():
    candles = _make_clean_trending_candles(25, start=100.0, step=0.4)
    # Inject a 4.5x abnormal pump-dump spike bar in the last 20 bars
    spike_prev = candles[18]
    candles[19] = OHLCV(
        timestamp=spike_prev.timestamp + 300_000,
        open=spike_prev.close,
        high=spike_prev.close + 2.4,
        low=spike_prev.close - 0.2,
        close=spike_prev.close + 0.4,
        volume=5000.0,
    )
    res = evaluate_whipsaw_and_stop_hunt(candles, side="LONG")
    assert res.allowed is False
    assert res.reason == BLOCKED_WHIPSAW_REASON
    assert res.spike_ratio > 3.0


def test_short_upward_spike_near_sl_blocked_as_stop_hunt():
    candles = _make_clean_downtrend_candles(25, start=100.0, step=0.35)
    # Replace bar -2 with a sharp upward stop-hunt wick reaching SL=92.5 while keeping overall avg wick <= 0.55
    prev = candles[-3]
    candles[-2] = OHLCV(
        timestamp=prev.timestamp + 300_000,
        open=91.5,
        high=92.55,   # upper_wick = 1.05 > 1.8 * 0.20 and > 0.45 * 1.25; reaches above SL 92.5
        low=91.3,
        close=91.3,   # body = 0.20
        volume=2000.0,
    )
    res = evaluate_whipsaw_and_stop_hunt(
        candles,
        side="SHORT",
        stop_loss=92.5,
        current_atr_pct=0.4,
        rolling_24h_atr_pct=0.4,
    )
    assert res.allowed is False
    assert res.reason == BLOCKED_SHORT_STOP_HUNT_REASON


def test_short_elevated_atr_vs_rolling_baseline_blocked():
    candles = _make_clean_downtrend_candles(25, start=100.0, step=0.35)
    res = evaluate_whipsaw_and_stop_hunt(
        candles,
        side="SHORT",
        stop_loss=99.0,
        current_atr_pct=1.80,
        rolling_24h_atr_pct=0.90,  # 2.0x > 1.6x
    )
    assert res.allowed is False
    assert res.reason == BLOCKED_SHORT_STOP_HUNT_REASON
    assert res.atr_ratio > 1.6


def test_quarantine_6h_and_auto_promote_to_permanent_blacklist(tmp_path: Path, monkeypatch, caplog):
    q_file = tmp_path / "whipsaw_quarantine.json"
    bl_file = tmp_path / "coin_blacklist.json"
    bl_file.write_text(json.dumps({"base_assets": [], "exact_symbols": []}), encoding="utf-8")

    monkeypatch.setenv("WHIPSAW_QUARANTINE_PATH", str(q_file))
    monkeypatch.setenv("COIN_BLACKLIST_PATH", str(bl_file))
    monkeypatch.setenv("WHIPSAW_PERMANENT_BLACKLIST_STRIKES", "3")

    now = time.time()
    rec1 = quarantine_whipsaw_symbol(
        "WHIPTESTUSDT",
        reason=BLOCKED_WHIPSAW_REASON,
        wick_ratio=0.72,
        flip_rate=0.75,
        broker="binance",
        side="SHORT",
        now=now,
    )
    assert rec1["strikes"] == 1
    assert rec1["quarantined_until"] >= now + 21600.0
    assert rec1["promoted_to_permanent_blacklist"] is False

    hit, qrec = is_whipsaw_quarantined("WHIPTEST-USDT-SWAP", now=now + 60)
    assert hit is True
    assert qrec["reason"] == BLOCKED_WHIPSAW_REASON

    # Expired after > 6 hours
    hit_after, _ = is_whipsaw_quarantined("WHIPTESTUSDT", now=now + 22000.0)
    assert hit_after is False

    # 2nd and 3rd strikes auto-promote to permanent coin_blacklist.json
    quarantine_whipsaw_symbol("WHIPTESTUSDT", now=now + 10)
    rec3 = quarantine_whipsaw_symbol("WHIPTESTUSDT", now=now + 20)
    assert rec3["strikes"] == 3
    assert rec3["promoted_to_permanent_blacklist"] is True
    assert is_blacklisted("WHIPTESTUSDT") is True

    with caplog.at_level(logging.WARNING):
        msg = log_whipsaw_block(
            "WHIPTESTUSDT",
            broker="bybit",
            side="short",
            wick_ratio=0.72,
            flip_rate=0.75,
            reason=BLOCKED_WHIPSAW_REASON,
        )
    assert msg == "WHIPSAW_BLOCK | Broker=BYBIT | Symbol=WHIPTESTUSDT | Side=SHORT | WickRatio=0.72 | FlipRate=0.75 | Reason=BLOCKED_HIGH_FLUCTUATION_WHIPSAW"
    assert msg in caplog.text
