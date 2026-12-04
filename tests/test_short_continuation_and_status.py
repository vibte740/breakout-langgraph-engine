"""Tests for bearish 5m short-continuation entries and live status telemetry."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from models.state import BreakoutSignal, MarketData, OHLCV
from services.live_status_service import record_candidate, reset_cycle, write_live_status
from services.roi_levels import compute_roi_levels
from services.strategy_service import StrategyService


def _bearish_market_data(*, rsi: float = 35.0, current: float = 98.5) -> MarketData:
    ohlcv = []
    start_ms = int(time.time() * 1000) - 30 * 300_000
    for i in range(30):
        px = 105.0 - i * 0.20
        ohlcv.append(
            OHLCV(
                timestamp=start_ms + i * 300_000,
                open=px + 0.15,
                high=px + 0.25,
                low=px - 0.25,
                close=px,
                volume=1_200.0 if i == 29 else 900.0,
            )
        )
    return MarketData(
        symbol="BTC/USDT:USDT",
        timeframe="5m",
        ohlcv=ohlcv,
        current_price=current,
        atr=1.0,
        atr_pct=1.0,
        volume_avg_20=1_000.0,
        volume_current=1_200.0,
        donchian_high=110.0,
        donchian_low=99.0,
        donchian_mid=104.5,
        ema_20=100.0,
        ema_50=105.0,
        rsi=rsi,
        adx=28.0,
        bias_5m_trend="bearish",
        bias_15m_trend="bearish",
        bias_5m_bos="bearish",
        bias_15m_bos="bearish",
        bias_5m_swing_high=105.0,
        bias_5m_swing_low=96.0,
        bias_15m_swing_high=108.0,
        bias_15m_swing_low=94.0,
    )


def test_detects_bearish_trend_continuation_short():
    strategy = StrategyService()
    diag: dict = {}
    signal = strategy.detect_short_continuation(_bearish_market_data(), diagnostics=diag)

    assert signal is not None
    assert signal.direction == "short"
    assert signal.setup_type == "short_continuation"
    assert signal.direction == "short"
    assert signal.breakout_candle_close_ts > 0
    assert diag["reason"] == "short_continuation_signal"
    assert signal.confirmed is False

    confirmed = strategy.confirm_breakout(signal, _bearish_market_data(current=98.7))
    assert confirmed.confirmed is True


def test_rejects_only_rsi_capitulation_below_20():
    strategy = StrategyService()
    diag: dict = {}
    signal = strategy.detect_short_continuation(
        _bearish_market_data(rsi=15.0), diagnostics=diag
    )
    assert signal is None
    assert diag["reason"] == "short_continuation_rsi_capitulation"


def test_short_clear_path_only_blocks_support_inside_half_tp_distance():
    strategy = StrategyService()
    ok, reason = strategy.clear_path_to_tp1(
        direction="short",
        entry_price=100.0,
        tp1_price=98.0,
        resistance_15m=110.0,
        support_15m=99.5,
    )
    assert ok is False
    assert "support" in reason

    ok, reason = strategy.clear_path_to_tp1(
        direction="short",
        entry_price=100.0,
        tp1_price=98.0,
        resistance_15m=110.0,
        support_15m=98.5,
    )
    assert ok is True
    assert reason == "clear_path"


def test_live_status_file_contains_strategy_positions_and_reasons(tmp_path, monkeypatch):
    status_path = tmp_path / "live_bot_status.txt"
    monkeypatch.setenv("LIVE_BOT_STATUS_PATH", str(status_path))
    reset_cycle()
    record_candidate(
        symbol="ETHUSDT",
        exchange="bybit",
        stage="ai",
        direction="short",
        reason="bearish 5m continuation",
        action="approve",
        confidence=0.81,
    )

    levels = compute_roi_levels(100.0, "short", 5)
    write_live_status(
        open_positions=[
            {
                "broker": "bybit",
                "symbol": "ETHUSDT",
                "side": "short",
                "entry": 100.0,
                "stop_loss": levels.sl,
                "tp1": levels.tp1,
                "tp2": levels.tp2,
                "mode": "LIVE",
            }
        ],
        balances={
            "binance": {"available": 10.0, "equity": 20.0, "used_margin": 10.0, "mode": "LIVE"},
            "bybit": {"available": 11.0, "equity": 11.0, "used_margin": 0.0, "mode": "LIVE"},
            "okx": {"available": 6.0, "equity": 6.0, "used_margin": 0.0, "mode": "LIVE"},
        },
        counts={
            "binance": {"demo": 0, "live": 0, "total": 0},
            "bybit": {"demo": 0, "live": 1, "total": 1},
            "okx": {"demo": 0, "live": 0, "total": 0},
        },
        short_brokers=["binance", "okx"],
        deepseek_model="deepseek-chat",
    )

    text = status_path.read_text(encoding="utf-8")
    assert "SL              : ATR-calibrated 8.8%-8.8% ROI" in text
    assert "TP1             : 8.0% ROI (60% close)" in text
    assert "TP2             : 12.0% ROI (40% runner)" in text
    assert "max 6.00 USDT" in text
    assert "15m post-close symbol cooldown" in text
    assert "ETHUSDT SHORT" in text
    assert "TOP SCANNED SHORT CANDIDATES" in text
    assert "bearish 5m continuation" in text
    assert "Below 3-open minimum: BINANCE, OKX" in text
