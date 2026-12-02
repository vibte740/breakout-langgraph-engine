"""Unit tests for 5m SL/TP1-TP3 calibration, 5m reversal profit protection, reduceOnly sync, and Telegram JSON."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from config.settings import Settings
from models.state import (
    AIGatekeeperDecision,
    BreakoutSignal,
    TradeDecision,
    serialize_position_json,
)
from services.market_service import MarketService
from services.position_monitor_service import PositionMonitorService, TrackedPosition
from services.strategy_service import StrategyService, evaluate_5m_reversal
from services.telegram_service import TelegramService, split_json_for_telegram


class DummyEnum(Enum):
    SAMPLE = "sample_val"


def _make_5m_ohlcv(closes: list[float], spread: float = 15.0) -> list[list[float]]:
    base_ts = 1_700_000_000_000
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i > 0 else c
        h = max(o, c) + spread
        l = min(o, c) - spread
        rows.append([base_ts + i * 300_000, o, h, l, c, 1000.0])
    return rows


def test_5m_sl_and_tp_tiers_long_and_short_cover_fees():
    svc = StrategyService(
        atr_multiplier_sl=1.35,
        tp1_r_mult=1.0,
        tp2_r_mult=1.8,
        tp3_r_mult=2.8,
        taker_fee_rate=0.00055,
        slippage_buffer_pct=0.0005,
        min_tp_fee_mult=2.5,
    )

    # LONG setup
    long_t = svc.calculate_5m_sl_tp_tiers(
        entry_price=60_000.0,
        direction="long",
        atr_5m=180.0,
        swing_low_5m=59_780.0,
        swing_high_5m=60_150.0,
    )
    assert long_t.stop_loss < 60_000.0 < long_t.breakeven_price < long_t.tp1 < long_t.tp2 < long_t.tp3
    round_trip_cost = 60_000.0 * long_t.round_trip_cost_pct
    assert (long_t.tp1 - 60_000.0) >= 2.5 * round_trip_cost
    assert pytest.approx(long_t.tp1_close_pct + long_t.tp2_close_pct + long_t.tp3_close_pct, rel=1e-6) == 1.0

    # SHORT setup
    short_t = svc.calculate_5m_sl_tp_tiers(
        entry_price=3_000.0,
        direction="short",
        atr_5m=12.0,
        swing_low_5m=2_985.0,
        swing_high_5m=3_014.0,
    )
    assert short_t.tp3 < short_t.tp2 < short_t.tp1 < short_t.breakeven_price < 3_000.0 < short_t.stop_loss
    short_rt_cost = 3_000.0 * short_t.round_trip_cost_pct
    assert (3_000.0 - short_t.tp1) >= 2.5 * short_rt_cost


@pytest.mark.asyncio
async def test_5m_reversal_captures_profit_after_grace_window():
    settings = Settings(
        reversal_grace_seconds=300,
        taker_fee_rate=0.00055,
        slippage_buffer_pct=0.0005,
        trailing_atr_mult_5m=0.75,
    )
    monitor = PositionMonitorService(settings=settings)

    # Build 5m series that rallied from 100 -> 103, then sharply reversed on closed 5m bars to 100.6
    # (still in net profit > fees above entry=100.0, but EMA9 crossed below EMA21 and MACD turned negative).
    closes = [100.0 + i * 0.25 for i in range(15)] + [102.5, 101.8, 101.2, 100.8, 100.55, 100.55]
    ohlcv = _make_5m_ohlcv(closes, spread=0.1)
    df_5m = MarketService.ohlcv_to_dataframe(ohlcv)
    is_rev, _, _ = evaluate_5m_reversal(df_5m, "long")
    assert is_rev is True

    mock_ms = SimpleNamespace(
        fetch_ohlcv=AsyncMock(return_value=ohlcv),
        ohlcv_to_dataframe=MarketService.ohlcv_to_dataframe,
        close_position_reduce_only=AsyncMock(return_value={"closed": True, "order": {"id": "cls1"}}),
        update_stop_loss_reduce_only=AsyncMock(return_value="sl_new"),
    )

    pos = TrackedPosition(
        thread_id="perp_breakout:binance:SOL/USDT:USDT:5m",
        exchange="binance",
        symbol="SOL/USDT:USDT",
        perp_ticker="SOLUSDT",
        direction="long",
        entry_price=100.0,
        quantity=10.0,
        remaining_qty=10.0,
        stop_loss=98.5,
        initial_sl=98.5,
        breakeven_price=100.16,
        tp1=101.5,
        tp2=102.7,
        tp3=104.2,
        atr_5m=0.8,
        opened_at_ts=1000.0,
    )
    monitor.register_position(pos)

    # 1. Within post-entry grace window (t=1100 < 1000 + 300) -> does NOT premature-exit
    ev_early = await monitor.check_open_positions(mock_ms, now_ts=1100.0)
    assert ev_early == []
    assert mock_ms.close_position_reduce_only.await_count == 0

    # 2. Past grace window (t=1400 >= 1300) while still in profit -> REVERSAL_PROFIT_CLOSE!
    ev_after = await monitor.check_open_positions(mock_ms, now_ts=1400.0)
    assert len(ev_after) == 1
    assert ev_after[0]["action"] == "REVERSAL_PROFIT_CLOSE"
    assert mock_ms.close_position_reduce_only.await_count == 1
    assert "binance:SOL/USDT:USDT" not in monitor.active_positions


@pytest.mark.asyncio
async def test_post_tp1_breakeven_and_weakening_sl_tighten():
    settings = Settings(
        reversal_grace_seconds=300,
        taker_fee_rate=0.00055,
        slippage_buffer_pct=0.0005,
        trailing_atr_mult_5m=0.75,
    )
    monitor = PositionMonitorService(settings=settings)

    # Rallies past TP1 (101.5) to 102.4, then pulls back on closed candle to 101.9 (weakening < EMA9)
    closes = [100.0 + i * 0.16 for i in range(16)] + [102.4, 102.2, 101.85, 101.9]
    ohlcv = _make_5m_ohlcv(closes, spread=0.08)

    mock_ms = SimpleNamespace(
        fetch_ohlcv=AsyncMock(return_value=ohlcv),
        ohlcv_to_dataframe=MarketService.ohlcv_to_dataframe,
        close_position_reduce_only=AsyncMock(return_value={"closed": True}),
        update_stop_loss_reduce_only=AsyncMock(return_value="sl_tight_1"),
    )

    pos = TrackedPosition(
        thread_id="perp_breakout:bybit:AVAX/USDT:USDT:5m",
        exchange="bybit",
        symbol="AVAX/USDT:USDT",
        perp_ticker="AVAXUSDT",
        direction="long",
        entry_price=100.0,
        quantity=20.0,
        remaining_qty=20.0,
        stop_loss=98.8,
        initial_sl=98.8,
        breakeven_price=100.16,
        tp1=101.5,
        tp2=103.0,
        tp3=104.5,
        atr_5m=0.8,
        opened_at_ts=1000.0,
    )
    monitor.register_position(pos)

    events = await monitor.check_open_positions(mock_ms, now_ts=1500.0)
    actions = [e["action"] for e in events]
    assert "TP1_HIT" in actions
    assert pos.tp1_hit is True
    assert pos.stop_loss >= pos.breakeven_price
    assert mock_ms.update_stop_loss_reduce_only.await_count == 1


@pytest.mark.asyncio
async def test_exchange_place_protective_orders_uses_reduce_only():
    svc = MarketService(settings=Settings())
    mock_client = SimpleNamespace(
        markets={"BTC/USDT:USDT": {"swap": True, "linear": True}},
        price_to_precision=lambda s, p: str(round(p, 2)),
        amount_to_precision=lambda s, q: str(round(q, 3)),
        create_order=AsyncMock(
            side_effect=[
                {"id": "sl_1"},
                {"id": "tp_1"},
                {"id": "tp_2"},
                {"id": "tp_3"},
            ]
        ),
    )
    svc._exchanges = {"binance": mock_client}
    svc._exchange = mock_client

    res = await svc.place_protective_orders(
        exchange_id="binance",
        symbol="BTC/USDT:USDT",
        direction="long",
        total_qty=1.0,
        sl_price=59_500.0,
        tp_levels=[
            {"tier": "TP1", "price": 60_500.0, "close_pct": 0.45},
            {"tier": "TP2", "price": 60_900.0, "close_pct": 0.30},
            {"tier": "TP3", "price": 61_400.0, "close_pct": 0.25},
        ],
    )
    assert res["sl_order_id"] == "sl_1"
    assert res["tp_order_ids"] == ["tp_1", "tp_2", "tp_3"]
    for call in mock_client.create_order.call_args_list:
        params = call.args[5]
        assert params.get("reduceOnly") is True


@pytest.mark.asyncio
async def test_position_opened_json_payload_and_telegram_chunking_dedup():
    sig = BreakoutSignal(
        symbol="BTC/USDT:USDT",
        direction="long",
        entry_price=60_000.0,
        breakout_price=59_900.0,
        breakout_strength=0.6,
        volume_ratio=2.5,
        atr=180.0,
        atr_pct=0.3,
        stop_loss=59_750.0,
        take_profit=60_250.0,
        take_profit_1=60_250.0,
        take_profit_2=60_450.0,
        take_profit_3=60_700.0,
        breakeven_price=60_096.0,
        risk_reward=1.84,
        donchian_high=59_900.0,
        donchian_low=59_400.0,
        confirmed=True,
    )
    td = TradeDecision(
        symbol="BTC/USDT:USDT",
        direction="long",
        entry_price=60_000.0,
        stop_loss=59_750.0,
        take_profit=60_250.0,
        take_profit_1=60_250.0,
        take_profit_2=60_450.0,
        take_profit_3=60_700.0,
        breakeven_price=60_096.0,
        risk_reward=1.84,
        position_size_pct=1.0,
        quantity=0.4,
        signal=sig,
        ai_decision=AIGatekeeperDecision(
            symbol="BTC/USDT:USDT",
            action="approve",
            confidence=0.91,
            reasoning="Clean 5m breakout",
            risk_factors=[],
        ),
        status="executed",
        thread_id="perp_breakout:binance:BTC/USDT:USDT:5m",
        exchange="binance",
        perp_ticker="BTCUSDT",
        order_id="ord_999",
    )

    payload = td.to_opened_position_payload(
        mode="DEMO",
        webhook_result={"status_code": 200, "response": {"position_id": "pos_123"}},
    )
    # Inject non-native types to verify serialize_position_json never raises
    payload["extra_decimal"] = Decimal("12.345")
    payload["extra_enum"] = DummyEnum.SAMPLE
    payload["extra_dt"] = datetime.now(timezone.utc)

    raw_json = serialize_position_json(payload)
    parsed = json.loads(raw_json)
    assert parsed["event"] == "POSITION_OPENED"
    assert parsed["exchange"] == "binance"
    assert parsed["mode"] == "DEMO"
    assert parsed["market_type"] == "PERPETUAL"
    assert parsed["symbol"] == "BTCUSDT"
    assert parsed["order_id"] == "ord_999"
    assert parsed["position_id"] == "pos_123"
    assert len(parsed["tp_levels"]) == 3

    # Verify >4096-char chunking never exceeds Telegram limit
    huge_payload = {**payload, "large_notes": ["x" * 200 for _ in range(30)]}
    chunks = split_json_for_telegram("<b>Header</b>", serialize_position_json(huge_payload))
    assert len(chunks) >= 2
    assert all(len(c) <= 4096 for c in chunks)

    # Verify TelegramService deduplicates identical order_id sends
    tg = TelegramService(settings=Settings(telegram_bot_token="tok", telegram_chat_id="12345"))
    tg.send_html_messages = AsyncMock(return_value=True)
    assert await tg.send_position_opened(payload) is True
    assert await tg.send_position_opened(payload) is False
    assert tg.send_html_messages.await_count == 1
