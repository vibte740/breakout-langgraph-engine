"""Telegram multi-coin dispatch + strict per-position dedup tests."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from config.settings import Settings
from services.telegram_dedup_store import TelegramDedupStore
from services.telegram_service import TelegramService


def _payload(
    symbol: str,
    *,
    broker: str = "binance",
    side: str = "LONG",
    order_id: str | None = "ord_1",
    entry: float = 100.0,
    tp: float = 102.0,
    sl: float = 98.0,
    timestamp_utc: str = "2026-12-02T20:00:00+00:00",
) -> dict:
    return {
        "event": "POSITION_OPENED",
        "exchange": broker,
        "symbol": symbol,
        "side": side,
        "entry_price": entry,
        "tp1": tp,
        "take_profit": tp,
        "stop_loss": sl,
        "order_id": order_id,
        "timestamp_utc": timestamp_utc,
    }


def _service() -> tuple[TelegramService, AsyncMock]:
    tg = TelegramService(
        settings=Settings(telegram_bot_token="tok", telegram_chat_id="12345"),
        dedup_store=TelegramDedupStore(":memory:"),
    )
    send = AsyncMock(return_value=True)
    tg.send_html_messages = send
    return tg, send


@pytest.mark.asyncio
async def test_multiple_distinct_coins_dispatch_and_duplicate_suppressed():
    tg, send = _service()

    coins = [
        ("SOLUSDT", "bybit", "LONG", "ord_sol", 74.85, 72.90),
        ("ETHUSDT", "okx", "SHORT", "ord_eth", 2210.5, 2265.0),
        ("AVAXUSDT", "binance", "LONG", "ord_avax", 31.2, 30.1),
        ("BTCUSDT", "binance", "LONG", "ord_btc", 60347.5, 59800.0),
    ]
    for sym, broker, side, oid, tp, sl in coins:
        ok = await tg.send_position_opened(
            _payload(sym, broker=broker, side=side, order_id=oid, tp=tp, sl=sl)
        )
        assert ok is True

    assert send.await_count == 4
    sent = [c.args[0][0] for c in send.await_args_list]
    assert "[LG] BYBIT | SOLUSDT | LONG | TP: 74.85 | SL: 72.9" in sent
    assert "[LG] OKX | ETHUSDT | SHORT | TP: 2210.5 | SL: 2265" in sent
    assert "[LG] BINANCE | AVAXUSDT | LONG | TP: 31.2 | SL: 30.1" in sent
    assert "[LG] BINANCE | BTCUSDT | LONG | TP: 60347.5 | SL: 59800" in sent

    # Re-sending the exact same order must be suppressed (no new Telegram call).
    dup_ok = await tg.send_position_opened(
        _payload("BTCUSDT", order_id="ord_btc", tp=60347.5, sl=59800.0)
    )
    assert dup_ok is False
    assert send.await_count == 4


@pytest.mark.asyncio
async def test_null_order_id_does_not_repeat_across_timestamps():
    """The old bug keyed on timestamp_utc, so every cycle re-alerted BTCUSDT."""
    tg, send = _service()

    first = _payload("BTCUSDT", order_id=None, timestamp_utc="2026-12-02T20:00:00+00:00")
    second = _payload("BTCUSDT", order_id=None, timestamp_utc="2026-12-02T20:00:20+00:00")

    assert await tg.send_position_opened(first) is True
    assert await tg.send_position_opened(second) is False
    assert send.await_count == 1


@pytest.mark.asyncio
async def test_dedup_survives_new_service_instance():
    """Persistent SQLite dedup prevents replay after a container restart."""
    store = TelegramDedupStore(":memory:")
    settings = Settings(telegram_bot_token="tok", telegram_chat_id="12345")

    first = TelegramService(settings=settings, dedup_store=store)
    first.send_html_messages = AsyncMock(return_value=True)
    assert await first.send_position_opened(_payload("SOLUSDT", order_id="ord_sol")) is True

    restarted = TelegramService(settings=settings, dedup_store=store)
    restarted.send_html_messages = AsyncMock(return_value=True)
    assert await restarted.send_position_opened(_payload("SOLUSDT", order_id="ord_sol")) is False
