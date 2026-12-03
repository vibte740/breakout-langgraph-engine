"""Tests for LangGraph ``origin='lg'`` tagging and outbound Telegram audit rows."""

from __future__ import annotations

import sqlite3

import pytest

from config.settings import Settings
from services.telegram_dedup_store import TelegramDedupStore
from services.telegram_service import TelegramService
from services.webhook_service import WebhookService


class _FakeResponse:
    status_code = 200
    text = ""
    headers: dict[str, str] = {}

    def json(self):
        return {"status": "ok"}


class _FakeTelegramClient:
    def __init__(self) -> None:
        self.is_closed = False
        self.posts: list[dict] = []

    async def post(self, url, json=None, timeout=None):
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        return _FakeResponse()


@pytest.mark.asyncio
async def test_webhook_service_injects_lg_origin_and_secret():
    service = WebhookService(
        settings=Settings(
            webhook_url="https://receiver.example/webhook/all",
            webhook_secret="test-secret",
            telegram_bot_token="tok",
            telegram_chat_id="123",
        )
    )
    captured: dict = {}

    async def _fake_post(url, payload, headers):
        captured.update(payload)
        return _FakeResponse()

    service._post_with_retry = _fake_post  # type: ignore[assignment]
    result = await service.send_signal({"symbol": "BTCUSDT", "side": "LONG"})

    assert result["success"] is True
    assert captured["origin"] == "lg"
    assert captured["secret"] == "test-secret"
    assert captured["mode"] == "LIVE"
    assert captured["size_mode"] == "balance_pct"
    assert captured["balance_pct"] == pytest.approx(0.50)
    assert captured["leverage"] == 5
    assert 10.0 <= captured["margin_usdt"] <= 15.0
    assert captured["margin_mode"] == "isolated"
    assert captured["margin_usdt"] == pytest.approx(15.0)


@pytest.mark.asyncio
async def test_webhook_service_broker_mode_targets_live_endpoint():
    service = WebhookService(
        settings=Settings(
            webhook_url="https://receiver.example/webhook/all",
            webhook_secret="test-secret",
            live_webhook_mode="broker",
        )
    )
    captured: dict = {}

    async def _fake_post(url, payload, headers):
        captured["url"] = url
        return _FakeResponse()

    service._post_with_retry = _fake_post  # type: ignore[assignment]
    await service.send_signal({"symbol": "ETHUSDT", "side": "LONG", "exchange": "okx"})
    assert captured["url"] == "https://receiver.example/webhook/okx"


@pytest.mark.asyncio
async def test_telegram_audit_posts_to_receiver_endpoint():
    service = TelegramService(
        settings=Settings(
            telegram_bot_token="tok",
            telegram_chat_id="12345",
            webhook_url="https://receiver.example/webhook/all",
            webhook_secret="test-secret",
            telegram_audit_timeout=1.0,
        ),
        dedup_store=TelegramDedupStore(":memory:"),
    )
    fake_client = _FakeTelegramClient()
    service._client = fake_client  # type: ignore[assignment]

    ok = await service.send_html_messages(
        ["BTCUSDT | LONG | TP: 62000 | SL: 59000"],
        symbol="BTCUSDT",
        side="LONG",
        order_id="ord-9",
    )
    assert ok is True
    assert len(fake_client.posts) == 2

    audit = fake_client.posts[-1]
    assert audit["url"] == "https://receiver.example/internal/telegram-audit"
    assert audit["json"]["service"] == "breakout_langgraph_engine"
    assert audit["json"]["origin"] == "lg"
    assert audit["json"]["symbol"] == "BTCUSDT"
    assert audit["json"]["side"] == "LONG"
    assert audit["json"]["order_id"] == "ord-9"
    assert audit["json"]["status_code"] == 200
    assert audit["json"]["secret"] == "test-secret"


@pytest.mark.asyncio
async def test_telegram_send_writes_complete_audit_row(tmp_path):
    db_path = tmp_path / "trading.db"
    settings = Settings(
        telegram_bot_token="tok",
        telegram_chat_id="12345",
        telegram_audit_db=str(db_path),
    )
    service = TelegramService(
        settings=settings,
        dedup_store=TelegramDedupStore(":memory:"),
    )
    fake_client = _FakeTelegramClient()
    service._client = fake_client  # type: ignore[assignment]

    ok = await service.send_html_messages(
        ["ETHUSDT | SHORT | TP: 2200 | SL: 2300"],
        symbol="ETHUSDT",
        side="SHORT",
        order_id="ord-123",
    )
    assert ok is True

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT service, origin, symbol, side, order_id, message_preview, status_code, sent_at "
            "FROM telegram_logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    service_name, origin, symbol, side, order_id, preview, status_code, sent_at = row
    assert service_name == "breakout_langgraph_engine"
    assert origin == "lg"
    assert symbol == "ETHUSDT"
    assert side == "SHORT"
    assert order_id == "ord-123"
    assert "ETHUSDT | SHORT" in preview
    assert status_code == 200
    assert sent_at
