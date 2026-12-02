"""Async Telegram dispatcher for trade alerts and complete POSITION_OPENED JSON payloads."""
from __future__ import annotations

from collections import OrderedDict
import html
import logging
from typing import Any

import httpx

from config.settings import get_settings
from models.state import serialize_position_json
from services.telegram_dedup_store import TelegramDedupStore, resolve_dedup_db

logger = logging.getLogger(__name__)

TELEGRAM_MAX_LEN = 4096
JSON_CHUNK_BODY_MAX = 3600


def split_json_for_telegram(header_html: str, json_str: str, max_len: int = TELEGRAM_MAX_LEN) -> list[str]:
    """
    Format a header + JSON code block into one or more valid HTML Telegram messages
    guaranteed <= `max_len` characters without breaking HTML tags or truncating JSON.
    """
    escaped_full = html.escape(json_str)
    single = f"{header_html}\n<pre><code class=\"language-json\">{escaped_full}</code></pre>"
    if len(single) <= max_len:
        return [single]

    lines = json_str.splitlines()
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    budget = min(JSON_CHUNK_BODY_MAX, max_len - 300)

    for line in lines:
        esc_line = html.escape(line)
        # Split pathological single lines safely if needed
        while len(esc_line) > budget:
            part = esc_line[:budget]
            esc_line = esc_line[budget:]
            if buf:
                chunks.append("\n".join(buf))
                buf, buf_len = [], 0
            chunks.append(part)

        added = len(esc_line) + (1 if buf else 0)
        if buf and (buf_len + added) > budget:
            chunks.append("\n".join(buf))
            buf = [esc_line]
            buf_len = len(esc_line)
        else:
            buf.append(esc_line)
            buf_len += added

    if buf:
        chunks.append("\n".join(buf))

    total = len(chunks)
    messages: list[str] = []
    for idx, body in enumerate(chunks, start=1):
        prefix = header_html if idx == 1 else f"<b>📄 Position JSON ({idx}/{total})</b>"
        if idx == 1 and total > 1:
            prefix = f"{header_html} <i>(Part 1/{total})</i>"
        messages.append(f"{prefix}\n<pre><code class=\"language-json\">{body}</code></pre>")
    return messages


class TelegramService:
    """Dispatches complete POSITION_OPENED JSON alerts and 5m reversal notifications to Telegram."""

    def __init__(
        self,
        settings=None,
        max_dedup_keys: int = 1000,
        dedup_store: TelegramDedupStore | None = None,
    ):
        self.settings = settings or get_settings()
        self._client: httpx.AsyncClient | None = None
        self._sent_keys: OrderedDict[str, bool] = OrderedDict()
        self._max_dedup_keys = max_dedup_keys
        self._dedup_store: TelegramDedupStore | None = dedup_store

    def get_dedup_store(self) -> TelegramDedupStore:
        """Return the persistent dedup store (lazily created on first send)."""
        if self._dedup_store is None:
            self._dedup_store = TelegramDedupStore(resolve_dedup_db(self.settings))
        return self._dedup_store

    def _chat_ids(self) -> list[str]:
        raw = str(self.settings.telegram_chat_id or "").strip()
        return [cid.strip() for cid in raw.split(",") if cid.strip()]

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=10.0)
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def _dedup_key(self, payload: dict[str, Any]) -> str:
        """Stable position-epoch key (never uses the per-cycle timestamp)."""
        return TelegramDedupStore.position_key(payload)

    def _already_sent(self, key: str) -> bool:
        if key in self._sent_keys:
            return True
        return self.get_dedup_store().was_sent(key)

    def _mark_sent(self, key: str) -> None:
        self._sent_keys[key] = True
        while len(self._sent_keys) > self._max_dedup_keys:
            self._sent_keys.popitem(last=False)
        self.get_dedup_store().mark_sent(key)

    async def send_html_messages(self, messages: list[str]) -> bool:
        """Send one or more HTML messages to all configured Telegram chat IDs (non-throwing)."""
        token = str(self.settings.telegram_bot_token or "").strip()
        chat_ids = self._chat_ids()
        if not token or not chat_ids:
            logger.debug("Telegram token or chat_id not configured; skipping Telegram send")
            return False

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        all_ok = True
        try:
            client = await self._get_client()
            for chat_id in chat_ids:
                for text in messages:
                    resp = await client.post(
                        url,
                        json={
                            "chat_id": chat_id,
                            "text": text,
                            "parse_mode": "HTML",
                            "disable_web_page_preview": True,
                        },
                    )
                    if resp.status_code != 200:
                        all_ok = False
                        logger.warning(f"Telegram HTTP {resp.status_code} for chat {chat_id}: {resp.text[:200]}")
        except Exception as e:
            logger.warning(f"Telegram dispatch failed (non-blocking): {e}")
            return False
        return all_ok

    async def send_position_opened(self, payload: dict[str, Any]) -> bool:
        """Send an ultra-compact single-line trade alert to Telegram.

        Format: ``{BROKER} | {TICKER} | {SIDE} | TP: {TP} | SL: {SL}``
        No JSON, metadata, thread IDs, order IDs, or AI reasoning is forwarded.
        Deduplicates by order_id / position key and never raises.
        """
        try:
            key = self._dedup_key(payload)
            if self._already_sent(key):
                logger.info(f"Skipping duplicate POSITION_OPENED Telegram alert for {key}")
                return False

            exchange = str(payload.get("exchange") or payload.get("broker") or "").upper()
            raw_symbol = str(
                payload.get("symbol")
                or payload.get("perp_ticker")
                or payload.get("ccxt_symbol")
                or ""
            )
            ticker = raw_symbol.replace("/USDT:USDT", "USDT").replace("/", "").upper()
            side = str(payload.get("side", "")).upper()
            if side in ("BUY", "LONG"):
                side = "LONG"
            elif side in ("SELL", "SHORT"):
                side = "SHORT"

            tp = payload.get("tp1") or payload.get("take_profit")
            sl = payload.get("stop_loss")

            def _fmt(value: Any) -> str:
                try:
                    return f"{float(value):.8g}"
                except (TypeError, ValueError):
                    return str(value)

            compact = (
                f"{exchange} | {ticker} | {side} | "
                f"TP: {_fmt(tp)} | SL: {_fmt(sl)}"
            )
            sent = await self.send_html_messages([html.escape(compact)])
            if sent:
                self._mark_sent(key)
            return sent
        except Exception as e:
            logger.warning(f"send_position_opened failed (non-blocking): {e}")
            return False


_telegram_service: TelegramService | None = None


async def get_telegram_service() -> TelegramService:
    global _telegram_service
    if _telegram_service is None:
        _telegram_service = TelegramService()
    return _telegram_service


async def close_telegram_service() -> None:
    global _telegram_service
    if _telegram_service is not None:
        await _telegram_service.close()
        _telegram_service = None
