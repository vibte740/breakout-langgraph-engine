"""Async Telegram dispatcher for trade alerts and complete POSITION_OPENED JSON payloads."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timezone
import html
import logging
import os
import sqlite3
from typing import Any
import urllib.parse

import httpx

from config.settings import get_settings
from models.state import serialize_position_json
from services.telegram_dedup_store import TelegramDedupStore, resolve_dedup_db

logger = logging.getLogger(__name__)

TELEGRAM_MAX_LEN = 4096
JSON_CHUNK_BODY_MAX = 3600
AUDIT_SERVICE_NAME = "breakout_langgraph_engine"


def _fmt_price(value: Any) -> str:
    """Compact exchange-price formatting used by guardian alerts."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == 0:
        return "0.0"
    if number.is_integer():
        return f"{number:.1f}"
    return f"{number:.8g}"


def _fmt_roi(value: Any) -> str:
    try:
        return f"{float(value):+.1f}% ROI"
    except (TypeError, ValueError):
        return "n/a ROI"


def format_guardian_action_message(
    *,
    broker: str,
    symbol: str,
    side: str,
    unrealized_roi: float,
    entry_price: float,
    mark_price: float,
    action: str,
    old_sl_price: float | None,
    old_sl_roi: float | None,
    new_sl_price: float | None,
    new_sl_roi: float | None,
    reasoning: str,
    confidence: float,
    timestamp_utc: str | None = None,
) -> str:
    """Render the mandatory structured LIVE-position action alert.

    The returned string is Telegram HTML (``parse_mode=HTML``), with every
    dynamic value escaped so a broker/LLM string can never break formatting.
    """
    esc = html.escape
    broker_txt = esc(str(broker or "").upper())
    symbol_txt = esc(str(symbol or "").upper())
    side_txt = esc(str(side or "").upper())
    action_txt = esc(str(action or "").upper())
    reason_txt = esc(str(reasoning or "n/a"))
    ts = str(timestamp_utc or datetime.now(timezone.utc).isoformat())
    try:
        conf = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        conf = 0.0

    if str(action or "").upper() in {"EXIT_ON_BOUNCE", "REGIME_FLIP_HARD_EXIT", "PROFIT_TAKE_NO_TP_FALLBACK"}:
        new_sl_txt = "CLOSED (reduce-only)"
        new_roi_txt = "n/a"
    else:
        new_sl_txt = _fmt_price(new_sl_price) if new_sl_price else "n/a"
        new_roi_txt = _fmt_roi(new_sl_roi) if new_sl_roi is not None else "n/a"
    old_sl_txt = _fmt_price(old_sl_price) if old_sl_price else "none"
    old_roi_txt = _fmt_roi(old_sl_roi) if old_sl_roi is not None else "n/a"

    return (
        "🛡️ LangGraph Live Position Guardian | Action Executed\n"
        f"• Broker & Pair: {broker_txt} (LIVE) | {symbol_txt} ({side_txt})\n"
        f"• Current ROI: {float(unrealized_roi):+.2f}% | "
        f"Entry: {esc(_fmt_price(entry_price))} | Mark: {esc(_fmt_price(mark_price))}\n"
        f"• Action Taken: {action_txt}\n"
        f"• Stop-Loss Update: {esc(old_sl_txt)} ({esc(old_roi_txt)}) "
        f"➡️ {esc(new_sl_txt)} ({esc(new_roi_txt)})\n"
        f"• LangGraph AI Reason: {reason_txt} (Conf: {conf:.2f})\n"
        f"• Timestamp (UTC): {esc(ts)}"
    )


def _write_telegram_audit_row(
    db_path: str,
    *,
    service: str,
    origin: str,
    symbol: str | None,
    side: str | None,
    order_id: str | None,
    message_preview: str,
    status_code: int | None,
    sent_at: str,
) -> None:
    """Direct SQLite fallback used when ``TELEGRAM_AUDIT_DB`` is configured."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telegram_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                service TEXT NOT NULL DEFAULT '',
                origin TEXT NOT NULL DEFAULT 'tv',
                symbol TEXT,
                side TEXT,
                order_id TEXT,
                message_preview TEXT,
                status_code INTEGER,
                sent_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_telegram_logs_sent_at "
            "ON telegram_logs (sent_at DESC, id DESC)"
        )
        conn.execute(
            """
            INSERT INTO telegram_logs
            (service, origin, symbol, side, order_id, message_preview, status_code, sent_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                service,
                origin,
                symbol,
                side,
                order_id,
                message_preview[:300],
                status_code,
                sent_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()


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

    def _audit_url(self) -> str:
        """Resolve the panel audit endpoint from settings or the webhook host."""
        configured = str(getattr(self.settings, "telegram_audit_url", "") or "").strip()
        if configured:
            return configured
        webhook_url = str(getattr(self.settings, "webhook_url", "") or "").strip()
        if not webhook_url:
            return ""
        try:
            parts = urllib.parse.urlsplit(webhook_url)
            if not parts.scheme or not parts.netloc:
                return ""
            return urllib.parse.urlunsplit(
                (parts.scheme, parts.netloc, "/internal/telegram-audit", "", "")
            )
        except Exception:
            return ""

    async def _record_telegram_audit(
        self,
        *,
        text: str,
        status_code: int | None,
        symbol: str | None = None,
        side: str | None = None,
        order_id: str | None = None,
    ) -> None:
        """Best-effort audit of an outbound Telegram call; never raises."""
        payload = {
            "service": AUDIT_SERVICE_NAME,
            "origin": "lg",
            "symbol": symbol,
            "side": side,
            "order_id": order_id,
            "message_preview": str(text or "")[:300],
            "status_code": status_code,
            "sent_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            db_path = str(getattr(self.settings, "telegram_audit_db", "") or "").strip()
            if db_path:
                await asyncio.to_thread(
                    _write_telegram_audit_row,
                    db_path,
                    service=payload["service"],
                    origin=payload["origin"],
                    symbol=symbol,
                    side=side,
                    order_id=order_id,
                    message_preview=payload["message_preview"],
                    status_code=status_code,
                    sent_at=payload["sent_at"],
                )
                return
            audit_url = self._audit_url()
            if not audit_url:
                return
            secret = str(getattr(self.settings, "webhook_secret", "") or "").strip()
            timeout = float(getattr(self.settings, "telegram_audit_timeout", 2.0) or 2.0)
            client = await self._get_client()
            await client.post(
                audit_url,
                json={**payload, "secret": secret},
                timeout=timeout,
            )
        except Exception as e:  # pragma: no cover - defensive only
            logger.debug(f"Telegram audit write failed (non-blocking): {e}")

    async def send_html_messages(
        self,
        messages: list[str],
        *,
        symbol: str | None = None,
        side: str | None = None,
        order_id: str | None = None,
    ) -> bool:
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
                    status_code: int | None = None
                    try:
                        resp = await client.post(
                            url,
                            json={
                                "chat_id": chat_id,
                                "text": text,
                                "parse_mode": "HTML",
                                "disable_web_page_preview": True,
                            },
                        )
                        status_code = resp.status_code
                        if resp.status_code != 200:
                            all_ok = False
                            logger.warning(f"Telegram HTTP {resp.status_code} for chat {chat_id}: {resp.text[:200]}")
                    except Exception as send_err:
                        all_ok = False
                        logger.warning(f"Telegram dispatch failed for chat {chat_id} (non-blocking): {send_err}")
                    await self._record_telegram_audit(
                        text=text,
                        status_code=status_code,
                        symbol=symbol,
                        side=side,
                        order_id=order_id,
                    )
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
                f"[LG] {exchange} | {ticker} | {side} | "
                f"TP: {_fmt(tp)} | SL: {_fmt(sl)}"
            )
            sent = await self.send_html_messages(
                [html.escape(compact)],
                symbol=ticker,
                side=side,
                order_id=str(payload.get("order_id") or key),
            )
            if sent:
                self._mark_sent(key)
            return sent
        except Exception as e:
            logger.warning(f"send_position_opened failed (non-blocking): {e}")
            return False

    async def send_guardian_action(
        self,
        *,
        broker: str,
        symbol: str,
        side: str,
        unrealized_roi: float,
        entry_price: float,
        mark_price: float,
        action: str,
        old_sl_price: float | None,
        old_sl_roi: float | None,
        new_sl_price: float | None,
        new_sl_roi: float | None,
        reasoning: str,
        confidence: float,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Send + audit every LangGraph guardian action on a LIVE position.

        Unlike ``send_position_opened`` this is **not deduplicated per position
        epoch**: every executed SL update / exit must produce an operator
        message.  ``send_html_messages`` writes the row to the shared
        ``telegram_logs`` audit table (direct SQLite or
        ``/internal/telegram-audit``).
        """
        try:
            text = format_guardian_action_message(
                broker=broker,
                symbol=symbol,
                side=side,
                unrealized_roi=unrealized_roi,
                entry_price=entry_price,
                mark_price=mark_price,
                action=action,
                old_sl_price=old_sl_price,
                old_sl_roi=old_sl_roi,
                new_sl_price=new_sl_price,
                new_sl_roi=new_sl_roi,
                reasoning=reasoning,
                confidence=confidence,
                timestamp_utc=timestamp_utc,
            )
            return await self.send_html_messages(
                [text],
                symbol=str(symbol or "").upper() or None,
                side=str(side or "").upper() or None,
                order_id=f"guardian:{str(broker or '').lower()}:{str(symbol or '').upper()}:{str(side or '').upper()}",
            )
        except Exception as e:
            logger.warning(f"send_guardian_action failed (non-blocking): {e}")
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
