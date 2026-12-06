"""Async Telegram dispatcher for trade alerts and complete POSITION_OPENED JSON payloads."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
import logging
import os
import sqlite3
import time
from typing import Any
import urllib.parse

from services.system_change_alerts import (
    format_param_diff_lines,
    normalize_param_diff,
)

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


def format_intelligence_core_verdict_message(
    *,
    broker: str,
    symbol: str,
    market_report: dict[str, Any],
    strategy_report: dict[str, Any],
    backtest_report: dict[str, Any],
    risk_report: dict[str, Any],
    core_decision: dict[str, Any],
    timestamp_utc: str | None = None,
) -> str:
    """Render a concise HTML Telegram summary of all 4 sub-agents + Trading Intelligence Core."""
    esc = html.escape
    ts = str(timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    final_dec = str(core_decision.get("final_decision") or "SKIP").upper()
    icon = "🟢" if final_dec == "EXECUTE_LONG" else ("🔴" if final_dec == "EXECUTE_SHORT" else "⚪")
    wr = float(backtest_report.get("historical_win_rate") or 0.0) * 100.0
    exp = float(backtest_report.get("expectancy_score") or 0.0)
    sl_pct = float(core_decision.get("sl_roi") or 0.0) * 100.0
    tp1_pct = float(core_decision.get("tp1_roi") or 0.0) * 100.0
    margin = float(core_decision.get("margin_usdt") or 0.0)
    lev = int(core_decision.get("leverage") or 5)
    conf = float(core_decision.get("confidence") or 0.0)

    return (
        f"{icon} <b>Trading Intelligence Core</b> | {esc(str(broker or '').upper())} | {esc(str(symbol or '').upper())}\n"
        f"• <b>Final:</b> {esc(final_dec)} ({esc(str(core_decision.get('strategy_mode') or 'TREND_FOLLOW'))}) | "
        f"Margin: ${margin:.2f} @ {lev}x | SL: {sl_pct:.1f}% / TP1: {tp1_pct:.1f}% | Conf: {conf:.2f}\n"
        f"• <b>Market Agent:</b> {esc(str(market_report.get('regime') or '?'))} "
        f"({esc(str(market_report.get('directional_bias') or '?'))}, liq={esc(str(market_report.get('liquidity_quality') or '?'))})\n"
        f"• <b>Strategy Agent:</b> {esc(str(strategy_report.get('recommended_setup') or '?'))} "
        f"via {esc(str(strategy_report.get('entry_trigger_type') or '?'))}\n"
        f"• <b>Backtest/RAG:</b> WR {wr:.0f}% | Exp {exp:+.3f} | "
        f"W/L {int(backtest_report.get('similar_wins') or 0)}/{int(backtest_report.get('similar_losses') or 0)}\n"
        f"• <b>Risk Auditor:</b> {esc(str(risk_report.get('clearance') or '?'))} "
        f"(${float(risk_report.get('approved_margin_usdt') or 0.0):.2f})\n"
        f"• <b>Core Reason:</b> {esc(str(core_decision.get('core_reasoning') or 'n/a')[:220])}\n"
        f"• <i>{esc(ts)}</i>"
    )


def format_trade_closed_hint_message(
    *,
    broker: str,
    symbol: str,
    side: str,
    exit_reason: str,
    net_pnl: float,
    roi_pct: float,
    qdrant_ingested: bool = True,
    learned_rules: int = 0,
    policy_updated: bool = False,
    timestamp_utc: str | None = None,
) -> str:
    """Render a concise Telegram hint when a LIVE position closes + Qdrant/policy updates."""
    esc = html.escape
    ts = str(timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    icon = "✅" if float(net_pnl) >= 0 else "🛑"
    return (
        f"{icon} <b>Position Closed &amp; Qdrant Updated</b>\n"
        f"• <b>Pair:</b> {esc(str(broker or '').upper())} | {esc(str(symbol or '').upper())} ({esc(str(side or '').upper())})\n"
        f"• <b>Exit:</b> {esc(str(exit_reason or 'CLOSE').upper())} | "
        f"Net PnL: {float(net_pnl):+.4f} USDT ({float(roi_pct):+.2f}% ROI)\n"
        f"• <b>Memory &amp; Learning:</b> Qdrant={'synced' if qdrant_ingested else 'skipped'} | "
        f"New Lessons={int(learned_rules)} | Policy Updated={'YES' if policy_updated else 'NO'}\n"
        f"• <i>{esc(ts)}</i>"
    )


def format_strategy_switch_hint_message(
    *,
    trigger: str,
    strategy_mode: str,
    allowed_sides: list[str],
    reason: str,
    timestamp_utc: str | None = None,
) -> str:
    """Render a concise Telegram hint when Self-Improvement / Supervisor updates strategy policy."""
    esc = html.escape
    ts = str(timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    sides_txt = ", ".join(str(s).upper() for s in (allowed_sides or [])) or "NONE"
    return (
        f"🧠 <b>Strategy / Policy Updated</b>\n"
        f"• <b>Trigger:</b> {esc(str(trigger or 'self_improvement'))}\n"
        f"• <b>Mode:</b> {esc(str(strategy_mode or 'ACTIVE'))} | <b>Allowed Sides:</b> {esc(sides_txt)}\n"
        f"• <b>Summary:</b> {esc(str(reason or 'policy hot-reloaded')[:240])}\n"
        f"• <i>{esc(ts)}</i>"
    )


def _timestamps(ts: str | None = None) -> tuple[str, str]:
    """Return ``(UTC, UTC+3)`` strings for an ISO input or now."""
    dt: datetime
    if ts:
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except ValueError:
            dt = datetime.now(timezone.utc)
    else:
        dt = datetime.now(timezone.utc)
    utc = dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    utc3 = dt.astimezone(timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M:%S UTC+3")
    return utc, utc3


def format_system_change_alert_message(
    *,
    event_type: str,
    trigger_source: str,
    old_strategy: str | None = None,
    new_strategy: str | None = None,
    status: str | None = None,
    impact_summary: str = "",
    param_diff: dict[str, Any] | None = None,
    reason: str = "",
    metadata: dict[str, Any] | None = None,
    timestamp_utc: str | None = None,
) -> str:
    """Render the mandatory, fully transparent system/strategy change alert."""
    esc = html.escape
    utc_txt, utc3_txt = _timestamps(timestamp_utc)
    old_txt = str(old_strategy or "n/a").strip() or "n/a"
    new_txt = str(new_strategy or "n/a").strip() or "n/a"
    if old_txt != new_txt:
        strategy_txt = f"{esc(old_txt)} ➡️ {esc(new_txt)}"
    elif new_txt.lower() not in {"n/a", "none", ""}:
        strategy_txt = f"{esc(new_txt)} <i>(unchanged strategy; policy mutated in place)</i>"
    else:
        strategy_txt = "n/a"
    status_txt = esc(str(status or "ACTIVE"))[:80]
    impact_txt = esc(str(impact_summary or "Live execution parameters were updated.").strip())[:700]
    reason_txt = esc(str(reason or "No diagnosis supplied.").strip())[:1200]
    diff_lines = [
        esc(line) for line in format_param_diff_lines(param_diff, max_items=24)
    ]

    lines = [
        "🚨 <b>SYSTEM &amp; STRATEGY CHANGE ALERT</b>",
        f"• <b>Event:</b> {esc(str(event_type or 'SYSTEM_CHANGE'))[:160]}",
        f"• <b>Trigger / Source:</b> {esc(str(trigger_source or 'SYSTEM'))[:240]}",
        f"• <b>Strategy Change:</b> {strategy_txt} (Status: <b>{status_txt}</b>)",
        f"• <b>Execution Impact:</b> {impact_txt}",
        "• <b>Key Parameter Diff (Before ➡️ After):</b>",
        *diff_lines,
        f"• <b>AI / System Diagnosis (Why):</b> {reason_txt}",
    ]
    if metadata:
        try:
            meta_txt = json.dumps(dict(metadata), sort_keys=True, default=str)
            if len(meta_txt) > 600:
                meta_txt = meta_txt[:580] + "…"
            lines.append(f"• <b>Context:</b> <code>{esc(meta_txt)}</code>")
        except (TypeError, ValueError):
            pass
    lines.append(f"• <b>Timestamp (UTC / UTC+3):</b> {esc(utc_txt)} | {esc(utc3_txt)}")
    return "\n".join(lines)


def chunk_system_change_message(text: str, max_chars: int = 3800) -> list[str]:
    """Split an HTML alert into Telegram-safe chunks at line boundaries."""
    limit = max(500, min(int(max_chars or 3800), TELEGRAM_MAX_LEN - 100))
    if len(text) <= limit:
        return [text]

    budget = max(300, limit - 140)
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for raw_line in text.splitlines():
        line = raw_line
        if len(line) > budget:
            line = line[: budget - 1] + "…"
        added = len(line) + (1 if buf else 0)
        if buf and size + added > budget:
            chunks.append("\n".join(buf))
            buf, size = [], 0
            added = len(line)
        buf.append(line)
        size += added
    if buf:
        chunks.append("\n".join(buf))

    total = len(chunks)
    if total <= 1:
        return chunks or [text[:limit]]
    out: list[str] = []
    for idx, body in enumerate(chunks, start=1):
        if idx == 1:
            out.append(body)
        else:
            out.append(
                f"<i>↪️ System change alert (continued {idx}/{total})</i>\n{body}"
            )
    return out


def format_status_heartbeat_message(
    *,
    engine_status: str,
    active_sessions: list[str],
    monitored_coins: int,
    open_positions_count: int,
    positions_by_broker: dict[str, int],
    unrealized_pnl_usdt: float,
    llm_calls_today: int = 0,
    llm_max_calls: int = 30,
    llm_cost_usd: float = 0.0,
    llm_max_cost_usd: float = 0.25,
    timestamp_utc: str | None = None,
) -> str:
    """Render the periodic non-blocking Telegram status heartbeat."""
    esc = html.escape
    ts = str(timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    sessions_txt = ", ".join(active_sessions) if active_sessions else "OFF_PEAK"
    broker_txt = ", ".join(
        f"{str(k).upper()}:{int(v)}" for k, v in sorted((positions_by_broker or {}).items())
    ) or "NONE"
    return (
        f"💓 <b>Trading Engine Heartbeat</b> | {esc(str(engine_status or 'ALIVE').upper())}\n"
        f"• <b>Sessions (UTC):</b> {esc(sessions_txt)} | <b>Monitored Coins:</b> {int(monitored_coins)}\n"
        f"• <b>Open LIVE Positions:</b> {int(open_positions_count)} ({esc(broker_txt)})\n"
        f"• <b>Unrealized PnL:</b> {float(unrealized_pnl_usdt):+.2f} USDT\n"
        f"• <b>Daily LLM Budget:</b> {int(llm_calls_today)}/{int(llm_max_calls)} calls "
        f"(${float(llm_cost_usd):.3f}/${float(llm_max_cost_usd):.2f})\n"
        f"• <i>{esc(ts)}</i>"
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
        self._system_change_sent: OrderedDict[str, float] = OrderedDict()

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


    async def send_intelligence_core_verdict(
        self,
        *,
        broker: str,
        symbol: str,
        market_report: dict[str, Any],
        strategy_report: dict[str, Any],
        backtest_report: dict[str, Any],
        risk_report: dict[str, Any],
        core_decision: dict[str, Any],
        timestamp_utc: str | None = None,
    ) -> bool:
        """Send + audit a concise 5-agent Trading Intelligence Core verdict hint."""
        try:
            text = format_intelligence_core_verdict_message(
                broker=broker,
                symbol=symbol,
                market_report=market_report,
                strategy_report=strategy_report,
                backtest_report=backtest_report,
                risk_report=risk_report,
                core_decision=core_decision,
                timestamp_utc=timestamp_utc,
            )
            final_dec = str(core_decision.get("final_decision") or "SKIP").upper()
            side = "LONG" if "LONG" in final_dec else ("SHORT" if "SHORT" in final_dec else "SKIP")
            return await self.send_html_messages(
                [text],
                symbol=str(symbol or "").upper() or None,
                side=side,
                order_id=f"intel_core:{str(broker or '').lower()}:{str(symbol or '').upper()}:{final_dec}",
            )
        except Exception as e:
            logger.warning(f"send_intelligence_core_verdict failed (non-blocking): {e}")
            return False

    async def send_trade_closed_hint(
        self,
        *,
        broker: str,
        symbol: str,
        side: str,
        exit_reason: str,
        net_pnl: float,
        roi_pct: float,
        qdrant_ingested: bool = True,
        learned_rules: int = 0,
        policy_updated: bool = False,
        dedup_id: str | None = None,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Send + audit a concise Telegram hint on position close + Qdrant learning."""
        try:
            key = f"closed:{dedup_id or f'{broker}:{symbol}:{side}:{exit_reason}:{net_pnl:.4f}'}"
            if self._already_sent(key):
                return False
            text = format_trade_closed_hint_message(
                broker=broker,
                symbol=symbol,
                side=side,
                exit_reason=exit_reason,
                net_pnl=net_pnl,
                roi_pct=roi_pct,
                qdrant_ingested=qdrant_ingested,
                learned_rules=learned_rules,
                policy_updated=policy_updated,
                timestamp_utc=timestamp_utc,
            )
            sent = await self.send_html_messages(
                [text],
                symbol=str(symbol or "").upper() or None,
                side=str(side or "").upper() or None,
                order_id=key,
            )
            if sent:
                self._mark_sent(key)
            return sent
        except Exception as e:
            logger.warning(f"send_trade_closed_hint failed (non-blocking): {e}")
            return False

    async def send_strategy_switch_hint(
        self,
        *,
        trigger: str,
        strategy_mode: str,
        allowed_sides: list[str],
        reason: str,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Send + audit a concise Telegram hint on strategy/policy change."""
        try:
            text = format_strategy_switch_hint_message(
                trigger=trigger,
                strategy_mode=strategy_mode,
                allowed_sides=allowed_sides,
                reason=reason,
                timestamp_utc=timestamp_utc,
            )
            return await self.send_html_messages(
                [text],
                symbol="POLICY",
                side="UPDATE",
                order_id=f"policy_switch:{str(trigger or 'self_improve')}:{str(strategy_mode or 'ACTIVE')}",
            )
        except Exception as e:
            logger.warning(f"send_strategy_switch_hint failed (non-blocking): {e}")
            return False

    async def send_system_change_alert(
        self,
        *,
        event_type: str,
        trigger_source: str,
        old_strategy: str | None = None,
        new_strategy: str | None = None,
        status: str | None = None,
        impact_summary: str = "",
        param_diff: dict[str, Any] | None = None,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
        dedup_seconds: float | None = None,
        force: bool = False,
        symbol: str = "SYSTEM",
        side: str = "UPDATE",
        order_id: str | None = None,
    ) -> bool:
        """Send + audit the mandatory SYSTEM & STRATEGY CHANGE ALERT.

        * HTML escaping for every dynamic value.
        * Automatic chunking when the rendered alert exceeds the configured
          limit (default 3800 chars, below Telegram's 4096 hard cap).
        * Short-window deduplication of identical payloads so a retry loop or
          double callback cannot spam the operator.
        * ``telegram_logs`` audit row via :meth:`send_html_messages`.
        """
        try:
            from services.system_change_alerts import is_system_change_alerts_enabled

            if not is_system_change_alerts_enabled(self.settings):
                logger.debug("System strategy change Telegram alert disabled (%s)", event_type)
                return False
            normalized_diff = normalize_param_diff(param_diff)
            canonical = {
                "event": str(event_type or ""),
                "trigger": str(trigger_source or ""),
                "old": str(old_strategy or ""),
                "new": str(new_strategy or ""),
                "status": str(status or ""),
                "impact": str(impact_summary or ""),
                "diff": normalized_diff,
                "reason": str(reason or ""),
            }
            key = hashlib.sha1(
                json.dumps(canonical, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

            ttl = (
                float(dedup_seconds)
                if dedup_seconds is not None
                else float(
                    getattr(self.settings, "telegram_system_change_dedup_seconds", 180.0)
                    or 180.0
                )
            )
            ttl = max(0.0, ttl)
            now_mono = time.monotonic()
            for old_key, sent_at in list(self._system_change_sent.items()):
                if now_mono - sent_at > ttl:
                    self._system_change_sent.pop(old_key, None)
            last = self._system_change_sent.get(key)
            if not force and last is not None and (now_mono - last) < ttl:
                logger.debug("Skipping duplicate system change alert (%s)", event_type)
                return False

            text = format_system_change_alert_message(
                event_type=event_type,
                trigger_source=trigger_source,
                old_strategy=old_strategy,
                new_strategy=new_strategy,
                status=status,
                impact_summary=impact_summary,
                param_diff=normalized_diff,
                reason=reason,
                metadata=metadata,
                timestamp_utc=timestamp_utc,
            )
            max_chars = int(
                getattr(self.settings, "telegram_system_change_max_chars", 3800) or 3800
            )
            messages = chunk_system_change_message(text, max_chars)
            sent = await self.send_html_messages(
                messages,
                symbol=str(symbol or "SYSTEM").upper(),
                side=str(side or "UPDATE").upper(),
                order_id=(
                    order_id
                    or f"system_change:{str(event_type or 'event')[:40]}:{key[:12]}"
                )[:120],
            )
            if sent:
                self._system_change_sent[key] = now_mono
                while len(self._system_change_sent) > self._max_dedup_keys:
                    self._system_change_sent.popitem(last=False)
            return bool(sent)
        except Exception as e:
            logger.warning(f"send_system_change_alert failed (non-blocking): {e}")
            return False

    async def send_status_heartbeat(
        self,
        *,
        engine_status: str,
        active_sessions: list[str],
        monitored_coins: int,
        open_positions_count: int,
        positions_by_broker: dict[str, int],
        unrealized_pnl_usdt: float,
        llm_calls_today: int = 0,
        llm_max_calls: int = 30,
        llm_cost_usd: float = 0.0,
        llm_max_cost_usd: float = 0.25,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Send + audit a periodic Telegram status heartbeat."""
        try:
            text = format_status_heartbeat_message(
                engine_status=engine_status,
                active_sessions=active_sessions,
                monitored_coins=monitored_coins,
                open_positions_count=open_positions_count,
                positions_by_broker=positions_by_broker,
                unrealized_pnl_usdt=unrealized_pnl_usdt,
                llm_calls_today=llm_calls_today,
                llm_max_calls=llm_max_calls,
                llm_cost_usd=llm_cost_usd,
                llm_max_cost_usd=llm_max_cost_usd,
                timestamp_utc=timestamp_utc,
            )
            return await self.send_html_messages(
                [text],
                symbol="HEARTBEAT",
                side="STATUS",
                order_id=f"heartbeat:{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}",
            )
        except Exception as e:
            logger.warning(f"send_status_heartbeat failed (non-blocking): {e}")
            return False

    async def send_learned_lesson(
        self,
        *,
        source: str,
        narrative: str,
        symbol: str = "",
        side: str = "",
        net_pnl: float | None = None,
        stats_summary: str = "",
        rule_applied: str = "",
        dedup_id: str | None = None,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Send + audit a Telegram alert whenever a new lesson is learned from trades."""
        try:
            key = f"lesson:{dedup_id or f'{source}:{symbol}:{side}:{narrative[:80]}'}"
            if self._already_sent(key):
                return False
            text = format_learned_lesson_message(
                source=source,
                narrative=narrative,
                symbol=symbol,
                side=side,
                net_pnl=net_pnl,
                stats_summary=stats_summary,
                rule_applied=rule_applied,
                timestamp_utc=timestamp_utc,
            )
            sent = await self.send_html_messages(
                [text],
                symbol=str(symbol or "LESSON").upper(),
                side=str(side or "LEARNED").upper(),
                order_id=key[:120],
            )
            if sent:
                self._mark_sent(key)
            return sent
        except Exception as e:
            logger.warning(f"send_learned_lesson failed (non-blocking): {e}")
            return False

    async def send_learned_lessons_digest(
        self,
        *,
        lessons: list[dict[str, Any]],
        trigger: str = "scheduled",
        scanned_trades: int = 0,
        dedup_id: str | None = None,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Send a grouped Telegram digest when >3 new lessons are learned in one scan."""
        if not lessons:
            return False
        try:
            key = f"lesson_digest:{dedup_id or datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
            if self._already_sent(key):
                return False
            text = format_learned_lessons_digest(
                lessons=lessons,
                trigger=trigger,
                scanned_trades=scanned_trades,
                timestamp_utc=timestamp_utc,
            )
            sent = await self.send_html_messages(
                [text],
                symbol="LESSONS",
                side="DIGEST",
                order_id=key[:120],
            )
            if sent:
                self._mark_sent(key)
            return sent
        except Exception as e:
            logger.warning(f"send_learned_lessons_digest failed (non-blocking): {e}")
            return False


def format_learned_lesson_message(
    *,
    source: str,
    narrative: str,
    symbol: str = "",
    side: str = "",
    net_pnl: float | None = None,
    stats_summary: str = "",
    rule_applied: str = "",
    timestamp_utc: str | None = None,
) -> str:
    """Format a single newly learned trade lesson as Telegram HTML."""
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    src_label = html.escape(str(source or "Older Trades Audit"))
    lines = [f"📚 <b>New Lesson Learned — {src_label}</b>"]
    if symbol:
        sym_str = html.escape(str(symbol).upper())
        side_str = f" ({html.escape(str(side).upper())})" if side else ""
        lines.append(f"• <b>Asset:</b> <code>{sym_str}</code>{side_str}")
    if net_pnl is not None:
        lines.append(f"• <b>Net PnL:</b> <code>{float(net_pnl):+.2f} USDT</code>")
    if stats_summary:
        lines.append(f"• <b>Evidence:</b> {html.escape(str(stats_summary))}")
    lines.append(f"• <b>Lesson:</b> {html.escape(str(narrative or '').strip()[:500])}")
    if rule_applied:
        lines.append(f"• <b>Guard / Rule:</b> <code>{html.escape(str(rule_applied)[:220])}</code>")
    lines.append(f"• <b>Time:</b> {html.escape(ts)}")
    return "\n".join(lines)


def format_learned_lessons_digest(
    *,
    lessons: list[dict[str, Any]],
    trigger: str = "scheduled",
    scanned_trades: int = 0,
    timestamp_utc: str | None = None,
) -> str:
    """Format multiple newly learned lessons into a single concise Telegram HTML digest."""
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    header = (
        f"📚 <b>New Lessons Learned ({len(lessons)}) — {html.escape(str(trigger))}</b>\n"
        f"<i>Scanned {int(scanned_trades)} older closed trades • {html.escape(ts)}</i>"
    )
    items: list[str] = [header]
    for idx, lesson in enumerate(lessons[:10], start=1):
        sym = str(lesson.get("symbol") or "").upper()
        side = str(lesson.get("side") or "").upper()
        prefix = f"<code>{html.escape(sym)}</code> {html.escape(side)} — " if sym else ""
        text = html.escape(str(lesson.get("narrative") or lesson.get("reason") or "").strip()[:220])
        rule = str(lesson.get("rule_applied") or "").strip()
        line = f"\n<b>{idx}.</b> {prefix}{text}"
        if rule:
            line += f"\n    ↳ Guard: <code>{html.escape(rule[:120])}</code>"
        items.append(line)
    if len(lessons) > 10:
        items.append(f"\n<i>…and {len(lessons) - 10} more new lessons recorded in memory.</i>")
    return "\n".join(items)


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
