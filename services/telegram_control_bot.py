"""Telegram operator control bot (``/stop``, ``/resume``, ``/status``, ``/help``).

Runs inside the LangGraph engine process and long-polls the Telegram Bot API.
``/stop`` does two things atomically:

1. Persists a global halt flag so every entry loop stops immediately.
2. Flattens all LIVE and DEMO positions on the receiver (market close).

``/resume`` clears the receiver-side hard gate and the local halt flag so the
engine starts scanning again.  Only chat IDs configured in ``TELEGRAM_CHAT_ID``
(or ``TELEGRAM_CONTROL_CHAT_IDS``) are allowed to issue commands.
"""
from __future__ import annotations

import asyncio
import html
import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx

from config.settings import get_settings
from services.trading_control import get_trading_control

logger = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"
POLL_TIMEOUT_SECONDS = 25
BOT_COMMANDS = {"/stop", "/halt", "/panic", "/resume", "/run", "/status", "/lessons", "/help", "/start"}


def _resolve_offset_path() -> Path:
    env = str(os.getenv("TELEGRAM_CONTROL_OFFSET_FILE") or "").strip()
    if env:
        return Path(env)
    return Path(os.getenv("DATA_DIR", "data")) / "telegram_control_offset.json"


def _allowed_chat_ids(settings: Any) -> set[str]:
    raw = ",".join(
        part
        for part in (
            str(getattr(settings, "telegram_chat_id", "") or ""),
            str(os.getenv("TELEGRAM_CONTROL_CHAT_IDS", "") or ""),
        )
        if part.strip()
    )
    return {item.strip() for item in raw.split(",") if item.strip()}


def _command_of(text: str) -> str:
    token = str(text or "").strip().split()[0].lower() if str(text or "").strip() else ""
    if "@" in token:
        token = token.split("@", 1)[0]
    return token


def _fmt_usd(value: Any) -> str:
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "n/a"


class TelegramControlBot:
    def __init__(self, settings: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self.token = str(getattr(self.settings, "telegram_bot_token", "") or "").strip()
        self.allowed_chats = _allowed_chat_ids(self.settings)
        self.control = get_trading_control()
        self.offset_path = _resolve_offset_path()
        self.offset = self._load_offset()
        self._task: asyncio.Task[Any] | None = None
        self._stop = asyncio.Event()
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        flag = str(os.getenv("TELEGRAM_CONTROL_BOT_ENABLED", "false")).strip().lower()
        if flag not in {"1", "true", "yes", "on"}:
            return False
        return bool(self.token and self.allowed_chats)

    async def start(self) -> None:
        if not self.enabled:
            logger.warning(
                "TELEGRAM_CONTROL_DISABLED | enabled=%s token=%s allowed_chats=%d "
                "(use the server-commander /stop and /resume commands, or set "
                "TELEGRAM_CONTROL_BOT_ENABLED=true with a dedicated bot token)",
                os.getenv("TELEGRAM_CONTROL_BOT_ENABLED", "false"),
                "set" if self.token else "missing",
                len(self.allowed_chats),
            )
            return
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="telegram-control-bot")
        logger.info(
            "TELEGRAM_CONTROL_STARTED | allowed_chats=%s | halted=%s",
            ",".join(sorted(self.allowed_chats)),
            self.control.is_halted(),
        )

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    # ------------------------------------------------------------------
    # Telegram transport
    # ------------------------------------------------------------------
    def _load_offset(self) -> int:
        try:
            data = json.loads(self.offset_path.read_text(encoding="utf-8"))
            return int(data.get("offset") or 0)
        except Exception:
            return 0

    def _save_offset(self, offset: int) -> None:
        try:
            self.offset_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.offset_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"offset": int(offset)}), encoding="utf-8")
            os.replace(tmp, self.offset_path)
        except Exception as exc:
            logger.debug("Telegram control offset save failed: %s", exc)

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=POLL_TIMEOUT_SECONDS + 10)
        return self._client

    async def _api(self, method: str, *, params: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        client = await self._get_client()
        resp = await client.post(
            f"{TELEGRAM_API}/bot{self.token}/{method}",
            json=params or {},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {str(data)[:200]}")
        return data

    async def _send(self, chat_id: Any, text: str) -> None:
        try:
            await self._api(
                "sendMessage",
                params={
                    "chat_id": chat_id,
                    "text": text[:4096],
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=15.0,
            )
        except Exception as exc:
            logger.warning("TELEGRAM_CONTROL_SEND_FAILED | chat=%s | %s", chat_id, exc)

    async def _loop(self) -> None:
        # getUpdates requires no active webhook on this bot token.
        try:
            await self._api("deleteWebhook", params={"drop_pending_updates": False}, timeout=15.0)
        except Exception as exc:
            logger.warning("TELEGRAM_CONTROL_DELETE_WEBHOOK_FAILED | %s", exc)

        while not self._stop.is_set():
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("TELEGRAM_CONTROL_POLL_ERROR | %s", exc)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass

    async def _poll_once(self) -> None:
        data = await self._api(
            "getUpdates",
            params={
                "offset": self.offset + 1,
                "timeout": POLL_TIMEOUT_SECONDS,
                "allowed_updates": ["message"],
            },
            timeout=POLL_TIMEOUT_SECONDS + 10,
        )
        for update in data.get("result") or []:
            if not isinstance(update, dict):
                continue
            update_id = int(update.get("update_id") or 0)
            if update_id:
                self.offset = max(self.offset, update_id)
                self._save_offset(self.offset)
            message = update.get("message") or {}
            if not isinstance(message, dict):
                continue
            chat = message.get("chat") or {}
            chat_id = chat.get("id")
            if chat_id is None:
                continue
            text = str(message.get("text") or "")
            if not text.startswith("/"):
                continue
            command = _command_of(text)
            if command not in BOT_COMMANDS:
                continue
            if str(chat_id) not in self.allowed_chats:
                logger.warning("TELEGRAM_CONTROL_UNAUTHORIZED | chat=%s command=%s", chat_id, command)
                await self._send(chat_id, "⛔ Unauthorized chat for trading control.")
                continue
            try:
                await self._handle_command(chat_id, command)
            except Exception as exc:
                logger.exception("TELEGRAM_CONTROL_COMMAND_FAILED | %s | %s", command, exc)
                await self._send(chat_id, f"❌ Command failed: {html.escape(str(exc)[:300])}")

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    async def _handle_command(self, chat_id: Any, command: str) -> None:
        if command in {"/stop", "/halt", "/panic"}:
            await self._cmd_stop(chat_id)
        elif command in {"/resume", "/run"}:
            await self._cmd_resume(chat_id)
        elif command == "/status":
            await self._cmd_status(chat_id)
        elif command == "/lessons":
            await self._cmd_lessons(chat_id)
        else:  # /help, /start
            await self._cmd_help(chat_id)

    async def _cmd_lessons(self, chat_id: Any) -> None:
        from services.lesson_notifier import get_lesson_notifier

        notifier = get_lesson_notifier(settings=self.settings)
        res = await notifier.scan_older_trades_and_notify(trigger="telegram_command")
        recent = notifier.recent_lessons(limit=5)
        st = notifier.status()
        lines = [
            "📚 <b>Learned Lessons Schedule & Audit</b>",
            f"• <b>Schedule:</b> every {int(st['interval_seconds'] // 60)} min "
            f"(running={'yes' if st['running'] else 'no'})",
            f"• <b>Scanned older trades:</b> {res.get('scanned_trades', 0)} | "
            f"<b>New sent now:</b> {res.get('sent', 0)} | "
            f"<b>Total sent:</b> {st.get('total_sent', 0)}",
        ]
        if recent:
            lines.append("\n<b>Latest Learned Lessons:</b>")
            for idx, item in enumerate(reversed(recent), start=1):
                sym = str(item.get("symbol") or "").upper()
                side = str(item.get("side") or "").upper()
                prefix = f"<code>{html.escape(sym)}</code> {html.escape(side)} — " if sym else ""
                lines.append(
                    f"{idx}. {prefix}{html.escape(str(item.get('narrative') or '')[:180])}"
                )
        else:
            lines.append("\nNo new lessons recorded yet.")
        await self._send(chat_id, "\n".join(lines))

    async def _cmd_stop(self, chat_id: Any) -> None:
        status = self.control.halt("telegram /stop", source=f"telegram:{chat_id}")
        await self._send(
            chat_id,
            "⛔ <b>TRADING STOPPED</b>\n"
            "• New entries: <b>blocked</b> (engine + receiver)\n"
            "• Closing all LIVE + DEMO positions now…",
        )
        # Receiver-side hard gate first (covers every webhook sender).
        receiver_error = ""
        receiver_result: dict[str, Any] = {}
        try:
            from services.live_position_guardian import ReceiverGateway

            gateway = ReceiverGateway(self.settings)
            try:
                await gateway.set_trading_halt(True, reason="telegram /stop")
                receiver_result = await gateway.flatten_all(mode="all")
            finally:
                await gateway.close()
        except Exception as exc:
            receiver_error = str(exc)
            logger.warning("TELEGRAM_STOP_RECEIVER_FAILED | %s", exc)

        fallback = await self._flatten_live_direct()
        lines = ["🧾 <b>Flatten result</b>"]
        if receiver_result:
            summary = receiver_result.get("summary") or {}
            lines.append(
                "• Receiver: closed "
                f"{int(summary.get('closed') or 0)} / attempted "
                f"{int(summary.get('attempted') or 0)}"
                + (f" (errors {int(summary.get('errors') or 0)})" if summary.get("errors") else "")
            )
            per_mode = receiver_result.get("counts") or {}
            if per_mode:
                lines.append(
                    "• By mode: "
                    + ", ".join(f"{k}={v}" for k, v in per_mode.items())
                )
        else:
            lines.append("• Receiver flatten unavailable; used direct broker close.")
        if fallback.get("attempted"):
            lines.append(
                "• Direct close: closed "
                f"{int(fallback.get('closed') or 0)}/{int(fallback.get('attempted') or 0)}"
            )
        if receiver_error:
            lines.append(f"• Receiver error: {html.escape(receiver_error[:200])}")
        lines.append("")
        lines.append("Send <code>/resume</code> to start trading again.")
        await self._send(chat_id, "\n".join(lines))
        logger.warning("TELEGRAM_STOP_COMPLETE | %s", status)

    async def _cmd_resume(self, chat_id: Any) -> None:
        receiver_error = ""
        try:
            from services.live_position_guardian import ReceiverGateway

            gateway = ReceiverGateway(self.settings)
            try:
                await gateway.set_trading_halt(False, reason="telegram /resume")
            finally:
                await gateway.close()
        except Exception as exc:
            receiver_error = str(exc)
            logger.warning("TELEGRAM_RESUME_RECEIVER_FAILED | %s", exc)
        self.control.resume(source=f"telegram:{chat_id}")
        text = (
            "▶️ <b>TRADING RESUMED</b>\n"
            "• Entry gate: <b>open</b>\n"
            "• Scanner, hunter and demo lab are live again."
        )
        if receiver_error:
            text += f"\n⚠️ Receiver gate clear failed: {html.escape(receiver_error[:200])}"
        await self._send(chat_id, text)

    async def _cmd_status(self, chat_id: Any) -> None:
        st = self.control.status()
        state = "⛔ HALTED" if st["halted"] else "▶️ RUNNING"
        lines = [
            f"<b>Trading status:</b> {state}",
            f"• Since: {html.escape(st['updated_at'] or 'n/a')}",
        ]
        if st["halted"] and st["reason"]:
            lines.append(f"• Reason: {html.escape(st['reason'][:200])}")
        try:
            from services.live_position_guardian import ReceiverGateway

            gateway = ReceiverGateway(self.settings)
            try:
                live = await gateway.list_live_positions()
                demo = await gateway.list_demo_positions()
                balances = getattr(gateway, "last_balances", {}) or {}
            finally:
                await gateway.close()
            lines.append(f"• Live positions: {len(live)}")
            for row in live[:10]:
                lines.append(
                    "  - "
                    f"{html.escape(str(row.get('broker') or '?')).upper()} "
                    f"{html.escape(str(row.get('symbol') or '?'))} "
                    f"{html.escape(str(row.get('side') or '').upper())} "
                    f"qty={html.escape(str(row.get('qty') or ''))}"
                )
            lines.append(f"• Demo positions: {len(demo)}")
            if balances:
                lines.append(
                    "• Balances: "
                    + ", ".join(
                        f"{k.upper()}={_fmt_usd((v or {}).get('available'))}"
                        for k, v in balances.items()
                    )
                )
        except Exception as exc:
            lines.append(f"• Position snapshot unavailable: {html.escape(str(exc)[:200])}")
        await self._send(chat_id, "\n".join(lines))

    async def _cmd_help(self, chat_id: Any) -> None:
        await self._send(
            chat_id,
            "<b>Trading control commands</b>\n"
            "/stop — halt trading and close all LIVE + DEMO positions\n"
            "/resume — clear the halt and start scanning again\n"
            "/status — show halt state, positions and balances\n"
            "/help — this message",
        )

    # ------------------------------------------------------------------
    # Direct fallback (receiver unavailable)
    # ------------------------------------------------------------------
    async def _flatten_live_direct(self) -> dict[str, Any]:
        attempted = closed = 0
        try:
            from services.market_service import get_market_service

            market = await get_market_service()
            failures: set[str] = set()
            positions = await market.fetch_open_positions(failures=failures)
        except Exception as exc:
            logger.warning("TELEGRAM_STOP_DIRECT_FETCH_FAILED | %s", exc)
            return {"attempted": 0, "closed": 0}
        for pos in positions or []:
            broker = str(pos.get("broker") or "").strip().lower()
            symbol = str(pos.get("symbol") or "").strip()
            side = str(pos.get("side") or "").strip().lower()
            qty = float(pos.get("qty") or 0.0)
            if not broker or not symbol or qty <= 0:
                continue
            attempted += 1
            try:
                result = await market.close_position_reduce_only(
                    exchange_id=broker, symbol=symbol, direction=side, qty=qty
                )
                if result.get("closed"):
                    closed += 1
            except Exception as exc:
                logger.warning("TELEGRAM_STOP_DIRECT_CLOSE_FAILED | %s %s | %s", broker, symbol, exc)
        try:
            from services.position_monitor_service import get_position_monitor

            await get_position_monitor().sync_live_positions(market)
        except Exception:
            pass
        return {"attempted": attempted, "closed": closed}


_bot: TelegramControlBot | None = None


async def get_telegram_control_bot() -> TelegramControlBot:
    global _bot
    if _bot is None:
        _bot = TelegramControlBot()
    return _bot


async def close_telegram_control_bot() -> None:
    global _bot
    if _bot is not None:
        await _bot.stop()
        _bot = None
