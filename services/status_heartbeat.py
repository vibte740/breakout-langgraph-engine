"""Periodic non-blocking Telegram Status Heartbeat service.

Emits a concise status pulse every 15-30 minutes (default 20 minutes) reporting:
  - Engine status (ALIVE / DEGRADED)
  - Active UTC trading sessions (ASIA, LONDON, NEW_YORK, LATE_NY)
  - Monitored coins count
  - Open LIVE positions across BINANCE, BYBIT, OKX + total unrealized PnL
  - Daily DeepSeek LLM budget usage

All outbound messages pass through ``TelegramService.send_status_heartbeat`` so
they are audited in ``telegram_logs`` and never block or crash the main loop.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any, Awaitable, Callable

from config.settings import get_settings
from services.llm_service import llm_budget_snapshot

logger = logging.getLogger(__name__)

DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 1200.0  # 20 minutes
MIN_HEARTBEAT_INTERVAL_SECONDS = 60.0

SESSION_WINDOWS_UTC: dict[str, tuple[int, int]] = {
    "ASIA": (0, 8 * 60),
    "LONDON": (7 * 60, 16 * 60),
    "NEW_YORK": (12 * 60, 21 * 60),
    "LATE_NY": (19 * 60, 23 * 60 + 30),
}


def active_utc_sessions(now: datetime | None = None) -> list[str]:
    """Return all currently active UTC trading sessions."""
    dt = now or datetime.now(timezone.utc)
    minutes = dt.hour * 60 + dt.minute
    active: list[str] = []
    for name, (start_m, end_m) in SESSION_WINDOWS_UTC.items():
        if start_m <= minutes < end_m:
            active.append(name)
    return active


class StatusHeartbeatService:
    """Non-blocking background loop that sends periodic Telegram status pulses."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        telegram_service: Any | None = None,
        positions_provider: Callable[[], Awaitable[list[dict[str, Any]]]] | None = None,
        monitored_coins_provider: Callable[[], int] | None = None,
        interval_seconds: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.telegram_service = telegram_service
        self._positions_provider = positions_provider
        self._monitored_coins_provider = monitored_coins_provider
        raw_interval = (
            interval_seconds
            if interval_seconds is not None
            else getattr(
                self.settings,
                "telegram_heartbeat_interval_seconds",
                DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
            )
        )
        self.interval_seconds = max(
            MIN_HEARTBEAT_INTERVAL_SECONDS,
            float(raw_interval or DEFAULT_HEARTBEAT_INTERVAL_SECONDS),
        )
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_sent_mono: float = 0.0
        self._sent_count: int = 0

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="telegram-status-heartbeat")
        logger.info(
            "STATUS_HEARTBEAT_START | interval=%.0fs",
            self.interval_seconds,
        )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _collect_positions(self) -> list[dict[str, Any]]:
        if self._positions_provider is not None:
            try:
                rows = await self._positions_provider()
                return list(rows or [])
            except Exception as exc:
                logger.debug("heartbeat positions_provider failed: %s", exc)
                return []
        try:
            from services.replenishment import fetch_live_snapshot

            snap = await fetch_live_snapshot(self.settings)
            return list(snap.get("positions") or [])
        except Exception as exc:
            logger.debug("heartbeat fetch_live_snapshot failed: %s", exc)
            return []

    def _collect_monitored_coins(self) -> int:
        if self._monitored_coins_provider is not None:
            try:
                return max(0, int(self._monitored_coins_provider()))
            except Exception:
                return 0
        return 0

    async def emit_once(self, *, force: bool = False) -> dict[str, Any]:
        """Collect current system telemetry and dispatch one Telegram heartbeat."""
        now_mono = time.monotonic()
        if (
            not force
            and self._last_sent_mono > 0
            and (now_mono - self._last_sent_mono) < (self.interval_seconds * 0.8)
        ):
            return {"sent": False, "reason": "dedup_interval_active"}

        positions = await self._collect_positions()
        monitored = self._collect_monitored_coins()
        by_broker: dict[str, int] = {}
        total_upnl = 0.0
        for pos in positions:
            if not isinstance(pos, dict):
                continue
            broker = str(pos.get("broker") or pos.get("exchange") or "unknown").lower()
            by_broker[broker] = by_broker.get(broker, 0) + 1
            try:
                total_upnl += float(
                    pos.get("unrealized_pnl", pos.get("unrealizedPnl", pos.get("upnl", 0.0))) or 0.0
                )
            except (TypeError, ValueError):
                pass

        budget = llm_budget_snapshot()
        sessions = active_utc_sessions()

        tg = self.telegram_service
        if tg is None:
            try:
                from services.telegram_service import get_telegram_service

                tg = await get_telegram_service()
                self.telegram_service = tg
            except Exception as exc:
                logger.debug("heartbeat telegram_service unavailable: %s", exc)
                tg = None

        sent = False
        if tg is not None and hasattr(tg, "send_status_heartbeat"):
            sent = await tg.send_status_heartbeat(
                engine_status="ALIVE",
                active_sessions=sessions,
                monitored_coins=monitored,
                open_positions_count=len(positions),
                positions_by_broker=by_broker,
                unrealized_pnl_usdt=total_upnl,
                llm_calls_today=int(budget.get("calls") or 0),
                llm_max_calls=int(budget.get("max_calls") or 30),
                llm_cost_usd=float(budget.get("cost_usd") or 0.0),
                llm_max_cost_usd=float(budget.get("max_cost_usd") or 0.25),
            )
        if sent:
            self._last_sent_mono = now_mono
            self._sent_count += 1
            logger.info(
                "STATUS_HEARTBEAT_SENT | open=%d | upnl=%+.2f | coins=%d | llm=%d/%d",
                len(positions),
                total_upnl,
                monitored,
                int(budget.get("calls") or 0),
                int(budget.get("max_calls") or 30),
            )
        return {
            "sent": sent,
            "open_positions": len(positions),
            "positions_by_broker": by_broker,
            "unrealized_pnl_usdt": round(total_upnl, 4),
            "monitored_coins": monitored,
            "active_sessions": sessions,
            "llm_budget": budget,
        }

    async def _loop(self) -> None:
        # Emit an initial startup pulse once the engine settles (15s), then every interval.
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=15.0)
            return
        except asyncio.TimeoutError:
            pass

        while not self._stop_event.is_set():
            try:
                await self.emit_once(force=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("STATUS_HEARTBEAT_ERROR (non-blocking): %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_seconds)
            except asyncio.TimeoutError:
                continue
