"""Recurring async scheduler + self-healing watchdog for the LangGraph CCXT Universe Sub-Agent."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import time
from typing import Any, Awaitable, Callable

from graph.ccxt_universe_subagent import (
    DEFAULT_EXCHANGES,
    resolve_canonical_universe_db_path,
    run_ccxt_universe_scan,
)

logger = logging.getLogger(__name__)

DEFAULT_SCAN_INTERVAL_SEC = 45.0
DEFAULT_WATCHDOG_INTERVAL_SEC = 30.0


class CCXTUniverseScheduler:
    """Runs ``run_ccxt_universe_scan`` on a recurring schedule with self-healing watchdog."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        interval_sec: float | None = None,
        watchdog_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC,
        exchanges: list[str] | tuple[str, ...] = DEFAULT_EXCHANGES,
        market_fetcher: Callable[[str], Awaitable[list[dict[str, Any]]]] | None = None,
    ) -> None:
        self.db_path = resolve_canonical_universe_db_path(db_path)
        env_interval = float(os.getenv("CCXT_UNIVERSE_INTERVAL_SEC", str(DEFAULT_SCAN_INTERVAL_SEC)) or DEFAULT_SCAN_INTERVAL_SEC)
        self.interval_sec = max(5.0, float(interval_sec if interval_sec is not None else env_interval))
        self.watchdog_sec = max(1.0, float(watchdog_sec))
        self.exchanges = list(exchanges)
        self.market_fetcher = market_fetcher

        self._stop = asyncio.Event()
        self._task: asyncio.Task[Any] | None = None
        self._watchdog_task: asyncio.Task[Any] | None = None
        self._run_lock = asyncio.Lock()
        self.last_run_ts: float = 0.0
        self.last_result: dict[str, Any] = {}
        self.restarts: int = 0

    async def trigger_now(self) -> dict[str, Any]:
        """Execute one immediate CCXT -> Strategy A/B -> canonical DB pass."""
        async with self._run_lock:
            res = await run_ccxt_universe_scan(
                db_path=self.db_path,
                exchanges=self.exchanges,
                market_fetcher=self.market_fetcher,
            )
            self.last_run_ts = time.time()
            self.last_result = {
                "run_id": res.get("run_id"),
                "persisted_count": res.get("persisted_count", 0),
                "strategy_a_count": res.get("strategy_a_count", 0),
                "strategy_b_count": res.get("strategy_b_count", 0),
                "completed_at_utc3": res.get("completed_at_utc3"),
                "errors": res.get("errors") or [],
            }
            return self.last_result

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.trigger_now()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("CCXT_UNIVERSE_SCHEDULER_TICK_ERROR | %s", exc)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_sec)
            except asyncio.TimeoutError:
                pass

    async def _watchdog(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.watchdog_sec)
            except asyncio.TimeoutError:
                pass
            if self._stop.is_set():
                break
            if self._task is None or self._task.done():
                self.restarts += 1
                logger.warning(
                    "CCXT_UNIVERSE_WATCHDOG_RESTART | restarts=%d", self.restarts
                )
                self._task = asyncio.create_task(self._loop(), name="ccxt-universe-loop")

    async def start(self) -> None:
        self._stop.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="ccxt-universe-loop")
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog(), name="ccxt-universe-watchdog")
        logger.info(
            "CCXT_UNIVERSE_SCHEDULER_STARTED | interval=%.0fs | db=%s",
            self.interval_sec,
            self.db_path,
        )

    async def stop(self) -> None:
        self._stop.set()
        for t in (self._watchdog_task, self._task):
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        self._task = None
        self._watchdog_task = None


_SCHEDULER: CCXTUniverseScheduler | None = None


def get_ccxt_universe_scheduler() -> CCXTUniverseScheduler:
    global _SCHEDULER
    if _SCHEDULER is None:
        _SCHEDULER = CCXTUniverseScheduler()
    return _SCHEDULER
