"""Always-on self-improvement loop: 3-minute cadence + position-close trigger."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import time
from typing import Any

from config.settings import get_settings
from graph.self_improvement_graph import SelfImprovementGraphRunner
from services.strategy_policy import load_policy, resolve_policy_path

logger = logging.getLogger(__name__)

SELF_IMPROVE_INTERVAL_SECONDS = 180.0
SELF_IMPROVE_CLOSE_WATCH_SECONDS = 5.0


class SelfImprovementLoop:
    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: Any | None = None,
        market_service: Any | None = None,
        telegram_service: Any | None = None,
        runner: SelfImprovementGraphRunner | None = None,
        interval_seconds: float = SELF_IMPROVE_INTERVAL_SECONDS,
        close_watch_seconds: float = SELF_IMPROVE_CLOSE_WATCH_SECONDS,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway
        self.market_service = market_service
        self.telegram_service = telegram_service
        self.runner = runner
        self.interval_seconds = max(5.0, float(interval_seconds))
        self.close_watch_seconds = max(1.0, float(close_watch_seconds))
        self._stop = asyncio.Event()
        self._task: asyncio.Task[Any] | None = None
        self._watch_task: asyncio.Task[Any] | None = None
        self._run_lock = asyncio.Lock()
        self._known_positions: set[str] = set()
        self.last_run_ts = 0.0
        self.last_result: dict[str, Any] = {}
        self.run_count = 0

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        if self.runner is None:
            from services.live_position_guardian import ReceiverGateway

            gateway = self.gateway or ReceiverGateway(
                self.settings,
                market_service=self.market_service,
                telegram_service=self.telegram_service,
            )
            self.gateway = gateway
            self.runner = SelfImprovementGraphRunner(
                settings=self.settings,
                gateway=gateway,
                market_service=self.market_service,
                telegram_service=self.telegram_service,
            )
        await self.runner.start()
        # One-time idempotent RAG backfill: existing live trades + log archive.
        try:
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            rag = get_qdrant_rag_memory()
            if self.gateway is not None:
                trades = await self.gateway.list_closed_trades(500)
                await asyncio.to_thread(
                    lambda: [rag.upsert_trade(t) for t in trades]
                )
            await asyncio.to_thread(rag.ingest_runtime_logs)
            logger.info("QDRANT_BACKFILL | points=%s", await asyncio.to_thread(rag.count_points))
        except Exception as rag_err:
            logger.warning("Qdrant startup backfill failed: %s", rag_err)
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="self-improvement-loop")
        self._watch_task = asyncio.create_task(
            self._close_watch_loop(), name="self-improvement-close-watch"
        )
        logger.info(
            "SELF_IMPROVEMENT_START | interval=%.0fs | policy=%s",
            self.interval_seconds,
            resolve_policy_path(),
        )

    async def stop(self) -> None:
        self._stop.set()
        for task in (self._watch_task, self._task):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *[t for t in (self._watch_task, self._task) if t is not None],
            return_exceptions=True,
        )
        self._task = None
        self._watch_task = None
        if self.runner is not None:
            try:
                await self.runner.close()
            except Exception:
                pass
        logger.info("SELF_IMPROVEMENT_STOP")

    async def run_once(self, trigger: str = "periodic") -> dict[str, Any]:
        async with self._run_lock:
            if self.runner is None:
                await self.start()
            try:
                result = await self.runner.run(trigger=trigger)  # type: ignore[union-attr]
                self.last_result = result
                self.last_run_ts = time.time()
                self.run_count += 1
                logger.info(
                    "SELF_IMPROVEMENT_RUN | trigger=%s | failures=%s | mode=%s | updated=%s | path=%s",
                    trigger,
                    result.get("failures"),
                    result.get("strategy_mode"),
                    result.get("policy_updated"),
                    result.get("applied_path"),
                )
                return result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("SELF_IMPROVEMENT_RUN_ERROR | %s", exc)
                return {"errors": [str(exc)]}

    async def _loop(self) -> None:
        # Mandatory immediate first run, then every 3 minutes.
        await self.run_once("startup")
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=self.interval_seconds
                )
                break
            except asyncio.TimeoutError:
                await self.run_once("periodic")

    async def _close_watch_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=self.close_watch_seconds
                )
                break
            except asyncio.TimeoutError:
                pass
            try:
                if self.gateway is None:
                    continue
                positions = await self.gateway.list_live_positions()
                keys = {
                    f"{str(p.get('broker') or p.get('exchange') or '').lower()}:"
                    f"{str(p.get('symbol') or '').upper()}"
                    for p in positions
                }
                closed = self._known_positions - keys
                if closed and self._known_positions:
                    logger.info(
                        "SELF_IMPROVEMENT_CLOSE_TRIGGER | closed=%s", sorted(closed)
                    )
                    await self.run_once("position_closed")
                self._known_positions = keys
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("self-improvement close watch error: %s", exc)


_loop: SelfImprovementLoop | None = None


async def get_self_improvement_loop(
    *,
    settings: Any | None = None,
    market_service: Any | None = None,
    telegram_service: Any | None = None,
) -> SelfImprovementLoop:
    global _loop
    if _loop is None:
        cfg = settings or get_settings()
        from services.live_position_guardian import ReceiverGateway

        gateway = ReceiverGateway(
            cfg,
            market_service=market_service,
            telegram_service=telegram_service,
        )
        _loop = SelfImprovementLoop(
            settings=cfg,
            gateway=gateway,
            market_service=market_service,
            telegram_service=telegram_service,
        )
    return _loop


async def close_self_improvement_loop() -> None:
    global _loop
    if _loop is not None:
        await _loop.stop()
        _loop = None


__all__ = [
    "SELF_IMPROVE_CLOSE_WATCH_SECONDS",
    "SELF_IMPROVE_INTERVAL_SECONDS",
    "SelfImprovementLoop",
    "close_self_improvement_loop",
    "get_self_improvement_loop",
]
