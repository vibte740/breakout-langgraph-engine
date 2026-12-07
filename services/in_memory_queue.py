"""Zero-lag pure in-memory asyncio.Queue execution & deduplication layer.

Replaces Redis Streams and external locks completely with:
  * FIFO ``asyncio.Queue`` for instantaneous sub-millisecond signal dispatch.
  * Atomic ``in_flight_symbols: set[tuple[str, str]]`` keyed by
    ``(broker, normalized_symbol)`` so two concurrent tasks can never submit
    duplicate entries for the same symbol on the same broker.
  * Short-lived TTL idempotency cache so stale/duplicate candle triggers are
    discarded immediately without ever parking or waiting on external state.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Mapping

DEFAULT_QUEUE_MAXSIZE = 512
DEFAULT_IDEMPOTENCY_TTL_SEC = 180.0


def normalize_symbol(symbol: Any) -> str:
    """Normalize perpetual/spot ticker strings into canonical form (e.g. SOLUSDT)."""
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    for suffix in ("/USDT:USDT", "-USDT-SWAP", ":USDT", "-SWAP", "_SWAP"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            if not raw.endswith("USDT"):
                raw += "USDT"
            break
    return raw.replace("/", "").replace("-", "").replace("_", "").replace(":", "")


class InMemoryExecutionQueue:
    """Async-safe FIFO ``asyncio.Queue`` with atomic ``in_flight_symbols`` guard."""

    def __init__(self, maxsize: int = DEFAULT_QUEUE_MAXSIZE) -> None:
        self._maxsize = max(1, int(maxsize))
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._queue_loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self.in_flight_symbols: set[tuple[str, str]] = set()
        self._idempotency_seen: dict[str, float] = {}
        self.enqueued_total: int = 0
        self.executed_total: int = 0
        self.instant_dispatched_total: int = 0
        self.discarded_total: int = 0
        self.last_discard_reason: str = ""
        self._instant_dispatcher: (
            Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None
        ) = None
        self._instant_tasks: set[asyncio.Task[Any]] = set()

    def set_instant_dispatcher(
        self,
        dispatcher: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None,
    ) -> None:
        """Register an async callback spawned immediately via asyncio.create_task on enqueue."""
        self._instant_dispatcher = dispatcher

    def clear_instant_dispatcher(self) -> None:
        """Detach the instant dispatcher (fallback to buffered drain mode)."""
        self._instant_dispatcher = None

    async def flush_instant_tasks(self) -> list[Any]:
        """Await all currently running instant-dispatch tasks (primarily for tests)."""
        pending = list(self._instant_tasks)
        if not pending:
            return []
        return list(await asyncio.gather(*pending, return_exceptions=True))

    def _get_queue(self) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        if self._queue is None or self._queue_loop is not loop:
            self._queue = asyncio.Queue(maxsize=self._maxsize)
            self._queue_loop = loop
        return self._queue

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    @staticmethod
    def _key(broker: Any, symbol: Any) -> tuple[str, str]:
        return (str(broker or "").strip().lower() or "all", normalize_symbol(symbol))

    def is_in_flight(self, broker: Any, symbol: Any) -> bool:
        return self._key(broker, symbol) in self.in_flight_symbols

    def _prune_idempotency(self, now: float) -> None:
        expired = [k for k, exp in self._idempotency_seen.items() if exp <= now]
        for k in expired:
            self._idempotency_seen.pop(k, None)

    async def try_claim(
        self,
        broker: Any,
        symbol: Any,
        *,
        idempotency_key: str = "",
        ttl_sec: float = DEFAULT_IDEMPOTENCY_TTL_SEC,
    ) -> tuple[bool, str]:
        """Atomically claim ``(broker, normalized_symbol)`` and optional idempotency key."""
        key = self._key(broker, symbol)
        if not key[1]:
            return False, "invalid_symbol"
        now = time.monotonic()
        idem = str(idempotency_key or "").strip()
        async with self._get_lock():
            if key in self.in_flight_symbols:
                return False, "duplicate_in_flight"
            self._prune_idempotency(now)
            if idem and self._idempotency_seen.get(idem, 0.0) > now:
                return False, "duplicate_signal_id"
            self.in_flight_symbols.add(key)
            if idem:
                self._idempotency_seen[idem] = now + max(1.0, float(ttl_sec))
        return True, "OK"

    def release(self, broker: Any, symbol: Any, *, release_idempotency_key: str = "") -> None:
        key = self._key(broker, symbol)
        self.in_flight_symbols.discard(key)
        if release_idempotency_key:
            self._idempotency_seen.pop(str(release_idempotency_key).strip(), None)

    async def enqueue(
        self,
        item: Mapping[str, Any],
        *,
        _trigger_instant: bool = True,
    ) -> tuple[bool, str]:
        """Validate, claim ``(broker, symbol)``, and enqueue or instant-dispatch (<200ms)."""
        from services.strategy_d_scalper import (
            is_core_two_strategy_allowed,
            is_strict_two_strategy_whitelist_enabled,
            is_strategy_allowed,
            is_strategy_d_allowed,
            is_strategy_d_exclusive_enabled,
        )

        payload = dict(item)
        if is_strict_two_strategy_whitelist_enabled():
            allowed, err = is_core_two_strategy_allowed(
                payload.get("strategy_id"),
                strategy=payload.get("strategy"),
                source=payload.get("source"),
            )
            if not allowed:
                self.discarded_total += 1
                self.last_discard_reason = err
                return False, err
        elif is_strategy_d_exclusive_enabled():
            allowed, err = is_strategy_d_allowed(
                payload.get("strategy_id"),
                strategy=payload.get("strategy"),
                source=payload.get("source"),
            )
            if not allowed:
                self.discarded_total += 1
                self.last_discard_reason = err
                return False, err
        else:
            allowed, err = is_strategy_allowed(
                payload.get("strategy_id"),
                strategy=payload.get("strategy"),
                source=payload.get("source"),
            )
            if not allowed:
                self.discarded_total += 1
                self.last_discard_reason = err
                return False, err

        broker = str(payload.get("broker") or payload.get("exchange") or "").strip().lower()
        symbol = normalize_symbol(payload.get("symbol") or payload.get("perp_ticker") or "")
        idem = str(payload.get("idempotency_key") or payload.get("signal_id") or "").strip()
        # Unique (broker, symbol) deduplication across all parallel strategies.
        claim_broker = broker

        claimed, reason = await self.try_claim(claim_broker, symbol, idempotency_key=idem)
        if not claimed:
            self.discarded_total += 1
            self.last_discard_reason = reason
            return False, reason

        queued_item = {
            **payload,
            "_mem_broker": broker,
            "_mem_claim_broker": claim_broker,
            "_mem_symbol": symbol,
            "_mem_idem": idem,
        }

        dispatcher = self._instant_dispatcher if _trigger_instant else None
        if dispatcher is not None:
            self.enqueued_total += 1

            async def _run_instant() -> dict[str, Any]:
                try:
                    res = await dispatcher(queued_item)
                    self.executed_total += 1
                    self.instant_dispatched_total += 1
                    if isinstance(res, dict) and not res.get("ok") and not res.get("success"):
                        self.release(claim_broker, symbol, release_idempotency_key=idem)
                    else:
                        self.release(claim_broker, symbol)
                    return res if isinstance(res, dict) else {"ok": bool(res)}
                except Exception as exc:
                    self.release(claim_broker, symbol, release_idempotency_key=idem)
                    return {"ok": False, "error": str(exc)}

            task = asyncio.create_task(_run_instant())
            self._instant_tasks.add(task)
            task.add_done_callback(self._instant_tasks.discard)
            return True, "INSTANT_DISPATCH"

        q = self._get_queue()
        try:
            q.put_nowait(queued_item)
            self.enqueued_total += 1
            return True, "OK"
        except asyncio.QueueFull:
            self.release(claim_broker, symbol, release_idempotency_key=idem)
            self.discarded_total += 1
            self.last_discard_reason = "queue_full"
            return False, "queue_full"

    async def execute_now(
        self,
        item: Mapping[str, Any],
        executor: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Enqueue one item into ``asyncio.Queue`` and execute FIFO immediately."""
        ok, err = await self.enqueue(item, _trigger_instant=False)
        if not ok:
            return {"ok": False, "skipped": True, "error": err}

        q = self._get_queue()
        queued_item = await q.get()
        broker = queued_item.get("_mem_broker", item.get("broker") or item.get("exchange"))
        claim_broker = queued_item.get("_mem_claim_broker", broker)
        symbol = queued_item.get("_mem_symbol", item.get("symbol") or item.get("perp_ticker"))
        idem = queued_item.get("_mem_idem", "")
        try:
            res = await executor(queued_item)
            self.executed_total += 1
            if isinstance(res, dict) and not res.get("ok") and not res.get("success"):
                # Failed before exchange acceptance: allow retry on next fresh signal
                self.release(claim_broker, symbol, release_idempotency_key=idem)
            else:
                self.release(claim_broker, symbol)
            return res
        except Exception:
            self.release(claim_broker, symbol, release_idempotency_key=idem)
            raise
        finally:
            q.task_done()

    async def drain(
        self,
        executor: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Drain and execute all currently queued items in FIFO order."""
        q = self._get_queue()
        results: list[dict[str, Any]] = []
        while not q.empty():
            queued_item = q.get_nowait()
            broker = queued_item.get("_mem_broker", "")
            claim_broker = queued_item.get("_mem_claim_broker", broker)
            symbol = queued_item.get("_mem_symbol", "")
            idem = queued_item.get("_mem_idem", "")
            try:
                res = await executor(queued_item)
                self.executed_total += 1
                results.append(res)
            finally:
                self.release(claim_broker, symbol, release_idempotency_key=idem if idem and False else "")
                q.task_done()
        return results

    def depth(self) -> int:
        if self._queue is None:
            return 0
        return int(self._queue.qsize())

    def status(self) -> dict[str, Any]:
        return {
            "queue_mode": "in-memory",
            "status": "in-memory",
            "connected": True,
            "depth": self.depth(),
            "in_flight": len(self.in_flight_symbols),
            "in_flight_symbols": [f"{b}:{s}" for b, s in sorted(self.in_flight_symbols)],
            "enqueued_total": self.enqueued_total,
            "executed_total": self.executed_total,
            "discarded_total": self.discarded_total,
            "last_discard_reason": self.last_discard_reason,
        }


_DEFAULT_QUEUE: InMemoryExecutionQueue | None = None


def get_in_memory_execution_queue() -> InMemoryExecutionQueue:
    """Return the process-wide in-memory execution queue singleton."""
    global _DEFAULT_QUEUE
    if _DEFAULT_QUEUE is None:
        _DEFAULT_QUEUE = InMemoryExecutionQueue()
    return _DEFAULT_QUEUE


def reset_in_memory_execution_queue() -> None:
    """Reset the singleton in-memory execution queue (used by unit tests)."""
    global _DEFAULT_QUEUE
    _DEFAULT_QUEUE = InMemoryExecutionQueue()
