"""Redis-backed ready-order queue (``vibte:order_list_queue``).

Design
------
A Redis sorted set holds the queue order keyed by symbol with the conviction
score as the sort score, while a companion hash stores the full ready-to-fire
payload.  Because the zset member is the **symbol**, re-publishing a setup for
the same symbol atomically replaces the old one — the queue can never contain
duplicates and is always fresh.

Each payload carries an ``expires_at`` epoch (default ``45s``).  Expired items
are removed on every read/write; the key-level ``EXPIRE`` is only a leak guard
if the engine dies.  When Redis is unreachable the queue transparently falls
back to an in-process memory backend so the engine can still trade and tests
need no Redis server.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from loguru import logger

from config.settings import get_settings
from services.order_utils import f

DEFAULT_QUEUE_KEY = "vibte:order_list_queue"
DEFAULT_MAX_DEPTH = 8
DEFAULT_TTL_SECONDS = 45.0


class OrderListQueue:
    """Prioritised, duplicate-free, self-expiring ready-order queue."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        client: Any | None = None,
        key: str | None = None,
        max_depth: int | None = None,
        ttl_seconds: float | None = None,
        use_memory: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.key = (
            key
            or str(getattr(self.settings, "order_list_redis_key", "") or "")
            or DEFAULT_QUEUE_KEY
        )
        self.payload_key = f"{self.key}:payloads"
        self.max_depth = max(
            1,
            int(
                max_depth
                if max_depth is not None
                else getattr(self.settings, "order_list_max_depth", DEFAULT_MAX_DEPTH)
                or DEFAULT_MAX_DEPTH
            ),
        )
        self.ttl_seconds = max(
            1.0,
            float(
                ttl_seconds
                if ttl_seconds is not None
                else getattr(self.settings, "order_list_ttl_seconds", DEFAULT_TTL_SECONDS)
                or DEFAULT_TTL_SECONDS
            ),
        )
        self._client = client
        self.use_memory = bool(use_memory or client is None)
        self._memory: dict[str, dict[str, Any]] = {}
        self._redis_checked = self._client is not None

    # -- backend ---------------------------------------------------------
    async def _get_client(self) -> Any | None:
        if self.use_memory:
            return None
        if self._client is not None:
            return self._client
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(
                str(getattr(self.settings, "redis_url", "") or ""),
                decode_responses=True,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
            )
            await client.ping()
            self._client = client
            self._redis_checked = True
            return client
        except Exception as exc:
            logger.warning("ORDER_LIST_QUEUE | redis unavailable, memory fallback: %s", exc)
            self.use_memory = True
            self._redis_checked = True
            return None

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None

    @staticmethod
    def _normalise(order: Mapping[str, Any], now: float, ttl: float) -> dict[str, Any]:
        payload = dict(order)
        created = f(payload.get("created_at"), now) or now
        payload["created_at"] = created
        payload["expires_at"] = f(payload.get("expires_at"), created + ttl) or (
            created + ttl
        )
        payload["conviction"] = max(0.0, f(payload.get("conviction"), 50.0))
        payload["symbol"] = str(payload.get("symbol") or "").strip().upper()
        payload["broker"] = str(payload.get("broker") or "").strip().lower()
        payload["side"] = str(payload.get("side") or "").strip().upper()
        return payload

    @staticmethod
    def _decorate(payload: dict[str, Any], now: float) -> dict[str, Any]:
        item = dict(payload)
        item["age_sec"] = round(max(0.0, now - f(item.get("created_at"), now)), 1)
        item["expires_in"] = round(f(item.get("expires_at"), now) - now, 1)
        return item

    # -- writes ----------------------------------------------------------
    async def put(self, order: Mapping[str, Any], *, now_ts: float | None = None) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        payload = self._normalise(order, now, self.ttl_seconds)
        symbol = payload["symbol"]
        if not symbol:
            raise ValueError("order_list queue item requires a symbol")
        client = await self._get_client()
        if client is None:
            self._memory[symbol] = payload
            await self._trim_memory()
            return self._decorate(payload, now)
        score = payload["conviction"]
        pipe = client.pipeline()
        pipe.hset(self.payload_key, symbol, json.dumps(payload, default=str))
        pipe.zadd(self.key, {symbol: score})
        await pipe.execute()
        await self._trim_redis(client)
        await self._expire_keys(client)
        return self._decorate(payload, now)

    async def put_many(
        self,
        orders: Iterable[Mapping[str, Any]],
        *,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for order in orders:
            out.append(await self.put(order, now_ts=now_ts))
        return out

    async def _trim_memory(self) -> None:
        if len(self._memory) <= self.max_depth:
            return
        ranked = sorted(
            self._memory.items(),
            key=lambda item: f(item[1].get("conviction"), 0.0),
            reverse=True,
        )
        self._memory = dict(ranked[: self.max_depth])

    async def _trim_redis(self, client: Any) -> None:
        try:
            count = int(await client.zcard(self.key))
            overflow = count - self.max_depth
            if overflow <= 0:
                return
            stale = await client.zrange(self.key, 0, overflow - 1)
            if stale:
                pipe = client.pipeline()
                pipe.zrem(self.key, *stale)
                pipe.hdel(self.payload_key, *stale)
                await pipe.execute()
        except Exception as exc:
            logger.debug("ORDER_LIST_QUEUE | trim failed: %s", exc)

    async def _expire_keys(self, client: Any) -> None:
        ttl = max(30, int(self.ttl_seconds * 4))
        try:
            await client.expire(self.key, ttl)
            await client.expire(self.payload_key, ttl)
        except Exception:
            pass

    # -- expiry ----------------------------------------------------------
    async def cleanup(self, *, now_ts: float | None = None) -> int:
        now = float(now_ts if now_ts is not None else time.time())
        client = await self._get_client()
        if client is None:
            expired = [
                sym
                for sym, payload in self._memory.items()
                if f(payload.get("expires_at"), now) <= now
            ]
            for sym in expired:
                self._memory.pop(sym, None)
            return len(expired)
        removed = 0
        try:
            symbols = await client.zrange(self.key, 0, -1)
            for symbol in symbols:
                raw = await client.hget(self.payload_key, symbol)
                if not raw:
                    await client.zrem(self.key, symbol)
                    continue
                try:
                    payload = json.loads(raw)
                except Exception:
                    await client.zrem(self.key, symbol)
                    await client.hdel(self.payload_key, symbol)
                    continue
                if f(payload.get("expires_at"), now) <= now:
                    pipe = client.pipeline()
                    pipe.zrem(self.key, symbol)
                    pipe.hdel(self.payload_key, symbol)
                    await pipe.execute()
                    removed += 1
        except Exception as exc:
            logger.debug("ORDER_LIST_QUEUE | cleanup failed: %s", exc)
        return removed

    # -- reads -----------------------------------------------------------
    async def snapshot(
        self, *, limit: int | None = None, now_ts: float | None = None
    ) -> list[dict[str, Any]]:
        now = float(now_ts if now_ts is not None else time.time())
        await self.cleanup(now_ts=now)
        depth = self.max_depth if limit is None else max(1, int(limit))
        client = await self._get_client()
        if client is None:
            ranked = sorted(
                self._memory.values(),
                key=lambda item: f(item.get("conviction"), 0.0),
                reverse=True,
            )
            return [self._decorate(item, now) for item in ranked[:depth]]
        out: list[dict[str, Any]] = []
        try:
            symbols = await client.zrevrange(self.key, 0, depth - 1)
            for symbol in symbols:
                raw = await client.hget(self.payload_key, symbol)
                if not raw:
                    continue
                try:
                    payload = json.loads(raw)
                except Exception:
                    continue
                out.append(self._decorate(payload, now))
        except Exception as exc:
            logger.debug("ORDER_LIST_QUEUE | snapshot failed: %s", exc)
        return out

    async def depth(self, *, now_ts: float | None = None) -> int:
        now = float(now_ts if now_ts is not None else time.time())
        await self.cleanup(now_ts=now)
        client = await self._get_client()
        if client is None:
            return len(self._memory)
        try:
            return int(await client.zcard(self.key))
        except Exception:
            return 0

    async def pop_top(
        self,
        *,
        exclude_symbols: Iterable[str] = (),
        now_ts: float | None = None,
    ) -> dict[str, Any] | None:
        """Remove and return the highest-conviction fresh order, or ``None``."""
        now = float(now_ts if now_ts is not None else time.time())
        excluded = {
            str(sym).strip().upper() for sym in exclude_symbols if str(sym).strip()
        }
        await self.cleanup(now_ts=now)
        client = await self._get_client()
        if client is None:
            ranked = sorted(
                self._memory.items(),
                key=lambda item: f(item[1].get("conviction"), 0.0),
                reverse=True,
            )
            for symbol, payload in ranked:
                if symbol in excluded:
                    continue
                self._memory.pop(symbol, None)
                return self._decorate(payload, now)
            return None

        try:
            symbols = await client.zrevrange(self.key, 0, max(self.max_depth * 3, 10))
            for symbol in symbols:
                if str(symbol).strip().upper() in excluded:
                    continue
                raw = await client.hget(self.payload_key, symbol)
                if not raw:
                    await client.zrem(self.key, symbol)
                    continue
                try:
                    payload = json.loads(raw)
                except Exception:
                    await client.zrem(self.key, symbol)
                    await client.hdel(self.payload_key, symbol)
                    continue
                if f(payload.get("expires_at"), now) <= now:
                    await client.zrem(self.key, symbol)
                    await client.hdel(self.payload_key, symbol)
                    continue
                pipe = client.pipeline()
                pipe.zrem(self.key, symbol)
                pipe.hdel(self.payload_key, symbol)
                await pipe.execute()
                return self._decorate(payload, now)
        except Exception as exc:
            logger.debug("ORDER_LIST_QUEUE | pop failed: %s", exc)
        return None

    async def clear(self) -> None:
        self._memory.clear()
        client = await self._get_client()
        if client is None:
            return
        try:
            await client.delete(self.key, self.payload_key)
        except Exception:
            pass


def resolve_order_list_state_path() -> Path:
    import os

    raw = os.getenv("ORDER_LIST_STATE_PATH", "").strip()
    if raw:
        return Path(raw)
    if Path("/app/data").exists():
        return Path("/app/data/order_list_state.json")
    return Path(__file__).resolve().parent.parent / "data" / "order_list_state.json"
