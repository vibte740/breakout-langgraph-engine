"""Pure in-memory ready-order queue (replaces external Redis queue)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from config.settings import get_settings
from services.order_utils import f

DEFAULT_QUEUE_KEY = "inmemory:order_list_queue"
DEFAULT_MAX_DEPTH = 16
DEFAULT_TTL_SECONDS = 45.0


class OrderListQueue:
    """Prioritised, duplicate-free, self-expiring in-memory ready-order queue."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        client: Any | None = None,
        key: str | None = None,
        max_depth: int | None = None,
        ttl_seconds: float | None = None,
        use_memory: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.key = key or DEFAULT_QUEUE_KEY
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
        self._client = None
        self.use_memory = True
        self._memory: dict[str, dict[str, Any]] = {}

    async def close(self) -> None:
        self._memory.clear()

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
        item["queue_mode"] = "in-memory"
        item["age_sec"] = round(max(0.0, now - f(item.get("created_at"), now)), 1)
        item["expires_in"] = round(f(item.get("expires_at"), now) - now, 1)
        return item

    async def put(self, order: Mapping[str, Any], *, now_ts: float | None = None) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        payload = self._normalise(order, now, self.ttl_seconds)
        symbol = payload["symbol"]
        if not symbol:
            raise ValueError("order_list queue item requires a symbol")
        self._memory[symbol] = payload
        await self._trim_memory()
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

    async def cleanup(self, *, now_ts: float | None = None) -> int:
        now = float(now_ts if now_ts is not None else time.time())
        expired = [
            sym
            for sym, payload in self._memory.items()
            if f(payload.get("expires_at"), now) <= now
        ]
        for sym in expired:
            self._memory.pop(sym, None)
        return len(expired)

    async def snapshot(
        self, *, limit: int | None = None, now_ts: float | None = None
    ) -> list[dict[str, Any]]:
        now = float(now_ts if now_ts is not None else time.time())
        await self.cleanup(now_ts=now)
        depth = self.max_depth if limit is None else max(1, int(limit))
        ranked = sorted(
            self._memory.values(),
            key=lambda item: f(item.get("conviction"), 0.0),
            reverse=True,
        )
        return [self._decorate(item, now) for item in ranked[:depth]]

    async def depth(self, *, now_ts: float | None = None) -> int:
        now = float(now_ts if now_ts is not None else time.time())
        await self.cleanup(now_ts=now)
        return len(self._memory)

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

    async def clear(self) -> None:
        self._memory.clear()


def resolve_order_list_state_path() -> Path:
    import os

    raw = os.getenv("ORDER_LIST_STATE_PATH", "").strip()
    if raw:
        return Path(raw)
    if Path("/app/data").exists():
        return Path("/app/data/order_list_state.json")
    return Path(__file__).resolve().parent.parent / "data" / "order_list_state.json"
