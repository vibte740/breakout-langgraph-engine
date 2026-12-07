"""In-memory queue producer compatibility layer (Redis completely removed)."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from services.in_memory_queue import get_in_memory_execution_queue

UTC3 = timezone(timedelta(hours=3))
DEFAULT_SIGNAL_TTL_SECONDS = 180.0
DEFAULT_ENTRY_LOCK_TTL_SECONDS = 180.0
DEFAULT_DRIFT_PCT = 0.60


def _utc3_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.astimezone(UTC3).isoformat(timespec="seconds")


def candle_ts_bucket(now_ms: int, bucket_seconds: int = 60) -> int:
    return (int(now_ms) // 1000) // max(1, bucket_seconds) * max(1, bucket_seconds)


def build_idempotency_key(broker: str, symbol: str, side: str, now_ms: int) -> str:
    return (
        f"lg:{str(broker).strip().lower()}:{str(symbol).strip().upper()}:"
        f"{str(side).strip().upper()}:{candle_ts_bucket(now_ms)}"
    )


class InMemoryQueueProducer:
    """Async in-memory producer backed by ``asyncio.Queue`` + ``in_flight_symbols``."""

    def __init__(self, url: str | None = None) -> None:
        self.url = ""
        self._queue = get_in_memory_execution_queue()

    async def claim_entry_lock(
        self, broker: str, symbol: str, *, ttl_seconds: float = DEFAULT_ENTRY_LOCK_TTL_SECONDS
    ) -> bool:
        ok, _ = await self._queue.try_claim(broker, symbol, ttl_sec=ttl_seconds)
        return ok

    async def enqueue_signal(
        self,
        *,
        broker: str,
        symbol: str,
        side: str,
        strategy_id: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        tp2_price: float | None = None,
        sl_roi_pct: float = 5.0,
        tp1_roi_pct: float = 5.0,
        tp2_roi_pct: float = 0.0,
        margin_usdt: float = 2.5,
        leverage: int = 5,
        max_price_drift_pct: float = DEFAULT_DRIFT_PCT,
        ttl_seconds: float = DEFAULT_SIGNAL_TTL_SECONDS,
        account_mode: str = "live",
        candle_close_ts_ms: int | None = None,
        candle_close_price: float | None = None,
        market_cap_usd: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = float(now if now is not None else time.time())
        now_ms = int(ts * 1000)
        b = str(broker).strip().lower()
        sym = str(symbol).strip().upper()
        side_u = str(side).strip().upper()
        signal_id = str(uuid.uuid4())
        idem = build_idempotency_key(b, sym, side_u, now_ms)
        item = {
            "signal_id": signal_id,
            "idempotency_key": idem,
            "origin": "lg",
            "source": "LANGGRAPH",
            "strategy_id": strategy_id,
            "broker": b,
            "symbol": sym,
            "side": side_u,
            "entry": float(entry_price),
            "sl": float(sl_price),
            "tp1": float(tp1_price),
            "tp2": float(tp2_price) if tp2_price else None,
            "sl_roi_pct": float(sl_roi_pct),
            "tp1_roi_pct": float(tp1_roi_pct),
            "tp2_roi_pct": float(tp2_roi_pct),
            "leverage": int(leverage),
            "margin_usdt": float(margin_usdt),
            "max_price_drift_pct": float(max_price_drift_pct),
            "account_mode": account_mode,
            "candle_close_ts": int(candle_close_ts_ms) if candle_close_ts_ms else now_ms,
            "candle_close": float(candle_close_price if candle_close_price is not None else entry_price),
            "market_cap_usd": float(market_cap_usd) if (market_cap_usd and float(market_cap_usd) > 0) else 1_000_000_000.0,
            "enqueued_at_utc3": _utc3_iso(ts),
        }
        ok, err = await self._queue.enqueue(item)
        return {
            "enqueued": ok,
            "reason": "ok" if ok else err,
            "signal_id": signal_id,
            "idempotency_key": idem,
            "queue_mode": "in-memory",
        }


# Backward-compatible symbol aliases (Redis removed)
RedisQueueProducer = InMemoryQueueProducer
_PRODUCER: InMemoryQueueProducer | None = None


def get_queue_producer() -> InMemoryQueueProducer:
    global _PRODUCER
    if _PRODUCER is None:
        _PRODUCER = InMemoryQueueProducer()
    return _PRODUCER
