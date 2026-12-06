"""Engine-side Redis Streams queue producer for parallel strategy nodes.

STRICT PIPELINE RULE: strategy nodes NEVER call brokers or webhooks directly.
Each validated setup is pushed into the shared Redis Streams queue
(``stream:orders:{broker}``) with the exact field contract the receiver's
``core/queue_worker.py`` consumes, and the Redis Queue Worker is the single
sequential gatekeeper that dispatches to ``/webhook/{broker}``.

Field contract (mirrors receiver ``core/redis_client.enqueue_order``):
  broker, request_id, request_path=/webhook/{broker}, account_mode=live,
  symbol_hint, ip, provided_fp, enqueued_at, expires_at_ts (TTL 180s),
  queue_state=QUEUED, retry_count, payload(JSON).

The JSON ``payload`` carries the full setup: ``signal_id`` (UUID),
``idempotency_key`` (``lg:{broker}:{symbol}:{side}:{candle_ts_bucket}``),
``origin=lg``, ``strategy={strategy_id}``, ``mode=LIVE``, ``symbol``,
``side``, ``leverage=5``, ``margin_usdt`` (5.0-6.0), ``sl_roi_pct`` /
``tp1_roi_pct`` / ``tp2_roi_pct``, price levels for the reduce_only
brackets, ``setup_reference_price``, ``max_price_drift_pct``.

Cross-node dedupe on the exact ``(broker, symbol)`` uses the same atomic
``SET NX EX`` lock keys the receiver releases after execution
(``lock:entry:{broker}:{symbol}``) plus the queue idempotency key
(``idemp:queue:{idempotency_key}``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

UTC3 = timezone(timedelta(hours=3))
ORDER_STREAM_PREFIX = "stream:orders"
ENTRY_LOCK_PREFIX = "lock:entry"
IDEMP_PREFIX = "idemp:queue"
DEFAULT_SIGNAL_TTL_SECONDS = 180.0
DEFAULT_ENTRY_LOCK_TTL_SECONDS = 180.0
DEFAULT_DRIFT_PCT = 0.60


def _utc3_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.astimezone(UTC3).isoformat(timespec="seconds")


def order_stream_name(broker: str) -> str:
    return f"{ORDER_STREAM_PREFIX}:{str(broker).strip().lower()}"


def candle_ts_bucket(now_ms: int, bucket_seconds: int = 60) -> int:
    return (int(now_ms) // 1000) // max(1, bucket_seconds) * max(1, bucket_seconds)


def build_idempotency_key(broker: str, symbol: str, side: str, now_ms: int) -> str:
    return (
        f"lg:{str(broker).strip().lower()}:{str(symbol).strip().upper()}:"
        f"{str(side).strip().upper()}:{candle_ts_bucket(now_ms)}"
    )


class RedisQueueProducer:
    """Async Redis producer. Gracefully degrades to no-op when Redis is down
    (nodes log a warning and keep scanning; nothing is dispatched directly)."""

    def __init__(self, url: str | None = None) -> None:
        self.url = (url or os.getenv("REDIS_URL", "") or "").strip() or "redis://trade_redis:6379/0"
        self._client: Any | None = None
        self._lock = asyncio.Lock()

    async def _redis(self) -> Any | None:
        async with self._lock:
            if self._client is None:
                try:
                    import redis.asyncio as aioredis

                    self._client = aioredis.from_url(
                        self.url, decode_responses=True, socket_timeout=5.0
                    )
                    await self._client.ping()
                except Exception as exc:
                    self._client = None
                    logger.warning("REDIS_PRODUCER_UNAVAILABLE | %s", exc)
                    return None
            return self._client

    async def claim_entry_lock(
        self, broker: str, symbol: str, *, ttl_seconds: float = DEFAULT_ENTRY_LOCK_TTL_SECONDS
    ) -> bool:
        """Atomic cross-node dedupe on the exact (broker, symbol)."""
        r = await self._redis()
        if r is None:
            return False
        try:
            key = f"{ENTRY_LOCK_PREFIX}:{str(broker).strip().lower()}:{str(symbol).strip().upper()}"
            return bool(await r.set(key, "lg-parallel-node", ex=max(10, int(ttl_seconds)), nx=True))
        except Exception as exc:
            logger.warning("REDIS_ENTRY_LOCK_FAILED | %s %s | %s", broker, symbol, exc)
            return False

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
        margin_usdt: float = 5.5,
        leverage: int = 5,
        max_price_drift_pct: float = DEFAULT_DRIFT_PCT,
        ttl_seconds: float = DEFAULT_SIGNAL_TTL_SECONDS,
        account_mode: str = "live",
        candle_close_ts_ms: int | None = None,
        candle_close_price: float | None = None,
        market_cap_usd: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """XADD one validated setup for the queue worker to dispatch serially."""
        ts = float(now if now is not None else time.time())
        now_ms = int(ts * 1000)
        b = str(broker).strip().lower()
        sym = str(symbol).strip().upper()
        side_u = str(side).strip().upper()
        signal_id = str(uuid.uuid4())
        idem = build_idempotency_key(b, sym, side_u, now_ms)
        try:
            from services.strategy_labels import strategy_display_label

            strategy_label = strategy_display_label(strategy_id)
        except Exception:
            strategy_label = str(strategy_id or "").upper()

        if not await self.claim_entry_lock(b, sym):
            return {
                "enqueued": False,
                "reason": "duplicate_broker_symbol_lock",
                "signal_id": signal_id,
                "idempotency_key": idem,
            }

        r = await self._redis()
        if r is None:
            return {
                "enqueued": False,
                "reason": "redis_unavailable",
                "signal_id": signal_id,
                "idempotency_key": idem,
            }

        payload = {
            "signal_id": signal_id,
            "idempotency_key": idem,
            "origin": "lg",
            "source": "LANGGRAPH",
            "source_detail": "parallel_scalp_node",
            "strategy_id": strategy_id,
            "strategy": strategy_label,
            "strategy_label": strategy_label,
            "strategy_detail": str(strategy_id),
            "mode": "LIVE",
            "broker": b,
            "symbol": sym,
            "side": side_u,
            "order_type": "LIMIT",
            "post_only": False,
            "allow_market_fallback": True,
            "limit_price": float(entry_price),
            "entry": float(entry_price),
            "sl": float(sl_price),
            "tp1": float(tp1_price),
            "tp2": float(tp2_price) if tp2_price else None,
            "tp1_close_pct": 1.0,
            "tp2_close_pct": 0.0,
            "leverage": int(leverage),
            "margin_usdt": float(margin_usdt),
            "sl_roi_pct": float(sl_roi_pct),
            "tp1_roi_pct": float(tp1_roi_pct),
            "tp2_roi_pct": float(tp2_roi_pct),
            "setup_reference_price": float(entry_price),
            "max_price_drift_pct": float(max_price_drift_pct),
            # Market-cap proof required by the receiver's engine-entry gate
            # (> $500M floor); the node resolves it from CoinGecko cache.
            "market_cap_usd": float(market_cap_usd) if market_cap_usd else None,
            # Closed-candle metadata required by the receiver's 5m freshness
            # guard (REJECTED_STALE_5M_SIGNAL / missing_5m_candle_metadata).
            "candle_close_ts": int(candle_close_ts_ms) if candle_close_ts_ms else int(ts * 1000),
            "candle_close": float(candle_close_price if candle_close_price is not None else entry_price),
            "breakout_candle_close_ts": int(candle_close_ts_ms) if candle_close_ts_ms else int(ts * 1000),
            "breakout_close": float(candle_close_price if candle_close_price is not None else entry_price),
            "signal_candle_close_ts": int(candle_close_ts_ms) if candle_close_ts_ms else int(ts * 1000),
            "signal_close": float(candle_close_price if candle_close_price is not None else entry_price),
            "reduce_only_exits": True,
            "enqueued_at_utc3": _utc3_iso(ts),
            "expires_at_utc3": _utc3_iso(ts + ttl_seconds),
        }

        fields = {
            "broker": b,
            "request_id": signal_id,
            "request_path": f"/webhook/{b}",
            "account_mode": str(account_mode).strip().lower() or "live",
            "symbol_hint": sym,
            "ip": "parallel-scalp-engine",
            "provided_fp": "lg",
            "enqueued_at": f"{ts:.6f}",
            "expires_at_ts": f"{ts + float(ttl_seconds):.6f}",
            "queue_state": "QUEUED",
            "retry_count": "0",
            "payload": json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
        }
        try:
            claimed = await r.set(
                f"{IDEMP_PREFIX}:{idem}", "QUEUED", ex=max(10, int(ttl_seconds)), nx=True
            )
            if not claimed:
                return {
                    "enqueued": False,
                    "reason": "duplicate_idempotency_key",
                    "signal_id": signal_id,
                    "idempotency_key": idem,
                }
            msg_id = await r.xadd(order_stream_name(b), fields, maxlen=10000, approximate=True)
            logger.info(
                "REDIS_SCALP_ENQUEUE | Strategy=%s | Broker=%s | Symbol=%s | Side=%s | "
                "RefPx=%.8g | TTL=%.0fs | MsgID=%s",
                strategy_id, b, sym, side_u, float(entry_price), float(ttl_seconds), msg_id,
            )
            return {
                "enqueued": True,
                "reason": "ok",
                "signal_id": signal_id,
                "idempotency_key": idem,
                "stream_msg_id": str(msg_id),
            }
        except Exception as exc:
            logger.warning("REDIS_SCALP_ENQUEUE_FAILED | %s %s %s | %s", strategy_id, b, sym, exc)
            return {
                "enqueued": False,
                "reason": f"redis_error:{exc}",
                "signal_id": signal_id,
                "idempotency_key": idem,
            }

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None


_producer: RedisQueueProducer | None = None


def get_queue_producer() -> RedisQueueProducer:
    global _producer
    if _producer is None:
        _producer = RedisQueueProducer()
    return _producer
