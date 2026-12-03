"""Per-broker slot tracking and immediate close-to-rescan replenishment."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Iterable, Mapping
import urllib.parse

import httpx

logger = logging.getLogger(__name__)

ACTIVE_BROKERS = ("binance", "bybit", "okx")
_LIVE_COUNT_CACHE: dict[str, Any] = {"ts": 0.0, "counts": {}}
_LIVE_SNAPSHOT_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}}


def broker_open_counts(positions: Iterable[Any] | Mapping[str, Any]) -> dict[str, int]:
    """Count open positions grouped by broker."""
    if isinstance(positions, Mapping):
        positions = list(positions.values())
    counts: dict[str, int] = {}
    for pos in positions or []:
        if isinstance(pos, Mapping):
            broker = pos.get("exchange") or pos.get("broker") or ""
        else:
            broker = getattr(pos, "exchange", "") or getattr(pos, "broker", "")
        key = str(broker or "").strip().lower()
        if key:
            counts[key] = counts.get(key, 0) + 1
    return counts


def broker_open_symbols(positions: Iterable[Any] | Mapping[str, Any]) -> dict[str, set[str]]:
    if isinstance(positions, Mapping):
        positions = list(positions.values())
    out: dict[str, set[str]] = {}
    for pos in positions or []:
        if isinstance(pos, Mapping):
            broker = str(pos.get("exchange") or pos.get("broker") or "").lower()
            symbol = str(pos.get("symbol") or pos.get("perp_ticker") or "")
        else:
            broker = str(getattr(pos, "exchange", "") or getattr(pos, "broker", "")).lower()
            symbol = str(getattr(pos, "symbol", "") or getattr(pos, "perp_ticker", ""))
        if broker and symbol:
            out.setdefault(broker, set()).add(symbol.upper())
    return out


def _live_positions_url(webhook_url: str) -> str:
    try:
        parts = urllib.parse.urlsplit(str(webhook_url or "").strip())
        if not parts.scheme or not parts.netloc:
            return ""
        return urllib.parse.urlunsplit(
            (parts.scheme, parts.netloc, "/internal/live-positions", "", "")
        )
    except Exception:
        return ""


async def fetch_live_snapshot(settings: Any, ttl_seconds: float = 5.0) -> dict[str, Any]:
    """Return live open positions, counts and balances for all brokers (cached)."""
    now = time.monotonic()
    cached = _LIVE_SNAPSHOT_CACHE.get("data") or {}
    if now - float(_LIVE_SNAPSHOT_CACHE.get("ts") or 0.0) < ttl_seconds and cached:
        return dict(cached)
    url = _live_positions_url(getattr(settings, "webhook_url", ""))
    secret = str(getattr(settings, "webhook_secret", "") or "")
    if not url or not secret:
        return dict(cached)
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, json={"secret": secret})
            resp.raise_for_status()
            data = resp.json()
        _LIVE_SNAPSHOT_CACHE["ts"] = now
        _LIVE_SNAPSHOT_CACHE["data"] = data
        counts = {
            str(k).lower(): int(v)
            for k, v in (data.get("counts") or {}).items()
            if str(k).lower() in set(ACTIVE_BROKERS)
        }
        _LIVE_COUNT_CACHE["ts"] = now
        _LIVE_COUNT_CACHE["counts"] = counts
        return dict(data)
    except Exception as exc:
        logger.debug(f"Live broker snapshot fetch failed: {exc}")
        return dict(cached)


async def fetch_live_broker_counts(settings: Any, ttl_seconds: float = 5.0) -> dict[str, int]:
    """Return live open-position counts for Binance/Bybit/OKX from the receiver."""
    now = time.monotonic()
    if now - float(_LIVE_COUNT_CACHE.get("ts") or 0.0) < ttl_seconds:
        return dict(_LIVE_COUNT_CACHE.get("counts") or {})
    await fetch_live_snapshot(settings, ttl_seconds=ttl_seconds)
    return dict(_LIVE_COUNT_CACHE.get("counts") or {})


class ReplenishTracker:
    """Track per-broker open slots and wake the scanner on any close."""

    def __init__(
        self,
        *,
        min_positions: int = 3,
        brokers: tuple[str, ...] = ACTIVE_BROKERS,
    ) -> None:
        self.min_positions = max(1, int(min_positions))
        self.brokers = tuple(brokers)
        self.event = asyncio.Event()
        self.last_counts: dict[str, int] = {}
        self.last_symbols: dict[str, set[str]] = {b: set() for b in self.brokers}
        self.last_live_counts: dict[str, int] = {}

    def observe(
        self,
        positions: Iterable[Any] | Mapping[str, Any],
        *,
        live_counts: Mapping[str, int] | None = None,
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Update per-broker counts. Returns ``(demo_counts, total_counts)``."""
        demo_counts = broker_open_counts(positions)
        demo_symbols = broker_open_symbols(positions)
        live = {str(k).lower(): int(v) for k, v in (live_counts or {}).items()}
        total: dict[str, int] = {}
        for broker in self.brokers:
            total[broker] = demo_counts.get(broker, 0) + live.get(broker, 0)

        for broker in self.brokers:
            cur = total.get(broker, 0)
            prev = self.last_counts.get(broker, 0)
            closed_symbols = self.last_symbols.get(broker, set()) - demo_symbols.get(broker, set())
            live_closed = max(0, self.last_live_counts.get(broker, 0) - live.get(broker, 0))
            if live_closed:
                closed_symbols = set(closed_symbols) | {"live_position"}
            if closed_symbols or cur < prev:
                closed_label = ",".join(sorted(closed_symbols)) if closed_symbols else "unknown"
                logger.warning(
                    "POSITION_CLOSED_REPLENISH | Broker=%s | Closed=%s | OpenNow=%d/%d",
                    broker,
                    closed_label,
                    cur,
                    self.min_positions,
                )
                self.event.set()
            if cur < self.min_positions and prev >= self.min_positions:
                self.event.set()

        self.last_counts = total
        self.last_symbols = {b: set(demo_symbols.get(b, set())) for b in self.brokers}
        self.last_live_counts = live
        return demo_counts, total

    def short_brokers(self, total_counts: Mapping[str, int]) -> list[str]:
        return [b for b in self.brokers if int(total_counts.get(b, 0)) < self.min_positions]

    async def wait_for_replenish(self, timeout: float) -> bool:
        """Wait for a close event, or the normal timeout. Always clears the event."""
        try:
            await asyncio.wait_for(self.event.wait(), timeout=max(0.0, timeout))
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            self.event.clear()
