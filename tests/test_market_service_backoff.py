"""Rate-limit backoff / pacing tests for the market data service."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from services.market_service import (
    PACE_CONCURRENCY,
    RATE_LIMIT_BACKOFF_SECONDS,
    MarketService,
)


class _BoomClient:
    def __init__(self, message: str = "binance 418 I'm a teapot"):
        self.message = message
        self.calls = 0

    async def fetch_tickers(self):
        self.calls += 1
        raise Exception(self.message)


def test_semaphore_is_bounded_to_two_concurrent_requests():
    svc = MarketService(settings=SimpleNamespace())
    assert PACE_CONCURRENCY == 2
    assert svc._semaphore._value == 2


def test_418_arms_backoff_and_skips_the_client():
    svc = MarketService(settings=SimpleNamespace())
    client = _BoomClient()
    svc._exchanges["binance"] = client

    svc.arm_backoff(
        "binance",
        Exception("binance 418 I'm a teapot banned until 9999999999999"),
    )
    assert svc.is_backing_off("binance") is True
    assert svc.backoff_remaining("binance") > 0

    # While backing off, no REST call is attempted (no retry storms).
    result = asyncio.run(svc.fetch_tickers("binance"))
    assert result == {}
    assert client.calls == 0


def test_client_418_arms_exchange_backoff_after_single_call():
    svc = MarketService(settings=SimpleNamespace())
    client = _BoomClient()
    svc._exchanges["binance"] = client

    result = asyncio.run(svc.fetch_tickers("binance"))

    assert result == {}
    assert client.calls == 1
    assert svc.is_backing_off("binance") is True
    # Default cooldown is at least two minutes.
    assert svc.backoff_remaining("binance") >= RATE_LIMIT_BACKOFF_SECONDS - 1.0


def test_429_retry_after_is_honoured():
    svc = MarketService(settings=SimpleNamespace())
    svc.arm_backoff("bybit", Exception("429 Too Many Requests Retry-After: 45"))
    remaining = svc.backoff_remaining("bybit")
    # At least the advertised Retry-After, capped by the default safety window.
    assert remaining >= 45.0
    assert remaining <= RATE_LIMIT_BACKOFF_SECONDS + 1.0
