"""CCXT async market data service for fetching trending pairs and OHLCV.

Public REST is aggressively throttled and cached so Binance's ``418``/``429``
IP bans cannot snowball: at most ``PACE_CONCURRENCY`` in-flight requests per
pace, a 0.35s gap between calls, a 30s ticker cache, short OHLCV TTLs, and an
exchange-wide backoff that serves stale cache instead of retrying.
"""
import asyncio
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from typing import Any

import ccxt.async_support as ccxt
import pandas as pd

from config.settings import get_settings

logger = logging.getLogger(__name__)

TICKER_TTL_SECONDS = 30.0
PACE_CONCURRENCY = max(1, int(os.getenv("MARKET_PACE_CONCURRENCY", "6") or 6))
PACE_SECONDS = max(0.05, float(os.getenv("MARKET_PACE_SECONDS", "0.12") or 0.12))
RATE_LIMIT_BACKOFF_SECONDS = 120.0
OHLCV_REQUEST_TIMEOUT_SECONDS = float(os.getenv("OHLCV_REQUEST_TIMEOUT_SECONDS", "12") or 12.0)
OHLCV_TTL_SECONDS = {
    "1m": 25.0,
    "3m": 25.0,
    "5m": 30.0,
    "15m": 60.0,
    "30m": 90.0,
    "1h": 120.0,
    "4h": 300.0,
    "1d": 600.0,
}


def _looks_rate_limited(exc: BaseException | str) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("418", "429", "-1003", "too many requests", "rate limit", "banned")
    )


class MarketService:
    """Async CCXT wrapper for market data fetching."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self._exchange: ccxt.Exchange | None = None
        self._exchanges: dict[str, ccxt.Exchange] = {}
        self._markets_loaded = False
        self._semaphore = asyncio.Semaphore(PACE_CONCURRENCY)
        self._pace_locks: dict[str, asyncio.Lock] = {}
        self._last_call_ts: dict[str, float] = {}
        self._backoff_until: dict[str, float] = {}
        self._init_attempt_ts: dict[str, float] = {}
        self._ticker_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._ohlcv_cache: dict[tuple[str, str, str], tuple[float, list[list[float]]]] = {}
        self._inflight_ohlcv: dict[tuple[str, str, str], asyncio.Task[list[list[float]]]] = {}

    # ------------------------------------------------------------------
    # Rate-limit / pacing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _now() -> float:
        return time.monotonic()

    def is_backing_off(self, exchange_id: str) -> bool:
        return self._now() < self._backoff_until.get(exchange_id, 0.0)

    def backoff_remaining(self, exchange_id: str) -> float:
        return max(0.0, self._backoff_until.get(exchange_id, 0.0) - self._now())

    def arm_backoff(self, exchange_id: str, exc: BaseException | str) -> float:
        """Pause an exchange's public REST after 418/429. Returns seconds armed."""
        msg = str(exc)
        until = self._now() + RATE_LIMIT_BACKOFF_SECONDS
        # Binance: "banned until 1796333573940"
        match = re.search(r"banned\s+until\s+(\d{10,13})", msg, re.IGNORECASE)
        if match:
            raw = float(match.group(1))
            if raw > 1e12:
                raw /= 1000.0
            until = max(until, self._now() + max(0.0, raw - time.time()))
        # Standard Retry-After honouring (seconds), capped at 10 minutes.
        retry = re.search(r"retry[-_ ]?after[^0-9]*(\d+)", msg, re.IGNORECASE)
        if retry:
            until = max(until, self._now() + min(600.0, float(retry.group(1))))
        if until > self._backoff_until.get(exchange_id, 0.0):
            self._backoff_until[exchange_id] = until
            logger.warning(
                "RATE_LIMIT_BACKOFF | %s public REST paused for %.0fs | %s",
                exchange_id,
                until - self._now(),
                msg[:200],
            )
        return max(0.0, until - self._now())

    async def _pace(self, exchange_id: str) -> None:
        """Serialize calls per exchange with a minimum 0.35s gap."""
        lock = self._pace_locks.setdefault(exchange_id, asyncio.Lock())
        async with lock:
            elapsed = self._now() - self._last_call_ts.get(exchange_id, 0.0)
            if elapsed < PACE_SECONDS:
                await asyncio.sleep(PACE_SECONDS - elapsed)
            self._last_call_ts[exchange_id] = self._now()

    def _cached_ohlcv(self, key: tuple[str, str, str]) -> tuple[float, list[list[float]]] | None:
        return self._ohlcv_cache.get(key)

    async def _ensure_exchange(self, exchange_id: str) -> None:
        """Retry a failed exchange init at most once a minute, outside bans."""
        if exchange_id in self._exchanges or self.is_backing_off(exchange_id):
            return
        now = self._now()
        if now - self._init_attempt_ts.get(exchange_id, 0.0) < 60.0:
            return
        self._init_attempt_ts[exchange_id] = now
        client = self._build_exchange_client(exchange_id)
        try:
            await client.load_markets()
            self._exchanges[exchange_id] = client
            if self._exchange is None:
                self._exchange = client
            self._markets_loaded = True
            logger.info(
                "Re-initialized %s after rate-limit pause (markets=%d)",
                exchange_id,
                len(client.markets),
            )
        except Exception as exc:
            if _looks_rate_limited(exc):
                self.arm_backoff(exchange_id, exc)
            try:
                await client.close()
            except Exception:
                pass

    async def fetch_tickers(self, exchange_id: str) -> dict[str, Any]:
        """Batched full-market tickers with a 30s cache and backoff guard."""
        await self._ensure_exchange(exchange_id)
        client = self._exchanges.get(exchange_id)
        if client is None:
            return {}
        now = self._now()
        cached = self._ticker_cache.get(exchange_id)
        if cached and now - cached[0] < TICKER_TTL_SECONDS:
            return cached[1]
        if self.is_backing_off(exchange_id):
            return cached[1] if cached else {}
        async with self._semaphore:
            await self._pace(exchange_id)
            try:
                tickers = await client.fetch_tickers()
            except Exception as exc:
                if _looks_rate_limited(exc):
                    self.arm_backoff(exchange_id, exc)
                else:
                    logger.warning("%s: failed to fetch tickers: %s", exchange_id, exc)
                return cached[1] if cached else {}
        self._ticker_cache[exchange_id] = (now, tickers or {})
        return tickers or {}

    async def __aenter__(self):
        await self._init_exchange()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    def _build_exchange_client(self, exchange_id: str) -> ccxt.Exchange:
        """Build a CCXT async client for a given exchange with demo/sandbox config."""
        exchange_class = getattr(ccxt, exchange_id)
        use_sandbox = self.settings.demo_only or self.settings.exchange_sandbox

        creds: dict[str, Any] = {
            "enableRateLimit": True,
            "options": {"defaultType": self.settings.exchange_market_type},
        }
        # Demo credentials are only valid against sandbox endpoints.  When the
        # engine runs in LIVE market-data mode, sending DEMO keys to the live
        # host fails init (-2008/-50101) and collapses the whole universe to 0.
        # Public OHLCV/ticker data needs no keys, so omit them unless a generic
        # production key is explicitly configured.
        if use_sandbox:
            if exchange_id == "binance":
                if self.settings.binance_demo_api_key:
                    creds["apiKey"] = self.settings.binance_demo_api_key
                    creds["secret"] = self.settings.binance_demo_api_secret
            elif exchange_id == "bybit":
                if self.settings.bybit_demo_api_key:
                    creds["apiKey"] = self.settings.bybit_demo_api_key
                    creds["secret"] = self.settings.bybit_demo_api_secret
            elif exchange_id == "okx":
                if self.settings.okx_demo_api_key:
                    creds["apiKey"] = self.settings.okx_demo_api_key
                    creds["secret"] = self.settings.okx_demo_api_secret
                    creds["password"] = self.settings.okx_demo_passphrase
        else:
            _key = str(self.settings.exchange_api_key or "").strip()
            _secret = str(self.settings.exchange_api_secret or "").strip()
            if (
                _key
                and _secret
                and _key.upper() not in {"EXCHANGE_API_KEY", "YOUR_API_KEY"}
            ):
                creds["apiKey"] = _key
                creds["secret"] = _secret
                if self.settings.exchange_password:
                    creds["password"] = self.settings.exchange_password

        client = exchange_class(creds)
        if use_sandbox:
            try:
                client.set_sandbox_mode(True)
            except Exception as e:
                logger.warning(f"{exchange_id}: set_sandbox_mode failed: {e}")
            if exchange_id == "okx":
                client.headers = {**(client.headers or {}), "x-simulated-trading": "1"}
            elif exchange_id == "bybit":
                def _rewrite_demo(obj: Any) -> Any:
                    if isinstance(obj, str):
                        return obj.replace("testnet", "demo")
                    if isinstance(obj, dict):
                        return {k: _rewrite_demo(v) for k, v in obj.items()}
                    return obj
                client.urls = _rewrite_demo(client.urls)
                client.has["fetchCurrencies"] = False
        return client

    async def _init_exchange(self) -> None:
        """Initialize CCXT exchange instances for all enabled exchanges."""
        enabled = self.settings.get_enabled_exchanges() or [self.settings.exchange_id]

        async def _load_one(ex_id: str) -> tuple[str, ccxt.Exchange | None]:
            client = self._build_exchange_client(ex_id)
            try:
                await client.load_markets()
                logger.info(f"Initialized {ex_id} ({self.settings.exchange_market_type}, markets={len(client.markets)})")
                return ex_id, client
            except Exception as e:
                if _looks_rate_limited(e):
                    # Remember the ban window so a background re-init never
                    # retries into it and extends the IP ban.
                    self.arm_backoff(ex_id, e)
                logger.warning(f"Failed to initialize {ex_id}: {e}")
                try:
                    await client.close()
                except Exception:
                    pass
                return ex_id, None

        results = await asyncio.gather(*[_load_one(ex_id) for ex_id in enabled])
        self._exchanges = {ex_id: client for ex_id, client in results if client is not None}
        self._init_attempt_ts = {ex_id: self._now() for ex_id in enabled}
        if self._exchanges:
            first_key = next(iter(self._exchanges))
            self._exchange = self._exchanges[first_key]
            self._markets_loaded = True
        else:
            logger.error("No exchanges could be initialized")

    async def close(self) -> None:
        """Close all exchange connections."""
        for ex_id, client in list(self._exchanges.items()):
            try:
                await client.close()
            except Exception as e:
                logger.warning(f"Error closing {ex_id}: {e}")
        self._exchanges.clear()
        self._exchange = None
        self._markets_loaded = False

    @asynccontextmanager
    async def _rate_limited(self):
        """Context manager for rate-limited requests."""
        async with self._semaphore:
            yield

    async def fetch_top_trending_usdt_pairs(self, limit: int = 20) -> list[str]:
        """
        Fetch top trending USDT perpetual pairs by 24h volume across enabled exchanges.
        Returns list of symbols (e.g., ['BTC/USDT', 'ETH/USDT', ...]).
        """
        if not self._exchanges:
            return []

        best_volumes: dict[str, float] = {}

        async def _fetch_ex_tickers(ex_id: str, client: ccxt.Exchange) -> None:
            tickers = await self.fetch_tickers(ex_id)
            for symbol, ticker in (tickers or {}).items():
                if not symbol.endswith("/USDT") and not symbol.endswith("USDT") and not symbol.endswith(":USDT"):
                    continue
                norm_sym = symbol.split(":")[0]
                volume_24h = ticker.get("quoteVolume") or ticker.get("baseVolume") or 0
                if volume_24h and volume_24h >= self.settings.min_24h_volume_usd:
                    if volume_24h > best_volumes.get(norm_sym, 0):
                        best_volumes[norm_sym] = float(volume_24h)

        await asyncio.gather(*[_fetch_ex_tickers(k, v) for k, v in self._exchanges.items()])

        sorted_pairs = sorted(best_volumes.items(), key=lambda x: x[1], reverse=True)
        top_symbols = [s[0] for s in sorted_pairs[:limit]]
        logger.info(f"Selected top {len(top_symbols)} trending USDT pairs across {list(self._exchanges.keys())}")
        return top_symbols

    def _order_exchange_ids(self, preferred: str | None = None) -> list[str]:
        out: list[str] = []
        pref = str(preferred or "").strip().lower()
        if pref and pref in self._exchanges:
            out.append(pref)
        for ex_id in (self.settings.get_enabled_exchanges() or []):
            if ex_id in self._exchanges and ex_id not in out:
                out.append(ex_id)
        for ex_id in self._exchanges:
            if ex_id not in out:
                out.append(ex_id)
        return out

    @staticmethod
    def _resolve_client_symbol(client: ccxt.Exchange, symbol: str) -> str | None:
        """Resolve a raw ticker (``BTCUSDT``) or unified symbol for one exchange."""
        raw = str(symbol or "").strip()
        if not raw:
            return None
        markets = getattr(client, "markets", None) or {}
        variants: list[str] = []
        upper = raw.upper()
        if "/" in raw or ":" in raw:
            variants.append(raw)
        elif upper.endswith("USDT") and len(upper) > 4:
            base = upper[:-4]
            variants.extend([f"{base}/USDT:USDT", f"{base}/USDT", raw])
        else:
            variants.append(raw)
        for candidate in variants:
            if candidate in markets:
                return candidate
        # Some exchanges expose a different unified quote/settle pair; fall
        # back to the exchange's market id (BTCUSDT -> BTC/USDT:USDT).
        for market in markets.values():
            try:
                if str(market.get("id") or "").upper() == upper:
                    return str(market.get("symbol") or "") or None
            except Exception:
                continue
        return None

    def _iter_exchanges_for_symbol(
        self,
        symbol: str,
        exchange_id: str | None = None,
    ) -> list[tuple[str, ccxt.Exchange, str]]:
        """Return matching (exchange_id, client, resolved_symbol) candidates in priority order."""
        candidates: list[tuple[str, ccxt.Exchange, str]] = []
        for ex_id in self._order_exchange_ids(exchange_id):
            client = self._exchanges.get(ex_id)
            if client is None:
                continue
            resolved = self._resolve_client_symbol(client, symbol)
            if resolved:
                candidates.append((ex_id, client, resolved))
        return candidates

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 100,
        exchange_id: str | None = None,
    ) -> list[list[float]]:
        """Fetch OHLCV candles for a symbol, falling back across enabled exchanges.

        ``exchange_id`` pins the request to the coin's source broker so a
        BINANCE universe row is never silently served BYBIT candles.
        """
        preferred = str(exchange_id or "").strip().lower() or None
        # Attempt recovery of an exchange that failed its initial handshake
        # (e.g. a residual 418 ban at boot) without restarting the process.
        for ex_id in ([preferred] if preferred else []) + list(self.settings.get_enabled_exchanges() or []):
            if ex_id and ex_id not in self._exchanges:
                await self._ensure_exchange(ex_id)
        candidates = self._iter_exchanges_for_symbol(symbol, preferred)
        if not candidates and self._exchange:
            fallback_ex = next(iter(self._exchanges.keys()), self.settings.exchange_id)
            fallback_client = self._exchanges.get(fallback_ex) or self._exchange
            fallback_symbol = self._resolve_client_symbol(fallback_client, symbol) or symbol
            candidates = [(fallback_ex, fallback_client, fallback_symbol)]
        ttl = OHLCV_TTL_SECONDS.get(timeframe, 60.0)
        for ex_id, client, resolved_symbol in candidates:
            key = (ex_id, resolved_symbol, timeframe)
            cached = self._cached_ohlcv(key)
            now = self._now()
            if cached and now - cached[0] < ttl:
                return cached[1]
            if self.is_backing_off(ex_id):
                # Serve stale data rather than hammering a banned endpoint.
                if cached:
                    return cached[1]
                continue
            async def _fetch_and_cache() -> list[list[float]]:
                async with self._semaphore:
                    await self._pace(ex_id)
                    ohlcv = await asyncio.wait_for(
                        client.fetch_ohlcv(
                            symbol=resolved_symbol,
                            timeframe=timeframe,
                            limit=limit,
                        ),
                        timeout=OHLCV_REQUEST_TIMEOUT_SECONDS,
                    )
                if ohlcv:
                    self._ohlcv_cache[key] = (self._now(), ohlcv)
                return list(ohlcv or [])

            task = self._inflight_ohlcv.get(key)
            owns_task = False
            if task is None or task.done():
                task = asyncio.create_task(_fetch_and_cache())
                self._inflight_ohlcv[key] = task
                owns_task = True
            try:
                ohlcv = await task
                if ohlcv:
                    return ohlcv
            except asyncio.TimeoutError:
                logger.warning(
                    "OHLCV_TIMEOUT | %s %s %s on %s after %.1fs",
                    symbol, resolved_symbol, timeframe, ex_id,
                    OHLCV_REQUEST_TIMEOUT_SECONDS,
                )
                if cached:
                    return cached[1]
                continue
            except Exception as e:
                if _looks_rate_limited(e):
                    self.arm_backoff(ex_id, e)
                else:
                    logger.warning(
                        f"Failed to fetch OHLCV for {symbol} ({resolved_symbol}) "
                        f"{timeframe} on {ex_id}: {e}"
                    )
                if cached:
                    return cached[1]
                continue
            finally:
                if owns_task and self._inflight_ohlcv.get(key) is task:
                    self._inflight_ohlcv.pop(key, None)
        return []

    async def warm_1m_candles(
        self,
        pairs: list[tuple[str, str]] | list[str],
        *,
        limit: int = 35,
        concurrency: int = 6,
    ) -> int:
        """Warm 1m OHLCV cache immediately on startup to avoid warming gaps."""
        if not pairs or not self._exchanges:
            return 0
        sem = asyncio.Semaphore(max(1, int(concurrency)))
        default_ex = next(iter(self._exchanges.keys()), self.settings.exchange_id)
        norm_pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for item in pairs:
            if isinstance(item, tuple) and len(item) >= 2:
                ex_id, sym = str(item[0] or default_ex).strip().lower(), str(item[1] or "").strip().upper()
            else:
                ex_id, sym = default_ex, str(item or "").strip().upper()
            if sym and (ex_id, sym) not in seen:
                seen.add((ex_id, sym))
                norm_pairs.append((ex_id, sym))

        async def _warm_one(ex_id: str, sym: str) -> bool:
            async with sem:
                try:
                    rows = await asyncio.wait_for(
                        self.fetch_ohlcv(sym, "1m", limit=limit, exchange_id=ex_id),
                        timeout=8.0,
                    )
                    return bool(rows)
                except Exception:
                    return False

        results = await asyncio.gather(*[_warm_one(b, s) for b, s in norm_pairs], return_exceptions=True)
        warmed = sum(1 for r in results if r is True)
        logger.info("WARM_1M_CANDLES_COMPLETE | warmed=%d/%d", warmed, len(norm_pairs))
        return warmed

    async def fetch_last_price(
        self,
        symbol: str,
        exchange_id: str | None = None,
    ) -> float:
        """Return the exact live last/mark price for a symbol.

        The order_list consumer uses this at execution time so a queued setup is
        re-anchored to the market at that millisecond instead of a stale entry.
        """
        candidates = self._iter_exchanges_for_symbol(symbol, exchange_id)
        for ex_id, _client, resolved_symbol in candidates:
            tickers = await self.fetch_tickers(ex_id)
            ticker = (tickers or {}).get(resolved_symbol)
            if not isinstance(ticker, dict):
                continue
            for key in ("last", "mark", "close", "mid", "ask", "bid"):
                try:
                    price = float(ticker.get(key) or 0.0)
                except (TypeError, ValueError):
                    price = 0.0
                if price > 0:
                    return price
            bid = float(ticker.get("bid") or 0.0)
            ask = float(ticker.get("ask") or 0.0)
            if bid > 0 and ask > 0:
                return (bid + ask) / 2.0
        # Fallback: newest closed 1m candle close.
        try:
            rows = await self.fetch_ohlcv(symbol, "1m", 2, exchange_id=exchange_id)
            if rows:
                return float(rows[-1][4])
        except Exception:
            pass
        return 0.0

    async def fetch_spread_pct(
        self, symbol: str, market_type: str = "futures"
    ) -> float | None:
        """Best-effort top-of-book spread as a fraction of mid price."""
        candidates = self._iter_exchanges_for_symbol(symbol)
        for ex_id, client, resolved_symbol in candidates:
            tickers = await self.fetch_tickers(ex_id)
            ticker = (tickers or {}).get(resolved_symbol)
            if not ticker:
                continue
            try:
                bid = float(ticker.get("bid") or 0.0)
                ask = float(ticker.get("ask") or 0.0)
            except (TypeError, ValueError):
                continue
            if bid <= 0 or ask <= 0 or ask < bid:
                continue
            mid = (ask + bid) / 2.0
            if mid > 0:
                return (ask - bid) / mid
        return None

    async def fetch_top_of_book(
        self, symbol: str, exchange_id: str | None = None
    ) -> dict[str, Any] | None:
        """Return executable top-of-book bid/ask/mid/spread_pct or ``None`` if unavailable."""
        candidates = self._iter_exchanges_for_symbol(symbol, exchange_id)
        for ex_id, _client, resolved_symbol in candidates:
            tickers = await self.fetch_tickers(ex_id)
            ticker = (tickers or {}).get(resolved_symbol)
            if not isinstance(ticker, dict):
                continue
            try:
                bid = float(ticker.get("bid") or 0.0)
                ask = float(ticker.get("ask") or 0.0)
            except (TypeError, ValueError):
                continue
            if bid <= 0 or ask <= 0 or ask < bid:
                continue
            mid = (bid + ask) / 2.0
            if mid <= 0:
                continue
            return {
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "spread_pct": (ask - bid) / mid,
                "exchange": ex_id,
                "ts": time.time(),
            }
        return None

    async def fetch_multi_timeframe_ohlcv(
        self,
        symbol: str,
        primary_tf: str,
        confirm_tf: str,
        limit: int = 100,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Fetch OHLCV for both primary and confirmation timeframes concurrently."""
        primary_task = self.fetch_ohlcv(symbol, primary_tf, limit)
        confirm_task = self.fetch_ohlcv(symbol, confirm_tf, limit)
        primary, confirm = await asyncio.gather(primary_task, confirm_task)
        return primary, confirm

    async def fetch_all_market_data(
        self,
        symbols: list[str],
        primary_tf: str,
        confirm_tf: str | None = None,
        limit: int = 100,
    ) -> dict[str, tuple[list[list[float]], list[list[float]]]]:
        """Fetch OHLCV for multiple symbols concurrently.

        When `confirm_tf` is None only the primary timeframe is fetched, halving
        exchange calls for workflows that do not consume confirmation candles.
        """
        if confirm_tf is None:
            tasks = [self.fetch_ohlcv(sym, primary_tf, limit) for sym in symbols]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            data = {}
            for symbol, result in zip(symbols, results):
                if isinstance(result, Exception):
                    logger.error(f"Error fetching {symbol}: {result}")
                    data[symbol] = ([], [])
                else:
                    data[symbol] = (result, [])
            return data

        tasks = [
            self.fetch_multi_timeframe_ohlcv(sym, primary_tf, confirm_tf, limit)
            for sym in symbols
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        data = {}
        for symbol, result in zip(symbols, results):
            if isinstance(result, Exception):
                logger.error(f"Error fetching {symbol}: {result}")
                data[symbol] = ([], [])
            else:
                data[symbol] = result
        return data

    @staticmethod
    def ohlcv_to_dataframe(ohlcv: list[list[float]]) -> pd.DataFrame:
        """Convert CCXT OHLCV to pandas DataFrame."""
        if not ohlcv:
            return pd.DataFrame()
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        return df

    @staticmethod
    def calculate_indicators(
        df: pd.DataFrame,
        atr_period: int = 14,
        lookback: int = 20,
        closed_only: bool = False,
    ) -> dict[str, float]:
        """Calculate technical indicators from OHLCV DataFrame.

        `closed_only=True` drops the still-forming final candle so volume and
        breakout levels are comparable across scans. This is the difference
        between a partial-candle volume ratio of ~0.0 and a real 1.75x spike.
        """
        if df.empty:
            return {}
        if closed_only and len(df) > 1:
            df = df.iloc[:-1]
        if len(df) < max(atr_period, 50):
            return {}

        # ATR
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(atr_period).mean().iloc[-1]
        atr_pct = (atr / df["close"].iloc[-1]) * 100 if df["close"].iloc[-1] > 0 else 0

        # EMAs & MACD (12, 26, 9)
        ema_9_s = df["close"].ewm(span=9, adjust=False).mean()
        ema_20_s = df["close"].ewm(span=20, adjust=False).mean()
        ema_50_s = df["close"].ewm(span=50, adjust=False).mean() if len(df) >= 50 else ema_20_s
        ema_12_s = df["close"].ewm(span=12, adjust=False).mean()
        ema_26_s = df["close"].ewm(span=26, adjust=False).mean()
        macd_line = ema_12_s - ema_26_s
        macd_signal = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist_s = macd_line - macd_signal

        ema_9 = ema_9_s.iloc[-1]
        ema_20 = ema_20_s.iloc[-1]
        ema_50 = ema_50_s.iloc[-1]
        macd_hist = macd_hist_s.iloc[-1]
        macd_hist_prev = macd_hist_s.iloc[-2] if len(macd_hist_s) >= 2 else macd_hist

        # RSI
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-10)
        rsi = 100 - (100 / (1 + rs)).iloc[-1]

        # ADX (simplified)
        plus_dm = df["high"].diff()
        minus_dm = df["low"].shift() - df["low"]
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        tr_14 = true_range.rolling(14).sum()
        plus_di = 100 * (plus_dm.rolling(14).sum() / tr_14.replace(0, 1e-10))
        minus_di = 100 * (minus_dm.rolling(14).sum() / tr_14.replace(0, 1e-10))
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-10))
        adx = dx.rolling(14).mean().iloc[-1]

        # Volume average
        volume_avg_20 = df["volume"].rolling(20).mean().iloc[-1]
        volume_current = df["volume"].iloc[-1]

        # Donchian Channel (prior N bars) & recent 5m swing structure (prior 12 bars)
        donchian_high = df["high"].shift(1).rolling(lookback).max().iloc[-1]
        donchian_low = df["low"].shift(1).rolling(lookback).min().iloc[-1]
        if pd.isna(donchian_high) or pd.isna(donchian_low):
            donchian_high = df["high"].rolling(lookback).max().iloc[-1]
            donchian_low = df["low"].rolling(lookback).min().iloc[-1]
        donchian_mid = (donchian_high + donchian_low) / 2

        swing_window = min(12, max(2, len(df) - 1))
        swing_high_5m = df["high"].iloc[-(swing_window + 1):-1].max()
        swing_low_5m = df["low"].iloc[-(swing_window + 1):-1].min()

        return {
            "atr": float(atr) if not pd.isna(atr) else 0.0,
            "atr_pct": float(atr_pct) if not pd.isna(atr_pct) else 0.0,
            "ema_9": float(ema_9) if not pd.isna(ema_9) else 0.0,
            "ema_20": float(ema_20) if not pd.isna(ema_20) else 0.0,
            "ema_50": float(ema_50) if not pd.isna(ema_50) else 0.0,
            "macd_hist": float(macd_hist) if not pd.isna(macd_hist) else 0.0,
            "macd_hist_prev": float(macd_hist_prev) if not pd.isna(macd_hist_prev) else 0.0,
            "rsi": float(rsi) if not pd.isna(rsi) else 50.0,
            "adx": float(adx) if not pd.isna(adx) else 0.0,
            "volume_avg_20": float(volume_avg_20) if not pd.isna(volume_avg_20) else 0.0,
            "volume_current": float(volume_current) if not pd.isna(volume_current) else 0.0,
            "donchian_high": float(donchian_high) if not pd.isna(donchian_high) else 0.0,
            "donchian_low": float(donchian_low) if not pd.isna(donchian_low) else 0.0,
            "donchian_mid": float(donchian_mid) if not pd.isna(donchian_mid) else 0.0,
            "swing_high_5m": float(swing_high_5m) if not pd.isna(swing_high_5m) else 0.0,
            "swing_low_5m": float(swing_low_5m) if not pd.isna(swing_low_5m) else 0.0,
        }

    # --- Exchange Protective Order & Reversal Sync (reduceOnly=True) ---

    def get_exchange_client(self, exchange_id: str) -> ccxt.Exchange | None:
        """Return initialized CCXT client for `exchange_id`."""
        return self._exchanges.get(exchange_id.lower()) or self._exchange

    async def fetch_account_balance_usdt(self, exchange_id: str) -> float | None:
        """Best-effort account total/wallet balance in USDT for the 50% margin cap."""
        client = self.get_exchange_client(exchange_id)
        if client is None:
            return None
        try:
            bal = await client.fetch_balance()
            total = (bal.get("total") or {}).get("USDT")
            if total is None:
                total = (bal.get("USDT") or {}).get("total")
            return float(total) if total is not None else None
        except Exception as e:
            logger.warning(f"[{exchange_id}] fetch_account_balance_usdt failed: {e}")
            return None

    async def fetch_used_initial_margin_usdt(self, exchange_id: str) -> float:
        """Best-effort sum of initial margin for open positions (used margin)."""
        client = self.get_exchange_client(exchange_id)
        if client is None:
            return 0.0
        try:
            positions = await client.fetch_positions()
            used = 0.0
            for p in positions or []:
                try:
                    contracts = abs(float(p.get("contracts") or 0))
                except (TypeError, ValueError):
                    contracts = 0.0
                if contracts <= 0:
                    continue
                im = p.get("initialMargin")
                if im is None:
                    info = p.get("info") or {}
                    im = info.get("positionIM") or info.get("initialMargin") or 0
                try:
                    used += abs(float(im or 0))
                except (TypeError, ValueError):
                    pass
            return used
        except Exception as e:
            logger.warning(f"[{exchange_id}] fetch_used_initial_margin_usdt failed: {e}")
            return 0.0

    @staticmethod
    def _normalize_perp_ticker(symbol: str) -> str:
        """Normalize an exchange symbol to a compact ticker (BTC/USDT:USDT -> BTCUSDT)."""
        raw = str(symbol or "").strip().upper()
        raw = raw.replace("-USDT-SWAP", "USDT").replace("-USDT", "USDT")
        return raw.replace("/USDT:USDT", "USDT").replace("/", "").replace(":USDT", "")

    async def fetch_open_positions(
        self,
        exchange_ids: list[str] | None = None,
        failures: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch and normalize every open linear perpetual position across brokers.

        Returns dicts with a stable schema used by the profit-floor monitor:
        ``broker``, ``symbol`` (ccxt unified), ``perp_ticker``, ``side``
        (long/short), ``qty``, ``entry_price``, ``mark_price``,
        ``unrealized_pnl``, ``initial_margin``, ``leverage``, ``stop_loss``,
        ``take_profit`` and ``tp_count``.

        When ``failures`` is supplied, brokers whose position query raised are
        added to it. Callers MUST use that set to distinguish "flat" from
        "could not read this broker" before purging local position state.
        """
        ex_ids = exchange_ids or list(self._exchanges.keys())

        # Brokers without local ccxt API keys delegate cleanly to ReceiverGateway
        # (exchange credentials intentionally live only in tv-webhook-receiver).
        direct_ids: list[str] = []
        gateway_ids: set[str] = set()
        for ex_id in ex_ids:
            client = self._exchanges.get(ex_id)
            if client is not None and bool(getattr(client, "apiKey", None)):
                direct_ids.append(ex_id)
            else:
                gateway_ids.add(str(ex_id).lower())

        gateway_positions: list[dict[str, Any]] = []
        if gateway_ids:
            try:
                from services.live_position_guardian import ReceiverGateway

                gw_rows = await ReceiverGateway().list_live_positions()
                for row in gw_rows or []:
                    b = str(row.get("broker") or "").lower()
                    if b in gateway_ids:
                        gateway_positions.append(row)
            except Exception as exc:
                logger.debug("ReceiverGateway fetch_open_positions fallback skipped: %s", exc)

        if not direct_ids:
            return gateway_positions

        ex_ids = direct_ids

        async def _one(ex_id: str) -> list[dict[str, Any]]:
            client = self._exchanges.get(ex_id)
            if client is None:
                if failures is not None:
                    failures.add(str(ex_id).lower())
                return []
            async with self._rate_limited():
                try:
                    raw_positions = await client.fetch_positions()
                except Exception as e:
                    if failures is not None:
                        failures.add(str(ex_id).lower())
                    logger.warning(f"[{ex_id}] fetch_open_positions failed: {e}")
                    return []
            out: list[dict[str, Any]] = []
            for p in raw_positions or []:
                try:
                    qty = abs(float(p.get("contracts") or p.get("contractSize") or 0.0))
                except (TypeError, ValueError):
                    qty = 0.0
                if qty <= 0:
                    continue
                info = p.get("info") or {}
                symbol = (
                    p.get("symbol")
                    or info.get("symbol")
                    or info.get("instId")
                    or ""
                )
                symbol = str(symbol).strip()
                if not symbol:
                    continue
                side_raw = str(p.get("side") or info.get("side") or "").strip().lower()
                if side_raw in {"buy", "long"}:
                    side = "long"
                elif side_raw in {"sell", "short"}:
                    side = "short"
                else:
                    # Some adapters expose "positionSide" or a signed qty.
                    ps = str(info.get("positionSide") or "").strip().lower()
                    side = "long" if ps in {"long", "buy"} else "short"
                try:
                    entry = float(p.get("entryPrice") or info.get("avgPrice") or 0.0)
                except (TypeError, ValueError):
                    entry = 0.0
                try:
                    mark = float(
                        p.get("markPrice")
                        or info.get("markPrice")
                        or info.get("markPx")
                        or entry
                    )
                except (TypeError, ValueError):
                    mark = entry
                try:
                    upnl = float(p.get("unrealizedPnl") or info.get("unrealisedPnl") or 0.0)
                except (TypeError, ValueError):
                    upnl = 0.0
                try:
                    im = float(
                        p.get("initialMargin")
                        or info.get("positionIM")
                        or info.get("initialMargin")
                        or 0.0
                    )
                except (TypeError, ValueError):
                    im = 0.0
                try:
                    lev = float(p.get("leverage") or info.get("leverage") or 1.0)
                except (TypeError, ValueError):
                    lev = 1.0
                try:
                    sl = float(
                        p.get("stopLossPrice")
                        or info.get("stopLoss")
                        or info.get("slTriggerPx")
                        or 0.0
                    )
                except (TypeError, ValueError):
                    sl = 0.0
                try:
                    tp = float(
                        p.get("takeProfitPrice")
                        or info.get("takeProfit")
                        or info.get("tpTriggerPx")
                        or 0.0
                    )
                except (TypeError, ValueError):
                    tp = 0.0
                tp_count = 1 if tp > 0 else 0
                if sl <= 0 or tp <= 0:
                    try:
                        open_orders = await client.fetch_open_orders(symbol)
                        for o in open_orders or []:
                            o_info = o.get("info") or {}
                            is_ro = bool(
                                o.get("reduceOnly")
                                or o_info.get("reduceOnly")
                                or str(o.get("type") or "").lower() in {"stop", "stop_market", "take_profit", "take_profit_market"}
                            )
                            if not is_ro:
                                continue
                            o_stop = float(o.get("stopPrice") or o_info.get("stopPrice") or o_info.get("triggerPrice") or 0.0)
                            o_px = float(o.get("price") or o_stop or 0.0)
                            o_type = str(o.get("type") or "").lower()
                            if sl <= 0 and o_stop > 0 and ("stop" in o_type or o_info.get("stopLoss") or (
                                (side == "long" and o_stop < entry) or (side == "short" and o_stop > entry)
                            )):
                                sl = o_stop
                            elif o_px > 0 and (
                                "take_profit" in o_type
                                or (side == "long" and o_px > entry)
                                or (side == "short" and o_px < entry)
                            ):
                                if tp <= 0:
                                    tp = o_px
                                tp_count += 1
                    except Exception:
                        pass
                if ex_id.lower() == "binance" and (sl <= 0 or tp <= 0):
                    try:
                        raw_sym = self._normalize_perp_ticker(symbol)
                        algo_resp = await client.request(
                            "openAlgoOrders", "fapiPrivate", "GET", {"symbol": raw_sym}
                        )
                        for ao in algo_resp if isinstance(algo_resp, list) else []:
                            trig = float(ao.get("triggerPrice") or ao.get("stopPrice") or 0.0)
                            otype = str(ao.get("orderType") or ao.get("type") or "").upper()
                            if sl <= 0 and trig > 0 and "STOP" in otype:
                                sl = trig
                            elif trig > 0 and "TAKE_PROFIT" in otype:
                                if tp <= 0:
                                    tp = trig
                                tp_count += 1
                    except Exception:
                        pass
                out.append(
                    {
                        "broker": ex_id.lower(),
                        "symbol": symbol,
                        "perp_ticker": self._normalize_perp_ticker(symbol),
                        "side": side,
                        "qty": qty,
                        "entry_price": entry,
                        "mark_price": mark,
                        "unrealized_pnl": upnl,
                        "initial_margin": im,
                        "leverage": lev,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "tp_count": tp_count,
                    }
                )
            return out

        results = await asyncio.gather(*[_one(ex) for ex in ex_ids], return_exceptions=True)
        merged: list[dict[str, Any]] = []
        for item in results:
            if isinstance(item, Exception):
                logger.warning(f"fetch_open_positions task error: {item}")
                continue
            merged.extend(item)
        return merged

    async def fetch_live_perpetual_tickers(
        self,
        exchange_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch live full-market perpetual tickers (quote volume + spread) across brokers."""
        ex_ids = exchange_ids or list(self._exchanges.keys())

        async def _one(ex_id: str) -> list[dict[str, Any]]:
            client = self._exchanges.get(ex_id)
            if client is None:
                return []
            markets = getattr(client, "markets", None) or {}
            tickers = await self.fetch_tickers(ex_id)
            if not tickers:
                return []
            out: list[dict[str, Any]] = []
            for sym, tk in (tickers or {}).items():
                mkt = markets.get(sym)
                if not mkt:
                    continue
                is_perp = bool(mkt.get("swap") or mkt.get("linear") or mkt.get("type") == "swap")
                if not is_perp or mkt.get("active", True) is False:
                    continue
                if str(mkt.get("quote") or "").upper() != "USDT":
                    continue
                try:
                    quote_vol = float(tk.get("quoteVolume") or 0.0)
                except (TypeError, ValueError):
                    quote_vol = 0.0
                try:
                    bid = float(tk.get("bid") or 0.0)
                    ask = float(tk.get("ask") or 0.0)
                    last = float(tk.get("last") or 0.0)
                except (TypeError, ValueError):
                    bid = ask = last = 0.0
                mid = (bid + ask) / 2 if bid > 0 and ask > 0 else last
                spread_pct = ((ask - bid) / mid) if mid > 0 and ask >= bid else 0.0
                out.append(
                    {
                        "broker": ex_id.lower(),
                        "symbol": sym,
                        "perp_ticker": self._normalize_perp_ticker(sym),
                        "quote_volume_usd": quote_vol,
                        "bid": bid,
                        "ask": ask,
                        "last": last,
                        "spread_pct": spread_pct,
                    }
                )
            return out

        results = await asyncio.gather(*[_one(ex) for ex in ex_ids], return_exceptions=True)
        merged: list[dict[str, Any]] = []
        for item in results:
            if isinstance(item, Exception):
                logger.warning(f"fetch_live_perpetual_tickers task error: {item}")
                continue
            merged.extend(item)
        return merged

    async def fetch_orderbook_depth_usd(
        self,
        exchange_id: str,
        symbol: str,
        *,
        limit: int = 5,
    ) -> float:
        """Best-effort sum of top-of-book bid+ask notional (USD) for liquidity checks."""
        client = self.get_exchange_client(exchange_id)
        if client is None:
            return 0.0
        resolved = symbol
        try:
            cands = self._iter_exchanges_for_symbol(symbol, exchange_id)
            if cands:
                resolved = cands[0][2]
        except Exception:
            resolved = symbol
        async with self._rate_limited():
            try:
                book = await client.fetch_order_book(resolved, limit=limit)
            except Exception as e:
                logger.debug(f"[{exchange_id}] depth check failed for {symbol}: {e}")
                return 0.0
        total = 0.0
        for side in ("bids", "asks"):
            for level in (book.get(side) or [])[:limit]:
                try:
                    price = float(level[0])
                    amount = float(level[1])
                except (TypeError, ValueError, IndexError):
                    continue
                total += price * amount
        return total

    async def place_protective_orders(
        self,
        *,
        exchange_id: str,
        symbol: str,
        direction: str,
        total_qty: float,
        sl_price: float,
        tp_levels: list[dict[str, float]],
        place_sl: bool = True,
        place_tp: bool = True,
    ) -> dict[str, Any]:
        """
        Place reduceOnly=True Stop Loss and multi-tier Take Profit (TP1/TP2/TP3)
        orders on the active exchange adapter.

        ``place_sl`` / ``place_tp`` allow attaching only the missing leg (e.g.
        a live position that opened without an exchange-side TP).
        """
        client = self.get_exchange_client(exchange_id)
        if not client or total_qty <= 0:
            return {"sl_order_id": None, "tp_order_ids": []}

        close_side = "sell" if direction.lower() in ("long", "buy") else "buy"
        resolved_sym = symbol
        if symbol not in (client.markets or {}) and f"{symbol}:USDT" in (client.markets or {}):
            resolved_sym = f"{symbol}:USDT"

        def _fmt_px(px: float) -> float:
            try:
                return float(client.price_to_precision(resolved_sym, px))
            except Exception:
                return round(px, 6)

        def _fmt_qty(q: float) -> float:
            try:
                return float(client.amount_to_precision(resolved_sym, q))
            except Exception:
                return round(q, 6)

        sl_order_id: str | None = None
        tp_order_ids: list[str] = []

        # 1. Place reduceOnly Stop Loss (only when the leg is requested/missing)
        if place_sl:
            async with self._rate_limited():
                try:
                    sl_px = _fmt_px(sl_price)
                    sl_qty = _fmt_qty(total_qty)
                    sl_params: dict[str, Any] = {"reduceOnly": True, "stopLossPrice": sl_px, "stopPrice": sl_px}
                    if exchange_id.lower() == "bybit":
                        sl_params["positionIdx"] = 0
                    sl_order = await client.create_order(
                        resolved_sym, "market", close_side, sl_qty, None, sl_params
                    )
                    sl_order_id = str(sl_order.get("id") or "") or None
                except Exception as e:
                    logger.warning(f"[{exchange_id}] reduceOnly SL placement note on {resolved_sym}: {e}")

        # 2. Place reduceOnly TP1 / TP2 / TP3 orders (only when requested/missing)
        allocated = 0.0
        if place_tp:
            for idx, tier in enumerate(tp_levels):
                share = float(tier.get("close_pct", 0.0))
                tp_px = _fmt_px(float(tier.get("price", 0.0)))
                if tp_px <= 0 or share <= 0:
                    continue
                raw_tier_qty = (total_qty - allocated) if idx == len(tp_levels) - 1 else (total_qty * share)
                tier_qty = _fmt_qty(max(0.0, raw_tier_qty))
                if tier_qty <= 0:
                    continue
                allocated += tier_qty
                async with self._rate_limited():
                    try:
                        tp_params: dict[str, Any] = {"reduceOnly": True}
                        if exchange_id.lower() == "bybit":
                            tp_params["positionIdx"] = 0
                        tp_order = await client.create_order(
                            resolved_sym, "limit", close_side, tier_qty, tp_px, tp_params
                        )
                        oid = str(tp_order.get("id") or "")
                        if oid:
                            tp_order_ids.append(oid)
                    except Exception as e:
                        logger.warning(
                            f"[{exchange_id}] reduceOnly {tier.get('tier', 'TP')} placement note on {resolved_sym}: {e}"
                        )

        return {"sl_order_id": sl_order_id, "tp_order_ids": tp_order_ids}

    async def update_stop_loss_reduce_only(
        self,
        *,
        exchange_id: str,
        symbol: str,
        direction: str,
        remaining_qty: float,
        new_sl_price: float,
        prev_sl_order_id: str | None = None,
    ) -> str | None:
        """Cancel prior SL order (if any) and place tightened reduceOnly=True SL."""
        client = self.get_exchange_client(exchange_id)
        if not client or remaining_qty <= 0:
            return None
        resolved_sym = symbol
        if symbol not in (client.markets or {}) and f"{symbol}:USDT" in (client.markets or {}):
            resolved_sym = f"{symbol}:USDT"
        close_side = "sell" if direction.lower() in ("long", "buy") else "buy"

        if prev_sl_order_id:
            async with self._rate_limited():
                try:
                    await client.cancel_order(prev_sl_order_id, resolved_sym)
                except Exception:
                    pass

        async with self._rate_limited():
            try:
                sl_px = float(client.price_to_precision(resolved_sym, new_sl_price))
            except Exception:
                sl_px = round(new_sl_price, 6)
            try:
                qty = float(client.amount_to_precision(resolved_sym, remaining_qty))
            except Exception:
                qty = round(remaining_qty, 6)
            try:
                params: dict[str, Any] = {"reduceOnly": True, "stopLossPrice": sl_px, "stopPrice": sl_px}
                if exchange_id.lower() == "bybit":
                    params["positionIdx"] = 0
                res = await client.create_order(resolved_sym, "market", close_side, qty, None, params)
                return str(res.get("id") or "") or None
            except Exception as e:
                logger.warning(f"[{exchange_id}] update_stop_loss_reduce_only failed on {resolved_sym}: {e}")
                return None

    async def close_position_reduce_only(
        self,
        *,
        exchange_id: str,
        symbol: str,
        direction: str,
        qty: float,
    ) -> dict[str, Any]:
        """Cancel open protective orders for `symbol` and flatten remaining qty with reduceOnly=True."""
        client = self.get_exchange_client(exchange_id)
        if not client or qty <= 0:
            return {"closed": False, "reason": "no_client_or_qty"}
        resolved_sym = symbol
        if symbol not in (client.markets or {}) and f"{symbol}:USDT" in (client.markets or {}):
            resolved_sym = f"{symbol}:USDT"
        close_side = "sell" if direction.lower() in ("long", "buy") else "buy"

        async with self._rate_limited():
            try:
                await client.cancel_all_orders(resolved_sym)
            except Exception as e:
                logger.debug(f"[{exchange_id}] cancel_all_orders({resolved_sym}) note: {e}")

        async with self._rate_limited():
            try:
                fmt_qty = float(client.amount_to_precision(resolved_sym, qty))
            except Exception:
                fmt_qty = round(qty, 6)
            try:
                if exchange_id.lower() == "okx":
                    # OKX long/short mode: reduceOnly is rejected (51205); use
                    # the explicit posSide instead to flatten the position.
                    params: dict[str, Any] = {
                        "tdMode": "isolated",
                        "posSide": "long" if close_side == "sell" else "short",
                    }
                else:
                    params = {"reduceOnly": True}
                    if exchange_id.lower() == "bybit":
                        params["positionIdx"] = 0
                order = await client.create_order(resolved_sym, "market", close_side, fmt_qty, None, params)
                return {"closed": True, "order": order}
            except Exception as e:
                msg = str(e)
                # Fallback: retry without the rejected venue-specific param.
                if "reduce only" in msg.lower() or "51205" in msg or "51169" in msg:
                    try:
                        order = await client.create_order(
                            resolved_sym, "market", close_side, fmt_qty, None, {}
                        )
                        logger.info(
                            f"[{exchange_id}] close_position_reduce_only used fallback on {resolved_sym}"
                        )
                        return {"closed": True, "order": order, "fallback": "plain_market"}
                    except Exception as fallback_err:
                        logger.error(
                            f"[{exchange_id}] close fallback failed on {resolved_sym}: {fallback_err}"
                        )
                        return {"closed": False, "error": str(fallback_err)}
                logger.error(f"[{exchange_id}] close_position_reduce_only failed on {resolved_sym}: {e}")
                return {"closed": False, "error": msg}


# Singleton instance getter
_market_service: MarketService | None = None


async def get_market_service() -> MarketService:
    """Get or create singleton MarketService."""
    global _market_service
    if _market_service is None:
        _market_service = MarketService()
        await _market_service._init_exchange()
    return _market_service


async def close_market_service() -> None:
    """Close singleton MarketService."""
    global _market_service
    if _market_service:
        await _market_service.close()
        _market_service = None