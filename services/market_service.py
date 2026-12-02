"""CCXT async market data service for fetching trending pairs and OHLCV."""
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

import ccxt.async_support as ccxt
import pandas as pd

from config.settings import get_settings

logger = logging.getLogger(__name__)


class MarketService:
    """Async CCXT wrapper for market data fetching."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self._exchange: ccxt.Exchange | None = None
        self._exchanges: dict[str, ccxt.Exchange] = {}
        self._markets_loaded = False
        self._semaphore = asyncio.Semaphore(10)  # Limit concurrent requests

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
            creds["apiKey"] = self.settings.exchange_api_key
            creds["secret"] = self.settings.exchange_api_secret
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
                logger.warning(f"Failed to initialize {ex_id}: {e}")
                try:
                    await client.close()
                except Exception:
                    pass
                return ex_id, None

        results = await asyncio.gather(*[_load_one(ex_id) for ex_id in enabled])
        self._exchanges = {ex_id: client for ex_id, client in results if client is not None}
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
            async with self._rate_limited():
                try:
                    tickers = await client.fetch_tickers()
                except Exception as e:
                    logger.warning(f"{ex_id}: failed to fetch tickers: {e}")
                    return
                for symbol, ticker in tickers.items():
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

    def _iter_exchanges_for_symbol(self, symbol: str) -> list[tuple[str, ccxt.Exchange, str]]:
        """Return matching (exchange_id, client, resolved_symbol) candidates in priority order."""
        prefer_swap = self.settings.exchange_market_type in ("swap", "future") and ":" not in symbol
        candidates: list[tuple[str, ccxt.Exchange, str]] = []
        for ex_id, client in self._exchanges.items():
            markets = client.markets or {}
            swap_sym = f"{symbol}:USDT"
            if prefer_swap and swap_sym in markets:
                candidates.append((ex_id, client, swap_sym))
            elif symbol in markets:
                candidates.append((ex_id, client, symbol))
            elif swap_sym in markets:
                candidates.append((ex_id, client, swap_sym))
        return candidates

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 100,
    ) -> list[list[float]]:
        """Fetch OHLCV candles for a symbol, falling back across enabled exchanges."""
        candidates = self._iter_exchanges_for_symbol(symbol)
        if not candidates and self._exchange:
            candidates = [(next(iter(self._exchanges.keys()), self.settings.exchange_id), self._exchange, symbol)]
        for ex_id, client, resolved_symbol in candidates:
            async with self._rate_limited():
                try:
                    ohlcv = await client.fetch_ohlcv(
                        symbol=resolved_symbol,
                        timeframe=timeframe,
                        limit=limit,
                    )
                    if ohlcv:
                        return ohlcv
                except Exception as e:
                    logger.warning(f"Failed to fetch OHLCV for {symbol} ({resolved_symbol}) {timeframe} on {ex_id}: {e}")
        return []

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
        confirm_tf: str,
        limit: int = 100,
    ) -> dict[str, tuple[list[list[float]], list[list[float]]]]:
        """Fetch OHLCV for multiple symbols concurrently."""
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
    def calculate_indicators(df: pd.DataFrame, atr_period: int = 14) -> dict[str, float]:
        """Calculate technical indicators from OHLCV DataFrame."""
        if df.empty or len(df) < max(atr_period, 50):
            return {}

        # ATR
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(atr_period).mean().iloc[-1]
        atr_pct = (atr / df["close"].iloc[-1]) * 100 if df["close"].iloc[-1] > 0 else 0

        # EMAs
        ema_20 = df["close"].ewm(span=20, adjust=False).mean().iloc[-1]
        ema_50 = df["close"].ewm(span=50, adjust=False).mean().iloc[-1] if len(df) >= 50 else ema_20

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

        # Donchian Channel
        lookback = 20
        donchian_high = df["high"].rolling(lookback).max().iloc[-1]
        donchian_low = df["low"].rolling(lookback).min().iloc[-1]
        donchian_mid = (donchian_high + donchian_low) / 2

        return {
            "atr": float(atr) if not pd.isna(atr) else 0.0,
            "atr_pct": float(atr_pct) if not pd.isna(atr_pct) else 0.0,
            "ema_20": float(ema_20) if not pd.isna(ema_20) else 0.0,
            "ema_50": float(ema_50) if not pd.isna(ema_50) else 0.0,
            "rsi": float(rsi) if not pd.isna(rsi) else 50.0,
            "adx": float(adx) if not pd.isna(adx) else 0.0,
            "volume_avg_20": float(volume_avg_20) if not pd.isna(volume_avg_20) else 0.0,
            "volume_current": float(volume_current) if not pd.isna(volume_current) else 0.0,
            "donchian_high": float(donchian_high) if not pd.isna(donchian_high) else 0.0,
            "donchian_low": float(donchian_low) if not pd.isna(donchian_low) else 0.0,
            "donchian_mid": float(donchian_mid) if not pd.isna(donchian_mid) else 0.0,
        }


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