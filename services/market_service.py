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
        self._markets_loaded = False
        self._semaphore = asyncio.Semaphore(10)  # Limit concurrent requests

    async def __aenter__(self):
        await self._init_exchange()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def _init_exchange(self) -> None:
        """Initialize CCXT exchange instance."""
        exchange_class = getattr(ccxt, self.settings.exchange_id)
        self._exchange = exchange_class({
            "apiKey": self.settings.exchange_api_key,
            "secret": self.settings.exchange_api_secret,
            "password": self.settings.exchange_password,
            "enableRateLimit": True,
            "options": {
                "defaultType": self.settings.exchange_market_type,
            },
        })
        if self.settings.exchange_sandbox:
            self._exchange.set_sandbox_mode(True)
        
        await self._exchange.load_markets()
        self._markets_loaded = True
        logger.info(f"Initialized {self.settings.exchange_id} ({self.settings.exchange_market_type})")

    async def close(self) -> None:
        """Close exchange connections."""
        if self._exchange:
            await self._exchange.close()
            self._exchange = None
            self._markets_loaded = False

    @asynccontextmanager
    async def _rate_limited(self):
        """Context manager for rate-limited requests."""
        async with self._semaphore:
            yield

    async def fetch_top_trending_usdt_pairs(self, limit: int = 20) -> list[str]:
        """
        Fetch top trending USDT perpetual pairs by 24h volume.
        Returns list of symbols (e.g., ['BTC/USDT', 'ETH/USDT', ...]).
        """
        async with self._rate_limited():
            try:
                tickers = await self._exchange.fetch_tickers()
            except Exception as e:
                logger.error(f"Failed to fetch tickers: {e}")
                return []

        # Filter USDT pairs with sufficient volume
        usdt_pairs = []
        for symbol, ticker in tickers.items():
            if not symbol.endswith("/USDT") and not symbol.endswith("USDT"):
                continue
            if ":" in symbol:  # Skip options/futures with dates
                continue
            
            volume_24h = ticker.get("quoteVolume") or ticker.get("baseVolume", 0)
            if volume_24h and volume_24h >= self.settings.min_24h_volume_usd:
                usdt_pairs.append((symbol, volume_24h))

        # Sort by volume descending and take top N
        usdt_pairs.sort(key=lambda x: x[1], reverse=True)
        top_symbols = [s[0] for s in usdt_pairs[:limit]]
        
        logger.info(f"Selected top {len(top_symbols)} trending USDT pairs")
        return top_symbols

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 100,
    ) -> list[list[float]]:
        """Fetch OHLCV candles for a symbol."""
        async with self._rate_limited():
            try:
                ohlcv = await self._exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    limit=limit,
                )
                return ohlcv
            except Exception as e:
                logger.error(f"Failed to fetch OHLCV for {symbol} {timeframe}: {e}")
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