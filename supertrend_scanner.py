#!/usr/bin/env python3
"""
Super Trend Strategy for Pump & Dump Detection
Runs on whitelist from trade_db_api SQLite, computes Supertrend signals,
sends TP1 (12%), TP2 (16%), SL (7.5%) to Telegram bot.
Uses config from config.settings for consistency.
"""
import asyncio
import sqlite3
import logging
import os
import sys

# Add parent to path for config import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import httpx
import ccxt.async_support as ccxt
import pandas as pd
from datetime import datetime, timezone
from typing import List, Optional
from dataclasses import dataclass

from config.settings import get_settings

settings = get_settings()

# ─── Configuration from Settings ───
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
DB_PATH = "/data/trade.db"  # inside trade_db_api container
EXCHANGE_ID = settings.exchange_id
TIMEFRAME = getattr(settings, "super_trend_timeframe", "15m")
LOOKBACK = 100

# Supertrend params
ST_PERIOD = getattr(settings, "super_trend_period", 10)
ST_MULTIPLIER = getattr(settings, "super_trend_multiplier", 3.0)

# Risk params (as percentages from entry)
TP1_PCT = getattr(settings, "super_trend_tp1_pct", 0.12)
TP2_PCT = getattr(settings, "super_trend_tp2_pct", 0.16)
SL_PCT = getattr(settings, "super_trend_sl_pct", 0.075)

logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("supertrend")


@dataclass
class Signal:
    symbol: str
    direction: str           # "long" | "short"
    entry: float
    tp1: float
    tp2: float
    sl: float
    supertrend_value: float
    timestamp: str


def get_whitelist_symbols() -> List[str]:
    """Fetch enabled symbols from trade_db_api SQLite."""
    if not os.path.exists(DB_PATH):
        log.error(f"Database not found at {DB_PATH}")
        return []
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT symbol FROM live_symbol_whitelist WHERE enabled=1")
        symbols = [row[0] for row in cur.fetchall()]
        conn.close()
        log.info(f"Loaded {len(symbols)} symbols from whitelist")
        return symbols
    except Exception as e:
        log.error(f"Failed to load whitelist: {e}")
        return []


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Calculate Supertrend indicator."""
    hl2 = (df["high"] + df["low"]) / 2
    atr = df["high"].rolling(period).max() - df["low"].rolling(period).min()
    atr = atr.rolling(period).mean()

    upper = hl2 + multiplier * atr
    lower = hl2 - multiplier * atr

    st = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)

    for i in range(len(df)):
        if i == 0:
            st.iloc[i] = lower.iloc[i]
            direction.iloc[i] = 1
        else:
            if df["close"].iloc[i] > st.iloc[i-1]:
                direction.iloc[i] = 1
                st.iloc[i] = max(lower.iloc[i], st.iloc[i-1])
            elif df["close"].iloc[i] < st.iloc[i-1]:
                direction.iloc[i] = -1
                st.iloc[i] = min(upper.iloc[i], st.iloc[i-1])
            else:
                direction.iloc[i] = direction.iloc[i-1]
                st.iloc[i] = st.iloc[i-1]

    df = df.copy()
    df["supertrend"] = st
    df["st_direction"] = direction
    return df


async def fetch_ohlcv(exchange: ccxt.Exchange, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch OHLCV and return DataFrame."""
    try:
        ohlcv = await exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        return df
    except Exception as e:
        log.error(f"{symbol}: fetch error: {e}")
        return pd.DataFrame()


async def analyze_symbol(exchange: ccxt.Exchange, symbol: str) -> Optional[Signal]:
    """Run supertrend analysis on a single symbol."""
    df = await fetch_ohlcv(exchange, symbol, TIMEFRAME, LOOKBACK)
    if df.empty or len(df) < ST_PERIOD + 5:
        return None

    df = supertrend(df, ST_PERIOD, ST_MULTIPLIER)

    current = df.iloc[-1]
    prev = df.iloc[-2]

    # Signal: direction flip
    if prev["st_direction"] == -1 and current["st_direction"] == 1:
        direction = "long"
        entry = float(current["close"])
        tp1 = entry * (1 + TP1_PCT)
        tp2 = entry * (1 + TP2_PCT)
        sl = entry * (1 - SL_PCT)
    elif prev["st_direction"] == 1 and current["st_direction"] == -1:
        direction = "short"
        entry = float(current["close"])
        tp1 = entry * (1 - TP1_PCT)
        tp2 = entry * (1 - TP2_PCT)
        sl = entry * (1 + SL_PCT)
    else:
        return None

    return Signal(
        symbol=symbol,
        direction=direction,
        entry=round(entry, 6),
        tp1=round(tp1, 6),
        tp2=round(tp2, 6),
        sl=round(sl, 6),
        supertrend_value=round(float(current["supertrend"]), 6),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def format_signal_msg(signal: Signal) -> str:
    """Format signal for Telegram (Markdown)."""
    emoji = "🟢" if signal.direction == "long" else "🔴"
    side = "LONG" if signal.direction == "long" else "SHORT"
    return (
        f"{emoji} *Supertrend {side} Signal*\n"
        f"`{signal.symbol}`\n"
        f"• Entry: `{signal.entry:,.4f}`\n"
        f"• TP1 ({int(TP1_PCT*100)}%): `{signal.tp1:,.4f}`\n"
        f"• TP2 ({int(TP2_PCT*100)}%): `{signal.tp2:,.4f}`\n"
        f"• SL ({int(SL_PCT*100)}%): `{signal.sl:,.4f}`\n"
        f"• Supertrend: `{signal.supertrend_value:,.4f}`\n"
        f"• Time: `{signal.timestamp}`"
    )


async def send_telegram(msg: str) -> bool:
    """Send message to Telegram bot."""
    if not TELEGRAM_BOT_TOKEN:
        log.error("TELEGRAM_BOT_TOKEN not set")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                return True
            log.error(f"Telegram error: {resp.status_code} {resp.text}")
            return False
        except Exception as e:
            log.error(f"Telegram exception: {e}")
            return False


async def run_scan():
    """Single scan execution."""
    log.info("Starting Supertrend Pump/Dump Scanner")

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        log.error("Telegram credentials not configured")
        return 0

    # Load symbols
    symbols = get_whitelist_symbols()
    if not symbols:
        log.error("No symbols loaded")
        return 0

    # Initialize exchange
    exchange_class = getattr(ccxt, EXCHANGE_ID)
    exchange = exchange_class({
        "enableRateLimit": True,
        "options": {"defaultType": settings.exchange_market_type},
    })
    await exchange.load_markets()

    log.info(f"Analyzing {len(symbols)} symbols on {TIMEFRAME}...")

    signals_found = 0
    for symbol in symbols:
        signal = await analyze_symbol(exchange, symbol)
        if signal:
            signals_found += 1
            msg = format_signal_msg(signal)
            await send_telegram(msg)
            log.info(f"Signal sent: {signal.symbol} {signal.direction.upper()} @ {signal.entry}")

    await exchange.close()
    log.info(f"Scan complete. Signals found: {signals_found}")
    return signals_found


async def main():
    """Run continuous scanning loop."""
    interval = getattr(settings, "super_trend_scan_interval", 300)
    log.info(f"Supertrend scanner starting (interval={interval}s)")

    while True:
        try:
            await run_scan()
        except Exception as e:
            log.exception(f"Scan loop error: {e}")
        await asyncio.sleep(interval)


if __name__ == "__main__":
    asyncio.run(main())