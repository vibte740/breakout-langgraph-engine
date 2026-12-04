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
import time
from pathlib import Path

# Add parent to path for config import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import httpx
import ccxt.async_support as ccxt
import pandas as pd
from datetime import datetime, timezone
from typing import List, Optional
from dataclasses import dataclass

from config.settings import get_settings
from services.market_service import MarketService

settings = get_settings()

# ─── Configuration from Settings ───
TELEGRAM_BOT_TOKEN = settings.telegram_bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = settings.telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
DB_PATH = settings.trade_db_path or "/data/trade.db"
SCANNER_DB_PATH = settings.scanner_db_path or "/scanner_data/momentum.db"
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

HEARTBEAT_PATH = Path(os.getenv("SUPERTREND_HEARTBEAT_PATH", "/app/logs/supertrend_heartbeat.txt"))


def _write_heartbeat() -> None:
    """Touch a liveness file so the container healthcheck can detect a hung scan loop."""
    try:
        HEARTBEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
        HEARTBEAT_PATH.write_text(f"{time.time():.6f}\n", encoding="utf-8")
    except Exception:
        pass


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
        from config.blacklist import is_blacklisted, log_blacklist_block

        raw_symbols = [row[0] for row in cur.fetchall()]
        symbols = []
        for sym in raw_symbols:
            if is_blacklisted(sym):
                log_blacklist_block(
                    sym,
                    broker="BINANCE",
                    side="SCAN",
                    source="supertrend_scanner",
                    log=log,
                )
                continue
            symbols.append(sym)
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


async def fetch_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    limit: int,
    *,
    market_svc: Optional[MarketService] = None,
    ex_id: str = "",
) -> pd.DataFrame:
    """Fetch OHLCV and return DataFrame."""
    try:
        ohlcv = await exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        return df
    except Exception as e:
        msg_low = str(e).lower()
        if any(tok in msg_low for tok in ("418", "429", "-1003", "too many requests", "rate limit", "banned")):
            if market_svc is not None and ex_id:
                market_svc.arm_backoff(ex_id, e)
            log.warning(f"{symbol} ({ex_id}): rate-limited, aborting {ex_id} for this scan cycle: {e}")
        else:
            log.error(f"{symbol}: fetch error: {e}")
        return pd.DataFrame()


async def analyze_symbol(
    exchange: ccxt.Exchange,
    symbol: str,
    *,
    market_svc: Optional[MarketService] = None,
    ex_id: str = "",
) -> Optional[Signal]:
    """Run supertrend analysis on a single symbol."""
    df = await fetch_ohlcv(
        exchange, symbol, TIMEFRAME, LOOKBACK, market_svc=market_svc, ex_id=ex_id
    )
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


def _resolve_market_symbol(exchange: ccxt.Exchange, raw_symbol: str) -> Optional[str]:
    """Resolve raw whitelist symbol (e.g. BTCUSDT) to a CCXT market symbol on `exchange`."""
    markets = exchange.markets or {}
    if raw_symbol in markets:
        return raw_symbol
    if raw_symbol.endswith("USDT") and "/" not in raw_symbol:
        base = raw_symbol[:-4]
        for candidate in (f"{base}/USDT:USDT", f"{base}/USDT"):
            if candidate in markets:
                return candidate
    return None


def _check_scanner_db() -> str:
    """Verify read-only connectivity to momentum.db if mounted."""
    if not os.path.exists(SCANNER_DB_PATH):
        return "not mounted"
    try:
        conn = sqlite3.connect(f"file:{SCANNER_DB_PATH}?mode=ro", uri=True)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = len(cur.fetchall())
        conn.close()
        return f"connected ({tables} tables)"
    except Exception as e:
        return f"error: {e}"


async def run_scan(send_startup_msg: bool = False):
    """Single scan execution across enabled exchanges (Binance, Bybit, OKX)."""
    log.info("Starting Supertrend Pump/Dump Scanner")

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        log.error("Telegram credentials not configured")
        return 0

    symbols = get_whitelist_symbols()
    if not symbols:
        log.error("No symbols loaded")
        return 0

    market_svc = MarketService(settings)
    await market_svc._init_exchange()
    exchanges = market_svc._exchanges
    if not exchanges:
        log.error("No exchanges initialized")
        return 0

    if send_startup_msg:
        scanner_db_status = _check_scanner_db()
        ex_summary = ", ".join(f"{k} ({len(v.markets)} mkts)" for k, v in exchanges.items())
        startup_text = (
            "✅ *Breakout Engine & Supertrend Scanner Active*\n"
            f"• Exchanges (Demo): `{ex_summary}`\n"
            f"• Trade DB (`trade.db`): `connected ({len(symbols)} whitelist symbols)`\n"
            f"• Scanner DB (`momentum.db`): `{scanner_db_status}`\n"
            f"• AI Gatekeeper Model: `{settings.deepseek_model}`"
        )
        sent = await send_telegram(startup_text)
        log.info(f"Startup Telegram confirmation sent={sent}")

    log.info(f"Analyzing {len(symbols)} symbols on {TIMEFRAME} across {list(exchanges.keys())}...")

    signals_found = 0
    for symbol in symbols:
        signal = None
        for ex_id, ex_client in exchanges.items():
            if market_svc.is_backing_off(ex_id):
                continue
            resolved = _resolve_market_symbol(ex_client, symbol)
            if not resolved:
                continue
            signal = await analyze_symbol(
                ex_client, resolved, market_svc=market_svc, ex_id=ex_id
            )
            if signal:
                signal.symbol = f"{symbol} ({ex_id})"
                break
        if signal:
            signals_found += 1
            msg = format_signal_msg(signal)
            await send_telegram(msg)
            log.info(f"Signal sent: {signal.symbol} {signal.direction.upper()} @ {signal.entry}")

    await market_svc.close()
    log.info(f"Scan complete. Signals found: {signals_found}")
    return signals_found


async def main():
    """Run continuous scanning loop."""
    interval = getattr(settings, "super_trend_scan_interval", 300)
    log.info(f"Supertrend scanner starting (interval={interval}s)")
    first_run = True

    while True:
        try:
            _write_heartbeat()
            await run_scan(send_startup_msg=first_run)
            _write_heartbeat()
            first_run = False
        except Exception as e:
            log.exception(f"Scan loop error: {e}")
        await asyncio.sleep(interval)


if __name__ == "__main__":
    asyncio.run(main())