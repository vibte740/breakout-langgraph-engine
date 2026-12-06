#!/usr/bin/env python3
"""Fetch historical 1-minute candles from live perpetual markets and backtest Strategy D."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.scalping_db import record_strategy_d_backtest  # noqa: E402
from services.strategy_brain_db import StrategyBrainDB  # noqa: E402
from services.strategy_d_backtest import run_strategy_d_backtest  # noqa: E402
from services.strategy_d_scalper import StrategyDConfig  # noqa: E402


async def _fetch_data(symbols: list[str], limit: int) -> tuple[dict[str, list], dict[str, float], dict[str, float]]:
    import ccxt.async_support as ccxt

    ex = ccxt.binanceusdm({"enableRateLimit": True})
    candles_by_sym: dict[str, list] = {}
    spread_by_sym: dict[str, float] = {}
    depth_by_sym: dict[str, float] = {}
    try:
        await ex.load_markets()
        for sym in symbols:
            ccxt_sym = f"{sym[:-4]}/USDT:USDT" if sym.endswith("USDT") else sym
            if ccxt_sym not in ex.markets:
                continue
            ohlcv, book = await asyncio.gather(
                ex.fetch_ohlcv(ccxt_sym, timeframe="1m", limit=limit),
                ex.fetch_order_book(ccxt_sym, limit=5),
            )
            if ohlcv and len(ohlcv) > 2:
                # Drop currently open candle so every bar is closed
                candles_by_sym[sym] = ohlcv[:-1]
            bids = book.get("bids") or []
            asks = book.get("asks") or []
            if bids and asks:
                bid = float(bids[0][0])
                ask = float(asks[0][0])
                mid = (bid + ask) / 2.0
                if mid > 0 and ask >= bid:
                    spread_by_sym[sym] = (ask - bid) / mid
                depth = sum(float(p) * float(a) for p, a in bids[:5]) + sum(
                    float(p) * float(a) for p, a in asks[:5]
                )
                depth_by_sym[sym] = depth
    finally:
        await ex.close()
    return candles_by_sym, spread_by_sym, depth_by_sym


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest Strategy D on historical 1m candles.")
    parser.add_argument(
        "--symbols",
        default="SOLUSDT,ETHUSDT,XRPUSDT,DOGEUSDT,SUIUSDT,LINKUSDT,AVAXUSDT,NEARUSDT",
        help="Comma-separated perpetual USDT symbols",
    )
    parser.add_argument("--bars", type=int, default=1000, help="1m bars to fetch per symbol")
    parser.add_argument("--no-save", action="store_true", help="Do not persist run to SQLite")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    candles, spreads, depths = asyncio.run(_fetch_data(symbols, args.bars))
    if not candles:
        print("ERROR: failed to fetch historical 1m OHLCV data", file=sys.stderr)
        return 1

    cfg = StrategyDConfig()
    report = run_strategy_d_backtest(
        candles,
        config=cfg,
        spread_pct_by_symbol=spreads,
        depth_usd_by_symbol=depths,
        spread_is_fraction=True,
    )
    if not args.no_save:
        StrategyBrainDB(ROOT / "data" / "strategy_brain.sqlite").ensure_strategy_d_registered()
        row_id = record_strategy_d_backtest(report)
        report["sqlite_backtest_row_id"] = row_id

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
