#!/usr/bin/env python3
"""Head-to-head 1-minute historical backtest: Legacy vs Adaptive Position Checker."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.adaptive_checker_backtest import run_adaptive_checker_comparison  # noqa: E402
from services.scalping_db import record_adaptive_checker_backtest  # noqa: E402


async def _fetch_1m(symbols: list[str], limit: int) -> tuple[dict[str, list], dict[str, float]]:
    import ccxt.async_support as ccxt

    ex = ccxt.binanceusdm({"enableRateLimit": True})
    candles: dict[str, list] = {}
    spreads: dict[str, float] = {}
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
                candles[sym] = ohlcv[:-1]
            bids = book.get("bids") or []
            asks = book.get("asks") or []
            if bids and asks:
                b = float(bids[0][0])
                a = float(asks[0][0])
                mid = (b + a) / 2.0
                if mid > 0 and a >= b:
                    spreads[sym] = (a - b) / mid
    finally:
        await ex.close()
    return candles, spreads


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest Legacy vs Adaptive 1m Position Checker.")
    parser.add_argument(
        "--symbols",
        default="SOLUSDT,ETHUSDT,XRPUSDT,DOGEUSDT,SUIUSDT,LINKUSDT,AVAXUSDT,NEARUSDT",
    )
    parser.add_argument("--bars", type=int, default=1000)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    candles, spreads = asyncio.run(_fetch_1m(symbols, args.bars))
    if not candles:
        print("ERROR: failed to fetch historical 1m candles", file=sys.stderr)
        return 1

    report = run_adaptive_checker_comparison(candles, spread_pct_by_symbol=spreads)
    if not args.no_save:
        report["sqlite_row_id"] = record_adaptive_checker_backtest(report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
