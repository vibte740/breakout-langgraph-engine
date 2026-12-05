import asyncio
from pathlib import Path
import sqlite3

import pytest

from graph.ccxt_universe_subagent import (
    read_canonical_universe_tickers,
    run_ccxt_universe_scan,
)
from services.ccxt_universe_scheduler import CCXTUniverseScheduler
from services.coin_universe_service import read_db_candidates


def _make_trend_ohlcv(start: float, step: float, count: int = 35, *, last_vol_mult: float = 2.0, bar_range_pct: float = 0.008):
    bars = []
    px = start
    for i in range(count):
        px = px + step
        o = px - step * 0.5
        c = px
        half_r = max(abs(step), abs(c) * bar_range_pct * 0.5)
        h = max(o, c) + half_r * 0.4
        l = min(o, c) - half_r * 0.4
        vol = 1000.0 * (last_vol_mult if i == count - 1 else 1.0)
        bars.append([1764800000000 + i * 900_000, o, h, l, c, vol])
    return bars


@pytest.mark.asyncio
async def test_ccxt_subagent_evaluates_strategy_ab_and_persists_canonical_db(tmp_path: Path):
    db_file = tmp_path / "canonical_strategy_universe.sqlite"

    # Strong bullish 15m + 1h trend with ~0.5% ATR and tight structural swing -> STRATEGY_B
    sol_15m = _make_trend_ohlcv(100.0, 0.12, 35, last_vol_mult=2.2, bar_range_pct=0.012)
    sol_1h = _make_trend_ohlcv(95.0, 0.40, 30, last_vol_mult=1.5, bar_range_pct=0.012)

    # Counter-HTF momentum setup -> rejected by Strategy B (counter-HTF), matched by STRATEGY_A
    eth_15m = _make_trend_ohlcv(2000.0, 3.0, 35, last_vol_mult=1.4, bar_range_pct=0.006)
    eth_1h = _make_trend_ohlcv(2200.0, -4.0, 30, last_vol_mult=1.2, bar_range_pct=0.01)

    # Hard-blacklisted SUI -> MUST be excluded completely
    sui_15m = _make_trend_ohlcv(3.0, 0.01, 35, last_vol_mult=2.5, bar_range_pct=0.008)

    async def _fake_fetcher(ex_id: str):
        if ex_id == "binance":
            return [
                {
                    "exchange": "binance",
                    "symbol": "SOLUSDT",
                    "perp_ccxt": "SOL/USDT:USDT",
                    "last_price": sol_15m[-1][4],
                    "spread_pct": 0.02,
                    "quote_volume_24h": 250_000_000.0,
                    "ohlcv_15m": sol_15m,
                    "ohlcv_1h": sol_1h,
                },
                {
                    "exchange": "binance",
                    "symbol": "SUIUSDT",
                    "perp_ccxt": "SUI/USDT:USDT",
                    "last_price": sui_15m[-1][4],
                    "spread_pct": 0.02,
                    "quote_volume_24h": 150_000_000.0,
                    "ohlcv_15m": sui_15m,
                    "ohlcv_1h": sui_15m,
                },
            ]
        if ex_id == "okx":
            return [
                {
                    "exchange": "okx",
                    "symbol": "ETHUSDT",
                    "perp_ccxt": "ETH/USDT:USDT",
                    "last_price": eth_15m[-1][4],
                    "spread_pct": 0.02,
                    "quote_volume_24h": 400_000_000.0,
                    "ohlcv_15m": eth_15m,
                    "ohlcv_1h": eth_1h,
                }
            ]
        return []

    res = await run_ccxt_universe_scan(
        db_path=db_file,
        exchanges=["binance", "bybit", "okx"],
        market_fetcher=_fake_fetcher,
    )
    assert res["persisted_count"] == 2
    assert res["strategy_b_count"] >= 1
    assert res["strategy_a_count"] >= 1

    # Verify WAL mode & persisted tables
    conn = sqlite3.connect(str(db_file))
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    runs = conn.execute("SELECT COUNT(*) FROM universe_scan_runs").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"
    assert runs == 1

    rows = read_canonical_universe_tickers(db_path=db_file)
    syms = {r["symbol"] for r in rows}
    assert "SOLUSDT" in syms
    assert "ETHUSDT" in syms
    assert "SUIUSDT" not in syms  # hard-blacklisted

    # Verify coin_universe_service reads exclusively from canonical DB (ignores non-existent legacy DBs)
    cands = read_db_candidates(
        trade_db_path="/nonexistent/legacy_trade.db",
        scanner_db_path="/nonexistent/legacy_momentum.db",
        canonical_db_path=str(db_file),
    )
    cand_syms = {c["raw_symbol"] for c in cands}
    assert cand_syms == {"SOLUSDT", "ETHUSDT"}
    assert all(str(c["source"]).startswith("canonical_strategy_universe:") for c in cands)


@pytest.mark.asyncio
async def test_ccxt_universe_scheduler_trigger_and_watchdog(tmp_path: Path):
    db_file = tmp_path / "sched_universe.sqlite"
    sol_15m = _make_trend_ohlcv(100.0, 0.20, 35, last_vol_mult=2.2, bar_range_pct=0.007)
    sol_1h = _make_trend_ohlcv(95.0, 0.40, 30, last_vol_mult=1.5, bar_range_pct=0.01)

    async def _fake_fetcher(ex_id: str):
        if ex_id == "binance":
            return [
                {
                    "exchange": "binance",
                    "symbol": "SOLUSDT",
                    "perp_ccxt": "SOL/USDT:USDT",
                    "last_price": sol_15m[-1][4],
                    "spread_pct": 0.02,
                    "quote_volume_24h": 250_000_000.0,
                    "ohlcv_15m": sol_15m,
                    "ohlcv_1h": sol_1h,
                }
            ]
        return []

    sched = CCXTUniverseScheduler(
        db_path=db_file,
        interval_sec=60.0,
        watchdog_sec=0.1,
        exchanges=["binance"],
        market_fetcher=_fake_fetcher,
    )
    res = await sched.trigger_now()
    assert res["persisted_count"] == 1
    assert sched.last_run_ts > 0

    await sched.start()
    await asyncio.sleep(0.05)
    assert sched._task is not None and not sched._task.done()
    await sched.stop()
