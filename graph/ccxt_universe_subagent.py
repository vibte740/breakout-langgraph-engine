"""Dedicated LangGraph CCXT Ticker & Strategy A/B Sub-Agent.

Single-source-of-truth pipeline:
  1. ``ingest_ccxt_markets_node``: Fetches live perpetual tickers and 15m/1h OHLCV
     candles directly via ``ccxt`` across ``BINANCE``, ``BYBIT``, and ``OKX``
     (applying liquidity, spread, and permanent hard-blacklist hygiene).
  2. ``evaluate_strategy_ab_node``: Scores and classifies every qualifying ticker
     strictly against **Strategy A** (``STRATEGY_A``) and **Strategy B**
     (``STRATEGY_B`` / ``Pulse15_Scalp_Guard``). Zero legacy scanner strategies.
  3. ``persist_canonical_universe_node``: Atomically persists active qualifying
     tickers and scan run telemetry into ``data/canonical_strategy_universe.sqlite``.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Awaitable, Callable, TypedDict
import uuid

from langgraph.graph import END, StateGraph

logger = logging.getLogger(__name__)

UTC3_TZ = timezone(timedelta(hours=3))
DEFAULT_EXCHANGES = ("binance", "bybit", "okx")
DEFAULT_MIN_QUOTE_VOL_USDT = 15_000_000.0
DEFAULT_MAX_SPREAD_PCT = 0.20
DEFAULT_TOP_PER_EXCHANGE = 25

_DB_LOCK = threading.RLock()


def _now_utc3_iso(now_utc: datetime | None = None) -> str:
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(UTC3_TZ).isoformat(timespec="seconds")


def resolve_canonical_universe_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = str(os.getenv("CANONICAL_UNIVERSE_DB_PATH", "") or "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "canonical_strategy_universe.sqlite"


def init_canonical_universe_db(db_path: str | Path | None = None) -> Path:
    """Create WAL-enabled ``canonical_strategy_universe.sqlite`` tables if needed."""
    path = resolve_canonical_universe_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK:
        conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS universe_scan_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at_utc3 TEXT NOT NULL,
                    completed_at_utc3 TEXT NOT NULL,
                    exchanges_json TEXT NOT NULL DEFAULT '[]',
                    tickers_ingested INTEGER NOT NULL DEFAULT 0,
                    tickers_qualified INTEGER NOT NULL DEFAULT 0,
                    strategy_a_count INTEGER NOT NULL DEFAULT 0,
                    strategy_b_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'OK',
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS active_strategy_tickers (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    base_asset TEXT NOT NULL,
                    perp_ccxt TEXT NOT NULL,
                    matched_strategy TEXT NOT NULL
                        CHECK (matched_strategy IN ('STRATEGY_A', 'STRATEGY_B')),
                    side TEXT NOT NULL CHECK (side IN ('LONG', 'SHORT')),
                    score REAL NOT NULL DEFAULT 0.0,
                    last_price REAL NOT NULL DEFAULT 0.0,
                    atr_pct_15m REAL NOT NULL DEFAULT 0.0,
                    volume_ratio_15m REAL NOT NULL DEFAULT 1.0,
                    spread_pct REAL NOT NULL DEFAULT 0.0,
                    quote_volume_24h REAL NOT NULL DEFAULT 0.0,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    run_id TEXT NOT NULL REFERENCES universe_scan_runs(run_id),
                    updated_at_utc3 TEXT NOT NULL,
                    PRIMARY KEY (exchange, symbol)
                );

                CREATE INDEX IF NOT EXISTS idx_active_tickers_score
                    ON active_strategy_tickers(score DESC);
                CREATE INDEX IF NOT EXISTS idx_active_tickers_strategy
                    ON active_strategy_tickers(matched_strategy, side);
                """
            )
        finally:
            conn.close()
    return path


class CCXTUniverseState(TypedDict, total=False):
    run_id: str
    db_path: str
    exchanges: list[str]
    started_at_utc3: str
    completed_at_utc3: str
    raw_markets: list[dict[str, Any]]
    evaluated_tickers: list[dict[str, Any]]
    strategy_a_count: int
    strategy_b_count: int
    persisted_count: int
    errors: list[str]


def _ema(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    k = 2.0 / (period + 1)
    ema_val = float(values[0])
    for v in values[1:]:
        ema_val = float(v) * k + ema_val * (1.0 - k)
    return ema_val


def _compute_atr_pct(ohlcv: list[list[float]], period: int = 14) -> float:
    if len(ohlcv) < 3:
        return 0.0
    trs: list[float] = []
    for i in range(1, len(ohlcv)):
        _, h, l, c = ohlcv[i][0], float(ohlcv[i][2]), float(ohlcv[i][3]), float(ohlcv[i][4])
        prev_c = float(ohlcv[i - 1][4])
        tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
        trs.append(tr)
    if not trs:
        return 0.0
    recent = trs[-period:]
    atr = sum(recent) / len(recent)
    last_close = float(ohlcv[-1][4])
    return (atr / last_close) if last_close > 0 else 0.0


def evaluate_ticker_against_strategy_ab(item: dict[str, Any]) -> dict[str, Any] | None:
    """Evaluate one normalized CCXT market snapshot strictly against Strategy A & Strategy B."""
    from config.blacklist import is_hard_blacklisted
    from services.pulse15_scalp_guard import Pulse15ScalpGuardStrategy
    from services.strategy_brain_db import default_strategy_b_config

    symbol = str(item.get("symbol") or "").upper()
    blocked, base = is_hard_blacklisted(symbol)
    if blocked or not base:
        return None

    ohlcv_15m = item.get("ohlcv_15m") or []
    ohlcv_1h = item.get("ohlcv_1h") or []
    if len(ohlcv_15m) < 20:
        return None

    closes_15m = [float(b[4]) for b in ohlcv_15m]
    highs_15m = [float(b[2]) for b in ohlcv_15m]
    lows_15m = [float(b[3]) for b in ohlcv_15m]
    vols_15m = [float(b[5]) for b in ohlcv_15m]

    last_price = float(item.get("last_price") or closes_15m[-1] or 0.0)
    if last_price <= 0:
        return None

    ema9 = _ema(closes_15m[-25:], 9)
    ema21 = _ema(closes_15m[-30:], 21)
    atr_pct_15m = _compute_atr_pct(ohlcv_15m, 14)
    avg_vol = sum(vols_15m[-20:-1]) / max(1, len(vols_15m[-20:-1]))
    vol_ratio = (vols_15m[-1] / avg_vol) if avg_vol > 0 else 1.0

    # 1H HTF bias
    htf_bias = "LONG" if ema9 >= ema21 else "SHORT"
    if len(ohlcv_1h) >= 20:
        closes_1h = [float(b[4]) for b in ohlcv_1h]
        htf_bias = "LONG" if _ema(closes_1h[-25:], 9) >= _ema(closes_1h[-30:], 21) else "SHORT"

    # Directional bias on 15m
    side = "LONG" if (last_price >= ema9 and ema9 >= ema21) else "SHORT" if (last_price <= ema9 and ema9 <= ema21) else ""
    if not side:
        return None

    # Normalized momentum score [0.0 .. 1.0]
    ema_sep_pct = abs(ema9 - ema21) / last_price
    momentum_score = min(1.0, max(0.0, (ema_sep_pct / 0.004) * 0.55 + min(vol_ratio / 2.0, 1.0) * 0.45))

    swing_low = min(lows_15m[-6:])
    swing_high = max(highs_15m[-6:])
    swing_ref = swing_low if side == "LONG" else swing_high

    # Evaluate Strategy B (Pulse15_Scalp_Guard) first
    strat_b = Pulse15ScalpGuardStrategy(default_strategy_b_config())
    res_b = strat_b.evaluate_entry(
        symbol=symbol,
        side=side,
        entry_price=last_price,
        available_balance_usdt=100.0,
        htf_bias=htf_bias,
        atr_pct_15m=atr_pct_15m,
        volume_ratio_15m=vol_ratio,
        momentum_score=momentum_score,
        structure_swing_price=swing_ref,
    )
    if res_b.get("approved"):
        score = round(min(10.0, 5.0 + momentum_score * 3.5 + min(vol_ratio, 3.0) * 0.5), 4)
        return {
            "exchange": str(item.get("exchange") or "").lower(),
            "symbol": symbol,
            "base_asset": base,
            "perp_ccxt": str(item.get("perp_ccxt") or f"{base}/USDT:USDT"),
            "matched_strategy": "STRATEGY_B",
            "side": side,
            "score": score,
            "last_price": last_price,
            "atr_pct_15m": round(atr_pct_15m, 6),
            "volume_ratio_15m": round(vol_ratio, 4),
            "spread_pct": round(float(item.get("spread_pct") or 0.0), 5),
            "quote_volume_24h": round(float(item.get("quote_volume_24h") or 0.0), 2),
            "metrics": {
                "htf_bias": htf_bias,
                "momentum_score": round(momentum_score, 4),
                "ema9_15m": round(ema9, 8),
                "ema21_15m": round(ema21, 8),
                "sl_price": res_b.get("sl_price"),
                "tp1_price": res_b.get("tp1_price"),
                "tp2_price": res_b.get("tp2_price"),
            },
        }

    # Evaluate Strategy A (Baseline Multi-Broker Momentum / Breakout)
    if atr_pct_15m >= 0.0025 and vol_ratio >= 1.05 and momentum_score >= 0.40:
        score = round(min(10.0, 4.0 + momentum_score * 3.0 + min(vol_ratio, 3.0) * 0.4), 4)
        return {
            "exchange": str(item.get("exchange") or "").lower(),
            "symbol": symbol,
            "base_asset": base,
            "perp_ccxt": str(item.get("perp_ccxt") or f"{base}/USDT:USDT"),
            "matched_strategy": "STRATEGY_A",
            "side": side,
            "score": score,
            "last_price": last_price,
            "atr_pct_15m": round(atr_pct_15m, 6),
            "volume_ratio_15m": round(vol_ratio, 4),
            "spread_pct": round(float(item.get("spread_pct") or 0.0), 5),
            "quote_volume_24h": round(float(item.get("quote_volume_24h") or 0.0), 2),
            "metrics": {
                "htf_bias": htf_bias,
                "momentum_score": round(momentum_score, 4),
                "ema9_15m": round(ema9, 8),
                "ema21_15m": round(ema21, 8),
                "strategy_b_skip_reason": res_b.get("reason"),
            },
        }
    return None


async def _default_fetch_ccxt_exchange_markets(
    exchange_id: str,
    *,
    min_quote_vol_usdt: float = DEFAULT_MIN_QUOTE_VOL_USDT,
    max_spread_pct: float = DEFAULT_MAX_SPREAD_PCT,
    top_n: int = DEFAULT_TOP_PER_EXCHANGE,
) -> list[dict[str, Any]]:
    """Fetch top liquid perpetual tickers + 15m/1h OHLCV directly via public ccxt."""
    import ccxt.async_support as ccxt_async
    from config.blacklist import is_hard_blacklisted

    ex_cls = getattr(ccxt_async, exchange_id, None)
    if ex_cls is None:
        return []
    opts: dict[str, Any] = {"enableRateLimit": True, "timeout": 15000}
    if exchange_id == "binance":
        opts["options"] = {"defaultType": "future"}
    elif exchange_id in {"bybit", "okx"}:
        opts["options"] = {"defaultType": "swap"}

    ex = ex_cls(opts)
    results: list[dict[str, Any]] = []
    try:
        markets = await ex.load_markets()
        tickers = await ex.fetch_tickers()
        candidates: list[tuple[float, str, str, float, float]] = []
        for sym, tk in (tickers or {}).items():
            mkt = markets.get(sym) or {}
            if not mkt.get("active", True):
                continue
            if not (mkt.get("swap") or mkt.get("future")):
                continue
            if str(mkt.get("quote") or "").upper() != "USDT":
                continue
            base = str(mkt.get("base") or "").upper()
            blocked, _ = is_hard_blacklisted(base)
            if blocked or not base:
                continue
            qvol = float(tk.get("quoteVolume") or 0.0)
            last_px = float(tk.get("last") or tk.get("close") or 0.0)
            bid = float(tk.get("bid") or 0.0)
            ask = float(tk.get("ask") or 0.0)
            spread_pct = ((ask - bid) / last_px * 100.0) if (bid > 0 and ask > 0 and last_px > 0) else 0.0
            if qvol < min_quote_vol_usdt or last_px <= 0:
                continue
            if max_spread_pct > 0 and spread_pct > max_spread_pct:
                continue
            candidates.append((qvol, sym, f"{base}USDT", last_px, spread_pct))

        candidates.sort(key=lambda x: x[0], reverse=True)
        sem = asyncio.Semaphore(6)

        async def _fetch_one(qvol: float, ccxt_sym: str, ticker_sym: str, last_px: float, spread_pct: float):
            async with sem:
                try:
                    ohlcv_15m = await ex.fetch_ohlcv(ccxt_sym, timeframe="15m", limit=35)
                    ohlcv_1h = await ex.fetch_ohlcv(ccxt_sym, timeframe="1h", limit=30)
                    return {
                        "exchange": exchange_id,
                        "symbol": ticker_sym,
                        "perp_ccxt": ccxt_sym,
                        "last_price": last_px,
                        "spread_pct": spread_pct,
                        "quote_volume_24h": qvol,
                        "ohlcv_15m": ohlcv_15m or [],
                        "ohlcv_1h": ohlcv_1h or [],
                    }
                except Exception:
                    return None

        fetched = await asyncio.gather(*[_fetch_one(*c) for c in candidates[:top_n]])
        results = [item for item in fetched if item is not None]
    finally:
        try:
            await ex.close()
        except Exception:
            pass
    return results


def build_ccxt_universe_graph(
    *,
    market_fetcher: Callable[[str], Awaitable[list[dict[str, Any]]]] | None = None,
):
    """Build and compile the 3-node LangGraph CCXT Universe & Strategy A/B Sub-Agent."""
    fetcher = market_fetcher or _default_fetch_ccxt_exchange_markets

    async def ingest_ccxt_markets_node(state: CCXTUniverseState) -> dict[str, Any]:
        exchanges = list(state.get("exchanges") or DEFAULT_EXCHANGES)
        errors = list(state.get("errors") or [])
        raw_markets: list[dict[str, Any]] = []

        async def _run_ex(ex_id: str) -> list[dict[str, Any]]:
            try:
                return await fetcher(ex_id)
            except Exception as exc:
                errors.append(f"{ex_id}: {exc}")
                logger.warning("CCXT_UNIVERSE_INGEST_ERR | exchange=%s | %s", ex_id, exc)
                return []

        batches = await asyncio.gather(*[_run_ex(ex_id) for ex_id in exchanges])
        for batch in batches:
            raw_markets.extend(batch)
        return {"raw_markets": raw_markets, "errors": errors}

    async def evaluate_strategy_ab_node(state: CCXTUniverseState) -> dict[str, Any]:
        evaluated: list[dict[str, Any]] = []
        a_cnt = 0
        b_cnt = 0
        for item in state.get("raw_markets") or []:
            res = evaluate_ticker_against_strategy_ab(item)
            if res is None:
                continue
            evaluated.append(res)
            if res["matched_strategy"] == "STRATEGY_A":
                a_cnt += 1
            elif res["matched_strategy"] == "STRATEGY_B":
                b_cnt += 1
        evaluated.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
        return {
            "evaluated_tickers": evaluated,
            "strategy_a_count": a_cnt,
            "strategy_b_count": b_cnt,
        }

    async def persist_canonical_universe_node(state: CCXTUniverseState) -> dict[str, Any]:
        db_path = init_canonical_universe_db(state.get("db_path"))
        run_id = str(state.get("run_id") or f"run-{uuid.uuid4().hex[:10]}")
        started = str(state.get("started_at_utc3") or _now_utc3_iso())
        completed = _now_utc3_iso()
        evaluated = list(state.get("evaluated_tickers") or [])
        raw_count = len(state.get("raw_markets") or [])
        a_cnt = int(state.get("strategy_a_count") or 0)
        b_cnt = int(state.get("strategy_b_count") or 0)
        errors = list(state.get("errors") or [])
        status = "OK" if not errors else ("PARTIAL" if evaluated else "ERROR")

        with _DB_LOCK:
            conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO universe_scan_runs (
                        run_id, started_at_utc3, completed_at_utc3, exchanges_json,
                        tickers_ingested, tickers_qualified, strategy_a_count, strategy_b_count,
                        status, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        started,
                        completed,
                        json.dumps(list(state.get("exchanges") or DEFAULT_EXCHANGES)),
                        raw_count,
                        len(evaluated),
                        a_cnt,
                        b_cnt,
                        status,
                        "; ".join(errors)[:500] if errors else None,
                    ),
                )
                # Replace active qualifying tickers atomically if we ingested fresh data
                if evaluated or raw_count > 0:
                    conn.execute("DELETE FROM active_strategy_tickers;")
                    for row in evaluated:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO active_strategy_tickers (
                                exchange, symbol, base_asset, perp_ccxt, matched_strategy,
                                side, score, last_price, atr_pct_15m, volume_ratio_15m,
                                spread_pct, quote_volume_24h, metrics_json, run_id, updated_at_utc3
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                row["exchange"],
                                row["symbol"],
                                row["base_asset"],
                                row["perp_ccxt"],
                                row["matched_strategy"],
                                row["side"],
                                float(row["score"]),
                                float(row["last_price"]),
                                float(row["atr_pct_15m"]),
                                float(row["volume_ratio_15m"]),
                                float(row["spread_pct"]),
                                float(row["quote_volume_24h"]),
                                json.dumps(row.get("metrics") or {}, sort_keys=True),
                                run_id,
                                completed,
                            ),
                        )
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

        logger.info(
            "CCXT_UNIVERSE_SCAN_COMPLETE | run_id=%s | ingested=%d | qualified=%d | strat_a=%d | strat_b=%d | db=%s",
            run_id,
            raw_count,
            len(evaluated),
            a_cnt,
            b_cnt,
            db_path,
        )
        return {"completed_at_utc3": completed, "persisted_count": len(evaluated)}

    graph = StateGraph(CCXTUniverseState)
    graph.add_node("ingest_ccxt_markets", ingest_ccxt_markets_node)
    graph.add_node("evaluate_strategy_ab", evaluate_strategy_ab_node)
    graph.add_node("persist_canonical_universe", persist_canonical_universe_node)
    graph.set_entry_point("ingest_ccxt_markets")
    graph.add_edge("ingest_ccxt_markets", "evaluate_strategy_ab")
    graph.add_edge("evaluate_strategy_ab", "persist_canonical_universe")
    graph.add_edge("persist_canonical_universe", END)
    return graph.compile()


async def run_ccxt_universe_scan(
    *,
    db_path: str | Path | None = None,
    exchanges: list[str] | tuple[str, ...] | None = None,
    market_fetcher: Callable[[str], Awaitable[list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Run one complete CCXT -> Strategy A/B -> canonical_strategy_universe.sqlite pass."""
    compiled = build_ccxt_universe_graph(market_fetcher=market_fetcher)
    initial: CCXTUniverseState = {
        "run_id": f"run-{uuid.uuid4().hex[:10]}",
        "db_path": str(resolve_canonical_universe_db_path(db_path)),
        "exchanges": list(exchanges or DEFAULT_EXCHANGES),
        "started_at_utc3": _now_utc3_iso(),
        "errors": [],
    }
    return await compiled.ainvoke(initial)


def read_canonical_universe_tickers(
    *,
    db_path: str | Path | None = None,
    exchange: str | None = None,
    strategy: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Read active qualifying Strategy A/B tickers exclusively from ``canonical_strategy_universe.sqlite``."""
    path = resolve_canonical_universe_db_path(db_path)
    if not path.is_file():
        return []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            clauses = []
            params: list[Any] = []
            if exchange:
                clauses.append("LOWER(exchange) = ?")
                params.append(str(exchange).strip().lower())
            if strategy:
                clauses.append("UPPER(matched_strategy) = ?")
                params.append(str(strategy).strip().upper())
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM active_strategy_tickers {where} ORDER BY score DESC LIMIT ?",
                (*params, max(1, int(limit))),
            ).fetchall()
        finally:
            conn.close()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["metrics"] = json.loads(d.get("metrics_json") or "{}")
            except Exception:
                d["metrics"] = {}
            out.append(d)
        return out
    except sqlite3.Error as exc:
        logger.debug("read_canonical_universe_tickers failed: %s", exc)
        return []
