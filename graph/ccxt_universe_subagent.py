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
import math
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
# Broad-market defaults: discover every liquid USDT perpetual, not a top-25
# sample.  5M quote volume and 0.08% spread are execution-safety filters only.
DEFAULT_MIN_QUOTE_VOL_USDT = float(os.getenv("CCXT_UNIVERSE_MIN_QUOTE_VOL_USDT", "5000000") or 5_000_000)
DEFAULT_MAX_SPREAD_PCT = float(os.getenv("CCXT_UNIVERSE_MAX_SPREAD_PCT", "0.08") or 0.08)
DEFAULT_TOP_PER_EXCHANGE = int(os.getenv("CCXT_UNIVERSE_TOP_PER_EXCHANGE", "0") or 0)  # 0 / negative = no cap
DEFAULT_DEEP_EVAL_PER_EXCHANGE = int(os.getenv("CCXT_UNIVERSE_DEEP_EVAL_PER_EXCHANGE", "60") or 60)
DEFAULT_OHLCV_CONCURRENCY = int(os.getenv("CCXT_UNIVERSE_OHLCV_CONCURRENCY", "10") or 10)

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
                    matched_strategy TEXT NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('LONG', 'SHORT')),
                    score REAL NOT NULL DEFAULT 0.0,
                    last_price REAL NOT NULL DEFAULT 0.0,
                    atr_pct_15m REAL NOT NULL DEFAULT 0.0,
                    atr_1m_pct REAL NOT NULL DEFAULT 0.0,
                    atr_5m_pct REAL NOT NULL DEFAULT 0.0,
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
            # Migration: older deployments hard-restricted matched_strategy to
            # ('STRATEGY_A', 'STRATEGY_B') via a CHECK constraint, which silently
            # excluded every other configured strategy (STRATEGY_C / BURST and the
            # parallel scalp family) from the canonical universe. Rebuild the
            # table without that filter, preserving all existing rows.
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='active_strategy_tickers'"
            ).fetchone()
            if row and "matched_strategy IN (" in str(row[0] or ""):
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS active_strategy_tickers_migrated (
                        exchange TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        base_asset TEXT NOT NULL,
                        perp_ccxt TEXT NOT NULL,
                        matched_strategy TEXT NOT NULL,
                        side TEXT NOT NULL,
                        score REAL NOT NULL DEFAULT 0.0,
                        last_price REAL NOT NULL DEFAULT 0.0,
                        atr_pct_15m REAL NOT NULL DEFAULT 0.0,
                        atr_1m_pct REAL NOT NULL DEFAULT 0.0,
                        atr_5m_pct REAL NOT NULL DEFAULT 0.0,
                        volume_ratio_15m REAL NOT NULL DEFAULT 1.0,
                        spread_pct REAL NOT NULL DEFAULT 0.0,
                        quote_volume_24h REAL NOT NULL DEFAULT 0.0,
                        metrics_json TEXT NOT NULL DEFAULT '{}',
                        run_id TEXT NOT NULL,
                        updated_at_utc3 TEXT NOT NULL,
                        PRIMARY KEY (exchange, symbol)
                    );
                    INSERT OR REPLACE INTO active_strategy_tickers_migrated
                        SELECT exchange, symbol, base_asset, perp_ccxt, matched_strategy,
                               side, score, last_price, atr_pct_15m, 0.0, 0.0,
                               volume_ratio_15m, spread_pct, quote_volume_24h,
                               metrics_json, run_id, updated_at_utc3
                        FROM active_strategy_tickers;
                    DROP TABLE active_strategy_tickers;
                    ALTER TABLE active_strategy_tickers_migrated RENAME TO active_strategy_tickers;
                    CREATE INDEX IF NOT EXISTS idx_active_tickers_score
                        ON active_strategy_tickers(score DESC);
                    CREATE INDEX IF NOT EXISTS idx_active_tickers_strategy
                        ON active_strategy_tickers(matched_strategy, side);
                    """
                )
            # Migration: add the 1m/5m ATR columns to pre-existing databases.
            existing_cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(active_strategy_tickers)").fetchall()
            }
            for col in ("atr_1m_pct", "atr_5m_pct"):
                if col not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE active_strategy_tickers ADD COLUMN {col} REAL NOT NULL DEFAULT 0.0"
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


def _ema_last(values: list[float], period: int) -> float:
    return _ema(values[-max(period * 3, period + 1):], period) if values else 0.0


def _volume_ratio(ohlcv: list[list[float]], lookback: int = 20) -> float:
    if len(ohlcv) < 3:
        return 1.0
    vols = [float(row[5] or 0.0) for row in ohlcv]
    prior = vols[-lookback - 1:-1] or vols[:-1]
    if not prior:
        return 1.0
    avg = sum(prior) / len(prior)
    return (vols[-1] / avg) if avg > 0 else 1.0


def compute_ticker_fallback_metrics(item: dict[str, Any]) -> dict[str, float]:
    """Non-zero ATR/score proxy from 24h ticker high/low when REST OHLCV is pending.

    This is only a warmup value for universe breadth; the parallel node replaces
    it with real 1m/5m ATR as soon as candle history is available.
    """
    last = float(item.get("last_price") or 0.0)
    high = float(item.get("high_24h") or 0.0)
    low = float(item.get("low_24h") or 0.0)
    pct = abs(float(item.get("percentage_24h") or 0.0))
    if last <= 0:
        return {}
    day_range_pct = ((high - low) / last * 100.0) if high > low > 0 else pct
    if day_range_pct <= 0:
        day_range_pct = 0.10
    atr1 = max(0.005, day_range_pct / math.sqrt(1440.0))
    atr5 = atr1 * math.sqrt(5.0)
    atr15 = atr1 * math.sqrt(15.0)
    qvol = max(float(item.get("quote_volume_24h") or 0.0), 1.0)
    spread = max(float(item.get("spread_pct") or 0.0), 0.0)
    liquidity = _clamp(math.log10(qvol) / 10.0, 0.0, 1.0)
    spread_quality = _clamp(1.0 - spread / 0.20, 0.0, 1.0)
    volatility = _clamp(atr1 / 0.60, 0.0, 1.0)
    score = 1.0 + 2.5 * liquidity + 1.5 * spread_quality + 2.0 * volatility
    return {
        "atr_1m_pct": round(atr1, 6),
        "atr_5m_pct": round(atr5, 6),
        "atr_15m_pct": round(atr15, 6),
        "volume_ratio": 1.0,
        "scalp_score": round(_clamp(score, 0.01, 10.0), 4),
    }


def _scanner_candidate_row(item: dict[str, Any], metrics: dict[str, float]) -> dict[str, Any] | None:
    """Build a canonical scanner row for an eligible pair not matching A/B."""
    symbol = str(item.get("symbol") or "").upper()
    base = symbol[:-4] if symbol.endswith("USDT") and len(symbol) > 4 else symbol
    if not base or not metrics:
        return None
    pct = float(item.get("percentage_24h") or 0.0)
    side = "LONG" if pct >= 0 else "SHORT"
    return {
        "exchange": str(item.get("exchange") or "").lower(),
        "symbol": symbol,
        "base_asset": base,
        "perp_ccxt": str(item.get("perp_ccxt") or f"{base}/USDT:USDT"),
        "matched_strategy": "SCANNER",
        "side": side,
        "score": float(metrics.get("scalp_score") or 0.0),
        "last_price": float(item.get("last_price") or 0.0),
        "atr_pct_15m": float(metrics.get("atr_15m_pct") or 0.0) / 100.0,
        "atr_1m_pct": float(metrics.get("atr_1m_pct") or 0.0),
        "atr_5m_pct": float(metrics.get("atr_5m_pct") or 0.0),
        "volume_ratio_15m": float(metrics.get("volume_ratio") or 1.0),
        "spread_pct": float(item.get("spread_pct") or 0.0),
        "quote_volume_24h": float(item.get("quote_volume_24h") or 0.0),
        "metrics": {"source": "broad_scanner", "pct_24h": pct},
    }


def _safe_pct(value: Any) -> float:
    try:
        v = float(value or 0.0)
        return v if math.isfinite(v) and v >= 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def compute_scalp_metrics(item: dict[str, Any]) -> dict[str, float] | None:
    """Derive real 1m/5m ATR percentages and a 0-10 scalp score.

    The tracked-universe table used to hardcode ``atr_1m_pct=0`` because the
    scanner only fetched 15m/1h candles.  This function requires genuine
    ``ohlcv_1m``/``ohlcv_5m`` rows, warms a missing timeframe from the next
    longer timeframe when necessary, and returns ``None`` when no usable
    candle history exists so callers never persist a silent 0.00 score.
    """
    o1 = list(item.get("ohlcv_1m") or [])
    o5 = list(item.get("ohlcv_5m") or [])
    o15 = list(item.get("ohlcv_15m") or [])
    last_price = float(item.get("last_price") or 0.0)
    if last_price <= 0:
        for rows in (o1, o5, o15):
            if rows:
                last_price = float(rows[-1][4] or 0.0)
                if last_price > 0:
                    break
    if last_price <= 0:
        return None

    atr1 = _compute_atr_pct(o1, 14) * 100.0
    atr5 = _compute_atr_pct(o5, 14) * 100.0
    atr15 = _compute_atr_pct(o15, 14) * 100.0

    # Timeframe scaling fallback (volatility scales with sqrt(time)).  A 5m
    # ATR can warm a missing 1m buffer and a 15m ATR can warm both, so a coin
    # is never scored at exactly 0.00 just because one REST fetch was slow.
    if atr1 <= 0.0 and atr5 > 0.0:
        atr1 = atr5 / math.sqrt(5.0)
    if atr1 <= 0.0 and atr15 > 0.0:
        atr1 = atr15 / math.sqrt(15.0)
    if atr5 <= 0.0 and atr1 > 0.0:
        atr5 = atr1 * math.sqrt(5.0)
    if atr5 <= 0.0 and atr15 > 0.0:
        atr5 = atr15 / math.sqrt(3.0)
    if atr1 <= 0.0 or atr5 <= 0.0:
        return None

    qvol = _safe_pct(item.get("quote_volume_24h"))
    spread = _safe_pct(item.get("spread_pct"))
    volume_ratio = _volume_ratio(o1 or o5)

    closes = [float(r[4]) for r in (o1 or o5) if len(r) >= 6]
    trend = 0.0
    if len(closes) >= 21:
        ema9 = _ema_last(closes, 9)
        ema21 = _ema_last(closes, 21)
        trend = _clamp(abs(ema9 - ema21) / last_price / 0.004, 0.0, 1.0)

    liquidity = _clamp(math.log10(max(qvol, 1.0)) / 10.0, 0.0, 1.0)
    spread_quality = _clamp(1.0 - spread / 0.20, 0.0, 1.0)
    volatility = _clamp(atr1 / 0.60, 0.0, 1.0)
    volume = _clamp((volume_ratio - 0.5) / 2.0, 0.0, 1.0)
    score = 1.0 + 2.5 * liquidity + 1.5 * spread_quality + 2.0 * volatility + 1.5 * trend + 1.5 * volume
    return {
        "atr_1m_pct": round(atr1, 6),
        "atr_5m_pct": round(atr5, 6),
        "atr_15m_pct": round(atr15, 6),
        "volume_ratio": round(volume_ratio, 4),
        "scalp_score": round(_clamp(score, 0.01, 10.0), 4),
    }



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
    scalp = compute_scalp_metrics(item) or {}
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
            "atr_1m_pct": float(scalp.get("atr_1m_pct") or round(atr_pct_15m * 100.0 / math.sqrt(15.0), 6)),
            "atr_5m_pct": float(scalp.get("atr_5m_pct") or round(atr_pct_15m * 100.0 / math.sqrt(3.0), 6)),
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
            "atr_1m_pct": float(scalp.get("atr_1m_pct") or round(atr_pct_15m * 100.0 / math.sqrt(15.0), 6)),
            "atr_5m_pct": float(scalp.get("atr_5m_pct") or round(atr_pct_15m * 100.0 / math.sqrt(3.0), 6)),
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
    deep_n: int = DEFAULT_DEEP_EVAL_PER_EXCHANGE,
) -> list[dict[str, Any]]:
    """Discover every eligible USDT perpetual and warm real 1m/5m candles.

    Universe discovery uses one batched ``fetch_tickers()`` per exchange.  All
    eligible linear swaps are returned (``top_n<=0`` means no cap), with real
    1m/5m OHLCV for every pair.  The heavier 15m/1h Strategy A/B evaluation is
    limited to the most liquid ``deep_n`` pairs per exchange so the broad scan
    remains rate-limit safe.
    """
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
    try:
        markets = await ex.load_markets()
        tickers = await ex.fetch_tickers()
        candidates: list[dict[str, Any]] = []
        for sym, tk in (tickers or {}).items():
            mkt = markets.get(sym) or {}
            if not mkt.get("active", True):
                continue
            if not (mkt.get("swap") or mkt.get("future")):
                continue
            if mkt.get("linear") is False:
                continue
            if str(mkt.get("quote") or "").upper() != "USDT":
                continue
            base = str(mkt.get("base") or "").upper()
            from services.risk_guards import (
                MAJOR_PERP_WHITELIST_BASES,
                is_tradfi_or_non_crypto,
            )

            blocked, _ = is_hard_blacklisted(base)
            if blocked or not base or is_tradfi_or_non_crypto(base):
                continue
            if (
                os.getenv("RESTRICT_MAJOR_PERP_UNIVERSE", "true").strip().lower()
                in {"1", "true", "yes", "on"}
                and base not in MAJOR_PERP_WHITELIST_BASES
            ):
                continue
            last_px = float(tk.get("last") or tk.get("close") or 0.0)
            if last_px <= 0:
                continue
            qvol = float(tk.get("quoteVolume") or 0.0)
            if qvol <= 0:
                # OKX/linear swaps often omit quoteVolume; derive it from the
                # raw 24h base-currency volume and the contract size.
                info = tk.get("info") or {}
                base_vol = float(info.get("volCcy24h") or tk.get("baseVolume") or 0.0)
                if base_vol > 0:
                    qvol = base_vol * last_px
                else:
                    contracts = float(tk.get("baseVolume") or 0.0)
                    contract_size = float(mkt.get("contractSize") or 1.0)
                    qvol = contracts * contract_size * last_px
            bid = float(tk.get("bid") or 0.0)
            ask = float(tk.get("ask") or 0.0)
            mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else last_px
            spread_pct = ((ask - bid) / mid * 100.0) if (bid > 0 and ask > 0 and mid > 0) else 0.0
            if qvol < min_quote_vol_usdt:
                continue
            if max_spread_pct > 0 and spread_pct > max_spread_pct:
                continue
            candidates.append(
                {
                    "qvol": qvol,
                    "ccxt_sym": sym,
                    "ticker_sym": f"{base}USDT",
                    "last_price": last_px,
                    "spread_pct": spread_pct,
                    "percentage": float(tk.get("percentage") or 0.0),
                    "high_24h": float(tk.get("high") or 0.0),
                    "low_24h": float(tk.get("low") or 0.0),
                    "base_volume": float(tk.get("baseVolume") or 0.0),
                    "contract_size": float(mkt.get("contractSize") or 1.0),
                }
            )

        candidates.sort(key=lambda x: x["qvol"], reverse=True)
        if top_n and top_n > 0:
            candidates = candidates[: int(top_n)]
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        exclusive_d = is_strategy_d_exclusive_enabled()
        deep_symbols = (
            set()
            if exclusive_d
            else (
                {c["ccxt_sym"] for c in candidates[: max(0, int(deep_n))]}
                if deep_n and deep_n > 0
                else {c["ccxt_sym"] for c in candidates}
            )
        )
        sem = asyncio.Semaphore(DEFAULT_OHLCV_CONCURRENCY)

        async def _fetch_one(c: dict[str, Any]) -> dict[str, Any] | None:
            async with sem:
                async def _tf(timeframe: str, limit: int) -> list[list[float]]:
                    try:
                        return await ex.fetch_ohlcv(c["ccxt_sym"], timeframe=timeframe, limit=limit) or []
                    except Exception:
                        return []

                ohlcv_1m, ohlcv_5m = await asyncio.gather(
                    _tf("1m", 80), _tf("5m", 35)
                )
                ohlcv_15m: list[list[float]] = []
                ohlcv_1h: list[list[float]] = []
                if not exclusive_d and c["ccxt_sym"] in deep_symbols:
                    ohlcv_15m, ohlcv_1h = await asyncio.gather(
                        _tf("15m", 35), _tf("1h", 30)
                    )
                return {
                    "exchange": exchange_id,
                    "symbol": c["ticker_sym"],
                    "perp_ccxt": c["ccxt_sym"],
                    "last_price": c["last_price"],
                    "spread_pct": c["spread_pct"],
                    "quote_volume_24h": c["qvol"],
                    "percentage_24h": c["percentage"],
                    "high_24h": c["high_24h"],
                    "low_24h": c["low_24h"],
                    "base_volume": c["base_volume"],
                    "contract_size": c["contract_size"],
                    "ohlcv_1m": ohlcv_1m,
                    "ohlcv_5m": ohlcv_5m,
                    "ohlcv_15m": ohlcv_15m,
                    "ohlcv_1h": ohlcv_1h,
                }

        fetched = await asyncio.gather(*[_fetch_one(c) for c in candidates])
        return [item for item in fetched if item is not None]
    finally:
        try:
            await ex.close()
        except Exception:
            pass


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
        from config.blacklist import is_hard_blacklisted
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled():
            evaluated_d: list[dict[str, Any]] = []
            for item in state.get("raw_markets") or []:
                symbol = str(item.get("symbol") or "").upper()
                base = symbol[:-4] if symbol.endswith("USDT") and len(symbol) > 4 else symbol
                blocked, resolved_base = is_hard_blacklisted(base or symbol)
                if blocked or not (resolved_base or base):
                    continue
                metrics = compute_scalp_metrics(item) or compute_ticker_fallback_metrics(item)
                if not metrics:
                    continue
                row = _scanner_candidate_row(item, metrics)
                if row is None:
                    continue
                row["matched_strategy"] = "STRATEGY_D"
                row["metrics"] = {
                    "source": "strategy_d_ccxt_discovery",
                    "pct_24h": float(item.get("percentage_24h") or 0.0),
                    "volume_ratio": float(metrics.get("volume_ratio") or 1.0),
                }
                evaluated_d.append(row)
            evaluated_d.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
            return {
                "evaluated_tickers": evaluated_d,
                "strategy_a_count": 0,
                "strategy_b_count": 0,
            }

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
        raw_markets = list(state.get("raw_markets") or [])
        raw_count = len(raw_markets)
        a_cnt = int(state.get("strategy_a_count") or 0)
        b_cnt = int(state.get("strategy_b_count") or 0)
        errors = list(state.get("errors") or [])
        status = "OK" if not errors else ("PARTIAL" if evaluated else "ERROR")

        # Persist the full eligible universe, not only Strategy A/B qualifiers.
        # Non-qualifying liquid perps still need to be tracked by the broad
        # parallel scalp scanner and the OpportunityHunter.
        from config.blacklist import is_hard_blacklisted
        from services.strategy_d_scalper import STRATEGY_D_ID, is_strategy_d_exclusive_enabled

        exclusive_d = is_strategy_d_exclusive_enabled()
        eval_by_key: dict[tuple[str, str], dict[str, Any]] = {
            (str(ev.get("exchange") or "").lower(), str(ev.get("symbol") or "").upper()): dict(ev)
            for ev in evaluated
        }
        canonical_rows: list[dict[str, Any]] = []
        for item in raw_markets:
            exch = str(item.get("exchange") or "").strip().lower()
            sym = str(item.get("symbol") or "").strip().upper()
            if not exch or not sym:
                continue
            base_guess = sym[:-4] if sym.endswith("USDT") and len(sym) > 4 else sym
            blocked, _ = is_hard_blacklisted(base_guess)
            if blocked:
                continue
            ev = eval_by_key.get((exch, sym))
            if ev is None:
                metrics = compute_scalp_metrics(item) or compute_ticker_fallback_metrics(item)
                if not metrics:
                    continue
                ev = _scanner_candidate_row(item, metrics)
            if ev is None:
                continue
            if exclusive_d:
                ev["matched_strategy"] = "STRATEGY_D"
            canonical_rows.append(ev)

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
                # Replace the full active universe atomically if we ingested fresh data
                if canonical_rows or raw_count > 0:
                    conn.execute("DELETE FROM active_strategy_tickers;")
                    for row in canonical_rows:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO active_strategy_tickers (
                                exchange, symbol, base_asset, perp_ccxt, matched_strategy,
                                side, score, last_price, atr_pct_15m, atr_1m_pct, atr_5m_pct,
                                volume_ratio_15m, spread_pct, quote_volume_24h,
                                metrics_json, run_id, updated_at_utc3
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                                float(row.get("atr_1m_pct") or 0.0),
                                float(row.get("atr_5m_pct") or 0.0),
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

        # Mirror the exact ingested universe into the dedicated scalping DB so
        # the micro-scalp feed subscribes to the scanner universe (primary
        # watchlist source; evaluated metrics enrich the rows where available).
        try:
            from services.scalping_db import (
                ACTIVE_SCALPING_STRATEGY_ID,
                replace_universe_tickers,
            )

            # Tag unscored mirror rows with the strategy the cascade engine is
            # ACTUALLY running right now (strategy_brain_control.active_strategy_id,
            # e.g. scalp_momentum_burst / STRATEGY_C-BURST lane) instead of a
            # hardcoded legacy default, so the panel scanner shows candidates
            # across every active strategy, not just one slot.
            try:
                from services.strategy_brain_db import get_strategy_brain_db

                active_default = str(
                    get_strategy_brain_db().get_brain_snapshot().get("active_strategy_id")
                    or ACTIVE_SCALPING_STRATEGY_ID
                )
            except Exception:
                active_default = str(ACTIVE_SCALPING_STRATEGY_ID)

            eval_by_key: dict[tuple[str, str], dict[str, Any]] = {}
            for ev in evaluated:
                eval_by_key[(str(ev.get("exchange") or "").lower(),
                             str(ev.get("symbol") or "").upper())] = dict(ev)

            # Last-known-good metrics: if a REST candle fetch is still warming
            # up, keep the previous real ATR/score instead of zeroing the row.
            previous_metrics: dict[tuple[str, str], dict[str, float]] = {}
            try:
                from services.scalping_db import SCALPING_DB_PATH

                if SCALPING_DB_PATH.is_file():
                    pconn = sqlite3.connect(f"file:{SCALPING_DB_PATH}?mode=ro", uri=True, timeout=3.0)
                    try:
                        for row in pconn.execute(
                            "SELECT exchange, symbol, atr_1m_pct, atr_5m_pct, atr_15m_pct, scalp_score "
                            "FROM scalp_universe_tickers"
                        ):
                            if float(row[2] or 0.0) > 0 and float(row[3] or 0.0) > 0:
                                previous_metrics[(str(row[0]).lower(), str(row[1]).upper())] = {
                                    "atr_1m_pct": float(row[2]),
                                    "atr_5m_pct": float(row[3]),
                                    "atr_15m_pct": float(row[4] or 0.0),
                                    "scalp_score": float(row[5] or 0.0),
                                }
                    finally:
                        pconn.close()
            except Exception:
                previous_metrics = {}

            scalp_rows: list[dict[str, Any]] = []
            for item in state.get("raw_markets") or []:
                exch = str(item.get("exchange") or "").strip().lower()
                sym = str(item.get("symbol") or "").strip().upper()
                if not exch or not sym:
                    continue
                base = sym[:-4] if sym.endswith("USDT") and len(sym) > 4 else sym
                ev = eval_by_key.get((exch, sym)) or {}
                metrics = compute_scalp_metrics(item)
                if metrics is None:
                    metrics = previous_metrics.get((exch, sym))
                if metrics is None:
                    metrics = compute_ticker_fallback_metrics(item)
                if not metrics:
                    # Never persist a tracked coin with a silent zero ATR/score.
                    logger.warning(
                        "SCALP_CANDLE_WARMUP_MISSING | %s:%s has no usable candle/ticker metrics",
                        exch, sym,
                    )
                    continue
                prev_score = float(metrics.get("scalp_score") or 0.0)
                ev_score = float(ev.get("score") or 0.0)
                scalp_rows.append(
                    {
                        "id": f"{exch}:{sym}",
                        "exchange": exch,
                        "symbol": sym,
                        "base_asset": base,
                        "volume_24h_usd": float(item.get("quote_volume_24h") or 0.0),
                        "spread_pct": float(item.get("spread_pct") or 0.0),
                        "atr_1m_pct": float(metrics.get("atr_1m_pct") or 0.0),
                        "atr_5m_pct": float(metrics.get("atr_5m_pct") or 0.0),
                        "atr_15m_pct": float(metrics.get("atr_15m_pct") or 0.0),
                        "scalp_score": max(prev_score, ev_score),
                        "bias": str(ev.get("side") or "neutral").lower(),
                        "active_strategy_id": (
                            STRATEGY_D_ID
                            if exclusive_d
                            else str(ev.get("matched_strategy") or active_default)
                        ),
                        "last_price": float(
                            item.get("last_price") or ev.get("last_price") or 0.0
                        ),
                        "updated_at_utc3": completed,
                    }
                )
            if scalp_rows:
                # A symbol can appear under more than one contract alias on the
                # same venue; the mirror table is keyed by exchange:symbol.
                dedup_rows: dict[str, dict[str, Any]] = {}
                for row in scalp_rows:
                    key = str(row.get("id") or "")
                    prev = dedup_rows.get(key)
                    if prev is None or float(row.get("scalp_score") or 0.0) >= float(prev.get("scalp_score") or 0.0):
                        dedup_rows[key] = row
                replace_universe_tickers(list(dedup_rows.values()))
                logger.info(
                    "SCALP_UNIVERSE_PERSISTED | rows=%d | run_id=%s",
                    len(dedup_rows), run_id,
                )
        except Exception as exc:
            logger.warning("SCALP_UNIVERSE_PERSIST_ERR | run_id=%s | %s", run_id, exc)

        logger.info(
            "CCXT_UNIVERSE_SCAN_COMPLETE | run_id=%s | ingested=%d | persisted=%d | qualified=%d | strat_a=%d | strat_b=%d | db=%s",
            run_id,
            raw_count,
            len(canonical_rows),
            len(evaluated),
            a_cnt,
            b_cnt,
            db_path,
        )
        return {"completed_at_utc3": completed, "persisted_count": len(canonical_rows)}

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
    limit: int = 2000,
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
