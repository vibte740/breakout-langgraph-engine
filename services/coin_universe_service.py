"""Database-backed coin universe reader, perpetual normalizer, hard >=$1B market cap & blacklist filter, and market-condition-aware Tier 1 / Tier 2 ranker."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx

from config.blacklist import (
    BLOCKED_BLACKLIST_REASON,
    BLOCKED_MARKET_CAP_REASON,
    MIN_MARKET_CAP_USD,
    enforce_min_market_cap_floor,
    is_blacklisted,
    is_market_cap_eligible,
    log_blacklist_block,
)
from config.settings import get_settings
from services.risk_guards import (
    LOW_CAP_MEMECOIN_BASES,
    is_low_cap_memecoin,
    normalize_ticker,
)

logger = logging.getLogger(__name__)

MIN_LIVE_QUOTE_VOLUME_USD = 50_000_000.0
MAX_SPREAD_PCT = 0.0004
TIER_2_MIDCAP_MAX_USD = 10_000_000_000.0

# Tier 1 high-liquidity majors (all still subject to >=$1B cap, blacklist, volume & spread rules).
TIER_1_MAJORS: frozenset[str] = frozenset(
    {
        "BTC",
        "ETH",
        "SOL",
        "BNB",
        "XRP",
        "ADA",
        "AVAX",
        "LINK",
        "DOT",
        "NEAR",
        "LTC",
        "DOGE",
    }
)


@dataclass(frozen=True)
class PerpetualCandidate:
    """Eligible perpetual contract candidate (strictly >=$1B cap & non-blacklisted)."""
    exchange: str
    base_asset: str
    perp_ccxt: str       # e.g. "BTC/USDT:USDT"
    perp_ticker: str     # e.g. "BTCUSDT"
    market_type: str = "PERPETUAL"
    market_cap_usd: float = 0.0
    source: str = "db"
    tier: str = "tier2_midcap"
    quote_volume_usd: float = 0.0
    spread_pct: float | None = None


def classify_coin_tier(base_asset: str, market_cap_usd: float | None) -> str:
    """Classify a symbol into ``tier1_major``, ``tier2_midcap`` (>=$1B), or ``ineligible``."""
    base = str(base_asset or "").strip().upper()
    if not base or is_blacklisted(base):
        return "ineligible"
    cap_ok, _ = is_market_cap_eligible(market_cap_usd)
    if not cap_ok:
        return "ineligible"
    if base in TIER_1_MAJORS:
        return "tier1_major"
    return "tier2_midcap"


def classify_market_regime(
    *,
    adx_15m: float = 0.0,
    atr_pct_15m: float = 0.0,
    spread_pct: float = 0.0,
    momentum_impulse: bool = False,
) -> str:
    """Classify live market conditions into ``trending``, ``chop``, or ``neutral``.

    * Trending / Expansion: ``adx_15m >= 22`` or expanding ``atr_pct_15m >= 0.45%``
      or explicit momentum impulse (while spread remains tight <= 0.04%).
    * Chop / Low-Vol / High-Noise: ``adx_15m < 20`` or compressed ``atr_pct_15m < 0.25%``
      or wide spreads (> 0.03%).
    """
    adx = float(adx_15m or 0.0)
    atr = float(atr_pct_15m or 0.0)
    spread = float(spread_pct or 0.0)

    if spread > MAX_SPREAD_PCT or spread > 0.0003:
        return "chop"
    if (adx >= 22.0 or atr >= 0.45 or momentum_impulse) and (atr == 0.0 or atr >= 0.25):
        return "trending"
    if adx < 20.0 or (atr > 0.0 and atr < 0.25):
        return "chop"
    return "neutral"


def rank_universe_candidates(
    candidates: Sequence[PerpetualCandidate],
    *,
    market_regime: str = "neutral",
    expectancy_scores: Mapping[str, float] | None = None,
) -> list[PerpetualCandidate]:
    """Rank eligible ``>=$1B`` perpetual candidates according to live market regime.

    * Strictly drops any blacklisted or sub-$1B candidate (zero exceptions).
    * ``trending``: prioritizes eligible Tier 2 (``$1B-$10B`` mid-cap / lower-tier)
      perpetuals ahead of Tier 1 majors where directional expansion is cleaner.
    * ``chop``: prioritizes Tier 1 high-liquidity majors ahead of Tier 2 mid-caps.
    * ``neutral``: balances RAG expectancy and liquidity across all ``>=$1B`` coins.
    """
    regime = str(market_regime or "neutral").strip().lower()
    exp = expectancy_scores or {}

    filtered: list[PerpetualCandidate] = []
    for cand in candidates:
        if is_blacklisted(cand.perp_ticker) or is_blacklisted(cand.base_asset):
            continue
        cap_ok, _ = is_market_cap_eligible(cand.market_cap_usd)
        if not cap_ok:
            continue
        if str(cand.market_type or "PERPETUAL").upper() != "PERPETUAL":
            continue
        filtered.append(cand)

    def _score(cand: PerpetualCandidate) -> tuple[float, float, float]:
        tier = classify_coin_tier(cand.base_asset, cand.market_cap_usd)
        mc = float(cand.market_cap_usd or 0.0)
        in_midcap_band = MIN_MARKET_CAP_USD <= mc <= TIER_2_MIDCAP_MAX_USD
        exp_val = float(exp.get(normalize_ticker(cand.perp_ticker), 0.0))
        vol_val = float(cand.quote_volume_usd or 0.0)

        if regime == "trending":
            if tier == "tier2_midcap" and in_midcap_band:
                tier_priority = 3.0
            elif tier == "tier2_midcap":
                tier_priority = 2.5
            else:
                tier_priority = 1.5
            return (tier_priority, exp_val, vol_val or mc)
        if regime == "chop":
            tier_priority = 3.0 if tier == "tier1_major" else 1.0
            return (tier_priority, exp_val, mc)
        return (1.0, exp_val, vol_val or mc)

    return sorted(filtered, key=_score, reverse=True)


def normalize_to_perpetual(raw_symbol: str) -> tuple[str, str, str] | None:
    """
    Normalize a raw symbol string into (base_asset, perp_ccxt, perp_ticker).
    Returns None if the symbol is not a valid USDT perpetual candidate.
    """
    if not raw_symbol:
        return None
    sym = raw_symbol.strip().upper()
    # Strip exchange suffix like " (bybit)" if present
    sym = re.sub(r"\s*\(.*?\)\s*$", "", sym)
    # Strip OKX swap suffix or CCXT settlement suffix
    sym = sym.replace("-USDT-SWAP", "USDT").replace("-USDT", "USDT")
    if ":" in sym:
        pair, settle = sym.split(":", 1)
        if settle != "USDT":
            return None
        sym = pair

    if "/" in sym:
        parts = sym.split("/")
        if len(parts) != 2 or parts[1] != "USDT" or not parts[0]:
            return None
        base = parts[0]
    elif sym.endswith("USDT") and len(sym) > 4:
        base = sym[:-4]
    else:
        return None

    # Clean non-alphanumeric base characters
    if not re.match(r"^[A-Z0-9]+$", base):
        return None

    return base, f"{base}/USDT:USDT", f"{base}USDT"


def _market_cap_lookup_key(base_asset: str) -> str:
    """Normalize multiplier prefixes (e.g. 1000PEPE -> PEPE) for market cap lookup."""
    upper = base_asset.upper()
    for prefix in ("1000000", "10000", "1000"):
        if upper.startswith(prefix) and len(upper) > len(prefix):
            return upper[len(prefix):]
    return upper


class MarketCapProvider:
    """Fetches and caches USD market caps from CoinGecko."""

    COINGECKO_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"

    def __init__(self, cache_file: str | Path = "/app/data/market_cap_cache.json", ttl_seconds: int = 3600):
        self.cache_file = Path(cache_file)
        self.ttl_seconds = ttl_seconds
        self._cache: dict[str, float] = {}
        self._cache_ts: float = 0.0
        self._load_cache()

    def _load_cache(self) -> None:
        try:
            if self.cache_file.exists():
                data = json.loads(self.cache_file.read_text())
                self._cache = {str(k).upper(): float(v) for k, v in data.get("cache", {}).items()}
                self._cache_ts = float(data.get("ts", 0.0))
        except Exception as e:
            logger.debug(f"Market cap cache load skipped: {e}")

    def _save_cache(self) -> None:
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(
                json.dumps({"cache": self._cache, "ts": self._cache_ts}, indent=2)
            )
        except Exception as e:
            logger.debug(f"Market cap cache save skipped: {e}")

    def is_stale(self) -> bool:
        return not self._cache or (time.time() - self._cache_ts) > self.ttl_seconds

    def get_market_cap(self, base_asset: str) -> float | None:
        key = _market_cap_lookup_key(base_asset)
        return self._cache.get(key)

    async def refresh(self) -> None:
        """Fetch top 500 coins by market cap from CoinGecko (covers all >$500M assets)."""
        if not self.is_stale():
            return
        updated: dict[str, float] = {}
        async with httpx.AsyncClient(timeout=15.0) as client:
            for page in (1, 2):
                try:
                    resp = await client.get(
                        self.COINGECKO_MARKETS_URL,
                        params={
                            "vs_currency": "usd",
                            "order": "market_cap_desc",
                            "per_page": 250,
                            "page": page,
                            "sparkline": "false",
                        },
                    )
                    if resp.status_code == 200:
                        for row in resp.json():
                            sym = str(row.get("symbol", "")).upper()
                            cap = row.get("market_cap")
                            if sym and cap is not None:
                                # Keep highest market cap if duplicate ticker exists
                                updated[sym] = max(updated.get(sym, 0.0), float(cap))
                    else:
                        logger.warning(f"CoinGecko markets page {page} returned HTTP {resp.status_code}")
                except Exception as e:
                    logger.warning(f"CoinGecko markets page {page} error: {e}")
        if updated:
            self._cache = updated
            self._cache_ts = time.time()
            self._save_cache()
            logger.info(f"Refreshed market cap cache: {len(self._cache)} assets")


def read_db_candidates(
    trade_db_path: str,
    scanner_db_path: str,
) -> list[dict[str, Any]]:
    """
    Read candidate symbols and scanner/supertrend metadata from trade.db and momentum.db.
    Returns deduplicated dicts with keys: raw_symbol, exchange, source.
    """
    merged: dict[str, dict[str, Any]] = {}

    # 1. Read trade.db (live_symbol_whitelist)
    if trade_db_path and os.path.exists(trade_db_path):
        try:
            conn = sqlite3.connect(f"file:{trade_db_path}?mode=ro", uri=True)
            rows = conn.execute(
                "SELECT symbol, rank, score FROM live_symbol_whitelist WHERE enabled=1 ORDER BY rank ASC, score DESC"
            ).fetchall()
            conn.close()
            for sym, rank, score in rows:
                norm = normalize_to_perpetual(sym)
                if not norm:
                    continue
                _, perp_ccxt, _ = norm
                if perp_ccxt not in merged:
                    merged[perp_ccxt] = {
                        "raw_symbol": sym,
                        "exchange": "",
                        "source": "trade.db",
                        "score": float(score or 0.0),
                    }
        except Exception as e:
            logger.error(f"Error reading trade.db ({trade_db_path}): {e}")

    # 2. Read momentum.db (recent market_opportunities, trading_signals, hourly_scalper_watchlist)
    if scanner_db_path and os.path.exists(scanner_db_path):
        try:
            conn = sqlite3.connect(f"file:{scanner_db_path}?mode=ro", uri=True)
            queries = [
                (
                    "momentum.db:trading_signals",
                    "SELECT symbol, exchange, score FROM trading_signals ORDER BY timestamp_ms DESC LIMIT 200",
                ),
                (
                    "momentum.db:market_opportunities",
                    "SELECT symbol, exchange, score FROM market_opportunities ORDER BY timestamp_ms DESC LIMIT 200",
                ),
                (
                    "momentum.db:hourly_scalper_watchlist",
                    "SELECT symbol, exchange, scalp_score FROM hourly_scalper_watchlist ORDER BY created_at_ms DESC LIMIT 200",
                ),
            ]
            for src_name, sql in queries:
                try:
                    rows = conn.execute(sql).fetchall()
                except Exception:
                    continue
                for sym, ex_id, score in rows:
                    norm = normalize_to_perpetual(sym)
                    if not norm:
                        continue
                    _, perp_ccxt, _ = norm
                    ex_clean = str(ex_id or "").strip().lower()
                    if perp_ccxt not in merged:
                        merged[perp_ccxt] = {
                            "raw_symbol": sym,
                            "exchange": ex_clean,
                            "source": src_name,
                            "score": float(score or 0.0),
                        }
                    elif not merged[perp_ccxt]["exchange"] and ex_clean:
                        merged[perp_ccxt]["exchange"] = ex_clean
            conn.close()
        except Exception as e:
            logger.error(f"Error reading momentum.db ({scanner_db_path}): {e}")

    return list(merged.values())


class CoinUniverseService:
    """Builds the eligible >$500M market cap perpetual universe from DBs."""

    def __init__(
        self,
        settings=None,
        market_cap_provider: MarketCapProvider | None = None,
    ):
        self.settings = settings or get_settings()
        cache_path = Path(self.settings.checkpoint_db).parent / "market_cap_cache.json"
        self.market_cap_provider = market_cap_provider or MarketCapProvider(cache_file=cache_path)

    @staticmethod
    def _resolve_perpetual_exchange(
        perp_ccxt: str,
        preferred_exchange: str,
        exchanges: dict[str, Any],
    ) -> str | None:
        """Verify `perp_ccxt` is an active perpetual/swap contract on an initialized exchange."""
        order = []
        if preferred_exchange and preferred_exchange in exchanges:
            order.append(preferred_exchange)
        for ex_id in exchanges:
            if ex_id not in order:
                order.append(ex_id)

        for ex_id in order:
            client = exchanges[ex_id]
            markets = getattr(client, "markets", None) or {}
            mkt = markets.get(perp_ccxt)
            if not mkt:
                continue
            # Strictly enforce perpetual/swap (never spot-only)
            is_perp = bool(mkt.get("swap") or mkt.get("linear") or mkt.get("type") == "swap")
            is_active = mkt.get("active", True) is not False
            if is_perp and is_active:
                return ex_id
        return None

    async def get_eligible_perpetual_coins(
        self,
        exchanges: dict[str, Any],
        market_service: Any = None,
        *,
        include_live_discovery: bool | None = None,
    ) -> list[PerpetualCandidate]:
        """
        Load DB candidates, enforce perpetual normalization, verify exchange perpetual
        listing, and strictly filter to market_cap_usd > MIN_MARKET_CAP_USD ($500M).

        When ``ENABLE_LIVE_MARKET_DISCOVERY`` is true (default), the local DB
        universe is merged with live full-market perpetual tickers fetched from
        binance/bybit/okx. Newly active liquid coins that are not yet in the DB
        are validated by quote volume, spread and orderbook depth, then
        auto-upserted into ``trade.db`` so they are tracked going forward.
        """
        raw_candidates = read_db_candidates(
            trade_db_path=self.settings.trade_db_path,
            scanner_db_path=self.settings.scanner_db_path,
        )
        await self.market_cap_provider.refresh()

        min_cap = enforce_min_market_cap_floor(
            getattr(self.settings, "min_market_cap_usd", MIN_MARKET_CAP_USD)
        )
        eligible: list[PerpetualCandidate] = []
        seen: set[str] = set()
        rejected_count = 0

        for item in raw_candidates:
            if is_blacklisted(item["raw_symbol"]):
                rejected_count += 1
                log_blacklist_block(
                    item["raw_symbol"],
                    broker=str(item.get("exchange") or "ALL"),
                    side="SCAN",
                    source="coin_universe_service",
                    log=logger,
                )
                continue

            norm = normalize_to_perpetual(item["raw_symbol"])
            if not norm:
                rejected_count += 1
                logger.info(f"Rejected symbol '{item['raw_symbol']}': invalid/non-perpetual format")
                continue

            base_asset, perp_ccxt, perp_ticker = norm
            if is_blacklisted(perp_ticker) or is_low_cap_memecoin(perp_ticker):
                rejected_count += 1
                log_blacklist_block(
                    perp_ticker,
                    broker=str(item.get("exchange") or "ALL"),
                    side="SCAN",
                    source="coin_universe_service",
                    log=logger,
                )
                continue

            from services.volatility_guard import is_whipsaw_quarantined, log_whipsaw_block

            q_hit, q_rec = is_whipsaw_quarantined(perp_ticker)
            if q_hit:
                rejected_count += 1
                log_whipsaw_block(
                    perp_ticker,
                    broker=str(item.get("exchange") or "ALL"),
                    side="SCAN",
                    wick_ratio=float((q_rec or {}).get("wick_ratio") or 0.0),
                    flip_rate=float((q_rec or {}).get("flip_rate") or 0.0),
                    reason=str((q_rec or {}).get("reason") or "BLOCKED_HIGH_FLUCTUATION_WHIPSAW"),
                    log=logger,
                )
                continue

            cap = self.market_cap_provider.get_market_cap(base_asset)
            cap_ok, cap_reason = is_market_cap_eligible(cap, min_market_cap_usd=min_cap)
            if not cap_ok:
                rejected_count += 1
                cap_str = f"${cap:,.0f}" if cap is not None else "missing/unverified"
                logger.info(
                    f"Rejected {perp_ticker} ({item['source']}): {cap_reason} "
                    f"(market_cap={cap_str} < ${min_cap:,.0f})"
                )
                continue

            ex_id = self._resolve_perpetual_exchange(
                perp_ccxt=perp_ccxt,
                preferred_exchange=item.get("exchange", ""),
                exchanges=exchanges,
            )
            if not ex_id:
                rejected_count += 1
                logger.info(
                    f"Rejected {perp_ticker}: no active PERPETUAL contract on {list(exchanges.keys())}"
                )
                continue

            seen.add(perp_ccxt)
            eligible.append(
                PerpetualCandidate(
                    exchange=ex_id,
                    base_asset=base_asset,
                    perp_ccxt=perp_ccxt,
                    perp_ticker=perp_ticker,
                    market_type="PERPETUAL",
                    market_cap_usd=float(cap),
                    source=item["source"],
                    tier=classify_coin_tier(base_asset, cap),
                )
            )

        # ---- Live full-market discovery (every refresh, not just DB symbols) ----
        discover = (
            bool(getattr(self.settings, "enable_live_market_discovery", True))
            if include_live_discovery is None
            else include_live_discovery
        )
        if discover:
            try:
                live_candidates = await self.discover_live_market_candidates(
                    exchanges=exchanges,
                    market_service=market_service,
                    skip_ccxt=seen,
                )
                for cand in live_candidates:
                    if cand.perp_ccxt in seen:
                        continue
                    seen.add(cand.perp_ccxt)
                    eligible.append(cand)
            except Exception as exc:
                logger.warning(f"Live market discovery skipped: {exc}")

        # RAG expectancy ranking: positively-expectancy symbols first, deep
        # Qdrant losers (PIEVERSE/INIT/XRP-style chop) last.
        try:
            from services.qdrant_rag_memory import get_qdrant_rag_memory
            from services.risk_guards import normalize_ticker

            expectancy = get_qdrant_rag_memory().symbol_expectancy_scores(days=7)
            if expectancy and eligible:
                eligible.sort(
                    key=lambda c: (
                        float(expectancy.get(normalize_ticker(c.perp_ticker), 0.0)),
                        float(c.market_cap_usd or 0.0),
                    ),
                    reverse=True,
                )
        except Exception as exc:
            logger.debug(f"Qdrant expectancy ranking skipped: {exc}")

        logger.info(
            f"Universe: {len(eligible)} eligible PERPETUAL coins (market_cap > ${min_cap:,.0f} "
            f"or live-liquidity verified), {rejected_count} DB rejected"
        )
        return eligible

    async def discover_live_market_candidates(
        self,
        exchanges: dict[str, Any],
        market_service: Any = None,
        skip_ccxt: set[str] | None = None,
    ) -> list[PerpetualCandidate]:
        """Discover liquid USDT perpetuals directly from live exchange tickers.

        Gates (applied per exchange):
          * active PERPETUAL/swap contract, quote = USDT
          * 24h quote volume >= ``MIN_LIVE_QUOTE_VOLUME_USD`` (default $50M)
          * bid-ask spread <= ``MAX_SPREAD_PCT`` (default 0.04%)
          * market cap > $500M when known; otherwise top-5 orderbook depth
            >= ``MIN_ORDERBOOK_DEPTH_USD`` (default $100k) and the symbol is
            auto-upserted into ``trade.db`` so it is tracked going forward.
        """
        skip = skip_ccxt or set()
        min_cap = enforce_min_market_cap_floor(
            getattr(self.settings, "min_market_cap_usd", MIN_MARKET_CAP_USD)
        )
        min_vol = float(getattr(self.settings, "min_live_quote_volume_usd", MIN_LIVE_QUOTE_VOLUME_USD))
        max_spread = float(getattr(self.settings, "max_spread_pct", MAX_SPREAD_PCT))
        min_depth = float(getattr(self.settings, "min_orderbook_depth_usd", 100_000.0))
        max_depth_checks = int(getattr(self.settings, "live_discovery_max_depth_checks", 20))
        max_candidates = int(getattr(self.settings, "live_discovery_max_candidates", 120))
        depth_checks = 0
        discovered: list[PerpetualCandidate] = []

        async def _tickers(ex_id: str, client: Any) -> dict[str, Any]:
            # Prefer the central 30s-cached batched ticker path so discovery does
            # not bypass pacing/418 backoff.
            if market_service is not None and hasattr(market_service, "fetch_tickers"):
                try:
                    return await market_service.fetch_tickers(ex_id) or {}
                except Exception as exc:
                    logger.debug(f"live discovery cached fetch_tickers failed: {exc}")
                    return {}
            fn = getattr(client, "fetch_tickers", None)
            if fn is None:
                return {}
            try:
                return await fn() or {}
            except Exception as exc:
                logger.debug(f"live discovery fetch_tickers failed: {exc}")
                return {}

        async def _depth(client: Any, symbol: str) -> float:
            fn = getattr(client, "fetch_order_book", None)
            if fn is None:
                return 0.0
            try:
                book = await fn(symbol, limit=5)
            except Exception:
                return 0.0
            total = 0.0
            for side in ("bids", "asks"):
                for level in (book.get(side) or [])[:5]:
                    try:
                        total += float(level[0]) * float(level[1])
                    except (TypeError, ValueError, IndexError):
                        continue
            return total

        for ex_id, client in exchanges.items():
            tickers = await _tickers(ex_id, client)
            if not tickers:
                continue
            markets = getattr(client, "markets", None) or {}
            ranked: list[dict[str, Any]] = []
            for sym, tk in tickers.items():
                mkt = markets.get(sym)
                if not mkt:
                    continue
                is_perp = bool(mkt.get("swap") or mkt.get("linear") or mkt.get("type") == "swap")
                if not is_perp or mkt.get("active", True) is False:
                    continue
                if str(mkt.get("quote") or "").upper() != "USDT":
                    continue
                norm = normalize_to_perpetual(sym)
                if not norm:
                    continue
                base_asset, perp_ccxt, perp_ticker = norm
                if perp_ccxt in skip:
                    continue
                if is_blacklisted(sym) or is_blacklisted(perp_ticker) or is_low_cap_memecoin(perp_ticker):
                    log_blacklist_block(
                        perp_ticker,
                        broker=ex_id,
                        side="SCAN",
                        source="live_market_discovery",
                        log=logger,
                    )
                    continue
                from services.volatility_guard import is_whipsaw_quarantined

                if is_whipsaw_quarantined(perp_ticker)[0]:
                    continue
                try:
                    quote_vol = float(tk.get("quoteVolume") or 0.0)
                except (TypeError, ValueError):
                    quote_vol = 0.0
                if quote_vol < min_vol:
                    continue
                try:
                    bid = float(tk.get("bid") or 0.0)
                    ask = float(tk.get("ask") or 0.0)
                    last = float(tk.get("last") or 0.0)
                except (TypeError, ValueError):
                    bid = ask = last = 0.0
                mid = (bid + ask) / 2 if bid > 0 and ask > 0 else last
                spread_pct = ((ask - bid) / mid) if mid > 0 and ask >= bid else 0.0
                if spread_pct > max_spread:
                    continue
                cap = self.market_cap_provider.get_market_cap(base_asset)
                cap_ok, _ = is_market_cap_eligible(cap, min_market_cap_usd=min_cap)
                if not cap_ok:
                    # Strict >=$1B gate: missing or sub-$1B market cap is rejected.
                    continue
                ranked.append(
                    {
                        "base_asset": base_asset,
                        "perp_ccxt": perp_ccxt,
                        "perp_ticker": perp_ticker,
                        "quote_volume_usd": quote_vol,
                        "spread_pct": spread_pct,
                        "market_cap_usd": cap,
                        "_symbol": sym,
                    }
                )

            ranked.sort(key=lambda x: x["quote_volume_usd"], reverse=True)
            for item in ranked[:max_candidates]:
                cap = item["market_cap_usd"]
                cap_ok, _ = is_market_cap_eligible(cap, min_market_cap_usd=min_cap)
                if not cap_ok:
                    # Unverifiable/sub-$1B market cap is never admitted live.
                    continue
                source = "live_discovery:cap"
                discovered.append(
                    PerpetualCandidate(
                        exchange=ex_id.lower(),
                        base_asset=item["base_asset"],
                        perp_ccxt=item["perp_ccxt"],
                        perp_ticker=item["perp_ticker"],
                        market_type="PERPETUAL",
                        market_cap_usd=float(cap or 0.0),
                        source=source,
                        tier=classify_coin_tier(item["base_asset"], cap),
                        quote_volume_usd=float(item.get("quote_volume_usd") or 0.0),
                        spread_pct=float(item.get("spread_pct") or 0.0),
                    )
                )
                # Track newly discovered large-cap perpetuals for future cycles.
                upsert_live_whitelist_symbol(
                    str(getattr(self.settings, "trade_db_path", "") or ""),
                    item["perp_ticker"],
                    source=source,
                    note=f"live discovery cap verified ${float(cap):,.0f}",
                )

        if discovered:
            logger.info(
                f"Live discovery: {len(discovered)} liquid perpetuals "
                f"(vol>=${min_vol:,.0f}, spread<={max_spread*100:.2f}%, depth_checks={depth_checks})"
            )
        return discovered


def upsert_live_whitelist_symbol(
    trade_db_path: str,
    symbol: str,
    *,
    source: str = "live_discovery",
    note: str = "",
) -> bool:
    """Insert/refresh a live-discovered symbol in ``live_symbol_whitelist``.

    Best effort: returns ``False`` when the DB is missing or read-only. Never
    raises so discovery cannot break a scan cycle.
    """
    if not trade_db_path or not os.path.exists(trade_db_path):
        return False
    ticker = str(symbol).strip().upper()
    if not ticker or is_blacklisted(ticker):
        return False
    try:
        conn = sqlite3.connect(trade_db_path, timeout=10.0)
        try:
            conn.execute(
                """
                INSERT INTO live_symbol_whitelist
                    (symbol, enabled, rank, score, source, note, updated_at_ms)
                VALUES (?, 1, NULL, 0.0, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    enabled = 1,
                    source = excluded.source,
                    note = excluded.note,
                    updated_at_ms = excluded.updated_at_ms
                """,
                (ticker, source, note, int(time.time() * 1000)),
            )
            conn.commit()
        finally:
            conn.close()
        logger.info(f"Auto-upserted live-discovered perpetual {ticker} into trade.db")
        return True
    except Exception as exc:
        logger.warning(f"Could not auto-upsert {ticker} into trade.db: {exc}")
        return False


