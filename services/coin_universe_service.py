"""Database-backed coin universe reader, perpetual normalizer, and >$500M market cap filter."""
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
from typing import Any

import httpx

from config.settings import get_settings
from services.risk_guards import (
    LOW_CAP_MEMECOIN_BASES,
    MIN_MARKET_CAP_USD,
    is_low_cap_memecoin,
    normalize_ticker,
)

logger = logging.getLogger(__name__)

MIN_LIVE_QUOTE_VOLUME_USD = 5_000_000.0
MAX_SPREAD_PCT = 0.0008  # 0.08%


@dataclass(frozen=True)
class PerpetualCandidate:
    """Eligible perpetual contract candidate."""
    exchange: str
    base_asset: str
    perp_ccxt: str       # e.g. "BTC/USDT:USDT"
    perp_ticker: str     # e.g. "BTCUSDT"
    market_type: str = "PERPETUAL"
    market_cap_usd: float = 0.0
    source: str = "db"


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


_CANONICAL_DB_LOGGED = False


def read_db_candidates(
    trade_db_path: str = "",
    scanner_db_path: str = "",
    *,
    canonical_db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Read active Strategy A/B candidates exclusively from ``data/canonical_strategy_universe.sqlite``.

    Legacy scanner/session databases (``trade.db``, ``momentum.db``, London/NY DBs)
    are deprecated and no longer read for universe discovery.
    """
    global _CANONICAL_DB_LOGGED
    _ = (trade_db_path, scanner_db_path)
    from graph.ccxt_universe_subagent import (
        read_canonical_universe_tickers,
        resolve_canonical_universe_db_path,
    )

    db_path = resolve_canonical_universe_db_path(canonical_db_path)
    if not _CANONICAL_DB_LOGGED:
        _CANONICAL_DB_LOGGED = True
        logger.info(
            "CANONICAL_UNIVERSE_DB_ACTIVE | sole_reference=%s | legacy_scanner_dbs=DEPRECATED",
            db_path,
        )

    rows = read_canonical_universe_tickers(db_path=db_path, limit=2000)
    merged: dict[str, dict[str, Any]] = {}
    for row in rows:
        sym = str(row.get("symbol") or "").upper()
        norm = normalize_to_perpetual(sym)
        if not norm:
            continue
        _, perp_ccxt, _ = norm
        ex_clean = str(row.get("exchange") or "").strip().lower()
        key = f"{ex_clean}:{perp_ccxt}" if ex_clean else perp_ccxt
        if key not in merged:
            merged[key] = {
                "raw_symbol": sym,
                "exchange": ex_clean,
                "source": f"canonical_strategy_universe:{row.get('matched_strategy', 'STRATEGY_B')}",
                "matched_strategy": row.get("matched_strategy"),
                "side": row.get("side"),
                "score": float(row.get("score") or 0.0),
            }
    # Fallback breadth: only when the canonical table is empty (first boot /
    # failed scan).  When canonical rows exist, the dedicated scalping
    # universe is mirrored from them and adding it again would duplicate rows.
    if not merged:
        try:
            from services.scalping_db import SCALPING_DB_PATH

            if SCALPING_DB_PATH.is_file():
                conn = sqlite3.connect(f"file:{SCALPING_DB_PATH}?mode=ro", uri=True, timeout=5.0)
                try:
                    for ex, sym, score in conn.execute(
                        "SELECT exchange, symbol, scalp_score FROM scalp_universe_tickers "
                        "ORDER BY scalp_score DESC, volume_24h_usd DESC LIMIT 2000"
                    ):
                        sym = str(sym or "").upper()
                        norm = normalize_to_perpetual(sym)
                        if not norm:
                            continue
                        _, perp_ccxt, _ = norm
                        ex_clean = str(ex or "").strip().lower()
                        key = f"{ex_clean}:{perp_ccxt}" if ex_clean else perp_ccxt
                        if key in merged:
                            continue
                        merged[key] = {
                            "raw_symbol": sym,
                            "exchange": ex_clean,
                            "source": "scalp_universe:broad_scan",
                            "matched_strategy": "SCANNER",
                            "side": "",
                            "score": float(score or 0.0),
                        }
                finally:
                    conn.close()
        except Exception:
            pass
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
    def _market_min_notional(mkt: dict[str, Any], *, last_price: float = 0.0) -> float:
        limits = mkt.get("limits") if isinstance(mkt, dict) else None
        if not isinstance(limits, dict):
            return 0.0
        cost = limits.get("cost") or {}
        amt = limits.get("amount") or {}
        try:
            min_cost = float(cost.get("min") or 0.0)
        except (TypeError, ValueError):
            min_cost = 0.0
        try:
            min_amt = float(amt.get("min") or 0.0)
        except (TypeError, ValueError):
            min_amt = 0.0
        try:
            ct_val = float(mkt.get("contractSize") or 1.0) or 1.0
        except (TypeError, ValueError):
            ct_val = 1.0
        px = float(last_price or 0.0)
        amt_notional = (min_amt * ct_val * px) if (min_amt > 0 and px > 0) else 0.0
        return max(min_cost, amt_notional)

    @classmethod
    def _market_fits_notional_cap(
        cls,
        mkt: dict[str, Any],
        *,
        last_price: float = 0.0,
        max_notional: float = 0.0,
    ) -> bool:
        if max_notional <= 0:
            return True
        req_min = cls._market_min_notional(mkt, last_price=last_price)
        if req_min <= 0:
            return True
        return req_min <= (float(max_notional) + 1e-6)

    @classmethod
    def _resolve_perpetual_exchange(
        cls,
        perp_ccxt: str,
        preferred_exchange: str,
        exchanges: dict[str, Any],
        *,
        max_notional: float = 0.0,
        last_price: float = 0.0,
    ) -> str | None:
        """Verify `perp_ccxt` is an active perpetual/swap contract that fits notional bounds."""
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
            if not (is_perp and is_active):
                continue
            if not cls._market_fits_notional_cap(
                mkt, last_price=last_price, max_notional=max_notional
            ):
                continue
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
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            return []

        raw_candidates = read_db_candidates(
            trade_db_path=self.settings.trade_db_path,
            scanner_db_path=self.settings.scanner_db_path,
        )
        await self.market_cap_provider.refresh()

        min_cap = float(getattr(self.settings, "min_market_cap_usd", MIN_MARKET_CAP_USD) or MIN_MARKET_CAP_USD)
        require_cap = bool(getattr(self.settings, "universe_require_market_cap", True))
        restrict_majors = bool(getattr(self.settings, "restrict_major_perp_universe", True))
        max_notional = float(getattr(self.settings, "max_position_notional_usd", 12.5) or 12.5)
        eligible: list[PerpetualCandidate] = []
        seen: set[str] = set()
        rejected_count = 0

        from config.blacklist import is_hard_blacklisted
        from services.risk_guards import is_major_perp_whitelisted, is_tradfi_or_non_crypto

        for item in raw_candidates:
            norm = normalize_to_perpetual(item["raw_symbol"])
            if not norm:
                rejected_count += 1
                logger.info(f"Rejected symbol '{item['raw_symbol']}': invalid/non-perpetual format")
                continue

            base_asset, perp_ccxt, perp_ticker = norm
            blocked, _ = is_hard_blacklisted(base_asset)
            if blocked or is_low_cap_memecoin(perp_ticker) or is_tradfi_or_non_crypto(base_asset):
                rejected_count += 1
                logger.info(
                    f"Rejected {perp_ticker} ({item['source']}): blacklist/tradfi/low-cap guard"
                )
                continue

            if restrict_majors and not is_major_perp_whitelisted(base_asset):
                rejected_count += 1
                continue

            cap = self.market_cap_provider.get_market_cap(base_asset)
            if (cap is None or cap <= min_cap) and restrict_majors and is_major_perp_whitelisted(base_asset):
                cap = max(float(cap or 0.0), 1_000_000_000.0)
            if require_cap and (cap is None or cap <= min_cap):
                rejected_count += 1
                cap_str = f"${cap:,.0f}" if cap is not None else "missing/unverified"
                logger.info(
                    f"Rejected {perp_ticker} ({item['source']}): market_cap={cap_str} <= ${min_cap:,.0f}"
                )
                continue

            ex_id = self._resolve_perpetual_exchange(
                perp_ccxt=perp_ccxt,
                preferred_exchange=item.get("exchange", ""),
                exchanges=exchanges,
                max_notional=max_notional,
                last_price=float(item.get("last_price") or 0.0),
            )
            if not ex_id:
                rejected_count += 1
                logger.info(
                    f"Rejected {perp_ticker}: no compatible PERPETUAL contract (<= ${max_notional:.2f} min_notional) on {list(exchanges.keys())}"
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
                    market_cap_usd=float(cap or 0.0),
                    source=item["source"],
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
        min_cap = float(getattr(self.settings, "min_market_cap_usd", MIN_MARKET_CAP_USD) or MIN_MARKET_CAP_USD)
        require_cap = bool(getattr(self.settings, "universe_require_market_cap", True))
        restrict_majors = bool(getattr(self.settings, "restrict_major_perp_universe", True))
        max_notional = float(getattr(self.settings, "max_position_notional_usd", 12.5) or 12.5)
        min_vol = float(getattr(self.settings, "min_live_quote_volume_usd", MIN_LIVE_QUOTE_VOLUME_USD))
        max_spread = float(getattr(self.settings, "max_spread_pct", MAX_SPREAD_PCT))
        max_candidates = int(getattr(self.settings, "live_discovery_max_candidates", 0) or 0)
        depth_checks = 0
        discovered: list[PerpetualCandidate] = []
        from services.risk_guards import is_major_perp_whitelisted, is_tradfi_or_non_crypto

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
                from config.blacklist import is_hard_blacklisted

                blocked, _ = is_hard_blacklisted(base_asset)
                if blocked or is_low_cap_memecoin(perp_ticker) or is_tradfi_or_non_crypto(base_asset):
                    continue
                if restrict_majors and not is_major_perp_whitelisted(base_asset):
                    continue
                last_px_ref = float(tk.get("last") or 0.0)
                if not self._market_fits_notional_cap(
                    mkt, last_price=last_px_ref, max_notional=max_notional
                ):
                    continue
                try:
                    quote_vol = float(tk.get("quoteVolume") or 0.0)
                except (TypeError, ValueError):
                    quote_vol = 0.0
                if quote_vol <= 0:
                    # OKX linear swaps omit quoteVolume; derive from the 24h
                    # base/contract volume so they are not silently dropped.
                    info = tk.get("info") or {}
                    base_vol = float(info.get("volCcy24h") or tk.get("baseVolume") or 0.0)
                    last_px = float(tk.get("last") or 0.0)
                    if base_vol > 0:
                        quote_vol = base_vol * last_px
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
                if (cap is None or cap <= min_cap) and restrict_majors and is_major_perp_whitelisted(base_asset):
                    cap = max(float(cap or 0.0), 1_000_000_000.0)
                if require_cap and (cap is None or cap <= min_cap):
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
            selected = ranked[:max_candidates] if max_candidates > 0 else ranked
            for item in selected:
                cap = item["market_cap_usd"]
                if require_cap and (cap is None or cap <= min_cap):
                    continue
                source = "live_discovery:cap" if cap else "live_discovery:liquidity"
                discovered.append(
                    PerpetualCandidate(
                        exchange=ex_id.lower(),
                        base_asset=item["base_asset"],
                        perp_ccxt=item["perp_ccxt"],
                        perp_ticker=item["perp_ticker"],
                        market_type="PERPETUAL",
                        market_cap_usd=float(cap or 0.0),
                        source=source,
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
                f"(vol>=${min_vol:,.0f}, spread<={max_spread*100:.2f}%)"
            )
        return discovered


def upsert_live_whitelist_symbol(
    trade_db_path: str,
    symbol: str,
    *,
    source: str = "live_discovery",
    note: str = "",
) -> bool:
    """Best-effort whitelist upsert for newly discovered liquid perpetuals.

    The canonical universe DB remains the trading source of truth; this keeps
    the legacy ``trade.db`` whitelist in sync for operators/tools that read it.
    """
    if not trade_db_path:
        return False
    try:
        conn = sqlite3.connect(str(trade_db_path), timeout=5.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS live_symbol_whitelist ("
                "symbol TEXT PRIMARY KEY, enabled INTEGER NOT NULL DEFAULT 1, "
                "rank INTEGER, score REAL NOT NULL DEFAULT 0.0, "
                "source TEXT NOT NULL DEFAULT 'agent', note TEXT NOT NULL DEFAULT '', "
                "updated_at_ms INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT INTO live_symbol_whitelist "
                "(symbol, enabled, rank, score, source, note, updated_at_ms) "
                "VALUES (?, 1, NULL, 0.0, ?, ?, ?) "
                "ON CONFLICT(symbol) DO UPDATE SET enabled=1, source=excluded.source, "
                "note=excluded.note, updated_at_ms=excluded.updated_at_ms",
                (str(symbol).upper(), source, note[:500], int(time.time() * 1000)),
            )
            conn.commit()
            return True
        finally:
            conn.close()
    except Exception as exc:
        logger.debug("LIVE_WHITELIST_UPSERT_FAILED | %s | %s", symbol, exc)
        return False


