"""In-memory 1s / 5s / 1m / 5m micro-candle aggregator + ccxt.pro fast feed.

* ``MicroBarAggregator`` is pure/synchronous: O(1) per tick, no I/O, no LLM.
* ``snapshot()`` derives every indicator the three micro strategies need from
  closed bars and is cached per closed-bar key so repeated hot-path calls are
  sub-millisecond.
* ``MicroFeed`` streams trades + order book through ``ccxt.pro`` (REST ticker
  polling fallback) into the aggregator.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any, Iterable
import weakref

try:
    from loguru import logger
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

TF_SECONDS = (1, 5, 60, 300)
_MAXLEN = {1: 900, 5: 360, 60: 300, 300: 120}
_MAX_GAP_FILL = 120


@dataclass(slots=True)
class MicroCandle:
    ts: int            # bucket start (epoch seconds)
    o: float
    h: float
    l: float
    c: float
    vol: float = 0.0
    buy_vol: float = 0.0
    sell_vol: float = 0.0
    n_trades: int = 0
    spread_sum: float = 0.0
    spread_n: int = 0
    imb_sum: float = 0.0
    imb_n: int = 0

    @property
    def spread_pct(self) -> float:
        return self.spread_sum / self.spread_n if self.spread_n else 0.0

    @property
    def imbalance(self) -> float:
        return self.imb_sum / self.imb_n if self.imb_n else 0.0

    def ohlc(self) -> tuple[float, float, float, float]:
        return (self.o, self.h, self.l, self.c)


class _SymState:
    __slots__ = ("open", "closed", "bid", "ask", "imb", "last_px", "last_ts_ms", "cache_key", "cache", "base")

    def __init__(self, symbol: str) -> None:
        self.open: dict[int, MicroCandle | None] = {tf: None for tf in TF_SECONDS}
        self.closed: dict[int, deque[MicroCandle]] = {tf: deque(maxlen=_MAXLEN[tf]) for tf in TF_SECONDS}
        self.bid = self.ask = self.imb = None
        self.last_px = None
        self.last_ts_ms = 0
        self.cache_key = None
        self.cache: dict[str, Any] | None = None
        self.base = symbol.split("/")[0].split(":")[0].replace("USDT", "").replace("-", "").upper() or symbol.upper()


# ------------------------------- indicators -------------------------------- #
def _ema(vals: list[float], n: int) -> list[float]:
    if not vals:
        return []
    k = 2.0 / (n + 1)
    out = [vals[0]]
    for v in vals[1:]:
        out.append(out[-1] + k * (v - out[-1]))
    return out


def _atr(bars: list[MicroCandle], n: int = 14) -> float | None:
    if len(bars) < 3:
        return None
    trs = []
    for i in range(1, len(bars)):
        b, p = bars[i], bars[i - 1]
        trs.append(max(b.h - b.l, abs(b.h - p.c), abs(b.l - p.c)))
    trs = trs[-n:]
    return sum(trs) / len(trs) if trs else None


def _rsi(closes: list[float], n: int = 14) -> float | None:
    if len(closes) < n + 1:
        return None
    gains = losses = 0.0
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0.0)
        losses += max(-d, 0.0)
    ag, al = gains / n, losses / n
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (n - 1) + max(d, 0.0)) / n
        al = (al * (n - 1) + max(-d, 0.0)) / n
    if al == 0:
        return 100.0 if ag > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + ag / al)


def _adx(bars: list[MicroCandle], n: int = 14) -> tuple[float | None, float | None]:
    """Wilder ADX; returns (adx_now, adx_prev) or (None, None) if too short."""
    if len(bars) < 2 * n + 2:
        return None, None
    trs, pdm, ndm = [], [], []
    for i in range(1, len(bars)):
        b, p = bars[i], bars[i - 1]
        up, dn = b.h - p.h, p.l - b.l
        pdm.append(up if up > dn and up > 0 else 0.0)
        ndm.append(dn if dn > up and dn > 0 else 0.0)
        trs.append(max(b.h - b.l, abs(b.h - p.c), abs(b.l - p.c)))
    atr, p_s, n_s = sum(trs[:n]), sum(pdm[:n]), sum(ndm[:n])
    dxs = []
    for i in range(n, len(trs) + 1):
        if i > n:
            atr = atr - atr / n + trs[i - 1]
            p_s = p_s - p_s / n + pdm[i - 1]
            n_s = n_s - n_s / n + ndm[i - 1]
        if atr <= 0:
            dxs.append(0.0)
            continue
        pdi, ndi = 100 * p_s / atr, 100 * n_s / atr
        dxs.append(100 * abs(pdi - ndi) / (pdi + ndi) if pdi + ndi else 0.0)
    if len(dxs) < n + 1:
        return None, None
    adx = sum(dxs[:n]) / n
    series = [adx]
    for dx in dxs[n:]:
        adx = (adx * (n - 1) + dx) / n
        series.append(adx)
    return series[-1], series[-2] if len(series) > 1 else series[-1]


def _slope(bars: list[MicroCandle]) -> int | None:
    """+1 / -1 when EMA9 vs EMA21 and EMA9 direction agree, else 0; None if short."""
    if len(bars) < 22:
        return None
    closes = [b.c for b in bars]
    e9, e21 = _ema(closes, 9), _ema(closes, 21)
    if e9[-1] > e21[-1] and e9[-1] > e9[-2]:
        return 1
    if e9[-1] < e21[-1] and e9[-1] < e9[-2]:
        return -1
    return 0


# Weak registry of every live aggregator so telemetry can sum real tick counts.
_ACTIVE_AGGREGATORS: "weakref.WeakSet[MicroBarAggregator]" = weakref.WeakSet()


def live_tick_count() -> int:
    """Total live trade/book messages ingested across all active aggregators."""
    try:
        return sum(int(getattr(a, "msg_count", 0)) for a in list(_ACTIVE_AGGREGATORS))
    except Exception:  # pragma: no cover - defensive
        return 0


class MicroBarAggregator:
    """Per-symbol OHLCV(+spread/imbalance) aggregator for 1s/5s/1m/5m bars."""

    def __init__(self) -> None:
        self._s: dict[str, _SymState] = {}
        # Live tick telemetry: every accepted trade/book message increments
        # this counter so /panel/status can prove ticks are flowing.
        self.msg_count = 0
        try:
            _ACTIVE_AGGREGATORS.add(self)
        except Exception:  # pragma: no cover - defensive
            pass

    def _st(self, symbol: str) -> _SymState:
        st = self._s.get(symbol)
        if st is None:
            st = self._s[symbol] = _SymState(symbol)
        return st

    @property
    def symbols(self) -> list[str]:
        return list(self._s)

    # ----------------------------- ingestion ------------------------------ #
    def _roll(self, st: _SymState, tf: int, bucket: int, px: float) -> MicroCandle:
        cur = st.open[tf]
        if cur is not None and cur.ts == bucket:
            return cur
        if cur is not None:
            st.closed[tf].append(cur)
            if tf <= 5:  # gap-fill silent buckets with flat carry-forward bars
                gap = (bucket - cur.ts) // tf - 1
                for i in range(1, min(gap, _MAX_GAP_FILL) + 1):
                    st.closed[tf].append(MicroCandle(cur.ts + i * tf, cur.c, cur.c, cur.c, cur.c))
            prev_c = cur.c
        else:
            prev_c = px
        new = MicroCandle(bucket, prev_c if tf <= 5 else px, max(prev_c, px) if tf <= 5 else px,
                          min(prev_c, px) if tf <= 5 else px, px)
        st.open[tf] = new
        return new

    def on_trade(self, symbol: str, ts_ms: int, price: float, qty: float, side: str = "") -> None:
        if price <= 0 or not math.isfinite(price):
            return
        self.msg_count += 1
        st = self._st(symbol)
        st.last_px, st.last_ts_ms = price, max(st.last_ts_ms, int(ts_ms))
        sec = int(ts_ms) // 1000
        buy = str(side).lower() in {"buy", "b", "long"}
        for tf in TF_SECONDS:
            bucket = sec // tf * tf
            c = self._roll(st, tf, bucket, price)
            if c.n_trades == 0 and tf > 5:
                c.o = c.h = c.l = price
            c.h, c.l, c.c = max(c.h, price), min(c.l, price), price
            c.vol += qty
            if buy:
                c.buy_vol += qty
            else:
                c.sell_vol += qty
            c.n_trades += 1

    def on_book(self, symbol: str, ts_ms: int, bid: float, ask: float,
                bid_depth: float = 0.0, ask_depth: float = 0.0) -> None:
        if bid <= 0 or ask <= 0 or ask < bid:
            return
        self.msg_count += 1
        st = self._st(symbol)
        mid = (bid + ask) / 2.0
        spread = (ask - bid) / mid
        tot = bid_depth + ask_depth
        imb = (bid_depth - ask_depth) / tot if tot > 0 else 0.0
        st.bid, st.ask, st.imb = bid, ask, imb
        if st.last_px is None:
            st.last_px = mid
        sec = int(ts_ms) // 1000
        for tf in TF_SECONDS:
            c = self._roll(st, tf, sec // tf * tf, st.last_px)
            c.spread_sum += spread
            c.spread_n += 1
            c.imb_sum += imb
            c.imb_n += 1

    def roll(self, symbol: str, now_ms: int) -> None:
        """Time-driven bar close so silent seconds still produce flat bars."""
        st = self._s.get(symbol)
        if st is None or st.last_px is None:
            return
        sec = int(now_ms) // 1000
        for tf in TF_SECONDS:
            self._roll(st, tf, sec // tf * tf, st.last_px)

    def seed_ohlcv(self, symbol: str, tf_sec: int, rows: Iterable[Iterable[float]]) -> None:
        """Seed closed 1m/5m bars from REST ``fetch_ohlcv`` rows (ms,o,h,l,c,v)."""
        if tf_sec not in (60, 300):
            return
        st = self._st(symbol)
        dq = st.closed[tf_sec]
        for r in rows:
            r = list(r)
            ts = int(r[0]) // 1000
            if dq and ts <= dq[-1].ts:
                continue
            dq.append(MicroCandle(ts, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])))

    # ----------------------------- read side ------------------------------ #
    def closed_bars(self, symbol: str, tf: int) -> list[MicroCandle]:
        st = self._s.get(symbol)
        return list(st.closed[tf]) if st else []

    def snapshot(self, symbol: str, now_ms: int | None = None) -> dict[str, Any] | None:
        st = self._s.get(symbol)
        if st is None or st.last_px is None:
            return None
        if now_ms is not None:
            self.roll(symbol, now_ms)
        c1, c5, c60 = st.closed[1], st.closed[5], st.closed[60]
        key = (c1[-1].ts if c1 else 0, c5[-1].ts if c5 else 0, c60[-1].ts if c60 else 0,
               st.open[60].ts if st.open[60] else 0)
        px = st.last_px
        bid, ask = st.bid or px, st.ask or px
        mid = (bid + ask) / 2.0 if (bid and ask) else px
        spread_pct = (ask - bid) / mid if mid else 0.0
        base: dict[str, Any]
        if st.cache is not None and st.cache_key == key:
            base = st.cache
        else:
            base = self._derive(st)
            st.cache, st.cache_key = base, key
        out = dict(base)
        out.update({
            "symbol": symbol, "base": st.base, "price": px, "bid": bid, "ask": ask,
            "spread_pct": spread_pct, "imbalance": st.imb or 0.0, "ts_ms": st.last_ts_ms,
        })
        # price-dependent field (changes every tick, cheap)
        lvl, atr5, brk = base.get("_brk_level_up"), base.get("atr_5s"), base.get("breakout_5s")
        if brk and atr5:
            level = base["_brk_level_up"] if brk == "UP" else base["_brk_level_dn"]
            out["chase_atr_5s"] = abs(px - level) / atr5
        else:
            out["chase_atr_5s"] = None
        return out

    def _derive(self, st: _SymState) -> dict[str, Any]:
        b1 = list(st.closed[1])[-30:]
        b5 = list(st.closed[5])
        b60 = list(st.closed[60])
        b300 = list(st.closed[300])
        d: dict[str, Any] = {}
        d["bars_1s"], d["bars_5s"], d["bars_1m"] = len(st.closed[1]), len(b5), len(b60)
        # --- strategy A inputs ---
        d["spike_1s"] = b1[-2].ohlc() if len(b1) >= 2 else None
        d["reclaim_1s"] = b1[-1].ohlc() if b1 else None
        look = b60[-10:]
        d["swing_high_1m"] = max((b.h for b in look), default=None)
        d["swing_low_1m"] = min((b.l for b in look), default=None)
        d["atr_1m"] = _atr(b60, 14)
        d["atr_5s"] = _atr(b5, 14)
        d["atr_pct_1m"] = (d["atr_1m"] / st.last_px) if d["atr_1m"] and st.last_px else None
        # --- strategy B inputs ---
        d["volume_ratio_5s"] = None
        if len(b5) >= 21:
            prior = [b.vol for b in b5[-21:-1]]
            avg = sum(prior) / len(prior)
            d["volume_ratio_5s"] = (b5[-1].vol / avg) if avg > 0 else None
        d["breakout_5s"], d["_brk_level_up"], d["_brk_level_dn"] = None, None, None
        if len(b5) >= 13:
            win = b5[-13:-1]
            up, dn = max(b.h for b in win), min(b.l for b in win)
            d["_brk_level_up"], d["_brk_level_dn"] = up, dn
            if b5[-1].c > up:
                d["breakout_5s"] = "UP"
            elif b5[-1].c < dn:
                d["breakout_5s"] = "DOWN"
        d["ema_slope_1m"] = _slope(b60)
        d["ema_slope_5m"] = _slope(b300)
        # --- strategy C inputs ---
        d["rsi_5s"] = _rsi([b.c for b in b5[-60:]], 14)
        last20 = b60[-20:]
        if len(last20) >= 5:
            tv = sum(((b.h + b.l + b.c) / 3.0) * b.vol for b in last20)
            vv = sum(b.vol for b in last20)
            d["vwap_1m"] = tv / vv if vv > 0 else sum(b.c for b in last20) / len(last20)
            cl = [b.c for b in last20]
            m = sum(cl) / len(cl)
            sd = math.sqrt(sum((x - m) ** 2 for x in cl) / len(cl))
            d["bb_upper_1m"], d["bb_lower_1m"] = m + 2 * sd, m - 2 * sd
        else:
            d["vwap_1m"] = d["bb_upper_1m"] = d["bb_lower_1m"] = None
        # --- regime inputs ---
        d["adx_1m"], d["adx_1m_prev"] = _adx(b60, 14)
        sweeps = 0
        recent = b60[-11:]
        for i in range(1, len(recent)):
            b, p = recent[i], recent[i - 1]
            rng = b.h - b.l
            if rng <= 0:
                continue
            up_w, dn_w = (b.h - max(b.o, b.c)) / rng, (min(b.o, b.c) - b.l) / rng
            if (b.h > p.h and up_w >= 0.5) or (b.l < p.l and dn_w >= 0.5):
                sweeps += 1
        d["sweep_count_1m"] = sweeps
        return d


# --------------------------------------------------------------------------- #
# ccxt.pro live feed
# --------------------------------------------------------------------------- #
def unified_symbol(symbol: str) -> str:
    """Map a raw perpetual ticker (BTCUSDT) to a unified ccxt swap symbol.

    Aggregator keys, runner symbols and webhook payloads stay raw
    (``BTCUSDT``); only exchange-facing calls use the unified form.
    """
    s = str(symbol or "").strip().upper()
    if "/" in s or ":" in s:
        return s
    if s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}/USDT:USDT"
    return s


def raw_symbol(symbol: str) -> str:
    """Inverse of :func:`unified_symbol` — force any input to a raw ticker.

    ``BTC/USDT:USDT`` -> ``BTCUSDT``; already-raw tickers pass through.
    Guarantees aggregator / strategy-brain / webhook keys are always raw
    even when the configured watchlist uses unified ccxt notation.
    """
    s = str(symbol or "").strip().upper()
    if "/" not in s:
        return s.replace("-", "").replace(":", "")
    base, rest = s.split("/", 1)
    quote = rest.split(":", 1)[0].strip()
    return f"{base.strip()}{quote}"


class MicroFeed:
    """Streams trades + books for ``symbols`` into a :class:`MicroBarAggregator`."""

    def __init__(self, exchange_id: str, symbols: list[str], aggregator: MicroBarAggregator | None = None,
                 *, rest_poll_seconds: float = 1.0) -> None:
        self.exchange_id = exchange_id
        self.symbols = list(symbols)
        self.agg = aggregator or MicroBarAggregator()
        self.rest_poll_seconds = rest_poll_seconds
        self._tasks: list[asyncio.Task] = []
        self._ws = None
        self._rest = None
        self.mode = "init"
        self.last_msg_ts = 0.0
        self.tick_size: dict[str, float] = {}
        self._ccxt_map: dict[str, str] = {s: unified_symbol(s) for s in self.symbols}
        self._last_sym_ts: dict[str, float] = {}
        self._stop = False

    async def start(self) -> None:
        self._stop = False
        try:
            import ccxt.pro as ccxtpro  # type: ignore

            self._ws = getattr(ccxtpro, self.exchange_id)({"enableRateLimit": True,
                                                            "options": {"defaultType": "swap"}})
            self.mode = "websocket"
        except Exception as exc:
            logger.warning("MICRO_FEED ccxt.pro unavailable ({}); REST fallback", exc)
            self._ws = None
        try:
            import ccxt.async_support as ccxt_rest

            self._rest = getattr(ccxt_rest, self.exchange_id)({"enableRateLimit": True,
                                                               "options": {"defaultType": "swap"}})
            await self._rest.load_markets()
            for s in self.symbols:
                cs = self._ccxt_map.get(s, s)
                m = self._rest.markets.get(cs) or self._rest.markets.get(s) or {}
                tick = (m.get("precision") or {}).get("price")
                if tick:
                    self.tick_size[s] = float(tick)
            await self._seed_history()
        except Exception as exc:
            logger.warning("MICRO_FEED REST init failed: {}", exc)
        if self._ws is None:
            self.mode = "rest_poll"
        for s in self.symbols:
            if self._ws is not None:
                self._tasks.append(asyncio.create_task(self._ws_trades(s)))
                self._tasks.append(asyncio.create_task(self._ws_book(s)))
                self._tasks.append(asyncio.create_task(self._ws_lag_poll(s)))
            else:
                self._tasks.append(asyncio.create_task(self._rest_poll(s)))
        logger.info("MICRO_FEED_READY | exchange={} mode={} symbols={}", self.exchange_id, self.mode, self.symbols)

    async def _seed_history(self) -> None:
        for s in self.symbols:
            for tf_sec, tf in ((60, "1m"), (300, "5m")):
                try:
                    rows = await self._rest.fetch_ohlcv(self._ccxt_map.get(s, s), tf, limit=120)
                    self.agg.seed_ohlcv(s, tf_sec, rows[:-1])
                except Exception as exc:
                    logger.debug("MICRO_FEED seed {} {} failed: {}", s, tf, exc)

    async def _ws_trades(self, symbol: str) -> None:
        cs = self._ccxt_map.get(symbol, symbol)
        backoff = 1.0
        while not self._stop:
            try:
                trades = await self._ws.watch_trades(cs)
                backoff = 1.0
                for t in trades:
                    self.agg.on_trade(symbol, int(t["timestamp"]), float(t["price"]),
                                      float(t.get("amount") or 0.0), str(t.get("side") or ""))
                self.last_msg_ts = time.time()
                self._last_sym_ts[symbol] = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("MICRO_FEED trades {} err: {}", symbol, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 15.0)

    async def _ws_book(self, symbol: str) -> None:
        cs = self._ccxt_map.get(symbol, symbol)
        backoff = 1.0
        while not self._stop:
            try:
                ob = await self._ws.watch_order_book(cs, 10)
                backoff = 1.0
                bids, asks = ob.get("bids") or [], ob.get("asks") or []
                if bids and asks:
                    bd = sum(float(p) * float(q) for p, q in bids[:10])
                    ad = sum(float(p) * float(q) for p, q in asks[:10])
                    self.agg.on_book(symbol, int(ob.get("timestamp") or time.time() * 1000),
                                     float(bids[0][0]), float(asks[0][0]), bd, ad)
                    self.last_msg_ts = time.time()
                    self._last_sym_ts[symbol] = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("MICRO_FEED book {} err: {}", symbol, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 15.0)

    async def _ws_lag_poll(self, symbol: str) -> None:
        """REST ticker fallback that only fires when this symbol's WS stream lags.

        A symbol is 'stale' when no WS trade/book update has been seen for
        ``LAG_SECONDS`` (with a grace period for symbols that never got a
        first message). While stale, one REST book+ticker poll per interval
        keeps the aggregator fed; the poller idles once WS recovers.
        """
        cs = self._ccxt_map.get(symbol, symbol)
        started = time.time()
        lagged_logged = False
        while not self._stop:
            await asyncio.sleep(3.0)
            if self._stop:
                return
            last = self._last_sym_ts.get(symbol)
            if last is None:
                stale = (time.time() - started) > 15.0
            else:
                stale = (time.time() - last) > 8.0
            if not stale:
                lagged_logged = False
                continue
            if not lagged_logged:
                logger.info("MICRO_FEED_LAG_FALLBACK | {} | WS stale -> REST ticker polling", symbol)
                lagged_logged = True
            try:
                ob = await self._rest.fetch_order_book(cs, 10)
                tk = await self._rest.fetch_ticker(cs)
                now = int(time.time() * 1000)
                bids, asks = ob.get("bids") or [], ob.get("asks") or []
                if bids and asks:
                    bd = sum(float(p) * float(q) for p, q in bids[:10])
                    ad = sum(float(p) * float(q) for p, q in asks[:10])
                    self.agg.on_book(symbol, now, float(bids[0][0]), float(asks[0][0]), bd, ad)
                if tk.get("last"):
                    self.agg.on_trade(symbol, now, float(tk["last"]), 0.0, "")
                self.last_msg_ts = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("MICRO_FEED lag poll {} err: {}", symbol, exc)

    async def _rest_poll(self, symbol: str) -> None:
        cs = self._ccxt_map.get(symbol, symbol)
        while not self._stop:
            try:
                ob = await self._rest.fetch_order_book(cs, 10)
                tk = await self._rest.fetch_ticker(cs)
                now = int(time.time() * 1000)
                bids, asks = ob.get("bids") or [], ob.get("asks") or []
                if bids and asks:
                    bd = sum(float(p) * float(q) for p, q in bids[:10])
                    ad = sum(float(p) * float(q) for p, q in asks[:10])
                    self.agg.on_book(symbol, now, float(bids[0][0]), float(asks[0][0]), bd, ad)
                if tk.get("last"):
                    self.agg.on_trade(symbol, now, float(tk["last"]), 0.0, "")
                self.last_msg_ts = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("MICRO_FEED poll {} err: {}", symbol, exc)
            await asyncio.sleep(self.rest_poll_seconds)

    async def stop(self) -> None:
        self._stop = True
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        for ex in (self._ws, self._rest):
            try:
                if ex is not None:
                    await ex.close()
            except Exception:
                pass
