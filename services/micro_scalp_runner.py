"""Micro-scalp runner: feed -> deterministic signals -> maker-first orders -> hold timers.

Hot path (``tick``) is pure in-memory: no LLM, no network, no DB writes except when a
trade closes. Paper/DEMO mode (``micro_scalp_live=False``) simulates maker fills against
the live ccxt.pro stream; live mode additionally dispatches through the receiver webhook.
"""
from __future__ import annotations

import asyncio
from collections import deque
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

try:
    from loguru import logger
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

from services.loss_triggered_strategy_switcher import classify_micro_regime
from services.micro_scalp_strategies import (
    MAKER_FEE_RATE,
    MICRO_STRATEGY_IDS,
    TAKER_FEE_RATE,
    build_micro_order,
    evaluate_micro_hold_exit,
    evaluate_signal,
    position_pnl_usdt,
)
from services.micro_timeframe_feed import MicroBarAggregator, MicroFeed, raw_symbol

EVAL_BUDGET_MS = 50.0


def parse_micro_symbols(raw: str) -> list[str]:
    """Normalize a comma-separated watchlist into raw broker tickers.

    Accepts either raw tickers (``BTCUSDT``) or unified ccxt symbols
    (``BTC/USDT:USDT``). Internal keys — aggregator bars, strategy brain
    records and webhook payloads — are always raw; unified notation is only
    ever resolved inside :class:`MicroFeed` for exchange-facing calls.
    """
    out: list[str] = []
    seen: set[str] = set()
    for token in str(raw or "").split(","):
        sym = raw_symbol(token)
        if sym and sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def load_universe_watchlist(limit: int = 60) -> list[tuple[str, str]]:
    """Return ``(exchange, raw_symbol)`` pairs from the live scalping universe.

    Used when ``micro_scalp_symbols=AUTO`` so the legacy feed is not pinned to
    a hardcoded 12-major list.  One row per raw ticker is kept (best-scoring
    venue) to keep subscriptions and candle warmup bounded.
    """
    path = Path(os.getenv("SCALPING_DB_PATH", "data/scalping_system.sqlite"))
    if not path.is_file():
        alt = Path(__file__).resolve().parent.parent / "data" / "scalping_system.sqlite"
        path = alt if alt.is_file() else path
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        try:
            cur = conn.execute(
                "SELECT exchange, symbol FROM scalp_universe_tickers "
                "ORDER BY scalp_score DESC, volume_24h_usd DESC"
            )
            for exch, sym in cur:
                exch = str(exch or "").strip().lower()
                sym = str(sym or "").strip().upper()
                if exch not in {"binance", "bybit", "okx"} or not sym:
                    continue
                if sym in seen:
                    continue
                seen.add(sym)
                rows.append((exch, sym))
                if len(rows) >= max(1, int(limit)):
                    break
        finally:
            conn.close()
    except Exception:
        return []
    return rows


class MicroScalpRunner:
    def __init__(
        self,
        settings: Any,
        *,
        brain: Any | None = None,
        feed: MicroFeed | None = None,
        aggregator: MicroBarAggregator | None = None,
        switcher: Any | None = None,
        webhook: Any | None = None,
        clock: Any = time.time,
    ) -> None:
        self.settings = settings
        self.live = bool(getattr(settings, "micro_scalp_live", False))
        # Parallel-isolated architecture: when enabled, this legacy runner only
        # manages already-open micro positions — all NEW entries are produced by
        # the isolated parallel scalp nodes into the Redis queue (zero switching).
        self.parallel_mode = bool(getattr(settings, "parallel_scalp_enabled", False))
        self.max_concurrent = int(getattr(settings, "micro_scalp_max_concurrent", 2))
        self.router_interval = float(getattr(settings, "micro_router_interval_seconds", 15.0))
        self.clock = clock
        if brain is None:
            from services.strategy_brain_db import get_strategy_brain_db

            brain = get_strategy_brain_db()
        self.brain = brain
        self.agg = aggregator or (feed.agg if feed else MicroBarAggregator())
        self.feed = feed
        self.feeds: list[MicroFeed] = [feed] if feed is not None else []
        self._tick_sizes: dict[str, float] = {}
        self.switcher = switcher
        self.webhook = webhook
        self.pending: dict[str, dict[str, Any]] = {}
        self.positions: dict[str, dict[str, Any]] = {}
        self.last_close_ts: dict[str, float] = {}
        self.trades: deque[dict[str, Any]] = deque(maxlen=200)  # newest first
        self.last_eval_ms = 0.0
        self.max_eval_ms = 0.0
        self.tick_count = 0
        self._last_log = 0.0
        self._last_router = 0.0
        self._last_hb = 0.0
        self.empty_scan_cycles = 0
        self._cfg_cache: tuple[float, str, dict[str, dict[str, Any]]] = (0.0, "", {})
        self._task: asyncio.Task | None = None
        self._stop = False
        self.symbols: list[str] = list(feed.symbols) if feed else []

    # ------------------------------ config ------------------------------- #
    def _brain_view(self, now: float) -> tuple[str, dict[str, dict[str, Any]]]:
        ts, active, cfgs = self._cfg_cache
        if now - ts < 1.0 and active:
            return active, cfgs
        snap = self.brain.get_brain_snapshot()
        active = str(snap.get("active_strategy_id") or "")
        strategies = snap.get("strategies") or {}
        cfgs = {k: dict((strategies.get(k) or {}).get("config") or {}) for k in MICRO_STRATEGY_IDS if k in strategies}
        self._cfg_cache = (now, active, cfgs)
        return active, cfgs

    # ------------------------------- tick -------------------------------- #
    async def tick(self) -> dict[str, Any]:
        from services.strategy_d_scalper import (
            BLOCKED_DISALLOWED_STRATEGY,
            BLOCKED_NON_STRATEGY_D,
            is_strict_two_strategy_whitelist_enabled,
            is_strategy_d_exclusive_enabled,
        )

        if is_strategy_d_exclusive_enabled(self.settings):
            return {"active": "strategy_d", "skipped": True, "reason": BLOCKED_NON_STRATEGY_D, "entries": [], "exits": []}
        if is_strict_two_strategy_whitelist_enabled(self.settings) and not self.positions and not self.pending:
            return {"active": None, "skipped": True, "reason": BLOCKED_DISALLOWED_STRATEGY, "entries": [], "exits": []}
        now = self.clock()
        now_ms = int(now * 1000)
        self.tick_count += 1
        # Liveness heartbeat (throttled to 1/s): the micro loop runs ~10x/s, so
        # a fresh heartbeat here proves the whole engine process is alive for
        # the /panel/status pulse timer and the telemetry STALE flag.
        if now - self._last_hb >= 1.0:
            self._last_hb = now
            try:
                from graph.workflow import write_heartbeat

                write_heartbeat()
            except Exception:
                pass
        active, cfgs = self._brain_view(now)
        summary: dict[str, Any] = {"active": active, "symbols": {}, "entries": [], "exits": []}
        snaps: list[dict[str, Any]] = []
        for symbol in self.symbols or self.agg.symbols:
            t0 = time.perf_counter()
            snap = self.agg.snapshot(symbol, now_ms)
            if snap is None:
                continue
            snaps.append(snap)
            exit_ev = await self._manage(symbol, snap, now, cfgs)
            if exit_ev:
                summary["exits"].append(exit_ev)
            if active in cfgs and symbol not in self.positions and symbol not in self.pending:
                ev = await self._maybe_enter(symbol, snap, active, cfgs[active], now)
                if ev:
                    summary["entries"].append(ev)
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_eval_ms = ms
            self.max_eval_ms = max(self.max_eval_ms, ms)
            if ms > EVAL_BUDGET_MS:
                logger.warning("MICRO_EVAL_SLOW | {} {:.1f}ms > {}ms", symbol, ms, EVAL_BUDGET_MS)
            summary["symbols"][symbol] = {
                "px": snap["price"], "spread_bps": round(snap["spread_pct"] * 1e4, 2),
                "bars": (snap.get("bars_1s"), snap.get("bars_5s"), snap.get("bars_1m")),
            }
        self.regime = classify_micro_regime(snaps)
        if now - self._last_log >= 10.0 or self.tick_count == 1:
            self._last_log = now
            logger.info(
                "MICRO_LOOP_TICK | n={} mode={} active={} eval_ms={:.2f} max_ms={:.2f} open={} pending={} "
                "regime={} feed={} syms={}",
                self.tick_count, "LIVE" if self.live else "PAPER", active, self.last_eval_ms, self.max_eval_ms,
                len(self.positions), len(self.pending), self.regime,
                ",".join(f"{f.exchange_id}:{f.mode}" for f in self.feeds) or "n/a",
                summary["symbols"],
            )
        if (
            self.switcher is not None
            and not self.parallel_mode
            and now - self._last_router >= self.router_interval
        ):
            self._last_router = now
            # (Parallel-isolated architecture: this legacy single-active router
            # is bypassed entirely — zero cascade, zero strategy switching.)
            # A setup approved this tick must reach the execution queue before
            # any router decision can preempt its strategy.  Skip the router
            # entirely while a fresh entry/pending order is being dispatched.
            if summary["entries"] or self.pending:
                self.empty_scan_cycles = 0
                return summary
            # Zero-setup cascade bookkeeping (one cycle == one router cadence,
            # ~15s): a found setup or any open/pending position resets the
            # dry-spell counter; a fully idle flat cycle increments it.
            if self.positions:
                self.empty_scan_cycles = 0
            else:
                self.empty_scan_cycles += 1
            try:
                dec = await self.switcher.run_micro_router(
                    "micro_runner",
                    empty_scan_cycles=self.empty_scan_cycles,
                    open_positions=len(self.positions) + len(self.pending),
                )
                if dec.get("switch"):
                    self._cfg_cache = (0.0, "", {})
                    # fresh dry-spell window for the newly activated strategy
                    self.empty_scan_cycles = 0
                logger.info("MICRO_ROUTER_TICK | active={} target={} switch={} reason={} consec_sl={} roll5={} empty_cycles={}",
                            dec.get("active_id"), dec.get("target"), dec.get("switch"), dec.get("reason"),
                            dec.get("consecutive_sl"), dec.get("rolling5_net"), self.empty_scan_cycles)
            except Exception as exc:
                logger.warning("MICRO_ROUTER_ERROR | {}", exc)
        return summary

    # ------------------------------ entries ------------------------------ #
    async def _maybe_enter(self, symbol: str, snap: dict[str, Any], sid: str, cfg: dict[str, Any], now: float) -> dict | None:
        from services.strategy_d_scalper import (
            is_core_two_strategy_allowed,
            is_strict_two_strategy_whitelist_enabled,
        )

        if is_strict_two_strategy_whitelist_enabled(self.settings):
            core_ok, _ = is_core_two_strategy_allowed(sid, strategy=sid)
            if not core_ok:
                return None
        if self.parallel_mode:
            # Parallel-isolated architecture: entries are produced exclusively
            # by the isolated parallel scalp nodes into the Redis queue.
            return None
        if len(self.positions) + len(self.pending) >= self.max_concurrent:
            return None
        if now - self.last_close_ts.get(symbol, 0.0) < float(cfg.get("cooldown_seconds") or 0):
            return None
        sig = evaluate_signal(sid, snap, cfg)
        if not sig.get("signal"):
            return None
        allowed, why = self.brain.is_strategy_allowed_for_entry(sid, side=sig["side"])
        if not allowed:
            return None
        tick = self._tick_sizes.get(symbol, 0.0)
        order = build_micro_order(cfg, sig["side"], snap, tick_size=tick)
        order.update(placed_ts=now, cfg=cfg, signal=sig)
        self.pending[symbol] = order
        logger.info("MICRO_ENTRY_SIGNAL | {} {} {} limit={} sl={} tp1={} be_wr={:.3f} mode={}",
                    sid, symbol, sig["side"], order["limit_price"], order["sl"], order["tp1"],
                    sig["edge"]["breakeven_winrate"], "LIVE" if self.live else "PAPER")
        if self.live:
            await self._dispatch(order)
        return {"symbol": symbol, "strategy_id": sid, "side": sig["side"], "limit": order["limit_price"]}

    async def _dispatch(self, order: dict[str, Any]) -> None:
        payload = {k: v for k, v in order.items() if k not in {"cfg", "signal", "placed_ts"}}
        try:
            svc = self.webhook
            if svc is None:
                from services.webhook_service import get_webhook_service

                svc = self.webhook = await get_webhook_service()
            res = await svc.send_signal(payload)
            logger.info("MICRO_LIVE_DISPATCH | {} {} ok={}", payload.get("symbol"), payload.get("side"), res.get("success"))
        except Exception as exc:
            logger.warning("MICRO_LIVE_DISPATCH_FAILED | {}", exc)

    # ---------------------------- position mgmt -------------------------- #
    async def _manage(self, symbol: str, snap: dict[str, Any], now: float, cfgs: dict[str, dict[str, Any]]) -> dict | None:
        px = snap["price"]
        pend = self.pending.get(symbol)
        if pend is not None:
            long = pend["side"] == "LONG"
            filled = px <= pend["limit_price"] if long else px >= pend["limit_price"]
            if filled:
                del self.pending[symbol]
                pend.update(entry_ts=now, remaining=pend["qty"], realized=0.0, fees=pend["qty"] * pend["entry"] * MAKER_FEE_RATE,
                            tp1_done=False)
                self.positions[symbol] = pend
                logger.info("MICRO_FILL (paper) | {} {} {} @ {}", pend["strategy_id"], symbol, pend["side"], pend["entry"])
            elif now - pend["placed_ts"] >= float(pend["cfg"].get("entry_timeout_seconds") or 5.0):
                del self.pending[symbol]
                logger.info("MICRO_ENTRY_TIMEOUT | {} {} unfilled -> cancelled", pend["strategy_id"], symbol)
            return None
        pos = self.positions.get(symbol)
        if pos is None:
            return None
        cfg = pos["cfg"]  # exits always use the ORIGINATING strategy's rules (switch-safe)
        long = pos["side"] == "LONG"
        sl, tp1, tp2 = pos["sl"], pos["tp1"], pos.get("tp2")
        hit_sl = px <= sl if long else px >= sl
        hit_tp1 = (not pos["tp1_done"]) and (px >= tp1 if long else px <= tp1)
        hit_tp2 = bool(tp2) and pos["tp1_done"] and (px >= tp2 if long else px <= tp2)
        if hit_sl:
            return await self._close(symbol, pos, sl, "SL", taker=True, now=now)
        if hit_tp1:
            frac = float(pos.get("tp1_close_pct") or 1.0)
            if frac >= 0.999 or not tp2:
                return await self._close(symbol, pos, tp1, "TP1", taker=False, now=now)
            qty = pos["remaining"] * frac
            pos["realized"] += position_pnl_usdt(pos["side"], pos["entry"], tp1, qty)
            pos["fees"] += qty * tp1 * MAKER_FEE_RATE
            pos["remaining"] -= qty
            pos["tp1_done"] = True
            if cfg.get("be_after_tp1"):
                d = 1 if long else -1
                pos["sl"] = pos["entry"] * (1 + d * float(cfg.get("be_roi_after_tp1") or 0.005) / pos["leverage"])
            return None
        if hit_tp2:
            return await self._close(symbol, pos, tp2, "TP2", taker=False, now=now)
        elapsed = now - pos["entry_ts"]
        pnl = pos["realized"] + position_pnl_usdt(pos["side"], pos["entry"], px, pos["remaining"])
        ex = evaluate_micro_hold_exit(cfg, elapsed_seconds=elapsed, pnl_usdt=pnl)
        if ex["triggered"]:
            return await self._close(symbol, pos, px, ex["exit_reason"], taker=True, now=now)
        return None

    async def _close(self, symbol: str, pos: dict[str, Any], price: float, reason: str, *, taker: bool, now: float) -> dict:
        rate = TAKER_FEE_RATE if taker else MAKER_FEE_RATE
        gross = pos["realized"] + position_pnl_usdt(pos["side"], pos["entry"], price, pos["remaining"])
        fees = pos["fees"] + pos["remaining"] * price * rate
        net = gross - fees
        del self.positions[symbol]
        self.last_close_ts[symbol] = now
        rec = {
            "strategy_id": pos["strategy_id"], "symbol": symbol, "side": pos["side"], "net_pnl": net,
            "gross_pnl": gross, "fees": fees, "exit_reason": reason, "closed_ts": now,
            "held_seconds": now - pos["entry_ts"],
        }
        self.trades.appendleft(rec)
        try:
            self.brain.record_trade_result(pos["strategy_id"], gross_pnl_usdt=gross, fees_usdt=fees,
                                           net_pnl_usdt=net, exit_reason=reason)
        except Exception as exc:
            logger.warning("MICRO_RECORD_FAILED | {}", exc)
        logger.info("MICRO_EXIT | {} {} {} reason={} held={:.1f}s net={:+.4f} USDT", pos["strategy_id"], symbol,
                    pos["side"], reason, rec["held_seconds"], net)
        if self.live:
            await self._dispatch({"symbol": symbol, "action": "close", "reduce_only": True,
                                  "strategy_id": pos["strategy_id"], "origin": "lg", "source_detail": "micro_scalp"})
        return rec

    # ----------------------------- lifecycle ------------------------------ #
    async def start(self) -> None:
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            logger.info("MICRO_RUNNER_DISABLED | strategy_d_exclusive=True")
            return
        try:
            self.brain.register_micro_scalp_strategies()
        except Exception as exc:
            logger.warning("MICRO_REGISTER_FAILED | {}", exc)
        if self.switcher is None and bool(getattr(self.settings, "micro_router_enabled", True)):
            from services.loss_triggered_strategy_switcher import LossTriggeredStrategySwitcher

            self.switcher = LossTriggeredStrategySwitcher(settings=self.settings, brain_db=self.brain, enable_llm=False)
        if self.switcher is not None:
            self.switcher.micro_trade_provider = lambda: list(self.trades)
            self.switcher.micro_regime_provider = lambda: getattr(self, "regime", {})
        if self.feed is None:
            raw_cfg = str(getattr(self.settings, "micro_scalp_symbols", "") or "").strip()
            auto = raw_cfg.upper() in {"", "AUTO", "UNIVERSE", "ALL"}
            if auto:
                max_syms = int(getattr(self.settings, "micro_scalp_max_symbols", 60) or 60)
                watch = load_universe_watchlist(max_syms)
                groups: dict[str, list[str]] = {}
                for exch, sym in watch:
                    groups.setdefault(exch, []).append(sym)
                self.feeds = [
                    MicroFeed(exch, syms, self.agg)
                    for exch, syms in groups.items()
                    if syms
                ]
                self.symbols = [sym for _, sym in watch]
            else:
                syms = parse_micro_symbols(raw_cfg)
                exchanges = [
                    x.strip().lower()
                    for x in str(getattr(self.settings, "micro_scalp_exchange", "bybit")).split(",")
                    if x.strip()
                ]
                primary = exchanges[0] if exchanges else "bybit"
                self.feeds = [MicroFeed(primary, syms, self.agg)]
                self.symbols = syms
            self.feed = self.feeds[0] if self.feeds else None
        elif not self.feeds:
            self.feeds = [self.feed]
        await asyncio.gather(*(feed.start() for feed in self.feeds), return_exceptions=True)
        self._tick_sizes = {}
        for feed in self.feeds:
            try:
                self._tick_sizes.update(feed.tick_size)
            except Exception:
                pass
        self._stop = False
        self._task = asyncio.create_task(self._loop())
        logger.info(
            "MICRO_RUNNER_STARTED | mode={} symbols={} feeds={}",
            "LIVE" if self.live else "PAPER",
            len(self.symbols),
            ",".join(f"{f.exchange_id}:{len(f.symbols)}" for f in self.feeds),
        )

    async def _loop(self) -> None:
        while not self._stop:
            t0 = time.perf_counter()
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("MICRO_TICK_ERROR | {}", exc)
            await asyncio.sleep(max(0.01, 0.10 - (time.perf_counter() - t0)))

    async def stop(self) -> None:
        self._stop = True
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        for feed in self.feeds or ([self.feed] if self.feed else []):
            try:
                await feed.stop()
            except Exception:
                pass
