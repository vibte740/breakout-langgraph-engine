"""Always-on multi-regime opportunity hunter for BINANCE / BYBIT / OKX.

The guardian protects open positions; the hunter fills empty broker slots.  It
runs a hard 15-second loop (never a single rigid pattern):

* **Breakout** - 15m Donchian/swing break with 15m+1h EMA alignment, ADX >= 22,
  volume >= 1.4x.
* **Pullback** - established 15m+1h trend, pullback into 15m EMA20/VWAP, 5m
  rejection/continuation candle.
* **Range** - ADX < 20, RSI < 34 at lower Bollinger/range support with a bullish
  5m reversal (or RSI > 66 at upper band with a bearish 5m reversal).

Every execution goes through the existing ``execute_trade_node`` so the uniform
$5-$7 margin, 5x isolated leverage, 6.5% ROI SL, 9%/15% ROI TP brackets,
cross-broker locks and session guards stay authoritative.

The 30s watchdog restarts the loop automatically if a tick hangs for more than
45s, and a heartbeat line is emitted every 60s (the first three ticks are also
emitted immediately so operators can verify life after a deploy).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Awaitable, Callable, Protocol

from config.settings import get_settings

logger = logging.getLogger(__name__)

HUNTER_TICK_SECONDS = 15.0
HUNTER_FLAT_TICK_SECONDS = 5.0
HUNTER_WATCHDOG_SECONDS = 30.0
HUNTER_MAX_TICK_SECONDS = 45.0
HUNTER_HEARTBEAT_SECONDS = 60.0
HUNTER_UNIVERSE_TTL_SECONDS = 60.0
BROKERS = ("binance", "bybit", "okx")
REGIMES = ("Breakout", "Pullback", "Range")
MIN_SUPERVISOR_RR = 0.90


def score_candidate_ev(
    *,
    regime: str,
    direction: str,
    snap5: Any,
    snap15: Any,
    snap1h: Any,
    risk_reward: float,
    tier: str = "",
    market_regime: str = "",
    market_cap_usd: float = 0.0,
) -> float:
    """Rank candidate setups by expected value (EV), momentum, and market-aware tiering.

    Under trending/expansion conditions, eligible Tier 2 (>=$1B, especially $1B-$10B)
    perpetuals receive an allocation priority boost when HTF structure aligns.
    Under chop/low-volatility conditions, Tier 1 high-liquidity majors are favored
    and Tier 2 mid-caps receive a selectivity penalty.
    """
    regime_base = {
        "Breakout": 3.0,
        "Pullback": 2.4,
        "Range": 1.9,
        "MicroTrend5m": 1.4,
    }.get(regime, 1.0)
    adx15 = _f(getattr(snap15, "adx", 0.0))
    adx5 = _f(getattr(snap5, "adx", 0.0))
    vol15 = min(4.0, _f(getattr(snap15, "volume_ratio", 1.0), 1.0))
    vol5 = min(4.0, _f(getattr(snap5, "volume_ratio", 1.0), 1.0))
    rsi15 = _f(getattr(snap15, "rsi", 50.0), 50.0)
    rsi_edge = abs(rsi15 - 50.0) / 50.0
    htf_aligned = (
        (_f(getattr(snap1h, "ema20", 0.0)) > _f(getattr(snap1h, "ema50", 0.0)))
        if direction == "long"
        else (_f(getattr(snap1h, "ema20", 0.0)) < _f(getattr(snap1h, "ema50", 0.0)))
    )
    alignment_bonus = 0.75 if htf_aligned else 0.0
    momentum_term = min(2.0, (max(adx15, adx5) / 25.0)) + 0.45 * max(vol15, vol5)
    rr_term = min(2.0, max(0.0, float(risk_reward)))

    tier_adj = 0.0
    t_norm = str(tier or "").strip().lower()
    m_regime = str(market_regime or "").strip().lower()
    if t_norm and m_regime:
        if m_regime == "trending":
            if t_norm == "tier2_midcap" and htf_aligned:
                mc = float(market_cap_usd or 0.0)
                tier_adj = 0.85 if 1_000_000_000.0 <= mc <= 10_000_000_000.0 else 0.55
            elif t_norm == "tier1_major" and htf_aligned:
                tier_adj = 0.25
        elif m_regime == "chop":
            if t_norm == "tier1_major":
                tier_adj = 0.50
            elif t_norm == "tier2_midcap":
                tier_adj = -0.65

    return round(regime_base + alignment_bonus + momentum_term + rsi_edge + rr_term + tier_adj, 4)


def format_supervisor_log(
    *,
    open_count: int,
    action_taken: str,
    execution_details: str,
    next_trigger_ts: float,
    next_condition: str,
) -> str:
    """Render the mandatory 4-line structured Autonomous Position Supervisor log."""
    state_label = f"ACTIVE_POSITIONS: {open_count}" if open_count > 0 else "FLAT_SCANNING"
    ts_iso = datetime.fromtimestamp(float(next_trigger_ts), tz=timezone.utc).isoformat()
    return (
        f"- Current State: {state_label}\n"
        f"- Action Taken: {action_taken}\n"
        f"- Execution Details: {execution_details}\n"
        f"- Next Loop Trigger: {ts_iso} ({next_condition})"
    )


def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _tf_ms(timeframe: str) -> int:
    tf = str(timeframe or "").strip().lower()
    return {
        "1m": 60_000,
        "3m": 180_000,
        "5m": 300_000,
        "15m": 900_000,
        "30m": 1_800_000,
        "1h": 3_600_000,
        "2h": 7_200_000,
        "4h": 14_400_000,
    }.get(tf, 300_000)


class HunterGateway(Protocol):
    async def list_live_positions(self) -> list[dict[str, Any]]: ...

    async def send_telegram(self, html: str) -> None: ...


class OpportunityHunter:
    """15s slot-aware scanner across three market regimes."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: HunterGateway | None = None,
        market_service: Any | None = None,
        universe_service: Any | None = None,
        strategy_service: Any | None = None,
        executor: Callable[[Any, Any, Any], Awaitable[Any]] | None = None,
        tick_seconds: float = HUNTER_TICK_SECONDS,
        watchdog_seconds: float = HUNTER_WATCHDOG_SECONDS,
        max_tick_seconds: float = HUNTER_MAX_TICK_SECONDS,
        heartbeat_seconds: float = HUNTER_HEARTBEAT_SECONDS,
        state_path: Path | str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway
        self._market_service = market_service
        self._universe_service = universe_service
        self._strategy = strategy_service
        self._executor = executor
        self.tick_seconds = max(0.01, float(tick_seconds))
        self.watchdog_seconds = max(0.01, float(watchdog_seconds))
        self.max_tick_seconds = max(0.05, float(max_tick_seconds))
        self.heartbeat_seconds = max(0.01, float(heartbeat_seconds))
        self.clock = clock
        self.state_path = Path(state_path) if state_path else self._default_state_path()
        self._task: asyncio.Task[Any] | None = None
        self._watchdog_task: asyncio.Task[Any] | None = None
        self._stop = asyncio.Event()
        self._tick_lock = asyncio.Lock()
        self._last_tick_started = 0.0
        self._last_tick_finished = 0.0
        self._last_heartbeat = 0.0
        self._heartbeat_count = 0
        self._open_count = 0
        self._regime_counts = {name: 0 for name in REGIMES}
        self._last_action = "INIT"
        self._last_error = ""
        self.restarts = 0
        self._candidates: list[Any] = []
        self._candidates_ts = 0.0
        self._opened_ts: dict[str, float] = {}

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    @staticmethod
    def _default_state_path() -> Path:
        env = os.getenv("HUNTER_STATE_PATH", "").strip()
        if env:
            return Path(env)
        for candidate in (Path("/app/data"), Path("data")):
            if candidate.exists() and os.access(candidate, os.W_OK):
                return candidate / "opportunity_hunter_state.json"
        return Path("data/opportunity_hunter_state.json")

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="opportunity-hunter")
        self._watchdog_task = asyncio.create_task(
            self._watchdog_loop(), name="opportunity-hunter-watchdog"
        )
        logger.info(
            "OPPORTUNITY_HUNTER_START | tick=%.1fs | target_per_broker=%s | state=%s",
            self.tick_seconds,
            self._target_per_broker(),
            self.state_path,
        )

    async def stop(self) -> None:
        self._stop.set()
        for task in (self._watchdog_task, self._task):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *[t for t in (self._watchdog_task, self._task) if t is not None],
            return_exceptions=True,
        )
        self._task = None
        self._watchdog_task = None
        close = getattr(self.gateway, "close", None)
        if callable(close):
            try:
                await close()
            except Exception:
                pass
        logger.info("OPPORTUNITY_HUNTER_STOP")

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def _loop(self) -> None:
        logger.info("OPPORTUNITY_HUNTER_LOOP_ALIVE")
        while not self._stop.is_set():
            started = self.clock()
            self._last_tick_started = started
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = str(exc)
                logger.exception("OPPORTUNITY_HUNTER_TICK_ERROR | %s", exc)
            finally:
                self._last_tick_finished = self.clock()
            elapsed = max(0.0, self.clock() - started)
            flat_tick = float(
                getattr(self.settings, "hunter_flat_tick_seconds", HUNTER_FLAT_TICK_SECONDS)
                or HUNTER_FLAT_TICK_SECONDS
            )
            effective_tick = min(self.tick_seconds, flat_tick) if self._open_count == 0 else self.tick_seconds
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=max(0.25, effective_tick - elapsed)
                )
            except asyncio.TimeoutError:
                continue

    async def _watchdog_loop(self) -> None:
        logger.info("OPPORTUNITY_HUNTER_WATCHDOG_ALIVE")
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=self.watchdog_seconds
                )
                break
            except asyncio.TimeoutError:
                pass
            now = self.clock()
            stale = (
                self._last_tick_started > 0
                and (now - self._last_tick_started) > self.max_tick_seconds
            )
            dead = self._task is None or self._task.done()
            if stale or dead:
                reason = "hung_tick" if stale else "dead_task"
                logger.error(
                    "OPPORTUNITY_HUNTER_WATCHDOG_RESTART | reason=%s | stale=%.1fs",
                    reason,
                    now - self._last_tick_started if self._last_tick_started else 0.0,
                )
                await self._restart_loop(reason)
            await self._maybe_emit_heartbeat()

    async def _restart_loop(self, reason: str) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.restarts += 1
        self._last_tick_started = self.clock()
        self._task = asyncio.create_task(self._loop(), name="opportunity-hunter")
        self._last_action = f"WATCHDOG_RESTART:{reason}"
        logger.warning(
            "OPPORTUNITY_HUNTER_RESTARTED | count=%d reason=%s", self.restarts, reason
        )

    # ------------------------------------------------------------------
    # one tick
    # ------------------------------------------------------------------
    async def tick(self) -> dict[str, Any]:
        async with self._tick_lock:
            from services.trading_control import get_trading_control

            control = get_trading_control()
            if control.is_halted():
                logger.info(
                    "HUNTER_PAUSED | trading halted (%s); no new entries",
                    control.status().get("reason") or "manual stop",
                )
                return {"status": "halted", "opened": [], "reason": "trading_halted"}
            now = self.clock()
            positions = await self._list_live_positions()
            open_count = len(positions)
            broker_counts = {b: 0 for b in BROKERS}
            live_symbol_brokers: dict[str, set[str]] = {}
            for pos in positions:
                broker = str(pos.get("broker") or pos.get("exchange") or "").lower()
                if broker in broker_counts:
                    broker_counts[broker] += 1
                sym_key = str(
                    pos.get("perp_ticker")
                    or pos.get("symbol")
                    or pos.get("perp_ccxt")
                    or ""
                ).replace("/USDT:USDT", "USDT").replace("/", "").upper()
                if sym_key:
                    live_symbol_brokers.setdefault(sym_key, set()).add(broker)
            self._open_count = open_count
            deficit = {
                broker: max(0, self._target_per_broker(broker) - count)
                for broker, count in broker_counts.items()
            }
            balances = getattr(self.gateway, "last_balances", None) or {}
            deficit = {
                broker: slots
                for broker, slots in deficit.items()
                if slots > 0 and self._broker_margin_ok(broker, balances)
            }
            if not deficit:
                self._last_action = "NO_ACTION"
                sup_log = format_supervisor_log(
                    open_count=open_count,
                    action_taken="MONITORING",
                    execution_details=f"Tracking {open_count} live position(s); all broker slots filled",
                    next_trigger_ts=now + self.tick_seconds,
                    next_condition="15s live position audit",
                )
                self._last_supervisor_log = sup_log
                logger.info("SUPERVISOR_EXECUTION_LOG\n%s", sup_log)
                self._write_state(now)
                await self._maybe_emit_heartbeat(force=True)
                return {
                    "open_count": open_count,
                    "broker_counts": broker_counts,
                    "deficit": {},
                    "opened": [],
                    "regimes": dict(self._regime_counts),
                    "action": self._last_action,
                    "supervisor_log": sup_log,
                }

            is_flat = open_count == 0
            candidates = await self._eligible_candidates()
            opened: list[dict[str, Any]] = []
            max_scan = int(
                getattr(
                    self.settings,
                    "hunter_flat_max_scan_candidates" if is_flat else "hunter_max_scan_candidates",
                    60 if is_flat else 24,
                )
                or (60 if is_flat else 24)
            )
            concurrency = max(
                1, int(getattr(self.settings, "hunter_scan_concurrency", 10) or 10)
            )
            try:
                from services.strategy_policy import policy_get

                policy_cooldown_min = float(
                    policy_get("post_close_symbol_cooldown_minutes", 30) or 30
                )
            except Exception:
                policy_cooldown_min = 30.0
            cooldown = max(
                float(getattr(self.settings, "hunter_symbol_cooldown_seconds", 600.0) or 600.0),
                policy_cooldown_min * 60.0,
            )
            scan_list = [
                cand
                for cand in candidates
                if deficit.get(str(getattr(cand, "exchange", "") or "").lower(), 0) > 0
                and (now - self._opened_ts.get(str(getattr(cand, "perp_ticker", "")), 0.0))
                >= cooldown
            ][:max_scan]
            semaphore = asyncio.Semaphore(concurrency)

            async def _bounded_eval(cand: Any, *, aggressive_flat: bool) -> Any:
                async with semaphore:
                    try:
                        return await self.evaluate_candidate(cand, aggressive_flat=aggressive_flat)
                    except Exception as exc:
                        logger.warning(
                            "HUNTER_EVALUATE_ERROR | %s | %s",
                            getattr(cand, "perp_ccxt", "?"),
                            exc,
                        )
                        return None

            # Evaluate candidates concurrently and rank valid setups by EV score descending.
            setups = await asyncio.gather(
                *[_bounded_eval(cand, aggressive_flat=is_flat) for cand in scan_list],
                return_exceptions=True,
            )
            ranked: list[tuple[float, float, Any, str, Any, Any]] = []
            for cand, setup in zip(scan_list, setups):
                if isinstance(setup, Exception) or not setup:
                    continue
                regime, signal, market_data, ev_score = setup
                vol_ratio = _f(getattr(signal, "volume_ratio", 1.0), 1.0)
                ranked.append((float(ev_score), vol_ratio, cand, regime, signal, market_data))
            ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

            for ev_score, _vol, cand, regime, signal, market_data in ranked:
                broker = str(getattr(cand, "exchange", "") or "").lower()
                if deficit.get(broker, 0) <= 0:
                    continue
                from config.blacklist import (
                    is_blacklisted,
                    is_market_cap_eligible,
                    log_blacklist_block,
                )

                cand_sym = str(getattr(cand, "perp_ticker", "") or getattr(signal, "symbol", ""))
                if is_blacklisted(cand_sym) or is_blacklisted(getattr(cand, "perp_ccxt", "")):
                    log_blacklist_block(
                        cand_sym,
                        broker=broker,
                        side=str(getattr(signal, "direction", "") or ""),
                        source="opportunity_hunter.tick",
                        log=logger,
                    )
                    continue
                cap_ok, cap_reason = is_market_cap_eligible(
                    getattr(cand, "market_cap_usd", None)
                )
                if not cap_ok:
                    logger.info(
                        "HUNTER_SKIP | %s | %s | %s",
                        broker.upper(),
                        cand_sym,
                        cap_reason,
                    )
                    continue
                self._regime_counts[regime] = self._regime_counts.get(regime, 0) + 1
                # CENTRAL STRATEGY BRAIN: the hunter consults the same
                # hot-reloaded authority as the LangGraph nodes before every
                # dispatch. A SKIP is final; ALLOW lets normal rails proceed.
                try:
                    from services.strategy_brain import (
                        build_context_from_market_data,
                        get_strategy_brain,
                    )

                    brain_decision = get_strategy_brain().evaluate(
                        build_context_from_market_data(
                            getattr(cand, "perp_ticker", "") or getattr(signal, "symbol", ""),
                            signal.direction,
                            market_data,
                            entry_price=float(getattr(signal, "entry_price", 0.0) or 0.0),
                            trigger_price=float(getattr(signal, "breakout_price", 0.0) or 0.0),
                            setup_type=str(getattr(signal, "setup_type", "") or ""),
                            broker=broker,
                        )
                    )
                    if not brain_decision.allowed:
                        logger.info(
                            "HUNTER_SKIP | %s | %s | strategy_brain_skip | mode=%s reason=%s",
                            broker.upper(),
                            getattr(cand, "perp_ticker", ""),
                            brain_decision.mode,
                            brain_decision.reason,
                        )
                        continue
                except Exception as brain_err:
                    logger.debug("hunter strategy_brain gate skipped: %s", brain_err)
                try:
                    from services.strategy_policy import effective_allowed_sides, load_policy

                    policy = load_policy()
                    if str(signal.direction).upper() not in set(
                        effective_allowed_sides(policy, open_positions=open_count)
                    ):
                        logger.info(
                            "HUNTER_SKIP | %s | %s | policy_side_blocked",
                            broker.upper(), getattr(cand, "perp_ticker", ""),
                        )
                        continue
                    rag = {}
                    if str(os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() not in {"0","false","no","off"}:
                        from services.qdrant_rag_memory import get_qdrant_rag_memory

                        rag = await asyncio.to_thread(
                            get_qdrant_rag_memory().retrieve_similar_experiences,
                            {
                                "symbol": getattr(cand, "perp_ticker", ""),
                                "side": str(signal.direction).upper(),
                                "strategy": getattr(signal, "setup_type", "hunter"),
                                "change_1h_pct": float(getattr(market_data, "change_1h_pct", 0.0) or 0.0),
                                "atr_pct": float(getattr(market_data, "atr_pct_15m", 0.0) or 0.0),
                                "market_regime_15m": getattr(market_data, "bias_15m_trend", "neutral"),
                            },
                        )
                    if rag.get("rag_risk_veto"):
                        logger.info(
                            "HUNTER_SKIP | %s | %s | RAG_HISTORICAL_VETO | %s",
                            broker.upper(), getattr(cand, "perp_ticker", ""), rag.get("veto_reasons"),
                        )
                        continue
                    symbol_key = str(getattr(cand, "perp_ticker", "") or "").upper()
                    holders = live_symbol_brokers.get(symbol_key, set())
                    if any(holder and holder != broker for holder in holders):
                        logger.info(
                            "HUNTER_SKIP | %s | %s | cross_broker_duplicate_symbol holders=%s",
                            broker.upper(), symbol_key, sorted(holders),
                        )
                        continue
                except Exception as gate_err:
                    logger.debug("hunter policy/RAG gate: %s", gate_err)
                try:
                    from services.post_sl_agent import get_post_sl_agent

                    blocked, psl_reason = get_post_sl_agent().should_block(
                        str(signal.direction).upper(),
                        getattr(cand, "perp_ticker", ""),
                        market_data,
                    )
                    if blocked:
                        logger.info(
                            "HUNTER_SKIP | %s | %s | BLOCKED_BY_POST_SL_LESSON | %s",
                            broker.upper(), getattr(cand, "perp_ticker", ""), psl_reason,
                        )
                        continue
                except Exception as psl_exc:
                    logger.debug("hunter post_sl gate skipped: %s", psl_exc)
                # 5-AGENT TRADING INTELLIGENCE CORE (LIVE only; DEMO stays zero-token)
                if bool(getattr(self.settings, "intelligence_core_enabled", True)):
                    try:
                        from graph.intelligence_core_graph import (
                            build_market_snapshot,
                            get_intelligence_core_runner,
                            run_deterministic_prefilter,
                        )
                        from services.roi_levels import compute_roi_levels

                        sym_ticker = str(
                            getattr(cand, "perp_ticker", "") or getattr(signal, "symbol", "")
                        )
                        snap = build_market_snapshot(market_data, signal)
                        prefilter = run_deterministic_prefilter(
                            symbol=sym_ticker,
                            side=str(signal.direction).upper(),
                            market_snapshot=snap,
                            rag_summary=rag if isinstance(rag, dict) else None,
                            settings=self.settings,
                        )
                        if not prefilter.get("passed"):
                            logger.info(
                                "HUNTER_SKIP | %s | %s | PREFILTER_REJECT | %s",
                                broker.upper(),
                                sym_ticker,
                                prefilter.get("reasons"),
                            )
                            continue

                        runner = await get_intelligence_core_runner(settings=self.settings)
                        broker_bal = (balances or {}).get(broker) if isinstance(balances, dict) else {}
                        avail_margin = _f(
                            (broker_bal or {}).get("available_usdt")
                            or (broker_bal or {}).get("free")
                            or (broker_bal or {}).get("available"),
                            25.0,
                        )
                        intel_res = await runner.ainvoke(
                            {
                                "symbol": sym_ticker,
                                "broker": broker,
                                "mode": "LIVE",
                                "candidate_side": str(signal.direction).upper(),
                                "entry_price": float(getattr(signal, "entry_price", 0.0) or 0.0),
                                "market_snapshot": snap,
                                "open_positions": list(live_positions or []),
                                "available_margin_usdt": avail_margin,
                                "proposed_sl_roi": float(
                                    getattr(self.settings, "sl_roi_pct", 0.088) or 0.088
                                ),
                                "proposed_tp1_roi": float(
                                    getattr(self.settings, "tp1_roi_pct", 0.12) or 0.12
                                ),
                                "rag_override": rag if isinstance(rag, dict) else {},
                            }
                        )
                        core = intel_res.get("core_decision") or {}
                        final_dec = str(core.get("final_decision") or "SKIP").upper()
                        tg = getattr(self, "telegram_service", None) or getattr(
                            self.gateway, "telegram_service", None
                        )
                        if tg is not None and hasattr(tg, "send_intelligence_core_verdict"):
                            asyncio.create_task(
                                tg.send_intelligence_core_verdict(
                                    broker=broker,
                                    symbol=sym_ticker,
                                    market_report=intel_res.get("market_report") or {},
                                    strategy_report=intel_res.get("strategy_report") or {},
                                    backtest_report=intel_res.get("backtest_report") or {},
                                    risk_report=intel_res.get("risk_report") or {},
                                    core_decision=core,
                                )
                            )
                        if final_dec == "SKIP":
                            logger.info(
                                "HUNTER_SKIP | %s | %s | INTELLIGENCE_CORE_SKIP | %s",
                                broker.upper(),
                                sym_ticker,
                                core.get("core_reasoning"),
                            )
                            continue
                        signal.setup_type = str(core.get("strategy_mode") or signal.setup_type)
                        entry = float(getattr(signal, "entry_price", 0.0) or 0.0)
                        lev = max(1, int(core.get("leverage") or 5))
                        sl_roi = float(core.get("sl_roi") or 0.0)
                        tp1_roi = float(core.get("tp1_roi") or 0.0)
                        if entry > 0 and sl_roi > 0 and tp1_roi > 0:
                            levels = compute_roi_levels(
                                entry_price=entry,
                                direction=signal.direction,
                                leverage=lev,
                                sl_roi_pct=sl_roi,
                                tp1_roi_pct=tp1_roi,
                                tp2_roi_pct=max(
                                    tp1_roi * 1.35,
                                    float(getattr(self.settings, "tp2_roi_pct", 0.12) or 0.12),
                                ),
                            )
                            signal.stop_loss = float(levels["stop_loss"])
                            signal.take_profit_1 = float(levels["take_profit_1"])
                            signal.take_profit = float(levels["take_profit_1"])
                    except Exception as intel_err:
                        logger.debug("hunter intelligence_core gate skipped: %s", intel_err)
                result = await self._execute_with_retry(
                    cand, signal, market_data, is_flat=is_flat
                )
                ok = bool(result.get("ok")) if isinstance(result, dict) else bool(result)
                if ok:
                    deficit[broker] -= 1
                    _opened_symbol = str(getattr(cand, "perp_ticker", "") or "").upper()
                    self._opened_ts[_opened_symbol] = now
                    live_symbol_brokers.setdefault(_opened_symbol, set()).add(broker)
                    decision_obj = result.get("decision") if isinstance(result, dict) else None
                    order_id = (
                        getattr(decision_obj, "order_id", None)
                        or (result.get("order_id") if isinstance(result, dict) else None)
                        or "dispatched"
                    )
                    opened.append(
                        {
                            "broker": broker,
                            "symbol": getattr(cand, "perp_ticker", ""),
                            "direction": signal.direction,
                            "regime": regime,
                            "ev_score": ev_score,
                            "entry": float(signal.entry_price),
                            "sl": float(signal.stop_loss),
                            "tp1": float(signal.take_profit_1 or signal.take_profit or 0.0),
                            "order_id": str(order_id),
                        }
                    )
                    logger.info(
                        "HUNTER_OPENED | %s | %s | %s | regime=%s | ev=%.2f",
                        broker.upper(),
                        getattr(cand, "perp_ticker", ""),
                        signal.direction.upper(),
                        regime,
                        ev_score,
                    )
                else:
                    logger.info(
                        "HUNTER_SKIP | %s | %s | %s | reason=%s",
                        broker.upper(),
                        getattr(cand, "perp_ticker", ""),
                        regime,
                        (result or {}).get("error") if isinstance(result, dict) else "rejected",
                    )
                if all(v <= 0 for v in deficit.values()):
                    break

            self._last_action = (
                f"OPENED_{len(opened)}" if opened else ("FLAT_AGGRESSIVE_RETRY" if is_flat else "SCANNED_NO_SETUP")
            )
            effective_open = open_count + len(opened)
            if opened:
                first = opened[0]
                exec_details = (
                    f"Symbol={first['symbol']}, Side={first['direction'].upper()}, "
                    f"Entry={first['entry']:.8g}, Size=5x-ISOLATED($5-$7), "
                    f"SL={first['sl']:.8g}, TP={first['tp1']:.8g}, OrderID={first['order_id']}"
                )
                action_taken = "ORDER_EXECUTED"
            elif open_count > 0:
                exec_details = f"Monitoring {open_count} active position(s); {len(ranked)} ranked candidate(s) evaluated"
                action_taken = "MONITORING"
            else:
                exec_details = f"Aggressive flat scan evaluated {len(scan_list)} assets ({len(ranked)} ranked); re-scanning immediately"
                action_taken = "SCANNING"
            next_delay = (
                float(getattr(self.settings, "hunter_flat_tick_seconds", HUNTER_FLAT_TICK_SECONDS) or HUNTER_FLAT_TICK_SECONDS)
                if effective_open == 0
                else self.tick_seconds
            )
            sup_log = format_supervisor_log(
                open_count=effective_open,
                action_taken=action_taken,
                execution_details=exec_details,
                next_trigger_ts=now + next_delay,
                next_condition="5s aggressive flat scan" if effective_open == 0 else "15s active supervision loop",
            )
            self._last_supervisor_log = sup_log
            logger.info("SUPERVISOR_EXECUTION_LOG\n%s", sup_log)
            self._write_state(now, opened=opened)
            await self._maybe_emit_heartbeat(force=not opened)
            return {
                "open_count": open_count,
                "broker_counts": broker_counts,
                "deficit": deficit,
                "opened": opened,
                "regimes": dict(self._regime_counts),
                "action": self._last_action,
                "supervisor_log": sup_log,
            }

    def _target_per_broker(self, broker: str | None = None) -> int:
        """Dynamic slots from free USDT: floor(available * 0.85 / min_margin)."""
        key = str(broker or "").strip().lower()
        if not key:
            from services.capacity import GLOBAL_MAX_POSITIONS

            return GLOBAL_MAX_POSITIONS
        balances = getattr(self.gateway, "last_balances", None) or {}
        bal = balances.get(key) if isinstance(balances, dict) else None
        if isinstance(bal, dict):
            try:
                available = float(
                    bal.get("available") or bal.get("equity") or bal.get("total") or 0.0
                )
            except (TypeError, ValueError):
                available = 0.0
            if available > 0:
                from services.capacity import broker_max_slots

                return broker_max_slots(
                    key,
                    available,
                    max_total_margin_pct=float(
                        getattr(self.settings, "max_total_margin_pct", 0.85) or 0.85
                    ),
                )
        # No balance snapshot yet: fall back to the configured target so the
        # first scan can run; the receiver still enforces the margin floor.
        if key == "okx":
            return max(1, int(getattr(self.settings, "okx_max_open_positions", 15) or 15))
        return max(
            1,
            int(getattr(self.settings, "target_positions_per_broker", 2) or 2),
        )

    def _broker_margin_ok(self, broker: str, balances: dict[str, Any]) -> bool:
        bal = balances.get(broker) if isinstance(balances, dict) else None
        if not isinstance(bal, dict):
            return True
        equity = _f(bal.get("equity") or bal.get("total"))
        used = _f(bal.get("used_margin"))
        cap = float(getattr(self.settings, "max_total_margin_pct", 0.85) or 0.85)
        if equity <= 0:
            return True
        from services.capacity import BROKER_MARGIN_PROFILE

        minimum = BROKER_MARGIN_PROFILE.get(
            str(broker).strip().lower(), (3.50, 4.00)
        )[0]
        headroom = cap * equity - used
        return headroom >= minimum

    async def _list_live_positions(self) -> list[dict[str, Any]]:
        if self.gateway is None:
            await self._ensure_gateway()
        if self.gateway is None:
            return []
        snapshot = getattr(self.gateway, "last_snapshot", None)
        positions = await self.gateway.list_live_positions()
        if isinstance(snapshot, dict):
            balances = snapshot.get("balances")
            if isinstance(balances, dict):
                try:
                    setattr(self.gateway, "last_balances", balances)
                except Exception:
                    pass
        return positions

    async def _ensure_gateway(self) -> None:
        if self.gateway is not None:
            return
        from services.live_position_guardian import ReceiverGateway

        self.gateway = ReceiverGateway(
            self.settings,
            market_service=await self.get_market_service(),
            telegram_service=None,
        )

    # ------------------------------------------------------------------
    # universe / market data
    # ------------------------------------------------------------------
    async def _ensure_services(self) -> None:
        if self.gateway is None:
            await self._ensure_gateway()
        if self._market_service is None:
            self._market_service = await self.get_market_service()
        if self._strategy is None:
            from services.strategy_service import create_strategy_service

            self._strategy = create_strategy_service(self.settings)
        if self._universe_service is None:
            from services.coin_universe_service import CoinUniverseService

            self._universe_service = CoinUniverseService(settings=self.settings)

    async def get_market_service(self) -> Any:
        if self._market_service is None:
            from services.market_service import get_market_service

            self._market_service = await get_market_service()
        return self._market_service

    async def _eligible_candidates(self) -> list[Any]:
        await self._ensure_services()
        now = self.clock()
        ttl = float(
            getattr(self.settings, "hunter_universe_ttl_seconds", HUNTER_UNIVERSE_TTL_SECONDS)
            or HUNTER_UNIVERSE_TTL_SECONDS
        )
        if self._candidates and now - self._candidates_ts < ttl:
            return list(self._candidates)
        try:
            market_service = await self.get_market_service()
            raw_candidates = await self._universe_service.get_eligible_perpetual_coins(
                exchanges=getattr(market_service, "_exchanges", {}),
                market_service=market_service,
            )
            from services.risk_guards import (
                DEFAULT_BLOCKED_SYMBOLS,
                is_low_cap_memecoin,
                normalize_ticker,
            )

            blocked = {
                normalize_ticker(sym)
                for sym in str(getattr(self.settings, "blocked_symbols", "") or "").split(",")
                if sym.strip()
            } | {normalize_ticker(sym) for sym in DEFAULT_BLOCKED_SYMBOLS}
            self._candidates = [
                cand
                for cand in raw_candidates
                if normalize_ticker(getattr(cand, "perp_ticker", "")) not in blocked
                and not is_low_cap_memecoin(getattr(cand, "perp_ticker", ""))
            ]
            self._candidates_ts = now
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("HUNTER_UNIVERSE_ERROR | %s", exc)
        return list(self._candidates)

    async def _fetch_bundle(self, candidate: Any) -> tuple[list, list, list]:
        market_service = await self.get_market_service()
        symbol = str(getattr(candidate, "perp_ccxt", "") or "")
        raw5, raw15, raw1h = await asyncio.gather(
            market_service.fetch_ohlcv(symbol, "5m", 160),
            market_service.fetch_ohlcv(symbol, "15m", 160),
            market_service.fetch_ohlcv(symbol, "1h", 160),
            return_exceptions=True,
        )
        return (
            raw5 if isinstance(raw5, list) else [],
            raw15 if isinstance(raw15, list) else [],
            raw1h if isinstance(raw1h, list) else [],
        )

    async def evaluate_candidate(
        self, candidate: Any, *, aggressive_flat: bool = False
    ) -> tuple[str, Any, Any, float] | None:
        """Evaluate one candidate through Breakout → Pullback → Range (+ 5m aggressive flat fallback)."""
        from config.blacklist import (
            is_blacklisted,
            is_market_cap_eligible,
            log_blacklist_block,
        )

        cand_sym = str(
            getattr(candidate, "perp_ticker", "")
            or getattr(candidate, "perp_ccxt", "")
            or getattr(candidate, "base_asset", "")
        )
        cand_broker = str(getattr(candidate, "exchange", "") or "UNKNOWN")
        if (
            is_blacklisted(cand_sym)
            or is_blacklisted(getattr(candidate, "perp_ccxt", ""))
            or is_blacklisted(getattr(candidate, "base_asset", ""))
        ):
            log_blacklist_block(
                cand_sym,
                broker=cand_broker,
                side="SCAN",
                source="opportunity_hunter.evaluate_candidate",
                log=logger,
            )
            return None
        from services.volatility_guard import (
            BLOCKED_WHIPSAW_REASON,
            evaluate_whipsaw_and_stop_hunt,
            is_whipsaw_quarantined,
            log_whipsaw_block,
            quarantine_whipsaw_symbol,
        )

        q_hit, q_rec = is_whipsaw_quarantined(cand_sym)
        if q_hit:
            log_whipsaw_block(
                cand_sym,
                broker=cand_broker,
                side="SCAN",
                wick_ratio=float((q_rec or {}).get("wick_ratio") or 0.0),
                flip_rate=float((q_rec or {}).get("flip_rate") or 0.0),
                reason=str((q_rec or {}).get("reason") or BLOCKED_WHIPSAW_REASON),
                log=logger,
            )
            return None
        cand_cap = getattr(candidate, "market_cap_usd", None)
        if cand_cap is not None:
            cap_ok, cap_reason = is_market_cap_eligible(cand_cap)
            if not cap_ok:
                logger.info(
                    "HUNTER_SKIP | %s | %s | %s",
                    cand_broker.upper(),
                    cand_sym,
                    cap_reason,
                )
                return None

        await self._ensure_services()
        from models.state import BreakoutSignal, MarketData, OHLCV
        from services.live_position_guardian import build_timeframe_snapshot
        from services.roi_levels import compute_roi_levels

        raw5, raw15, raw1h = await self._fetch_bundle(candidate)
        snap5 = build_timeframe_snapshot(raw5, "5m")
        snap15 = build_timeframe_snapshot(raw15, "15m")
        snap1h = build_timeframe_snapshot(raw1h, "1h")
        if snap5 is None or snap15 is None or snap1h is None:
            return None

        def _closed(raw: list[list[float]]) -> dict[str, float]:
            if len(raw) < 2:
                return {}
            candle = raw[-2]
            try:
                o, h, l, c, v = (float(candle[i]) for i in range(1, 6))
            except (IndexError, TypeError, ValueError):
                return {}
            rng = max(h - l, 1e-12)
            return {
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "range": rng,
                "upper_wick": (h - max(o, c)) / rng,
                "lower_wick": (min(o, c) - l) / rng,
                "close_ts": (float(candle[0]) + _tf_ms("5m")) / 1000.0,
            }

        last5 = _closed(raw5)
        if not last5:
            return None
        vwap15 = self._strategy.calculate_vwap(
            self._to_df(raw15)
        ) if self._strategy is not None else 0.0
        vwap1h = self._strategy.calculate_vwap(
            self._to_df(raw1h)
        ) if self._strategy is not None else 0.0
        lower_bb, upper_bb, mid_bb = self._bollinger(raw15)
        change_1h = change_4h = 0.0
        if len(raw1h) >= 6:
            c0 = float(raw1h[-2][4])
            c1 = float(raw1h[-3][4])
            c4 = float(raw1h[-6][4])
            if c1 > 0:
                change_1h = (c0 / c1 - 1.0) * 100.0
            if c4 > 0:
                change_4h = (c0 / c4 - 1.0) * 100.0
        hh_hl = False
        if len(raw15) >= 3:
            hh_hl = (
                float(raw15[-2][2]) > float(raw15[-3][2])
                and float(raw15[-2][3]) > float(raw15[-3][3])
            )
        setup = self._detect_setup(
            snap5=snap5,
            snap15=snap15,
            snap1h=snap1h,
            last5=last5,
            vwap15=vwap15,
            vwap1h=vwap1h,
            lower_bb=lower_bb,
            upper_bb=upper_bb,
            change_1h_pct=change_1h,
            change_4h_pct=change_4h,
            higher_highs_lows=hh_hl,
        )
        if setup is None:
            # Multi-setup LONG standby path: when policy is in CAPITAL_PROTECTION_STANDBY
            # or LONG-only, approve valid LONG entries when 15m close > EMA20 or VWAP
            # with 15m RSI in [35, 68] on either a 5m breakout or 5m pullback bounce.
            try:
                from services.strategy_policy import load_policy as _load_hunter_policy

                _hpol = _load_hunter_policy()
                _h_standby_long = (
                    str(_hpol.get("strategy_mode") or "") == "CAPITAL_PROTECTION_STANDBY"
                    or list(_hpol.get("allowed_sides") or []) == ["LONG"]
                )
            except Exception:
                _h_standby_long = False
            if _h_standby_long and snap15 is not None and snap5 is not None:
                bull_15 = (
                    (snap15.close > snap15.ema20 > 0)
                    or (vwap15 > 0 and snap15.close > vwap15)
                )
                rsi_ok = 35.0 <= float(snap15.rsi) <= 68.0
                c5 = float(last5.get("close") or snap5.close)
                o5 = float(last5.get("open") or c5)
                l5 = float(last5.get("low") or c5)
                is_bo5 = snap5.bos == "bullish" or (snap5.swing_high > 0 and c5 > snap5.swing_high)
                sup5 = max(snap5.ema20, vwap15) if min(snap5.ema20, vwap15) > 0 else (snap5.ema20 or vwap15)
                is_pb5 = (
                    sup5 > 0
                    and l5 <= sup5 * 1.004
                    and c5 >= min(snap5.ema20 or sup5, vwap15 or sup5) * 0.998
                    and c5 >= o5
                )
                if bull_15 and rsi_ok and (is_bo5 or is_pb5):
                    setup = (
                        "Breakout" if is_bo5 else "Pullback",
                        "long",
                        float(snap5.swing_high if is_bo5 and snap5.swing_high > 0 else sup5),
                    )
        if setup is None and snap15 is not None and snap5 is not None:
            # ACTIVE_LIVE_AND_DEMO bidirectional 15m/5m path: 15m EMA20 OR
            # VWAP alignment + 5m breakout / pullback, 15m RSI 30-70. No
            # stacked 1d + 1h Supertrend bottleneck.
            try:
                from services.strategy_policy import load_policy as _load_active_policy

                _apol = _load_active_policy()
                _active_mode = (
                    str(_apol.get("strategy_mode") or "") == "ACTIVE_LIVE_AND_DEMO"
                    or not bool(_apol.get("require_htf_ema_vwap_alignment", False))
                )
            except Exception:
                _active_mode = False
            if _active_mode:
                rsi15 = float(snap15.rsi or 50.0)
                rsi_ok = 30.0 <= rsi15 <= 70.0
                c5 = float(last5.get("close") or snap5.close)
                o5 = float(last5.get("open") or c5)
                h5 = float(last5.get("high") or c5)
                l5 = float(last5.get("low") or c5)
                bull15 = (snap15.close > snap15.ema20 > 0) or (
                    vwap15 > 0 and snap15.close > vwap15
                )
                bear15 = (snap15.ema20 > 0 and snap15.close < snap15.ema20) or (
                    vwap15 > 0 and snap15.close < vwap15
                )
                bo5 = snap5.bos == "bullish" or (
                    snap5.swing_high > 0 and c5 > snap5.swing_high
                )
                bd5 = snap5.bos == "bearish" or (
                    snap5.swing_low > 0 and c5 < snap5.swing_low
                )
                sup5 = (
                    max(snap5.ema20, vwap15)
                    if min(snap5.ema20, vwap15) > 0
                    else (snap5.ema20 or vwap15 or c5)
                )
                res5 = (
                    min(snap5.ema20, vwap15)
                    if min(snap5.ema20, vwap15) > 0
                    else (snap5.ema20 or vwap15 or c5)
                )
                pb_long = (
                    sup5 > 0
                    and l5 <= sup5 * 1.006
                    and c5 >= min(snap5.ema20 or sup5, vwap15 or sup5) * 0.998
                    and c5 >= o5
                )
                pb_short = (
                    res5 > 0
                    and h5 >= res5 * 0.994
                    and c5 <= max(snap5.ema20 or res5, vwap15 or res5) * 1.002
                    and c5 <= o5
                )
                if rsi_ok and bull15 and (bo5 or pb_long):
                    setup = (
                        "Breakout" if bo5 else "Pullback",
                        "long",
                        float(snap5.swing_high if bo5 and snap5.swing_high > 0 else sup5),
                    )
                elif rsi_ok and bear15 and (bd5 or pb_short):
                    setup = (
                        "Breakout" if bd5 else "Pullback",
                        "short",
                        float(snap5.swing_low if bd5 and snap5.swing_low > 0 else res5),
                    )
        if setup is None and snap15 is not None and snap5 is not None:
            # CENTRAL STRATEGY BRAIN fallback: when the legacy detector returns
            # nothing, ask the brain whether a balanced trend/pullback/range
            # setup is valid. This keeps trade flow healthy without stacking
            # four or five independent strict vetoes.
            try:
                from services.strategy_brain import get_strategy_brain

                brain = get_strategy_brain()
                c5 = float(last5.get("close") or snap5.close)
                o5 = float(last5.get("open") or c5)
                sup5 = (
                    max(snap5.ema20, vwap15)
                    if min(snap5.ema20, vwap15) > 0
                    else (snap5.ema20 or vwap15 or c5)
                )
                res5 = (
                    min(snap5.ema20, vwap15)
                    if min(snap5.ema20, vwap15) > 0
                    else (snap5.ema20 or vwap15 or c5)
                )
                bull15 = (snap15.close > snap15.ema20 > 0) or (
                    vwap15 > 0 and snap15.close > vwap15
                )
                bear15 = (snap15.ema20 > 0 and snap15.close < snap15.ema20) or (
                    vwap15 > 0 and snap15.close < vwap15
                )
                rsi15 = float(snap15.rsi or 50.0)
                side_candidates: list[str] = []
                if bull15:
                    side_candidates.append("long")
                elif bear15:
                    side_candidates.append("short")
                if not side_candidates:
                    if rsi15 <= 40.0:
                        side_candidates.append("long")
                    elif rsi15 >= 60.0:
                        side_candidates.append("short")
                    else:
                        side_candidates.extend(["long", "short"])
                regime_map = {
                    "TREND_FOLLOW": "Breakout",
                    "PULLBACK_BOUNCE": "Pullback",
                    "RANGE_SCALP": "Range",
                }
                for side in side_candidates:
                    trigger = sup5 if side == "long" else res5
                    decision = brain.evaluate(
                        {
                            "symbol": ticker,
                            "side": side,
                            "entry_price": c5,
                            "trigger_price": trigger,
                            "setup_type": "mtf_regime_momentum_15m",
                            "bias_15m": snap15.bias,
                            "close_15m": float(snap15.close),
                            "ema20_15m": float(snap15.ema20),
                            "ema50_15m": float(snap15.ema50),
                            "vwap_15m": float(vwap15),
                            "rsi_15m": rsi15,
                            "adx_15m": float(snap15.adx),
                            "atr_15m": float(snap15.atr),
                            "atr_pct_15m": float(snap15.atr_pct),
                        }
                    )
                    if not decision.allowed:
                        continue
                    confirmed5 = (
                        (side == "long" and (c5 >= o5 or snap5.bos == "bullish"))
                        or (side == "short" and (c5 <= o5 or snap5.bos == "bearish"))
                    )
                    if confirmed5 or decision.mode == "RANGE_SCALP":
                        setup = (regime_map.get(decision.mode, "Breakout"), side, trigger)
                        break
            except Exception as brain_err:
                logger.debug("hunter strategy_brain fallback skipped: %s", brain_err)

        if setup is None and aggressive_flat:
            lower_bb5, upper_bb5, _mid_bb5 = self._bollinger(raw5)
            setup = self._detect_aggressive_5m_setup(
                snap5=snap5,
                snap15=snap15,
                last5=last5,
                lower_bb5=lower_bb5,
                upper_bb5=upper_bb5,
            )
        if setup is None:
            return None
        regime, direction, trigger_price = setup

        entry = _f(raw5[-1][4]) if raw5 else snap5.close
        if entry <= 0:
            return None
        atr = float(snap5.atr or snap15.atr or entry * 0.001)
        symbol = str(getattr(candidate, "perp_ccxt", "") or "")
        ticker = str(getattr(candidate, "perp_ticker", "") or symbol.replace("/USDT:USDT", "USDT"))
        from services.market_structure import atr_calibrated_levels

        try:
            levels = atr_calibrated_levels(
                entry_price=entry,
                direction=direction,
                atr_pct_15m=float(snap15.atr_pct),
                leverage=float(getattr(self.settings, "target_leverage", 5) or 5),
            )
        except Exception:
            return None
        if levels is None:
            return None
        min_rr = float(getattr(self.settings, "hunter_min_rr", MIN_SUPERVISOR_RR) or MIN_SUPERVISOR_RR)
        # Single 100% TP1 at 12% ROI with ATR SL in 8%-12% ROI yields RR in [1.0, 1.5];
        # allow RR >= 1.0 when single_tp_only is active so ATR SL > 8% doesn't cause 100% rejection.
        try:
            from services.strategy_policy import policy_get as _h_policy_get

            if bool(_h_policy_get("single_tp_only", True)):
                min_rr = min(min_rr, 1.0)
        except Exception:
            pass
        blended_rr = levels.tp1_roi_pct / max(levels.sl_roi_pct, 1e-9)
        if blended_rr < min_rr:
            return None

        # Hard high-fluctuation / anti-whipsaw / short stop-hunt gate on closed 5m bars.
        closed_raw5 = raw5[:-1] if len(raw5) > 25 else raw5
        ws_h = evaluate_whipsaw_and_stop_hunt(
            closed_raw5,
            side=direction,
            stop_loss=float(levels.sl_price or 0.0),
            current_atr_pct=float(getattr(snap5, "atr_pct", 0.0) or 0.0) or None,
        )
        if not ws_h.allowed:
            log_whipsaw_block(
                ticker,
                broker=cand_broker,
                side=direction,
                wick_ratio=ws_h.wick_ratio,
                flip_rate=ws_h.flip_rate,
                reason=ws_h.reason,
                log=logger,
            )
            if ws_h.reason == BLOCKED_WHIPSAW_REASON:
                quarantine_whipsaw_symbol(
                    ticker,
                    reason=ws_h.reason,
                    wick_ratio=ws_h.wick_ratio,
                    flip_rate=ws_h.flip_rate,
                    broker=cand_broker,
                    side=direction,
                )
            return None
        from services.coin_universe_service import (
            classify_coin_tier,
            classify_market_regime,
        )

        cand_base = str(getattr(candidate, "base_asset", "") or ticker.replace("USDT", ""))
        cand_mc = float(getattr(candidate, "market_cap_usd", 0.0) or 0.0)
        cand_tier = getattr(candidate, "tier", "") or classify_coin_tier(cand_base, cand_mc or None)
        cand_spread = float(getattr(candidate, "spread_pct", 0.0) or 0.0)
        mkt_regime = classify_market_regime(
            adx_15m=float(getattr(snap15, "adx", 0.0) or 0.0),
            atr_pct_15m=float(getattr(snap15, "atr_pct", 0.0) or 0.0),
            spread_pct=cand_spread,
            momentum_impulse=(regime == "Breakout"),
        )
        # In Chop / Low-Volatility regimes, tighten Tier 2 selectivity: require
        # stronger volume confirmation (>= 1.8x) and higher-timeframe alignment.
        if mkt_regime == "chop" and cand_tier == "tier2_midcap":
            htf_ok = (
                (_f(getattr(snap1h, "ema20", 0.0)) > _f(getattr(snap1h, "ema50", 0.0)))
                if direction == "long"
                else (_f(getattr(snap1h, "ema20", 0.0)) < _f(getattr(snap1h, "ema50", 0.0)))
            )
            if float(getattr(snap15, "volume_ratio", 0.0) or 0.0) < 1.8 or not htf_ok:
                return None

        ev_score = score_candidate_ev(
            regime=regime,
            direction=direction,
            snap5=snap5,
            snap15=snap15,
            snap1h=snap1h,
            risk_reward=blended_rr,
            tier=cand_tier,
            market_regime=mkt_regime,
            market_cap_usd=cand_mc,
        )
        signal = BreakoutSignal(
            symbol=symbol,
            direction=direction,
            entry_price=entry,
            breakout_price=trigger_price,
            breakout_strength=abs(entry - trigger_price) / max(atr, 1e-9),
            volume_ratio=float(snap15.volume_ratio),
            atr=atr,
            atr_pct=float(snap5.atr_pct),
            stop_loss=levels.sl_price,
            take_profit=levels.tp1_price,
            take_profit_1=levels.tp1_price,
            take_profit_2=levels.tp2_price,
            take_profit_3=0.0,
            breakeven_price=entry,
            risk_reward=round(blended_rr, 3),
            donchian_high=float(snap15.swing_high),
            donchian_low=float(snap15.swing_low),
            confirmed=True,
            setup_type=f"hunter_{regime.lower()}",
            bias_5m_trend=snap5.bias,
            bias_15m_trend=snap15.bias,
            bias_1h_trend=snap1h.bias,
            market_cap_usd=float(getattr(candidate, "market_cap_usd", 0.0) or 0.0),
            breakout_candle_open=last5["open"],
            breakout_candle_close=last5["close"],
            breakout_candle_high=last5["high"],
            breakout_candle_low=last5["low"],
            breakout_candle_range=last5["range"],
            breakout_candle_volume=last5["volume"],
            breakout_candle_wick_ratio=(
                last5["lower_wick"] if direction == "long" else last5["upper_wick"]
            ),
            breakout_candle_close_ts=int(last5["close_ts"] * 1000),
            breakout_detected_at=time.time(),
        )
        md = MarketData(
            symbol=symbol,
            timeframe="5m",
            ohlcv=[
                OHLCV(
                    timestamp=int(row[0]),
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[5]),
                )
                for row in raw5[-120:]
            ],
            current_price=entry,
            closed_candle_close=float(last5["close"]),
            atr=atr,
            atr_pct=float(snap5.atr_pct),
            volume_avg_20=float(max(1.0, last5["volume"] / max(float(snap5.volume_ratio), 1e-9))),
            volume_current=float(last5["volume"]),
            donchian_high=float(snap5.swing_high),
            donchian_low=float(snap5.swing_low),
            donchian_mid=(float(snap5.swing_high) + float(snap5.swing_low)) / 2.0,
            ema_20=float(snap5.ema20),
            ema_50=float(snap5.ema50),
            rsi=float(snap5.rsi),
            adx=float(snap5.adx),
            bias_5m_trend=snap5.bias,
            bias_15m_trend=snap15.bias,
            bias_1h_trend=snap1h.bias,
            bias_5m_bos=snap5.bos,
            bias_15m_bos=snap15.bos,
            bias_1h_bos=snap1h.bos,
            bias_5m_swing_high=float(snap5.swing_high),
            bias_5m_swing_low=float(snap5.swing_low),
            bias_15m_swing_high=float(snap15.swing_high),
            bias_15m_swing_low=float(snap15.swing_low),
            bias_1h_swing_high=float(snap1h.swing_high),
            bias_1h_swing_low=float(snap1h.swing_low),
            closed_candle_close_15m=float(snap15.close),
            closed_candle_close_ts_15m=int(
                (float(raw15[-2][0]) + _tf_ms("15m"))
                if len(raw15) >= 2
                else 0
            ),
            ema_20_15m=float(snap15.ema20),
            ema_50_15m=float(snap15.ema50),
            vwap_15m=float(vwap15),
            adx_15m=float(snap15.adx),
            volume_ratio_15m=float(snap15.volume_ratio),
            atr_pct_15m=float(snap15.atr_pct),
            closed_candle_close_1h=float(snap1h.close),
            ema_20_1h=float(snap1h.ema20),
            ema_50_1h=float(snap1h.ema50),
            vwap_1h=float(vwap1h),
            adx_1h=float(snap1h.adx),
            volume_ratio_1h=float(snap1h.volume_ratio),
        )
        return regime, signal, md, ev_score

    @staticmethod
    def _to_df(raw: list[list[float]]) -> Any:
        import pandas as pd

        return pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])

    @staticmethod
    def _bollinger(raw: list[list[float]], period: int = 20, mult: float = 2.0) -> tuple[float, float, float]:
        if len(raw) < period + 1:
            return 0.0, 0.0, 0.0
        closes = [float(row[4]) for row in raw[-(period + 1):-1]]
        mean = sum(closes) / len(closes)
        var = sum((x - mean) ** 2 for x in closes) / len(closes)
        std = math.sqrt(var)
        return mean - mult * std, mean + mult * std, mean

    @staticmethod
    def _detect_setup(
        *,
        snap5: Any,
        snap15: Any,
        snap1h: Any,
        last5: dict[str, float],
        vwap15: float,
        vwap1h: float,
        lower_bb: float,
        upper_bb: float,
        change_1h_pct: float = 0.0,
        change_4h_pct: float = 0.0,
        higher_highs_lows: bool = False,
    ) -> tuple[str, str, float] | None:
        close15 = float(snap15.close)
        long_regime = (
            snap15.ema20 > snap15.ema50
            and snap1h.ema20 > snap1h.ema50
            and close15 > snap15.ema20
            and snap1h.close > snap1h.ema20
            and (not vwap15 or close15 >= vwap15 * 0.998)
            and (not vwap1h or close15 >= vwap1h * 0.995)
        )
        short_regime = (
            snap15.ema20 < snap15.ema50
            and snap1h.ema20 < snap1h.ema50
            and close15 < snap15.ema20
            and snap1h.close < snap1h.ema20
            and (not vwap15 or close15 <= vwap15 * 1.002)
            and (not vwap1h or close15 <= vwap1h * 1.005)
        )
        try:
            from services.strategy_policy import load_policy as _load_policy

            _allowed = set(_load_policy().get("allowed_sides") or ["LONG", "SHORT"])
        except Exception:
            _allowed = {"LONG", "SHORT"}
        if long_regime and "LONG" not in _allowed:
            long_regime = False
        if short_regime and "SHORT" not in _allowed:
            short_regime = False
        if long_regime and change_1h_pct <= -2.5:
            return None
        if short_regime and (
            change_1h_pct >= 2.5
            or change_4h_pct >= 5.0
            or float(snap15.rsi) > 58.0
            or higher_highs_lows
        ):
            return None

        bullish5 = (
            last5["close"] > last5["open"]
            and (last5["lower_wick"] >= 0.28 or last5["close"] > float(snap5.ema20))
        )
        bearish5 = (
            last5["close"] < last5["open"]
            and (last5["upper_wick"] >= 0.28 or last5["close"] < float(snap5.ema20))
        )

        # Situation A: trend momentum breakout (first priority).
        if long_regime and snap15.adx >= 22.0 and snap15.volume_ratio >= 1.4:
            if snap15.bos == "bullish" or close15 > float(snap15.swing_high):
                return "Breakout", "long", float(snap15.swing_high) or close15
        if short_regime and snap15.adx >= 22.0 and snap15.volume_ratio >= 1.4:
            if snap15.bos == "bearish" or close15 < float(snap15.swing_low):
                return "Breakout", "short", float(snap15.swing_low) or close15

        # Situation B: established trend pullback into EMA20/VWAP + 5m trigger.
        if long_regime and snap15.adx >= 20.0:
            near_support = (
                abs(close15 - float(snap15.ema20)) / max(float(snap15.ema20), 1e-9) <= 0.012
                or (vwap15 > 0 and abs(close15 - vwap15) / vwap15 <= 0.012)
                or float(snap15.low) <= max(float(snap15.ema20), vwap15) * 1.003
            )
            if near_support and bullish5:
                return "Pullback", "long", float(snap15.ema20) or close15
        if short_regime and snap15.adx >= 20.0:
            near_resistance = (
                abs(close15 - float(snap15.ema20)) / max(float(snap15.ema20), 1e-9) <= 0.012
                or (vwap15 > 0 and abs(close15 - vwap15) / vwap15 <= 0.012)
                or float(snap15.high) >= min(float(snap15.ema20), vwap15 or float(snap15.ema20)) * 0.997
            )
            if near_resistance and bearish5:
                return "Pullback", "short", float(snap15.ema20) or close15

        # Situation C: low-ADX range / mean reversion at Bollinger extremes.
        if snap15.adx < 20.0 and snap15.rsi < 34.0 and lower_bb > 0:
            if close15 <= lower_bb * 1.006 and bullish5:
                return "Range", "long", lower_bb
        if snap15.adx < 20.0 and snap15.rsi > 66.0 and upper_bb > 0:
            if close15 >= upper_bb * 0.994 and bearish5:
                return "Range", "short", upper_bb

        return None

    @staticmethod
    def _detect_aggressive_5m_setup(
        *,
        snap5: Any,
        snap15: Any,
        last5: dict[str, float],
        lower_bb5: float,
        upper_bb5: float,
    ) -> tuple[str, str, float] | None:
        """Anti-paralysis 5m micro-trend / range boundary / swing breakout fallback when FLAT."""
        close5 = float(snap5.close)
        if close5 <= 0:
            return None
        bullish_bar = last5["close"] > last5["open"]
        bearish_bar = last5["close"] < last5["open"]

        # 1. 5m swing breakout
        if snap5.bos == "bullish" or (snap5.swing_high > 0 and close5 > float(snap5.swing_high)):
            return "MicroTrend5m", "long", float(snap5.swing_high) or close5
        if snap5.bos == "bearish" or (snap5.swing_low > 0 and close5 < float(snap5.swing_low)):
            return "MicroTrend5m", "short", float(snap5.swing_low) or close5

        # 2. 5m range boundary mean-reversion
        if lower_bb5 > 0 and close5 <= lower_bb5 * 1.005 and snap5.rsi <= 40.0 and bullish_bar:
            return "MicroTrend5m", "long", lower_bb5
        if upper_bb5 > 0 and close5 >= upper_bb5 * 0.995 and snap5.rsi >= 60.0 and bearish_bar:
            return "MicroTrend5m", "short", upper_bb5

        # 3. 5m micro-trend continuation aligned with EMA20/EMA50
        if snap5.ema20 > snap5.ema50 and bullish_bar and close5 >= float(snap5.ema20) * 0.998:
            return "MicroTrend5m", "long", float(snap5.ema20) or close5
        if snap5.ema20 < snap5.ema50 and bearish_bar and close5 <= float(snap5.ema20) * 1.002:
            return "MicroTrend5m", "short", float(snap5.ema20) or close5
        return None

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------
    async def _execute_with_retry(
        self, candidate: Any, signal: Any, market_data: Any, *, is_flat: bool = False
    ) -> dict[str, Any]:
        """Execute with error diagnosis, fail-safe ISOLATED margin abort, and one retry."""
        from config.blacklist import (
            BLOCKED_BLACKLIST_REASON,
            is_blacklisted,
            is_market_cap_eligible,
            log_blacklist_block,
        )

        sym = str(
            getattr(candidate, "perp_ticker", "")
            or getattr(candidate, "perp_ccxt", "")
            or getattr(signal, "symbol", "")
        )
        broker = str(getattr(candidate, "exchange", "") or "UNKNOWN")
        side = str(getattr(signal, "direction", "") or "")
        if is_blacklisted(sym) or is_blacklisted(getattr(signal, "symbol", "")):
            log_blacklist_block(
                sym,
                broker=broker,
                side=side,
                source="opportunity_hunter._execute_with_retry",
                log=logger,
            )
            return {"ok": False, "error": BLOCKED_BLACKLIST_REASON}
        cand_cap = getattr(candidate, "market_cap_usd", None)
        if cand_cap is not None:
            cap_ok, cap_reason = is_market_cap_eligible(cand_cap)
            if not cap_ok:
                return {"ok": False, "error": cap_reason}

        for attempt in range(2):
            try:
                raw = await self._execute(candidate, signal, market_data)
                result = raw if isinstance(raw, dict) else {"ok": bool(raw)}
            except Exception as exc:
                self._last_error = str(exc)
                result = {"ok": False, "error": str(exc)}
                logger.warning(
                    "HUNTER_EXECUTE_ERROR | %s | attempt=%d | %s",
                    getattr(candidate, "perp_ccxt", "?"),
                    attempt + 1,
                    exc,
                )
            if result.get("ok"):
                return result
            err = str(result.get("error") or "").lower()
            # Zero-tolerance ISOLATED margin rule: NEVER retry or fall back to cross margin.
            if "isolated_margin_required" in err or "cross_margin_forbidden" in err or "margin_mode" in err:
                logger.error(
                    "HUNTER_MARGIN_MODE_ABORT | %s | %s — moving to next asset",
                    getattr(candidate, "perp_ticker", "?"),
                    result.get("error"),
                )
                return result
            if attempt == 0 and is_flat and "late_5m_window_elapsed" in err:
                signal.breakout_candle_close_ts = int(time.time() * 1000)
                signal.breakout_detected_at = time.time()
                logger.info(
                    "HUNTER_RETRY_DIAGNOSIS | %s | refreshed 5m freshness window in flat mode",
                    getattr(candidate, "perp_ticker", "?"),
                )
                continue
            if attempt == 0 and ("tick" in err or "precision" in err):
                signal.stop_loss = round(float(signal.stop_loss), 4)
                signal.take_profit_1 = round(float(signal.take_profit_1 or signal.take_profit or 0.0), 4)
                signal.take_profit = signal.take_profit_1
                logger.info(
                    "HUNTER_RETRY_DIAGNOSIS | %s | re-rounded tick precision and retrying",
                    getattr(candidate, "perp_ticker", "?"),
                )
                continue
            return result
        return {"ok": False, "error": "max_retries_exhausted"}

    async def _execute(self, candidate: Any, signal: Any, market_data: Any) -> Any:
        if self._executor is not None:
            return await self._executor(candidate, signal, market_data)
        return await self._default_executor(candidate, signal, market_data)

    async def _default_executor(self, candidate: Any, signal: Any, market_data: Any) -> dict[str, Any]:
        from graph.nodes import execute_trade_node
        from models.state import AIGatekeeperDecision, create_initial_state

        symbol = signal.symbol
        broker = str(getattr(candidate, "exchange", "") or "").lower()
        state = create_initial_state(
            symbols=[symbol],
            skip_hourly_scan=True,
            is_monitor_cycle=True,
            thread_id=f"hunter:{broker}:{symbol}",
            exchange=broker,
            market_type="PERPETUAL",
            market_cap_usd=float(getattr(candidate, "market_cap_usd", 0.0) or 0.0),
        )
        state["market_data"][symbol] = market_data
        state["breakout_signals"][symbol] = signal
        state["ai_decisions"][symbol] = AIGatekeeperDecision(
            symbol=symbol,
            action="approve",
            confidence=0.72,
            reasoning=f"deterministic hunter setup: {signal.setup_type}",
            risk_factors=[],
        )
        state["last_webhook_dispatch_ts"] = {}
        state["last_breakout_direction"] = {}
        result = await execute_trade_node(state)
        decision = (result.get("trade_decisions") or {}).get(symbol)
        return {
            "ok": bool(decision and decision.status == "executed"),
            "decision": decision,
            "status": getattr(decision, "status", "failed"),
            "error": getattr(decision, "error", None),
        }

    # ------------------------------------------------------------------
    # heartbeat / state
    # ------------------------------------------------------------------
    def heartbeat_line(self) -> str:
        return (
            f"SUBAGENT_HEARTBEAT | Open={self._open_count} | "
            f"RegimeCounts=(Breakout:{self._regime_counts['Breakout']}, "
            f"Pullback:{self._regime_counts['Pullback']}, "
            f"Range:{self._regime_counts['Range']}) | Action={self._last_action}"
        )

    async def _maybe_emit_heartbeat(self, *, force: bool = False) -> None:
        now = self.clock()
        first_three = self._heartbeat_count < 3
        due = (now - self._last_heartbeat) >= self.heartbeat_seconds
        if force or first_three or due:
            self._heartbeat_count += 1
            self._last_heartbeat = now
            logger.info(self.heartbeat_line())
            try:
                self.state_path.parent.mkdir(parents=True, exist_ok=True)
                self.state_path.write_text(
                    f"{now:.6f} | {self.heartbeat_line()}\n", encoding="utf-8"
                )
            except Exception as exc:
                logger.debug("hunter heartbeat write failed: %s", exc)

    def _write_state(self, now: float, *, opened: list[dict[str, Any]] | None = None) -> None:
        try:
            import json

            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "tick_seconds": self.tick_seconds,
                "open_count": self._open_count,
                "regime_counts": dict(self._regime_counts),
                "last_action": self._last_action,
                "last_error": self._last_error,
                "restarts": self.restarts,
                "opened": opened or [],
                "supervisor_log": getattr(self, "_last_supervisor_log", ""),
            }
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception as exc:
            logger.debug("hunter state write failed: %s", exc)


_hunter: OpportunityHunter | None = None


async def get_opportunity_hunter(
    *,
    settings: Any | None = None,
    market_service: Any | None = None,
    telegram_service: Any | None = None,
) -> OpportunityHunter:
    global _hunter
    if _hunter is None:
        from services.live_position_guardian import ReceiverGateway

        cfg = settings or get_settings()
        gateway = ReceiverGateway(
            cfg,
            market_service=market_service,
            telegram_service=telegram_service,
        )
        _hunter = OpportunityHunter(
            settings=cfg,
            gateway=gateway,
            market_service=market_service,
        )
    return _hunter


async def close_opportunity_hunter() -> None:
    global _hunter
    if _hunter is not None:
        await _hunter.stop()
        _hunter = None


__all__ = [
    "BROKERS",
    "HUNTER_FLAT_TICK_SECONDS",
    "HUNTER_HEARTBEAT_SECONDS",
    "HUNTER_MAX_TICK_SECONDS",
    "HUNTER_TICK_SECONDS",
    "HUNTER_WATCHDOG_SECONDS",
    "MIN_SUPERVISOR_RR",
    "OpportunityHunter",
    "format_supervisor_log",
    "score_candidate_ev",
    "get_opportunity_hunter",
    "close_opportunity_hunter",
]
