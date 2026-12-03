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
HUNTER_WATCHDOG_SECONDS = 30.0
HUNTER_MAX_TICK_SECONDS = 45.0
HUNTER_HEARTBEAT_SECONDS = 60.0
HUNTER_UNIVERSE_TTL_SECONDS = 60.0
BROKERS = ("binance", "bybit", "okx")
REGIMES = ("Breakout", "Pullback", "Range")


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
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=max(0.25, self.tick_seconds - elapsed)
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
            now = self.clock()
            positions = await self._list_live_positions()
            open_count = len(positions)
            broker_counts = {b: 0 for b in BROKERS}
            for pos in positions:
                broker = str(pos.get("broker") or pos.get("exchange") or "").lower()
                if broker in broker_counts:
                    broker_counts[broker] += 1
            self._open_count = open_count
            deficit = {
                broker: max(0, self._target_per_broker() - count)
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
                self._write_state(now)
                await self._maybe_emit_heartbeat(force=True)
                return {
                    "open_count": open_count,
                    "broker_counts": broker_counts,
                    "deficit": {},
                    "opened": [],
                    "regimes": dict(self._regime_counts),
                    "action": self._last_action,
                }

            candidates = await self._eligible_candidates()
            opened: list[dict[str, Any]] = []
            max_scan = int(getattr(self.settings, "hunter_max_scan_candidates", 24) or 24)
            concurrency = max(
                1, int(getattr(self.settings, "hunter_scan_concurrency", 10) or 10)
            )
            cooldown = float(
                getattr(self.settings, "hunter_symbol_cooldown_seconds", 600.0) or 600.0
            )
            scan_list = [
                cand
                for cand in candidates
                if deficit.get(str(getattr(cand, "exchange", "") or "").lower(), 0) > 0
                and (now - self._opened_ts.get(str(getattr(cand, "perp_ticker", "")), 0.0))
                >= cooldown
            ][:max_scan]
            semaphore = asyncio.Semaphore(concurrency)

            async def _bounded_eval(cand: Any) -> Any:
                async with semaphore:
                    try:
                        return await self.evaluate_candidate(cand)
                    except Exception as exc:
                        logger.warning(
                            "HUNTER_EVALUATE_ERROR | %s | %s",
                            getattr(cand, "perp_ccxt", "?"),
                            exc,
                        )
                        return None

            # Evaluate candidates concurrently so a 15s cadence isn't consumed
            # by sequential 3-timeframe HTTP calls. Execution stays sequential
            # to respect per-broker slot accounting.
            setups = await asyncio.gather(
                *[_bounded_eval(cand) for cand in scan_list],
                return_exceptions=True,
            )
            for cand, setup in zip(scan_list, setups):
                if isinstance(setup, Exception):
                    continue
                broker = str(getattr(cand, "exchange", "") or "").lower()
                if deficit.get(broker, 0) <= 0:
                    continue
                if not setup:
                    continue
                regime, signal, market_data = setup
                self._regime_counts[regime] += 1
                try:
                    result = await self._execute(cand, signal, market_data)
                    ok = bool(result.get("ok")) if isinstance(result, dict) else bool(result)
                except Exception as exc:
                    ok = False
                    result = {"error": str(exc)}
                    self._last_error = str(exc)
                    logger.warning(
                        "HUNTER_EXECUTE_ERROR | %s | %s",
                        getattr(cand, "perp_ccxt", "?"),
                        exc,
                    )
                if ok:
                    deficit[broker] -= 1
                    self._opened_ts[str(getattr(cand, "perp_ticker", ""))] = now
                    opened.append(
                        {
                            "broker": broker,
                            "symbol": getattr(cand, "perp_ticker", ""),
                            "direction": signal.direction,
                            "regime": regime,
                        }
                    )
                    logger.info(
                        "HUNTER_OPENED | %s | %s | %s | regime=%s",
                        broker.upper(),
                        getattr(cand, "perp_ticker", ""),
                        signal.direction.upper(),
                        regime,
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
                f"OPENED_{len(opened)}" if opened else "SCANNED_NO_SETUP"
            )
            self._write_state(now, opened=opened)
            await self._maybe_emit_heartbeat(force=not opened)
            return {
                "open_count": open_count,
                "broker_counts": broker_counts,
                "deficit": deficit,
                "opened": opened,
                "regimes": dict(self._regime_counts),
                "action": self._last_action,
            }

    def _target_per_broker(self) -> int:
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
        return used < cap * equity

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
            from services.risk_guards import DEFAULT_BLOCKED_SYMBOLS, normalize_ticker

            blocked = {
                normalize_ticker(sym)
                for sym in str(getattr(self.settings, "blocked_symbols", "") or "").split(",")
                if sym.strip()
            } | {normalize_ticker(sym) for sym in DEFAULT_BLOCKED_SYMBOLS}
            self._candidates = [
                cand
                for cand in raw_candidates
                if normalize_ticker(getattr(cand, "perp_ticker", "")) not in blocked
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

    async def evaluate_candidate(self, candidate: Any) -> tuple[str, Any, Any] | None:
        """Evaluate one candidate through Breakout → Pullback → Range."""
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
        setup = self._detect_setup(
            snap5=snap5,
            snap15=snap15,
            snap1h=snap1h,
            last5=last5,
            vwap15=vwap15,
            vwap1h=vwap1h,
            lower_bb=lower_bb,
            upper_bb=upper_bb,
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
        try:
            levels = compute_roi_levels(
                entry,
                direction,
                float(getattr(self.settings, "target_leverage", 5) or 5),
                sl_roi_pct=float(getattr(self.settings, "sl_roi_pct", 0.065)),
                tp1_roi_pct=float(getattr(self.settings, "tp1_roi_pct", 0.09)),
                tp2_roi_pct=float(getattr(self.settings, "tp2_roi_pct", 0.15)),
            )
        except Exception:
            return None
        signal = BreakoutSignal(
            symbol=symbol,
            direction=direction,
            entry_price=entry,
            breakout_price=trigger_price,
            breakout_strength=abs(entry - trigger_price) / max(atr, 1e-9),
            volume_ratio=float(snap15.volume_ratio),
            atr=atr,
            atr_pct=float(snap5.atr_pct),
            stop_loss=levels.sl,
            take_profit=levels.tp1,
            take_profit_1=levels.tp1,
            take_profit_2=levels.tp2,
            take_profit_3=levels.tp2,
            breakeven_price=entry,
            risk_reward=2.0,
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
            closed_candle_close_1h=float(snap1h.close),
            ema_20_1h=float(snap1h.ema20),
            ema_50_1h=float(snap1h.ema50),
            vwap_1h=float(vwap1h),
            adx_1h=float(snap1h.adx),
            volume_ratio_1h=float(snap1h.volume_ratio),
        )
        return regime, signal, md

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
    ) -> tuple[str, str, float] | None:
        close15 = float(snap15.close)
        long_regime = (
            snap15.ema20 > snap15.ema50
            and snap1h.ema20 > snap1h.ema50
            and (not vwap15 or close15 >= vwap15 * 0.998)
            and (not vwap1h or close15 >= vwap1h * 0.995)
        )
        short_regime = (
            snap15.ema20 < snap15.ema50
            and snap1h.ema20 < snap1h.ema50
            and (not vwap15 or close15 <= vwap15 * 1.002)
            and (not vwap1h or close15 <= vwap1h * 1.005)
        )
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

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------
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
    "HUNTER_HEARTBEAT_SECONDS",
    "HUNTER_MAX_TICK_SECONDS",
    "HUNTER_TICK_SECONDS",
    "HUNTER_WATCHDOG_SECONDS",
    "OpportunityHunter",
    "get_opportunity_hunter",
    "close_opportunity_hunter",
]
