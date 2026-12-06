"""Continuous / scheduled position controller for perpetual breakout trading.

Responsibilities
----------------
1. Check live open positions via the active position monitor.
2. When the portfolio is flat (no open positions), evaluate the active
   strategy/scanner pipeline for eligible symbols and open a new position
   if valid entry conditions pass.
3. When positions already exist, monitor them (protective SL/TP sync) and
   skip duplicate entry attempts.
4. Run on a configurable asyncio interval with graceful shutdown support.
5. Produce a clear structured report on every run / check.
"""
from __future__ import annotations

import asyncio
import time
import traceback
from datetime import datetime
from typing import Any

from loguru import logger

from config.settings import get_settings
from services.coin_universe_service import PerpetualCandidate, normalize_to_perpetual
from services.market_service import get_market_service
from services.position_monitor_service import get_position_monitor, TrackedPosition
from services.strategy_service import StrategyService, BreakoutSignal
from services.webhook_service import WebhookService

MODE_CHOICES = ("DEMO", "LIVE", "MONITOR")


def _mode_label() -> str:
    """Return the current mode from settings, defaulting to MONITOR."""
    from config import settings as settings_module

    mode = settings_module.get_settings().mode
    return mode if mode in MODE_CHOICES else "MONITOR"


def _build_report(
    *,
    mode: str,
    open_positions: int,
    open_positions_details: list[dict[str, Any]],
    new_entry_triggered: bool,
    entry_reason: str | None,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Produce a deterministic report dict for every cycle run."""
    return {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "mode": mode,
        "open_positions_count": open_positions,
        "open_positions_details": open_positions_details,
        "new_entry_triggered": new_entry_triggered,
        "entry_reason": entry_reason,
        "errors": errors,
        "warnings": warnings,
    }


class PositionController:
    """Asyncio-driven position controller loop.

    The controller runs on a configurable ``interval`` (seconds). On each cycle it:
      1. Snapshots the current open-position count from the shared position monitor.
      2. If flat (count == 0): evaluates the strategy for eligible symbols and
         attempts a new entry if a valid signal exists.
      3. If positions are open: performs SL/TP sync via the position monitor and
         records that no new entry was attempted.
      4. Emits a :func:`_build_report` report dict that callers can log, queue,
         or forward to Telegram/webhook.
    """

    def __init__(
        self,
        *,
        interval: int | None = None,
        strategy: StrategyService | None = None,
        webhook: WebhookService | None = None,
    ) -> None:
        self.interval = interval or get_settings().iteration_seconds
        self.strategy = strategy or StrategyService()
        self.webhook = webhook
        self.mode = _mode_label()

    # ------------------------------------------------------------------
    # Core cycle
    # ------------------------------------------------------------------

    async def run_cycle(self) -> dict[str, Any]:
        """Execute one monitoring cycle and return a structured report."""
        cycle_start = time.monotonic()
        errors: list[str] = []
        warnings: list[str] = []

        try:
            return await self._cycle_body(errors, warnings)
        except Exception as exc:  # pragma: no cover – defence in depth
            errors.append(f"unexpected cycle error: {exc}")
            logger.error(f"Position controller cycle failed: {exc}\n{traceback.format_exc()}")
            return _build_report(
                mode=self.mode,
                open_positions=0,
                open_positions_details=[],
                new_entry_triggered=False,
                entry_reason=None,
                errors=errors,
                warnings=warnings,
            )

    async def _cycle_body(self, errors: list[str], warnings: list[str]) -> dict[str, Any]:
        """Inner cycle logic separated for testability."""
        mode = self.mode
        pos_monitor = get_position_monitor()
        open_positions: dict[str, TrackedPosition] = pos_monitor.active_positions
        open_count = len(open_positions)

        # ---- 1. Collect open-position details ----
        details: list[dict[str, Any]] = []
        for key, pos in open_positions.items():
            details.append(
                {
                    "key": key,
                    "exchange": pos.exchange,
                    "symbol": pos.symbol,
                    "direction": pos.direction,
                    "entry_price": pos.entry_price,
                    "remaining_qty": pos.remaining_qty,
                    "stop_loss": pos.stop_loss,
                    "tp1": pos.tp1,
                    "tp2": pos.tp2,
                    "tp3": pos.tp3,
                    "opened_at_ts": pos.opened_at_ts,
                }
            )

        # ---- 2. Flat state: attempt new entry ----
        if open_count == 0:
            try:
                new_entry, entry_reason = await self._attempt_new_entry()
                if new_entry is not None:
                    # Register the new position so the monitor can track it
                    pos_monitor.register_position(new_entry)
                    logger.info(
                        f"Flat state: new {new_entry.direction.upper()} entry registered for {new_entry.symbol}"
                    )
                    return _build_report(
                        mode=mode,
                        open_positions=0,
                        open_positions_details=details,
                        new_entry_triggered=True,
                        entry_reason=entry_reason,
                        errors=errors,
                        warnings=warnings,
                    )
                else:
                    # No valid signal – report the skip reason
                    logger.debug(f"Flat state: no entry – {entry_reason}")
                    return _build_report(
                        mode=mode,
                        open_positions=0,
                        open_positions_details=details,
                        new_entry_triggered=False,
                        entry_reason=entry_reason,
                        errors=errors,
                        warnings=warnings,
                    )
            except Exception as exc:  # pragma: no cover
                err = f"new-entry attempt failed: {exc}"
                errors.append(err)
                logger.error(err)
                return _build_report(
                    mode=mode,
                    open_positions=0,
                    open_positions_details=details,
                    new_entry_triggered=False,
                    entry_reason="entry_attempt_error",
                    errors=errors,
                    warnings=warnings,
                )

        # ---- 3. Positions exist: monitor only, no new entries ----
        else:
            # Sync SL/TP via the position monitor (evaluate candles, adjust trailing, etc.)
            try:
                await pos_monitor.check_open_positions(
                    await get_market_service(), now_ts=time.monotonic()
                )
            except Exception as exc:  # pragma: no cover
                warnings.append(f"position-sync check failed: {exc}")
                logger.warning(f"Position sync warning: {exc}")

            return _build_report(
                mode=mode,
                open_positions=open_count,
                open_positions_details=details,
                new_entry_triggered=False,
                entry_reason="positions_exist_monitor_only",
                errors=errors,
                warnings=warnings,
            )

    # ------------------------------------------------------------------
    # New-entry logic (factored out for testability)
    # ------------------------------------------------------------------

    async def _attempt_new_entry(self) -> tuple[BreakoutSignal | None, str | None]:
        """Evaluate strategy and open a new position if conditions pass.

        Returns
        -------
        (signal, reason) : tuple of ``(BreakoutSignal | None, str | None)``.
        If ``signal`` is not ``None`` the trade was opened and ``reason`` describes
        why it passed. If ``signal`` is ``None``, ``reason`` tells the caller why
        the candidate was rejected.
        """
        from services.coin_universe_service import CoinUniverseService
        from services.strategy_d_scalper import BLOCKED_NON_STRATEGY_D, is_strategy_d_exclusive_enabled

        settings = get_settings()
        if is_strategy_d_exclusive_enabled(settings):
            return None, BLOCKED_NON_STRATEGY_D

        # 1. Build the eligible universe (> $500M cap, perpetual, filtered by DB)
        universe_service = CoinUniverseService(settings=settings)
        exchanges = market_service._exchanges if (market_service := await get_market_service()) else []
        candidates: list[PerpetualCandidate] = await universe_service.get_eligible_perpetual_coins(exchanges=exchanges)

        if not candidates:
            return None, "no_eligible_candidates"

        # 2. Run the deterministic breakout strategy against market data
        market_service = await get_market_service()
        signal: BreakoutSignal | None = None
        reason: str | None = None

        for cand in candidates:
            # Respect per-symbol cooldown (any-direction, 600s default)
            last_ts = getattr(cand, "last_webhook_dispatch_ts", 0) or 0
            if time.monotonic() - last_ts < settings.webhook_cooldown_seconds:
                continue

            try:
                ohlcv = await market_service.fetch_ohlcv(cand.perp_ccxt, "5m", limit=100)
                if not ohlcv:
                    continue
                df = market_service.ohlcv_to_dataframe(ohlcv)
                if len(df) < 30:
                    continue
                # Use closed candles only so volume_ratio / MACD are meaningful
                if len(df) > 1:
                    df = df.iloc[:-1]

                market_data = self._market_data_from_df(cand, df)
                diag: dict[str, Any] = {}

                # Primary: Donchian channel breakout
                sig = self.strategy.detect_breakout(market_data, diagnostics=diag)
                if sig is not None:
                    signal = sig
                    reason = diag.get("reason", "donchian_pass")
                    break

                # Fallback: CM_MacD_Ult_MTF breakout
                macd_sig = self.strategy.detect_macd_breakout(market_data, diagnostics=diag)
                if macd_sig is not None:
                    signal = macd_sig
                    reason = diag.get("reason", "macd_fallback")
                    break

            except Exception as exc:  # pragma: no cover
                # NOTE: ``warnings`` is owned by _cycle_body, not this helper.
                # Referencing it here previously raised NameError and aborted
                # the entire flat-state entry attempt on the first scan error.
                logger.warning(f"scan error for {cand.perp_ticker}: {exc}")
                continue

        if signal is None:
            # If we had at least one candidate but none passed, pick the most common skip reason
            # (or just report "no_valid_signal")
            reason = "no_valid_signal"

        return signal, reason

    # ------------------------------------------------------------------
    # Helper: build a minimal MarketData from a PerpetualCandidate + DataFrame
    # ------------------------------------------------------------------

    @staticmethod
    def _market_data_from_df(cand: Any, df: Any) -> Any:
        """Construct a ``MarketData`` Pydantic model from a DataFrame and candidate."""
        from models.state import MarketData

        return MarketData(
            symbol=cand.perp_ticker,
            timeframe="5m",
            ohlcv=[],  # raw ohlcv already consumed into df
            current_price=float(df.close.iloc[-1]),
            atr=float(df.close.rolling(14).std().iloc[-1]) if len(df) >= 14 else 0.0,
            atr_pct=0.0,
            volume_avg_20=float(df.volume.mean()) if len(df) >= 20 else 0.0,
            volume_current=float(df.volume.iloc[-1]),
            donchian_high=float(df.high.max()),
            donchian_low=float(df.min()),
            donchian_mid=float((df.high.max() + df.low.min()) / 2),
            ema_20=float(df.close.ewm(span=20).mean().iloc[-1]),
            ema_50=float(df.close.ewm(span=50).mean().iloc[-1])
            if len(df) >= 50
            else float(df.close.ewm(span=20).mean().iloc[-1]),
            rsi=55.0,  # placeholder – strategy can override
            adx=25.0,  # placeholder
        )

    # ------------------------------------------------------------------
    # Runner: execute cycles until ``max_cycles`` or external stop
    # ------------------------------------------------------------------

    async def run_continuous(
        self,
        *,
        max_cycles: int | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Run position-control cycles until ``max_cycles`` or ``stop_event`` set.

        On each iteration:
          * Execute one ``run_cycle()`` and log the report.
          * Sleep for ``self.interval`` seconds (minus cycle runtime).
          * If ``stop_event`` is set, exit gracefully after the current cycle.

        The flat/in-position sleep logic mirrors the engine's own cadence:
          * Flat (no open positions)  -> short poll ``flat_rescan_seconds``.
          * In-position              -> normal ``iteration_seconds`` interval.
        """
        logger.info(
            f"Position controller start: interval={self.interval}s, "
            f"mode={self.mode}, max_cycles={max_cycles or 'inf'}"
        )
        cycles = 0
        try:
            while max_cycles is None or cycles < max_cycles:
                cycle_start = time.monotonic()
                report = await self.run_cycle()
                # Log a concise summary so operators can see what happened
                logger.info(
                    f"Cycle {cycles}: mode={report['mode']} "
                    f"open={report['open_positions_count']} "
                    f"entry_triggered={report['new_entry_triggered']} "
                    f"entry_reason={report['entry_reason']} "
                    f"errors={report['errors']} warnings={report['warnings']}"
                )

                elapsed = time.monotonic() - cycle_start
                # Determine sleep duration based on current position state
                pos_monitor = get_position_monitor()
                open_count = len(pos_monitor.active_positions)
                sleep_for = (
                    get_settings().flat_rescan_seconds
                    if open_count == 0
                    else self.interval
                )
                await asyncio.sleep(max(0.0, sleep_for - elapsed))
                cycles += 1
        except asyncio.CancelledError:
            logger.info("Position controller received cancel signal; shutting down gracefully.")
        finally:
            logger.info(f"Position controller stopped after {cycles} cycles")


MASTER_CONTROLLER_TICK_SECONDS = 15.0
MASTER_TARGET_LIVE_SLOTS = 10
MASTER_TARGET_DEMO_SLOTS = 6


class MasterPositionController:
    """Deterministic 15-second flat-state master controller for LIVE + DEMO slots.

    Every 15 seconds:
      1. Queries live open positions across BINANCE, BYBIT, and OKX (both LIVE and DEMO).
      2. Whenever ``live_count < target_live_slots`` (or 0), immediately wakes up
         the OpportunityHunter + LangGraph Entry Pipeline (zero idle sleep).
      3. Whenever ``demo_count < target_demo_slots`` (or 0) and Demo Lab is enabled,
         immediately triggers ``DemoTrainingLab.tick()`` to open 1:1 practice trades.
      4. Emits a clear ``CONTROLLER_TICK`` heartbeat log on every cycle.
    """

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: Any | None = None,
        hunter: Any | None = None,
        demo_lab: Any | None = None,
        replenish: Any | None = None,
        tick_seconds: float = MASTER_CONTROLLER_TICK_SECONDS,
        target_live_slots: int = MASTER_TARGET_LIVE_SLOTS,
        target_demo_slots: int = MASTER_TARGET_DEMO_SLOTS,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway
        self.hunter = hunter
        self.demo_lab = demo_lab
        self.replenish = replenish
        self.tick_seconds = max(3.0, float(tick_seconds))
        self.target_live_slots = max(1, int(target_live_slots))
        self.target_demo_slots = max(1, int(target_demo_slots))
        self._stop = asyncio.Event()
        self._task: asyncio.Task[Any] | None = None
        self._tick_lock = asyncio.Lock()
        self.tick_count = 0
        self.last_summary: dict[str, Any] = {}

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="master-position-controller")
        logger.info(
            f"MASTER_CONTROLLER_START | tick={self.tick_seconds:.0f}s | "
            f"target_live={self.target_live_slots} | target_demo={self.target_demo_slots}"
        )

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        logger.info("MASTER_CONTROLLER_STOP")

    async def _loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"MASTER_CONTROLLER_TICK_ERROR | {exc}")
            elapsed = time.monotonic() - started
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=max(0.5, self.tick_seconds - elapsed)
                )
                break
            except asyncio.TimeoutError:
                continue

    async def tick(self) -> dict[str, Any]:
        """Execute one deterministic 15s flat-state controller pass."""
        async with self._tick_lock:
            from services.trading_control import get_trading_control

            control = get_trading_control()
            if control.is_halted():
                logger.info(
                    "MASTER_CONTROLLER_PAUSED | trading halted ({})",
                    control.status().get("reason") or "manual stop",
                )
                return {"status": "halted", "opened_live": 0, "opened_demo": 0}
            self.tick_count += 1
            if self.gateway is None:
                from services.live_position_guardian import ReceiverGateway

                self.gateway = ReceiverGateway(self.settings)

            live_positions: list[dict[str, Any]] = []
            demo_positions: list[dict[str, Any]] = []
            try:
                live_positions = [
                    p for p in (await self.gateway.list_live_positions() or [])
                    if float(p.get("qty") or 0.0) > 0
                ]
            except Exception as exc:
                logger.debug(f"CONTROLLER_TICK | list_live_positions failed: {exc}")
            if hasattr(self.gateway, "list_demo_positions"):
                try:
                    demo_positions = [
                        p for p in (await self.gateway.list_demo_positions() or [])
                        if float(p.get("qty") or 0.0) > 0
                    ]
                except Exception as exc:
                    logger.debug(f"CONTROLLER_TICK | list_demo_positions failed: {exc}")

            live_count = len(live_positions)
            demo_count = len(demo_positions)

            # Dynamic per-broker capacity from free USDT headroom (85% cap).
            from services.capacity import dynamic_capacity, total_max_slots

            live_counts = {"binance": 0, "bybit": 0, "okx": 0}
            for p in live_positions:
                b = str(p.get("broker") or p.get("exchange") or "").strip().lower()
                if b in live_counts:
                    live_counts[b] += 1
            balances = getattr(self.gateway, "last_balances", None) or {}
            capacity = dynamic_capacity(
                balances, live_counts,
                max_total_margin_pct=float(
                    getattr(self.settings, "max_total_margin_pct", 0.85) or 0.85
                ),
            )
            live_max_dynamic = total_max_slots(capacity)
            if not balances or live_max_dynamic <= 0:
                # Balance probe unavailable: keep scanning, the receiver still
                # rejects any order that cannot fund its minimum margin.
                live_max_dynamic = self.target_live_slots

            try:
                from services.strategy_policy import load_policy

                policy = load_policy()
                policy_mode = str(policy.get("strategy_mode") or "TREND_PULLBACK_15M")
            except Exception:
                policy_mode = "UNKNOWN"

            opened_live = 0
            opened_demo = 0
            need_live = live_count < live_max_dynamic
            need_demo = (
                bool(getattr(self.settings, "demo_training_lab_enabled", True))
                and demo_count < self.target_demo_slots
            )

            # Immediately wake up the scanner + entry pipeline when below target slots.
            from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

            if not is_strategy_d_exclusive_enabled(self.settings):
                if need_live:
                    if self.replenish is not None and hasattr(self.replenish, "notify"):
                        try:
                            self.replenish.notify()
                        except Exception:
                            pass
                    if self.hunter is not None and hasattr(self.hunter, "tick"):
                        try:
                            hunter_res = await self.hunter.tick()
                            opened_live = len((hunter_res or {}).get("opened") or [])
                        except Exception as exc:
                            logger.debug(f"CONTROLLER_TICK | hunter tick error: {exc}")

                if need_demo and self.demo_lab is not None and hasattr(self.demo_lab, "tick"):
                    try:
                        demo_res = await self.demo_lab.tick()
                        opened_demo = len((demo_res or {}).get("opened") or [])
                    except Exception as exc:
                        logger.debug(f"CONTROLLER_TICK | demo_lab tick error: {exc}")

            if opened_live > 0 or opened_demo > 0:
                action = "OPENING_NEW"
            elif need_live or need_demo:
                action = "SCANNING"
            else:
                action = "MANAGING"

            # Explicit flat-state blocker probe: when LIVE is flat and nothing
            # opened, surface the *exact* gate (policy side, circuit breaker,
            # session window) instead of leaving operators with a silent 0/3.
            flat_blocker = ""
            if live_count == 0 and opened_live == 0:
                try:
                    from services.strategy_policy import (
                        effective_allowed_sides,
                        load_policy,
                    )
                    from services.regime_circuit_breaker import (
                        get_regime_circuit_breaker,
                    )

                    _pol = load_policy()
                    _sides = effective_allowed_sides(_pol, open_positions=live_count)
                    _cb = get_regime_circuit_breaker(self.settings).status()
                    flat_blocker = (
                        f"FLAT_STATE_BLOCKER | live=0 | policy={policy_mode} "
                        f"| sides={_sides} "
                        f"| alignment={bool(_pol.get('require_htf_ema_vwap_alignment', True))} "
                        f"| breaker={_cb.get('blocked_direction') or 'none'}"
                        f"({int(float(_cb.get('remaining_seconds') or 0))}s) "
                        f"| session_blocked={self._session_block_label()}"
                    )
                    logger.warning(flat_blocker)
                except Exception as exc:  # pragma: no cover
                    logger.debug(f"FLAT_STATE_BLOCKER probe failed: {exc}")

            heartbeat = (
                f"CONTROLLER_TICK | LiveOpen={live_count}/{live_max_dynamic} "
                f"(Bin:{capacity.get('binance', {}).get('open', 0)}/"
                f"{capacity.get('binance', {}).get('max_slots', 0)}, "
                f"Byb:{capacity.get('bybit', {}).get('open', 0)}/"
                f"{capacity.get('bybit', {}).get('max_slots', 0)}, "
                f"Okx:{capacity.get('okx', {}).get('open', 0)}/"
                f"{capacity.get('okx', {}).get('max_slots', 0)}) "
                f"| DemoOpen={demo_count}/{self.target_demo_slots} "
                f"| PolicyMode={policy_mode} | Action={action}"
            )
            logger.info(heartbeat)

            summary = {
                "timestamp_utc": datetime.utcnow().isoformat() + "Z",
                "tick": self.tick_count,
                "live_open": live_count,
                "target_live_slots": live_max_dynamic,
                "dynamic_capacity": capacity,
                "demo_open": demo_count,
                "target_demo_slots": self.target_demo_slots,
                "policy_mode": policy_mode,
                "action": action,
                "opened_live": opened_live,
                "opened_demo": opened_demo,
                "flat_blocker": flat_blocker,
                "heartbeat": heartbeat,
            }
            self.last_summary = summary
            return summary


