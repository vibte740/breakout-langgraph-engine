"""5-Minute (5m) open-position monitor with cross-broker profit-floor protection."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import time
from typing import Any, Awaitable, Callable

from config.settings import get_settings
from services.profit_floor_store import ProfitFloorStore, resolve_profit_floor_db
from services.roi_levels import SL_ROI_PCT, TP1_ROI_PCT, TP2_ROI_PCT, compute_roi_levels
from services.strategy_service import evaluate_5m_reversal
from services.strategy_policy import policy_get
from services.symbol_standby_store import (
    DEFAULT_STANDBY_SECONDS,
    SymbolStandbyStore,
    resolve_standby_db,
)

logger = logging.getLogger(__name__)

# Fallback protective distances when a live position is missing an exchange TP/SL.
DEFAULT_SL_PCT = 0.012
DEFAULT_TP_PCT = 0.006


def _normalize_symbol(symbol: str) -> str:
    """Normalize a symbol/ticker to a cross-broker comparison key (BTCUSDT)."""
    raw = str(symbol or "").strip().upper()
    raw = raw.replace("-USDT-SWAP", "USDT").replace("-USDT", "USDT")
    return raw.replace("/USDT:USDT", "USDT").replace("/", "").replace(":USDT", "")



def _strictly_tighter_sl(current_sl: float, candidate_sl: float, direction: str) -> bool:
    if current_sl <= 0:
        return True
    if direction == "long":
        return candidate_sl > current_sl
    return candidate_sl < current_sl


def _is_strategy_d_owned(lp: dict[str, Any], broker: str, symbol: str) -> bool:
    """Return True when a live position is owned by Strategy D's session manager."""
    for key in ("strategy_id", "strategy", "strategy_detail", "session_id"):
        if "strategy_d" in str(lp.get(key) or "").lower():
            return True
    if os.getenv("STRATEGY_D_EXCLUSIVE_ENABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
        "enabled",
    }:
        return True
    try:
        from services.strategy_d_session_manager import get_strategy_d_session_manager

        if get_strategy_d_session_manager().has_active_session(broker, symbol):
            return True
    except Exception:
        pass
    return False


@dataclass
class TrackedPosition:
    """In-memory + exchange-synced state for an active 5m perpetual position."""
    thread_id: str
    exchange: str
    symbol: str
    perp_ticker: str
    direction: str  # "long" | "short"
    entry_price: float
    quantity: float
    remaining_qty: float
    stop_loss: float
    initial_sl: float
    breakeven_price: float
    tp1: float
    tp2: float
    tp3: float
    tp1_close_pct: float = 0.50
    tp2_close_pct: float = 0.50
    tp3_close_pct: float = 0.0
    atr_5m: float = 0.0
    opened_at_ts: float = field(default_factory=time.time)
    tp1_hit: bool = False
    tp2_hit: bool = False
    breakeven_set: bool = False
    sl_order_id: str | None = None
    tp_order_ids: list[str] = field(default_factory=list)
    # Profit high-water mark / $0.80 floor state
    peak_pnl_usdt: float = 0.0
    profit_floor_armed: bool = False
    # Live-sync metadata
    leverage: float = 1.0
    live_confirmed: bool = False
    last_seen_ts: float = 0.0
    last_pnl_usdt: float = 0.0
    # Latest exchange mark from sync_live_positions. Used instead of a stale
    # closed 5m candle close for SL/TP3/profit-floor evaluation.
    last_mark_price: float = 0.0


class PositionMonitorService:
    """
    Monitors active perpetual positions on closed 5m candles:
    - Respects post-entry grace window (`reversal_grace_seconds`) so fill tick noise is ignored.
    - Captures profit immediately (`REVERSAL_PROFIT_CLOSE`, reduceOnly=True) if 5m trend reverses
      while in net profit above round-trip fees + spread before distant TPs are reached.
    - Moves SL to fee-buffered breakeven once TP1 hits, and tightens trailing SL if 5m weakens.
    """

    def __init__(
        self,
        settings=None,
        store: ProfitFloorStore | None = None,
        standby_store: SymbolStandbyStore | None = None,
    ):
        self.settings = settings or get_settings()
        self._positions: dict[str, TrackedPosition] = {}
        # symbol -> epoch seconds until which re-entry is blocked after a
        # profit-floor close (POST_PROFIT_FLOOR_COOLDOWN_SECONDS).
        self._cooldown_until: dict[str, float] = {}
        # Positions currently being flattened (prevents duplicate close orders).
        self._closing: set[str] = set()
        self._profit_store: ProfitFloorStore | None = store
        self._standby_store: SymbolStandbyStore | None = standby_store
        # Throttle protective-order repair attempts per position (exchange/network
        # errors must not be retried every 1s tick).
        self._protective_retry_after: dict[str, float] = {}
        self._thread_purge_callback: Callable[[str], Awaitable[None]] | None = None

    def set_thread_purge_callback(
        self, cb: Callable[[str], Awaitable[None]] | None
    ) -> None:
        """Register an async callback to clear stuck LangGraph thread_id checkpoints."""
        self._thread_purge_callback = cb

    # ------------------------------------------------------------------
    # Persistence + cross-broker helpers
    # ------------------------------------------------------------------

    def get_store(self) -> ProfitFloorStore:
        """Return the lazily-created persistent profit-floor store."""
        if self._profit_store is None:
            self._profit_store = ProfitFloorStore(resolve_profit_floor_db(self.settings))
        return self._profit_store

    def get_standby_store(self) -> SymbolStandbyStore:
        """Return the lazily-created persistent 1-hour standby store."""
        if self._standby_store is None:
            ttl = int(getattr(self.settings, "negative_pnl_standby_seconds", DEFAULT_STANDBY_SECONDS) or DEFAULT_STANDBY_SECONDS)
            self._standby_store = SymbolStandbyStore(
                resolve_standby_db(self.settings), ttl_seconds=ttl
            )
        return self._standby_store

    def set_symbol_standby(
        self,
        symbol: str,
        *,
        reason: str = "negative_pnl_volatility",
        now_ts: float | None = None,
    ) -> float:
        """Arm a 1-hour standby lockout for *symbol* across all broker formats."""
        if not bool(getattr(self.settings, "enforce_negative_pnl_standby", True)):
            return 0.0
        ttl = int(getattr(self.settings, "negative_pnl_standby_seconds", DEFAULT_STANDBY_SECONDS) or DEFAULT_STANDBY_SECONDS)
        expires = self.get_standby_store().set(
            symbol, seconds=ttl, reason=reason, now=now_ts
        )
        logger.info(
            f"STANDBY_1H | {_normalize_symbol(symbol)} | reason={reason} | "
            f"expires_in={ttl}s"
        )
        return expires

    def is_symbol_in_standby(self, symbol: str, now_ts: float | None = None) -> bool:
        return self.get_standby_store().is_active(symbol, now_ts)

    def remaining_standby(self, symbol: str, now_ts: float | None = None) -> float:
        return self.get_standby_store().remaining(symbol, now_ts)

    def standby_minutes(self, symbol: str, now_ts: float | None = None) -> int:
        return self.get_standby_store().remaining_minutes(symbol, now_ts)

    @staticmethod
    def normalize_symbol(symbol: str) -> str:
        return _normalize_symbol(symbol)

    def active_symbols(self) -> set[str]:
        """Return normalized tickers with any open position across all brokers."""
        return {_normalize_symbol(p.perp_ticker or p.symbol) for p in self._positions.values()}

    def is_symbol_active_across_brokers(self, symbol: str) -> bool:
        """True when *symbol* already has an open position on any broker."""
        return _normalize_symbol(symbol) in self.active_symbols()

    def is_symbol_active_on_other_broker(self, symbol: str, exchange: str) -> bool:
        """True when *symbol* is open on a broker other than *exchange*."""
        target = _normalize_symbol(symbol)
        current = str(exchange or "").strip().lower()
        return any(
            _normalize_symbol(p.perp_ticker or p.symbol) == target
            and str(p.exchange or "").strip().lower() != current
            for p in self._positions.values()
        )

    def _persist_peak(self, pos: TrackedPosition) -> None:
        """Persist the position's high-water mark so restarts/wicks never reset it."""
        try:
            self.get_store().upsert(
                pos.exchange,
                pos.symbol,
                pos.direction,
                pos.entry_price,
                pos.peak_pnl_usdt,
                pos.profit_floor_armed,
            )
        except Exception as exc:  # pragma: no cover - persistence is best effort
            logger.debug(f"profit-floor persist skipped for {pos.exchange}:{pos.symbol}: {exc}")

    def _record_stop_hit_if_any(self, pos: TrackedPosition) -> None:
        """Feed an exchange-side SL disappearance into the direction breaker."""
        if not bool(getattr(self.settings, "circuit_breaker_enabled", True)):
            return
        sl = float(getattr(pos, "stop_loss", 0.0) or 0.0)
        mark = float(getattr(pos, "last_mark_price", 0.0) or 0.0)
        pnl = getattr(pos, "last_pnl_usdt", None)
        if sl <= 0 or mark <= 0:
            return
        is_long = str(pos.direction).lower() in {"long", "buy"}
        touch_tol = 0.0015
        stop_touched = (
            mark <= sl * (1.0 + touch_tol)
            if is_long
            else mark >= sl * (1.0 - touch_tol)
        )
        if not stop_touched or (pnl is not None and float(pnl) >= 0):
            return
        try:
            from services.regime_circuit_breaker import get_regime_circuit_breaker

            result = get_regime_circuit_breaker(self.settings).record_sl(pos.direction)
            logger.warning(
                "CIRCUIT_BREAKER_SL | %s %s %s | hits=%s blocked=%s",
                pos.exchange,
                pos.perp_ticker or pos.symbol,
                pos.direction,
                result.get("hits"),
                result.get("blocked"),
            )
        except Exception as exc:
            logger.debug(f"Circuit breaker SL record skipped: {exc}")

    def _forget_position(
        self,
        key: str,
        pos: TrackedPosition,
        *,
        now_ts: float | None = None,
        cooldown_seconds: float | None = None,
        reason: str = "closed",
    ) -> None:
        """Remove local state, delete persisted peak, and start a per-symbol cooldown."""
        self._positions.pop(key, None)
        self._closing.discard(key)
        self._protective_retry_after.pop(key, None)
        try:
            self.get_store().delete(
                pos.exchange, pos.symbol, pos.direction, pos.entry_price
            )
        except Exception:
            pass
        default_cooldown = getattr(
            self.settings, "symbol_post_close_cooldown_seconds", None
        )
        if default_cooldown is None:
            default_cooldown = float(
                getattr(self.settings, "post_profit_floor_cooldown_seconds", 180)
            )
        else:
            default_cooldown = float(
                policy_get("post_close_symbol_cooldown_minutes", 30) or 30
            ) * 60.0
        cooldown = (
            float(cooldown_seconds)
            if cooldown_seconds is not None
            else float(default_cooldown)
        )
        if cooldown > 0:
            cooldown = max(180.0, min(3600.0, cooldown))
        now = now_ts if now_ts is not None else time.time()
        if cooldown > 0:
            self._cooldown_until[_normalize_symbol(pos.perp_ticker or pos.symbol)] = now + cooldown
            # Persist the post-close lock so a restart / other agent cannot
            # immediately re-enter the same symbol (AAVE 21:17 -> 21:43 case).
            try:
                self.get_standby_store().set(
                    pos.perp_ticker or pos.symbol,
                    seconds=int(cooldown),
                    reason="post_close_cooldown",
                    now=now,
                )
            except Exception as standby_err:
                logger.debug(f"post-close standby write skipped: {standby_err}")

        # Purge any stuck per-coin LangGraph thread_id execution lock
        if self._thread_purge_callback is not None:
            tf = str(getattr(self.settings, "primary_timeframe", "5m") or "5m")
            canonical_tid = f"perp_breakout:{str(pos.exchange).lower()}:{pos.symbol}:{tf}"
            for tid in {t for t in (pos.thread_id, canonical_tid) if t}:
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(self._thread_purge_callback(tid))
                except RuntimeError:
                    pass

        # Any realized loss / stop-out / negative-PnL disappearance arms the
        # 1-hour standby so the same volatile symbol is not re-entered.
        reason_lower = str(reason or "").lower()
        is_loss_exit = (
            "sl_hit" in reason_lower
            or "breakeven_stop" in reason_lower
            or "vanished_on_exchange" in reason_lower
            or float(pos.last_pnl_usdt or 0.0) < 0
        )
        if is_loss_exit and "profit_floor" not in reason_lower:
            self.set_symbol_standby(
                pos.perp_ticker or pos.symbol,
                reason=f"exit:{reason}",
                now_ts=now,
            )

        logger.info(
            f"Local state purged [{key}] reason={reason}; "
            f"symbol cooldown={cooldown:.0f}s (other symbols unaffected)"
        )

    def is_symbol_in_cooldown(self, symbol: str, now_ts: float | None = None) -> bool:
        now = now_ts if now_ts is not None else time.time()
        return self._cooldown_until.get(_normalize_symbol(symbol), 0.0) > now

    def remaining_cooldown(self, symbol: str, now_ts: float | None = None) -> float:
        now = now_ts if now_ts is not None else time.time()
        return max(0.0, self._cooldown_until.get(_normalize_symbol(symbol), 0.0) - now)

    @property
    def active_positions(self) -> dict[str, TrackedPosition]:
        return self._positions

    def register_position(self, pos: TrackedPosition) -> None:
        key = f"{pos.exchange.lower()}:{pos.symbol}"
        self._positions[key] = pos
        logger.info(
            f"Registered 5m monitored position [{key}] {pos.direction.upper()} "
            f"entry={pos.entry_price:.6f} SL={pos.stop_loss:.6f} "
            f"TP1={pos.tp1:.6f} TP2={pos.tp2:.6f} TP3={pos.tp3:.6f}"
        )

    async def check_open_positions(
        self,
        market_service: Any,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate all tracked positions against closed 5m candles and sync exchange orders."""
        if not self._positions:
            return []

        now = now_ts if now_ts is not None else time.time()
        round_trip_cost_pct = (2.0 * self.settings.taker_fee_rate) + self.settings.slippage_buffer_pct
        min_net_profit_pct = round_trip_cost_pct * 1.25
        grace_sec = float(self.settings.reversal_grace_seconds)
        events: list[dict[str, Any]] = []

        for key, pos in list(self._positions.items()):
            try:
                ohlcv = await market_service.fetch_ohlcv(pos.symbol, "5m", limit=40)
                if not ohlcv:
                    continue
                df_5m = market_service.ohlcv_to_dataframe(ohlcv)
                if df_5m.empty:
                    continue

                candle_close = float(df_5m["close"].iloc[-1])
                live_mark = float(getattr(pos, "last_mark_price", 0.0) or 0.0)
                # Prefer a fresh live mark from sync_live_positions: the last
                # closed 5m close can be minutes stale and falsely beyond TP3/SL.
                mark_is_fresh = (
                    live_mark > 0
                    and (now - float(pos.last_seen_ts or 0.0)) <= 120.0
                )
                mark = live_mark if mark_is_fresh else candle_close
                is_long = pos.direction == "long"
                age_sec = now - pos.opened_at_ts
                # Never market-close a position during the entry grace window:
                # exchange-side reduceOnly SL/TP already owns the risk and the
                # 5m candle close can be stale/wide right after entry.
                close_grace_sec = float(
                    getattr(self.settings, "position_close_grace_seconds", 90) or 0
                )

                # 0. High-water-mark profit floor ($0.80): let winners run above
                # the floor, but once armed, close immediately if PnL dips below it.
                qty_for_pnl = max(pos.remaining_qty, 0.0)
                if is_long:
                    gross_pnl = (mark - pos.entry_price) * qty_for_pnl
                else:
                    gross_pnl = (pos.entry_price - mark) * qty_for_pnl
                if getattr(self.settings, "use_net_pnl", True):
                    fee_rate = float(self.settings.taker_fee_rate)
                    gross_pnl -= (pos.entry_price + mark) * qty_for_pnl * fee_rate
                current_pnl = gross_pnl
                pos.peak_pnl_usdt = max(pos.peak_pnl_usdt, current_pnl)
                profit_floor = float(getattr(self.settings, "profit_floor_usdt", 0.80))
                if pos.peak_pnl_usdt >= profit_floor:
                    pos.profit_floor_armed = True
                self._persist_peak(pos)
                pos.last_pnl_usdt = current_pnl
                # Ignore entry-spread/fee noise: require a loss beyond both the
                # fixed floor and 0.1% of notional before arming standby.
                standby_min_loss = max(
                    float(getattr(self.settings, "negative_pnl_standby_min_usdt", 1.0) or 0.0),
                    0.001 * abs(pos.entry_price * qty_for_pnl),
                )
                if current_pnl <= -standby_min_loss:
                    # Negative unrealized PnL beyond entry spread: arm the
                    # 1-hour standby and leave the loser to the exchange SL.
                    self.set_symbol_standby(
                        pos.perp_ticker or pos.symbol,
                        reason="negative_unrealized_pnl",
                        now_ts=now,
                    )
                if pos.profit_floor_armed and current_pnl < profit_floor:
                    if key in self._closing:
                        continue
                    self._closing.add(key)
                    close_res = await market_service.close_position_reduce_only(
                        exchange_id=pos.exchange,
                        symbol=pos.symbol,
                        direction=pos.direction,
                        qty=pos.remaining_qty,
                    )
                    cooldown = float(getattr(self.settings, "post_profit_floor_cooldown_seconds", 180))
                    self._forget_position(
                        key,
                        pos,
                        now_ts=now,
                        cooldown_seconds=cooldown,
                        reason="PROFIT_FLOOR_BREACH",
                    )
                    events.append(
                        {
                            "key": key,
                            "action": "CLOSED",
                            "reason": "PROFIT_FLOOR_BREACH",
                            "price": mark,
                            "peak_pnl_usdt": pos.peak_pnl_usdt,
                            "current_pnl_usdt": current_pnl,
                            "close_result": close_res,
                        }
                    )
                    logger.info(
                        f"PROFIT_FLOOR_CLOSE | {pos.exchange.upper()} | {pos.perp_ticker or pos.symbol} | "
                        f"Peak=${pos.peak_pnl_usdt:.2f} -> Current=${current_pnl:.2f}"
                    )
                    continue

                # Rule: never close/modify/churn a losing position that has not
                # reached the $0.80 floor. The exchange-side SL handles risk.
                if not pos.profit_floor_armed and current_pnl < 0:
                    continue

                # 1. Check full SL or TP3 completion. Guarded by the entry grace
                # window and valid levels: a zero/missing TP must never read as
                # "already hit" (mark >= 0 is always true for a long).
                if (
                    age_sec >= close_grace_sec
                    and float(pos.stop_loss or 0.0) > 0
                    and float(pos.tp3 or 0.0) > 0
                ):
                    sl_triggered = (mark <= pos.stop_loss) if is_long else (mark >= pos.stop_loss)
                    tp3_triggered = (mark >= pos.tp3) if is_long else (mark <= pos.tp3)
                else:
                    sl_triggered = tp3_triggered = False
                if sl_triggered or tp3_triggered:
                    reason = "TP3_HIT" if tp3_triggered else ("BREAKEVEN_STOP" if pos.breakeven_set else "SL_HIT")
                    await market_service.close_position_reduce_only(
                        exchange_id=pos.exchange,
                        symbol=pos.symbol,
                        direction=pos.direction,
                        qty=pos.remaining_qty,
                    )
                    self._forget_position(key, pos, now_ts=now, reason=reason)
                    events.append({"key": key, "action": "CLOSED", "reason": reason, "price": mark})
                    logger.info(f"[{key}] Position closed ({reason}) at {mark:.6f}")
                    continue

                # 2. Check TP1 / TP2 progression & lock fee-adjusted breakeven
                sl_candidate = pos.stop_loss
                tp1_reached = (mark >= pos.tp1) if is_long else (mark <= pos.tp1)
                if tp1_reached and not pos.tp1_hit:
                    pos.tp1_hit = True
                    closed_q = pos.quantity * pos.tp1_close_pct
                    pos.remaining_qty = max(0.0, pos.remaining_qty - closed_q)
                    if _strictly_tighter_sl(sl_candidate, pos.breakeven_price, pos.direction):
                        sl_candidate = pos.breakeven_price
                        pos.breakeven_set = True
                    events.append({"key": key, "action": "TP1_HIT", "price": mark, "new_sl": sl_candidate})

                tp2_reached = (mark >= pos.tp2) if is_long else (mark <= pos.tp2)
                if tp2_reached and not pos.tp2_hit:
                    pos.tp2_hit = True
                    closed_q = pos.quantity * pos.tp2_close_pct
                    pos.remaining_qty = max(0.0, pos.remaining_qty - closed_q)
                    if _strictly_tighter_sl(sl_candidate, pos.tp1, pos.direction):
                        sl_candidate = pos.tp1
                    events.append({"key": key, "action": "TP2_HIT", "price": mark, "new_sl": sl_candidate})

                # 3. Closed-candle 5m Trend-Reversal Protection (respecting post-entry grace window)
                age_sec = now - pos.opened_at_ts
                is_reversed, is_weakening, rev_reason = evaluate_5m_reversal(df_5m, pos.direction)
                gross_profit_pct = (
                    ((mark - pos.entry_price) / pos.entry_price)
                    if is_long
                    else ((pos.entry_price - mark) / pos.entry_price)
                )

                if age_sec >= grace_sec:
                    # Case A: 5m trend reverses while in net profit before TP2 -> capture profit immediately!
                    if is_reversed and not pos.tp2_hit and gross_profit_pct >= min_net_profit_pct:
                        close_res = await market_service.close_position_reduce_only(
                            exchange_id=pos.exchange,
                            symbol=pos.symbol,
                            direction=pos.direction,
                            qty=pos.remaining_qty,
                        )
                        self._forget_position(
                            key, pos, now_ts=now, reason=f"REVERSAL_PROFIT_CLOSE:{rev_reason}"
                        )
                        events.append(
                            {
                                "key": key,
                                "action": "REVERSAL_PROFIT_CLOSE",
                                "reason": rev_reason,
                                "price": mark,
                                "gross_profit_pct": gross_profit_pct,
                                "close_result": close_res,
                            }
                        )
                        logger.info(
                            f"[{key}] REVERSAL_PROFIT_CLOSE ({rev_reason}) at {mark:.6f} "
                            f"(+{gross_profit_pct*100:.2f}%)"
                        )
                        continue

                    # Case B: Post-TP1 and 5m direction weakens/reverses -> tighten 5m ATR trailing stop
                    if pos.tp1_hit and (is_weakening or is_reversed):
                        eff_atr = pos.atr_5m if pos.atr_5m > 0 else (pos.entry_price * 0.005)
                        trail_dist = max(eff_atr * self.settings.trailing_atr_mult_5m, mark * round_trip_cost_pct)
                        trail_px = (mark - trail_dist) if is_long else (mark + trail_dist)
                        # Ensure trail_px stays on valid side of mark and at least breakeven
                        if is_long:
                            trail_px = min(max(trail_px, pos.breakeven_price), mark * 0.999)
                        else:
                            trail_px = max(min(trail_px, pos.breakeven_price), mark * 1.001)
                        if _strictly_tighter_sl(sl_candidate, trail_px, pos.direction):
                            sl_candidate = trail_px
                            events.append(
                                {
                                    "key": key,
                                    "action": "POST_TP1_REVERSAL_TIGHTEN",
                                    "reason": rev_reason,
                                    "new_sl": sl_candidate,
                                }
                            )

                # 4. Sync tightened SL on exchange (reduceOnly=True)
                if sl_candidate != pos.stop_loss and _strictly_tighter_sl(pos.stop_loss, sl_candidate, pos.direction):
                    new_oid = await market_service.update_stop_loss_reduce_only(
                        exchange_id=pos.exchange,
                        symbol=pos.symbol,
                        direction=pos.direction,
                        remaining_qty=pos.remaining_qty,
                        new_sl_price=sl_candidate,
                        prev_sl_order_id=pos.sl_order_id,
                    )
                    pos.stop_loss = sl_candidate
                    if new_oid:
                        pos.sl_order_id = new_oid
                    logger.info(f"[{key}] Tightened reduceOnly SL -> {sl_candidate:.6f}")

            except Exception as e:
                logger.error(f"Error monitoring position {key}: {e}")

        return events

    # ------------------------------------------------------------------
    # Cross-broker live sync (runs at the start of every cycle)
    # ------------------------------------------------------------------

    async def sync_live_positions(
        self,
        market_service: Any,
        now_ts: float | None = None,
        *,
        protect_missing_orders: bool | None = None,
        sync_grace_seconds: float = 45.0,
    ) -> dict[str, Any]:
        """Reconcile local state with live positions on binance/bybit/okx.

        - Registers any live position the engine has not seen yet (including
          ``WEBHOOK`` positions opened by the execution receiver).
        - Restores the persisted ``peak_pnl_usdt`` so restarts never disarm the
          ``$0.80`` floor.
        - Attaches a missing exchange-side TP/SL leg.
        - Purges local locks/state the moment a position disappears on the
          exchange so a slot is immediately available for new trades.
        """
        now = now_ts if now_ts is not None else time.time()
        fetch = getattr(market_service, "fetch_open_positions", None)
        if fetch is None:
            return {"live": 0, "registered": 0, "purged": 0, "protected": 0}

        # Track brokers whose position read failed. An auth/network error must
        # never be interpreted as "flat" – otherwise every locally tracked
        # position for that broker is purged as vanished and re-entered.
        failed_brokers: set[str] = set()
        try:
            try:
                live = await fetch(failures=failed_brokers)
            except TypeError:
                # Backwards-compatible with fetch implementations that do not
                # accept the optional failures out-param.
                live = await fetch()
        except Exception as exc:
            logger.warning(f"sync_live_positions fetch failed: {exc}")
            return {
                "live": 0,
                "registered": 0,
                "purged": 0,
                "protected": 0,
                "error": str(exc),
                "failed_brokers": sorted(failed_brokers),
            }
        if failed_brokers:
            # Exchange API keys live in tv-webhook-receiver; fall back to ReceiverGateway
            # so PositionMonitorService stays synced without logging POSITION_SYNC_DEGRADED.
            try:
                from services.live_position_guardian import ReceiverGateway

                gw_positions = await ReceiverGateway().list_live_positions()
                if isinstance(gw_positions, list):
                    existing_keys = {
                        (
                            str(p.get("broker") or "").lower(),
                            str(p.get("symbol") or "").upper(),
                            str(p.get("side") or "").upper(),
                        )
                        for p in (live or [])
                    }
                    for gp in gw_positions:
                        gb = str(gp.get("broker") or "").lower()
                        gs = str(gp.get("symbol") or "").upper()
                        gside = str(gp.get("side") or "").upper()
                        if gb in failed_brokers and (gb, gs, gside) not in existing_keys:
                            live.append(gp)
                            existing_keys.add((gb, gs, gside))
                    failed_brokers.clear()
            except Exception as gw_exc:
                logger.debug("ReceiverGateway fallback in sync_live_positions failed: %s", gw_exc)

        if failed_brokers:
            logger.warning(
                "POSITION_SYNC_DEGRADED | broker position read failed for %s; "
                "purge suppressed for those brokers",
                ",".join(sorted(failed_brokers)),
            )

        protect = (
            bool(getattr(self.settings, "protect_missing_tp_sl", True))
            if protect_missing_orders is None
            else protect_missing_orders
        )
        store = self.get_store()
        live_keys: set[str] = set()
        registered = 0
        protected = 0

        for lp in live:
            broker = str(lp.get("broker") or "").lower()
            symbol = str(lp.get("symbol") or "")
            if not broker or not symbol:
                continue
            key = f"{broker}:{symbol}"
            live_keys.add(key)
            if _is_strategy_d_owned(lp, broker, symbol):
                continue
            side = str(lp.get("side") or "").lower()
            entry = float(lp.get("entry_price") or 0.0)
            qty = float(lp.get("qty") or 0.0)
            if entry <= 0 or qty <= 0:
                continue

            pos = self._positions.get(key)
            if pos is None:
                is_long = side == "long"
                lev_live = float(lp.get("leverage") or getattr(self.settings, "target_leverage", 8) or 8)
                try:
                    levels = compute_roi_levels(
                        entry,
                        side or "long",
                        lev_live,
                        sl_roi_pct=float(getattr(self.settings, "sl_roi_pct", SL_ROI_PCT)),
                        tp1_roi_pct=float(getattr(self.settings, "tp1_roi_pct", TP1_ROI_PCT)),
                        tp2_roi_pct=float(getattr(self.settings, "tp2_roi_pct", TP2_ROI_PCT)),
                    )
                    default_sl, level_tp1, level_tp2, level_tp3 = (
                        levels.sl, levels.tp1, levels.tp2, levels.tp2,
                    )
                except Exception:
                    default_sl = entry * (1 - DEFAULT_SL_PCT) if is_long else entry * (1 + DEFAULT_SL_PCT)
                    level_tp = entry * (1 + DEFAULT_TP_PCT) if is_long else entry * (1 - DEFAULT_TP_PCT)
                    level_tp1 = level_tp2 = level_tp3 = level_tp
                sl = float(lp.get("stop_loss") or 0.0) or default_sl
                live_tp = float(lp.get("take_profit") or 0.0)
                tp = live_tp if live_tp > 0 else level_tp1
                tp2 = level_tp2
                tp3 = level_tp3
                pos = TrackedPosition(
                    thread_id=f"live:{broker}:{symbol}",
                    exchange=broker,
                    symbol=symbol,
                    perp_ticker=str(lp.get("perp_ticker") or _normalize_symbol(symbol)),
                    direction=side or "long",
                    entry_price=entry,
                    quantity=qty,
                    remaining_qty=qty,
                    stop_loss=sl,
                    initial_sl=sl,
                    breakeven_price=entry,
                    tp1=tp,
                    tp2=tp2,
                    tp3=tp3,
                    leverage=lev_live,
                    live_confirmed=True,
                    last_seen_ts=now,
                )
                record = store.get(broker, symbol, side, entry)
                if record:
                    pos.peak_pnl_usdt = float(record["peak_pnl_usdt"])
                    pos.profit_floor_armed = bool(record["armed"])
                self._positions[key] = pos
                registered += 1
                logger.info(
                    f"Live position synced [{key}] {side.upper()} qty={qty:.6f} "
                    f"entry={entry:.6f} peak=${pos.peak_pnl_usdt:.2f} armed={pos.profit_floor_armed}"
                )
            else:
                if qty > 0:
                    pos.remaining_qty = qty
                    pos.quantity = max(pos.quantity, qty)
                if float(lp.get("stop_loss") or 0.0) > 0:
                    pos.stop_loss = float(lp["stop_loss"])
                if float(lp.get("take_profit") or 0.0) > 0:
                    pos.tp1 = float(lp["take_profit"])
                pos.live_confirmed = True
                pos.last_seen_ts = now

            # Track live unrealized PnL for the negative-PnL standby rule.
            mark = float(lp.get("mark_price") or entry or 0.0)
            pos.last_mark_price = mark
            if "unrealized_pnl" in lp and lp.get("unrealized_pnl") is not None:
                live_pnl = float(lp.get("unrealized_pnl") or 0.0)
            else:
                live_pnl = (mark - entry) * qty if side == "long" else (entry - mark) * qty
            pos.last_pnl_usdt = live_pnl
            standby_min_loss = max(
                float(getattr(self.settings, "negative_pnl_standby_min_usdt", 1.0) or 0.0),
                0.001 * abs(entry * qty),
            )
            if live_pnl <= -standby_min_loss:
                self.set_symbol_standby(
                    pos.perp_ticker or symbol,
                    reason="negative_unrealized_pnl",
                    now_ts=now,
                )

            if protect and not _is_strategy_d_owned(lp, broker, symbol):
                has_sl = float(lp.get("stop_loss") or 0.0) > 0 or bool(pos.sl_order_id)
                has_tp = (
                    float(lp.get("take_profit") or 0.0) > 0
                    or int(lp.get("tp_count") or 0) > 0
                    or bool(pos.tp_order_ids)
                )
                if has_sl and has_tp:
                    self._protective_retry_after.pop(key, None)
                elif now >= float(self._protective_retry_after.get(key, 0.0)):
                    try:
                        if await self._ensure_protective_orders(market_service, lp, pos):
                            protected += 1
                            self._protective_retry_after.pop(key, None)
                        else:
                            # Retry at most once per minute; avoids hammering the
                            # exchange when a broker rejects reduceOnly brackets.
                            self._protective_retry_after[key] = now + 60.0
                    except Exception as exc:
                        self._protective_retry_after[key] = now + 60.0
                        logger.warning(f"Protective order check failed for {key}: {exc}")

        # Purge positions that vanished from the exchange (SL/TP/manual close).
        purged = 0
        for key, pos in list(self._positions.items()):
            if key in live_keys:
                continue
            # A broker we could not read is NOT evidence the position closed.
            if str(pos.exchange).lower() in failed_brokers:
                continue
            # Grace period for positions just registered after dispatch but not
            # yet visible in the exchange snapshot.
            if now - float(pos.opened_at_ts) < sync_grace_seconds:
                continue
            self._record_stop_hit_if_any(pos)
            self._forget_position(key, pos, now_ts=now, reason="vanished_on_exchange")
            purged += 1

        if purged:
            logger.info(
                f"Live sync purged {purged} closed position(s); slots freed, "
                f"per-symbol cooldown applied"
            )
        return {
            "live": len(live_keys),
            "registered": registered,
            "purged": purged,
            "protected": protected,
            "positions": live,
            "failed_brokers": sorted(failed_brokers),
        }

    async def reconcile_roi_levels(
        self,
        market_service: Any,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """One-time diagnostic: compare live SL/TP against exact 8/12/14 ROI levels.

        Non-destructive: logs mismatches and returns the expected vs actual
        levels. New/repaired positions are placed with the exact ROI levels by
        ``_ensure_protective_orders`` and the receiver's strict guard.
        """
        fetch = getattr(market_service, "fetch_open_positions", None)
        if fetch is None:
            return []
        try:
            live = await fetch()
        except Exception as exc:
            logger.warning(f"reconcile_roi_levels fetch failed: {exc}")
            return []
        results: list[dict[str, Any]] = []
        for lp in live:
            broker = str(lp.get("broker") or "").lower()
            symbol = str(lp.get("symbol") or "")
            entry = float(lp.get("entry_price") or 0.0)
            lev = float(lp.get("leverage") or getattr(self.settings, "target_leverage", 5) or 5)
            side = str(lp.get("side") or "long")
            if not broker or not symbol or entry <= 0:
                continue
            if _is_strategy_d_owned(lp, broker, symbol):
                continue
            try:
                levels = compute_roi_levels(
                    entry,
                    side,
                    lev,
                    sl_roi_pct=float(getattr(self.settings, "sl_roi_pct", SL_ROI_PCT)),
                    tp1_roi_pct=float(getattr(self.settings, "tp1_roi_pct", TP1_ROI_PCT)),
                    tp2_roi_pct=float(getattr(self.settings, "tp2_roi_pct", TP2_ROI_PCT)),
                )
            except Exception:
                continue
            actual_sl = float(lp.get("stop_loss") or 0.0)
            actual_tp = float(lp.get("take_profit") or 0.0)
            sl_ok = actual_sl > 0 and abs(actual_sl - levels.sl) <= max(entry * 1e-5, 1e-9)
            tp_ok = actual_tp > 0 and abs(actual_tp - levels.tp1) <= max(entry * 1e-5, 1e-9)
            results.append(
                {
                    "broker": broker,
                    "symbol": symbol,
                    "side": side,
                    "entry_price": entry,
                    "leverage": lev,
                    "expected_sl": levels.sl,
                    "expected_tp1": levels.tp1,
                    "expected_tp2": levels.tp2,
                    "actual_sl": actual_sl,
                    "actual_tp1": actual_tp,
                    "match": bool(sl_ok and tp_ok),
                }
            )
            if not (sl_ok and tp_ok):
                logger.warning(
                    f"ROI_RECONCILE_MISMATCH | {broker.upper()} | {symbol} | {side.upper()} {lev:g}x | "
                    f"expected SL={levels.sl:.8g} TP1={levels.tp1:.8g} TP2={levels.tp2:.8g} | "
                    f"actual SL={actual_sl:.8g} TP1={actual_tp:.8g} | "
                    f"reason={'SL/TP differ from 8%/12%/14% ROI'}"
                )
        return results

    async def _ensure_protective_orders(
        self,
        market_service: Any,
        lp: dict[str, Any],
        pos: TrackedPosition,
    ) -> bool:
        """Attach a missing reduceOnly SL/TP leg to a live position."""
        broker = pos.exchange
        if _is_strategy_d_owned(lp, broker, pos.symbol):
            return False
        # OKX native brackets are placed/verified by the execution receiver
        # (posSide-aware); the generic ccxt reduceOnly path is rejected there.
        if str(broker).lower() == "okx":
            return False
        entry = float(pos.entry_price or lp.get("entry_price") or 0.0)
        if entry <= 0:
            return False
        is_long = pos.direction == "long"
        has_sl = float(lp.get("stop_loss") or 0.0) > 0 or bool(pos.sl_order_id)
        has_tp = (
            float(lp.get("take_profit") or 0.0) > 0
            or int(lp.get("tp_count") or 0) > 0
            or bool(pos.tp_order_ids)
        )
        if has_sl and has_tp:
            return False

        # Deterministic ROI fallbacks: 8% ROI SL, 12% ROI TP1, 14% ROI TP2.
        lev = float(
            pos.leverage
            or lp.get("leverage")
            or getattr(self.settings, "target_leverage", 5)
            or 10
        )
        try:
            levels = compute_roi_levels(
                entry,
                pos.direction,
                lev,
                sl_roi_pct=float(getattr(self.settings, "sl_roi_pct", SL_ROI_PCT)),
                tp1_roi_pct=float(getattr(self.settings, "tp1_roi_pct", TP1_ROI_PCT)),
                tp2_roi_pct=float(getattr(self.settings, "tp2_roi_pct", TP2_ROI_PCT)),
            )
            if levels.sl_price_pct >= (0.90 / max(1.0, lev)):
                raise ValueError(
                    f"SL distance {levels.sl_price_pct:.4f} not strictly tighter than isolated liq distance"
                )
        except Exception as exc:
            logger.warning(f"ROI level repair skipped for {broker}:{pos.symbol}: {exc}")
            return False
        sl_price = float(pos.stop_loss or 0.0) if has_sl else levels.sl
        tp_levels = [
            {"tier": "TP1", "price": levels.tp1, "close_pct": 0.5},
            {"tier": "TP2", "price": levels.tp2, "close_pct": 0.5},
        ]
        res = await market_service.place_protective_orders(
            exchange_id=broker,
            symbol=pos.symbol,
            direction=pos.direction,
            total_qty=pos.remaining_qty,
            sl_price=sl_price,
            tp_levels=tp_levels,
            place_sl=not has_sl,
            place_tp=not has_tp,
        )
        if res.get("sl_order_id"):
            pos.sl_order_id = str(res["sl_order_id"])
        if res.get("tp_order_ids"):
            pos.tp_order_ids = [str(x) for x in res["tp_order_ids"]]
        placed_any = bool(res.get("sl_order_id") or res.get("tp_order_ids"))
        if not placed_any:
            logger.warning(
                f"Protective order repair failed [{broker}:{pos.symbol}] "
                f"(exchange rejected reduceOnly brackets); retrying in 60s"
            )
            return False
        if not has_sl:
            pos.stop_loss = sl_price
        if not has_tp:
            pos.tp1 = levels.tp1
            pos.tp2 = levels.tp2
            pos.tp3 = levels.tp2
        logger.info(
            f"Protective orders attached [{broker}:{pos.symbol}] "
            f"place_sl={not has_sl} place_tp={not has_tp} "
            f"SL={sl_price:.8g} TP1={levels.tp1:.8g} TP2={levels.tp2:.8g} lev={lev:g}x"
        )
        return True

    # ------------------------------------------------------------------
    # Fast $0.80 profit-floor monitor (run every ~1s across all brokers)
    # ------------------------------------------------------------------

    async def monitor_profit_floor(
        self,
        market_service: Any,
        now_ts: float | None = None,
        live_positions: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate the persistent high-water-mark profit floor for every live position.

        Rule A: while ``current_pnl >= floor`` keep riding (do not force-close).
        Rule B: once ``peak >= floor`` (armed), any dip below ``floor`` closes
        immediately with ``reduceOnly=True`` and cancels leftover TP/SL orders.
        Rule C: positions that never reached the floor are never closed here.
        """
        now = now_ts if now_ts is not None else time.time()
        if live_positions is not None:
            live = live_positions
        else:
            fetch = getattr(market_service, "fetch_open_positions", None)
            if fetch is None:
                return []
            try:
                live = await fetch()
            except Exception as exc:
                logger.warning(f"monitor_profit_floor fetch failed: {exc}")
                return []

        floor = float(getattr(self.settings, "profit_floor_usdt", 0.80))
        use_net = bool(getattr(self.settings, "use_net_pnl", True))
        fee_rate = float(getattr(self.settings, "taker_fee_rate", 0.00055))
        cooldown = float(getattr(self.settings, "post_profit_floor_cooldown_seconds", 180))
        store = self.get_store()
        events: list[dict[str, Any]] = []
        live_keys: set[str] = set()

        for lp in live:
            broker = str(lp.get("broker") or "").lower()
            symbol = str(lp.get("symbol") or "")
            side = str(lp.get("side") or "").lower()
            qty = float(lp.get("qty") or 0.0)
            entry = float(lp.get("entry_price") or 0.0)
            mark = float(lp.get("mark_price") or entry or 0.0)
            if not broker or not symbol or qty <= 0 or entry <= 0:
                continue
            key = f"{broker}:{symbol}"
            live_keys.add(key)
            if _is_strategy_d_owned(lp, broker, symbol):
                continue

            is_long = side == "long"
            if "unrealized_pnl" in lp and lp.get("unrealized_pnl") is not None:
                gross = float(lp.get("unrealized_pnl") or 0.0)
            else:
                gross = (mark - entry) * qty if is_long else (entry - mark) * qty
            exit_fee = mark * qty * fee_rate if use_net else 0.0
            current_pnl = gross - exit_fee

            pos = self._positions.get(key)
            record = store.get(broker, symbol, side, entry)
            persisted_peak = float(record["peak_pnl_usdt"]) if record else 0.0
            memory_peak = float(pos.peak_pnl_usdt) if pos else 0.0
            peak = max(persisted_peak, memory_peak, current_pnl)
            armed = peak >= floor or bool(record and record["armed"])
            store.upsert(broker, symbol, side, entry, peak, armed)
            if pos is not None:
                pos.peak_pnl_usdt = peak
                pos.profit_floor_armed = armed
                pos.last_seen_ts = now
                pos.last_pnl_usdt = current_pnl
            standby_min_loss = max(
                float(getattr(self.settings, "negative_pnl_standby_min_usdt", 1.0) or 0.0),
                0.001 * abs(entry * qty),
            )
            if current_pnl <= -standby_min_loss:
                # Negative unrealized PnL beyond entry spread: arm the 1-hour
                # standby. Never close an unarmed loser here — the exchange SL
                # owns the risk.
                self.set_symbol_standby(
                    lp.get("perp_ticker") or symbol,
                    reason="negative_unrealized_pnl",
                    now_ts=now,
                )

            if not (armed and current_pnl < floor):
                continue

            if key in self._closing:
                continue
            self._closing.add(key)
            close_res = await market_service.close_position_reduce_only(
                exchange_id=broker,
                symbol=symbol,
                direction=side,
                qty=qty,
            )
            if pos is not None:
                self._forget_position(
                    key,
                    pos,
                    now_ts=now,
                    cooldown_seconds=cooldown,
                    reason="PROFIT_FLOOR_BREACH",
                )
            else:
                store.delete(broker, symbol, side, entry)
                self._cooldown_until[_normalize_symbol(lp.get("perp_ticker") or symbol)] = now + cooldown
                self._closing.discard(key)
            logger.info(
                f"PROFIT_FLOOR_CLOSE | {broker.upper()} | {lp.get('perp_ticker') or symbol} | "
                f"Peak=${peak:.2f} -> Current=${current_pnl:.2f}"
            )
            events.append(
                {
                    "key": key,
                    "action": "CLOSED",
                    "reason": "PROFIT_FLOOR_BREACH",
                    "broker": broker,
                    "symbol": symbol,
                    "peak_pnl_usdt": peak,
                    "current_pnl_usdt": current_pnl,
                    "close_result": close_res,
                }
            )

        # Purge vanished positions so their locks never stall new entries.
        for key, pos in list(self._positions.items()):
            if key in live_keys:
                continue
            if now - float(pos.opened_at_ts) < 45.0:
                continue
            self._forget_position(key, pos, now_ts=now, reason="vanished_on_exchange")

        return events


_position_monitor: PositionMonitorService | None = None


def get_position_monitor() -> PositionMonitorService:
    global _position_monitor
    if _position_monitor is None:
        _position_monitor = PositionMonitorService()
    return _position_monitor
