"""5-Minute (5m) open-position monitor with trend-reversal profit protection and SL/TP tier sync."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import time
from typing import Any

from config.settings import get_settings
from services.strategy_service import evaluate_5m_reversal

logger = logging.getLogger(__name__)


def _strictly_tighter_sl(current_sl: float, candidate_sl: float, direction: str) -> bool:
    if current_sl <= 0:
        return True
    if direction == "long":
        return candidate_sl > current_sl
    return candidate_sl < current_sl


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
    tp1_close_pct: float = 0.45
    tp2_close_pct: float = 0.30
    tp3_close_pct: float = 0.25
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


class PositionMonitorService:
    """
    Monitors active perpetual positions on closed 5m candles:
    - Respects post-entry grace window (`reversal_grace_seconds`) so fill tick noise is ignored.
    - Captures profit immediately (`REVERSAL_PROFIT_CLOSE`, reduceOnly=True) if 5m trend reverses
      while in net profit above round-trip fees + spread before distant TPs are reached.
    - Moves SL to fee-buffered breakeven once TP1 hits, and tightens trailing SL if 5m weakens.
    """

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self._positions: dict[str, TrackedPosition] = {}
        # symbol -> epoch seconds until which re-entry is blocked after a
        # profit-floor close (POST_PROFIT_FLOOR_COOLDOWN_SECONDS).
        self._cooldown_until: dict[str, float] = {}

    def is_symbol_in_cooldown(self, symbol: str, now_ts: float | None = None) -> bool:
        now = now_ts if now_ts is not None else time.time()
        return self._cooldown_until.get(symbol, 0.0) > now

    def remaining_cooldown(self, symbol: str, now_ts: float | None = None) -> float:
        now = now_ts if now_ts is not None else time.time()
        return max(0.0, self._cooldown_until.get(symbol, 0.0) - now)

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

                mark = float(df_5m["close"].iloc[-1])
                is_long = pos.direction == "long"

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
                if pos.profit_floor_armed and current_pnl < profit_floor:
                    await market_service.close_position_reduce_only(
                        exchange_id=pos.exchange,
                        symbol=pos.symbol,
                        direction=pos.direction,
                        qty=pos.remaining_qty,
                    )
                    self._positions.pop(key, None)
                    cooldown = float(getattr(self.settings, "post_profit_floor_cooldown_seconds", 180))
                    self._cooldown_until[pos.symbol] = now + cooldown
                    events.append(
                        {
                            "key": key,
                            "action": "CLOSED",
                            "reason": "PROFIT_FLOOR_BREACH",
                            "price": mark,
                            "peak_pnl_usdt": pos.peak_pnl_usdt,
                            "current_pnl_usdt": current_pnl,
                        }
                    )
                    logger.info(
                        f"[{key}] PROFIT_FLOOR_BREACH at {mark:.6f} "
                        f"(peak={pos.peak_pnl_usdt:+.4f} -> now={current_pnl:+.4f} USDT); "
                        f"closed reduce_only, cooldown={cooldown:.0f}s"
                    )
                    continue

                # 1. Check full SL or TP3 completion
                sl_triggered = (mark <= pos.stop_loss) if is_long else (mark >= pos.stop_loss)
                tp3_triggered = (mark >= pos.tp3) if is_long else (mark <= pos.tp3)
                if sl_triggered or tp3_triggered:
                    reason = "TP3_HIT" if tp3_triggered else ("BREAKEVEN_STOP" if pos.breakeven_set else "SL_HIT")
                    await market_service.close_position_reduce_only(
                        exchange_id=pos.exchange,
                        symbol=pos.symbol,
                        direction=pos.direction,
                        qty=pos.remaining_qty,
                    )
                    self._positions.pop(key, None)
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
                        self._positions.pop(key, None)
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


_position_monitor: PositionMonitorService | None = None


def get_position_monitor() -> PositionMonitorService:
    global _position_monitor
    if _position_monitor is None:
        _position_monitor = PositionMonitorService()
    return _position_monitor
