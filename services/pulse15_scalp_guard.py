"""Modular, hot-swappable ``Pulse15_Scalp_Guard`` 15m perpetual futures scalping strategy.

All parameters are loaded from ``config_json`` in ``data/strategy_brain.sqlite``
(falling back to conservative defaults). Provides standard lifecycle methods:
  * ``evaluate_entry(...)`` / ``on_bar(...)``
  * ``evaluate_exit(...)`` / ``on_tick(...)``
  * Sizing, structure-aware SL, TP1/TP2, break-even, trailing, stagnation/max-duration
    timers, and candle-close opposing ChoCH reversal guard.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

try:
    from loguru import logger
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

UTC3_TZ = timezone(timedelta(hours=3))

# Explicit exit reason codes
EXIT_TP1 = "TP1"
EXIT_TP2 = "TP2"
EXIT_SL_INITIAL = "SL_INITIAL"
EXIT_BREAK_EVEN = "BREAK_EVEN"
EXIT_TRAILING_STOP = "TRAILING_STOP"
EXIT_TIMER_STAGNATION = "TIMER_STAGNATION"
EXIT_TIMER_MAX_DURATION = "TIMER_MAX_DURATION"
EXIT_CHOCH_REVERSAL = "CHOCH_REVERSAL"
EXIT_TIMED_POSITIVE_PNL = "TIMED_POSITIVE_PNL_EXIT"

ALL_EXIT_REASONS = frozenset(
    {
        EXIT_TP1,
        EXIT_TP2,
        EXIT_SL_INITIAL,
        EXIT_BREAK_EVEN,
        EXIT_TRAILING_STOP,
        EXIT_TIMER_STAGNATION,
        EXIT_TIMER_MAX_DURATION,
        EXIT_CHOCH_REVERSAL,
        EXIT_TIMED_POSITIVE_PNL,
    }
)


def _now_utc3_str(now_utc: datetime | None = None) -> str:
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(UTC3_TZ).strftime("%Y-%m-%d %H:%M:%S+03:00")


def _norm_side(side: str | None) -> str:
    s = str(side or "").strip().upper()
    if s in {"LONG", "BUY", "BULL", "BULLISH"}:
        return "LONG"
    if s in {"SHORT", "SELL", "BEAR", "BEARISH"}:
        return "SHORT"
    return ""


@dataclass(frozen=True)
class Pulse15Config:
    leverage: int = 5
    margin_mode: str = "isolated"
    margin_usdt: float = 20.0
    max_balance_margin_fraction: float = 0.35
    prefer_limit_orders: bool = True
    post_only_entries: bool = True
    allow_market_fallback: bool = True
    maker_fee_rate: float = 0.0002
    taker_fee_rate: float = 0.0005

    allow_counter_htf: bool = False
    counter_htf_min_volume_ratio: float = 1.8
    counter_htf_min_momentum_score: float = 0.80

    min_atr_pct: float = 0.0035
    max_atr_pct: float = 0.045
    min_volume_ratio: float = 1.20
    min_momentum_score: float = 0.55
    max_extension_atr: float = 2.2

    min_sl_roi: float = 0.05
    max_sl_roi: float = 0.06
    sl_structure_buffer_pct: float = 0.001

    tp1_roi: float = 0.09
    tp1_close_pct: float = 0.50
    tp2_roi: float = 0.15
    tp2_close_pct: float = 0.50

    be_activation_roi: float = 0.06
    be_after_tp1: bool = True
    be_fee_buffer_roi: float = 0.006

    trailing_activation_roi: float = 0.08
    trailing_after_tp1: bool = True
    trailing_step_roi: float = 0.03

    max_stagnation_bars: int = 5
    max_stagnation_minutes: int = 75
    stagnation_min_roi: float = 0.04
    max_bars_in_trade: int = 8
    max_minutes_in_trade: int = 120

    choch_require_close: bool = True
    choch_cut_drawdown_roi: float = -0.015

    timed_positive_exit_enabled: bool = False
    timed_positive_max_minutes: float = 45.0
    timed_positive_max_bars: int = 3
    timed_positive_min_pnl_usdt: float = 0.05

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Pulse15Config":
        if not isinstance(raw, dict):
            return cls()
        kwargs: dict[str, Any] = {}
        for field_name, field_obj in cls.__dataclass_fields__.items():
            if field_name not in raw or raw[field_name] is None:
                continue
            val = raw[field_name]
            default_val = field_obj.default
            try:
                if isinstance(default_val, bool):
                    kwargs[field_name] = bool(val)
                elif isinstance(default_val, int):
                    kwargs[field_name] = int(val)
                elif isinstance(default_val, float):
                    kwargs[field_name] = float(val)
                else:
                    kwargs[field_name] = str(val)
            except (TypeError, ValueError):
                continue
        return cls(**kwargs)


class Pulse15ScalpGuardStrategy:
    """Self-contained 15m scalping strategy with timer and candle-close ChoCH guards."""

    strategy_id = "pulse15_scalp_guard"
    display_name = "Pulse15_Scalp_Guard"

    def __init__(self, config: dict[str, Any] | Pulse15Config | None = None) -> None:
        if isinstance(config, Pulse15Config):
            self.cfg = config
        else:
            self.cfg = Pulse15Config.from_dict(config)

    @classmethod
    def from_brain_db(cls, brain_db: Any | None = None) -> "Pulse15ScalpGuardStrategy":
        from services.strategy_brain_db import PULSE15_STRATEGY_ID, get_strategy_brain_db

        db = brain_db or get_strategy_brain_db()
        row = db.get_strategy(PULSE15_STRATEGY_ID)
        cfg = (row or {}).get("config") if isinstance(row, dict) else None
        return cls(cfg)

    def round_trip_fee_roi(self, *, maker_entry: bool = True, maker_exit: bool = True) -> float:
        """Estimate round-trip fee impact in ROI terms at configured leverage."""
        entry_fee = self.cfg.maker_fee_rate if maker_entry else self.cfg.taker_fee_rate
        exit_fee = self.cfg.maker_fee_rate if maker_exit else self.cfg.taker_fee_rate
        return (entry_fee + exit_fee) * float(self.cfg.leverage)

    def compute_position_sizing(
        self,
        *,
        entry_price: float,
        available_balance_usdt: float,
        max_margin_cap_usdt: float | None = None,
    ) -> dict[str, Any]:
        """Compute conservative fixed-leverage sizing without ever escalating leverage."""
        if entry_price <= 0 or available_balance_usdt <= 0:
            return {
                "approved": False,
                "reason": "invalid_price_or_balance",
                "leverage": self.cfg.leverage,
                "margin_usdt": 0.0,
                "notional_usdt": 0.0,
                "qty": 0.0,
            }
        bal_cap = float(available_balance_usdt) * float(self.cfg.max_balance_margin_fraction)
        cap = min(float(self.cfg.margin_usdt), bal_cap)
        if max_margin_cap_usdt is not None and max_margin_cap_usdt > 0:
            cap = min(cap, float(max_margin_cap_usdt))
        if cap < 1.0:
            return {
                "approved": False,
                "reason": "insufficient_available_margin",
                "leverage": self.cfg.leverage,
                "margin_usdt": 0.0,
                "notional_usdt": 0.0,
                "qty": 0.0,
            }
        # Never escalate leverage to compensate for smaller margin.
        lev = int(self.cfg.leverage)
        notional = cap * lev
        qty = notional / float(entry_price)
        return {
            "approved": True,
            "reason": "OK",
            "leverage": lev,
            "margin_mode": self.cfg.margin_mode,
            "margin_usdt": round(cap, 4),
            "notional_usdt": round(notional, 4),
            "qty": qty,
            "entry_order_type": "LIMIT" if self.cfg.prefer_limit_orders else "MARKET",
            "post_only": bool(self.cfg.prefer_limit_orders and self.cfg.post_only_entries),
            "allow_market_fallback": bool(self.cfg.allow_market_fallback),
        }

    def compute_sl_tp_levels(
        self,
        *,
        side: str,
        entry_price: float,
        structure_swing_price: float | None = None,
    ) -> dict[str, Any]:
        """Compute structure-aware initial SL and fee-aware TP1/TP2 prices."""
        side_norm = _norm_side(side)
        if side_norm not in {"LONG", "SHORT"} or entry_price <= 0:
            return {"approved": False, "reason": "invalid_side_or_entry"}

        lev = float(self.cfg.leverage)
        buf = float(self.cfg.sl_structure_buffer_pct)
        if structure_swing_price is not None and structure_swing_price > 0:
            if side_norm == "LONG":
                raw_sl = float(structure_swing_price) * (1.0 - buf)
                sl_dist_pct = (entry_price - raw_sl) / entry_price
            else:
                raw_sl = float(structure_swing_price) * (1.0 + buf)
                sl_dist_pct = (raw_sl - entry_price) / entry_price
            if sl_dist_pct <= 0:
                return {"approved": False, "reason": "invalid_structural_sl_side"}
            sl_roi = sl_dist_pct * lev
            if sl_roi > float(self.cfg.max_sl_roi):
                return {
                    "approved": False,
                    "reason": "structural_sl_exceeds_max_risk",
                    "required_sl_roi": round(sl_roi, 4),
                    "max_sl_roi": float(self.cfg.max_sl_roi),
                }
            # Enforce minimum breathing room so noise doesn't instantly stop us out
            effective_sl_roi = max(sl_roi, float(self.cfg.min_sl_roi))
        else:
            effective_sl_roi = float(self.cfg.max_sl_roi)

        sl_move = effective_sl_roi / lev
        fee_roi = self.round_trip_fee_roi(
            maker_entry=self.cfg.prefer_limit_orders,
            maker_exit=self.cfg.prefer_limit_orders,
        )
        # Ensure TP1/TP2 net ROI clears target + round-trip fees
        tp1_move = (float(self.cfg.tp1_roi) + fee_roi) / lev
        tp2_move = (float(self.cfg.tp2_roi) + fee_roi) / lev

        if side_norm == "LONG":
            sl_price = entry_price * (1.0 - sl_move)
            tp1_price = entry_price * (1.0 + tp1_move)
            tp2_price = entry_price * (1.0 + tp2_move)
        else:
            sl_price = entry_price * (1.0 + sl_move)
            tp1_price = entry_price * (1.0 - tp1_move)
            tp2_price = entry_price * (1.0 - tp2_move)

        return {
            "approved": True,
            "reason": "OK",
            "sl_price": sl_price,
            "sl_roi": round(effective_sl_roi, 4),
            "tp1_price": tp1_price,
            "tp1_roi": float(self.cfg.tp1_roi),
            "tp1_close_pct": float(self.cfg.tp1_close_pct),
            "tp2_price": tp2_price,
            "tp2_roi": float(self.cfg.tp2_roi),
            "tp2_close_pct": float(self.cfg.tp2_close_pct),
            "estimated_fee_roi": round(fee_roi, 5),
        }

    def compute_breakeven_price(self, *, side: str, entry_price: float) -> float:
        """Compute Break-Even SL price including round-trip fee buffer."""
        side_norm = _norm_side(side)
        fee_roi = max(
            float(self.cfg.be_fee_buffer_roi),
            self.round_trip_fee_roi(maker_entry=self.cfg.prefer_limit_orders, maker_exit=False),
        )
        move = fee_roi / float(self.cfg.leverage)
        if side_norm == "LONG":
            return entry_price * (1.0 + move)
        return entry_price * (1.0 - move)

    def evaluate_entry(
        self,
        *,
        symbol: str,
        side: str,
        entry_price: float,
        available_balance_usdt: float,
        htf_bias: str | None = None,
        atr_pct_15m: float = 0.0,
        volume_ratio_15m: float = 1.0,
        momentum_score: float = 0.0,
        extension_atr: float = 0.0,
        structure_swing_price: float | None = None,
        setup_type: str = "breakout",
        max_margin_cap_usdt: float | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Evaluate whether a 15m scalping setup satisfies all Pulse15_Scalp_Guard gates."""
        ts = _now_utc3_str(now_utc)
        side_norm = _norm_side(side)
        htf_norm = _norm_side(htf_bias)
        if side_norm not in {"LONG", "SHORT"}:
            return {"approved": False, "reason": "invalid_side", "timestamp_utc3": ts}

        # 1. HTF alignment gate
        is_counter_htf = bool(htf_norm and htf_norm != side_norm)
        if is_counter_htf:
            if not self.cfg.allow_counter_htf:
                return {"approved": False, "reason": "counter_htf_blocked", "timestamp_utc3": ts}
            if (
                volume_ratio_15m < float(self.cfg.counter_htf_min_volume_ratio)
                or momentum_score < float(self.cfg.counter_htf_min_momentum_score)
            ):
                return {"approved": False, "reason": "counter_htf_insufficient_momentum", "timestamp_utc3": ts}

        # 2. Volatility & momentum gate (reject dead chop and late exhausted legs)
        if atr_pct_15m < float(self.cfg.min_atr_pct):
            return {"approved": False, "reason": "low_atr_chop", "timestamp_utc3": ts}
        if atr_pct_15m > float(self.cfg.max_atr_pct):
            return {"approved": False, "reason": "extreme_atr_volatility", "timestamp_utc3": ts}
        if volume_ratio_15m < float(self.cfg.min_volume_ratio):
            return {"approved": False, "reason": "low_volume_confirmation", "timestamp_utc3": ts}
        if momentum_score < float(self.cfg.min_momentum_score):
            return {"approved": False, "reason": "weak_momentum_score", "timestamp_utc3": ts}
        if extension_atr > float(self.cfg.max_extension_atr):
            return {"approved": False, "reason": "exhausted_late_leg", "timestamp_utc3": ts}

        # 3. Structure-aware SL & fee-aware TP1/TP2
        levels = self.compute_sl_tp_levels(
            side=side_norm,
            entry_price=entry_price,
            structure_swing_price=structure_swing_price,
        )
        if not levels["approved"]:
            return {**levels, "timestamp_utc3": ts}

        # 4. Fixed-leverage conservative sizing
        sizing = self.compute_position_sizing(
            entry_price=entry_price,
            available_balance_usdt=available_balance_usdt,
            max_margin_cap_usdt=max_margin_cap_usdt,
        )
        if not sizing["approved"]:
            return {**sizing, "timestamp_utc3": ts}

        decision = {
            "approved": True,
            "reason": "OK",
            "strategy_id": self.strategy_id,
            "symbol": symbol,
            "side": side_norm,
            "setup_type": setup_type,
            "counter_htf": is_counter_htf,
            "entry_price": float(entry_price),
            "timestamp_utc3": ts,
            **sizing,
            **levels,
        }
        logger.info(
            "PULSE15_ENTRY_APPROVED | ts={} | symbol={} | side={} | lev={}x | margin=${:.2f} | sl={:.6g} | tp1={:.6g} | tp2={:.6g}",
            ts,
            symbol,
            side_norm,
            sizing["leverage"],
            sizing["margin_usdt"],
            levels["sl_price"],
            levels["tp1_price"],
            levels["tp2_price"],
        )
        return decision

    def evaluate_exit(
        self,
        *,
        symbol: str,
        side: str,
        entry_price: float,
        current_price: float,
        current_sl_price: float | None = None,
        tp1_filled: bool = False,
        peak_roi: float = 0.0,
        bars_in_trade: int = 0,
        minutes_in_trade: float = 0.0,
        unrealized_pnl_usdt: float | None = None,
        opposing_choch_detected: bool = False,
        is_candle_close: bool = True,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Evaluate exit / SL-management actions for an open 15m scalp position."""
        ts = _now_utc3_str(now_utc)
        side_norm = _norm_side(side)
        if side_norm not in {"LONG", "SHORT"} or entry_price <= 0 or current_price <= 0:
            return {"action": "HOLD", "exit_reason": None, "timestamp_utc3": ts}

        lev = float(self.cfg.leverage)
        raw_move = (
            (current_price - entry_price) / entry_price
            if side_norm == "LONG"
            else (entry_price - current_price) / entry_price
        )
        roi = raw_move * lev
        max_fav_roi = max(float(peak_roi), roi)

        # 1. Check stop-loss hit (initial, BE, or trailing)
        if current_sl_price is not None and current_sl_price > 0:
            sl_hit = (
                (side_norm == "LONG" and current_price <= current_sl_price)
                or (side_norm == "SHORT" and current_price >= current_sl_price)
            )
            if sl_hit:
                be_price = self.compute_breakeven_price(side=side_norm, entry_price=entry_price)
                if side_norm == "LONG":
                    if current_sl_price > be_price * 1.0001:
                        sl_reason = EXIT_TRAILING_STOP
                    elif current_sl_price >= entry_price:
                        sl_reason = EXIT_BREAK_EVEN
                    else:
                        sl_reason = EXIT_SL_INITIAL
                else:
                    if current_sl_price < be_price * 0.9999:
                        sl_reason = EXIT_TRAILING_STOP
                    elif current_sl_price <= entry_price:
                        sl_reason = EXIT_BREAK_EVEN
                    else:
                        sl_reason = EXIT_SL_INITIAL
                return {
                    "action": "CLOSE_FULL",
                    "close_pct": 1.0,
                    "exit_reason": sl_reason,
                    "order_type": "MARKET" if self.cfg.allow_market_fallback else "LIMIT",
                    "reduce_only": True,
                    "roi": round(roi, 5),
                    "timestamp_utc3": ts,
                }

        # 2. Check TP2 (full close of remaining runner)
        fee_roi = self.round_trip_fee_roi(
            maker_entry=self.cfg.prefer_limit_orders,
            maker_exit=self.cfg.prefer_limit_orders,
        )
        if roi >= float(self.cfg.tp2_roi) + fee_roi:
            return {
                "action": "CLOSE_FULL",
                "close_pct": 1.0,
                "exit_reason": EXIT_TP2,
                "order_type": "LIMIT" if self.cfg.prefer_limit_orders else "MARKET",
                "reduce_only": True,
                "roi": round(roi, 5),
                "timestamp_utc3": ts,
            }

        # 3. Check TP1 (partial scalp lock)
        if not tp1_filled and roi >= float(self.cfg.tp1_roi) + fee_roi:
            be_price = self.compute_breakeven_price(side=side_norm, entry_price=entry_price)
            return {
                "action": "CLOSE_PARTIAL",
                "close_pct": float(self.cfg.tp1_close_pct),
                "exit_reason": EXIT_TP1,
                "new_sl_price": be_price if self.cfg.be_after_tp1 else current_sl_price,
                "order_type": "LIMIT" if self.cfg.prefer_limit_orders else "MARKET",
                "reduce_only": True,
                "roi": round(roi, 5),
                "timestamp_utc3": ts,
            }

        # 3b. Timed Positive-PnL Exit Guard (dual AND condition: time >= threshold AND pnl > 0)
        if self.cfg.timed_positive_exit_enabled:
            est_pnl = (
                float(unrealized_pnl_usdt)
                if unrealized_pnl_usdt is not None
                else (roi * float(self.cfg.margin_usdt))
            )
            time_reached = (
                float(minutes_in_trade) >= float(self.cfg.timed_positive_max_minutes)
                or (int(self.cfg.timed_positive_max_bars) > 0 and int(bars_in_trade) >= int(self.cfg.timed_positive_max_bars))
            )
            if time_reached and est_pnl > 0.0 and est_pnl >= float(self.cfg.timed_positive_min_pnl_usdt):
                logger.info(
                    "TIMED_POSITIVE_EXIT | Strategy={} | LIVE | {} | Held={:.1f}m | PnL=+{:.4f} USDT | ts={}",
                    self.strategy_id,
                    symbol,
                    float(minutes_in_trade),
                    est_pnl,
                    ts,
                )
                return {
                    "action": "CLOSE_FULL",
                    "close_pct": 1.0,
                    "exit_reason": EXIT_TIMED_POSITIVE_PNL,
                    "order_type": "MARKET" if self.cfg.allow_market_fallback else "LIMIT",
                    "reduce_only": True,
                    "cancel_leftover_orders": True,
                    "roi": round(roi, 5),
                    "pnl_usdt": round(est_pnl, 6),
                    "timestamp_utc3": ts,
                }

        # 4. Hard Max Trade Duration cap (8 bars / 120 min)
        if (
            bars_in_trade >= int(self.cfg.max_bars_in_trade)
            or minutes_in_trade >= float(self.cfg.max_minutes_in_trade)
        ):
            return {
                "action": "CLOSE_FULL",
                "close_pct": 1.0,
                "exit_reason": EXIT_TIMER_MAX_DURATION,
                "order_type": "MARKET" if self.cfg.allow_market_fallback else "LIMIT",
                "reduce_only": True,
                "roi": round(roi, 5),
                "timestamp_utc3": ts,
            }

        # 5. Stagnation Timer (default 5 bars / 75 min without reaching +4.0% ROI)
        if (
            (
                bars_in_trade >= int(self.cfg.max_stagnation_bars)
                or minutes_in_trade >= float(self.cfg.max_stagnation_minutes)
            )
            and max_fav_roi < float(self.cfg.stagnation_min_roi)
        ):
            return {
                "action": "CLOSE_FULL",
                "close_pct": 1.0,
                "exit_reason": EXIT_TIMER_STAGNATION,
                "order_type": "MARKET" if self.cfg.allow_market_fallback else "LIMIT",
                "reduce_only": True,
                "roi": round(roi, 5),
                "timestamp_utc3": ts,
            }

        # 6. Opposing ChoCH Reversal Guard (candle-close confirmed by default)
        if opposing_choch_detected and (is_candle_close or not self.cfg.choch_require_close):
            if roi >= -0.005 or roi <= float(self.cfg.choch_cut_drawdown_roi):
                return {
                    "action": "CLOSE_FULL",
                    "close_pct": 1.0,
                    "exit_reason": EXIT_CHOCH_REVERSAL,
                    "order_type": "MARKET" if self.cfg.allow_market_fallback else "LIMIT",
                    "reduce_only": True,
                    "roi": round(roi, 5),
                    "timestamp_utc3": ts,
                }

        # 7. Trailing Stop (only after TP1 or >= trailing_activation_roi)
        trailing_active = (tp1_filled and self.cfg.trailing_after_tp1) or (
            max_fav_roi >= float(self.cfg.trailing_activation_roi)
        )
        if trailing_active:
            target_lock_roi = max(
                float(self.cfg.be_fee_buffer_roi),
                max_fav_roi - float(self.cfg.trailing_step_roi),
            )
            trail_move = target_lock_roi / lev
            candidate_sl = (
                entry_price * (1.0 + trail_move)
                if side_norm == "LONG"
                else entry_price * (1.0 - trail_move)
            )
            improves = (
                current_sl_price is None
                or (side_norm == "LONG" and candidate_sl > current_sl_price * 1.0001)
                or (side_norm == "SHORT" and candidate_sl < current_sl_price * 0.9999)
            )
            if improves:
                return {
                    "action": "UPDATE_SL",
                    "new_sl_price": candidate_sl,
                    "exit_reason": EXIT_TRAILING_STOP,
                    "reduce_only": True,
                    "roi": round(roi, 5),
                    "locked_roi": round(target_lock_roi, 5),
                    "timestamp_utc3": ts,
                }

        # 8. Break-Even SL Move (never prematurely on 2-3% micro-noise; only >= be_activation_roi or post-TP1)
        be_ready = (tp1_filled and self.cfg.be_after_tp1) or (roi >= float(self.cfg.be_activation_roi))
        if be_ready:
            be_price = self.compute_breakeven_price(side=side_norm, entry_price=entry_price)
            improves = (
                current_sl_price is None
                or (side_norm == "LONG" and be_price > current_sl_price * 1.0001)
                or (side_norm == "SHORT" and be_price < current_sl_price * 0.9999)
            )
            if improves:
                return {
                    "action": "UPDATE_SL",
                    "new_sl_price": be_price,
                    "exit_reason": EXIT_BREAK_EVEN,
                    "reduce_only": True,
                    "roi": round(roi, 5),
                    "timestamp_utc3": ts,
                }

        return {
            "action": "HOLD",
            "exit_reason": None,
            "roi": round(roi, 5),
            "timestamp_utc3": ts,
        }

    def on_bar(self, bar_context: dict[str, Any]) -> dict[str, Any]:
        """Standard bar-close hook for either open position management or new entry evaluation."""
        if bar_context.get("position"):
            pos = bar_context["position"]
            return self.evaluate_exit(
                symbol=str(pos.get("symbol") or bar_context.get("symbol") or ""),
                side=str(pos.get("side") or ""),
                entry_price=float(pos.get("entry_price") or 0.0),
                current_price=float(bar_context.get("close") or pos.get("current_price") or 0.0),
                current_sl_price=pos.get("current_sl_price"),
                tp1_filled=bool(pos.get("tp1_filled", False)),
                peak_roi=float(pos.get("peak_roi", 0.0)),
                bars_in_trade=int(pos.get("bars_in_trade", 0)),
                minutes_in_trade=float(pos.get("minutes_in_trade", 0.0)),
                opposing_choch_detected=bool(bar_context.get("opposing_choch_detected", False)),
                is_candle_close=True,
                now_utc=bar_context.get("now_utc"),
            )
        return self.evaluate_entry(
            symbol=str(bar_context.get("symbol") or ""),
            side=str(bar_context.get("side") or ""),
            entry_price=float(bar_context.get("close") or bar_context.get("entry_price") or 0.0),
            available_balance_usdt=float(bar_context.get("available_balance_usdt") or 0.0),
            htf_bias=bar_context.get("htf_bias"),
            atr_pct_15m=float(bar_context.get("atr_pct_15m") or 0.0),
            volume_ratio_15m=float(bar_context.get("volume_ratio_15m") or 1.0),
            momentum_score=float(bar_context.get("momentum_score") or 0.0),
            extension_atr=float(bar_context.get("extension_atr") or 0.0),
            structure_swing_price=bar_context.get("structure_swing_price"),
            setup_type=str(bar_context.get("setup_type") or "breakout"),
            max_margin_cap_usdt=bar_context.get("max_margin_cap_usdt"),
            now_utc=bar_context.get("now_utc"),
        )

    def on_tick(self, tick_context: dict[str, Any]) -> dict[str, Any]:
        """Standard intra-bar tick hook (respects ``choch_require_close=True``)."""
        pos = tick_context.get("position") or tick_context
        return self.evaluate_exit(
            symbol=str(pos.get("symbol") or tick_context.get("symbol") or ""),
            side=str(pos.get("side") or ""),
            entry_price=float(pos.get("entry_price") or 0.0),
            current_price=float(tick_context.get("price") or pos.get("current_price") or 0.0),
            current_sl_price=pos.get("current_sl_price"),
            tp1_filled=bool(pos.get("tp1_filled", False)),
            peak_roi=float(pos.get("peak_roi", 0.0)),
            bars_in_trade=int(pos.get("bars_in_trade", 0)),
            minutes_in_trade=float(pos.get("minutes_in_trade", 0.0)),
            opposing_choch_detected=bool(tick_context.get("opposing_choch_detected", False)),
            is_candle_close=False,
            now_utc=tick_context.get("now_utc"),
        )
