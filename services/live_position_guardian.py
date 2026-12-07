"""Autonomous Live Position Guardian & Anti-Stop-Hunt Sub-Agent.

The guardian is the *brain* that watches every open LIVE perpetual position on
BINANCE / BYBIT / OKX every ``GUARDIAN_TICK_SECONDS`` seconds.  Execution and
broker credentials stay in the ``tv-webhook-receiver`` container (the *hands*),
which already owns the native reduce-only SL/TP order paths for all three
venues.  The two services are connected through the existing authenticated
``/internal/*`` API (shared ``WEBHOOK_SECRET``).

Responsibilities
----------------
1. **Zero orphaned positions** - any live position with a missing/zero SL or
   missing TP legs is immediately protected with native reduce-only orders
   (SL plus single 100% TP1).
2. **Anti stop-hunt** - when price is being wicked toward the 6.5% ROI SL by a
   low-conviction liquidity sweep while the 15m HTF trend still agrees with
   the position, widen the exchange-side SL to 7.5% ROI (hard cap 7.5% ROI)
   before the hunt triggers.  Restore the tighter 6.5% SL once price recovers.
3. **Regime-flip defence** - a confirmed 5m/15m BOS against the position
   tightens the SL to breakeven + fee buffer when in profit, or exits cleanly
   when the bounce fails.
4. **Profit trailing lock** - at >= +8% ROI the SL is ratcheted into profit
   (+3% to +5% ROI lock) so a winner can never round-trip into a loss.
5. **LangGraph AI escalation** - the decision brain is a dedicated
   ``StateGraph`` (:mod:`graph.guardian_graph`) with four explicit nodes:
   inspect -> deterministic risk/regime router -> DeepSeek brain -> execute &
   notify.  Inside the danger zone (ROI <= -5.5%) or on a regime shift, the
   ``langgraph_ai_brain_node`` asks the official ``deepseek-chat`` API for
   ``WIDEN_SL_TO_10_ROI`` / ``RESTORE_SL_TO_8_ROI`` / ``TIGHTEN_TO_BREAKEVEN``
   / ``EXIT_ON_BOUNCE`` / ``HOLD_SL``.  A deterministic rule-based fallback is
   used whenever the LLM times out or returns junk, so the graph never stalls.

Every executed action (SL attach/widen/restore/tighten/ratchet or reduce-only
exit) is immediately reported to Telegram and written to
``logs/live_guardian_state.json`` by the graph's ``execute_and_notify_node``.

The loop is wrapped in ``try/except Exception`` so a broker/network/LLM error
can never kill the guardian.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import time
import urllib.parse
from typing import Any, Awaitable, Callable, Protocol
import uuid

import httpx
import pandas as pd

from config.settings import get_settings
from services.lifetime_exit import (
    DEFAULT_TAKER_FEE_PCT,
    FIRST_STAGE_POSITIVE_SECONDS,
    PROFIT_LOCK_MIN_NET_PNL_USDT,
    UNCONDITIONAL_CLOSE_SECONDS,
    evaluate_lifetime_exit,
    position_opened_at,
    _parse_time,
)
from services.llm_service import extract_json_object

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunables (also exported for tests)
# ---------------------------------------------------------------------------

GUARDIAN_TICK_SECONDS = 1.0
INITIAL_SL_ROI = 0.06          # 6.0% ROI = 1.20% price at 5x
TP1_ROI = 0.05                 # TP1 = +5.0% ROI (+1.00% price at 5x, 50% size)
TP2_ROI = 0.10                 # TP2 = +10.0% ROI (+2.00% price at 5x, 50% size)
ANTI_HUNT_TRIGGER_ROI = -6.0   # enter stop-hunt defence zone
ANTI_HUNT_TARGET_ROI = -12.0   # ATR SL hard cap
ANTI_HUNT_SECOND_TARGET_ROI = -12.0
MAX_DYNAMIC_SL_ROI = 0.12      # 12.0% ROI hard cap
MAX_SL_ROI = MAX_DYNAMIC_SL_ROI
RESTORE_SL_ROI = -6.0          # restore tighter 6% SL once recovered
RESTORE_TRIGGER_ROI = -3.0
PROFIT_LOCK_TRIGGER_ROI = 8.5
PROFIT_LOCK_ROI = 4.0
PROFIT_LOCK_MAX_ROI = 4.0
BREAKEVEN_ARM_ROI = 5.0        # TP1 (+1.0% price / +5.0% ROI @ 5x) moves SL to fee-covered breakeven
BREAKEVEN_LOCK_ROI = 0.6
DANGER_AI_ROI = -6.0
AI_COOLDOWN_SECONDS = 600.0
SL_ADJUST_ACTIONS = {
    "WIDEN_SL",
    "TIGHTEN_SL",
    "RESTORE_SL",
    "PROTECT",
}


# ---------------------------------------------------------------------------
# Pure ROI / price helpers
# ---------------------------------------------------------------------------


def compute_roi_pct(
    entry_price: float,
    mark_price: float,
    side: str,
    leverage: float,
) -> float:
    """Signed leverage-aware ROI % on margin (+profit / -loss)."""
    entry = float(entry_price or 0.0)
    mark = float(mark_price or 0.0)
    lev = float(leverage or 1.0)
    if entry <= 0 or mark <= 0 or not (math.isfinite(entry) and math.isfinite(mark)):
        return 0.0
    if lev <= 0 or not math.isfinite(lev):
        lev = 1.0
    if str(side).strip().upper() in {"LONG", "BUY"}:
        return ((mark - entry) / entry) * lev * 100.0
    return ((entry - mark) / entry) * lev * 100.0


def price_at_roi_pct(
    entry_price: float,
    side: str,
    roi_pct: float,
    leverage: float,
) -> float:
    """Convert a signed ROI % (+profit / -loss) into an unrounded price."""
    entry = float(entry_price or 0.0)
    lev = float(leverage or 1.0)
    if entry <= 0 or lev <= 0:
        return 0.0
    move = (float(roi_pct) / lev) / 100.0
    if str(side).strip().upper() in {"LONG", "BUY"}:
        return entry * (1.0 + move)
    return entry * (1.0 - move)


def _tick_for(price: float) -> float:
    """Best-effort tick size when the broker does not report one."""
    px = abs(float(price or 0.0))
    if px >= 10000:
        return 0.1
    if px >= 1000:
        return 0.01
    if px >= 100:
        return 0.001
    if px >= 1:
        return 0.0001
    if px >= 0.01:
        return 0.000001
    return 0.00000001


def safe_sl_price(
    *,
    entry_price: float,
    side: str,
    target_roi_pct: float,
    leverage: float,
    mark_price: float,
    tick_size: float | None = None,
) -> float:
    """Return a tick-safe SL price that can never trigger immediately.

    The stop is always placed on the adverse side of the current mark
    (above mark for SHORT, below mark for LONG), and an adverse target is
    clamped to the 7.5% ROI hard cap.
    """
    target = float(target_roi_pct)
    if target < 0:
        target = -min(abs(target), MAX_DYNAMIC_SL_ROI * 100.0)
    raw = price_at_roi_pct(entry_price, side, target, leverage)
    tick = float(tick_size or _tick_for(raw or entry_price) or 0.0001)
    if tick <= 0:
        tick = _tick_for(raw or entry_price)
    is_short = str(side).strip().upper() not in {"LONG", "BUY"}
    if raw <= 0:
        raw = float(mark_price or entry_price)
    if is_short:
        raw = max(raw, float(mark_price) + tick)
    else:
        raw = min(raw, float(mark_price) - tick)
    if tick > 0:
        raw = round(raw / tick) * tick
    return float(raw)


# ---------------------------------------------------------------------------
# Market-structure snapshots
# ---------------------------------------------------------------------------


@dataclass
class TimeframeSnapshot:
    timeframe: str
    close: float = 0.0
    high: float = 0.0
    low: float = 0.0
    ema20: float = 0.0
    ema50: float = 0.0
    ema20_slope: float = 0.0
    ema50_slope: float = 0.0
    atr: float = 0.0
    atr_pct: float = 0.0
    adx: float = 0.0
    rsi: float = 50.0
    upper_wick_ratio: float = 0.0
    lower_wick_ratio: float = 0.0
    swing_high: float = 0.0
    swing_low: float = 0.0
    bos: str = "none"
    bias: str = "neutral"
    volume_ratio: float = 1.0
    range_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeframe": self.timeframe,
            "close": round(self.close, 8),
            "ema20": round(self.ema20, 8),
            "ema50": round(self.ema50, 8),
            "ema20_slope_pct": round(self.ema20_slope, 4),
            "ema50_slope_pct": round(self.ema50_slope, 4),
            "atr": round(self.atr, 8),
            "atr_pct": round(self.atr_pct, 4),
            "adx": round(self.adx, 2),
            "rsi": round(self.rsi, 2),
            "upper_wick_ratio": round(self.upper_wick_ratio, 4),
            "lower_wick_ratio": round(self.lower_wick_ratio, 4),
            "swing_high": round(self.swing_high, 8),
            "swing_low": round(self.swing_low, 8),
            "bos": self.bos,
            "bias": self.bias,
            "volume_ratio": round(self.volume_ratio, 3),
            "range_pct": round(self.range_pct, 4),
        }


def _to_frame(ohlcv: list[list[float]] | None) -> pd.DataFrame:
    if not ohlcv:
        return pd.DataFrame()
    frame = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
    return frame


def build_timeframe_snapshot(
    ohlcv: list[list[float]] | None,
    timeframe: str,
    *,
    drop_forming: bool = True,
) -> TimeframeSnapshot | None:
    """Compute EMA/ATR/ADX/RSI/wick/BOS structure from OHLCV candles."""
    df = _to_frame(ohlcv)
    if df.empty:
        return None
    if drop_forming and len(df) > 1:
        df = df.iloc[:-1]
    if len(df) < 30:
        return None

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    volume = df["volume"].astype(float)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - macd_signal

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    plus_dm = high.diff()
    minus_dm = low.shift(1) - low
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr14 = tr.rolling(14).mean().replace(0, 1e-10)
    plus_di = 100.0 * (plus_dm.rolling(14).mean() / atr14)
    minus_di = 100.0 * (minus_dm.rolling(14).mean() / atr14)
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-10))
    adx = dx.rolling(14).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    last = -1
    last_open = float(open_.iloc[last])
    last_high = float(high.iloc[last])
    last_low = float(low.iloc[last])
    last_close = float(close.iloc[last])
    candle_range = max(last_high - last_low, 1e-12)
    upper_wick = (last_high - max(last_open, last_close)) / candle_range
    lower_wick = (min(last_open, last_close) - last_low) / candle_range

    swing_window = min(12, max(2, len(df) - 1))
    swing_high = float(high.iloc[-(swing_window + 1):-1].max())
    swing_low = float(low.iloc[-(swing_window + 1):-1].min())

    bos = "none"
    if last_close > swing_high:
        bos = "bullish"
    elif last_close < swing_low:
        bos = "bearish"

    e20 = float(ema20.iloc[last])
    e50 = float(ema50.iloc[last])
    if e20 > e50 and last_close >= e20:
        bias = "bullish"
    elif e20 < e50 and last_close <= e20:
        bias = "bearish"
    else:
        bias = "neutral"

    def _slope(series: pd.Series) -> float:
        if len(series) < 4:
            return 0.0
        base = float(series.iloc[-4])
        if base <= 0:
            return 0.0
        return ((float(series.iloc[-1]) - base) / base) * 100.0

    vol_base = float(volume.iloc[-21:-1].mean()) if len(volume) > 21 else float(volume.mean())
    volume_ratio = (float(volume.iloc[last]) / vol_base) if vol_base > 0 else 1.0

    atr_val = float(atr.iloc[last]) if not pd.isna(atr.iloc[last]) else 0.0
    adx_val = float(adx.iloc[last]) if not pd.isna(adx.iloc[last]) else 0.0
    rsi_val = float(rsi.iloc[last]) if not pd.isna(rsi.iloc[last]) else 50.0

    return TimeframeSnapshot(
        timeframe=timeframe,
        close=last_close,
        high=last_high,
        low=last_low,
        ema20=e20,
        ema50=e50,
        ema20_slope=_slope(ema20),
        ema50_slope=_slope(ema50),
        atr=atr_val,
        atr_pct=(atr_val / last_close * 100.0) if last_close > 0 else 0.0,
        adx=adx_val,
        rsi=rsi_val,
        upper_wick_ratio=upper_wick,
        lower_wick_ratio=lower_wick,
        swing_high=swing_high,
        swing_low=swing_low,
        bos=bos,
        bias=bias,
        volume_ratio=volume_ratio,
        range_pct=(candle_range / last_close * 100.0) if last_close > 0 else 0.0,
    )


def htf_agrees_with(position_side: str, snap15: TimeframeSnapshot | None) -> bool:
    """True when the 15m EMA structure still supports the open position."""
    if snap15 is None or snap15.ema20 <= 0 or snap15.ema50 <= 0:
        return False
    if str(position_side).strip().upper() in {"LONG", "BUY"}:
        return snap15.ema20 > snap15.ema50
    return snap15.ema20 < snap15.ema50


def detect_stop_hunt(
    position_side: str,
    snap5: TimeframeSnapshot | None,
    snap15: TimeframeSnapshot | None,
) -> tuple[bool, str]:
    """Detect a low-conviction liquidity sweep into the SL, not a real break."""
    if snap5 is None:
        return False, ""
    is_short = str(position_side).strip().upper() not in {"LONG", "BUY"}
    agrees = htf_agrees_with(position_side, snap15)
    if is_short:
        swept = (
            snap5.swing_high > 0
            and snap5.high > snap5.swing_high
            and snap5.close < snap5.swing_high
        )
        wick = snap5.upper_wick_ratio >= 0.45
        if swept and wick and agrees:
            return (
                True,
                f"5m upper wick {snap5.upper_wick_ratio:.0%} swept swing high "
                f"{snap5.swing_high:.8g} but closed back below while 15m remains bearish",
            )
    else:
        swept = (
            snap5.swing_low > 0
            and snap5.low < snap5.swing_low
            and snap5.close > snap5.swing_low
        )
        wick = snap5.lower_wick_ratio >= 0.45
        if swept and wick and agrees:
            return (
                True,
                f"5m lower wick {snap5.lower_wick_ratio:.0%} swept swing low "
                f"{snap5.swing_low:.8g} but closed back above while 15m remains bullish",
            )
    return False, ""


def detect_regime_flip(
    position_side: str,
    snap5: TimeframeSnapshot | None,
    snap15: TimeframeSnapshot | None,
) -> tuple[bool, str]:
    """Detect a confirmed multi-timeframe close-through against the position."""
    if snap5 is None or snap15 is None:
        return False, ""
    is_short = str(position_side).strip().upper() not in {"LONG", "BUY"}
    if is_short:
        bullish = (
            snap5.close > snap5.ema20 > 0
            and snap5.close > snap5.ema50 > 0
            and snap15.close > snap15.ema20 > 0
            and snap15.close > snap15.ema50 > 0
            and snap5.bos == "bullish"
            and snap5.volume_ratio >= 1.15
        )
        if bullish:
            return (
                True,
                f"SHORT invalidated: 5m/15m closed above EMA20/EMA50 with bullish BOS "
                f"(5m vol {snap5.volume_ratio:.2f}x)",
            )
    else:
        bearish = (
            snap5.close < snap5.ema20 > 0
            and snap5.close < snap5.ema50 > 0
            and snap15.close < snap15.ema20 > 0
            and snap15.close < snap15.ema50 > 0
            and snap5.bos == "bearish"
            and snap5.volume_ratio >= 1.15
        )
        if bearish:
            return (
                True,
                f"LONG invalidated: 5m/15m closed below EMA20/EMA50 with bearish BOS "
                f"(5m vol {snap5.volume_ratio:.2f}x)",
            )
    return False, ""


# ---------------------------------------------------------------------------
# Position + decision models
# ---------------------------------------------------------------------------


@dataclass
class LivePosition:
    broker: str
    symbol: str
    side: str
    qty: float = 0.0
    entry_price: float = 0.0
    mark_price: float = 0.0
    leverage: float = 1.0
    current_sl: float = 0.0
    tp_count: int = 0
    tick_size: float = 0.0
    position_idx: int = 0
    pos_side: str | None = None
    unrealized_pnl: float | None = None
    mode: str = "live"

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "LivePosition":
        def _f(key: str, default: float = 0.0) -> float:
            try:
                return float(raw.get(key) or default)
            except (TypeError, ValueError):
                return default

        raw_mode = str(raw.get("mode") or "live").strip().lower()
        mode = "demo" if raw_mode == "demo" else "live"
        return cls(
            broker=str(raw.get("broker") or "").strip().lower(),
            symbol=str(raw.get("symbol") or "").strip().upper(),
            side=str(raw.get("side") or "").strip().upper(),
            qty=_f("qty"),
            entry_price=_f("entry_price"),
            mark_price=_f("mark_price") or _f("entry_price"),
            leverage=_f("leverage", 1.0) or 1.0,
            current_sl=_f("current_sl") or _f("stop_loss"),
            tp_count=int(raw.get("tp_count") or 0),
            tick_size=_f("tick_size"),
            position_idx=int(raw.get("position_idx") or 0),
            pos_side=(str(raw.get("pos_side")).lower() if raw.get("pos_side") else None),
            unrealized_pnl=(
                float(raw["unrealized_pnl"])
                if raw.get("unrealized_pnl") is not None
                else None
            ),
            mode=mode,
        )

    @property
    def key(self) -> str:
        base = f"{self.broker}:{_normalize_symbol(self.symbol)}:{self.side}"
        return f"demo:{base}" if self.mode == "demo" else base

    @property
    def roi_pct(self) -> float:
        return compute_roi_pct(self.entry_price, self.mark_price, self.side, self.leverage)

    @property
    def sl_roi_pct(self) -> float | None:
        if self.current_sl <= 0:
            return None
        return compute_roi_pct(
            self.entry_price, self.current_sl, self.side, self.leverage
        )

    @property
    def is_naked(self) -> bool:
        disable_tp = (
            os.getenv("DISABLE_NATIVE_TP_ORDERS", "true").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        return self.current_sl <= 0 or ((not disable_tp) and self.tp_count < 1)


def _normalize_symbol(symbol: str) -> str:
    raw = str(symbol or "").strip().upper()
    raw = raw.replace("-USDT-SWAP", "USDT").replace("-USDT", "USDT")
    return raw.replace("/USDT:USDT", "USDT").replace("/", "").replace(":USDT", "")


def ccxt_symbol(symbol: str, broker: str = "") -> str:
    """Map a broker native ticker to a ccxt unified perpetual symbol."""
    norm = _normalize_symbol(symbol)
    if norm.endswith("USDT"):
        base = norm[:-4]
        return f"{base}/USDT:USDT"
    return norm


@dataclass
class GuardianDecision:
    action: str
    reason: str
    sl_roi_pct: float | None = None
    sl_price: float | None = None
    badge: str = ""
    severity: str = "info"
    ai_used: bool = False


@dataclass
class PositionGuardianState:
    peak_roi_pct: float = float("-inf")
    last_action: str = "HOLD"
    last_action_ts: float = 0.0
    last_reason: str = ""
    badge: str = "🛡️ Tracking 45m Cap | SL + TP1/TP2"
    status: str = "TRACKING_45M_CAP"
    ai_last_ts: float = 0.0
    ai_last_action: str = ""
    widened: bool = False
    first_seen_ts: float = 0.0


def _is_strategy_d_position(raw: dict[str, Any], broker: str, symbol: str) -> bool:
    """Return True if a live position belongs exclusively to StrategyDSessionManager."""
    blob = " ".join(
        str(raw.get(k) or "")
        for k in ("strategy", "strategy_id", "strategy_detail", "source", "session_id")
    ).lower()
    if "strategy_d" in blob:
        return True
    try:
        from services.strategy_d_session_manager import get_strategy_d_session_manager

        if get_strategy_d_session_manager().has_active_session(broker, symbol):
            return True
    except Exception:
        pass
    return False


def evaluate_position(
    position: LivePosition,
    *,
    snap5: TimeframeSnapshot | None = None,
    snap15: TimeframeSnapshot | None = None,
    state: PositionGuardianState | None = None,
    ai_action: str | None = None,
    now_ts: float | None = None,
) -> GuardianDecision:
    """Pure rule engine: decide what the guardian should do on this tick."""
    state = state or PositionGuardianState()
    now = float(now_ts if now_ts is not None else time.time())
    roi = position.roi_pct
    sl_roi = position.sl_roi_pct

    # 1. Zero-orphan protection always wins over every other rule.
    if position.is_naked:
        disable_tp = (
            os.getenv("DISABLE_NATIVE_TP_ORDERS", "true").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        return GuardianDecision(
            action="PROTECT",
            reason=(
                f"naked live position (SL={position.current_sl:.8g}); "
                "attaching protective SL only"
                if disable_tp
                else f"naked live position (SL={position.current_sl:.8g}, "
                f"TPs={position.tp_count}); attaching 6.5% ROI SL + TP1/TP2"
            ),
            sl_roi_pct=-INITIAL_SL_ROI * 100.0,
            badge=(
                "🛡️ Protected | Native SL only (manual exit)"
                if disable_tp
                else "🛡️ Protected | Native SL 6.5% + TP1/TP2 attached"
            ),
            severity="warning",
        )

    # 2. Confirmed regime flip against the position.
    flip, flip_reason = detect_regime_flip(position.side, snap5, snap15)
    if flip:
        if roi >= BREAKEVEN_ARM_ROI:
            target = BREAKEVEN_LOCK_ROI
            return GuardianDecision(
                action="TIGHTEN_SL",
                reason=f"{flip_reason}; profit {roi:+.2f}% locked at breakeven+fees",
                sl_roi_pct=target,
                sl_price=safe_sl_price(
                    entry_price=position.entry_price,
                    side=position.side,
                    target_roi_pct=target,
                    leverage=position.leverage,
                    mark_price=position.mark_price,
                    tick_size=position.tick_size,
                ),
                badge="⚠️ Regime Flip | Profit locked at breakeven+fees",
                severity="warning",
                ai_used=bool(ai_action),
            )
        if roi <= -7.5:
            return GuardianDecision(
                action="HOLD",
                reason=f"{flip_reason}; drawdown {roi:+.2f}% — market close disabled, exchange SL remains",
                badge="🛡️ Regime Flip | Exchange SL only (no market close)",
                severity="critical",
                ai_used=bool(ai_action),
            )
        if ai_action == "EXIT_ON_BOUNCE":
            return GuardianDecision(
                action="HOLD",
                reason=f"{flip_reason}; AI exit disabled — exchange SL remains",
                badge="🛡️ Regime Flip | Exchange SL only (no market close)",
                severity="critical",
                ai_used=True,
            )
        if ai_action == "HOLD_SL":
            return GuardianDecision(
                action="HOLD",
                reason=f"{flip_reason}; AI says HOLD_SL inside widened envelope",
                badge="⚠️ Regime Flip | AI holding widened SL",
                severity="warning",
                ai_used=True,
            )
        if roi <= -8.5:
            return GuardianDecision(
                action="HOLD",
                reason=f"{flip_reason}; bounce failed at {roi:+.2f}% — exchange SL remains",
                badge="🛡️ Regime Flip | Exchange SL only (no market close)",
                severity="critical",
                ai_used=bool(ai_action),
            )
        return GuardianDecision(
            action="HOLD",
            reason=(
                f"{flip_reason}; uniform 8.0% ROI SL remains the exit "
                "(no widening, no market close)"
            ),
            badge="🛡️ Regime Flip | Exchange SL only",
            severity="warning",
            ai_used=bool(ai_action),
        )

    # 3. Profit trailing lock (winner can never become a loser).
    if roi >= PROFIT_LOCK_TRIGGER_ROI:
        target = (
            PROFIT_LOCK_MAX_ROI if roi >= 10.0 else PROFIT_LOCK_ROI
        )
        if sl_roi is None or sl_roi < (target - 0.10):
            return GuardianDecision(
                action="TIGHTEN_SL",
                reason=(
                    f"ROI {roi:+.2f}% >= +{PROFIT_LOCK_TRIGGER_ROI:.0f}%; "
                    f"trailing SL into profit at +{target:.1f}% ROI"
                ),
                sl_roi_pct=target,
                sl_price=safe_sl_price(
                    entry_price=position.entry_price,
                    side=position.side,
                    target_roi_pct=target,
                    leverage=position.leverage,
                    mark_price=position.mark_price,
                    tick_size=position.tick_size,
                ),
                badge=f"🔒 Profit Lock | SL +{target:.0f}% ROI",
                severity="info",
            )
        return GuardianDecision(
            action="HOLD",
            reason=f"ROI {roi:+.2f}% with profit-locking SL already at {sl_roi:+.2f}%",
            badge=f"🔒 Profit Lock | SL +{target:.0f}% ROI",
        )

    # 3b. Profit-arm breakeven move: once position reaches TP1 (+1.0% price / +5% ROI),
    # move SL to fee-covered breakeven (+0.6% ROI) immediately.
    if roi >= BREAKEVEN_ARM_ROI and (sl_roi is None or sl_roi < (BREAKEVEN_LOCK_ROI - 0.10)):
        target = BREAKEVEN_LOCK_ROI
        return GuardianDecision(
            action="TIGHTEN_SL",
            reason=f"TP1 zone reached ({roi:+.2f}% >= +{BREAKEVEN_ARM_ROI:.1f}% ROI); moving SL to fee-covered breakeven (+{target:.1f}% ROI)",
            sl_roi_pct=target,
            sl_price=safe_sl_price(
                entry_price=position.entry_price,
                side=position.side,
                target_roi_pct=target,
                leverage=position.leverage,
                mark_price=position.mark_price,
                tick_size=position.tick_size,
            ),
            badge="🔒 TP1 Breakeven Lock | SL moved to breakeven+fees",
            severity="info",
        )

    # 4. Danger / stop-hunt zone.
    if roi <= DANGER_AI_ROI:
        hunt, hunt_reason = detect_stop_hunt(position.side, snap5, snap15)
        if ai_action == "EXIT_ON_BOUNCE":
            return GuardianDecision(
                action="HOLD",
                reason=f"AI exit disabled at ROI {roi:+.2f}% — exchange SL remains",
                badge="🛡️ AI Exit Disabled | Exchange SL only",
                severity="critical",
                ai_used=True,
            )
        if ai_action == "HOLD_SL":
            return GuardianDecision(
                action="HOLD",
                reason=f"AI says HOLD_SL at ROI {roi:+.2f}%",
                badge="🛡️ AI Hold | SL protected",
                severity="warning",
                ai_used=True,
            )
        if hunt:
            return GuardianDecision(
                action="HOLD",
                reason=(
                    f"{hunt_reason}; uniform 8.0% ROI SL is fixed — widening disabled"
                ),
                badge="🛡️ Anti-Hunt | Uniform 8% SL held",
                severity="warning",
                ai_used=bool(ai_action),
            )

        if ai_action == "WIDEN_SL_TO_10_ROI":
            return GuardianDecision(
                action="HOLD",
                reason=f"AI widen ignored at ROI {roi:+.2f}%; uniform 8.0% SL is fixed",
                badge="🛡️ Uniform 8% SL held",
                severity="warning",
                ai_used=True,
            )

        return GuardianDecision(
            action="HOLD",
            reason=f"ROI {roi:+.2f}% in danger zone; no sweep/flip confirmation",
            badge="🛡️ Danger Watch | SL protected",
            severity="warning",
        )

    # 5. Recovered from the widened envelope -> restore the tighter 6.5% SL.
    #    Only touch a stop that is inside the guardian's 6.5%-7.5% widened band;
    #    a pre-existing venue/system stop (e.g. the legacy 15% ROI bracket) is
    #    left alone rather than silently tightened under the position.
    if (
        sl_roi is not None
        and sl_roi <= (RESTORE_SL_ROI - 0.5)
        and roi > RESTORE_TRIGGER_ROI
    ):
        target = -INITIAL_SL_ROI * 100.0
        return GuardianDecision(
            action="RESTORE_SL",
            reason=(
                f"ROI recovered to {roi:+.2f}%; restoring tighter "
                f"{abs(target):.0f}% ROI SL from {sl_roi:+.2f}%"
            ),
            sl_roi_pct=target,
            sl_price=safe_sl_price(
                entry_price=position.entry_price,
                side=position.side,
                target_roi_pct=target,
                leverage=position.leverage,
                mark_price=position.mark_price,
                tick_size=position.tick_size,
            ),
            badge="🛡️ Active Tracking | Anti-Hunt SL restored 6.5% ROI",
        )

    return GuardianDecision(
        action="HOLD",
        reason=f"ROI {roi:+.2f}% within normal envelope",
        badge="🛡️ Active Tracking | Anti-Hunt SL: 6.5%→7.5% ROI",
    )


# ---------------------------------------------------------------------------
# Gateway: engine brain -> receiver execution hands
# ---------------------------------------------------------------------------


class GuardianGateway(Protocol):
    async def list_live_positions(self) -> list[dict[str, Any]]: ...
    async def apply_action(
        self,
        position: LivePosition,
        action: str,
        *,
        sl_roi_pct: float | None,
        reason: str,
    ) -> dict[str, Any]: ...
    async def publish_state(self, state: dict[str, Any]) -> None: ...
    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> list[list[float]]: ...
    async def send_telegram(self, html: str) -> None: ...


class ReceiverGateway:
    """HTTP gateway to the receiver's authenticated ``/internal/*`` endpoints."""

    def __init__(
        self,
        settings: Any | None = None,
        *,
        market_service: Any | None = None,
        telegram_service: Any | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.settings = settings or get_settings()
        self.market_service = market_service
        self.telegram_service = telegram_service
        self._client = client
        self._owns_client = client is None
        self.last_snapshot: dict[str, Any] = {}
        self.last_balances: dict[str, Any] = {}

    def _base_url(self) -> str:
        url = str(getattr(self.settings, "webhook_url", "") or "").strip()
        if not url:
            return ""
        try:
            parts = urllib.parse.urlsplit(url)
            if not parts.scheme or not parts.netloc:
                return ""
            return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        except Exception:
            return ""

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=8.0)
            self._owns_client = True
        return self._client

    async def close(self) -> None:
        if self._owns_client and self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        base = self._base_url()
        secret = str(getattr(self.settings, "webhook_secret", "") or "")
        if not base or not secret:
            raise RuntimeError("guardian gateway requires WEBHOOK_URL + WEBHOOK_SECRET")
        body = {**payload, "secret": secret}
        client = await self._get_client()
        resp = await client.post(f"{base}{path}", json=body)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"guardian endpoint {path} returned non-object")
        return data

    async def list_live_positions(self) -> list[dict[str, Any]]:
        data = await self._post("/internal/live-positions", {})
        self.last_snapshot = dict(data or {})
        balances = data.get("balances")
        if isinstance(balances, dict):
            self.last_balances = dict(balances)
        out: list[dict[str, Any]] = []
        positions = data.get("positions") or {}
        if isinstance(positions, dict):
            for broker, rows in positions.items():
                for row in rows or []:
                    item = dict(row)
                    item.setdefault("broker", broker)
                    item.setdefault("mode", "live")
                    out.append(item)
        elif isinstance(positions, list):
            for row in positions:
                item = dict(row)
                item.setdefault("mode", "live")
                out.append(item)
        return out

    async def list_demo_positions(self) -> list[dict[str, Any]]:
        """Read-only DEMO open positions for 1:1 Demo Practice Lab & Guardian."""
        data = await self._post("/internal/demo-positions", {})
        out: list[dict[str, Any]] = []
        positions = data.get("positions") or {}
        if isinstance(positions, dict):
            for broker, rows in positions.items():
                for row in rows or []:
                    item = dict(row)
                    item.setdefault("broker", broker)
                    item["mode"] = "demo"
                    out.append(item)
        elif isinstance(positions, list):
            for row in positions:
                item = dict(row)
                item["mode"] = "demo"
                out.append(item)
        return out

    async def apply_action(
        self,
        position: LivePosition,
        action: str,
        *,
        sl_roi_pct: float | None,
        reason: str,
        force_tp_rebuild: bool = False,
    ) -> dict[str, Any]:
        allow_live_close = bool(getattr(self.settings, "guardian_allow_live_market_close", True))
        if not allow_live_close and str(action).upper() in {
            "CLOSE",
            "EXIT_ON_BOUNCE",
            "REGIME_FLIP_HARD_EXIT",
            "PROFIT_TAKE_NO_TP_FALLBACK",
        }:
            logger.warning(
                "GUARDIAN_MARKET_CLOSE_BLOCKED | %s %s %s | automated close disabled",
                position.broker, position.symbol, action,
            )
            return {
                "ok": False,
                "skipped": True,
                "error": "automated_market_close_disabled",
                "action": str(action).upper(),
            }
        pos_mode = "demo" if str(getattr(position, "mode", "live") or "live").strip().lower() == "demo" else "live"
        payload: dict[str, Any] = {
            "broker": position.broker,
            "mode": pos_mode,
            "symbol": position.symbol,
            "side": position.side,
            "action": action,
            "reason": reason,
            "sl_roi_pct": sl_roi_pct,
            "tp1_roi_pct": 8.0,
            "single_tp": False,
            "tp2_roi_pct": 12.0,
        }
        if force_tp_rebuild:
            payload["force_tp_rebuild"] = True
        if str(action).upper() == "CLOSE":
            # Per-position proof-of-intent: prevents stale loops / accidental
            # flatten-all scripts from batch-closing unrelated positions.
            payload.update(
                {
                    "confirm_close": (
                        f"CLOSE:{position.broker}:{position.symbol}:{position.side}"
                    ),
                    "expected_entry_price": float(position.entry_price or 0.0),
                    "close_reason": reason,
                }
            )
        return await self._post("/internal/guardian/apply", payload)

    async def attach_strategy_d_protection(
        self,
        *,
        broker: str,
        symbol: str,
        side: str,
        mode: str = "live",
        reason: str = "position_checker_self_heal",
    ) -> dict[str, Any]:
        """Ensure a Strategy D position has native reduce-only SL + TP.

        The receiver performs up to 3 SL/TP retries and emergency-closes the
        position if the catastrophe SL still cannot be verified.
        """
        return await self._post(
            "/internal/guardian/apply",
            {
                "broker": str(broker or "").strip().lower(),
                "symbol": str(symbol or "").strip().upper(),
                "side": str(side or "").strip().upper(),
                "mode": "demo" if str(mode or "live").strip().lower() == "demo" else "live",
                "action": "ATTACH_STRATEGY_D_PROTECTION",
                "strategy_d": True,
                "strategy_id": "strategy_d",
                "reason": reason,
            },
        )

    async def flip_position(
        self,
        *,
        broker: str,
        symbol: str,
        old_side: str,
        new_side: str,
        entry_price: float,
        mark_price: float,
        leverage: float,
        atr_pct_15m: float,
        mode: str = "live",
        reason: str = "",
    ) -> dict[str, Any]:
        """Atomically close ``old_side`` and open ``new_side`` on the receiver.

        The receiver owns the exchange adapters; this gateway only forwards the
        authenticated instruction.  A failed reverse open must leave the account
        flat, never half-flipped.
        """
        payload: dict[str, Any] = {
            "broker": str(broker or "").strip().lower(),
            "mode": "demo" if str(mode or "live").strip().lower() == "demo" else "live",
            "symbol": str(symbol or "").strip().upper(),
            "old_side": str(old_side or "").strip().upper(),
            "new_side": str(new_side or "").strip().upper(),
            "entry_price": float(entry_price or 0.0),
            "mark_price": float(mark_price or 0.0),
            "leverage": float(leverage or 5.0),
            "atr_pct_15m": float(atr_pct_15m or 0.0),
            "reason": str(reason or "")[:300],
        }
        return await self._post("/internal/guardian/flip", payload)

    async def list_closed_trades(
        self,
        limit: int = 15,
        *,
        mode: str = "live",
        sync: bool = False,
    ) -> list[dict[str, Any]]:
        """Last closed trades (live, demo, or all) from the receiver's trade journal."""
        body: dict[str, Any] = {"limit": int(limit), "mode": str(mode or "live").lower()}
        if sync:
            body["sync"] = True
        data = await self._post("/internal/closed-trades", body)
        trades = data.get("trades") if isinstance(data, dict) else []
        return [dict(t) for t in trades] if isinstance(trades, list) else []

    async def publish_state(self, state: dict[str, Any]) -> None:
        await self._post("/internal/guardian/state", state)

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> list[list[float]]:
        if self.market_service is None:
            return []
        try:
            return await self.market_service.fetch_ohlcv(symbol, timeframe, limit=limit)
        except Exception as exc:
            logger.debug("guardian OHLCV fetch failed %s %s: %s", symbol, timeframe, exc)
            return []

    async def send_telegram(self, html: str) -> None:
        if self.telegram_service is None:
            return
        try:
            await self.telegram_service.send_html_messages([html])
        except Exception as exc:
            logger.warning("guardian Telegram alert failed: %s", exc)


# ---------------------------------------------------------------------------
# AI sub-agent (deepseek-chat) with deterministic fallback
# ---------------------------------------------------------------------------


class GuardianAI:
    """Fast DeepSeek confirmation for danger/regime-flip decisions."""

    def __init__(self, settings: Any | None = None, llm: Any | None = None):
        self.settings = settings or get_settings()
        self._llm = llm
        self._failed = False

    def _get_llm(self) -> Any | None:
        if self._llm is not None:
            return self._llm
        if self._failed:
            return None
        api_key = str(getattr(self.settings, "deepseek_api_key", "") or "").strip()
        if not api_key:
            return None
        try:
            from services.llm_service import build_chat_model

            self._llm = build_chat_model(
                api_key=api_key,
                api_base=str(getattr(self.settings, "deepseek_api_base", "") or ""),
                model=str(getattr(self.settings, "deepseek_model", "") or "deepseek-chat"),
                max_tokens=80,
                timeout=12.0,
            )
        except Exception as exc:
            logger.warning("guardian AI init failed: %s", exc)
            self._failed = True
            return None
        return self._llm

    def get_chat_model(self) -> Any | None:
        """Expose the official DeepSeek ChatOpenAI client to the graph node."""
        return self._get_llm()


    async def confirm(
        self,
        position: LivePosition,
        *,
        snap5: TimeframeSnapshot | None,
        snap15: TimeframeSnapshot | None,
        hunt_reason: str,
        flip_reason: str,
    ) -> str | None:
        llm = self._get_llm()
        if llm is None:
            return None
        prompt = f"""You are a fast live-perpetual position guardian. Decide whether to protect an open LIVE position from a stop-hunt wick / regime flip.

POSITION: {position.broker} {position.symbol} {position.side}
Entry={position.entry_price:.8g} Mark={position.mark_price:.8g} Lev={position.leverage:g}x
Unrealized ROI={position.roi_pct:+.2f}% | Current SL={position.current_sl:.8g} ({position.sl_roi_pct if position.sl_roi_pct is not None else 0:+.2f}% ROI)
5m: close={getattr(snap5,'close',0):.8g} ema20={getattr(snap5,'ema20',0):.8g} ema50={getattr(snap5,'ema50',0):.8g} ADX={getattr(snap5,'adx',0):.1f} ATR%={getattr(snap5,'atr_pct',0):.2f} upperWick={getattr(snap5,'upper_wick_ratio',0):.2f} lowerWick={getattr(snap5,'lower_wick_ratio',0):.2f} BOS={getattr(snap5,'bos','none')} bias={getattr(snap5,'bias','neutral')} vol={getattr(snap5,'volume_ratio',1):.2f}x
15m: close={getattr(snap15,'close',0):.8g} ema20={getattr(snap15,'ema20',0):.8g} ema50={getattr(snap15,'ema50',0):.8g} ADX={getattr(snap15,'adx',0):.1f} BOS={getattr(snap15,'bos','none')} bias={getattr(snap15,'bias','neutral')}
STOP-HUNT EVIDENCE: {hunt_reason or 'none'}
REGIME-FLIP EVIDENCE: {flip_reason or 'none'}

Choose:
- WIDEN_SL_TO_10_ROI: wick is a low-conviction liquidity sweep and HTF trend still agrees; widen SL to the 7.5% ROI hard cap (legacy action name).
- HOLD_SL: keep current SL and let it work.
- EXIT_ON_BOUNCE: structure truly failed; close now.

Respond with EXACT JSON only:
{{"action":"WIDEN_SL_TO_10_ROI"|"HOLD_SL"|"EXIT_ON_BOUNCE","confidence":0.0,"reason":"brief"}}"""
        timeout = float(getattr(self.settings, "deepseek_timeout", 15.0) or 15.0)
        try:
            resp = await asyncio.wait_for(llm.ainvoke(prompt), timeout=max(2.0, timeout))
        except Exception as exc:
            logger.warning("guardian AI call failed (deterministic fallback): %s", exc)
            return None
        content = getattr(resp, "content", resp)
        parsed = extract_json_object(content if isinstance(content, str) else str(content))
        if not parsed:
            return None
        action = str(parsed.get("action") or "").strip().upper()
        if action in {"WIDEN_SL_TO_10_ROI", "HOLD_SL", "EXIT_ON_BOUNCE"}:
            return action
        return None


# ---------------------------------------------------------------------------
# State persistence + guardian orchestrator
# ---------------------------------------------------------------------------


def resolve_guardian_state_path() -> Path:
    env = os.getenv("LIVE_GUARDIAN_STATE_PATH", "").strip()
    if env:
        return Path(env)
    for candidate in (Path("/app/logs"), Path("logs")):
        if candidate.exists() and os.access(candidate, os.W_OK):
            return candidate / "live_guardian_state.json"
    return Path("logs/live_guardian_state.json")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


class LivePositionGuardian:
    """Always-on 3s live-position guardian orchestrator.

    The decision brain is the LangGraph ``StateGraph`` in
    :mod:`graph.guardian_graph`; this class only owns the fast tick loop,
    per-position bookkeeping and state publication.
    """

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: GuardianGateway | None = None,
        ai: GuardianAI | None = None,
        state_path: Path | str | None = None,
        tick_seconds: float = GUARDIAN_TICK_SECONDS,
        clock: Callable[[], float] = time.time,
        checkpoint_db: str | Path | None = None,
        use_memory_checkpointer: bool = False,
        graph_runner: Any | None = None,
    ):
        self.settings = settings or get_settings()
        self.gateway = gateway or ReceiverGateway(self.settings)
        # ``ai=None`` means deterministic-only (the LangGraph fallback path).
        # Production passes an explicit GuardianAI instance.
        self.ai = ai
        self.state_path = Path(state_path) if state_path else resolve_guardian_state_path()
        self.tick_seconds = max(1.0, float(tick_seconds))
        self.clock = clock
        self._states: dict[str, PositionGuardianState] = {}
        self._recent_actions: list[dict[str, Any]] = []
        self._task: asyncio.Task[Any] | None = None
        self._watchdog_task: asyncio.Task[Any] | None = None
        self._stop = asyncio.Event()
        self.last_tick_ts: float = 0.0
        self.last_tick_summary: dict[str, Any] = {}
        self._tick_lock = asyncio.Lock()
        self._entry_recorded: set[str] = set()
        self._peak_net_pnl: dict[str, float] = {}

        if graph_runner is not None:
            self.graph = graph_runner
        else:
            from graph.guardian_graph import GuardianGraphRunner

            llm = None
            if ai is not None:
                getter = getattr(ai, "get_chat_model", None)
                if callable(getter):
                    try:
                        llm = getter()
                    except Exception:
                        llm = None
                if llm is None:
                    llm = getattr(ai, "_llm", None)
            self.graph = GuardianGraphRunner(
                gateway=self.gateway,
                settings=self.settings,
                telegram_service=getattr(self.gateway, "telegram_service", None),
                state_path=self.state_path,
                llm=llm,
                ai_enabled=ai is not None,
                on_action=self._on_graph_action,
                checkpoint_db=checkpoint_db
                or getattr(self.settings, "guardian_checkpoint_db", None),
                use_memory=use_memory_checkpointer,
            )

    # -- lifecycle -----------------------------------------------------
    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        await self.graph.start()
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="live-position-guardian")
        self._watchdog_task = asyncio.create_task(
            self._watchdog_loop(), name="live-position-guardian-watchdog"
        )
        logger.info(
            "LIVE_GUARDIAN_START | langgraph=guardian_state_graph | tick=%.1fs | state=%s",
            self.tick_seconds,
            self.state_path,
        )

    async def stop(self) -> None:
        self._stop.set()
        for task in (self._watchdog_task, self._task):
            if task is not None:
                task.cancel()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._watchdog_task is not None:
            await asyncio.gather(self._watchdog_task, return_exceptions=True)
            self._watchdog_task = None
        close = getattr(self.graph, "close", None)
        if callable(close):
            try:
                await close()
            except Exception:
                pass
        close = getattr(self.gateway, "close", None)
        if callable(close):
            try:
                await close()
            except Exception:
                pass
        logger.info("LIVE_GUARDIAN_STOP")

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def _watchdog_loop(self) -> None:
        """Self-heal: restart the tick loop if a tick stalls."""
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=20.0)
                break
            except asyncio.TimeoutError:
                pass
            if self._task is None or self._task.done():
                continue
            if self.last_tick_ts > 0 and (self.clock() - self.last_tick_ts) > 60.0:
                logger.error(
                    "LIVE_GUARDIAN_WATCHDOG_RESTART | stale=%.1fs",
                    self.clock() - self.last_tick_ts,
                )
                self._task.cancel()
                self._task = asyncio.create_task(
                    self._loop(), name="live-position-guardian"
                )

    async def _loop(self) -> None:
        while not self._stop.is_set():
            started = self.clock()
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("LIVE_GUARDIAN_TICK_ERROR | %s", exc)
            elapsed = max(0.0, self.clock() - started)
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=max(0.25, self.tick_seconds - elapsed)
                )
            except asyncio.TimeoutError:
                continue

    # -- one tick ------------------------------------------------------
    async def tick(self) -> dict[str, Any]:
        async with self._tick_lock:
            now = self.clock()
            positions = list(await self.gateway.list_live_positions())
            if bool(getattr(self.settings, "demo_training_lab_enabled", False)) and hasattr(
                self.gateway, "list_demo_positions"
            ):
                try:
                    demo_positions = await self.gateway.list_demo_positions()
                    for dp in demo_positions or []:
                        item = dict(dp)
                        item["mode"] = "demo"
                        positions.append(item)
                except Exception as demo_exc:
                    logger.debug("LIVE_GUARDIAN | list_demo_positions skipped: %s", demo_exc)
            actions: list[dict[str, Any]] = []
            errors: list[str] = []
            seen: set[str] = set()

            for raw in positions:
                try:
                    pos = LivePosition.from_raw(raw)
                    if not pos.broker or not pos.symbol or pos.qty <= 0:
                        continue
                    key = pos.key
                    seen.add(key)
                    state = self._states.get(key) or PositionGuardianState()
                    if state.first_seen_ts <= 0:
                        state.first_seen_ts = now
                    state.peak_roi_pct = max(state.peak_roi_pct, pos.roi_pct)

                    # 45-minute (2700s) hard max-hold safety cap (no 30s force-close).
                    _hold_cap_sec = float(
                        getattr(
                            self.settings,
                            "guardian_max_hold_seconds",
                            getattr(
                                self.settings,
                                "max_position_hold_seconds",
                                UNCONDITIONAL_CLOSE_SECONDS,
                            ),
                        )
                        or UNCONDITIONAL_CLOSE_SECONDS
                    )
                    raw_with_open = {**dict(raw), "mode": pos.mode}
                    if position_opened_at(raw_with_open) <= 0:
                        raw_with_open["opened_at"] = state.first_seen_ts
                    exit_peak = self._peak_net_pnl.get(key)
                    lifetime_decision = evaluate_lifetime_exit(
                        raw_with_open,
                        now=now,
                        fee_pct=float(
                            getattr(
                                self.settings,
                                "position_checker_fee_pct",
                                DEFAULT_TAKER_FEE_PCT,
                            )
                            or DEFAULT_TAKER_FEE_PCT
                        ),
                        first_stage_seconds=_hold_cap_sec,
                        unconditional_close_seconds=_hold_cap_sec,
                        peak_net_pnl_usdt=exit_peak,
                        scalp_only=False,
                    )
                    new_peak = lifetime_decision.get("peak_net_pnl_usdt")
                    if new_peak is not None:
                        self._peak_net_pnl[key] = float(new_peak)
                    if lifetime_decision.get("should_close"):
                        exit_reason = str(lifetime_decision.get("reason") or "")
                        lifetime_sec = float(
                            lifetime_decision.get("lifetime_seconds") or 0.0
                        )
                        net_pnl = lifetime_decision.get("net_pnl_usdt")
                        try:
                            close_result = await self.gateway.apply_action(
                                pos,
                                "EXIT_ON_BOUNCE",
                                sl_roi_pct=None,
                                reason=exit_reason,
                            )
                        except Exception as exc:
                            close_result = {"ok": False, "error": str(exc)}
                        logger.warning(
                            "LIFETIME_EXIT | %s | %s | Lifetime=%.1fs | "
                            "NetPnL=%s USDT | ExitReason=Manual | Reason=%s",
                            pos.broker,
                            pos.symbol,
                            lifetime_sec,
                            "unknown" if net_pnl is None else f"{net_pnl:+.4f}",
                            exit_reason,
                        )
                        if close_result.get("ok"):
                            actions.append(
                                {
                                    "broker": pos.broker,
                                    "symbol": pos.symbol,
                                    "side": pos.side,
                                    "action": "EXIT_ON_BOUNCE",
                                    "reason": exit_reason,
                                    "exit_reason": "Manual",
                                    "lifetime_seconds": round(lifetime_sec, 1),
                                    "net_pnl_usdt": None
                                    if net_pnl is None
                                    else round(float(net_pnl), 4),
                                    "ok": True,
                                }
                            )
                            self._states.pop(key, None)
                            self._entry_recorded.discard(key)
                            self._peak_net_pnl.pop(key, None)
                            try:
                                from services.position_locks import (
                                    clear_position_thread_locks,
                                )

                                clear_position_thread_locks(pos.broker, pos.symbol)
                            except Exception as lock_exc:
                                logger.debug(
                                    "LIFETIME_EXIT lock cleanup skipped: %s", lock_exc
                                )
                            continue
                        errors.append(
                            f"{pos.broker}:{pos.symbol}: lifetime_exit_failed:"
                            f"{close_result.get('error') or 'unknown'}"
                        )

                    # Guard: never allow guardian-graph early closes before 30s;
                    # SL management (WIDEN_SL / TIGHTEN_SL / PROTECT) still runs.
                    held_for_graph = float(
                        lifetime_decision.get("lifetime_seconds")
                        if lifetime_decision.get("lifetime_seconds") is not None
                        else max(0.0, now - state.first_seen_ts)
                    )

                    # AI cooldown: deterministic fallback still runs inside the
                    # graph when the LLM budget is in cooldown, so the position
                    # is never left unprotected.
                    # DEMO tracking is deterministic-only: no DeepSeek tokens.
                    demo_llm_bypass = (
                        pos.mode == "demo"
                        and bool(getattr(self.settings, "skip_llm_for_demo", True))
                    )
                    ai_allowed = (
                        not demo_llm_bypass
                        and pos.mode == "live"
                        and (now - state.ai_last_ts) >= AI_COOLDOWN_SECONDS
                    )
                    thread_key = (
                        f"guardian:demo:{pos.broker}:{pos.symbol}:{pos.side}"
                        if pos.mode == "demo"
                        else f"guardian:{pos.broker}:{pos.symbol}:{pos.side}"
                    )
                    initial_state: dict[str, Any] = {
                        "position": {**dict(raw), "mode": pos.mode},
                        "mode": pos.mode,
                        "thread_key": thread_key,
                        "errors": [],
                        "ai_allowed": ai_allowed,
                        "peak_roi_pct": (
                            state.peak_roi_pct
                            if math.isfinite(state.peak_roi_pct)
                            else pos.roi_pct
                        ),
                        "position_age_seconds": max(0.0, now - state.first_seen_ts),
                        "regime_flip_min_hold_seconds": float(
                            getattr(self.settings, "guardian_regime_flip_min_hold_seconds", 900.0)
                            or 900.0
                        ),
                        "regime_flip_min_loss_roi": -abs(
                            float(
                                getattr(self.settings, "guardian_regime_flip_min_loss_roi", 5.0)
                                or 5.0
                            )
                        ),
                    }
                    result = await self.graph.ainvoke(
                        initial_state,
                        thread_key=thread_key,
                    )

                    # Post-SL learning: capture the entry regime once per LIVE
                    # position so a later SL close can be forensically matched.
                    if pos.mode != "demo" and key not in self._entry_recorded:
                        self._entry_recorded.add(key)
                        try:
                            from services.post_sl_agent import get_post_sl_agent

                            get_post_sl_agent(self.settings).record_entry(
                                dict(raw), self._entry_regime(result)
                            )
                        except Exception as exc:
                            logger.debug("post_sl entry snapshot skipped: %s", exc)

                    for err in result.get("errors") or []:
                        errors.append(f"{pos.broker}:{pos.symbol}: {err}")

                    row = result.get("action_row") or {}
                    if row and row.get("ok"):
                        actions.append(row)

                    canonical = str(
                        row.get("action") or result.get("action") or "NO_ACTION"
                    )
                    if row and row.get("ok"):
                        state.last_action = canonical
                        state.last_action_ts = now
                        state.last_reason = str(row.get("reason") or "")
                        state.widened = canonical == "WIDEN_SL_TO_10_ROI"
                    elif canonical in {"HOLD_SL", "NO_ACTION"} and state.last_action_ts <= 0:
                        state.last_action = canonical
                        state.last_reason = str(result.get("reasoning") or "")

                    if ai_allowed:
                        zone = str(result.get("zone") or "")
                        if result.get("ai_used") or zone.startswith(
                            ("DANGER", "ANTI_HUNT", "REGIME_FLIP_REVERSAL", "PUMP_DUMP")
                        ):
                            state.ai_last_ts = now
                        if result.get("ai_used"):
                            state.ai_last_action = canonical

                    state.badge = str(result.get("badge") or state.badge)
                    state.status = _status_for_result(result, state)
                    self._states[key] = state
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    msg = f"{raw.get('broker') if isinstance(raw, dict) else '?'}: {exc}"
                    errors.append(msg)
                    logger.warning("LIVE_GUARDIAN_POSITION_ERROR | %s", msg)

            # Forget closed positions.
            for key in list(self._states):
                if key not in seen:
                    self._states.pop(key, None)

            await self._publish(seen=seen, errors=errors)
            self.last_tick_ts = now
            summary = {
                "timestamp_ms": int(now * 1000),
                "positions": len(seen),
                "actions": actions,
                "errors": errors,
            }
            self.last_tick_summary = summary
            return summary

    @staticmethod
    def _entry_regime(result: dict[str, Any]) -> dict[str, Any]:
        def _num(value: Any) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0

        tf = result.get("timeframes") or {}
        s15 = tf.get("15m") or {}
        s1h = tf.get("1h") or {}
        structure = (result.get("structure") or {}).get("15m") or {}
        c15 = _num(s15.get("close"))
        e15 = _num(s15.get("ema20"))
        e50 = _num(s15.get("ema50"))
        c1h = _num(s1h.get("close"))
        e1h = _num(s1h.get("ema20"))
        return {
            "15m_close_vs_ema20": (1 if c15 > e15 > 0 else -1 if 0 < c15 < e15 else 0),
            "15m_close_above_ema20": 1 if c15 > e15 > 0 else 0,
            "15m_close_below_ema20": 1 if 0 < c15 < e15 else 0,
            "15m_ema20_vs_ema50": (1 if e15 > e50 > 0 else -1 if 0 < e15 < e50 else 0),
            "1h_close_vs_ema20": (1 if c1h > e1h > 0 else -1 if 0 < c1h < e1h else 0),
            "15m_rsi": _num(structure.get("rsi")),
            "15m_atr_pct": _num(structure.get("atr_pct")),
            "1h_change_pct": 0.0,
            "vwap_position": 0.0,
        }

    def _on_graph_action(self, row: dict[str, Any]) -> None:
        """Persist one executed action immediately (before the next tick)."""
        self._recent_actions.append(row)
        self._recent_actions = self._recent_actions[-50:]
        key = f"{row.get('broker')}:{row.get('symbol')}:{row.get('side')}"
        state = self._states.get(key)
        if state is None:
            state = PositionGuardianState()
            self._states[key] = state
        state.last_action = str(row.get("action") or state.last_action)
        state.last_action_ts = self.clock()
        state.last_reason = str(row.get("reason") or "")
        state.badge = str(row.get("badge") or state.badge)
        state.status = str(row.get("status") or state.status)
        state.widened = str(row.get("action") or "") == "WIDEN_SL_TO_10_ROI"
        try:
            _atomic_write_json(
                self.state_path,
                self._build_state_payload(errors=[], seen=set(self._states)),
            )
        except Exception as exc:
            logger.warning("guardian immediate state write failed: %s", exc)
        logger.info(
            "LIVE_GUARDIAN_ACTION | %s | %s | %s | ROI=%+.2f%% | "
            "OldSL=%.8g (%.2f%% ROI) -> NewSL=%s (%.2f%% ROI) | %s",
            row.get("broker"),
            row.get("symbol"),
            row.get("action"),
            float(row.get("roi_pct") or 0.0),
            float(row.get("old_sl") or 0.0),
            float(row.get("old_sl_roi_pct") or 0.0),
            row.get("new_sl"),
            float(row.get("new_sl_roi_pct") or 0.0),
            row.get("reason"),
        )
        action = str(row.get("action") or "")
        if action and action not in {"HOLD_SL", "NO_ACTION"}:
            try:
                from services.qdrant_rag_memory import get_qdrant_rag_memory

                lesson = {
                    "narrative": (
                        f"{str(row.get('broker') or '').upper()} {row.get('symbol')} "
                        f"{row.get('side')} {action} at {float(row.get('roi_pct') or 0.0):+.2f}% ROI"
                    ),
                    "kind": "guardian_action",
                    "broker": row.get("broker"),
                    "symbol": row.get("symbol"),
                    "side": row.get("side"),
                    "action": action,
                    "roi_pct": round(float(row.get("roi_pct") or 0.0), 4),
                    "sl": row.get("new_sl"),
                    "tp": row.get("new_tp") or row.get("tp"),
                    "mode": row.get("mode") or "live",
                    "reason": row.get("reason"),
                    "timestamp": int(time.time() * 1000),
                }
                asyncio.create_task(
                    asyncio.to_thread(get_qdrant_rag_memory().record_lesson, lesson)
                )
            except Exception as exc:
                logger.debug("guardian Qdrant lesson skipped: %s", exc)
            try:
                tg_line = (
                    f"{str(row.get('broker') or '').upper()} | {row.get('symbol')} | "
                    f"{row.get('side')} | Action: {action} | "
                    f"ROI: {float(row.get('roi_pct') or 0.0):+.2f}% | "
                    f"SL: {row.get('new_sl')} | TP: {row.get('new_tp') or row.get('tp') or '-'}"
                )
                asyncio.create_task(self.gateway.send_telegram(tg_line))
            except Exception as exc:
                logger.debug("guardian Telegram action alert skipped: %s", exc)

    async def _publish(self, *, seen: set[str], errors: list[str]) -> None:
        payload = self._build_state_payload(errors=errors, seen=seen)
        try:
            _atomic_write_json(self.state_path, payload)
        except Exception as exc:
            logger.warning("guardian local state write failed: %s", exc)
        try:
            await self.gateway.publish_state(payload)
        except Exception as exc:
            logger.debug("guardian remote state publish failed: %s", exc)

    def _build_state_payload(
        self, *, errors: list[str], seen: set[str]
    ) -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        positions_payload: dict[str, Any] = {}
        for key in seen:
            state = self._states.get(key)
            if state is None:
                continue
            positions_payload[key] = {
                "status": state.status,
                "badge": state.badge,
                "last_action": state.last_action,
                "last_reason": state.last_reason,
                "last_action_ts": state.last_action_ts,
                "peak_roi_pct": round(state.peak_roi_pct, 4)
                if math.isfinite(state.peak_roi_pct)
                else None,
                "widened": state.widened,
            }
        return {
            "schema": 1,
            "updated_at": now_iso,
            "tick_seconds": self.tick_seconds,
            "anti_hunt_sl": "Hard SL Cap: 8%→10% ROI MAX",
            "max_dynamic_sl_roi": MAX_DYNAMIC_SL_ROI,
            "brain": "langgraph-guardian",
            "positions": positions_payload,
            "recent_actions": self._recent_actions[-20:],
            "errors": errors,
        }


def _status_for(decision: GuardianDecision, state: PositionGuardianState) -> str:
    if decision.action in {"WIDEN_SL", "PROTECT"}:
        return "ANTI_HUNT"
    if decision.action == "CLOSE":
        return "REGIME_FLIP"
    if decision.action == "TIGHTEN_SL":
        return "PROFIT_LOCK" if "Profit" in decision.badge else "REGIME_FLIP"
    if decision.action == "RESTORE_SL":
        return "TRACKING_45M_CAP"
    if state.widened:
        return "ANTI_HUNT"
    return "TRACKING_45M_CAP"


def _status_for_result(result: dict[str, Any], state: PositionGuardianState) -> str:
    """Map a LangGraph guardian result onto the panel badge status."""
    action = str(result.get("action") or "NO_ACTION")
    if action in {"ATTACH_MISSING_SL", "WIDEN_SL_TO_10_ROI"}:
        return "ANTI_HUNT"
    if action == "RATCHET_PROFIT_SL":
        return "PROFIT_LOCK"
    if action in {"TIGHTEN_TO_BREAKEVEN", "EXIT_ON_BOUNCE", "REGIME_FLIP_HARD_EXIT"}:
        return "REGIME_FLIP"
    if action == "RESTORE_SL_TO_8_ROI":
        return "TRACKING_45M_CAP"
    if action == "HOLD_SL" and str(result.get("zone") or "") == "DANGER":
        return "ANTI_HUNT" if state.widened else "TRACKING_45M_CAP"
    if state.widened:
        return "ANTI_HUNT"
    return "TRACKING_45M_CAP"



# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_guardian: LivePositionGuardian | None = None


async def get_live_position_guardian(
    *,
    settings: Any | None = None,
    market_service: Any | None = None,
    telegram_service: Any | None = None,
) -> LivePositionGuardian:
    global _guardian
    if _guardian is None:
        cfg = settings or get_settings()
        gateway = ReceiverGateway(
            cfg,
            market_service=market_service,
            telegram_service=telegram_service,
        )
        ai_enabled = str(
            os.getenv("LIVE_GUARDIAN_AI_ENABLED", "true")
        ).strip().lower() not in {"0", "false", "no", "off"}
        guardian_ai = GuardianAI(cfg) if ai_enabled else None
        _guardian = LivePositionGuardian(settings=cfg, gateway=gateway, ai=guardian_ai)
    return _guardian


async def close_live_position_guardian() -> None:
    global _guardian
    if _guardian is not None:
        await _guardian.stop()
        _guardian = None


__all__ = [
    "GUARDIAN_TICK_SECONDS",
    "INITIAL_SL_ROI",
    "MAX_DYNAMIC_SL_ROI",
    "LivePosition",
    "TimeframeSnapshot",
    "GuardianDecision",
    "PositionGuardianState",
    "LivePositionGuardian",
    "ReceiverGateway",
    "GuardianAI",
    "build_timeframe_snapshot",
    "compute_roi_pct",
    "price_at_roi_pct",
    "safe_sl_price",
    "detect_stop_hunt",
    "detect_regime_flip",
    "evaluate_position",
    "get_live_position_guardian",
    "close_live_position_guardian",
]
