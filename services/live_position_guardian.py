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
   (8% ROI SL, 12%/14% ROI TP1/TP2).
2. **Anti stop-hunt** - when price is being wicked toward the 8% ROI SL by a
   low-conviction liquidity sweep while the 15m HTF trend still agrees with
   the position, widen the exchange-side SL to 10% ROI (hard cap 12% ROI)
   before the hunt triggers.  Restore the tighter 8% SL once price recovers.
3. **Regime-flip defence** - a confirmed 5m/15m BOS against the position
   tightens the SL to breakeven + fee buffer when in profit, or exits cleanly
   when the bounce fails.
4. **Profit trailing lock** - at >= +8% ROI the SL is ratcheted into profit
   (+3% to +5% ROI lock) so a winner can never round-trip into a loss.
5. **AI escalation** - inside the danger zone (ROI <= -5.5%) or on a regime
   shift, a fast ``deepseek-chat`` sub-agent is asked to confirm
   ``WIDEN_SL_TO_10_ROI`` vs ``HOLD_SL`` vs ``EXIT_ON_BOUNCE``.  A deterministic
   rule-based fallback is used whenever the LLM times out or returns junk.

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
from services.llm_service import extract_json_object

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunables (also exported for tests)
# ---------------------------------------------------------------------------

GUARDIAN_TICK_SECONDS = 3.0
INITIAL_SL_ROI = 0.08          # 8% ROI = 1.60% price at 5x
TP1_ROI = 0.12                 # 12% ROI = 2.40% price at 5x
TP2_ROI = 0.14                 # 14% ROI = 2.80% price at 5x
ANTI_HUNT_TRIGGER_ROI = -6.0   # enter stop-hunt defence zone
ANTI_HUNT_TARGET_ROI = -10.0   # widen from 8% -> 10% ROI
ANTI_HUNT_SECOND_TARGET_ROI = -12.0
MAX_DYNAMIC_SL_ROI = 0.12      # HARD CAP: never widen past 12% ROI
RESTORE_SL_ROI = -8.0          # restore tighter SL once recovered
RESTORE_TRIGGER_ROI = -4.0
PROFIT_LOCK_TRIGGER_ROI = 8.0
PROFIT_LOCK_ROI = 3.0
PROFIT_LOCK_MAX_ROI = 5.0
BREAKEVEN_LOCK_ROI = 0.5
DANGER_AI_ROI = -5.5
AI_COOLDOWN_SECONDS = 30.0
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
    clamped to the 12% ROI hard cap.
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

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "LivePosition":
        def _f(key: str, default: float = 0.0) -> float:
            try:
                return float(raw.get(key) or default)
            except (TypeError, ValueError):
                return default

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
        )

    @property
    def key(self) -> str:
        return f"{self.broker}:{_normalize_symbol(self.symbol)}:{self.side}"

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
        return self.current_sl <= 0 or self.tp_count < 1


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
    badge: str = "🛡️ Active Tracking | Anti-Hunt SL: 8%→10% ROI"
    status: str = "ACTIVE_TRACKING"
    ai_last_ts: float = 0.0
    ai_last_action: str = ""
    widened: bool = False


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
        return GuardianDecision(
            action="PROTECT",
            reason=(
                f"naked live position (SL={position.current_sl:.8g}, "
                f"TPs={position.tp_count}); attaching 8% ROI SL + TP1/TP2"
            ),
            sl_roi_pct=-INITIAL_SL_ROI * 100.0,
            badge="🛡️ Protected | Native SL 8% + TP1/TP2 attached",
            severity="warning",
        )

    # 2. Confirmed regime flip against the position.
    flip, flip_reason = detect_regime_flip(position.side, snap5, snap15)
    if flip:
        if roi > 2.0:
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
        if roi <= -10.0:
            return GuardianDecision(
                action="CLOSE",
                reason=f"{flip_reason}; drawdown {roi:+.2f}% beyond recovery envelope",
                badge="🚨 Regime Flip | Closing failed position",
                severity="critical",
                ai_used=bool(ai_action),
            )
        if ai_action == "EXIT_ON_BOUNCE":
            return GuardianDecision(
                action="CLOSE",
                reason=f"{flip_reason}; AI confirmed EXIT_ON_BOUNCE",
                badge="🚨 AI Exit | Regime flip confirmed",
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
                action="CLOSE",
                reason=f"{flip_reason}; failed bounce at {roi:+.2f}%",
                badge="🚨 Regime Flip | Closing failed bounce",
                severity="critical",
                ai_used=bool(ai_action),
            )
        target = ANTI_HUNT_TARGET_ROI
        return GuardianDecision(
            action="WIDEN_SL",
            reason=f"{flip_reason}; letting 10% anti-hunt SL catch the bounce",
            sl_roi_pct=target,
            sl_price=safe_sl_price(
                entry_price=position.entry_price,
                side=position.side,
                target_roi_pct=target,
                leverage=position.leverage,
                mark_price=position.mark_price,
                tick_size=position.tick_size,
            ),
            badge="⚠️ Regime Flip | Anti-hunt SL 10% ROI",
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

    # 4. Danger / stop-hunt zone.
    if roi <= DANGER_AI_ROI:
        hunt, hunt_reason = detect_stop_hunt(position.side, snap5, snap15)
        if ai_action == "EXIT_ON_BOUNCE":
            return GuardianDecision(
                action="CLOSE",
                reason=f"AI confirmed EXIT_ON_BOUNCE at ROI {roi:+.2f}%",
                badge="🚨 AI Exit | Bounce failed",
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
            # Already at/beyond the first widened stop?
            if sl_roi is not None and sl_roi <= (ANTI_HUNT_TARGET_ROI + 0.1):
                if roi <= -9.0 and sl_roi > (ANTI_HUNT_SECOND_TARGET_ROI + 0.1):
                    target = ANTI_HUNT_SECOND_TARGET_ROI
                else:
                    return GuardianDecision(
                        action="HOLD",
                        reason=(
                            f"{hunt_reason}; SL already widened to {sl_roi:+.2f}% ROI "
                            f"(hard cap {MAX_DYNAMIC_SL_ROI:.0%})"
                        ),
                        badge="🛡️ Anti-Hunt Active | SL 10% ROI",
                        severity="warning",
                        ai_used=bool(ai_action),
                    )
            else:
                target = ANTI_HUNT_TARGET_ROI
            return GuardianDecision(
                action="WIDEN_SL",
                reason=f"{hunt_reason}; widening SL to defeat the stop-hunt",
                sl_roi_pct=target,
                sl_price=safe_sl_price(
                    entry_price=position.entry_price,
                    side=position.side,
                    target_roi_pct=target,
                    leverage=position.leverage,
                    mark_price=position.mark_price,
                    tick_size=position.tick_size,
                ),
                badge=f"🛡️ Anti-Hunt Active | SL 8%→{abs(target):.0f}% ROI",
                severity="warning",
                ai_used=bool(ai_action),
            )

        if ai_action == "WIDEN_SL_TO_10_ROI":
            target = ANTI_HUNT_TARGET_ROI
            if sl_roi is not None and sl_roi <= (target + 0.1):
                target = ANTI_HUNT_SECOND_TARGET_ROI
            return GuardianDecision(
                action="WIDEN_SL",
                reason=f"AI confirmed WIDEN_SL_TO_10_ROI at ROI {roi:+.2f}%",
                sl_roi_pct=target,
                sl_price=safe_sl_price(
                    entry_price=position.entry_price,
                    side=position.side,
                    target_roi_pct=target,
                    leverage=position.leverage,
                    mark_price=position.mark_price,
                    tick_size=position.tick_size,
                ),
                badge="🛡️ AI Anti-Hunt | SL widened",
                severity="warning",
                ai_used=True,
            )

        return GuardianDecision(
            action="HOLD",
            reason=f"ROI {roi:+.2f}% in danger zone; no sweep/flip confirmation",
            badge="🛡️ Danger Watch | SL protected",
            severity="warning",
        )

    # 5. Recovered from the widened envelope -> restore the tighter 8% SL.
    #    Only touch a stop that is inside the guardian's 10%-12% widened band;
    #    a pre-existing venue/system stop (e.g. the legacy 15% ROI bracket) is
    #    left alone rather than silently tightened under the position.
    if (
        sl_roi is not None
        and (RESTORE_SL_ROI - 0.5) >= sl_roi >= (ANTI_HUNT_SECOND_TARGET_ROI - 0.5)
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
            badge="🛡️ Active Tracking | Anti-Hunt SL restored 8% ROI",
        )

    return GuardianDecision(
        action="HOLD",
        reason=f"ROI {roi:+.2f}% within normal envelope",
        badge="🛡️ Active Tracking | Anti-Hunt SL: 8%→10% ROI",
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
        out: list[dict[str, Any]] = []
        positions = data.get("positions") or {}
        if isinstance(positions, dict):
            for broker, rows in positions.items():
                for row in rows or []:
                    item = dict(row)
                    item.setdefault("broker", broker)
                    out.append(item)
        elif isinstance(positions, list):
            out.extend(positions)
        return out

    async def apply_action(
        self,
        position: LivePosition,
        action: str,
        *,
        sl_roi_pct: float | None,
        reason: str,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "broker": position.broker,
            "symbol": position.symbol,
            "side": position.side,
            "action": action,
            "reason": reason,
            "sl_roi_pct": sl_roi_pct,
        }
        return await self._post("/internal/guardian/apply", payload)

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
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                api_key=api_key,
                base_url=str(getattr(self.settings, "deepseek_api_base", "") or ""),
                model=str(getattr(self.settings, "deepseek_model", "") or "deepseek-chat"),
                temperature=0.0,
                max_tokens=220,
                timeout=float(getattr(self.settings, "deepseek_timeout", 15.0) or 15.0),
                max_retries=0,
            )
        except Exception as exc:
            logger.warning("guardian AI init failed: %s", exc)
            self._failed = True
            return None
        return self._llm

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
- WIDEN_SL_TO_10_ROI: wick is a low-conviction liquidity sweep and HTF trend still agrees; widen SL to 10% ROI (never >12%).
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
    container_dir = Path("/app/data")
    if container_dir.exists() and os.access(container_dir, os.W_OK):
        return container_dir / "live_guardian_state.json"
    return Path("data/live_guardian_state.json")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


class LivePositionGuardian:
    """Always-on 3s live-position guardian orchestrator."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: GuardianGateway | None = None,
        ai: GuardianAI | None = None,
        state_path: Path | str | None = None,
        tick_seconds: float = GUARDIAN_TICK_SECONDS,
        clock: Callable[[], float] = time.time,
    ):
        self.settings = settings or get_settings()
        self.gateway = gateway or ReceiverGateway(self.settings)
        self.ai = ai or GuardianAI(self.settings)
        self.state_path = Path(state_path) if state_path else resolve_guardian_state_path()
        self.tick_seconds = max(1.0, float(tick_seconds))
        self.clock = clock
        self._states: dict[str, PositionGuardianState] = {}
        self._recent_actions: list[dict[str, Any]] = []
        self._task: asyncio.Task[Any] | None = None
        self._stop = asyncio.Event()
        self.last_tick_ts: float = 0.0
        self.last_tick_summary: dict[str, Any] = {}
        self._tick_lock = asyncio.Lock()

    # -- lifecycle -----------------------------------------------------
    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="live-position-guardian")
        logger.info(
            "LIVE_GUARDIAN_START | tick=%.1fs | state=%s",
            self.tick_seconds,
            self.state_path,
        )

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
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
            positions = await self.gateway.list_live_positions()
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
                    state.peak_roi_pct = max(state.peak_roi_pct, pos.roi_pct)

                    decision = evaluate_position(
                        pos,
                        state=state,
                        snap5=None,
                        snap15=None,
                        now_ts=now,
                    )
                    snap5: TimeframeSnapshot | None = None
                    snap15: TimeframeSnapshot | None = None

                    # Naked positions are protected immediately; only spend
                    # candle/LLM work when the position already has protection.
                    if decision.action != "PROTECT":
                        symbol = ccxt_symbol(pos.symbol, pos.broker)
                        raw_1m, raw_5m, raw_15m = await asyncio.gather(
                            self.gateway.fetch_ohlcv(symbol, "1m", 90),
                            self.gateway.fetch_ohlcv(symbol, "5m", 120),
                            self.gateway.fetch_ohlcv(symbol, "15m", 120),
                            return_exceptions=True,
                        )
                        snap5 = build_timeframe_snapshot(
                            raw_5m if isinstance(raw_5m, list) else [], "5m"
                        )
                        snap15 = build_timeframe_snapshot(
                            raw_15m if isinstance(raw_15m, list) else [], "15m"
                        )
                        hunt, hunt_reason = detect_stop_hunt(pos.side, snap5, snap15)
                        flip, flip_reason = detect_regime_flip(pos.side, snap5, snap15)

                        ai_action: str | None = None
                        needs_ai = (
                            pos.roi_pct <= DANGER_AI_ROI or flip
                        ) and (now - state.ai_last_ts) >= AI_COOLDOWN_SECONDS
                        if needs_ai:
                            try:
                                ai_action = await self.ai.confirm(
                                    pos,
                                    snap5=snap5,
                                    snap15=snap15,
                                    hunt_reason=hunt_reason,
                                    flip_reason=flip_reason,
                                )
                            except Exception as exc:
                                logger.warning("guardian AI escalation failed: %s", exc)
                                ai_action = None
                            state.ai_last_ts = now
                            if ai_action:
                                state.ai_last_action = ai_action

                        decision = evaluate_position(
                            pos,
                            snap5=snap5,
                            snap15=snap15,
                            state=state,
                            ai_action=ai_action,
                            now_ts=now,
                        )

                    result: dict[str, Any] = {"ok": False, "skipped": True}
                    if decision.action != "HOLD":
                        result = await self.gateway.apply_action(
                            pos,
                            decision.action,
                            sl_roi_pct=decision.sl_roi_pct,
                            reason=decision.reason,
                        )
                        action_row = {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "time_ms": int(now * 1000),
                            "broker": pos.broker,
                            "symbol": pos.symbol,
                            "side": pos.side,
                            "roi_pct": round(pos.roi_pct, 4),
                            "action": decision.action,
                            "old_sl": round(pos.current_sl, 8),
                            "new_sl": round(decision.sl_price, 8)
                            if decision.sl_price
                            else None,
                            "sl_roi_pct": decision.sl_roi_pct,
                            "reason": decision.reason,
                            "ok": bool(result.get("ok", True)),
                        }
                        actions.append(action_row)
                        self._recent_actions.append(action_row)
                        self._recent_actions = self._recent_actions[-50:]
                        logger.info(
                            "LIVE_GUARDIAN | %s | %s | ROI=%+.2f%% | Action=%s | "
                            "OldSL=%.8g -> NewSL=%.8g | Reason=%s",
                            pos.broker,
                            pos.symbol,
                            pos.roi_pct,
                            decision.action,
                            pos.current_sl,
                            decision.sl_price or pos.current_sl,
                            decision.reason,
                        )
                        if decision.action in SL_ADJUST_ACTIONS:
                            should_alert = (
                                state.last_action != decision.action
                                or (now - state.last_action_ts) >= 15.0
                            )
                            if should_alert:
                                await self._alert(pos, decision)

                        state.last_action = decision.action
                        state.last_action_ts = now
                        state.last_reason = decision.reason
                        state.widened = bool(
                            decision.sl_roi_pct is not None
                            and decision.sl_roi_pct <= ANTI_HUNT_TARGET_ROI + 0.1
                        )
                    elif state.last_action_ts <= 0:
                        state.last_action = "HOLD"
                        state.last_reason = decision.reason

                    state.badge = decision.badge or state.badge
                    state.status = _status_for(decision, state)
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

    async def _alert(self, pos: LivePosition, decision: GuardianDecision) -> None:
        arrow = "8%→10% ROI" if decision.action == "WIDEN_SL" else decision.action
        text = (
            f"🛡️ <b>Live Guardian</b> | {pos.broker.upper()} {pos.symbol} {pos.side}\n"
            f"ROI: <b>{pos.roi_pct:+.2f}%</b> | Action: <b>{decision.action}</b> ({arrow})\n"
        )
        if decision.sl_price is not None:
            text += f"SL: {pos.current_sl:.8g} → {decision.sl_price:.8g}\n"
        text += f"Reason: {decision.reason}"
        await self.gateway.send_telegram(text)

    async def _publish(self, *, seen: set[str], errors: list[str]) -> None:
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
        payload = {
            "schema": 1,
            "updated_at": now_iso,
            "tick_seconds": self.tick_seconds,
            "anti_hunt_sl": "8%→10% ROI",
            "max_dynamic_sl_roi": MAX_DYNAMIC_SL_ROI,
            "positions": positions_payload,
            "recent_actions": self._recent_actions[-20:],
            "errors": errors,
        }
        try:
            _atomic_write_json(self.state_path, payload)
        except Exception as exc:
            logger.warning("guardian local state write failed: %s", exc)
        try:
            await self.gateway.publish_state(payload)
        except Exception as exc:
            logger.debug("guardian remote state publish failed: %s", exc)


def _status_for(decision: GuardianDecision, state: PositionGuardianState) -> str:
    if decision.action in {"WIDEN_SL", "PROTECT"}:
        return "ANTI_HUNT"
    if decision.action == "CLOSE":
        return "REGIME_FLIP"
    if decision.action == "TIGHTEN_SL":
        return "PROFIT_LOCK" if "Profit" in decision.badge else "REGIME_FLIP"
    if decision.action == "RESTORE_SL":
        return "ACTIVE_TRACKING"
    if state.widened:
        return "ANTI_HUNT"
    return "ACTIVE_TRACKING"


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
        _guardian = LivePositionGuardian(settings=cfg, gateway=gateway)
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
