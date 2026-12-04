"""Deterministic mtf_regime_momentum_15m strategy and legacy breakout helpers.

The active detector is :meth:`StrategyService.detect_mtf_regime_momentum`:
15m BOS/CHOCH momentum confirmed by 15m+1h EMA/VWAP regime polarity, ADX(14)
and a 1.60x volume spike. Legacy Donchian/CM_MacD helpers remain for explicit
rollback and existing position-controller tests, but are not used by the live
workflow under the default strategy name.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
import logging
import time
from typing import Any, Literal

import pandas as pd

from models.state import BreakoutSignal, MarketData

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FiveMinRiskTiers:
    """5m-calibrated Stop Loss, Breakeven, and Multi-Tier Take Profit levels."""
    direction: Literal["long", "short"]
    entry_price: float
    stop_loss: float
    breakeven_price: float
    tp1: float
    tp2: float
    tp3: float
    tp1_close_pct: float
    tp2_close_pct: float
    tp3_close_pct: float
    sl_distance: float
    round_trip_cost_pct: float
    blended_rr: float


def evaluate_5m_reversal(
    df_5m: pd.DataFrame,
    position_side: str,
) -> tuple[bool, bool, str]:
    """
    Evaluate closed 5m candles to detect trend reversal or momentum weakening against an open position.
    Uses `df_5m.iloc[:-1]` (closed candles only) so intra-candle wick noise is ignored.

    Returns:
        (is_reversed, is_weakening, reason)
    """
    if df_5m is None or len(df_5m) < 12:
        return False, False, "insufficient_5m_candles"

    closed = df_5m.iloc[:-1]
    if len(closed) < 10:
        return False, False, "insufficient_closed_5m_candles"

    closes = closed["close"]
    highs = closed["high"]
    lows = closed["low"]

    ema_9 = closes.ewm(span=9, adjust=False).mean()
    ema_21 = closes.ewm(span=21, adjust=False).mean()
    ema_12 = closes.ewm(span=12, adjust=False).mean()
    ema_26 = closes.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_sig

    last_close = float(closes.iloc[-1])
    e9_now = float(ema_9.iloc[-1])
    e9_prev = float(ema_9.iloc[-2])
    e21_now = float(ema_21.iloc[-1])
    hist_now = float(macd_hist.iloc[-1])
    hist_prev = float(macd_hist.iloc[-2])

    # Recent 5-bar swing high/low prior to the latest closed candle
    recent_swing_low = float(lows.iloc[-6:-1].min())
    recent_swing_high = float(highs.iloc[-6:-1].max())

    side_norm = position_side.strip().lower()
    is_long = side_norm in ("long", "buy")

    if is_long:
        ema_bear_cross = e9_now < e21_now and hist_now < 0
        swing_break = last_close < recent_swing_low and hist_now < hist_prev
        if ema_bear_cross:
            return True, True, "5m_ema9_below_ema21_and_negative_macd"
        if swing_break:
            return True, True, "5m_closed_below_recent_swing_low"
        weakening = (last_close < e9_now and e9_now < e9_prev) or (hist_now < 0 and hist_now < hist_prev)
        return False, weakening, "5m_long_momentum_weakening" if weakening else "5m_trend_intact"
    else:
        ema_bull_cross = e9_now > e21_now and hist_now > 0
        swing_break = last_close > recent_swing_high and hist_now > hist_prev
        if ema_bull_cross:
            return True, True, "5m_ema9_above_ema21_and_positive_macd"
        if swing_break:
            return True, True, "5m_closed_above_recent_swing_high"
        weakening = (last_close > e9_now and e9_now > e9_prev) or (hist_now > 0 and hist_now > hist_prev)
        return False, weakening, "5m_short_momentum_weakening" if weakening else "5m_trend_intact"


class CMacDUltMTF:
    """CM_MacD_Ult_MTF breakout signal logic.

    Parameters (all defaults match the classic ThinkScript / TradingView setup):
      fastLength=12, slowLength=26, signalLength=9, source=close
    Uses closed candles only to avoid forming-candle false signals.
    """
    def __init__(
        self,
        fast_length: int = 12,
        slow_length: int = 26,
        signal_length: int = 9,
        source: str = "close",
    ):
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.signal_length = signal_length
        self.source = source

    def _ema(self, series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    def _sma(self, series: pd.Series, period: int) -> pd.Series:
        return series.rolling(window=period).mean()

    def compute(
        self,
        df: pd.DataFrame,
        use_current_res: bool = True,
        res: str | None = None,
    ) -> dict[str, Any]:
        """Compute MACD and the four histogram directional states.

        If `use_current_res` is True the DataFrame is assumed to already be
        the resolved timeframe (e.g. 5m) and the latest closed candle is used.
        If `res` is given (e.g. "15m") the DataFrame must contain that
        timeframe's closed candles.
        """
        src = self.source if self.source != "close" else "close"
        close = df["close"]

        macd_line = self._ema(close, self.fast_length) - self._ema(close, self.slow_length)
        signal_line = self._sma(macd_line, self.signal_length)
        hist = macd_line - signal_line

        # Use only the last *closed* candle so volume/breakout levels are
        # comparable across scans (no partial-candle artifacts).
        hist_now = float(hist.iloc[-1])
        hist_prev = float(hist.iloc[-2]) if len(hist) >= 2 else 0.0
        macd_now = float(macd_line.iloc[-1])
        signal_now = float(signal_line.iloc[-1])

        # Four directional states
        histA_IsUp = hist_now > 0 and hist_now > hist_prev   # hist rising from positive
        histA_IsDown = hist_now > 0 and hist_now < hist_prev  # hist falling from positive
        histB_IsDown = hist_now <= 0 and hist_now < hist_prev # hist falling into negative
        histB_IsUp = hist_now <= 0 and hist_now > hist_prev   # hist rising into negative

        return {
            "macd": macd_now,
            "signal": signal_now,
            "hist": hist_now,
            "hist_prev": hist_prev,
            "macd_cross_up": macd_now > signal_now and hist_prev <= 0,  # cross from below
            "macd_cross_down": macd_now < signal_now and hist_prev >= 0,  # cross from above
            "histA_IsUp": histA_IsUp,
            "histA_IsDown": histA_IsDown,
            "histB_IsDown": histB_IsDown,
            "histB_IsUp": histB_IsUp,
        }


class StrategyService:
    """Pure Python 5m-calibrated breakout detection and multi-tier SL/TP risk calculation."""

    def __init__(
        self,
        atr_period: int = 14,
        atr_multiplier_sl: float = 1.35,
        atr_multiplier_tp: float = 2.8,
        min_risk_reward: float = 1.2,
        breakout_lookback: int = 20,
        volume_spike_multiplier: float = 2.0,
        min_candle_body_ratio: float = 0.5,
        require_candle_body: bool = False,
        tp1_r_mult: float = 1.0,
        tp2_r_mult: float = 1.8,
        tp3_r_mult: float = 2.8,
        tp1_atr_min_mult: float = 0.70,
        tp2_atr_min_mult: float = 1.30,
        tp3_atr_min_mult: float = 2.10,
        tp1_close_pct: float = 0.50,
        tp2_close_pct: float = 0.50,
        tp3_close_pct: float = 0.0,
        sl_min_pct: float = 0.0035,
        sl_max_atr_mult: float = 2.0,
        sl_max_pct: float = 0.018,
        taker_fee_rate: float = 0.00055,
        slippage_buffer_pct: float = 0.0005,
        min_tp_fee_mult: float = 2.5,
        macd_fast_length: int = 12,
        macd_slow_length: int = 26,
        macd_signal_length: int = 9,
        macd_source: str = "close",
        exhaustion_atr_mult: float = 1.8,
        max_breakout_wick_ratio: float = 0.35,
        min_breakout_volume_multiplier: float = 1.75,
        max_single_bar_spike_pct: float = 0.01,
        require_htf_alignment: bool = True,
    ):
        self.atr_period = atr_period
        self.atr_multiplier_sl = atr_multiplier_sl
        self.atr_multiplier_tp = atr_multiplier_tp
        self.min_risk_reward = min_risk_reward
        self.breakout_lookback = breakout_lookback
        self.volume_spike_multiplier = volume_spike_multiplier
        self.min_candle_body_ratio = min_candle_body_ratio
        self.require_candle_body = require_candle_body
        self.tp1_r_mult = tp1_r_mult
        self.tp2_r_mult = tp2_r_mult
        self.tp3_r_mult = tp3_r_mult
        self.tp1_atr_min_mult = tp1_atr_min_mult
        self.tp2_atr_min_mult = tp2_atr_min_mult
        self.tp3_atr_min_mult = tp3_atr_min_mult
        self.tp1_close_pct = tp1_close_pct
        self.tp2_close_pct = tp2_close_pct
        self.tp3_close_pct = tp3_close_pct
        self.sl_min_pct = sl_min_pct
        self.sl_max_atr_mult = sl_max_atr_mult
        self.sl_max_pct = sl_max_pct
        self.taker_fee_rate = taker_fee_rate
        self.slippage_buffer_pct = slippage_buffer_pct
        self.min_tp_fee_mult = min_tp_fee_mult
        self.exhaustion_atr_mult = float(exhaustion_atr_mult)
        self.max_breakout_wick_ratio = float(max_breakout_wick_ratio)
        self.min_breakout_volume_multiplier = float(min_breakout_volume_multiplier)
        self.max_single_bar_spike_pct = float(max_single_bar_spike_pct)
        self.require_htf_alignment = bool(require_htf_alignment)
        # The closed-candle rule requires at least a 1.75x 20-bar volume surge.
        self.volume_spike_multiplier = max(
            float(volume_spike_multiplier), self.min_breakout_volume_multiplier
        )
        self.macd = CMacDUltMTF(
            fast_length=macd_fast_length,
            slow_length=macd_slow_length,
            signal_length=macd_signal_length,
            source=macd_source,
        )

    def calculate_5m_sl_tp_tiers(
        self,
        *,
        entry_price: float,
        direction: Literal["long", "short"],
        atr_5m: float,
        swing_low_5m: float = 0.0,
        swing_high_5m: float = 0.0,
    ) -> FiveMinRiskTiers:
        """
        Calculate 5m-calibrated Stop Loss and reachable TP1 / TP2 / TP3 targets:
        - SL: Beyond 5m swing noise / 1.2x-1.5x ATR(5m), floored above spread+wicks, capped cleanly.
        - TP1 (~1.0R, 45%), TP2 (~1.8R, 30%), TP3 (~2.8R, 25%): Realistic 5m targets clearing fees.
        """
        if entry_price <= 0:
            raise ValueError("entry_price must be positive")
        eff_atr = atr_5m if atr_5m > 0 else entry_price * 0.005

        round_trip_cost_pct = (2.0 * self.taker_fee_rate) + self.slippage_buffer_pct
        min_fee_dist = entry_price * round_trip_cost_pct * self.min_tp_fee_mult
        min_sl_floor = max(entry_price * self.sl_min_pct, min_fee_dist)
        max_sl_cap = min(
            max(min_sl_floor * 1.2, eff_atr * self.sl_max_atr_mult),
            entry_price * self.sl_max_pct,
        )
        max_sl_cap = max(max_sl_cap, min_sl_floor)

        atr_sl_dist = eff_atr * self.atr_multiplier_sl

        if direction == "long":
            swing_dist = (
                (entry_price - (swing_low_5m - 0.15 * eff_atr))
                if 0 < swing_low_5m < entry_price
                else atr_sl_dist
            )
            raw_sl_dist = max(atr_sl_dist, min(swing_dist, eff_atr * 1.6))
        else:
            swing_dist = (
                ((swing_high_5m + 0.15 * eff_atr) - entry_price)
                if swing_high_5m > entry_price
                else atr_sl_dist
            )
            raw_sl_dist = max(atr_sl_dist, min(swing_dist, eff_atr * 1.6))

        sl_dist = min(max(raw_sl_dist, min_sl_floor), max_sl_cap)

        # Reachable 5m multi-tier TP distances (guaranteed > round-trip fees + spread)
        tp1_dist = max(sl_dist * self.tp1_r_mult, eff_atr * self.tp1_atr_min_mult, min_fee_dist)
        tp2_dist = max(sl_dist * self.tp2_r_mult, eff_atr * self.tp2_atr_min_mult, tp1_dist * 1.35)
        tp3_dist = max(sl_dist * self.tp3_r_mult, eff_atr * self.tp3_atr_min_mult, tp2_dist * 1.35)

        if direction == "long":
            sl_px = entry_price - sl_dist
            be_px = entry_price * (1.0 + round_trip_cost_pct)
            tp1_px = entry_price + tp1_dist
            tp2_px = entry_price + tp2_dist
            tp3_px = entry_price + tp3_dist
        else:
            sl_px = entry_price + sl_dist
            be_px = max(entry_price * 0.01, entry_price * (1.0 - round_trip_cost_pct))
            tp1_px = max(entry_price * 0.01, entry_price - tp1_dist)
            tp2_px = max(entry_price * 0.005, entry_price - tp2_dist)
            tp3_px = max(entry_price * 0.002, entry_price - tp3_dist)

        weighted_reward = (
            tp1_dist * self.tp1_close_pct
            + tp2_dist * self.tp2_close_pct
            + tp3_dist * self.tp3_close_pct
        )
        blended_rr = weighted_reward / sl_dist if sl_dist > 0 else 0.0

        return FiveMinRiskTiers(
            direction=direction,
            entry_price=entry_price,
            stop_loss=sl_px,
            breakeven_price=be_px,
            tp1=tp1_px,
            tp2=tp2_px,
            tp3=tp3_px,
            tp1_close_pct=self.tp1_close_pct,
            tp2_close_pct=self.tp2_close_pct,
            tp3_close_pct=self.tp3_close_pct,
            sl_distance=sl_dist,
            round_trip_cost_pct=round_trip_cost_pct,
            blended_rr=blended_rr,
        )

    def _candle_body_confirms(self, market_data: MarketData, direction: str) -> tuple[bool, float]:
        """Require a clean directional body on the latest closed candle.

        Returns ``(ok, body_ratio)``. When no OHLCV is attached (e.g. unit-test
        paths) the check is skipped so callers can still exercise the strategy.
        """
        if not market_data.ohlcv:
            return True, 0.0
        if not getattr(self, "require_candle_body", False):
            return True, 0.0
        last = market_data.ohlcv[-1]
        try:
            high = float(last.high)
            low = float(last.low)
            open_px = float(last.open)
            close_px = float(last.close)
        except (TypeError, ValueError, AttributeError):
            return True, 0.0
        candle_range = high - low
        body = abs(close_px - open_px)
        body_ratio = (body / candle_range) if candle_range > 0 else 0.0
        bullish = close_px > open_px
        if direction == "long":
            ok = bullish and body_ratio >= self.min_candle_body_ratio
        else:
            ok = (not bullish) and body_ratio >= self.min_candle_body_ratio
        return ok, body_ratio

    @staticmethod
    def _last_closed_candle(market_data: MarketData) -> dict[str, float] | None:
        """Return the just-closed 5m candle's OHLCV/close-time metadata."""
        if not market_data.ohlcv:
            return None
        last = market_data.ohlcv[-1]
        try:
            open_px = float(last.open)
            high = float(last.high)
            low = float(last.low)
            close_px = float(last.close)
            volume = float(last.volume)
        except (TypeError, ValueError, AttributeError):
            return None
        candle_range = high - low
        if candle_range <= 0 or close_px <= 0:
            return None
        open_ts = int(getattr(last, "timestamp", 0) or 0)
        # CCXT candle timestamps are bar-open times. The confirmation timeframe is 5m
        # (60s); fall back to 5m (300s) for legacy 5m market data.
        tf = str(getattr(market_data, "timeframe", "5m") or "5m").strip().lower()
        bar_ms = 60_000 if tf in {"1m", "1min", "min", "minute"} else 300_000
        close_ts = (open_ts + bar_ms) if open_ts > 0 else 0
        return {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close_px,
            "volume": volume,
            "range": candle_range,
            "close_ts": float(close_ts),
            "upper_wick": high - max(open_px, close_px),
            "lower_wick": min(open_px, close_px) - low,
        }

    @staticmethod
    def _apply_candle_metadata(signal: BreakoutSignal, candle: dict[str, float] | None, direction: str) -> None:
        if not candle:
            return
        signal.breakout_candle_open = float(candle["open"])
        signal.breakout_candle_close = float(candle["close"])
        signal.breakout_candle_high = float(candle["high"])
        signal.breakout_candle_low = float(candle["low"])
        signal.breakout_candle_range = float(candle["range"])
        signal.breakout_candle_volume = float(candle["volume"])
        wick = float(candle["upper_wick"] if direction == "long" else candle["lower_wick"])
        signal.breakout_candle_wick_ratio = wick / float(candle["range"])
        signal.breakout_candle_close_ts = int(candle["close_ts"])

    @staticmethod
    def evaluate_timeframe_bias(df: pd.DataFrame, *, lookback: int = 20) -> dict[str, Any]:
        """EMA trend + BOS/CHOCH swing levels for a closed-candle DataFrame.

        Returns ``trend`` (bullish/bearish/neutral), ``bos`` (bullish/bearish/none)
        and the prior swing high/low used by the clear-path gate.
        """
        empty = {
            "trend": "neutral",
            "bos": "none",
            "ema_fast": 0.0,
            "ema_slow": 0.0,
            "swing_high": 0.0,
            "swing_low": 0.0,
        }
        if df is None or len(df) < 50:
            return empty
        closes = df["close"].astype(float)
        highs = df["high"].astype(float)
        lows = df["low"].astype(float)
        ema_fast = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        ema_slow = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        win = min(lookback, max(2, len(df) - 1))
        swing_high = float(highs.iloc[-(win + 1):-1].max())
        swing_low = float(lows.iloc[-(win + 1):-1].min())
        last = float(closes.iloc[-1])
        bos = "bullish" if last > swing_high else ("bearish" if last < swing_low else "none")
        ema_bull = ema_fast > ema_slow
        ema_bear = ema_fast < ema_slow
        if ema_bull and bos != "bearish":
            trend = "bullish"
        elif ema_bear and bos != "bullish":
            trend = "bearish"
        else:
            trend = "neutral"
        return {
            "trend": trend,
            "bos": bos,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "swing_high": swing_high,
            "swing_low": swing_low,
        }

    @staticmethod
    def clear_path_to_tp1(
        *,
        direction: str,
        entry_price: float,
        tp1_price: float,
        resistance_15m: float,
        support_15m: float,
    ) -> tuple[bool, str]:
        """Reject if an opposing swing sits too close to entry before TP1.

        SHORTs use the relaxed ``underlying_support_blocks_tp1`` rule: a support
        swing only blocks when it is closer to entry than 50% of the entry-to-
        TP1 distance. A major swing near/at TP1 no longer blocks an otherwise
        valid downtrend continuation.
        """
        if direction == "long":
            if 0 < resistance_15m < tp1_price and resistance_15m > entry_price:
                return False, "opposing_15m_resistance_before_tp1"
        else:
            tp_distance = abs(float(entry_price) - float(tp1_price))
            if 0 < support_15m < entry_price:
                support_distance = float(entry_price) - float(support_15m)
                if tp_distance > 0 and support_distance < 0.50 * tp_distance:
                    return False, "opposing_15m_support_before_tp1"
        return True, "clear_path"

    @staticmethod
    def calculate_vwap(df: pd.DataFrame) -> float:
        """Volume-weighted average price of the closed-candle window."""
        if df is None or df.empty:
            return 0.0
        try:
            typical = (
                df["high"].astype(float)
                + df["low"].astype(float)
                + df["close"].astype(float)
            ) / 3.0
            volume = df["volume"].astype(float)
            total = float(volume.sum())
            if total <= 0:
                return 0.0
            return float((typical * volume).sum() / total)
        except Exception:
            return 0.0

    def detect_mtf_regime_momentum(
        self,
        market_data: MarketData,
        diagnostics: dict[str, Any] | None = None,
        *,
        min_adx: float = 22.0,
        min_volume_ratio: float = 1.6,
        require_15m_bos: bool = True,
    ) -> BreakoutSignal | None:
        """Bidirectional 15m regime + momentum entry confirmed by 1h structure.

        LONG is allowed only when 15m **and** 1h close > EMA20 > EMA50 and
        close > VWAP. SHORT is the exact mirror. ADX(14) and the volume spike
        are hard gates, and a fresh 15m BOS/CHOCH is required in the trade
        direction. This replaces the old one-sided bearish continuation brain.
        """
        diag = diagnostics if diagnostics is not None else {}

        def _mark(reason: str, **extra: Any) -> None:
            diag["reason"] = reason
            diag["strategy"] = "mtf_regime_momentum_15m"
            diag.update(extra)

        if market_data is None:
            _mark("no_market_data")
            return None

        if getattr(market_data, "ohlcv", None):
            from services.volatility_guard import evaluate_whipsaw_and_stop_hunt

            ws_pre = evaluate_whipsaw_and_stop_hunt(market_data.ohlcv)
            if not ws_pre.allowed:
                _mark(
                    ws_pre.reason,
                    wick_ratio=ws_pre.wick_ratio,
                    flip_rate=ws_pre.flip_rate,
                    detail=ws_pre.detail,
                )
                return None

        close15 = float(
            market_data.closed_candle_close_15m or market_data.current_price or 0.0
        )
        close1h = float(market_data.closed_candle_close_1h or 0.0)
        ema20_15 = float(market_data.ema_20_15m or 0.0)
        ema50_15 = float(market_data.ema_50_15m or 0.0)
        ema20_1h = float(market_data.ema_20_1h or 0.0)
        ema50_1h = float(market_data.ema_50_1h or 0.0)
        vwap15 = float(market_data.vwap_15m or 0.0)
        vwap1h = float(market_data.vwap_1h or 0.0)
        adx15 = float(market_data.adx_15m or market_data.adx or 0.0)
        vol_ratio = float(market_data.volume_ratio_15m or 0.0)
        if vol_ratio <= 0 and market_data.volume_avg_20 > 0:
            # MarketData has no ``volume_ratio`` attribute; derive the 5m
            # multiple from the raw volume fields when the 15m aggregate is
            # unavailable so we never raise AttributeError mid-cycle.
            vol_ratio = float(market_data.volume_current) / float(
                market_data.volume_avg_20
            )
        if min(close15, close1h, ema20_15, ema50_15, ema20_1h, ema50_1h, vwap15, vwap1h) <= 0:
            # Even if 1h fields are missing, allow the CAPITAL_PROTECTION_STANDBY
            # multi-setup LONG path whenever 15m close + EMA20/VWAP are present.
            if close15 > 0 and (ema20_15 > 0 or vwap15 > 0):
                pass
            else:
                _mark(
                    "mtf_regime_data_missing",
                    close_15m=close15,
                    close_1h=close1h,
                    adx_15m=adx15,
                )
                return None

        _mark(
            "mtf_regime_evaluated",
            close_15m=close15,
            close_1h=close1h,
            adx_15m=adx15,
            volume_ratio_15m=vol_ratio,
            bias_15m=market_data.bias_15m_trend,
            bias_1h=market_data.bias_1h_trend,
        )

        # Multi-setup LONG standby path: in CAPITAL_PROTECTION_STANDBY / LONG-only
        # mode, do NOT require simultaneous 1d+1h Supertrend + 15m BOS + 1.6x volume.
        # Approve valid LONG entries when 15m trend is bullish (close > EMA20 or
        # close > VWAP with 15m RSI in [35, 68]) on either a 5m breakout or a 5m
        # pullback bounce off EMA20/VWAP.
        try:
            from services.strategy_policy import load_policy as _load_strat_policy

            _pol = _load_strat_policy()
            _standby_long_only = (
                str(_pol.get("strategy_mode") or "") == "CAPITAL_PROTECTION_STANDBY"
                or list(_pol.get("allowed_sides") or []) == ["LONG"]
            )
        except Exception:
            _standby_long_only = False

        if _standby_long_only:
            rsi15 = float(getattr(market_data, "rsi_15m", None) or market_data.rsi or 50.0)
            last_candle = market_data.ohlcv[-1] if getattr(market_data, "ohlcv", None) else None
            c5 = float(
                getattr(last_candle, "close", None)
                or getattr(market_data, "close_5m", None)
                or market_data.current_price
                or close15
            )
            o5 = float(getattr(last_candle, "open", None) or getattr(market_data, "open_5m", None) or c5)
            l5 = float(getattr(last_candle, "low", None) or getattr(market_data, "low_5m", None) or c5)
            ema20_5 = float(getattr(market_data, "ema_20_5m", None) or market_data.ema_20 or ema20_15)
            vwap5 = float(getattr(market_data, "vwap_5m", None) or vwap15)
            bos5 = str(getattr(market_data, "bias_5m_bos", "") or "").lower()
            swing_hi_5 = float(
                getattr(market_data, "bias_5m_swing_high", 0.0)
                or market_data.donchian_high
                or 0.0
            )
            bull_15m_standby = (close15 > ema20_15 or close15 > vwap15) and (35.0 <= rsi15 <= 68.0)
            is_5m_breakout = bos5 == "bullish" or (swing_hi_5 > 0 and c5 > swing_hi_5)
            ref_support = max(ema20_5, vwap5) if min(ema20_5, vwap5) > 0 else (ema20_5 or vwap5 or close15)
            is_5m_pullback_bounce = (
                ref_support > 0
                and l5 <= ref_support * 1.006
                and c5 >= min(ema20_5 or ref_support, vwap5 or ref_support) * 0.998
                and c5 >= o5
            )
            if bull_15m_standby and (is_5m_breakout or is_5m_pullback_bounce):
                entry = float(market_data.current_price or c5 or close15)
                if entry > 0:
                    atr = float(market_data.atr or 0.0) or max(entry * 0.002, 1e-9)
                    _mark(
                        "standby_long_multisetup_confirmed",
                        rsi_15m=rsi15,
                        setup="5m_breakout" if is_5m_breakout else "5m_pullback_bounce",
                    )
                    return BreakoutSignal(
                        symbol=market_data.symbol,
                        direction="long",
                        entry_price=entry,
                        breakout_price=swing_hi_5 if is_5m_breakout and swing_hi_5 > 0 else ref_support,
                        breakout_strength=1.0,
                        volume_ratio=max(vol_ratio, 1.0),
                        atr=atr,
                        atr_pct=float(market_data.atr_pct or 0.0),
                        stop_loss=0.0,
                        take_profit=0.0,
                        risk_reward=1.5,
                        donchian_high=float(market_data.bias_15m_swing_high or entry),
                        donchian_low=float(market_data.bias_15m_swing_low or entry),
                        confirmed=True,
                        setup_type="standby_long_5m_breakout" if is_5m_breakout else "standby_long_5m_pullback_bounce",
                    )

        if adx15 < float(min_adx):
            _mark("regime_adx_below_22", adx_15m=adx15)
            return None
        if vol_ratio < float(min_volume_ratio):
            _mark("regime_volume_below_1_6x", volume_ratio_15m=vol_ratio)
            return None

        long_aligned = (
            market_data.bias_15m_trend == "bullish"
            and market_data.bias_1h_trend == "bullish"
            and close15 > ema20_15 > ema50_15
            and close1h > ema20_1h > ema50_1h
            and close15 > vwap15
            and close1h > vwap1h
        )
        short_aligned = (
            market_data.bias_15m_trend == "bearish"
            and market_data.bias_1h_trend == "bearish"
            and close15 < ema20_15 < ema50_15
            and close1h < ema20_1h < ema50_1h
            and close15 < vwap15
            and close1h < vwap1h
        )
        if not long_aligned and not short_aligned:
            _mark(
                "regime_not_aligned_both_timeframes",
                bias_15m=market_data.bias_15m_trend,
                bias_1h=market_data.bias_1h_trend,
                close_above_vwap_15m=close15 > vwap15,
                close_above_vwap_1h=close1h > vwap1h,
            )
            return None

        direction = "long" if long_aligned else "short"
        from services.market_structure import anti_pump_rejection

        pump_reject = anti_pump_rejection(market_data, direction)
        if pump_reject:
            _mark(pump_reject, direction=direction)
            return None
        swing_high = float(market_data.bias_15m_swing_high or 0.0)
        swing_low = float(market_data.bias_15m_swing_low or 0.0)
        bos15 = str(market_data.bias_15m_bos or "none").lower()
        if direction == "long":
            momentum_confirmed = bos15 == "bullish" or (
                swing_high > 0 and close15 > swing_high
            )
            breakout_price = swing_high if swing_high > 0 else close15
        else:
            momentum_confirmed = bos15 == "bearish" or (
                swing_low > 0 and close15 < swing_low
            )
            breakout_price = swing_low if swing_low > 0 else close15
        if require_15m_bos and not momentum_confirmed:
            _mark(
                "no_15m_bos_choch_confirmation",
                direction=direction,
                bos_15m=bos15,
            )
            return None

        entry = float(market_data.current_price or close15)
        if entry <= 0:
            _mark("invalid_entry_price")
            return None
        atr = float(market_data.atr or 0.0)
        if atr <= 0:
            atr = max(entry * 0.001, 1e-9)
        strength = (
            (entry - breakout_price) / atr
            if direction == "long"
            else (breakout_price - entry) / atr
        )
        signal = BreakoutSignal(
            symbol=market_data.symbol,
            direction=direction,
            entry_price=entry,
            breakout_price=breakout_price,
            breakout_strength=float(strength),
            volume_ratio=vol_ratio,
            atr=atr,
            atr_pct=float(market_data.atr_pct or 0.0),
            stop_loss=0.0,
            take_profit=0.0,
            risk_reward=2.0,
            donchian_high=swing_high,
            donchian_low=swing_low,
            setup_type="mtf_regime_momentum",
            bias_5m_trend=market_data.bias_5m_trend,
            bias_15m_trend=market_data.bias_15m_trend,
            bias_1h_trend=market_data.bias_1h_trend,
        )
        close_ts = int(market_data.closed_candle_close_ts_15m or 0)
        signal.breakout_candle_close = close15
        signal.breakout_candle_open = close15
        signal.breakout_candle_high = close15
        signal.breakout_candle_low = close15
        signal.breakout_candle_close_ts = close_ts
        signal.breakout_detected_at = time.time()
        if getattr(market_data, "ohlcv", None):
            from services.volatility_guard import evaluate_whipsaw_and_stop_hunt

            ws_post = evaluate_whipsaw_and_stop_hunt(
                market_data.ohlcv,
                side=direction,
                stop_loss=float(signal.stop_loss or 0.0),
                current_atr_pct=float(getattr(market_data, "atr_pct", 0.0) or 0.0) or None,
            )
            if not ws_post.allowed:
                _mark(
                    ws_post.reason,
                    direction=direction,
                    wick_ratio=ws_post.wick_ratio,
                    flip_rate=ws_post.flip_rate,
                    detail=ws_post.detail,
                )
                return None

        _mark(
            "mtf_regime_momentum_signal",
            direction=direction,
            bos_15m=bos15,
            breakout_price=breakout_price,
        )
        return signal

    def detect_breakout(
        self,
        market_data: MarketData,
        diagnostics: dict[str, Any] | None = None,
    ) -> BreakoutSignal | None:
        """
        Detect a strict closed-5m-candle Donchian breakout/impulse.

        The just-closed 5m candle must:
          - close cleanly beyond the prior Donchian level,
          - align with the 5m and 15m EMA/BOS bias,
          - have a directional body with a small rejection wick (<= 35% of range),
          - print >= 1.75x the 20-bar average 5m volume,
          - not be exhausted (> 1.8 * ATR(5m) or > 1.0% single-bar range).
        Live price must still be beyond the breakout level (no re-entry/bounce).
        """
        if getattr(market_data, "ohlcv", None):
            from services.volatility_guard import evaluate_whipsaw_and_stop_hunt

            ws_brk = evaluate_whipsaw_and_stop_hunt(market_data.ohlcv)
            if not ws_brk.allowed:
                if diagnostics is not None:
                    diagnostics["reason"] = ws_brk.reason
                    diagnostics["wick_ratio"] = ws_brk.wick_ratio
                    diagnostics["flip_rate"] = ws_brk.flip_rate
                return None

        current_price = market_data.current_price
        donchian_high = market_data.donchian_high
        donchian_low = market_data.donchian_low
        atr = market_data.atr
        atr_pct = market_data.atr_pct
        candle = self._last_closed_candle(market_data)
        ref_price = float(candle["close"]) if candle else float(current_price)
        volume_ratio = (
            (float(candle["volume"]) if candle else market_data.volume_current)
            / market_data.volume_avg_20
            if market_data.volume_avg_20 > 0
            else 0.0
        )

        def _mark(reason: str, **extra: Any) -> None:
            if diagnostics is not None:
                diagnostics.update(reason=reason, volume_ratio=volume_ratio, **extra)

        if ref_price <= donchian_high and ref_price >= donchian_low:
            _mark("no_breakout")
            return None

        if volume_ratio < self.volume_spike_multiplier:
            _mark("volume", required=self.volume_spike_multiplier)
            return None

        # Exhausted blow-off / capitulation candle: the move has already spent itself.
        if candle and atr > 0 and float(candle["range"]) > self.exhaustion_atr_mult * atr:
            _mark(
                "exhausted_5m_candle",
                candle_range=float(candle["range"]),
                range_atr=float(candle["range"]) / atr,
                max_atr=self.exhaustion_atr_mult,
            )
            return None
        if candle and float(candle["close"]) > 0:
            spike_pct = float(candle["range"]) / float(candle["close"])
            if spike_pct > self.max_single_bar_spike_pct:
                _mark(
                    "single_bar_spike_exhausted",
                    spike_pct=spike_pct,
                    max_spike_pct=self.max_single_bar_spike_pct,
                )
                return None

        direction: str | None = None
        if ref_price > donchian_high:
            direction = "long"
        elif ref_price < donchian_low:
            direction = "short"

        # Hybrid-timeframe gate: the 5m trigger must agree with both the 5m and
        # 15m EMA/BOS bias. Missing/neutral bias fails closed in production.
        if self.require_htf_alignment and direction:
            wanted = "bullish" if direction == "long" else "bearish"
            if market_data.bias_5m_trend != wanted or market_data.bias_15m_trend != wanted:
                _mark(
                    "htf_bias_misaligned",
                    direction=direction,
                    bias_5m=market_data.bias_5m_trend,
                    bias_15m=market_data.bias_15m_trend,
                )
                return None

        if direction == "long":
            if candle:
                wick_ratio = float(candle["upper_wick"]) / float(candle["range"])
                if not (float(candle["close"]) > float(candle["open"])):
                    _mark("weak_candle_body", body="not_bullish", wick_ratio=wick_ratio)
                    return None
                if wick_ratio > self.max_breakout_wick_ratio:
                    _mark(
                        "excessive_rejection_wick",
                        wick_ratio=wick_ratio,
                        max_wick=self.max_breakout_wick_ratio,
                    )
                    return None
            else:
                body_ok, body_ratio = self._candle_body_confirms(market_data, "long")
                if not body_ok:
                    _mark("weak_candle_body", body_ratio=body_ratio)
                    return None
        elif direction == "short":
            if candle:
                wick_ratio = float(candle["lower_wick"]) / float(candle["range"])
                if not (float(candle["close"]) < float(candle["open"])):
                    _mark("weak_candle_body", body="not_bearish", wick_ratio=wick_ratio)
                    return None
                if wick_ratio > self.max_breakout_wick_ratio:
                    _mark(
                        "excessive_rejection_wick",
                        wick_ratio=wick_ratio,
                        max_wick=self.max_breakout_wick_ratio,
                    )
                    return None
            else:
                body_ok, body_ratio = self._candle_body_confirms(market_data, "short")
                if not body_ok:
                    _mark("weak_candle_body", body_ratio=body_ratio)
                    return None

        # No late entries after price has bounced back inside the channel.
        if direction == "long" and current_price <= donchian_high:
            _mark("price_reentered_channel", ref_price=ref_price, live_price=current_price)
            return None
        if direction == "short" and current_price >= donchian_low:
            _mark("price_reentered_channel", ref_price=ref_price, live_price=current_price)
            return None

        if direction == "long":
            breakout_strength = (ref_price - donchian_high) / atr if atr > 0 else 0.0
        else:
            breakout_strength = (donchian_low - ref_price) / atr if atr > 0 else 0.0

        entry_price = float(current_price)
        tiers = self.calculate_5m_sl_tp_tiers(
            entry_price=entry_price,
            direction=direction,
            atr_5m=atr,
            swing_low_5m=market_data.swing_low_5m or donchian_low,
            swing_high_5m=market_data.swing_high_5m or donchian_high,
        )
        if tiers.blended_rr < self.min_risk_reward:
            _mark("risk_reward", direction=direction, blended_rr=tiers.blended_rr)
            return None

        signal = BreakoutSignal(
            symbol=market_data.symbol,
            direction=direction,
            entry_price=entry_price,
            breakout_price=donchian_high if direction == "long" else donchian_low,
            breakout_strength=breakout_strength,
            volume_ratio=volume_ratio,
            atr=atr,
            atr_pct=atr_pct,
            stop_loss=tiers.stop_loss,
            take_profit=tiers.tp1,
            take_profit_1=tiers.tp1,
            take_profit_2=tiers.tp2,
            take_profit_3=tiers.tp3,
            breakeven_price=tiers.breakeven_price,
            risk_reward=tiers.blended_rr,
            donchian_high=donchian_high,
            donchian_low=donchian_low,
            confirmed=False,
            bias_5m_trend=market_data.bias_5m_trend,
            bias_15m_trend=market_data.bias_15m_trend,
        )
        self._apply_candle_metadata(signal, candle, direction)
        _mark("signal", direction=direction, breakout_strength=breakout_strength)
        return signal

    @staticmethod
    def _vwap_from_ohlcv(market_data: MarketData, period: int = 20) -> float:
        """Volume-weighted average price from the most recent closed candles."""
        rows = list(getattr(market_data, "ohlcv", []) or [])[-max(2, period):]
        pv = 0.0
        vol = 0.0
        for row in rows:
            try:
                typical = (float(row.high) + float(row.low) + float(row.close)) / 3.0
                v = float(row.volume)
            except (TypeError, ValueError, AttributeError):
                continue
            if v <= 0:
                continue
            pv += typical * v
            vol += v
        return (pv / vol) if vol > 0 else 0.0

    def detect_short_continuation(
        self,
        market_data: MarketData,
        diagnostics: dict[str, Any] | None = None,
        *,
        min_volume_ratio: float = 0.75,
        min_rsi: float = 20.0,
        max_chase_atr_mult: float = 0.60,
    ) -> BreakoutSignal | None:
        """Detect a bearish 5m trend-continuation or pullback SHORT.

        Unlike the strict Donchian breakout path, this allows a closed bearish
        5m candle while price is below EMA20 < EMA50 or below VWAP and the
        5m/15m bias is bearish. Only extreme RSI < 20 capitulation is rejected.
        """
        current_price = float(market_data.current_price or 0.0)
        candle = self._last_closed_candle(market_data)
        atr = float(market_data.atr or 0.0)
        ema20 = float(market_data.ema_20 or 0.0)
        ema50 = float(market_data.ema_50 or 0.0)
        vwap = self._vwap_from_ohlcv(market_data)
        volume_ratio = (
            (float(candle["volume"]) if candle else market_data.volume_current)
            / market_data.volume_avg_20
            if market_data.volume_avg_20 > 0
            else 0.0
        )

        def _mark(reason: str, **extra: Any) -> None:
            if diagnostics is not None:
                diagnostics.update(reason=reason, volume_ratio=volume_ratio, **extra)

        if current_price <= 0 or atr <= 0 or not candle:
            _mark("short_continuation_no_data")
            return None

        ema_stack_bear = 0 < ema20 < ema50 and current_price < ema20
        vwap_bear = vwap > 0 and current_price < vwap
        bias_bear = market_data.bias_5m_trend == "bearish" and market_data.bias_15m_trend == "bearish"
        htf_bear = market_data.bias_5m_trend == "bearish" or market_data.bias_15m_trend == "bearish"

        if not ((ema_stack_bear and (bias_bear or htf_bear)) or (vwap_bear and bias_bear)):
            _mark(
                "short_continuation_trend_not_bearish",
                bias_5m=market_data.bias_5m_trend,
                bias_15m=market_data.bias_15m_trend,
                ema_stack_bear=ema_stack_bear,
                vwap_bear=vwap_bear,
            )
            return None

        # Closed candle must confirm downside momentum, but a shallow pullback
        # candle below the bearish EMA stack is also tradable.
        candle_close = float(candle["close"])
        candle_open = float(candle["open"])
        prior_close = candle_close
        if len(market_data.ohlcv) >= 2:
            try:
                prior_close = float(market_data.ohlcv[-2].close)
            except (TypeError, ValueError, AttributeError):
                prior_close = candle_close
        bearish_body = candle_close < candle_open
        lower_close = candle_close < prior_close
        if not (bearish_body or lower_close):
            _mark("short_continuation_candle_not_bearish")
            return None

        if volume_ratio < float(min_volume_ratio):
            _mark("short_continuation_volume", required=min_volume_ratio)
            return None

        if float(market_data.rsi or 0.0) < float(min_rsi):
            _mark("short_continuation_rsi_capitulation", rsi=float(market_data.rsi or 0.0))
            return None

        if current_price > candle_close + max_chase_atr_mult * atr:
            _mark(
                "short_continuation_overextended_bounce",
                chase_atr=(current_price - candle_close) / atr,
            )
            return None

        trigger = candle_close
        tiers = self.calculate_5m_sl_tp_tiers(
            entry_price=current_price,
            direction="short",
            atr_5m=atr,
            swing_low_5m=market_data.swing_low_5m or market_data.donchian_low,
            swing_high_5m=market_data.swing_high_5m or market_data.donchian_high,
        )
        signal = BreakoutSignal(
            symbol=market_data.symbol,
            direction="short",
            entry_price=current_price,
            breakout_price=trigger,
            breakout_strength=(ema20 - current_price) / atr if atr > 0 else 0.0,
            volume_ratio=volume_ratio,
            atr=atr,
            atr_pct=float(market_data.atr_pct or 0.0),
            stop_loss=tiers.stop_loss,
            take_profit=tiers.tp1,
            take_profit_1=tiers.tp1,
            take_profit_2=tiers.tp2,
            take_profit_3=tiers.tp3,
            breakeven_price=tiers.breakeven_price,
            risk_reward=tiers.blended_rr,
            donchian_high=market_data.donchian_high,
            donchian_low=market_data.donchian_low,
            confirmed=False,
            setup_type="short_continuation",
            bias_5m_trend=market_data.bias_5m_trend,
            bias_15m_trend=market_data.bias_15m_trend,
        )
        self._apply_candle_metadata(signal, candle, "short")
        _mark(
            "short_continuation_signal",
            direction="short",
            vwap=vwap,
            ema_stack_bear=ema_stack_bear,
            vwap_bear=vwap_bear,
        )
        return signal

    def detect_macd_breakout(
        self,
        market_data: MarketData,
        diagnostics: dict[str, Any] | None = None,
    ) -> BreakoutSignal | None:
        """Detect CM_MacD_Ult_MTF breakout signal.

        LONG: macd crosses above signal with upward histogram momentum
              (macd_cross_up and (histA_IsUp or histB_IsUp)).
        SHORT: macd crosses below signal with downward histogram momentum
               (macd_cross_down and (histB_IsDown or histA_IsDown)).
        """
        # MarketData is a Pydantic model; build the DataFrame from its OHLCV list.
        raw = [
            [c.timestamp, c.open, c.high, c.low, c.close, c.volume]
            for c in market_data.ohlcv
        ]
        df = pd.DataFrame(
            raw, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df.set_index("timestamp", inplace=True)
        if df.empty or len(df) < 30:
            if diagnostics is not None:
                diagnostics.update(reason="insufficient_data")
            return None

        # Use closed candles only (drop the forming last candle) so that
        # MACD/hist values are computed on fully formed data.
        if len(df) > 1:
            df = df.iloc[:-1]

        macd_result = self.macd.compute(df, use_current_res=True)

        # Require the same >=1.5x volume surge as the Donchian path.
        volume_ratio = (
            market_data.volume_current / market_data.volume_avg_20
            if market_data.volume_avg_20 > 0
            else 0.0
        )
        if volume_ratio < self.volume_spike_multiplier:
            if diagnostics is not None:
                diagnostics.update(
                    reason="volume",
                    volume_ratio=volume_ratio,
                    required=self.volume_spike_multiplier,
                )
            return None

        # ---- LONG breakout ----
        if macd_result["macd_cross_up"] and (
            macd_result["histA_IsUp"] or macd_result["histB_IsUp"]
        ):
            body_ok, body_ratio = self._candle_body_confirms(market_data, "long")
            if not body_ok:
                if diagnostics is not None:
                    diagnostics.update(reason="weak_candle_body", body_ratio=body_ratio)
                return None
            # Build a BreakoutSignal for the long side
            # We reuse the Donchian breakout logic for price level but tag
            # the signal as MACD-sourced so the downstream flow (risk/RR,
            # SL/TP, position sizing) can proceed unchanged.
            current_price = market_data.current_price
            donchian_high = market_data.donchian_high
            donchian_low = market_data.donchian_low
            volume_ratio = (
                market_data.volume_current / market_data.volume_avg_20
                if market_data.volume_avg_20 > 0
                else 0.0
            )
            atr = market_data.atr
            atr_pct = market_data.atr_pct

            breakout_strength = (current_price - donchian_high) / atr if atr > 0 else 0.0
            tiers = self.calculate_5m_sl_tp_tiers(
                entry_price=current_price,
                direction="long",
                atr_5m=atr,
                swing_low_5m=market_data.swing_low_5m or donchian_low,
                swing_high_5m=market_data.swing_high_5m or donchian_high,
            )
            if tiers.blended_rr >= self.min_risk_reward:
                if diagnostics is not None:
                    diagnostics.update(
                        reason="macd_long",
                        macd=macd_result["macd"],
                        signal=macd_result["signal"],
                        hist=macd_result["hist"],
                        hist_a_up=macd_result["histA_IsUp"],
                        hist_b_up=macd_result["histB_IsUp"],
                    )
                return BreakoutSignal(
                    symbol=market_data.symbol,
                    direction="long",
                    entry_price=current_price,
                    breakout_price=donchian_high,
                    breakout_strength=breakout_strength,
                    volume_ratio=volume_ratio,
                    atr=atr,
                    atr_pct=atr_pct,
                    stop_loss=tiers.stop_loss,
                    take_profit=tiers.tp1,
                    take_profit_1=tiers.tp1,
                    take_profit_2=tiers.tp2,
                    take_profit_3=tiers.tp3,
                    breakeven_price=tiers.breakeven_price,
                    risk_reward=tiers.blended_rr,
                    donchian_high=donchian_high,
                    donchian_low=donchian_low,
                    confirmed=False,
                    bias_5m_trend=market_data.bias_5m_trend,
                    bias_15m_trend=market_data.bias_15m_trend,
                )
            if diagnostics is not None:
                diagnostics.update(reason="macd_rr", blended_rr=tiers.blended_rr)

        # ---- SHORT breakout ----
        if macd_result["macd_cross_down"] and (
            macd_result["histB_IsDown"] or macd_result["histA_IsDown"]
        ):
            current_price = market_data.current_price
            donchian_high = market_data.donchian_high
            donchian_low = market_data.donchian_low
            volume_ratio = (
                market_data.volume_current / market_data.volume_avg_20
                if market_data.volume_avg_20 > 0
                else 0.0
            )
            atr = market_data.atr
            atr_pct = market_data.atr_pct

            breakout_strength = (donchian_low - current_price) / atr if atr > 0 else 0.0
            tiers = self.calculate_5m_sl_tp_tiers(
                entry_price=current_price,
                direction="short",
                atr_5m=atr,
                swing_low_5m=market_data.swing_low_5m or donchian_low,
                swing_high_5m=market_data.swing_high_5m or donchian_high,
            )
            if tiers.blended_rr >= self.min_risk_reward:
                if diagnostics is not None:
                    diagnostics.update(
                        reason="macd_short",
                        macd=macd_result["macd"],
                        signal=macd_result["signal"],
                        hist=macd_result["hist"],
                        hist_b_down=macd_result["histB_IsDown"],
                        hist_a_down=macd_result["histA_IsDown"],
                    )
                return BreakoutSignal(
                    symbol=market_data.symbol,
                    direction="short",
                    entry_price=current_price,
                    breakout_price=donchian_low,
                    breakout_strength=breakout_strength,
                    volume_ratio=volume_ratio,
                    atr=atr,
                    atr_pct=atr_pct,
                    stop_loss=tiers.stop_loss,
                    take_profit=tiers.tp1,
                    take_profit_1=tiers.tp1,
                    take_profit_2=tiers.tp2,
                    take_profit_3=tiers.tp3,
                    breakeven_price=tiers.breakeven_price,
                    risk_reward=tiers.blended_rr,
                    donchian_high=donchian_high,
                    donchian_low=donchian_low,
                    confirmed=False,
                    bias_5m_trend=market_data.bias_5m_trend,
                    bias_15m_trend=market_data.bias_15m_trend,
                )
            if diagnostics is not None:
                diagnostics.update(reason="macd_rr", blended_rr=tiers.blended_rr)

        if diagnostics is not None:
            diagnostics.update(reason="no_macd_cross")
        return None

    def confirm_breakout(self, signal: BreakoutSignal, market_data: MarketData) -> BreakoutSignal:
        """Confirm breakout on confirmation timeframe (15m) structure & price hold."""
        current_price = market_data.current_price
        setup_type = getattr(signal, "setup_type", "breakout")
        if setup_type == "short_continuation":
            # A pullback SHORT is valid while live price has not bounced more
            # than 0.60 ATR above the just-closed bearish trigger candle.
            confirmed = current_price < signal.breakout_price + 0.60 * float(signal.atr or 0.0)
        elif setup_type == "mtf_regime_momentum":
            # Trend-continuation entry: live price must still be on the
            # breakout side of the 15m BOS level, without a full invalidation.
            buffer = 0.60 * float(signal.atr or 0.0)
            if signal.direction == "long":
                confirmed = current_price > signal.breakout_price - buffer
            else:
                confirmed = current_price < signal.breakout_price + buffer
        elif signal.direction == "long":
            confirmed = current_price > signal.breakout_price
        else:
            confirmed = current_price < signal.breakout_price

        signal.confirmed = confirmed
        signal.confirmation_candle_close = confirmed
        return signal

    def calculate_position_size(
        self,
        equity_usd: float,
        risk_per_trade_pct: float,
        entry_price: float,
        stop_loss: float,
        contract_size: float = 0.001,
    ) -> tuple[float, float]:
        """Calculate position size based on risk per trade."""
        risk_amount = equity_usd * (risk_per_trade_pct / 100.0)
        risk_per_unit = abs(entry_price - stop_loss)
        if risk_per_unit <= 0:
            return 0.0, 0.0

        quantity = risk_amount / risk_per_unit
        quantity = float(
            Decimal(str(quantity)).quantize(Decimal(str(contract_size)), rounding=ROUND_DOWN)
        )
        actual_risk = quantity * risk_per_unit
        return quantity, actual_risk

    def evaluate_market_structure(self, market_data: MarketData) -> dict[str, Any]:
        """Evaluate broader market structure for context."""
        current = market_data.current_price
        ema_20 = market_data.ema_20
        ema_50 = market_data.ema_50
        rsi = market_data.rsi
        adx = market_data.adx

        trend = "neutral"
        if current > ema_20 > ema_50:
            trend = "bullish"
        elif current < ema_20 < ema_50:
            trend = "bearish"

        momentum = "neutral"
        if rsi > 60:
            momentum = "overbought"
        elif rsi < 40:
            momentum = "oversold"

        trend_strength = "weak"
        if adx > 25:
            trend_strength = "strong"
        elif adx > 20:
            trend_strength = "moderate"

        return {
            "trend": trend,
            "momentum": momentum,
            "trend_strength": trend_strength,
            "price_vs_ema20_pct": ((current - ema_20) / ema_20 * 100) if ema_20 > 0 else 0,
            "price_vs_ema50_pct": ((current - ema_50) / ema_50 * 100) if ema_50 > 0 else 0,
        }


def create_strategy_service(settings) -> StrategyService:
    """Create StrategyService from settings."""
    return StrategyService(
        atr_period=settings.atr_period,
        atr_multiplier_sl=settings.atr_multiplier_sl,
        atr_multiplier_tp=settings.atr_multiplier_tp,
        min_risk_reward=settings.min_risk_reward,
        breakout_lookback=settings.breakout_lookback,
        volume_spike_multiplier=settings.volume_spike_multiplier,
        min_candle_body_ratio=getattr(settings, "min_candle_body_ratio", 0.35),
        require_candle_body=getattr(settings, "require_candle_body", False),
        tp1_r_mult=getattr(settings, "tp1_r_mult", 1.0),
        tp2_r_mult=getattr(settings, "tp2_r_mult", 1.8),
        tp3_r_mult=getattr(settings, "tp3_r_mult", 2.8),
        tp1_atr_min_mult=getattr(settings, "tp1_atr_min_mult", 0.70),
        tp2_atr_min_mult=getattr(settings, "tp2_atr_min_mult", 1.30),
        tp3_atr_min_mult=getattr(settings, "tp3_atr_min_mult", 2.10),
        tp1_close_pct=getattr(settings, "tp1_close_pct", 0.50),
        tp2_close_pct=getattr(settings, "tp2_close_pct", 0.50),
        tp3_close_pct=getattr(settings, "tp3_close_pct", 0.0),
        sl_min_pct=getattr(settings, "sl_min_pct", 0.0035),
        sl_max_atr_mult=getattr(settings, "sl_max_atr_mult", 2.0),
        sl_max_pct=getattr(settings, "sl_max_pct", 0.018),
        taker_fee_rate=getattr(settings, "taker_fee_rate", 0.00055),
        slippage_buffer_pct=getattr(settings, "slippage_buffer_pct", 0.0005),
        min_tp_fee_mult=getattr(settings, "min_tp_fee_mult", 2.5),
        exhaustion_atr_mult=getattr(settings, "exhaustion_atr_mult", 1.8),
        max_breakout_wick_ratio=getattr(settings, "max_breakout_wick_ratio", 0.35),
        min_breakout_volume_multiplier=getattr(settings, "min_breakout_volume_multiplier", 1.75),
        max_single_bar_spike_pct=getattr(settings, "max_single_bar_spike_pct", 0.01),
        require_htf_alignment=True,
    )
