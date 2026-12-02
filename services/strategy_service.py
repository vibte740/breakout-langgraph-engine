"""Deterministic breakout strategy service with ATR-based risk calculations."""
import logging
from decimal import Decimal, ROUND_DOWN
from typing import Any

from models.state import BreakoutSignal, MarketData, OHLCV

logger = logging.getLogger(__name__)


class StrategyService:
    """Pure Python deterministic breakout detection and risk calculation."""

    def __init__(
        self,
        atr_period: int = 14,
        atr_multiplier_sl: float = 1.5,
        atr_multiplier_tp: float = 3.0,
        min_risk_reward: float = 2.0,
        breakout_lookback: int = 20,
        volume_spike_multiplier: float = 2.0,
    ):
        self.atr_period = atr_period
        self.atr_multiplier_sl = atr_multiplier_sl
        self.atr_multiplier_tp = atr_multiplier_tp
        self.min_risk_reward = min_risk_reward
        self.breakout_lookback = breakout_lookback
        self.volume_spike_multiplier = volume_spike_multiplier

    def detect_breakout(self, market_data: MarketData) -> BreakoutSignal | None:
        """
        Detect Donchian channel breakout with volume confirmation.
        
        Logic:
        - Long: Close > Donchian High (20-period) + Volume > 20-bar avg * multiplier
        - Short: Close < Donchian Low (20-period) + Volume > 20-bar avg * multiplier
        """
        current_price = market_data.current_price
        donchian_high = market_data.donchian_high
        donchian_low = market_data.donchian_low
        volume_ratio = (
            market_data.volume_current / market_data.volume_avg_20 
            if market_data.volume_avg_20 > 0 else 0
        )
        atr = market_data.atr
        atr_pct = market_data.atr_pct

        # No breakout if volume insufficient
        if volume_ratio < self.volume_spike_multiplier:
            return None

        # Long breakout: price breaks above Donchian high
        if current_price > donchian_high:
            breakout_strength = (current_price - donchian_high) / atr if atr > 0 else 0
            entry_price = current_price
            stop_loss = entry_price - (atr * self.atr_multiplier_sl)
            take_profit = entry_price + (atr * self.atr_multiplier_tp)
            
            risk = entry_price - stop_loss
            reward = take_profit - entry_price
            risk_reward = reward / risk if risk > 0 else 0
            
            if risk_reward >= self.min_risk_reward:
                return BreakoutSignal(
                    symbol=market_data.symbol,
                    direction="long",
                    entry_price=entry_price,
                    breakout_price=donchian_high,
                    breakout_strength=breakout_strength,
                    volume_ratio=volume_ratio,
                    atr=atr,
                    atr_pct=atr_pct,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    risk_reward=risk_reward,
                    donchian_high=donchian_high,
                    donchian_low=donchian_low,
                    confirmed=False,
                )

        # Short breakout: price breaks below Donchian low
        elif current_price < donchian_low:
            breakout_strength = (donchian_low - current_price) / atr if atr > 0 else 0
            entry_price = current_price
            stop_loss = entry_price + (atr * self.atr_multiplier_sl)
            take_profit = entry_price - (atr * self.atr_multiplier_tp)
            
            risk = stop_loss - entry_price
            reward = entry_price - take_profit
            risk_reward = reward / risk if risk > 0 else 0
            
            if risk_reward >= self.min_risk_reward:
                return BreakoutSignal(
                    symbol=market_data.symbol,
                    direction="short",
                    entry_price=entry_price,
                    breakout_price=donchian_low,
                    breakout_strength=breakout_strength,
                    volume_ratio=volume_ratio,
                    atr=atr,
                    atr_pct=atr_pct,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    risk_reward=risk_reward,
                    donchian_high=donchian_high,
                    donchian_low=donchian_low,
                    confirmed=False,
                )

        return None

    def confirm_breakout(self, signal: BreakoutSignal, market_data: MarketData) -> BreakoutSignal:
        """
        Confirm breakout on higher timeframe (1h) candle close.
        Updates signal with confirmation status.
        """
        # Check if 1h candle closed beyond breakout level
        # For long: 1h close > Donchian high
        # For short: 1h close < Donchian low
        current_price = market_data.current_price
        
        if signal.direction == "long":
            confirmed = current_price > signal.breakout_price
        else:
            confirmed = current_price < signal.breakout_price
        
        # Also check confirmation candle close (simplified: current price as proxy)
        signal.confirmed = confirmed
        signal.confirmation_candle_close = confirmed
        
        return signal

    def calculate_position_size(
        self,
        equity_usd: float,
        risk_per_trade_pct: float,
        entry_price: float,
        stop_loss: float,
        contract_size: float = 1.0,
    ) -> tuple[float, float]:
        """
        Calculate position size based on risk per trade.
        Returns (quantity, risk_amount_usd).
        """
        risk_amount = equity_usd * (risk_per_trade_pct / 100.0)
        risk_per_unit = abs(entry_price - stop_loss)
        
        if risk_per_unit <= 0:
            return 0.0, 0.0
        
        quantity = risk_amount / risk_per_unit
        # Round down to contract size precision
        quantity = float(Decimal(str(quantity)).quantize(
            Decimal(str(contract_size)), rounding=ROUND_DOWN
        ))
        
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


# Factory function for dependency injection
def create_strategy_service(settings) -> StrategyService:
    """Create StrategyService from settings."""
    return StrategyService(
        atr_period=settings.atr_period,
        atr_multiplier_sl=settings.atr_multiplier_sl,
        atr_multiplier_tp=settings.atr_multiplier_tp,
        min_risk_reward=settings.min_risk_reward,
        breakout_lookback=settings.breakout_lookback,
        volume_spike_multiplier=settings.volume_spike_multiplier,
    )