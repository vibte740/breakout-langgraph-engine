"""ATR-adaptive perpetual grid scalper planner (5x isolated, post-only maker)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Literal

import pandas as pd

from services.risk_guards import (
    MAX_MARGIN_USDT,
    MAX_NOTIONAL_USDT,
    MIN_NOTIONAL_USDT,
    is_symbol_eligible,
)

GridMode = Literal["range", "trend_long", "trend_short", "inactive"]


@dataclass(frozen=True)
class GridRegime:
    mode: GridMode
    adx: float
    atr_pct: float
    ema50: float
    ema200: float


@dataclass(frozen=True)
class GridRung:
    label: str
    side: str
    price: float
    qty: float
    notional_usdt: float
    order_type: str = "LIMIT"
    post_only: bool = True
    reduce_only: bool = False


@dataclass(frozen=True)
class GridPlan:
    broker: str
    symbol: str
    mode: GridMode
    center_price: float
    step_pct: float
    leverage: int
    rungs: list[GridRung] = field(default_factory=list)
    stop_price: float = 0.0
    total_notional_usdt: float = 0.0
    total_margin_usdt: float = 0.0

    @property
    def entry_rungs(self) -> list[GridRung]:
        return [r for r in self.rungs if not r.reduce_only]

    @property
    def take_profit_rungs(self) -> list[GridRung]:
        return [r for r in self.rungs if r.reduce_only]


def compute_atr_pct(df: pd.DataFrame, period: int = 14) -> float:
    if df is None or len(df) < period + 1:
        return 0.0
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = float(tr.rolling(period).mean().iloc[-1])
    last = float(close.iloc[-1])
    return (atr / last) if last > 0 and math.isfinite(atr) else 0.0


def compute_adx(df: pd.DataFrame, period: int = 14) -> float:
    if df is None or len(df) < period * 2:
        return 0.0
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    up = high.diff()
    down = low.shift() - low
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100.0 * plus_dm.rolling(period).mean() / atr.replace(0, 1e-10)
    minus_di = 100.0 * minus_dm.rolling(period).mean() / atr.replace(0, 1e-10)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-10)
    adx = float(dx.rolling(period).mean().iloc[-1])
    return adx if math.isfinite(adx) else 0.0


def classify_regime(
    adx: float,
    atr_pct: float,
    ema50: float,
    ema200: float,
) -> GridMode:
    """ADX < 25 + 0.35%-2.5% ATR => range; strong trend => directional."""
    if adx < 25.0 and 0.0035 <= atr_pct <= 0.025:
        return "range"
    if adx >= 25.0 and ema50 > ema200:
        return "trend_long"
    if adx >= 25.0 and ema50 < ema200:
        return "trend_short"
    return "inactive"


def compute_regime(df_15m: pd.DataFrame, df_1h: pd.DataFrame | None = None) -> GridRegime:
    df = df_15m
    if df is None or len(df) < 50:
        return GridRegime("inactive", 0.0, 0.0, 0.0, 0.0)
    close = df["close"].astype(float)
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = (
        float(close.ewm(span=200, adjust=False).mean().iloc[-1])
        if len(close) >= 200
        else float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    )
    adx = compute_adx(df, 14)
    atr_pct = compute_atr_pct(df, 14)
    return GridRegime(classify_regime(adx, atr_pct, ema50, ema200), adx, atr_pct, ema50, ema200)


def geometric_step_pct(atr_pct: float) -> float:
    """0.6 × ATR% clamped to 0.45%-1.20% per rung."""
    return min(0.0120, max(0.0045, 0.6 * float(atr_pct or 0.0)))


def build_grid_plan(
    *,
    broker: str,
    symbol: str,
    current_price: float,
    regime: GridRegime,
    leverage: int = 5,
    max_notional_usdt: float = MAX_NOTIONAL_USDT,
    max_margin_usdt: float = MAX_MARGIN_USDT,
    min_notional_usdt: float = MIN_NOTIONAL_USDT,
    market_cap_usd: float | None = None,
    spread_pct: float | None = None,
    blocked: Iterable[str] | None = None,
) -> GridPlan:
    """Build a 4-rung post-only grid within the $75-$250 notional envelope."""
    ok, reason = is_symbol_eligible(
        symbol, market_cap_usd, spread_pct, blocked=blocked
    )
    if not ok:
        raise ValueError(reason)
    if regime.mode == "inactive":
        raise ValueError("grid_regime_inactive")
    price = float(current_price)
    if price <= 0:
        raise ValueError("current_price must be > 0")
    step = geometric_step_pct(regime.atr_pct)
    lev = max(1, int(leverage))

    if regime.mode == "range":
        entries = [
            ("entry_1", "buy", price * (1 - step)),
            ("entry_2", "buy", price * (1 - 2 * step)),
        ]
        tps = [
            ("tp_1", "sell", price * (1 + step)),
            ("tp_2", "sell", price * (1 + 2 * step)),
        ]
    elif regime.mode == "trend_long":
        anchor = max(price, regime.ema50, regime.ema200)
        entries = [
            ("entry_1", "buy", anchor),
            ("entry_2", "buy", anchor * (1 + step)),
        ]
        tps = [
            ("tp_1", "sell", anchor * (1 + 2 * step)),
            ("tp_2", "sell", anchor * (1 + 3 * step)),
        ]
    else:  # trend_short
        anchor = min(price, regime.ema50, regime.ema200)
        entries = [
            ("entry_1", "sell", anchor),
            ("entry_2", "sell", anchor * (1 - step)),
        ]
        tps = [
            ("tp_1", "buy", anchor * (1 - 2 * step)),
            ("tp_2", "buy", anchor * (1 - 3 * step)),
        ]

    entry_budget = max_notional_usdt / len(entries)
    if entry_budget < min_notional_usdt:
        raise ValueError("grid_entry_below_min_notional")
    rungs: list[GridRung] = []
    for label, side, rung_price in entries:
        qty = entry_budget / rung_price
        rungs.append(
            GridRung(label, side, rung_price, qty, entry_budget, reduce_only=False)
        )
    for label, side, rung_price in tps:
        rungs.append(
            GridRung(
                label,
                side,
                rung_price,
                entry_budget / rung_price,
                entry_budget,
                reduce_only=True,
            )
        )

    entry_prices = [r.price for r in rungs if not r.reduce_only]
    if regime.mode == "trend_short":
        outer = max(entry_prices)
        stop_price = outer * (1 + 0.08 / lev)
    else:
        outer = min(entry_prices)
        stop_price = outer * (1 - 0.08 / lev)

    total_notional = sum(r.notional_usdt for r in rungs if not r.reduce_only)
    if total_notional > max_notional_usdt + 1e-9:
        raise ValueError("grid_notional_above_max")
    return GridPlan(
        broker=str(broker).lower(),
        symbol=symbol,
        mode=regime.mode,
        center_price=price,
        step_pct=step,
        leverage=lev,
        rungs=rungs,
        stop_price=stop_price,
        total_notional_usdt=total_notional,
        total_margin_usdt=total_notional / lev,
    )


def should_recalibrate(
    *,
    current_price: float,
    last_center: float,
    step_pct: float,
    open_inventory: float,
) -> bool:
    """Recenter only with zero inventory after a >2.5 step drift."""
    if open_inventory and float(open_inventory) > 0:
        return False
    if last_center <= 0 or current_price <= 0:
        return False
    drift = abs(float(current_price) - float(last_center)) / float(last_center)
    return drift > 2.5 * float(step_pct)
