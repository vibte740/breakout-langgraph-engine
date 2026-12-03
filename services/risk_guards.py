"""Shared eligibility and exposure guards for entries and manual exits."""
from __future__ import annotations

from typing import Any, Iterable

DEFAULT_BLOCKED_SYMBOLS = {
    "LIGHTUSDT",
    "BARDUSDT",
    "HANAUSDT",
    "AGTUSDT",
    "AKEUSDT",
}
MIN_MARKET_CAP_USD = 500_000_000.0
MAX_SPREAD_PCT = 0.0004
MIN_MARGIN_USDT = 15.0
# MAX_MARGIN_USDT = 50.0  # REMOVED: no hard cap, 50% balance sizing with 90% max_total_margin_pct guard
# MAX_NOTIONAL_USDT = 250.0  # REMOVED: no hard cap, 50% balance * 8x leverage sizing
MIN_NOTIONAL_USDT = 75.0
MANUAL_CLOSE_MIN_NET_PNL = 0.80


def normalize_ticker(symbol: str) -> str:
    return (
        str(symbol or "")
        .strip()
        .upper()
        .replace("/USDT:USDT", "USDT")
        .replace("/", "")
        .replace("-", "")
    )


def is_symbol_eligible(
    symbol: str,
    market_cap_usd: float | None,
    spread_pct: float | None = None,
    *,
    blocked: Iterable[str] | None = None,
    min_market_cap_usd: float = MIN_MARKET_CAP_USD,
    max_spread_pct: float = MAX_SPREAD_PCT,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for the >$500M / spread / blocklist gate."""
    ticker = normalize_ticker(symbol)
    blocked_set = {
        normalize_ticker(s) for s in (blocked or DEFAULT_BLOCKED_SYMBOLS)
    }
    if ticker in blocked_set:
        return False, "symbol_blocked"
    try:
        mc = float(market_cap_usd or 0.0)
    except (TypeError, ValueError):
        mc = 0.0
    if mc <= float(min_market_cap_usd):
        return False, "market_cap_below_500m"
    if spread_pct is not None:
        try:
            if float(spread_pct) > float(max_spread_pct):
                return False, "bid_ask_spread_above_0.04pct"
        except (TypeError, ValueError):
            pass
    return True, "ok"


def clamp_trade_margin(
    margin_usdt: float,
    *,
    min_margin_usdt: float = MIN_MARGIN_USDT,
    # max_margin_usdt removed: 50% balance sizing with 90% max_total_margin_pct guard handles cap
) -> float:
    """Clamp initial margin floor at $15 (caller verifies free balance and 90% cap)."""
    return max(float(margin_usdt), float(min_margin_usdt))


def clamp_trade_notional(
    notional_usdt: float,
    *,
    min_notional_usdt: float = MIN_NOTIONAL_USDT,
    # max_notional_usdt removed: 50% balance * 8x leverage sizing handles cap
) -> float:
    notional = float(notional_usdt)
    if notional < min_notional_usdt:
        raise ValueError("notional_below_minimum")
    return notional


def manual_close_allowed(
    net_pnl_usdt: float,
    *,
    min_profit_usdt: float = MANUAL_CLOSE_MIN_NET_PNL,
) -> bool:
    """Manual closes are allowed only after meaningful profit; else let SL/TP exit."""
    return float(net_pnl_usdt) > float(min_profit_usdt)
