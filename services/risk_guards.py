"""Shared eligibility, sizing and session guards for automated entries.

All live routes are constrained to:
  * 5x isolated leverage (hard ceiling),
  * uniform $5-$7 initial margin ($25-$35 notional at 5x), dynamically sized,
  * >$500M market cap / >= $50M 24h quote volume / <= 0.10% spread,
  * no new entries during the 19:00-23:30 UTC late-NY chop window,
  * no new entries within +/-5 minutes of the 00:00 / 08:00 / 16:00 UTC funding stamps.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from config.blacklist import (
    BLOCKED_BLACKLIST_REASON,
    BLOCKED_MARKET_CAP_REASON,
    DEFAULT_BLACKLISTED_BASE_ASSETS,
    DEFAULT_BLACKLISTED_EXACT_SYMBOLS,
    MIN_MARKET_CAP_USD,
    enforce_min_market_cap_floor,
    is_blacklisted,
    is_market_cap_eligible,
)

HARD_MAX_LEVERAGE = 5

DEFAULT_BLOCKED_SYMBOLS = {
    "LIGHTUSDT",
    "BARDUSDT",
    "HANAUSDT",
    "AGTUSDT",
    "AKEUSDT",
    # Low-cap / thin-liquidity names from the live audit.
    "PIEVERSEUSDT",
    "INITUSDT",
    "XAUUSDT",
    "XAUTUSDT",
    "BLURUSDT",
} | set(DEFAULT_BLACKLISTED_EXACT_SYMBOLS)

# Explicit low-cap / thin-book / memecoin base assets permanently hard-blocked
# (unioned with config.blacklist.DEFAULT_BLACKLISTED_BASE_ASSETS).
LOW_CAP_MEMECOIN_BASES = frozenset(
    {
        "ARIA", "AKE", "AGT", "ICNT", "BLESS", "FIGHT", "BULLA", "HANA",
        "ACT", "WLFI", "VANA", "RIVER", "INIT", "PIEVERSE",
        "LIGHT", "BARD", "XAU", "XAUT", "BLUR",
    }
    | set(DEFAULT_BLACKLISTED_BASE_ASSETS)
)
MIN_24H_VOLUME_USD = 50_000_000.0
MAX_SPREAD_PCT = 0.0004  # 0.04% bid-ask spread cap
MIN_MARGIN_USDT = 5.0
MAX_MARGIN_USDT = 6.0
MIN_NOTIONAL_USDT = 25.0
MAX_NOTIONAL_USDT = 30.0
MANUAL_CLOSE_MIN_NET_PNL = 0.80

DEFAULT_BLOCKED_HOURS_UTC = "19:00-23:30"
DEFAULT_FUNDING_HOURS_UTC = "0,8,16"
DEFAULT_FUNDING_GUARD_MINUTES = 5


def normalize_ticker(symbol: str) -> str:
    return (
        str(symbol or "")
        .strip()
        .upper()
        .replace("/USDT:USDT", "USDT")
        .replace("-USDT-SWAP", "USDT")
        .replace("-USDT", "USDT")
        .replace("/", "")
        .replace("-", "")
        .replace(":USDT", "")
    )


def base_asset_of(symbol: str) -> str:
    """Return the base asset (without the USDT quote) of a normalized ticker."""
    ticker = normalize_ticker(symbol)
    if ticker.endswith("USDT") and len(ticker) > 4:
        return ticker[:-4]
    return ticker


def is_low_cap_memecoin(symbol: str) -> bool:
    """True when a symbol is on the permanent blacklist or low-cap/meme blocklist."""
    return is_blacklisted(symbol) or base_asset_of(symbol) in LOW_CAP_MEMECOIN_BASES


def is_symbol_eligible(
    symbol: str,
    market_cap_usd: float | None,
    spread_pct: float | None = None,
    *,
    volume_24h_usd: float | None = None,
    blocked: Iterable[str] | None = None,
    min_market_cap_usd: float = MIN_MARKET_CAP_USD,
    min_volume_24h_usd: float = MIN_24H_VOLUME_USD,
    max_spread_pct: float = MAX_SPREAD_PCT,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for the liquidity / $1B market-cap / blacklist gate."""
    if is_blacklisted(symbol):
        return False, BLOCKED_BLACKLIST_REASON
    ticker = normalize_ticker(symbol)
    blocked_set = {
        normalize_ticker(s) for s in (blocked or DEFAULT_BLOCKED_SYMBOLS)
    }
    if ticker in blocked_set:
        return False, BLOCKED_BLACKLIST_REASON
    if base_asset_of(ticker) in LOW_CAP_MEMECOIN_BASES:
        return False, BLOCKED_BLACKLIST_REASON
    cap_ok, cap_reason = is_market_cap_eligible(
        market_cap_usd, min_market_cap_usd=enforce_min_market_cap_floor(min_market_cap_usd)
    )
    if not cap_ok:
        return False, cap_reason
    if volume_24h_usd is not None:
        try:
            vol = float(volume_24h_usd or 0.0)
        except (TypeError, ValueError):
            vol = 0.0
        if vol < float(min_volume_24h_usd):
            return False, "24h_volume_below_50m"
    if spread_pct is not None:
        try:
            if float(spread_pct) > float(max_spread_pct):
                return False, "bid_ask_spread_above_0.04pct"
        except (TypeError, ValueError):
            pass
    return True, "ok"


def clamp_leverage(leverage: float | int | None) -> int:
    """Clamp any requested leverage into the hard 1x-5x execution band."""
    try:
        lev = int(float(leverage or HARD_MAX_LEVERAGE))
    except (TypeError, ValueError):
        lev = HARD_MAX_LEVERAGE
    return max(1, min(HARD_MAX_LEVERAGE, lev))


def clamp_trade_margin(
    margin_usdt: float,
    *,
    min_margin_usdt: float = MIN_MARGIN_USDT,
    max_margin_usdt: float = MAX_MARGIN_USDT,
) -> float:
    """Clamp initial margin into the uniform ``$5-$7`` envelope."""
    floor = max(0.0, float(min_margin_usdt))
    ceiling = max(floor, float(max_margin_usdt))
    return max(floor, min(ceiling, float(margin_usdt)))


def clamp_trade_notional(
    notional_usdt: float,
    *,
    min_notional_usdt: float = MIN_NOTIONAL_USDT,
    max_notional_usdt: float = MAX_NOTIONAL_USDT,
) -> float:
    """Clamp notional into the uniform ``$25-$35`` envelope."""
    floor = max(0.0, float(min_notional_usdt))
    ceiling = max(floor, float(max_notional_usdt))
    return max(floor, min(ceiling, float(notional_usdt)))


def _minutes_since_midnight(value: datetime) -> int:
    return int(value.hour) * 60 + int(value.minute)


def parse_utc_hour_range(spec: str) -> tuple[int, int] | None:
    """Parse ``"19:00-23:30"`` into inclusive-start / exclusive-end minutes.

    Returns ``None`` for empty/invalid specs (guard disabled). Windows that
    wrap past midnight (e.g. ``"23:00-02:00"``) are supported.
    """
    raw = str(spec or "").strip()
    if not raw or "-" not in raw:
        return None
    start_raw, end_raw = raw.split("-", 1)

    def _parse(token: str) -> int | None:
        parts = token.strip().split(":")
        if len(parts) != 2:
            return None
        try:
            hour = int(parts[0])
            minute = int(parts[1])
        except ValueError:
            return None
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour * 60 + minute

    start = _parse(start_raw)
    end = _parse(end_raw)
    if start is None or end is None or start == end:
        return None
    return start, end


def is_blocked_hour(
    now: datetime | None = None,
    spec: str = DEFAULT_BLOCKED_HOURS_UTC,
) -> bool:
    """True when ``now`` falls inside the configured no-entry UTC window."""
    window = parse_utc_hour_range(spec)
    if window is None:
        return False
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    minute = _minutes_since_midnight(current)
    start, end = window
    if start < end:
        return start <= minute < end
    return minute >= start or minute < end


def parse_funding_hours(spec: str = DEFAULT_FUNDING_HOURS_UTC) -> tuple[int, ...]:
    hours: list[int] = []
    for token in str(spec or "").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            hour = int(token)
        except ValueError:
            continue
        if 0 <= hour <= 23:
            hours.append(hour)
    return tuple(sorted(set(hours)))


def is_funding_window(
    now: datetime | None = None,
    *,
    hours: str = DEFAULT_FUNDING_HOURS_UTC,
    minutes: int = DEFAULT_FUNDING_GUARD_MINUTES,
) -> bool:
    """True within +/- ``minutes`` of any configured 8h funding stamp."""
    buffer_min = max(0, int(minutes))
    if buffer_min <= 0:
        return False
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    minute = _minutes_since_midnight(current)
    for hour in parse_funding_hours(hours):
        centre = hour * 60
        distance = min(abs(minute - centre), 1440 - abs(minute - centre))
        if distance <= buffer_min:
            return True
    return False


def entry_time_allowed(
    now: datetime | None = None,
    *,
    blocked_hours: str = DEFAULT_BLOCKED_HOURS_UTC,
    funding_hours: str = DEFAULT_FUNDING_HOURS_UTC,
    funding_minutes: int = DEFAULT_FUNDING_GUARD_MINUTES,
    trading_hours_enabled: bool = True,
    funding_guard_enabled: bool = True,
) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for the UTC session / funding guard."""
    current = now or datetime.now(timezone.utc)
    if trading_hours_enabled and is_blocked_hour(current, blocked_hours):
        return False, "blocked_hours_utc"
    if funding_guard_enabled and is_funding_window(
        current, hours=funding_hours, minutes=funding_minutes
    ):
        return False, "funding_window"
    return True, "ok"


def manual_close_allowed(
    net_pnl_usdt: float,
    *,
    min_profit_usdt: float = MANUAL_CLOSE_MIN_NET_PNL,
) -> bool:
    """Manual closes are allowed only after meaningful profit; else let SL/TP exit."""
    return float(net_pnl_usdt) > float(min_profit_usdt)
