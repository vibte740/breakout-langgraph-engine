"""Shared eligibility, sizing and session guards for automated entries.

All live routes are constrained to:
  * 5x isolated leverage (hard ceiling),
  * uniform $5-$7 initial margin ($25-$35 notional at 5x), dynamically sized,
  * >$500M market cap / >= $50M 24h quote volume / <= 0.10% spread,
  * no new entries during the 19:00-23:30 UTC late-NY chop window,
  * no new entries within +/-5 minutes of the 00:00 / 08:00 / 16:00 UTC funding stamps.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import threading
from typing import Iterable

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
}

# Explicit low-cap / thin-book / memecoin base assets that must NEVER be
# traded unless verified market_cap_usd > $500M AND 24h_volume_usd >= $50M
# AND bid_ask_spread <= 0.04%. These are hard-blocked before entry and before
# any atomic position flip, so zero scan cycles are wasted on them.
LOW_CAP_MEMECOIN_BASES = frozenset({
    "ARIA", "AKE", "AGT", "ICNT", "BLESS", "FIGHT", "BULLA", "HANA",
    "ACT", "WLFI", "VANA", "RIVER", "INIT", "PIEVERSE",
    "LIGHT", "BARD", "XAU", "XAUT", "BLUR",
})
MIN_MARKET_CAP_USD = 500_000_000.0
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
    """True when a symbol's base asset is on the permanent low-cap/meme blocklist."""
    return base_asset_of(symbol) in LOW_CAP_MEMECOIN_BASES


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
    """Return ``(ok, reason)`` for the liquidity / blocklist gate."""
    ticker = normalize_ticker(symbol)
    blocked_set = {
        normalize_ticker(s) for s in (blocked or DEFAULT_BLOCKED_SYMBOLS)
    }
    if ticker in blocked_set:
        return False, "symbol_blocked"
    # Low-cap / memecoin hard block (never tradable unless verified liquid,
    # which these sub-$500M names never are).
    if base_asset_of(ticker) in LOW_CAP_MEMECOIN_BASES:
        return False, "symbol_blocked_low_cap_memecoin"
    try:
        mc = float(market_cap_usd or 0.0)
    except (TypeError, ValueError):
        mc = 0.0
    if mc <= float(min_market_cap_usd):
        return False, "market_cap_below_500m"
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


# ---------------------------------------------------------------------------
# Fast, Purely In-Memory High-Fluctuation & Wick-Spike Entry Guard (< 2ms)
# ---------------------------------------------------------------------------

LIGHTWEIGHT_MAX_SPREAD_PCT = 0.0010  # 0.10% (aligned with .env MAX_SPREAD_PCT=0.001)
LIGHTWEIGHT_MIN_24H_VOLUME_USD = 15_000_000.0  # $15M


def _extract_ohlc(raw: object) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    try:
        if isinstance(raw, (list, tuple)) and len(raw) >= 5:
            o, h, l, c = float(raw[1]), float(raw[2]), float(raw[3]), float(raw[4])
        elif isinstance(raw, dict):
            o = float(raw.get("open") or 0.0)
            h = float(raw.get("high") or 0.0)
            l = float(raw.get("low") or 0.0)
            c = float(raw.get("close") or 0.0)
        else:
            o = float(getattr(raw, "open", 0.0) or 0.0)
            h = float(getattr(raw, "high", 0.0) or 0.0)
            l = float(getattr(raw, "low", 0.0) or 0.0)
            c = float(getattr(raw, "close", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None
    if o <= 0.0 or h <= 0.0 or l <= 0.0 or h < l:
        return None
    return o, h, l, c


def check_lightweight_fluctuation(
    candles: Iterable[object] | None,
    *,
    atr: float = 0.0,
    side: str = "",
    stop_loss: float = 0.0,
    spread_pct: float | None = None,
    volume_24h_usd: float | None = None,
) -> tuple[bool, str]:
    """Purely in-memory (<2ms, zero I/O) high-fluctuation & wick-spike entry filter.

    Returns ``(True, "ok")`` when clean, or ``(False, reason)`` to skip the symbol
    for the current scan cycle only.
    """
    # 1. Spread & liquidity sanity (uses already-loaded fields; zero network calls)
    if spread_pct is not None:
        try:
            if float(spread_pct) > LIGHTWEIGHT_MAX_SPREAD_PCT:
                return False, "wide_spread_above_0.10pct"
        except (TypeError, ValueError):
            pass
    if volume_24h_usd is not None:
        try:
            vol = float(volume_24h_usd)
            if 0.0 < vol < LIGHTWEIGHT_MIN_24H_VOLUME_USD:
                return False, "thin_24h_volume_below_15m"
        except (TypeError, ValueError):
            pass

    if not candles:
        return True, "ok"

    bars = [b for b in (_extract_ohlc(c) for c in candles) if b is not None][-12:]
    if len(bars) < 3:
        return True, "ok"

    atr_val = float(atr or 0.0)
    # 2. Extreme fluctuation on last 1-2 closed candles (> 3.2*ATR or > 2.5% single-bar jump)
    for o, h, l, _ in bars[-2:]:
        rng = h - l
        if atr_val > 0.0 and rng > 3.2 * atr_val:
            return False, "high_fluctuation_wick_chaos"
        if (rng / o) > 0.025:
            return False, "high_fluctuation_wick_chaos"

    # 3. Heavy wicks (wick > 0.72 * range on >= 75% of last 10 closed bars)
    last10 = bars[-10:]
    valid_bars = 0
    heavy_wick_bars = 0
    for o, h, l, c in last10:
        rng = h - l
        if rng <= 1e-12:
            continue
        valid_bars += 1
        wick = max(0.0, h - max(o, c)) + max(0.0, min(o, c) - l)
        if wick > 0.72 * rng:
            heavy_wick_bars += 1
    if valid_bars >= 6 and (heavy_wick_bars / valid_bars) >= 0.75:
        return False, "high_fluctuation_wick_chaos"

    # 4. Opposite-side spike breaching SL on last 3 closed candles
    side_norm = str(side or "").strip().upper()
    sl_val = float(stop_loss or 0.0)
    if side_norm in {"SHORT", "SELL"} and sl_val > 0.0:
        for o, h, l, c in bars[-3:]:
            rng = h - l
            if rng <= 1e-12:
                continue
            upper_wick = max(0.0, h - max(o, c))
            if upper_wick > 0.65 * rng and h >= sl_val:
                return False, "opposite_side_spike_near_sl"
    elif side_norm in {"LONG", "BUY"} and sl_val > 0.0:
        for o, h, l, c in bars[-3:]:
            rng = h - l
            if rng <= 1e-12:
                continue
            lower_wick = max(0.0, min(o, c) - l)
            if lower_wick > 0.65 * rng and l <= sl_val:
                return False, "opposite_side_spike_near_sl"

    return True, "ok"


# ---------------------------------------------------------------------------
# Fast Purely In-Memory UTC+3 Hour-of-Day & Rolling Hourly Loss Guardrail
# ---------------------------------------------------------------------------

SYMBOL_HOUR_BLOCKLISTED = "SYMBOL_HOUR_BLOCKLISTED"
UTC3_TZ = timezone(timedelta(hours=3))

# Per-symbol blocked UTC+3 hours (0-23). Healthy hours stay open for trading
# (e.g., XRP at 15:00 UTC+3, HYPE at 02:00 UTC+3).
DEFAULT_SYMBOL_BLOCKED_HOURS_UTC3: dict[str, frozenset[int]] = {
    "INIT": frozenset({22}),
    "PIEVERSE": frozenset({18, 19, 20}),
    "XRP": frozenset({1, 17}),
    "FIL": frozenset({23, 0}),
    "HYPE": frozenset({8, 16, 17}),
    "AVAX": frozenset({0, 16, 18}),
}

DEFAULT_HOURLY_MAX_LOSSES = 2
DEFAULT_HOURLY_MIN_NET_PNL = -3.0

_HOURLY_LOSS_LOCK = threading.Lock()
# Maps base_asset -> list of (utc_timestamp_seconds, net_pnl, exit_reason)
_HOURLY_OUTCOMES: dict[str, list[tuple[float, float, str]]] = {}


def normalize_base_asset(symbol: str | None) -> str:
    """Normalize any trading pair to its uppercase base asset (strip -SWAP, USDT, PERP, /)."""
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    for suffix in (
        "/USDT:USDT",
        "-USDT-SWAP",
        "_USDT_SWAP",
        "-USDT-PERP",
        ":USDT",
        "-SWAP",
        "SWAP",
        "-PERP",
        "PERP",
        "-USDT",
        "/USDT",
        "_USDT",
        "USDT",
    ):
        if raw.endswith(suffix) and len(raw) > len(suffix):
            raw = raw[: -len(suffix)]
    raw = raw.replace("/", "").replace("-", "").replace(":", "").replace("_", "").strip()
    if raw.endswith("USDT") and len(raw) > 4:
        raw = raw[:-4]
    return raw


def _parse_hour_tokens(spec: str) -> frozenset[int]:
    hours: set[int] = set()
    for part in str(spec or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_raw, b_raw = tok.split("-", 1)
            try:
                a, b = int(a_raw.strip()), int(b_raw.strip())
            except ValueError:
                continue
            if 0 <= a <= 23 and 0 <= b <= 23:
                if a <= b:
                    hours.update(range(a, b + 1))
                else:
                    hours.update(range(a, 24))
                    hours.update(range(0, b + 1))
        else:
            try:
                h = int(tok)
            except ValueError:
                continue
            if 0 <= h <= 23:
                hours.add(h)
    return frozenset(hours)


def parse_symbol_blocked_hours_utc3(spec: str | None = None) -> dict[str, frozenset[int]]:
    """Parse ``SYMBOL_BLOCKED_HOURS_UTC3`` env (JSON or ``SYM:1,17;SYM2:18-20``) over defaults."""
    merged: dict[str, frozenset[int]] = dict(DEFAULT_SYMBOL_BLOCKED_HOURS_UTC3)
    raw = str(
        os.getenv("SYMBOL_BLOCKED_HOURS_UTC3", "") if spec is None else spec
    ).strip()
    if not raw:
        return merged
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                for sym, val in obj.items():
                    base = normalize_base_asset(sym)
                    if not base:
                        continue
                    if isinstance(val, list):
                        hrs = frozenset(int(h) for h in val if 0 <= int(h) <= 23)
                    else:
                        hrs = _parse_hour_tokens(str(val))
                    merged[base] = hrs
                return merged
        except Exception:
            return merged
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        sym_raw, hrs_raw = entry.split(":", 1)
        base = normalize_base_asset(sym_raw)
        if base:
            merged[base] = _parse_hour_tokens(hrs_raw)
    return merged


def _remaining_minutes_for_window(now_utc3: datetime, blocked_hours: frozenset[int]) -> tuple[int, str]:
    """Return ``(remaining_minutes, window_label)`` until the contiguous blocked window ends."""
    start_h = now_utc3.hour
    end_h = start_h
    checked = 0
    while ((end_h + 1) % 24) in blocked_hours and checked < 24:
        end_h = (end_h + 1) % 24
        checked += 1
    end_boundary_h = (end_h + 1) % 24
    extra_hours = checked
    remaining_min = max(1, (60 - now_utc3.minute) + extra_hours * 60)
    window_label = f"{start_h:02d}:00-{end_boundary_h:02d}:00 UTC+3"
    return remaining_min, window_label


def record_symbol_trade_outcome(
    symbol: str | None,
    net_pnl: float,
    exit_reason: str = "",
    *,
    now_utc: datetime | None = None,
) -> None:
    """Record a closed trade outcome in memory for the rolling hourly loss/SL standby guard."""
    base = normalize_base_asset(symbol)
    if not base:
        return
    current = now_utc or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    ts = current.timestamp()
    cutoff = ts - 7200.0
    with _HOURLY_LOSS_LOCK:
        rows = [r for r in _HOURLY_OUTCOMES.get(base, []) if r[0] >= cutoff]
        rows.append((ts, float(net_pnl), str(exit_reason or "").upper()))
        _HOURLY_OUTCOMES[base] = rows[-50:]


def clear_hourly_loss_tracker() -> None:
    """Clear the in-memory rolling hourly loss tracker (used in tests)."""
    with _HOURLY_LOSS_LOCK:
        _HOURLY_OUTCOMES.clear()


def evaluate_symbol_prefilter(
    symbol: str | None,
    *,
    now_utc: datetime | None = None,
    blocked_hours_map: dict[str, frozenset[int]] | None = None,
    allow_secondary_override: bool = False,
) -> dict[str, object]:
    """Purely in-memory UTC+3 Hour-of-Day & Rolling Hourly Loss/SL Symbol Guardrail.

    Never permanently bans a symbol 24/7; blocks only during configured UTC+3 bad
    hours or for the remainder of the current UTC+3 hour after an hourly loss/SL
    cluster. Never modifies leverage, position size, or SL/TP levels.
    """
    _ = allow_secondary_override  # retained for call-site signature compatibility
    base = normalize_base_asset(symbol)
    current = now_utc or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    now_utc3 = current.astimezone(UTC3_TZ)
    hour_utc3 = now_utc3.hour

    if not base:
        return {
            "approved": True,
            "normalized_symbol": "",
            "reason": "OK",
            "hour_utc3": hour_utc3,
            "remaining_minutes": 0,
            "window": "",
        }

    # 1. Per-symbol UTC+3 hour-of-day guardrail
    rules = blocked_hours_map if blocked_hours_map is not None else parse_symbol_blocked_hours_utc3()
    blocked_hours = rules.get(base, frozenset())
    if hour_utc3 in blocked_hours:
        rem_min, win_label = _remaining_minutes_for_window(now_utc3, blocked_hours)
        return {
            "approved": False,
            "normalized_symbol": base,
            "reason": SYMBOL_HOUR_BLOCKLISTED,
            "hour_utc3": hour_utc3,
            "remaining_minutes": rem_min,
            "window": win_label,
        }

    # 2. Rolling hourly loss / SL standby guard (for the remainder of the current UTC+3 hour)
    hour_start_utc3 = now_utc3.replace(minute=0, second=0, microsecond=0)
    hour_start_ts = hour_start_utc3.timestamp()
    cur_ts = current.timestamp()
    max_losses = int(os.getenv("SYMBOL_HOURLY_MAX_LOSSES", str(DEFAULT_HOURLY_MAX_LOSSES)) or DEFAULT_HOURLY_MAX_LOSSES)
    min_net_pnl = float(os.getenv("SYMBOL_HOURLY_MIN_NET_PNL", str(DEFAULT_HOURLY_MIN_NET_PNL)) or DEFAULT_HOURLY_MIN_NET_PNL)

    with _HOURLY_LOSS_LOCK:
        rows = [
            r for r in _HOURLY_OUTCOMES.get(base, [])
            if hour_start_ts <= r[0] <= cur_ts
        ]
    if rows:
        loss_count = sum(1 for _, pnl, er in rows if pnl < 0.0 or er == "SL")
        net_sum = sum(pnl for _, pnl, _ in rows)
        if loss_count >= max_losses or net_sum <= min_net_pnl:
            rem_min = max(1, 60 - now_utc3.minute)
            win_label = f"{hour_utc3:02d}:00-{(hour_utc3 + 1) % 24:02d}:00 UTC+3 (hourly_loss_standby)"
            return {
                "approved": False,
                "normalized_symbol": base,
                "reason": SYMBOL_HOUR_BLOCKLISTED,
                "hour_utc3": hour_utc3,
                "remaining_minutes": rem_min,
                "window": win_label,
            }

    return {
        "approved": True,
        "normalized_symbol": base,
        "reason": "OK",
        "hour_utc3": hour_utc3,
        "remaining_minutes": 0,
        "window": "",
    }
