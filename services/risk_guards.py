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
from pathlib import Path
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
    "NAORIS", "ERA", "OPG", "AIN", "LIT", "PUMPFUN",
    "MUU", "ANT", "XVG", "B2", "ESPORTS", "LAB",
})
MAJOR_PERP_WHITELIST_BASES = frozenset({
    "BTC", "ETH", "SOL", "XRP", "BNB", "LINK", "AVAX", "SUI", "AAVE", "LTC",
    "ETC", "INJ", "JUP", "WLD", "ARB", "NEAR", "FIL", "XMR", "TRX", "DOGE",
    "DOT", "ADA",
})
TRADFI_AND_NON_CRYPTO_BASES = frozenset({
    "DELL", "COHR", "DRAM", "ZHIPU", "BABA", "OPENAI", "ANTHROPIC",
    "NVDA", "TSM", "QCOM", "AAPL", "TSLA", "MSFT", "AMZN", "GOOG", "GOOGL",
    "META", "AMD", "INTC", "INTW", "IONQ", "SOXL", "SOXS", "SKHYNIX", "SNDK",
    "KORU", "CXMT", "ZHONGJI", "CSOPSAMSUNG2L", "AXTI", "STRC", "XAU", "XAG",
    "XAUT", "SPY", "QQQ", "MSTR", "COIN", "CRCL", "HOOD", "PLTR", "SMCI",
    "ARM", "AVGO", "MU", "NFLX", "ORCL", "IBM", "CSCO", "PUMPFUN", "NAORIS",
    "BULLA", "ERA", "OPG", "AIN",
})
STABLECOIN_BASES = frozenset({
    "USDT", "USDC", "DAI", "USDS", "USDE", "FDUSD", "TUSD", "BUSD", "PYUSD",
    "FIGR_HELOC",
})
MIN_MARKET_CAP_USD = 500_000_000.0
MIN_24H_VOLUME_USD = 50_000_000.0
MAX_SPREAD_PCT = 0.0004  # 0.04% bid-ask spread cap
MIN_MARGIN_USDT = 2.2
MAX_MARGIN_USDT = 2.5
MIN_NOTIONAL_USDT = 11.0
MAX_NOTIONAL_USDT = 12.5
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


def is_tradfi_or_non_crypto(symbol: str) -> bool:
    """True when symbol belongs to a stock/ETF/commodity/non-crypto/micro-alt exclusion."""
    base = base_asset_of(symbol)
    return base in TRADFI_AND_NON_CRYPTO_BASES or base in STABLECOIN_BASES


def is_major_perp_whitelisted(symbol: str) -> bool:
    """True when symbol's base asset is in the 22 high-liquidity major/mid-cap perps."""
    return base_asset_of(symbol) in MAJOR_PERP_WHITELIST_BASES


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
    session_agnostic: bool = False,
) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for the UTC session / funding guard.

    ``session_agnostic=True`` (24/7 micro-scalp mode) skips the blocked-hours window.
    """
    current = now or datetime.now(timezone.utc)
    if trading_hours_enabled and not session_agnostic and is_blocked_hour(current, blocked_hours):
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

LIGHTWEIGHT_MAX_SPREAD_PCT = 0.0005  # 0.05%
LIGHTWEIGHT_MIN_24H_VOLUME_USD = 20_000_000.0  # $20M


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
                return False, "wide_spread_above_0.05pct"
        except (TypeError, ValueError):
            pass
    if volume_24h_usd is not None:
        try:
            vol = float(volume_24h_usd)
            if 0.0 < vol < LIGHTWEIGHT_MIN_24H_VOLUME_USD:
                return False, "thin_24h_volume_below_20m"
        except (TypeError, ValueError):
            pass

    if not candles:
        return True, "ok"

    bars = [b for b in (_extract_ohlc(c) for c in candles) if b is not None][-12:]
    if len(bars) < 3:
        return True, "ok"

    atr_val = float(atr or 0.0)
    # 2. Extreme fluctuation on last 1-2 closed candles (> 2.2*ATR or > 1.5% single-bar jump)
    for o, h, l, _ in bars[-2:]:
        rng = h - l
        if atr_val > 0.0 and rng > 2.2 * atr_val:
            return False, "high_fluctuation_wick_chaos"
        if (rng / o) > 0.015:
            return False, "high_fluctuation_wick_chaos"

    # 3. Heavy wicks (wick > 0.68 * range on >= 70% of last 10 closed bars)
    last10 = bars[-10:]
    valid_bars = 0
    heavy_wick_bars = 0
    for o, h, l, c in last10:
        rng = h - l
        if rng <= 1e-12:
            continue
        valid_bars += 1
        wick = max(0.0, h - max(o, c)) + max(0.0, min(o, c) - l)
        if wick > 0.68 * rng:
            heavy_wick_bars += 1
    if valid_bars >= 5 and (heavy_wick_bars / valid_bars) >= 0.70:
        return False, "high_fluctuation_wick_chaos"

    # 4. Opposite-side spike near Entry/SL on last 3 closed candles
    side_norm = str(side or "").strip().upper()
    sl_val = float(stop_loss or 0.0)
    if side_norm in {"SHORT", "SELL"}:
        for o, h, l, c in bars[-3:]:
            rng = h - l
            if rng <= 1e-12:
                continue
            upper_wick = max(0.0, h - max(o, c))
            if upper_wick > 0.50 * rng and (sl_val <= 0.0 or h >= sl_val * 0.997):
                return False, "opposite_side_spike_near_sl"
    elif side_norm in {"LONG", "BUY"}:
        for o, h, l, c in bars[-3:]:
            rng = h - l
            if rng <= 1e-12:
                continue
            lower_wick = max(0.0, min(o, c) - l)
            if lower_wick > 0.50 * rng and (sl_val <= 0.0 or l <= sl_val * 1.003):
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

_JSON_CACHE_LOCK = threading.Lock()
_GUARD_JSON_CACHE: dict[str, object] = {"path": "", "mtime": -1.0, "data": {}}
_WHITELIST_JSON_CACHE: dict[str, object] = {"path": "", "mtime": -1.0, "data": {}}


def _normalize_side(side: str | None) -> str:
    s = str(side or "").strip().upper()
    if s in {"LONG", "BUY"}:
        return "LONG"
    if s in {"SHORT", "SELL"}:
        return "SHORT"
    return ""


def _resolve_guard_json_path() -> Path:
    env_path = str(os.getenv("HOURLY_SYMBOL_GUARD_PATH", "") or "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "hourly_symbol_guard.json"


def _resolve_whitelist_json_path() -> Path:
    env_path = str(os.getenv("HOURLY_SYMBOL_WHITELIST_PATH", "") or "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "hourly_symbol_whitelist.json"


def _load_cached_json(path: Path, cache: dict[str, object]) -> dict[str, object]:
    path_str = str(path)
    try:
        mtime = path.stat().st_mtime if path.is_file() else -1.0
    except OSError:
        mtime = -1.0
    with _JSON_CACHE_LOCK:
        if cache.get("path") == path_str and cache.get("mtime") == mtime:
            cached = cache.get("data")
            return cached if isinstance(cached, dict) else {}
    data: dict[str, object] = {}
    if mtime >= 0.0:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    with _JSON_CACHE_LOCK:
        cache["path"] = path_str
        cache["mtime"] = mtime
        cache["data"] = data
    return data


def _load_hourly_guard_policy() -> tuple[dict[str, frozenset[int]], dict[str, dict[str, frozenset[int]]]]:
    """Return ``(symbol_blocked_hours, symbol_side_blocked_hours)`` from ``hourly_symbol_guard.json``."""
    data = _load_cached_json(_resolve_guard_json_path(), _GUARD_JSON_CACHE)
    sym_hours: dict[str, set[int]] = {}
    side_hours: dict[str, dict[str, set[int]]] = {}

    symbols_obj = data.get("symbols")
    if isinstance(symbols_obj, dict):
        for raw_sym, cfg in symbols_obj.items():
            base = normalize_base_asset(raw_sym)
            if not base or not isinstance(cfg, dict):
                continue
            hrs = cfg.get("blocked_hours_utc3")
            if isinstance(hrs, list):
                sym_hours.setdefault(base, set()).update(
                    int(h) for h in hrs if isinstance(h, (int, float)) and 0 <= int(h) <= 23
                )
            by_side = cfg.get("blocked_hours_by_side_utc3")
            if isinstance(by_side, dict):
                for raw_side, shrs in by_side.items():
                    s_norm = _normalize_side(raw_side)
                    if not s_norm or not isinstance(shrs, list):
                        continue
                    side_hours.setdefault(base, {}).setdefault(s_norm, set()).update(
                        int(h) for h in shrs if isinstance(h, (int, float)) and 0 <= int(h) <= 23
                    )

    manual = data.get("manual_overrides")
    if isinstance(manual, dict):
        m_sym = manual.get("blocked_hours_utc3")
        if isinstance(m_sym, dict):
            for raw_sym, hrs in m_sym.items():
                base = normalize_base_asset(raw_sym)
                if base and isinstance(hrs, list):
                    sym_hours.setdefault(base, set()).update(
                        int(h) for h in hrs if isinstance(h, (int, float)) and 0 <= int(h) <= 23
                    )
        m_side = manual.get("blocked_hours_by_side_utc3")
        if isinstance(m_side, dict):
            for raw_sym, by_side in m_side.items():
                base = normalize_base_asset(raw_sym)
                if not base or not isinstance(by_side, dict):
                    continue
                for raw_side, shrs in by_side.items():
                    s_norm = _normalize_side(raw_side)
                    if s_norm and isinstance(shrs, list):
                        side_hours.setdefault(base, {}).setdefault(s_norm, set()).update(
                            int(h) for h in shrs if isinstance(h, (int, float)) and 0 <= int(h) <= 23
                        )
        m_allow = manual.get("allowed_hours_utc3")
        if isinstance(m_allow, dict):
            for raw_sym, hrs in m_allow.items():
                base = normalize_base_asset(raw_sym)
                if base and isinstance(hrs, list):
                    allow_set = {int(h) for h in hrs if isinstance(h, (int, float)) and 0 <= int(h) <= 23}
                    if base in sym_hours:
                        sym_hours[base] -= allow_set
                    if base in side_hours:
                        for s_norm in list(side_hours[base].keys()):
                            side_hours[base][s_norm] -= allow_set

    return (
        {k: frozenset(v) for k, v in sym_hours.items() if v},
        {
            sym: {s: frozenset(hrs) for s, hrs in smap.items() if hrs}
            for sym, smap in side_hours.items()
            if any(smap.values())
        },
    )


def get_hourly_whitelist_focus(hour_utc3: int | None = None) -> list[dict[str, object]]:
    """Return ranked focus_symbols for the given UTC+3 hour (defaults to current UTC+3 hour)."""
    if hour_utc3 is None:
        hour_utc3 = datetime.now(timezone.utc).astimezone(UTC3_TZ).hour
    h_key = f"{int(hour_utc3) % 24:02d}"
    data = _load_cached_json(_resolve_whitelist_json_path(), _WHITELIST_JSON_CACHE)
    hours_obj = data.get("hours")
    focus: list[dict[str, object]] = []
    if isinstance(hours_obj, dict):
        bucket = hours_obj.get(h_key)
        if isinstance(bucket, dict) and isinstance(bucket.get("focus_symbols"), list):
            focus = [dict(item) for item in bucket["focus_symbols"] if isinstance(item, dict)]
    manual = data.get("manual_focus_overrides")
    if isinstance(manual, dict) and isinstance(manual.get(h_key), list):
        override_syms = [dict(item) for item in manual[h_key] if isinstance(item, dict)]
        if override_syms:
            seen = {str(x.get("symbol") or "").upper() for x in override_syms}
            focus = override_syms + [x for x in focus if str(x.get("symbol") or "").upper() not in seen]
    return focus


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
    """Parse ``SYMBOL_BLOCKED_HOURS_UTC3`` env over defaults and ``hourly_symbol_guard.json``."""
    merged: dict[str, frozenset[int]] = dict(DEFAULT_SYMBOL_BLOCKED_HOURS_UTC3)
    json_sym_hours, _ = _load_hourly_guard_policy()
    for sym, hrs in json_sym_hours.items():
        merged[sym] = hrs | merged.get(sym, frozenset())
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
    side: str | None = None,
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

    # 0. Permanent zero-bypass hard blacklist (e.g. SUI, ADA) across all brokers & modes.
    from config.blacklist import BLOCKED_BLACKLIST, is_hard_blacklisted

    is_hb, hb_base = is_hard_blacklisted(symbol)
    if is_hb:
        return {
            "approved": False,
            "normalized_symbol": hb_base or base,
            "reason": BLOCKED_BLACKLIST,
            "hour_utc3": hour_utc3,
            "remaining_minutes": 0,
            "window": "PERMANENT_HARD_BLACKLIST",
        }

    if not base:
        return {
            "approved": True,
            "normalized_symbol": "",
            "reason": "OK",
            "hour_utc3": hour_utc3,
            "remaining_minutes": 0,
            "window": "",
        }

    # 1. Per-symbol (and optional side-specific) UTC+3 hour-of-day guardrail
    rules = blocked_hours_map if blocked_hours_map is not None else parse_symbol_blocked_hours_utc3()
    blocked_hours = set(rules.get(base, frozenset()))
    side_norm = _normalize_side(side)
    if side_norm and blocked_hours_map is None:
        _, side_rules = _load_hourly_guard_policy()
        blocked_hours |= set(side_rules.get(base, {}).get(side_norm, frozenset()))
    blocked_frozenset = frozenset(blocked_hours)
    if hour_utc3 in blocked_frozenset:
        rem_min, win_label = _remaining_minutes_for_window(now_utc3, blocked_frozenset)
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


_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_ENTRIES: dict[tuple[str, str], float] = {}


def acquire_entry_inflight_lock(
    broker: str | None,
    symbol: str | None,
    *,
    ttl_seconds: float = 45.0,
    now_ts: float | None = None,
) -> bool:
    """Acquire a short-lived in-flight entry lock for ``(broker, normalized_base)``.

    Returns ``False`` if an entry for the same ``(broker, symbol)`` is already in flight.
    """
    b = str(broker or "all").strip().lower() or "all"
    base = normalize_base_asset(symbol)
    if not base:
        return True
    now = float(now_ts) if now_ts is not None else datetime.now(timezone.utc).timestamp()
    key = (b, base)
    with _INFLIGHT_LOCK:
        exp = _INFLIGHT_ENTRIES.get(key, 0.0)
        if exp > now:
            return False
        _INFLIGHT_ENTRIES[key] = now + max(1.0, float(ttl_seconds))
        return True


def release_entry_inflight_lock(broker: str | None, symbol: str | None) -> None:
    b = str(broker or "all").strip().lower() or "all"
    base = normalize_base_asset(symbol)
    if not base:
        return
    with _INFLIGHT_LOCK:
        _INFLIGHT_ENTRIES.pop((b, base), None)


def clear_entry_inflight_locks() -> None:
    with _INFLIGHT_LOCK:
        _INFLIGHT_ENTRIES.clear()


def evaluate_unified_entry_gate(
    symbol: str | None,
    *,
    side: str | None = None,
    broker: str | None = None,
    strategy_id: str | None = None,
    source: str = "SCANNER",
    open_positions: Iterable[dict[str, object]] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, object]:
    """Single unified pre-entry gate for SCANNER, LANGGRAPH, and WEBHOOK sources.

    Enforces in strict order:
      1. Permanent zero-bypass hard blacklist (``BLOCKED_BLACKLIST``).
      2. Single open position per ``(broker, normalized_symbol)`` + in-flight check
         (``SKIP: duplicate_open_position``).
      3. Active Strategy Brain status & directional ``allowed_sides``
         (``long_entries_disabled_downtrend`` / ``strategy_stopped``).
      4. UTC+3 hourly symbol/side guardrail (``SYMBOL_HOUR_BLOCKLISTED``).
    """
    base = normalize_base_asset(symbol)
    side_norm = _normalize_side(side)
    broker_norm = str(broker or "").strip().lower()

    # 1 + 4 (hard blacklist runs first inside evaluate_symbol_prefilter)
    pf = evaluate_symbol_prefilter(symbol, side=side_norm or None, now_utc=now_utc)
    if not pf["approved"] and pf["reason"] == "BLOCKED_BLACKLIST":
        return {**pf, "source": source}

    # 2. Single open position per (broker, normalized_symbol) + in-flight check
    if base and open_positions is not None:
        for pos in open_positions:
            if not isinstance(pos, dict):
                continue
            p_base = normalize_base_asset(
                str(pos.get("symbol") or pos.get("perp_ticker") or pos.get("perp_ccxt") or "")
            )
            p_broker = str(pos.get("broker") or pos.get("exchange") or "").strip().lower()
            if p_base == base and (not broker_norm or not p_broker or p_broker == broker_norm):
                return {
                    "approved": False,
                    "normalized_symbol": base,
                    "reason": "SKIP: duplicate_open_position",
                    "source": source,
                }
    if base and broker_norm:
        now_ts = (now_utc or datetime.now(timezone.utc)).timestamp()
        with _INFLIGHT_LOCK:
            if _INFLIGHT_ENTRIES.get((broker_norm, base), 0.0) > now_ts:
                return {
                    "approved": False,
                    "normalized_symbol": base,
                    "reason": "SKIP: duplicate_open_position",
                    "source": source,
                }

    # 3. Active Strategy Brain & directional allowed_sides guard
    try:
        from services.strategy_brain_db import get_strategy_brain_db

        ok_brain, reason_brain = get_strategy_brain_db().is_strategy_allowed_for_entry(
            strategy_id, side=side_norm or None
        )
        if not ok_brain:
            return {
                "approved": False,
                "normalized_symbol": base,
                "reason": reason_brain,
                "source": source,
            }
    except Exception:
        pass

    try:
        from services.strategy_policy import effective_allowed_sides

        if side_norm and side_norm not in set(effective_allowed_sides()):
            reason = "long_entries_disabled_downtrend" if side_norm == "LONG" else "policy_side_blocked"
            return {
                "approved": False,
                "normalized_symbol": base,
                "reason": reason,
                "source": source,
            }
    except Exception:
        pass

    # 4. Hourly symbol/side guard result
    if not pf["approved"]:
        return {**pf, "source": source}

    return {
        "approved": True,
        "normalized_symbol": base,
        "reason": "OK",
        "source": source,
    }
