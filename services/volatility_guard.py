"""Hard High-Fluctuation / Anti-Whipsaw / Stop-Hunt Coin Blocker & Auto-Quarantine.

Inspects the last 25 closed candles (1m / 5m) before ANY entry or signal
approval to block chaotic, long-wick, stop-hunting coins:
  1. ``BLOCKED_HIGH_FLUCTUATION_WHIPSAW``:
     * Average wick-to-range ratio over last 15 candles > 0.55, OR
     * Alternating direction churn (``flip_rate``) >= 0.65 with overlapping ranges, OR
     * Abnormal candle spike ``max(range) > 3.0 * median(range)`` in last 20 bars.
  2. ``BLOCKED_SHORT_STOP_HUNT_RISK`` (SHORT entries only):
     * Any of the last 5 candles printed a sharp upward spike
       (``upper_wick > 1.8 * body`` AND ``upper_wick > 0.45 * total_range``)
       reaching near/above the proposed ``SL`` level (``high >= sl * 0.997``), OR
     * ``current_atr_pct > 1.6 * rolling_24h_atr_pct``.
  3. Auto-quarantine in ``data/whipsaw_quarantine.json`` for 6 hours (21600s)
     and automatic promotion into permanent ``data/coin_blacklist.json`` after
     repeated whipsaw strikes (default >= 3).
"""
from __future__ import annotations

import json
import logging
import os
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from config.blacklist import (
    add_to_permanent_blacklist,
    normalize_symbol_for_blacklist,
)

logger = logging.getLogger(__name__)

BLOCKED_WHIPSAW_REASON = "BLOCKED_HIGH_FLUCTUATION_WHIPSAW"
BLOCKED_SHORT_STOP_HUNT_REASON = "BLOCKED_SHORT_STOP_HUNT_RISK"

DEFAULT_QUARANTINE_SECONDS: float = 21600.0  # 6 hours
DEFAULT_PERMANENT_STRIKES: int = 3

MAX_AVG_WICK_RATIO: float = 0.55
MAX_FLIP_RATE: float = 0.65
MAX_RANGE_SPIKE_MULT: float = 3.0

SHORT_UPPER_WICK_BODY_MULT: float = 1.8
SHORT_UPPER_WICK_RANGE_MIN: float = 0.45
SHORT_SL_PROXIMITY_FACTOR: float = 0.997  # within 0.3% of SL or above
SHORT_ATR_SPIKE_MULT: float = 1.6

_Q_LOCK = threading.Lock()
_Q_CACHE: dict[str, Any] = {"path": "", "mtime": -1.0, "entries": {}}


@dataclass(frozen=True)
class WhipsawCheckResult:
    allowed: bool
    reason: str
    wick_ratio: float = 0.0
    flip_rate: float = 0.0
    spike_ratio: float = 0.0
    atr_ratio: float = 0.0
    detail: str = ""


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_candle(raw: Any) -> tuple[float, float, float, float] | None:
    """Extract ``(open, high, low, close)`` from OHLCV model, dict, or CCXT list."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) >= 5:
        o, h, l, c = _f(raw[1]), _f(raw[2]), _f(raw[3]), _f(raw[4])
    elif isinstance(raw, dict):
        o = _f(raw.get("open"))
        h = _f(raw.get("high"))
        l = _f(raw.get("low"))
        c = _f(raw.get("close"))
    else:
        o = _f(getattr(raw, "open", 0.0))
        h = _f(getattr(raw, "high", 0.0))
        l = _f(getattr(raw, "low", 0.0))
        c = _f(getattr(raw, "close", 0.0))
    if h <= 0 or l <= 0 or h < l:
        return None
    return o, h, l, c


def _estimate_atr_pct_from_candles(
    candles: list[tuple[float, float, float, float]],
) -> tuple[float, float]:
    """Return ``(recent_atr_pct, baseline_atr_pct)`` from parsed ``(o, h, l, c)`` bars."""
    if len(candles) < 15:
        return 0.0, 0.0
    trs_pct: list[float] = []
    for idx in range(1, len(candles)):
        _, h, l, c = candles[idx]
        prev_c = candles[idx - 1][3]
        if c <= 0 or prev_c <= 0:
            continue
        tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
        trs_pct.append((tr / c) * 100.0)
    if len(trs_pct) < 14:
        return 0.0, 0.0
    recent = sum(trs_pct[-14:]) / 14.0
    baseline = statistics.median(trs_pct) if trs_pct else 0.0
    return recent, baseline


def evaluate_whipsaw_and_stop_hunt(
    candles: Sequence[Any] | None,
    *,
    side: str = "",
    stop_loss: float = 0.0,
    current_atr_pct: float | None = None,
    rolling_24h_atr_pct: float | None = None,
) -> WhipsawCheckResult:
    """Inspect the last 25 closed candles for high-fluctuation whipsaw & short stop-hunt risk."""
    if not candles:
        return WhipsawCheckResult(allowed=True, reason="ok")

    parsed_all = [c for c in (_parse_candle(r) for r in candles) if c is not None]
    if len(parsed_all) < 5:
        return WhipsawCheckResult(allowed=True, reason="ok")

    window25 = parsed_all[-25:]
    window20 = window25[-20:]
    window15 = window25[-15:]
    window5 = window25[-5:]

    # 1a. Average wick-to-range ratio across last 15 candles
    wick_ratios: list[float] = []
    for o, h, l, c in window15:
        total_range = h - l
        if total_range <= 1e-12:
            continue
        upper_wick = max(0.0, h - max(o, c))
        lower_wick = max(0.0, min(o, c) - l)
        wick_ratios.append((upper_wick + lower_wick) / total_range)
    avg_wick_ratio = (sum(wick_ratios) / len(wick_ratios)) if wick_ratios else 0.0

    # 1b. Alternating direction churn (flip_rate) with overlapping ranges
    flips = 0
    comparisons = 0
    for idx in range(1, len(window15)):
        o1, h1, l1, c1 = window15[idx - 1]
        o2, h2, l2, c2 = window15[idx]
        d1 = 1 if c1 > o1 else (-1 if c1 < o1 else 0)
        d2 = 1 if c2 > o2 else (-1 if c2 < o2 else 0)
        comparisons += 1
        overlaps = min(h1, h2) >= max(l1, l2)
        if d1 != 0 and d2 != 0 and d1 != d2 and overlaps:
            flips += 1
    flip_rate = (flips / comparisons) if comparisons > 0 else 0.0

    # 1c. Extreme abnormal candle spikes (max_range > 3.0 * median_range in last 20 bars)
    ranges20 = [h - l for _, h, l, _ in window20 if (h - l) > 1e-12]
    median_range = statistics.median(ranges20) if ranges20 else 0.0
    max_range = max(ranges20) if ranges20 else 0.0
    spike_ratio = (max_range / median_range) if median_range > 1e-12 else 0.0

    if avg_wick_ratio > MAX_AVG_WICK_RATIO:
        return WhipsawCheckResult(
            allowed=False,
            reason=BLOCKED_WHIPSAW_REASON,
            wick_ratio=round(avg_wick_ratio, 4),
            flip_rate=round(flip_rate, 4),
            spike_ratio=round(spike_ratio, 4),
            detail=f"avg_wick_ratio={avg_wick_ratio:.2f}>{MAX_AVG_WICK_RATIO:.2f}",
        )
    if comparisons >= 4 and flip_rate >= MAX_FLIP_RATE:
        return WhipsawCheckResult(
            allowed=False,
            reason=BLOCKED_WHIPSAW_REASON,
            wick_ratio=round(avg_wick_ratio, 4),
            flip_rate=round(flip_rate, 4),
            spike_ratio=round(spike_ratio, 4),
            detail=f"flip_rate={flip_rate:.2f}>={MAX_FLIP_RATE:.2f}",
        )
    if len(ranges20) >= 6 and spike_ratio > MAX_RANGE_SPIKE_MULT:
        return WhipsawCheckResult(
            allowed=False,
            reason=BLOCKED_WHIPSAW_REASON,
            wick_ratio=round(avg_wick_ratio, 4),
            flip_rate=round(flip_rate, 4),
            spike_ratio=round(spike_ratio, 4),
            detail=f"range_spike={spike_ratio:.2f}x>{MAX_RANGE_SPIKE_MULT:.1f}x",
        )

    # 2. Short-specific Anti-Stop-Hunt & Spike Guard
    side_norm = str(side or "").strip().upper()
    if side_norm in {"SHORT", "SELL"}:
        sl = _f(stop_loss, 0.0)
        for o, h, l, c in window5:
            total_range = h - l
            if total_range <= 1e-12:
                continue
            body = abs(c - o)
            upper_wick = max(0.0, h - max(o, c))
            sharp_upper_spike = (
                upper_wick > SHORT_UPPER_WICK_BODY_MULT * max(body, 1e-12)
                and upper_wick > SHORT_UPPER_WICK_RANGE_MIN * total_range
            )
            near_or_above_sl = (sl <= 0.0) or (h >= sl * SHORT_SL_PROXIMITY_FACTOR)
            if sharp_upper_spike and near_or_above_sl:
                return WhipsawCheckResult(
                    allowed=False,
                    reason=BLOCKED_SHORT_STOP_HUNT_REASON,
                    wick_ratio=round(avg_wick_ratio, 4),
                    flip_rate=round(flip_rate, 4),
                    spike_ratio=round(spike_ratio, 4),
                    detail=f"short_upper_wick_spike high={h:.6g} sl={sl:.6g}",
                )

        est_cur, est_base = _estimate_atr_pct_from_candles(parsed_all)
        cur_atr = _f(current_atr_pct, 0.0) if current_atr_pct is not None else est_cur
        base_atr = _f(rolling_24h_atr_pct, 0.0) if rolling_24h_atr_pct is not None else est_base
        atr_ratio = (cur_atr / base_atr) if (cur_atr > 0 and base_atr > 1e-12) else 0.0
        if atr_ratio > SHORT_ATR_SPIKE_MULT:
            return WhipsawCheckResult(
                allowed=False,
                reason=BLOCKED_SHORT_STOP_HUNT_REASON,
                wick_ratio=round(avg_wick_ratio, 4),
                flip_rate=round(flip_rate, 4),
                spike_ratio=round(spike_ratio, 4),
                atr_ratio=round(atr_ratio, 4),
                detail=f"short_atr_spike={atr_ratio:.2f}x>{SHORT_ATR_SPIKE_MULT:.1f}x",
            )

    return WhipsawCheckResult(
        allowed=True,
        reason="ok",
        wick_ratio=round(avg_wick_ratio, 4),
        flip_rate=round(flip_rate, 4),
        spike_ratio=round(spike_ratio, 4),
    )


# ---------------------------------------------------------------------------
# Auto-Quarantine Store (data/whipsaw_quarantine.json) + Dynamic Blacklist
# ---------------------------------------------------------------------------


def resolve_whipsaw_quarantine_path() -> Path:
    env = str(os.getenv("WHIPSAW_QUARANTINE_PATH") or "").strip()
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = os.getenv("DATA_DIR")
    if data_dir:
        return Path(data_dir) / "whipsaw_quarantine.json"
    return repo_root / "data" / "whipsaw_quarantine.json"


def _load_quarantine_entries() -> dict[str, dict[str, Any]]:
    path = resolve_whipsaw_quarantine_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    with _Q_LOCK:
        if _Q_CACHE["path"] == str(path) and _Q_CACHE["mtime"] == mtime:
            return dict(_Q_CACHE["entries"])
        entries: dict[str, dict[str, Any]] = {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                src = raw.get("symbols") if isinstance(raw.get("symbols"), dict) else raw
                for k, v in src.items():
                    if isinstance(v, dict):
                        entries[str(k).strip().upper()] = dict(v)
        except Exception as exc:
            logger.debug("whipsaw_quarantine read skipped (%s): %s", path, exc)
        _Q_CACHE["path"] = str(path)
        _Q_CACHE["mtime"] = mtime
        _Q_CACHE["entries"] = entries
        return dict(entries)


def _save_quarantine_entries(entries: dict[str, dict[str, Any]]) -> None:
    path = resolve_whipsaw_quarantine_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"symbols": entries, "updated_ts": time.time()}
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        with _Q_LOCK:
            _Q_CACHE["path"] = str(path)
            _Q_CACHE["mtime"] = path.stat().st_mtime
            _Q_CACHE["entries"] = dict(entries)
    except Exception as exc:
        logger.warning("whipsaw_quarantine write failed (%s): %s", path, exc)


def is_whipsaw_quarantined(
    symbol: str | None, *, now: float | None = None
) -> tuple[bool, dict[str, Any] | None]:
    """Return ``(True, entry)`` if ``symbol`` is currently in 6h whipsaw quarantine."""
    compact, base = normalize_symbol_for_blacklist(symbol)
    if not compact and not base:
        return False, None
    entries = _load_quarantine_entries()
    ts = time.time() if now is None else float(now)
    for key in (compact, base, f"{base}USDT" if base else ""):
        if not key:
            continue
        rec = entries.get(key)
        if isinstance(rec, dict) and _f(rec.get("quarantined_until"), 0.0) > ts:
            return True, dict(rec)
    return False, None


def quarantine_whipsaw_symbol(
    symbol: str | None,
    *,
    reason: str = BLOCKED_WHIPSAW_REASON,
    wick_ratio: float = 0.0,
    flip_rate: float = 0.0,
    broker: str = "",
    side: str = "",
    ttl_seconds: float = DEFAULT_QUARANTINE_SECONDS,
    now: float | None = None,
) -> dict[str, Any]:
    """Quarantine a choppy/whipsaw coin for >= 6h; auto-promote to permanent blacklist on repeat strikes."""
    compact, base = normalize_symbol_for_blacklist(symbol)
    key = compact or base or str(symbol or "").strip().upper()
    if not key:
        return {}
    ts = time.time() if now is None else float(now)
    ttl = max(DEFAULT_QUARANTINE_SECONDS, float(ttl_seconds or DEFAULT_QUARANTINE_SECONDS))
    entries = _load_quarantine_entries()
    prev = entries.get(key) or {}
    strikes = int(prev.get("strikes") or 0) + 1
    perm_threshold = max(
        1,
        int(os.getenv("WHIPSAW_PERMANENT_BLACKLIST_STRIKES", str(DEFAULT_PERMANENT_STRIKES)) or DEFAULT_PERMANENT_STRIKES),
    )
    promoted = False
    if strikes >= perm_threshold:
        promoted = add_to_permanent_blacklist(key, reason=f"repeat_whipsaw_strikes_{strikes}")

    record = {
        "symbol": key,
        "base_asset": base,
        "broker": str(broker or "").upper(),
        "side": str(side or "").upper(),
        "reason": reason,
        "wick_ratio": round(float(wick_ratio), 4),
        "flip_rate": round(float(flip_rate), 4),
        "strikes": strikes,
        "quarantined_until": ts + ttl,
        "updated_ts": ts,
        "promoted_to_permanent_blacklist": promoted,
    }
    entries[key] = record
    _save_quarantine_entries(entries)
    return record


def log_whipsaw_block(
    symbol: str | None,
    *,
    broker: str = "",
    side: str = "",
    wick_ratio: float = 0.0,
    flip_rate: float = 0.0,
    reason: str = BLOCKED_WHIPSAW_REASON,
    log: logging.Logger | None = None,
) -> str:
    """Emit standardized audit log line for every whipsaw/stop-hunt block."""
    msg = (
        f"WHIPSAW_BLOCK | Broker={str(broker or 'UNKNOWN').upper()} "
        f"| Symbol={str(symbol or '').upper()} "
        f"| Side={str(side or 'NONE').upper()} "
        f"| WickRatio={float(wick_ratio):.2f} "
        f"| FlipRate={float(flip_rate):.2f} "
        f"| Reason={str(reason or BLOCKED_WHIPSAW_REASON)}"
    )
    (log or logger).warning(msg)
    return msg
