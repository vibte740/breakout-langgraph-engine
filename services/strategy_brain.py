"""CENTRAL STRATEGY BRAIN — the single source of truth for every entry.

================================================================================
                       YOUR BRAIN — SINGLE SOURCE OF TRUTH
================================================================================

From this point forward, **THIS** (``services/strategy_brain.py`` +
``data/brain_policy.json``) is your brain.  Before opening or skipping any
position, every route consults this brain to decide **how, when, on which
broker/symbol/side, and under which strategy mode** to enter.  The user can
update ``data/brain_policy.json`` at any time — the file is hot-reloaded on
every decision tick and steers how positions are opened, without a code edit
or container restart.

The brain combines the useful parts of the existing engines into one balanced,
multi-regime decision layer:

* ``TREND_FOLLOW``    — fresh 15m structure breakouts in the direction of trend
* ``PULLBACK_BOUNCE`` — clean pullbacks into 15m EMA20 / VWAP (within ~0.35%)
* ``RANGE_SCALP``     — selective mean-reversion when momentum is flat/choppy

It intentionally avoids stacking four or five independent hard vetoes: the
brain uses soft guardrails (chase distance, RSI extremes, per-symbol post-SL
cooldown, session weighting) and lets valid setups through.  Downstream
execution safety (isolated margin, exchange SL/TP attachment) remains in the
broker adapters; this module owns the *strategy* decision.

Live decisions are always logged as::

    BRAIN_DECISION | Mode={mode} | Symbol={symbol} | Side={side} |
    Decision={ALLOW/SKIP} | Reason={reason}
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

logger = logging.getLogger(__name__)

UTC = timezone.utc
_BRAIN_LOCK = threading.RLock()

DEFAULT_BRAIN_POLICY: dict[str, Any] = {
    "version": 1,
    "authority": "SINGLE_SOURCE_OF_TRUTH",
    "enabled": True,
    "allowed_sides": ["LONG", "SHORT"],
    "strategy_modes": {
        "trend_follow": True,
        "pullback_bounce": True,
        "range_scalp": True,
    },
    "trend": {
        "min_adx_trend": 20.0,
        "min_adx_pullback": 14.0,
        "pullback_tolerance_pct": 0.35,
        "range_adx_max": 18.0,
        "min_ema_separation_pct": 0.10,
    },
    "guardrails": {
        "max_chase_atr": 0.85,
        "rsi_long_overbought": 74.0,
        "rsi_short_oversold": 26.0,
        "strict_rsi_long": 70.0,
        "strict_rsi_short": 30.0,
        "range_long_rsi_max": 45.0,
        "range_short_rsi_min": 55.0,
        "range_extreme_long_rsi": 35.0,
        "range_extreme_short_rsi": 65.0,
        "post_sl_cooldown_minutes": 15,
        "weak_session_sl_count": 2,
        "weak_session_min_trades": 3,
        "weak_session_sl_rate": 0.60,
        "weak_size_multiplier": 0.50,
        "require_stronger_setup_when_weak": True,
        "counter_trend_filter": True,
    },
    "sizing": {
        "leverage": 5,
        "margin_mode": "isolated",
        "min_margin_usdt": 5.0,
        "max_margin_usdt": 6.0,
        "default_size_multiplier": 1.0,
    },
    "sessions": {
        "definitions": {
            "ASIA": "00:00-08:00",
            "LONDON": "07:00-16:00",
            "NEW_YORK": "12:00-21:00",
            "LATE_NY": "19:00-23:30",
        },
        # Empty by default: history-based weighting reduces size instead of
        # permanently freezing whole hours. Operators may add windows here.
        "hard_blocked_hours_utc": [],
        "weak_hours_utc": [],
        "display_offsets": [0, 3],
    },
    "history": {
        "lookback_hours": 168,
        "max_trades": 500,
        "refresh_seconds": 60,
    },
}

_PULLBACK_MODES = {"PULLBACK_BOUNCE"}
_TREND_MODES = {"TREND_FOLLOW"}
_RANGE_MODES = {"RANGE_SCALP"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _first(*values: Any, default: float = 0.0) -> float:
    for value in values:
        if value is None or value == "":
            continue
        out = _f(value, default=float("nan"))
        if not math.isnan(out):
            return out
    return default


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {str(k): v for k, v in (base or {}).items()}
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)  # type: ignore[arg-type]
        else:
            merged[key] = value
    return merged


def normalize_symbol(symbol: str) -> str:
    return (
        str(symbol or "")
        .strip()
        .upper()
        .replace("/USDT:USDT", "USDT")
        .replace("-USDT-SWAP", "USDT")
        .replace("-USDT", "USDT")
        .replace(":USDT", "")
        .replace("/", "")
        .replace("-", "")
    )


def normalize_side(side: str) -> str:
    token = str(side or "").strip().upper()
    if token in {"BUY", "B", "LONG"}:
        return "LONG"
    if token in {"SELL", "S", "SHORT"}:
        return "SHORT"
    return ""


def _coerce_now(value: Any = None) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)) and value > 0:
        seconds = float(value)
        if seconds > 1e11:  # milliseconds
            seconds /= 1000.0
        dt = datetime.fromtimestamp(seconds, tz=UTC)
    else:
        dt = datetime.now(UTC)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_hhmm(token: str) -> int | None:
    parts = str(token or "").strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60 + minute


def _hour_in_spec(hour: int, spec: str) -> bool:
    raw = str(spec or "").strip()
    if not raw or "-" not in raw:
        return False
    start_raw, end_raw = raw.split("-", 1)
    start, end = _parse_hhmm(start_raw), _parse_hhmm(end_raw)
    if start is None or end is None or start == end:
        return False
    minute = int(hour) * 60
    if start < end:
        return start <= minute < end
    return minute >= start or minute < end


def _matches_any_hour(hour: int, specs: Iterable[str]) -> bool:
    return any(_hour_in_spec(hour, spec) for spec in (specs or []))


# ---------------------------------------------------------------------------
# Policy hot-reload
# ---------------------------------------------------------------------------
def resolve_brain_policy_path() -> Path:
    env = os.getenv("BRAIN_POLICY_PATH", "").strip()
    if env:
        return Path(env)
    for candidate in (Path("/app/data"), Path("data")):
        if candidate.exists() and os.access(candidate, os.W_OK):
            return candidate / "brain_policy.json"
    return Path("data/brain_policy.json")


def _normalize_policy(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = _deep_merge(DEFAULT_BRAIN_POLICY, raw or {})

    def _clamp(value: Any, low: float, high: float, default: float) -> float:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return default
        return max(low, min(high, out))

    merged["enabled"] = bool(merged.get("enabled", True))
    sides = merged.get("allowed_sides") or ["LONG", "SHORT"]
    if isinstance(sides, str):
        sides = [part.strip() for part in sides.split(",") if part.strip()]
    cleaned = []
    for side in sides:
        norm = normalize_side(side)
        if norm and norm not in cleaned:
            cleaned.append(norm)
    merged["allowed_sides"] = cleaned or ["LONG", "SHORT"]

    modes = merged.get("strategy_modes") or {}
    merged["strategy_modes"] = {
        "trend_follow": bool(modes.get("trend_follow", True)),
        "pullback_bounce": bool(modes.get("pullback_bounce", True)),
        "range_scalp": bool(modes.get("range_scalp", True)),
    }

    trend = merged.setdefault("trend", {})
    trend["min_adx_trend"] = _clamp(trend.get("min_adx_trend"), 0.0, 60.0, 20.0)
    trend["min_adx_pullback"] = _clamp(trend.get("min_adx_pullback"), 0.0, 60.0, 14.0)
    trend["pullback_tolerance_pct"] = _clamp(
        trend.get("pullback_tolerance_pct"), 0.05, 3.0, 0.35
    )
    trend["range_adx_max"] = _clamp(trend.get("range_adx_max"), 0.0, 60.0, 18.0)
    trend["min_ema_separation_pct"] = _clamp(
        trend.get("min_ema_separation_pct"), 0.0, 5.0, 0.10
    )

    guards = merged.setdefault("guardrails", {})
    guards["max_chase_atr"] = _clamp(guards.get("max_chase_atr"), 0.05, 5.0, 0.85)
    guards["rsi_long_overbought"] = _clamp(
        guards.get("rsi_long_overbought"), 55.0, 100.0, 74.0
    )
    guards["rsi_short_oversold"] = _clamp(
        guards.get("rsi_short_oversold"), 0.0, 45.0, 26.0
    )
    guards["strict_rsi_long"] = _clamp(guards.get("strict_rsi_long"), 50.0, 100.0, 70.0)
    guards["strict_rsi_short"] = _clamp(guards.get("strict_rsi_short"), 0.0, 50.0, 30.0)
    guards["range_long_rsi_max"] = _clamp(
        guards.get("range_long_rsi_max"), 20.0, 60.0, 45.0
    )
    guards["range_short_rsi_min"] = _clamp(
        guards.get("range_short_rsi_min"), 40.0, 80.0, 55.0
    )
    guards["range_extreme_long_rsi"] = _clamp(
        guards.get("range_extreme_long_rsi"), 10.0, 50.0, 35.0
    )
    guards["range_extreme_short_rsi"] = _clamp(
        guards.get("range_extreme_short_rsi"), 50.0, 90.0, 65.0
    )
    guards["post_sl_cooldown_minutes"] = int(
        _clamp(guards.get("post_sl_cooldown_minutes"), 1.0, 120.0, 15.0)
    )
    guards["weak_session_sl_count"] = int(
        _clamp(guards.get("weak_session_sl_count"), 1.0, 50.0, 2.0)
    )
    guards["weak_session_min_trades"] = int(
        _clamp(guards.get("weak_session_min_trades"), 1.0, 100.0, 3.0)
    )
    guards["weak_session_sl_rate"] = _clamp(
        guards.get("weak_session_sl_rate"), 0.0, 1.0, 0.60
    )
    guards["weak_size_multiplier"] = _clamp(
        guards.get("weak_size_multiplier"), 0.10, 1.0, 0.50
    )
    guards["require_stronger_setup_when_weak"] = bool(
        guards.get("require_stronger_setup_when_weak", True)
    )
    guards["counter_trend_filter"] = bool(guards.get("counter_trend_filter", True))

    sizing = merged.setdefault("sizing", {})
    sizing["leverage"] = int(_clamp(sizing.get("leverage"), 1.0, 5.0, 5.0))
    sizing["margin_mode"] = str(sizing.get("margin_mode") or "isolated").strip().lower()
    if sizing["margin_mode"] not in {"isolated", "cross"}:
        sizing["margin_mode"] = "isolated"
    sizing["min_margin_usdt"] = _clamp(sizing.get("min_margin_usdt"), 1.0, 1000.0, 5.0)
    sizing["max_margin_usdt"] = _clamp(sizing.get("max_margin_usdt"), 1.0, 1000.0, 6.0)
    if sizing["min_margin_usdt"] > sizing["max_margin_usdt"]:
        sizing["min_margin_usdt"] = sizing["max_margin_usdt"]
    sizing["default_size_multiplier"] = _clamp(
        sizing.get("default_size_multiplier"), 0.1, 2.0, 1.0
    )

    sessions = merged.setdefault("sessions", {})
    definitions = sessions.get("definitions") or DEFAULT_BRAIN_POLICY["sessions"]["definitions"]
    sessions["definitions"] = {
        str(key).strip().upper(): str(value)
        for key, value in definitions.items()
        if str(key).strip()
    }

    def _hour_list(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(part).strip() for part in value if str(part).strip()]
        return []

    sessions["hard_blocked_hours_utc"] = _hour_list(sessions.get("hard_blocked_hours_utc"))
    sessions["weak_hours_utc"] = _hour_list(sessions.get("weak_hours_utc"))
    offsets = sessions.get("display_offsets") or [0, 3]
    sessions["display_offsets"] = [int(_f(x, 0)) for x in offsets if -12 <= _f(x, 0) <= 14]

    history = merged.setdefault("history", {})
    history["lookback_hours"] = int(_clamp(history.get("lookback_hours"), 1.0, 8760.0, 168.0))
    history["max_trades"] = int(_clamp(history.get("max_trades"), 10.0, 10000.0, 500.0))
    history["refresh_seconds"] = int(_clamp(history.get("refresh_seconds"), 5.0, 3600.0, 60.0))

    merged["version"] = int(_clamp(merged.get("version"), 1.0, 1_000_000.0, 1.0))
    merged["authority"] = str(merged.get("authority") or "SINGLE_SOURCE_OF_TRUTH")
    return merged


def load_brain_policy(force: bool = False) -> dict[str, Any]:
    """Read the live brain policy, hot-reloading whenever the file changes."""
    return get_strategy_brain().load_policy(force=force)


def save_brain_policy(policy: Mapping[str, Any]) -> Path:
    return get_strategy_brain().save_policy(policy)


# ---------------------------------------------------------------------------
# Decision model
# ---------------------------------------------------------------------------
@dataclass
class BrainDecision:
    allowed: bool
    mode: str
    symbol: str
    side: str
    reason: str
    size_multiplier: float = 1.0
    require_stronger_setup: bool = False
    leverage: int = 5
    margin_mode: str = "isolated"
    margin_usdt: float = 6.0
    session: str = "OFF_PEAK"
    hour_utc: int = 0
    hour_utc3: int = 0
    weak_session: bool = False
    cooldown_remaining_min: int = 0
    policy_version: int = 1
    policy_path: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def decision(self) -> str:
        return "ALLOW" if self.allowed else "SKIP"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TradeRecord:
    symbol: str
    side: str
    net_pnl: float
    exit_reason: str
    time_ms: int
    hour_utc: int
    hour_utc3: int
    session: str = "OFF_PEAK"


# ---------------------------------------------------------------------------
# Trade-history loader / performance aggregation
# ---------------------------------------------------------------------------
def resolve_trade_db_path() -> Path | None:
    env = os.getenv("BRAIN_TRADE_DB_PATH", "").strip()
    if env:
        # Explicit override is authoritative: a missing test/sandbox path must
        # never silently fall through to a production journal.
        candidate = Path(env)
        return candidate if candidate.exists() else None
    candidates = [
        Path("/data/trade.db"),
        Path("/app/trade_db/trade.db"),
        Path("logs/trading.db"),
        Path("../tv-webhook-receiver/logs/trading.db"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    return None


def _session_for_hour(hour: int, definitions: Mapping[str, str]) -> str:
    for name, spec in (definitions or {}).items():
        if _hour_in_spec(hour, spec):
            return str(name)
    return "OFF_PEAK"


def _norm_trade(row: Mapping[str, Any], *, definitions: Mapping[str, str]) -> TradeRecord | None:
    symbol = normalize_symbol(str(row.get("symbol") or ""))
    if not symbol:
        return None
    ts_ms = int(_f(row.get("time_ms") or row.get("timestamp_ms") or 0, 0))
    if ts_ms <= 0:
        seconds = _f(row.get("time") or row.get("timestamp") or 0, 0)
        ts_ms = int(seconds * 1000) if seconds > 0 else int(time.time() * 1000)
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
    hour_utc = dt.hour
    hour_utc3 = (dt + timedelta(hours=3)).hour
    reason = str(row.get("exit_reason") or row.get("reason") or "").strip()
    net = _first(
        row.get("net_realized_pnl"),
        row.get("realized_pnl"),
        row.get("net_pnl"),
        row.get("pnl"),
        default=0.0,
    )
    return TradeRecord(
        symbol=symbol,
        side=normalize_side(str(row.get("side") or "")),
        net_pnl=net,
        exit_reason=reason,
        time_ms=ts_ms,
        hour_utc=hour_utc,
        hour_utc3=hour_utc3,
        session=_session_for_hour(hour_utc, definitions),
    )


def _payload_to_trade(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "symbol": payload.get("symbol"),
        "side": payload.get("side"),
        "net_realized_pnl": payload.get("net_realized_pnl", payload.get("realized_pnl")),
        "exit_reason": payload.get("exit_reason"),
        "time_ms": payload.get("time_ms"),
    }


def _empty_bucket() -> dict[str, float]:
    return {"count": 0.0, "sl": 0.0, "wins": 0.0, "net": 0.0}


# ---------------------------------------------------------------------------
# StrategyBrain
# ---------------------------------------------------------------------------
class StrategyBrain:
    """Central, hot-reloaded entry authority shared by every trading route."""

    def __init__(
        self,
        *,
        policy_path: str | Path | None = None,
        trade_db_path: str | Path | None = None,
    ) -> None:
        self._policy_path_override = Path(policy_path) if policy_path else None
        self._trade_db_path_override = Path(trade_db_path) if trade_db_path else None
        self._policy: dict[str, Any] | None = None
        self._policy_mtime: float = -1.0
        self._history_cache: list[TradeRecord] | None = None
        self._history_cache_ts: float = 0.0
        self._history_cache_key: tuple[str, float, int, int] | None = None
        self._manual_trades: list[TradeRecord] = []
        self._lock = threading.RLock()

    # -- policy -------------------------------------------------------------
    def policy_path(self) -> Path:
        return self._policy_path_override or resolve_brain_policy_path()

    def load_policy(self, force: bool = False) -> dict[str, Any]:
        path = self.policy_path()
        try:
            mtime = path.stat().st_mtime
        except OSError:
            with self._lock:
                if self._policy is None or force:
                    self._policy = _normalize_policy({})
                    self._policy_mtime = time.time()
                return dict(self._policy)
        with self._lock:
            if not force and self._policy is not None and mtime == self._policy_mtime:
                return dict(self._policy)
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self._policy = _normalize_policy(raw if isinstance(raw, Mapping) else {})
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("BRAIN_POLICY_LOAD_FAILED | path=%s error=%s", path, exc)
                self._policy = _normalize_policy({})
            self._policy_mtime = mtime
            return dict(self._policy)

    def reload(self) -> dict[str, Any]:
        return self.load_policy(force=True)

    def save_policy(self, policy: Mapping[str, Any]) -> Path:
        path = self.policy_path()
        try:
            before = dict(self.load_policy(force=True) or {})
        except Exception:
            before = {}
        normalized = _normalize_policy(policy)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{int(time.time() * 1000)}.tmp")
        tmp.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        with self._lock:
            self._policy = dict(normalized)
            try:
                self._policy_mtime = path.stat().st_mtime
            except OSError:
                self._policy_mtime = time.time()
        try:
            from services.system_change_alerts import (
                build_param_diff,
                notify_system_change,
            )

            diff = build_param_diff(before, normalized, max_items=20)
            if diff:
                notify_system_change(
                    event_type="BRAIN_POLICY_UPDATE",
                    trigger_source="Strategy Brain Hot-Reload",
                    old_strategy=str(before.get("authority") or "BRAIN_POLICY"),
                    new_strategy=str(normalized.get("authority") or "BRAIN_POLICY"),
                    status="ACTIVE",
                    impact_summary=(
                        "The central strategy brain now evaluates entries with the "
                        "updated regime/sizing/guardrail policy."
                    ),
                    param_diff=diff,
                    reason="Central brain policy file hot-reloaded (single source of truth).",
                    metadata={"path": str(path)},
                )
        except Exception as exc:  # pragma: no cover - never block a policy write
            logger.debug("brain policy change alert skipped: %s", exc)
        return path

    # -- history ------------------------------------------------------------
    def _trade_db_path(self) -> Path | None:
        return self._trade_db_path_override or resolve_trade_db_path()

    def _read_db_trades(self, policy: Mapping[str, Any]) -> list[TradeRecord]:
        db_path = self._trade_db_path()
        if db_path is None:
            return []
        history = policy.get("history") or {}
        lookback_ms = int(_f(history.get("lookback_hours"), 168.0) * 3600_000)
        max_trades = int(_f(history.get("max_trades"), 500.0))
        try:
            stat = db_path.stat()
        except OSError:
            return []
        key = (str(db_path), float(stat.st_mtime), lookback_ms, max_trades)
        with self._lock:
            if (
                self._history_cache is not None
                and self._history_cache_key == key
                and (time.time() - self._history_cache_ts)
                < float(_f(history.get("refresh_seconds"), 60.0))
            ):
                return list(self._history_cache)
        cutoff = int(time.time() * 1000) - lookback_ms
        trades: list[TradeRecord] = []
        definitions = (policy.get("sessions") or {}).get("definitions") or {}
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
            try:
                rows = conn.execute(
                    "SELECT symbol, time_ms, payload_json FROM closed_trades "
                    "WHERE time_ms >= ? ORDER BY time_ms DESC LIMIT ?",
                    (cutoff, max_trades),
                ).fetchall()
            finally:
                conn.close()
            for raw_symbol, ts, payload_json in rows:
                payload: dict[str, Any] = {}
                if payload_json:
                    try:
                        parsed = json.loads(payload_json)
                        if isinstance(parsed, Mapping):
                            payload = dict(parsed)
                    except Exception:
                        payload = {}
                payload.setdefault("symbol", raw_symbol)
                payload.setdefault("time_ms", ts)
                record = _norm_trade(payload, definitions=definitions)
                if record is not None:
                    trades.append(record)
        except Exception as exc:
            logger.debug("BRAIN_TRADE_DB_READ_FAILED | path=%s error=%s", db_path, exc)
            return []
        with self._lock:
            self._history_cache = list(trades)
            self._history_cache_ts = time.time()
            self._history_cache_key = key
        return trades

    def note_trade(self, trade: Mapping[str, Any]) -> None:
        """Record a trade locally (used by tests and live close hooks)."""
        policy = self.load_policy()
        record = _norm_trade(trade, definitions=(policy.get("sessions") or {}).get("definitions") or {})
        if record is not None:
            with self._lock:
                self._manual_trades.append(record)

    def resolve_trades(
        self,
        trades: Iterable[Mapping[str, Any]] | None = None,
        *,
        policy: Mapping[str, Any] | None = None,
    ) -> list[TradeRecord]:
        policy = policy or self.load_policy()
        definitions = (policy.get("sessions") or {}).get("definitions") or {}
        if trades is not None:
            out: list[TradeRecord] = []
            for row in trades:
                if isinstance(row, TradeRecord):
                    out.append(row)
                else:
                    record = _norm_trade(row, definitions=definitions)
                    if record is not None:
                        out.append(record)
            return out
        with self._lock:
            manual = list(self._manual_trades)
        return manual + self._read_db_trades(policy)

    def performance_summary(
        self,
        *,
        trades: Iterable[Mapping[str, Any]] | None = None,
        policy: Mapping[str, Any] | None = None,
        now: Any = None,
    ) -> dict[str, Any]:
        policy = policy or self.load_policy()
        resolved = self.resolve_trades(trades, policy=policy)
        stats = self._aggregate(resolved, policy)
        current = _coerce_now(now)
        hour3 = (current + timedelta(hours=3)).hour
        definitions = (policy.get("sessions") or {}).get("definitions") or {}
        return {
            "policy_version": int(policy.get("version") or 1),
            "policy_path": str(self.policy_path()),
            "trade_count": len(resolved),
            "hours_utc": stats["hours_utc"],
            "hours_utc3": stats["hours_utc3"],
            "sessions": stats["sessions"],
            "weak_hours_utc": stats["weak_hours_utc"],
            "weak_hours_utc3": stats["weak_hours_utc3"],
            "weak_sessions": stats["weak_sessions"],
            "current_hour_utc": current.hour,
            "current_hour_utc3": hour3,
            "current_session": _session_for_hour(current.hour, definitions),
        }

    def _aggregate(
        self, trades: list[TradeRecord], policy: Mapping[str, Any]
    ) -> dict[str, Any]:
        guards = policy.get("guardrails") or {}
        min_trades = int(_f(guards.get("weak_session_min_trades"), 3.0))
        min_sl = int(_f(guards.get("weak_session_sl_count"), 2.0))
        min_rate = _f(guards.get("weak_session_sl_rate"), 0.60)

        buckets: dict[str, dict[int, dict[str, float]]] = {
            "hours_utc": defaultdict(_empty_bucket),
            "hours_utc3": defaultdict(_empty_bucket),
            "sessions": defaultdict(_empty_bucket),
        }
        for trade in trades:
            is_sl = trade.exit_reason in {"SL", "Liquidation"}
            is_loss = is_sl or trade.net_pnl < 0
            for key, hour in (
                ("hours_utc", trade.hour_utc),
                ("hours_utc3", trade.hour_utc3),
            ):
                bucket = buckets[key][hour]
                bucket["count"] += 1
                bucket["sl"] += 1 if is_sl else 0
                bucket["wins"] += 1 if (not is_loss and trade.net_pnl > 0) else 0
                bucket["net"] += trade.net_pnl
            session_bucket = buckets["sessions"][trade.session]
            session_bucket["count"] += 1
            session_bucket["sl"] += 1 if is_sl else 0
            session_bucket["wins"] += 1 if (not is_loss and trade.net_pnl > 0) else 0
            session_bucket["net"] += trade.net_pnl

        def _weak(bucket: dict[str, float]) -> bool:
            count = int(bucket.get("count") or 0)
            sl = int(bucket.get("sl") or 0)
            return count >= min_trades and sl >= min_sl and (sl / count) >= min_rate

        weak_hours_utc = sorted(int(h) for h, b in buckets["hours_utc"].items() if _weak(b))
        weak_hours_utc3 = sorted(int(h) for h, b in buckets["hours_utc3"].items() if _weak(b))
        weak_sessions = sorted(name for name, b in buckets["sessions"].items() if _weak(b))
        return {
            **{
                key: {
                    (int(k) if key.startswith("hours_") else str(k)): dict(v)
                    for k, v in rows.items()
                }
                for key, rows in buckets.items()
            },
            "weak_hours_utc": weak_hours_utc,
            "weak_hours_utc3": weak_hours_utc3,
            "weak_sessions": weak_sessions,
            "thresholds": {
                "min_trades": min_trades,
                "min_sl": min_sl,
                "min_sl_rate": min_rate,
            },
        }

    def _cooldown_remaining_min(
        self,
        symbol: str,
        trades: list[TradeRecord],
        now: datetime,
        policy: Mapping[str, Any],
    ) -> tuple[int, str]:
        guards = policy.get("guardrails") or {}
        cooldown_min = int(_f(guards.get("post_sl_cooldown_minutes"), 15.0))
        if cooldown_min <= 0:
            return 0, ""
        cutoff = now.timestamp() * 1000 - cooldown_min * 60_000
        for trade in trades:
            if trade.symbol != symbol or trade.time_ms < cutoff:
                continue
            if trade.exit_reason in {"SL", "Liquidation"} or trade.net_pnl < 0:
                remaining = max(
                    0,
                    int(math.ceil((trade.time_ms + cooldown_min * 60_000 - now.timestamp() * 1000) / 60_000)),
                )
                if remaining > 0:
                    return remaining, trade.exit_reason or "negative_pnl"
        return 0, ""

    # -- decision -----------------------------------------------------------
    def evaluate(
        self,
        context: Mapping[str, Any] | Any,
        *,
        now: Any = None,
        policy: Mapping[str, Any] | None = None,
        trades: Iterable[Mapping[str, Any]] | None = None,
        record_log: bool = True,
    ) -> BrainDecision:
        """Return the single ALLOW/SKIP entry decision for one candidate."""
        policy = dict(policy or self.load_policy())
        ctx: dict[str, Any] = dict(context or {}) if isinstance(context, Mapping) else {}
        current = _coerce_now(now or ctx.get("now"))
        definitions = (policy.get("sessions") or {}).get("definitions") or {}
        hour_utc = current.hour
        hour_utc3 = (current + timedelta(hours=3)).hour
        session = _session_for_hour(hour_utc, definitions)
        sizing = policy.get("sizing") or {}
        guards = policy.get("guardrails") or {}
        modes = policy.get("strategy_modes") or {}

        symbol = normalize_symbol(str(ctx.get("symbol") or ""))
        side = normalize_side(str(ctx.get("side") or ""))
        entry = _first(
            ctx.get("entry_price"),
            ctx.get("entry"),
            ctx.get("price"),
            ctx.get("current_price"),
            default=0.0,
        )
        close15 = _first(
            ctx.get("close_15m"),
            ctx.get("closed_candle_close_15m"),
            ctx.get("price_15m"),
            ctx.get("current_price"),
            default=entry,
        )
        ema20 = _first(ctx.get("ema20_15m"), ctx.get("ema_20_15m"), default=0.0)
        ema50 = _first(ctx.get("ema50_15m"), ctx.get("ema_50_15m"), default=0.0)
        vwap = _first(ctx.get("vwap_15m"), ctx.get("vwap"), default=0.0)
        rsi = _first(ctx.get("rsi_15m"), ctx.get("rsi"), default=50.0)
        adx = _first(ctx.get("adx_15m"), ctx.get("adx"), default=0.0)
        atr = _first(ctx.get("atr_15m"), ctx.get("atr"), ctx.get("atr_5m"), default=0.0)
        atr_pct = _first(ctx.get("atr_pct_15m"), ctx.get("atr_pct"), default=0.0)
        if atr <= 0 and atr_pct > 0 and entry > 0:
            atr = entry * atr_pct / 100.0
        if entry <= 0:
            entry = close15
        if close15 <= 0:
            close15 = entry
        trigger = _first(
            ctx.get("trigger_price"),
            ctx.get("breakout_price"),
            ctx.get("breakout_level"),
            default=0.0,
        )
        setup_type = str(ctx.get("setup_type") or ctx.get("strategy") or "").strip().lower()
        bias15 = str(ctx.get("bias_15m") or ctx.get("bias_15m_trend") or "").strip().lower()
        reduce_only = bool(ctx.get("reduce_only") or ctx.get("is_close"))

        has_ema20 = ema20 > 0
        has_ema50 = ema50 > 0
        has_vwap = vwap > 0
        has_structure = has_ema20 or has_vwap
        price_bull = (has_ema20 and close15 >= ema20) or (has_vwap and close15 >= vwap)
        price_bear = (has_ema20 and close15 <= ema20) or (has_vwap and close15 <= vwap)
        if not has_structure:
            price_bull = bias15 == "bullish"
            price_bear = bias15 == "bearish"

        strong_bull = (
            (has_ema20 and close15 > ema20)
            and (not has_vwap or close15 > vwap)
            and (not has_ema50 or ema20 > ema50)
        )
        strong_bear = (
            (has_ema20 and close15 < ema20)
            and (not has_vwap or close15 < vwap)
            and (not has_ema50 or ema20 < ema50)
        )

        distances: list[float] = []
        if has_ema20:
            distances.append(abs(close15 - ema20) / ema20 * 100.0)
        if has_vwap:
            distances.append(abs(close15 - vwap) / vwap * 100.0)
        nearest_pct = min(distances) if distances else float("inf")
        tolerance = _f((policy.get("trend") or {}).get("pullback_tolerance_pct"), 0.35)
        near_pullback = nearest_pct <= tolerance

        min_adx_trend = _f((policy.get("trend") or {}).get("min_adx_trend"), 20.0)
        min_adx_pullback = _f((policy.get("trend") or {}).get("min_adx_pullback"), 14.0)
        min_sep_pct = _f((policy.get("trend") or {}).get("min_ema_separation_pct"), 0.10)
        ema_sep_pct = (
            abs(ema20 - ema50) / max(ema50, 1e-9) * 100.0 if has_ema20 and has_ema50 else 0.0
        )
        strong_trend = adx >= min_adx_trend or ema_sep_pct >= min_sep_pct

        if "range" in setup_type:
            mode = "RANGE_SCALP"
        elif "pullback" in setup_type and (price_bull or price_bear):
            mode = "PULLBACK_BOUNCE"
        elif near_pullback and (price_bull or price_bear) and (
            strong_trend or adx >= min_adx_pullback
        ):
            mode = "PULLBACK_BOUNCE"
        elif strong_trend or "breakout" in setup_type or "trend" in setup_type or bias15 in {
            "bullish",
            "bearish",
        }:
            mode = "TREND_FOLLOW"
        else:
            mode = "RANGE_SCALP"

        # Session / hourly performance weighting (never a blanket freeze).
        resolved_trades = self.resolve_trades(trades, policy=policy)
        stats = self._aggregate(resolved_trades, policy)
        weak_hours_utc = set(stats["weak_hours_utc"])
        weak_hours_utc3 = set(stats["weak_hours_utc3"])
        weak_sessions = set(stats["weak_sessions"])
        configured_weak_hours = {
            int(h) for h in (policy.get("sessions") or {}).get("weak_hours_utc", []) if str(h).isdigit()
        }
        weak_session = (
            hour_utc in weak_hours_utc
            or hour_utc3 in weak_hours_utc3
            or session in weak_sessions
            or hour_utc in configured_weak_hours
        )
        size_multiplier = _f(
            guards.get("weak_size_multiplier"), 0.50
        ) if weak_session else _f(sizing.get("default_size_multiplier"), 1.0)
        require_stronger = bool(
            weak_session and guards.get("require_stronger_setup_when_weak", True)
        )
        cooldown_remaining, cooldown_reason = self._cooldown_remaining_min(
            symbol, resolved_trades, current, policy
        )

        min_margin = _f(sizing.get("min_margin_usdt"), 5.0)
        max_margin = _f(sizing.get("max_margin_usdt"), 6.0)
        margin_usdt = round(max(min_margin, min(max_margin, max_margin * size_multiplier)), 4)

        diagnostics = {
            "close_15m": close15,
            "ema20_15m": ema20,
            "ema50_15m": ema50,
            "vwap_15m": vwap,
            "rsi_15m": rsi,
            "adx_15m": adx,
            "atr": atr,
            "nearest_ema_vwap_pct": nearest_pct if math.isfinite(nearest_pct) else None,
            "strong_trend": strong_trend,
            "weak_session": weak_session,
            "session_stats": {
                "weak_hours_utc": sorted(weak_hours_utc),
                "weak_hours_utc3": sorted(weak_hours_utc3),
                "weak_sessions": sorted(weak_sessions),
                "trade_count": len(resolved_trades),
            },
        }

        decision = BrainDecision(
            allowed=True,
            mode=mode,
            symbol=symbol,
            side=side,
            reason="ok",
            size_multiplier=round(size_multiplier, 4),
            require_stronger_setup=require_stronger,
            leverage=int(sizing.get("leverage") or 5),
            margin_mode=str(sizing.get("margin_mode") or "isolated"),
            margin_usdt=margin_usdt,
            session=session,
            hour_utc=hour_utc,
            hour_utc3=hour_utc3,
            weak_session=weak_session,
            cooldown_remaining_min=cooldown_remaining,
            policy_version=int(policy.get("version") or 1),
            policy_path=str(self.policy_path()),
            diagnostics=diagnostics,
        )

        def finish(allowed: bool, reason: str) -> BrainDecision:
            decision.allowed = allowed
            decision.reason = reason
            if record_log:
                logger.info(
                    "BRAIN_DECISION | Mode=%s | Symbol=%s | Side=%s | Decision=%s | Reason=%s",
                    decision.mode,
                    decision.symbol or "?",
                    decision.side or "?",
                    "ALLOW" if allowed else "SKIP",
                    reason,
                )
                if weak_session or allow_debug:
                    logger.info(
                        "BRAIN_CONTEXT | symbol=%s session=%s hour_utc=%s hour_utc3=%s "
                        "size_mult=%s require_stronger=%s cooldown=%s",
                        decision.symbol or "?",
                        session,
                        hour_utc,
                        hour_utc3,
                        decision.size_multiplier,
                        decision.require_stronger_setup,
                        cooldown_remaining,
                    )
            return decision

        allow_debug = bool(ctx.get("debug_brain"))
        if not policy.get("enabled", True):
            return finish(True, "brain_disabled")
        if not side:
            return finish(False, "invalid_side")
        if side not in set(policy.get("allowed_sides") or ["LONG", "SHORT"]):
            return finish(False, "side_not_allowed")

        hard_blocks = list((policy.get("sessions") or {}).get("hard_blocked_hours_utc") or [])
        if hard_blocks and _matches_any_hour(hour_utc, hard_blocks):
            return finish(False, "blocked_hours_utc")

        if cooldown_remaining > 0 and not reduce_only:
            return finish(
                False,
                f"post_sl_cooldown_symbol_{symbol}_{cooldown_remaining}m ({cooldown_reason})",
            )

        mode_key = {
            "TREND_FOLLOW": "trend_follow",
            "PULLBACK_BOUNCE": "pullback_bounce",
            "RANGE_SCALP": "range_scalp",
        }[mode]
        if not modes.get(mode_key, True):
            return finish(False, f"mode_disabled_{mode_key}")

        # Counter-trend filter: never SHORT an upward 15m push or LONG a
        # downward push in trend/pullback modes.
        if guards.get("counter_trend_filter", True) and mode in (_TREND_MODES | _PULLBACK_MODES):
            if side == "LONG" and (strong_bear or (not price_bull and bias15 == "bearish")):
                return finish(False, "counter_trend_long_into_15m_downtrend")
            if side == "SHORT" and (strong_bull or (not price_bear and bias15 == "bullish")):
                return finish(False, "counter_trend_short_into_15m_uptrend")

        # Range fallback: selective mean reversion instead of total freeze.
        # The mode itself is the selectivity (only flat/choppy structure) and
        # the RSI extremes below remain the hard late-entry guard. We do not
        # stack an extra neutral-RSI veto on top, which historically froze all
        # range flow.

        # Soft guardrails: avoid late / over-extended entries.
        long_rsi_cap = (
            _f(guards.get("strict_rsi_long"), 70.0)
            if require_stronger
            else _f(guards.get("rsi_long_overbought"), 74.0)
        )
        short_rsi_floor = (
            _f(guards.get("strict_rsi_short"), 30.0)
            if require_stronger
            else _f(guards.get("rsi_short_oversold"), 26.0)
        )
        if side == "LONG" and rsi > long_rsi_cap:
            return finish(False, f"rsi_overbought_long_{rsi:.1f}")
        if side == "SHORT" and rsi < short_rsi_floor:
            return finish(False, f"rsi_oversold_short_{rsi:.1f}")

        # Chase guard applies to fresh trend/breakout entries. Pullbacks and
        # range scalps are mean-reversion entries whose "trigger" is a support
        # or resistance reference, so a large distance is not a late chase.
        max_chase = _f(guards.get("max_chase_atr"), 0.85)
        if mode in _TREND_MODES and max_chase > 0 and trigger > 0 and atr > 0 and entry > 0:
            chase = abs(entry - trigger)
            if chase > max_chase * atr:
                return finish(
                    False,
                    f"entry_extended_{chase / atr:.2f}atr_from_trigger (max {max_chase:.2f})",
                )

        reason = f"{mode.lower()}_{side.lower()}_allowed"
        if weak_session:
            reason += "_weak_session_reduced_size"
        if require_stronger:
            reason += "_stronger_setup_required"
        return finish(True, reason)

    def snapshot(self) -> dict[str, Any]:
        policy = self.load_policy()
        summary = self.performance_summary(policy=policy)
        return {
            "authority": policy.get("authority"),
            "version": policy.get("version"),
            "enabled": policy.get("enabled"),
            "policy_path": str(self.policy_path()),
            "allowed_sides": policy.get("allowed_sides"),
            "strategy_modes": policy.get("strategy_modes"),
            "sizing": policy.get("sizing"),
            "performance": summary,
        }


# ---------------------------------------------------------------------------
# Context builders
# ---------------------------------------------------------------------------
def build_context_from_market_data(
    symbol: str,
    side: str,
    market_data: Any,
    *,
    entry_price: float | None = None,
    trigger_price: float | None = None,
    setup_type: str = "",
    broker: str = "",
    now: Any = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate engine ``MarketData`` (15m/5m) into a brain context."""
    md = market_data
    entry = _first(
        entry_price,
        getattr(md, "current_price", 0.0) if md is not None else 0.0,
        default=0.0,
    )
    context: dict[str, Any] = {
        "symbol": symbol,
        "side": side,
        "entry_price": entry,
        "trigger_price": _first(trigger_price, default=0.0),
        "setup_type": setup_type,
        "broker": broker,
        "now": now,
        "bias_15m": getattr(md, "bias_15m_trend", "") if md is not None else "",
        "bias_5m": getattr(md, "bias_5m_trend", "") if md is not None else "",
    }
    if md is not None:
        context.update(
            {
                "close_15m": _first(
                    getattr(md, "closed_candle_close_15m", 0.0),
                    getattr(md, "current_price", 0.0),
                    default=entry,
                ),
                "ema20_15m": _first(getattr(md, "ema_20_15m", 0.0), default=0.0),
                "ema50_15m": _first(getattr(md, "ema_50_15m", 0.0), default=0.0),
                "vwap_15m": _first(getattr(md, "vwap_15m", 0.0), default=0.0),
                "rsi_15m": _first(getattr(md, "rsi_15m", 50.0), default=50.0),
                "adx_15m": _first(getattr(md, "adx_15m", 0.0), default=0.0),
                # Prefer the 15m ATR percentage. A missing 15m ATR% (e.g. a
                # synthetic test payload or a closed-candle warmup) must not
                # silently substitute the tighter 5m ATR and over-filter.
                "atr_pct_15m": _first(getattr(md, "atr_pct_15m", 0.0), default=0.0),
                "atr_15m": (
                    entry * _first(getattr(md, "atr_pct_15m", 0.0), default=0.0) / 100.0
                    if entry > 0
                    else 0.0
                ),
                "volume_ratio_15m": _first(
                    getattr(md, "volume_ratio_15m", 0.0), default=0.0
                ),
                "ema20_5m": _first(getattr(md, "ema_20", 0.0), default=0.0),
                "ema50_5m": _first(getattr(md, "ema_50", 0.0), default=0.0),
                "rsi_5m": _first(getattr(md, "rsi", 50.0), default=50.0),
            }
        )
    if extra:
        context.update(dict(extra))
    return context


def build_context_from_payload(payload: Mapping[str, Any], *, broker: str = "") -> dict[str, Any]:
    """Translate a TradingView/engine webhook payload into a brain context."""
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
    entry = _first(
        payload.get("entry_price"),
        payload.get("entry"),
        payload.get("price"),
        default=0.0,
    )
    return {
        "symbol": payload.get("symbol"),
        "side": payload.get("side") or payload.get("action"),
        "entry_price": entry,
        "trigger_price": _first(
            payload.get("breakout_level"),
            payload.get("trigger_price"),
            payload.get("breakout_price"),
            default=0.0,
        ),
        "setup_type": payload.get("setup_type") or payload.get("strategy") or "",
        "strategy": payload.get("strategy") or "",
        "bias_15m": payload.get("bias_15m"),
        "bias_5m": payload.get("bias_5m"),
        "bias_1h": payload.get("bias_1h"),
        "rsi_15m": payload.get("rsi_15m") or metadata.get("rsi_15m"),
        "adx_15m": payload.get("adx_15m") or metadata.get("adx_15m"),
        "atr_15m": payload.get("atr") or metadata.get("atr"),
        "atr_pct_15m": payload.get("atr_pct_15m"),
        "ema20_15m": payload.get("ema20_15m"),
        "ema50_15m": payload.get("ema50_15m"),
        "vwap_15m": payload.get("vwap_15m"),
        "broker": broker,
        "reduce_only": bool(payload.get("reduce_only")),
        "now": payload.get("timestamp"),
    }


# ---------------------------------------------------------------------------
# Module-level singleton helpers
# ---------------------------------------------------------------------------
_BRAIN: StrategyBrain | None = None


def get_strategy_brain() -> StrategyBrain:
    global _BRAIN
    with _BRAIN_LOCK:
        if _BRAIN is None:
            _BRAIN = StrategyBrain()
        return _BRAIN


def reset_brain_cache() -> None:
    global _BRAIN
    with _BRAIN_LOCK:
        _BRAIN = None


__all__ = [
    "BrainDecision",
    "DEFAULT_BRAIN_POLICY",
    "StrategyBrain",
    "build_context_from_market_data",
    "build_context_from_payload",
    "get_strategy_brain",
    "load_brain_policy",
    "normalize_side",
    "normalize_symbol",
    "reset_brain_cache",
    "resolve_brain_policy_path",
    "resolve_trade_db_path",
    "save_brain_policy",
]
