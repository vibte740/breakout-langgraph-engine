"""Loss-streak triggered DeepSeek strategy evolution and hot strategy switching.

This module is the deterministic/LLM brain behind
``graph.strategy_evolution_subagent``.  It:

* reads recent closed trades from the receiver journal (``trading.db``) and from
  the local SQLite mirror (``strategy_brain.sqlite``),
* removes ghost/incomplete rows (``side`` in ``"", "-", "NONE", "N/A"`` or a
  missing/invalid realised PnL),
* computes the last-5 / last-10 loss-window metrics and the current loss streak,
* enforces a switch cooldown, a daily switch cap and a "new trades required"
  circuit breaker so a static losing window cannot thrash the strategy,
* asks DeepSeek (``deepseek-reasoner`` first, ``deepseek-chat`` second) for a
  complete new strategy, with a deterministic rule-based fallback,
* validates/clamps the generated configuration to the account's hard safety
  envelope (5x isolated, 8-12% ROI SL, 15-30 minute cooldown, max 5-6 USDT
  margin, no ``CAPITAL_PROTECTION_STANDBY``),
* registers the new strategy in ``data/strategy_brain.sqlite`` and atomically
  switches ``strategy_brain_control.active_strategy_id`` to it,
* writes the compatible execution knobs into ``live_strategy_policy.json`` so
  the running engine immediately trades the new profile,
* persists a full audit trail (JSONL + SQLite) for every evaluation/switch.

No open position or protective reduce-only SL/TP order is ever touched here.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

UTC3 = timezone(timedelta(hours=3))

EVENT_NAME = "loss_streak_strategy_evolution"
GENERATED_BY = "loss_streak_strategy_evolution"
VALID_SIDES = ("LONG", "SHORT")
INVALID_SIDE_TOKENS = frozenset({"", "-", "NONE", "N/A", "NAN", "NULL"})
STRATEGY_ID_RE = re.compile(r"^strategy_([a-z])$")
DEFAULT_STRATEGY_LETTER = "c"
MAX_STRATEGY_LETTER = "z"

# Default guardrails.  Values are intentionally conservative: a losing window
# must be re-confirmed by *new* trades before another strategy switch.
DEFAULT_COOLDOWN_SECONDS = 1200.0          # 20 minutes
DEFAULT_MAX_SWITCHES_24H = 4
DEFAULT_MIN_NEW_TRADES_AFTER_SWITCH = 2
DEFAULT_LAST5_MIN_LOSSES = 3
DEFAULT_LAST10_MIN_LOSSES = 6
DEFAULT_MIN_CONSECUTIVE_LOSSES = 3
DEFAULT_MIN_NET_LOSS_USD = 0.0
DEFAULT_LOOKBACK_TRADES = 40
DEFAULT_CIRCUIT_FAILURES = 3
DEFAULT_LLM_TIMEOUT = 45.0
DEFAULT_LLM_MAX_TOKENS = 1400
DEFAULT_LLM_MODEL = "deepseek-reasoner"
DEFAULT_LLM_FALLBACK_MODEL = "deepseek-chat"

_TRADE_HISTORY_TABLE = "loss_switch_trade_history"
_STATE_TABLE = "loss_switch_state"
_AUDIT_TABLE = "loss_switch_audit"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _b(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled", ""}:
        return False
    return default


def _now_utc3(now: float | None = None) -> str:
    dt = datetime.fromtimestamp(now if now is not None else time.time(), tz=timezone.utc)
    return dt.astimezone(UTC3).isoformat(timespec="seconds")


def _iso_to_ts(value: Any) -> float:
    raw = str(value or "").strip()
    if not raw:
        return 0.0
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def _setting(settings: Any, name: str, default: Any) -> Any:
    if settings is None:
        return default
    value = getattr(settings, name, None)
    return default if value is None else value


def _normalize_symbol(raw: Any) -> str:
    symbol = str(raw or "").strip().upper()
    if not symbol:
        return ""
    symbol = symbol.replace("/USDT:USDT", "USDT").replace("-USDT-SWAP", "USDT")
    symbol = symbol.replace("-USDT", "USDT").replace("/", "").replace(":USDT", "")
    return symbol


def _normalize_side(raw: Any) -> str:
    side = str(raw or "").strip().upper()
    if side in {"BUY", "LONG"}:
        return "LONG"
    if side in {"SELL", "SHORT"}:
        return "SHORT"
    return ""


def _normalize_exit_reason(raw: Any) -> str:
    reason = str(raw or "").strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "STOP_LOSS": "SL",
        "STOPLOSS": "SL",
        "TAKE_PROFIT": "TP",
        "TAKEPROFIT": "TP",
        "TP1": "TP",
        "TP2": "TP",
        "TP3": "TP",
        "BREAK_EVEN": "BREAKEVEN",
        "BE": "BREAKEVEN",
        "MANUAL_CLOSE": "MANUAL",
    }
    return aliases.get(reason, reason or "UNKNOWN")


def _first_present(raw: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in raw and raw.get(name) not in (None, ""):
            return raw.get(name)
    return None


def normalize_trade(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a normalised closed-trade row, or ``None`` for ghost/incomplete data."""
    if not isinstance(raw, Mapping):
        return None
    side = _normalize_side(_first_present(raw, ("side", "direction")))
    symbol = _normalize_symbol(_first_present(raw, ("symbol", "ticker", "perp_ticker", "pair")))
    if side not in VALID_SIDES or not symbol:
        return None

    pnl_raw = _first_present(
        raw,
        (
            "net_realized_pnl",
            "net_pnl",
            "realized_pnl",
            "realizedPnl",
            "pnl",
            "profit",
            "net_profit",
        ),
    )
    # An explicit zero is a valid breakeven; a missing/non-numeric PnL is not.
    if pnl_raw in (None, ""):
        return None
    try:
        pnl = float(pnl_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(pnl):
        return None

    roi_raw = _first_present(raw, ("roi_pct", "roi", "pnl_pct", "roi_percent"))
    roi = _f(roi_raw, 0.0) if roi_raw not in (None, "") else 0.0
    entry = _f(_first_present(raw, ("entry_price", "entry", "avg_entry_price")), 0.0)
    exit_price = _f(
        _first_present(raw, ("exit_price", "exit", "close_price", "avg_exit_price")),
        0.0,
    )
    time_ms = _i(
        _first_present(
            raw,
            ("time_ms", "closed_at_ms", "exit_time_ms", "close_time_ms", "timestamp_ms"),
        ),
        0,
    )
    if time_ms <= 0:
        # Some legacy rows store seconds or ISO timestamps.
        raw_time = _first_present(raw, ("time", "closed_at", "timestamp", "exit_time"))
        if isinstance(raw_time, (int, float)):
            candidate = float(raw_time)
            time_ms = int(candidate * 1000) if candidate < 10_000_000_000 else int(candidate)
        elif isinstance(raw_time, str) and raw_time.strip():
            try:
                parsed = datetime.fromisoformat(raw_time.strip().replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                time_ms = int(parsed.timestamp() * 1000)
            except ValueError:
                time_ms = 0

    broker = str(_first_present(raw, ("broker", "exchange", "venue")) or "").strip().lower()
    mode = str(_first_present(raw, ("mode", "account_mode")) or "").strip().lower()
    exit_reason = _normalize_exit_reason(
        _first_present(raw, ("exit_reason", "close_reason", "reason"))
    )
    exit_order_id = str(
        _first_present(raw, ("exit_order_id", "order_id", "exit_id")) or ""
    ).strip()
    entry_order_id = str(
        _first_present(raw, ("entry_order_id", "entry_id")) or ""
    ).strip()
    strategy_id = str(raw.get("strategy_id") or "").strip()

    return {
        "broker": broker,
        "mode": mode,
        "symbol": symbol,
        "side": side,
        "net_pnl": round(pnl, 8),
        "roi_pct": round(roi, 6),
        "entry_price": entry,
        "exit_price": exit_price,
        "time_ms": int(time_ms),
        "exit_reason": exit_reason,
        "exit_order_id": exit_order_id,
        "entry_order_id": entry_order_id,
        "strategy_id": strategy_id,
        "source": str(raw.get("source") or "").strip(),
        "raw": dict(raw),
    }


def trade_dedup_key(trade: Mapping[str, Any]) -> str:
    broker = str(trade.get("broker") or "").lower()
    mode = str(trade.get("mode") or "").lower()
    symbol = _normalize_symbol(trade.get("symbol"))
    exit_order_id = str(trade.get("exit_order_id") or "")
    entry_order_id = str(trade.get("entry_order_id") or "")
    if exit_order_id:
        return f"{broker}|{mode}|{symbol}|exit:{exit_order_id}"
    if entry_order_id:
        return f"{broker}|{mode}|{symbol}|entry:{entry_order_id}"
    time_ms = _i(trade.get("time_ms"), 0)
    if time_ms > 0:
        return (
            f"{broker}|{mode}|{symbol}|{str(trade.get('side') or '')}|"
            f"{time_ms}|{round(_f(trade.get('net_pnl')), 6)}"
        )
    payload = json.dumps(trade.get("raw") or trade, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def dedupe_closed_trades(trades: Iterable[Mapping[str, Any] | None]) -> list[dict[str, Any]]:
    """Normalise, ghost-filter, dedupe and sort newest-first."""
    latest: dict[str, dict[str, Any]] = {}
    for raw in trades:
        item = normalize_trade(raw)
        if item is None:
            continue
        key = trade_dedup_key(item)
        previous = latest.get(key)
        if previous is None or _i(item.get("time_ms")) > _i(previous.get("time_ms")):
            latest[key] = item
    return sorted(
        latest.values(),
        key=lambda t: (_i(t.get("time_ms")), _f(t.get("net_pnl"))),
        reverse=True,
    )


@dataclass(frozen=True)
class LossTriggerConfig:
    """Safe loss-window trigger + switch guardrail configuration."""

    last5_min_losses: int = DEFAULT_LAST5_MIN_LOSSES
    last10_min_losses: int = DEFAULT_LAST10_MIN_LOSSES
    min_consecutive_losses: int = DEFAULT_MIN_CONSECUTIVE_LOSSES
    min_net_loss_usd: float = DEFAULT_MIN_NET_LOSS_USD
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    max_switches_24h: int = DEFAULT_MAX_SWITCHES_24H
    min_new_trades_after_switch: int = DEFAULT_MIN_NEW_TRADES_AFTER_SWITCH
    min_trades_for_trigger: int = 5

    @classmethod
    def from_settings(cls, settings: Any) -> "LossTriggerConfig":
        return cls(
            last5_min_losses=max(
                1, _i(_setting(settings, "loss_streak_last5_losses", DEFAULT_LAST5_MIN_LOSSES))
            ),
            last10_min_losses=max(
                1, _i(_setting(settings, "loss_streak_last10_losses", DEFAULT_LAST10_MIN_LOSSES))
            ),
            min_consecutive_losses=max(
                1,
                _i(
                    _setting(
                        settings,
                        "loss_streak_min_consecutive_losses",
                        DEFAULT_MIN_CONSECUTIVE_LOSSES,
                    )
                ),
            ),
            min_net_loss_usd=max(
                0.0,
                _f(_setting(settings, "loss_streak_min_net_loss_usd", DEFAULT_MIN_NET_LOSS_USD)),
            ),
            cooldown_seconds=max(
                60.0,
                _f(_setting(settings, "loss_streak_cooldown_seconds", DEFAULT_COOLDOWN_SECONDS)),
            ),
            max_switches_24h=max(
                1, _i(_setting(settings, "loss_streak_max_switches_24h", DEFAULT_MAX_SWITCHES_24H))
            ),
            min_new_trades_after_switch=max(
                1,
                _i(
                    _setting(
                        settings,
                        "loss_streak_min_new_trades_after_switch",
                        DEFAULT_MIN_NEW_TRADES_AFTER_SWITCH,
                    )
                ),
            ),
            min_trades_for_trigger=max(
                3, _i(_setting(settings, "loss_streak_min_trades", 5))
            ),
        )


def _window_stats(trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pnls = [_f(t.get("net_pnl")) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    net = sum(pnls)
    count = len(pnls)
    return {
        "trades": count,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / count, 4) if count else 0.0,
        "net_pnl": round(net, 6),
        "gross_win_usdt": round(gross_win, 6),
        "gross_loss_usdt": round(gross_loss, 6),
        "profit_factor": round(gross_win / gross_loss, 4)
        if gross_loss > 0
        else (999.0 if gross_win > 0 else 0.0),
        "avg_win_usdt": round(gross_win / len(wins), 6) if wins else 0.0,
        "avg_loss_usdt": round(gross_loss / len(losses), 6) if losses else 0.0,
        "expectancy_usdt": round(net / count, 6) if count else 0.0,
    }


def _consecutive_losses(trades: Sequence[Mapping[str, Any]]) -> int:
    streak = 0
    for trade in trades:  # already newest-first
        if _f(trade.get("net_pnl")) < 0:
            streak += 1
        else:
            break
    return streak


def compute_loss_window_metrics(trades: Iterable[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Compute the exact last-5 / last-10 loss-window metrics and streak."""
    clean = dedupe_closed_trades(trades)
    last5 = clean[:5]
    last10 = clean[:10]
    stats5 = _window_stats(last5)
    stats10 = _window_stats(last10)
    consecutive = _consecutive_losses(clean)

    by_side: dict[str, dict[str, Any]] = {
        side: {"trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0}
        for side in VALID_SIDES
    }
    by_exit_reason: dict[str, int] = {}
    losing_symbols: list[str] = []
    for trade in last10:
        side = str(trade.get("side") or "")
        bucket = by_side.setdefault(
            side, {"trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0}
        )
        bucket["trades"] += 1
        pnl = _f(trade.get("net_pnl"))
        bucket["net_pnl"] = round(bucket["net_pnl"] + pnl, 6)
        if pnl > 0:
            bucket["wins"] += 1
        elif pnl < 0:
            bucket["losses"] += 1
            losing_symbols.append(str(trade.get("symbol") or ""))
        reason = str(trade.get("exit_reason") or "UNKNOWN")
        by_exit_reason[reason] = by_exit_reason.get(reason, 0) + 1

    return {
        "trades_available": len(clean),
        "last_5": stats5,
        "last_10": stats10,
        # Exact last-5 window fields (required contract).
        "last_5_count": stats5["trades"],
        "last_5_net_pnl": stats5["net_pnl"],
        "last_5_losses": stats5["losses"],
        "last_5_wins": stats5["wins"],
        "last_5_win_rate": stats5["win_rate"],
        # Exact last-10 window fields (required contract).
        "last_10_count": stats10["trades"],
        "last_10_net_pnl": stats10["net_pnl"],
        "last_10_losses": stats10["losses"],
        "last_10_wins": stats10["wins"],
        "last_10_win_rate": stats10["win_rate"],
        "consecutive_losses": consecutive,
        "expectancy_usdt": stats10["expectancy_usdt"],
        "profit_factor": stats10["profit_factor"],
        "avg_win_usdt": stats10["avg_win_usdt"],
        "avg_loss_usdt": stats10["avg_loss_usdt"],
        "by_side": by_side,
        "by_exit_reason": dict(sorted(by_exit_reason.items())),
        "losing_symbols": losing_symbols[:10],
        "latest_trade_ms": _i(clean[0].get("time_ms")) if clean else 0,
    }


def evaluate_loss_trigger(
    metrics: Mapping[str, Any], config: LossTriggerConfig
) -> dict[str, Any]:
    """Return ``{triggered, reasons}`` for the configured loss-window rules."""
    last5 = metrics.get("last_5") or {}
    last10 = metrics.get("last_10") or {}
    reasons: list[str] = []
    threshold = max(0.0, float(config.min_net_loss_usd))

    if _i(last5.get("trades")) >= 5:
        if _i(last5.get("losses")) >= config.last5_min_losses:
            reasons.append(
                f"last_5_losses={_i(last5.get('losses'))}>={config.last5_min_losses}"
            )
        if _f(last5.get("net_pnl")) < -threshold:
            reasons.append(f"last_5_net_pnl={_f(last5.get('net_pnl')):+.4f}<0")

    if _i(last10.get("trades")) >= 10:
        if _i(last10.get("losses")) >= config.last10_min_losses:
            reasons.append(
                f"last_10_losses={_i(last10.get('losses'))}>={config.last10_min_losses}"
            )
        if _f(last10.get("net_pnl")) < -threshold:
            reasons.append(f"last_10_net_pnl={_f(last10.get('net_pnl')):+.4f}<0")

    consecutive = _i(metrics.get("consecutive_losses"))
    if (
        consecutive >= config.min_consecutive_losses
        and _i(metrics.get("trades_available")) >= config.min_trades_for_trigger
    ):
        reasons.append(
            f"consecutive_losses={consecutive}>={config.min_consecutive_losses}"
        )

    if (
        _i(metrics.get("trades_available")) >= config.min_trades_for_trigger
        and _f(metrics.get("expectancy_usdt")) < 0
    ):
        reasons.append(f"negative_expectancy={_f(metrics.get('expectancy_usdt')):+.4f}")

    # De-duplicate while preserving order.
    reasons = list(dict.fromkeys(reasons))
    return {"triggered": bool(reasons), "reasons": reasons}


# ---------------------------------------------------------------------------
# SQLite state / mirror / audit store
# ---------------------------------------------------------------------------
class LossSwitchStore:
    """WAL-safe SQLite persistence for switch guardrails, trades and audits."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS {_STATE_TABLE} (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_switch_ts REAL NOT NULL DEFAULT 0,
                    last_switch_trade_ts_ms INTEGER NOT NULL DEFAULT 0,
                    last_switch_strategy_id TEXT,
                    last_switch_from_strategy_id TEXT,
                    switches_json TEXT NOT NULL DEFAULT '[]',
                    circuit_open_until REAL NOT NULL DEFAULT 0,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    last_trigger_reasons_json TEXT NOT NULL DEFAULT '[]',
                    updated_at_utc3 TEXT
                );

                CREATE TABLE IF NOT EXISTS {_TRADE_HISTORY_TABLE} (
                    dedup_key TEXT PRIMARY KEY,
                    broker TEXT,
                    mode TEXT,
                    symbol TEXT,
                    side TEXT,
                    exit_order_id TEXT,
                    closed_at_ms INTEGER,
                    net_pnl REAL,
                    roi_pct REAL,
                    payload_json TEXT NOT NULL,
                    updated_at_utc3 TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_loss_switch_trade_closed
                    ON {_TRADE_HISTORY_TABLE}(closed_at_ms DESC);

                CREATE TABLE IF NOT EXISTS {_AUDIT_TABLE} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc3 TEXT NOT NULL,
                    event TEXT NOT NULL,
                    from_strategy_id TEXT,
                    to_strategy_id TEXT,
                    trigger_reasons_json TEXT NOT NULL DEFAULT '[]',
                    metrics_json TEXT NOT NULL DEFAULT '{{}}',
                    proposal_json TEXT NOT NULL DEFAULT '{{}}',
                    ai_used INTEGER NOT NULL DEFAULT 0,
                    model_used TEXT,
                    errors_json TEXT NOT NULL DEFAULT '[]'
                );
                INSERT OR IGNORE INTO {_STATE_TABLE} (id, updated_at_utc3)
                VALUES (1, '{_now_utc3()}');
                """
            )

    def load_state(self) -> dict[str, Any]:
        self.init_schema()
        with self._connect() as conn:
            row = conn.execute(f"SELECT * FROM {_STATE_TABLE} WHERE id=1").fetchone()
        if row is None:
            return {
                "last_switch_ts": 0.0,
                "last_switch_trade_ts_ms": 0,
                "last_switch_strategy_id": None,
                "last_switch_from_strategy_id": None,
                "switches": [],
                "circuit_open_until": 0.0,
                "consecutive_failures": 0,
                "last_trigger_reasons": [],
            }
        try:
            switches = json.loads(row["switches_json"] or "[]")
        except (TypeError, ValueError):
            switches = []
        try:
            reasons = json.loads(row["last_trigger_reasons_json"] or "[]")
        except (TypeError, ValueError):
            reasons = []
        return {
            "last_switch_ts": _f(row["last_switch_ts"]),
            "last_switch_trade_ts_ms": _i(row["last_switch_trade_ts_ms"]),
            "last_switch_strategy_id": row["last_switch_strategy_id"],
            "last_switch_from_strategy_id": row["last_switch_from_strategy_id"],
            "switches": [float(x) for x in switches if isinstance(x, (int, float))],
            "circuit_open_until": _f(row["circuit_open_until"]),
            "consecutive_failures": _i(row["consecutive_failures"]),
            "last_trigger_reasons": [str(x) for x in reasons],
        }

    def save_trigger_reasons(self, reasons: Sequence[str]) -> None:
        self.init_schema()
        with self._connect() as conn:
            conn.execute(
                f"UPDATE {_STATE_TABLE} SET last_trigger_reasons_json=?, updated_at_utc3=? WHERE id=1",
                (json.dumps(list(reasons)), _now_utc3()),
            )

    def record_switch(
        self,
        *,
        now: float,
        to_strategy_id: str,
        from_strategy_id: str | None,
        last_trade_ts_ms: int,
        reasons: Sequence[str],
    ) -> None:
        state = self.load_state()
        switches = [ts for ts in state.get("switches") or [] if now - ts < 86400.0]
        switches.append(now)
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE {_STATE_TABLE}
                SET last_switch_ts=?, last_switch_trade_ts_ms=?, last_switch_strategy_id=?,
                    last_switch_from_strategy_id=?, switches_json=?, circuit_open_until=0,
                    consecutive_failures=0, last_trigger_reasons_json=?, updated_at_utc3=?
                WHERE id=1
                """,
                (
                    float(now),
                    int(last_trade_ts_ms),
                    str(to_strategy_id),
                    str(from_strategy_id or ""),
                    json.dumps(switches[-50:]),
                    json.dumps(list(reasons)),
                    _now_utc3(now),
                ),
            )

    def record_failure(
        self,
        *,
        now: float,
        error: str,
        cooldown_seconds: float,
        failure_limit: int = DEFAULT_CIRCUIT_FAILURES,
    ) -> None:
        state = self.load_state()
        failures = _i(state.get("consecutive_failures")) + 1
        open_until = _f(state.get("circuit_open_until"))
        if failures >= max(1, failure_limit):
            open_until = now + max(60.0, float(cooldown_seconds) * 2.0)
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE {_STATE_TABLE}
                SET consecutive_failures=?, circuit_open_until=?, updated_at_utc3=?
                WHERE id=1
                """,
                (failures, open_until, _now_utc3(now)),
            )
        logger.warning(
            "LOSS_SWITCH_FAILURE | failures=%s | circuit_open_until=%s | error=%s",
            failures,
            open_until or "none",
            str(error)[:300],
        )

    def mirror_trades(self, trades: Iterable[Mapping[str, Any]]) -> int:
        self.init_schema()
        written = 0
        now = _now_utc3()
        with self._connect() as conn:
            for trade in trades:
                key = trade_dedup_key(trade)
                payload = trade.get("raw") if isinstance(trade.get("raw"), Mapping) else trade
                try:
                    conn.execute(
                        f"""
                        INSERT INTO {_TRADE_HISTORY_TABLE}
                        (dedup_key, broker, mode, symbol, side, exit_order_id,
                         closed_at_ms, net_pnl, roi_pct, payload_json, updated_at_utc3)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(dedup_key) DO UPDATE SET
                            payload_json=excluded.payload_json,
                            net_pnl=excluded.net_pnl,
                            roi_pct=excluded.roi_pct,
                            updated_at_utc3=excluded.updated_at_utc3
                        """,
                        (
                            key,
                            str(trade.get("broker") or ""),
                            str(trade.get("mode") or ""),
                            str(trade.get("symbol") or ""),
                            str(trade.get("side") or ""),
                            str(trade.get("exit_order_id") or ""),
                            _i(trade.get("time_ms")),
                            _f(trade.get("net_pnl")),
                            _f(trade.get("roi_pct")),
                            json.dumps(payload, default=str),
                            now,
                        ),
                    )
                    written += 1
                except sqlite3.Error as exc:
                    logger.debug("loss-switch trade mirror skipped: %s", exc)
            # Keep the mirror bounded; the receiver DB remains authoritative.
            try:
                conn.execute(
                    f"""
                    DELETE FROM {_TRADE_HISTORY_TABLE}
                    WHERE dedup_key NOT IN (
                        SELECT dedup_key FROM {_TRADE_HISTORY_TABLE}
                        ORDER BY closed_at_ms DESC LIMIT 5000
                    )
                    """
                )
            except sqlite3.Error:
                pass
        return written

    def read_mirrored_trades(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        try:
            with self._connect() as conn:
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if _TRADE_HISTORY_TABLE not in tables:
                    return []
                rows = conn.execute(
                    f"SELECT payload_json FROM {_TRADE_HISTORY_TABLE} "
                    "ORDER BY closed_at_ms DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.debug("loss-switch mirror read skipped: %s", exc)
            return []
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                loaded = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                continue
            if isinstance(loaded, Mapping):
                out.append(dict(loaded))
        return out

    def write_audit(
        self,
        *,
        from_strategy_id: str | None,
        to_strategy_id: str | None,
        trigger_reasons: Sequence[str],
        metrics: Mapping[str, Any],
        proposal: Mapping[str, Any],
        ai_used: bool,
        model_used: str,
        errors: Sequence[str],
        now: float | None = None,
    ) -> None:
        self.init_schema()
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {_AUDIT_TABLE}
                (ts_utc3, event, from_strategy_id, to_strategy_id,
                 trigger_reasons_json, metrics_json, proposal_json,
                 ai_used, model_used, errors_json)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    _now_utc3(now),
                    EVENT_NAME,
                    str(from_strategy_id or ""),
                    str(to_strategy_id or ""),
                    json.dumps(list(trigger_reasons)),
                    json.dumps(dict(metrics), default=str),
                    json.dumps(dict(proposal), default=str),
                    1 if ai_used else 0,
                    str(model_used or ""),
                    json.dumps(list(errors)),
                ),
            )


# ---------------------------------------------------------------------------
# Safe strategy configuration normalisation
# ---------------------------------------------------------------------------
def _default_evolution_config() -> dict[str, Any]:
    return {
        "strategy_id": "",
        "display_name": "",
        "strategy_mode": "ACTIVE_LIVE_AND_DEMO",
        "timeframe": "15m",
        "htf_timeframes": ["1h", "4h"],
        "leverage": 5,
        "margin_mode": "isolated",
        "margin_usdt": 5.0,
        "max_margin_usdt": 5.0,
        "min_atr_pct": 0.0035,
        "max_atr_pct": 0.045,
        "min_volume_ratio": 1.2,
        "min_momentum_score": 0.55,
        "min_adx": 20.0,
        "max_extension_atr": 2.2,
        "max_chase_atr": 0.5,
        "min_rr": 1.0,
        "require_closed_candle": True,
        "sl_atr_multiplier": 1.8,
        "sl_roi_min": 0.088,
        "sl_roi_max": 0.112,
        "min_sl_roi": 0.05,
        "max_sl_roi": 0.088,
        "single_tp_only": False,
        "tp1_roi": 0.08,
        "tp2_roi": 0.12,
        "tp1_close_pct": 0.60,
        "tp2_close_pct": 0.40,
        "be_activation_roi": 0.05,
        "trailing_activation_roi": 0.08,
        "timed_positive_exit_enabled": False,
        "timed_positive_max_minutes": 45.0,
        "timed_positive_max_bars": 3,
        "timed_positive_min_pnl_usdt": 0.05,
        "post_close_symbol_cooldown_minutes": 15,
        "cooldown_minutes": 15,
        "block_short_if_1h_pump_above_pct": 2.5,
        "block_counter_trend_pump_shorts": True,
        "max_concurrent_positions": 3,
        "require_htf_ema_vwap_alignment": False,
        "allowed_sides": ["LONG", "SHORT"],
        "regime_filter": {},
        "entry_rules": [],
        "exit_rules": [],
        "risk_rules": [],
        "rationale": "",
        "diagnosis": "",
        "expected_impact": "",
        "confidence": 0.0,
        "generated_by": GENERATED_BY,
        "sub_agent_bindings": {},
        "sub_agent_overrides": {
            "strategy_agent": {"timeframe": "15m", "require_htf_bias": True},
            "guardian_agent": {"enforce_timers": True},
        },
    }


def _clamp_float(value: Any, default: float, low: float, high: float) -> float:
    number = _f(value, default)
    return round(min(high, max(low, number)), 6)


def _clamp_int(value: Any, default: int, low: int, high: int) -> int:
    return min(high, max(low, _i(value, default)))


def _clean_string_list(value: Any, *, limit: int = 8, width: int = 240) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            out.append(text[:width])
        if len(out) >= limit:
            break
    return out


def _roi_fraction(value: Any, default: float) -> float:
    """Accept ROI fractions (0.075) or percentage points (7.5) and return a fraction."""
    number = _f(value, default)
    if abs(number) > 0.5:
        number = number / 100.0
    return number


def _flatten_strategy_sections(proposal: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten the strict nested DeepSeek schema into the engine's flat config keys.

    The designer returns ``timeframe_rules`` / ``entry_rules`` /
    ``exit_and_risk_rules`` / ``sub_agent_bindings``.  ``StrategyBrainDB`` and
    the execution policy consume flat keys such as ``allowed_sides``,
    ``sl_roi_min`` and ``tp1_roi``, so both representations are preserved:
    nested sections stay in the stored JSON, while the mapped flat keys drive
    the live engine.
    """
    flat = dict(proposal or {})
    nested = flat.get("config")
    if isinstance(nested, Mapping):
        flat = {**flat, **dict(nested)}

    tf = flat.get("timeframe_rules")
    if isinstance(tf, Mapping):
        primary = tf.get("primary_tf") or tf.get("primary_timeframe")
        if primary:
            flat.setdefault("timeframe", primary)
        htf = tf.get("htf_tf") or tf.get("htf_timeframes")
        if htf:
            flat.setdefault(
                "htf_timeframes", [htf] if isinstance(htf, str) else list(htf)
            )
        if tf.get("require_closed_candle") is not None:
            flat.setdefault("require_closed_candle", tf.get("require_closed_candle"))

    entry = flat.get("entry_rules")
    if isinstance(entry, Mapping):
        flat["entry_rules_map"] = dict(entry)
        if entry.get("allowed_sides") is not None:
            flat.setdefault("allowed_sides", entry.get("allowed_sides"))
        for key in (
            "min_adx",
            "min_volume_ratio",
            "min_momentum_score",
            "max_extension_atr",
            "max_chase_atr",
            "min_atr_pct",
            "max_atr_pct",
        ):
            if entry.get(key) is not None:
                flat.setdefault(key, entry.get(key))
        if entry.get("block_counter_trend_pump_shorts") is not None:
            blocked = _b(entry.get("block_counter_trend_pump_shorts"), True)
            flat.setdefault("block_counter_trend_pump_shorts", blocked)
            flat.setdefault("block_short_if_1h_pump_above_pct", 2.0 if blocked else 4.0)
        if entry.get("symbol_cooldown_minutes") is not None:
            flat.setdefault(
                "post_close_symbol_cooldown_minutes",
                entry.get("symbol_cooldown_minutes"),
            )
            flat.setdefault("cooldown_minutes", entry.get("symbol_cooldown_minutes"))

    risk = flat.get("exit_and_risk_rules")
    if isinstance(risk, Mapping):
        flat["exit_and_risk_rules_map"] = dict(risk)
        for key in (
            "leverage",
            "margin_usdt",
            "max_margin_usdt",
            "single_tp_only",
            "max_concurrent_positions",
            "sl_atr_multiplier",
            "tp1_close_pct",
            "tp2_close_pct",
        ):
            if risk.get(key) is not None:
                flat.setdefault(key, risk.get(key))
        sl = risk.get("sl_roi_pct")
        if sl is not None:
            sl_frac = _roi_fraction(sl, 0.088)
            flat.setdefault("sl_roi_min", sl_frac)
            flat.setdefault("sl_roi_max", sl_frac)
            flat.setdefault("min_sl_roi", sl_frac)
            flat.setdefault("max_sl_roi", sl_frac)
        if risk.get("tp1_roi_pct") is not None:
            flat.setdefault("tp1_roi", _roi_fraction(risk.get("tp1_roi_pct"), 0.08))
        if risk.get("tp2_roi_pct") is not None:
            flat.setdefault("tp2_roi", _roi_fraction(risk.get("tp2_roi_pct"), 0.12))

    bindings = flat.get("sub_agent_bindings")
    if isinstance(bindings, Mapping):
        flat["sub_agent_bindings"] = dict(bindings)

    diagnosis = flat.get("diagnosis")
    if diagnosis:
        flat.setdefault("rationale", diagnosis)
        flat.setdefault("diagnosis_summary", diagnosis)
    return flat


def sanitize_strategy_config(
    proposal: Mapping[str, Any],
    *,
    strategy_id: str,
    display_name: str,
    base: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Clamp an LLM/deterministic proposal into the hard execution envelope."""
    cfg = _default_evolution_config()
    if isinstance(base, Mapping):
        for key, value in base.items():
            if key in cfg and value is not None:
                cfg[key] = value

    source = _flatten_strategy_sections(proposal)

    for key in cfg:
        if key in source and source.get(key) is not None:
            cfg[key] = source.get(key)

    cfg["strategy_id"] = str(strategy_id)
    cfg["display_name"] = str(display_name or strategy_id)[:80]
    cfg["generated_by"] = GENERATED_BY
    cfg["generated_at_utc3"] = _now_utc3()

    mode = str(source.get("strategy_mode") or cfg.get("strategy_mode") or "ACTIVE_LIVE_AND_DEMO")
    mode = mode.strip().upper()
    if mode not in {
        "ACTIVE_LIVE_AND_DEMO",
        "TREND_PULLBACK_15M",
        "TREND_FOLLOW",
        "PULLBACK_BOUNCE",
        "RANGE_SCALP",
    }:
        mode = "ACTIVE_LIVE_AND_DEMO"
    cfg["strategy_mode"] = mode

    sides_raw = source.get("allowed_sides", cfg.get("allowed_sides"))
    if isinstance(sides_raw, str):
        sides_raw = [s.strip() for s in sides_raw.split(",")]
    sides: list[str] = []
    for item in sides_raw if isinstance(sides_raw, (list, tuple)) else []:
        side = _normalize_side(item)
        if side and side not in sides:
            sides.append(side)
    cfg["allowed_sides"] = sides or ["LONG", "SHORT"]

    cfg["timeframe"] = "15m"
    htf = [
        str(x).strip().lower()
        for x in (source.get("htf_timeframes") or ["1h", "4h"])
        if str(x).strip().lower() in {"15m", "1h", "4h", "1d"}
    ]
    cfg["htf_timeframes"] = htf[:3] or ["1h", "4h"]
    cfg["leverage"] = _clamp_int(source.get("leverage"), 5, 1, 5)
    cfg["margin_mode"] = "isolated"
    cfg["margin_usdt"] = _clamp_float(source.get("margin_usdt"), 5.0, 3.5, 6.0)
    cfg["max_margin_usdt"] = _clamp_float(
        source.get("max_margin_usdt"), 5.0, 3.5, 6.0
    )
    if cfg["max_margin_usdt"] < cfg["margin_usdt"]:
        cfg["max_margin_usdt"] = cfg["margin_usdt"]

    cfg["min_atr_pct"] = _clamp_float(source.get("min_atr_pct"), 0.0035, 0.001, 0.03)
    cfg["max_atr_pct"] = _clamp_float(source.get("max_atr_pct"), 0.045, 0.01, 0.10)
    if cfg["max_atr_pct"] <= cfg["min_atr_pct"]:
        cfg["max_atr_pct"] = min(0.10, cfg["min_atr_pct"] + 0.01)
    cfg["min_volume_ratio"] = _clamp_float(
        source.get("min_volume_ratio"), 1.2, 0.5, 3.0
    )
    cfg["min_momentum_score"] = _clamp_float(
        source.get("min_momentum_score"), 0.55, 0.0, 1.0
    )
    cfg["min_adx"] = _clamp_float(source.get("min_adx"), 20.0, 0.0, 60.0)
    cfg["max_extension_atr"] = _clamp_float(
        source.get("max_extension_atr"), 2.2, 0.2, 4.0
    )
    cfg["max_chase_atr"] = _clamp_float(source.get("max_chase_atr"), 0.5, 0.1, 1.5)
    cfg["min_rr"] = _clamp_float(source.get("min_rr"), 1.0, 0.7, 3.0)
    cfg["require_closed_candle"] = _b(source.get("require_closed_candle"), True)

    cfg["sl_atr_multiplier"] = _clamp_float(
        source.get("sl_atr_multiplier"), 1.8, 1.0, 3.0
    )
    # Accept the strict schema's single ``sl_roi_pct`` (fraction or percent).
    sl_min = _clamp_float(
        _roi_fraction(source.get("sl_roi_min"), 0.088), 0.088, 0.03, 0.12
    )
    sl_max = _clamp_float(
        _roi_fraction(source.get("sl_roi_max"), 0.112), 0.112, 0.03, 0.12
    )
    if sl_min > sl_max:
        sl_min, sl_max = sl_max, sl_min
    cfg["sl_roi_min"], cfg["sl_roi_max"] = sl_min, sl_max
    cfg["min_sl_roi"] = _clamp_float(
        _roi_fraction(source.get("min_sl_roi"), sl_min), sl_min, 0.03, 0.12
    )
    cfg["max_sl_roi"] = _clamp_float(
        _roi_fraction(source.get("max_sl_roi"), sl_max), sl_max, 0.03, 0.12
    )
    if cfg["min_sl_roi"] > cfg["max_sl_roi"]:
        cfg["min_sl_roi"], cfg["max_sl_roi"] = cfg["max_sl_roi"], cfg["min_sl_roi"]

    cfg["single_tp_only"] = _b(source.get("single_tp_only"), False)
    tp1 = _clamp_float(_roi_fraction(source.get("tp1_roi"), 0.08), 0.08, 0.03, 0.18)
    tp2 = _clamp_float(_roi_fraction(source.get("tp2_roi"), 0.12), 0.12, 0.04, 0.24)
    if cfg["single_tp_only"]:
        tp2 = 0.0
    elif tp2 <= tp1:
        tp2 = min(0.24, tp1 + 0.01)
    cfg["tp1_roi"], cfg["tp2_roi"] = tp1, tp2

    if cfg["single_tp_only"]:
        cfg["tp1_close_pct"], cfg["tp2_close_pct"] = 1.0, 0.0
    else:
        pct1 = _clamp_float(source.get("tp1_close_pct"), 0.60, 0.0, 1.0)
        pct2 = _clamp_float(source.get("tp2_close_pct"), 0.40, 0.0, 1.0)
        total = pct1 + pct2
        if total <= 0:
            pct1, pct2 = 0.60, 0.40
        else:
            pct1, pct2 = round(pct1 / total, 6), round(pct2 / total, 6)
        cfg["tp1_close_pct"], cfg["tp2_close_pct"] = pct1, pct2

    cfg["be_activation_roi"] = _clamp_float(
        source.get("be_activation_roi"), 0.05, 0.01, 0.15
    )
    cfg["trailing_activation_roi"] = _clamp_float(
        source.get("trailing_activation_roi"), 0.08, 0.02, 0.25
    )
    cooldown = _clamp_int(
        source.get(
            "post_close_symbol_cooldown_minutes",
            source.get("symbol_cooldown_minutes", source.get("cooldown_minutes")),
        ),
        15,
        15,
        30,
    )
    cfg["post_close_symbol_cooldown_minutes"] = cooldown
    cfg["cooldown_minutes"] = cooldown
    cfg["block_counter_trend_pump_shorts"] = _b(
        source.get("block_counter_trend_pump_shorts"), True
    )
    cfg["block_short_if_1h_pump_above_pct"] = _clamp_float(
        source.get("block_short_if_1h_pump_above_pct"),
        2.0 if cfg["block_counter_trend_pump_shorts"] else 4.0,
        1.5,
        4.0,
    )
    cfg["max_concurrent_positions"] = _clamp_int(
        source.get("max_concurrent_positions"), 3, 1, 15
    )
    cfg["require_htf_ema_vwap_alignment"] = _b(
        source.get("require_htf_ema_vwap_alignment"), False
    )
    cfg["timed_positive_exit_enabled"] = _b(
        source.get("timed_positive_exit_enabled"), False
    )
    cfg["timed_positive_max_minutes"] = _clamp_float(
        source.get("timed_positive_max_minutes"), 45.0, 20.0, 90.0
    )
    cfg["timed_positive_max_bars"] = _clamp_int(
        source.get("timed_positive_max_bars"), 3, 0, 10
    )
    cfg["timed_positive_min_pnl_usdt"] = _clamp_float(
        source.get("timed_positive_min_pnl_usdt"), 0.05, 0.0, 1.0
    )
    cfg["regime_filter"] = (
        dict(source.get("regime_filter"))
        if isinstance(source.get("regime_filter"), Mapping)
        else {}
    )
    cfg["entry_rules"] = _clean_string_list(source.get("entry_rules"))
    cfg["exit_rules"] = _clean_string_list(source.get("exit_rules"))
    cfg["risk_rules"] = _clean_string_list(source.get("risk_rules"))
    # Preserve the strict nested request for audit/debugging without letting it
    # override the clamped flat execution keys above.
    for section in (
        "timeframe_rules",
        "entry_rules_map",
        "exit_and_risk_rules_map",
    ):
        value = source.get(section)
        cfg[section] = dict(value) if isinstance(value, Mapping) else {}
    cfg["sub_agent_bindings"] = (
        dict(source.get("sub_agent_bindings"))
        if isinstance(source.get("sub_agent_bindings"), Mapping)
        else {}
    )
    if cfg["sub_agent_bindings"]:
        overrides = dict(cfg.get("sub_agent_overrides") or {})
        for agent_name, binding in cfg["sub_agent_bindings"].items():
            if not isinstance(binding, Mapping):
                continue
            if not _b(binding.get("enabled"), True):
                continue
            merged = dict(overrides.get(agent_name) or {})
            merged.update({k: v for k, v in binding.items() if k != "enabled"})
            merged["enabled"] = True
            overrides[str(agent_name)] = merged
        cfg["sub_agent_overrides"] = overrides

    diagnosis = str(
        source.get("diagnosis")
        or source.get("diagnosis_summary")
        or source.get("rationale")
        or ""
    ).strip()[:1200]
    cfg["diagnosis"] = diagnosis
    cfg["rationale"] = (
        str(source.get("rationale") or source.get("diagnosis_summary") or diagnosis).strip()[:1200]
    )
    cfg["expected_impact"] = str(
        source.get("expected_impact") or "Reduce loss-streak bleed with a validated new profile."
    ).strip()[:600]
    cfg["confidence"] = _clamp_float(source.get("confidence"), 0.0, 0.0, 1.0)
    return cfg


def next_strategy_id(existing_ids: Iterable[str], *, start: str = DEFAULT_STRATEGY_LETTER) -> str:
    """Return the next free sequential id: strategy_c, strategy_d, ..."""
    used = set()
    for raw in existing_ids or []:
        match = STRATEGY_ID_RE.fullmatch(str(raw or "").strip().lower())
        if match:
            used.add(match.group(1))
    code = ord(start)
    while chr(code) in used and chr(code) <= MAX_STRATEGY_LETTER:
        code += 1
    if code > ord(MAX_STRATEGY_LETTER):
        suffix = 1
        while f"strategy_z{suffix}" in used:
            suffix += 1
        return f"strategy_z{suffix}"
    return f"strategy_{chr(code)}"


def build_policy_overlay(config: Mapping[str, Any], strategy_id: str) -> dict[str, Any]:
    """Map a generated strategy config onto the hot-reload live policy keys."""
    rationale = str(config.get("rationale") or config.get("expected_impact") or "").strip()
    return {
        "policy_updated": True,
        "strategy_mode": str(config.get("strategy_mode") or "ACTIVE_LIVE_AND_DEMO"),
        "allowed_sides": list(config.get("allowed_sides") or ["LONG", "SHORT"]),
        "block_short_if_1h_pump_above_pct": _f(
            config.get("block_short_if_1h_pump_above_pct"), 2.5
        ),
        "require_htf_ema_vwap_alignment": _b(
            config.get("require_htf_ema_vwap_alignment"), False
        ),
        "sl_atr_multiplier": _f(config.get("sl_atr_multiplier"), 1.8),
        "sl_roi_min": _f(config.get("sl_roi_min"), 0.088),
        "sl_roi_max": _f(config.get("sl_roi_max"), 0.112),
        "single_tp_only": _b(config.get("single_tp_only"), False),
        "tp1_roi": _f(config.get("tp1_roi"), 0.08),
        "tp2_roi": _f(config.get("tp2_roi"), 0.0),
        "tp1_close_pct": _f(config.get("tp1_close_pct"), 0.60),
        "tp2_close_pct": _f(config.get("tp2_close_pct"), 0.40),
        "post_close_symbol_cooldown_minutes": _i(
            config.get("post_close_symbol_cooldown_minutes"), 15
        ),
        "max_margin_usdt": _f(config.get("max_margin_usdt"), 5.0),
        "diagnosis_summary": f"Loss-streak evolution -> {strategy_id}: {rationale}"[:900],
        "expected_impact": str(
            config.get("expected_impact") or "New loss-streak strategy active."
        )[:400],
    }


# ---------------------------------------------------------------------------
# Main switcher
# ---------------------------------------------------------------------------
# --------------------------------------------------------------------------- #
# Deterministic micro-scalp regime / performance router (strategy_a/b/c)
# --------------------------------------------------------------------------- #
MICRO_A, MICRO_B, MICRO_C = "strategy_a", "strategy_b", "strategy_c"
MICRO_SWITCH_COOLDOWN_SECONDS = 600.0

# --- Zero-setup sequential cascade (strategy_a -> strategy_b -> strategy_c -> a) ---
# One "empty cycle" = one router evaluation (~15s at the default cadence).  A
# strategy must stay active for at least ``MICRO_CASCADE_MIN_DWELL_SECONDS``
# and complete ``MICRO_CASCADE_EMPTY_CYCLES`` fully dry cycles before the
# cascade is allowed to rotate it.  This prevents the old 2-cycle (~30s)
# thrash that switched before even one closed 1m/5m candle could be evaluated.
MICRO_CASCADE_EMPTY_CYCLES = 20
MICRO_CASCADE_MIN_DWELL_SECONDS = 600.0
_CASCADE_NEXT: dict[str, tuple[str, str]] = {
    MICRO_A: (MICRO_B, "no_setup_cascade_a_to_b"),
    MICRO_B: (MICRO_C, "no_setup_cascade_b_to_c"),
    MICRO_C: (MICRO_A, "no_setup_cascade_c_to_a"),
}


def _is_sl_exit(trade: Mapping[str, Any]) -> bool:
    return str(trade.get("exit_reason") or "").strip().upper() in {"SL", "STOP_LOSS", "STOP", "SL_HIT"}


def classify_micro_regime(snapshots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-symbol micro snapshots into momentum / wick-range flags (no LLM, no I/O)."""
    n = len(snapshots)
    momentum = wicky = 0
    for sn in snapshots:
        adx, prev = sn.get("adx_1m"), sn.get("adx_1m_prev")
        vr = sn.get("volume_ratio_5s")
        if adx is not None and prev is not None and adx >= 20.0 and adx > prev and (vr or 0.0) >= 2.0:
            momentum += 1
        if (sn.get("sweep_count_1m") or 0) >= 3 and (adx is None or adx < 25.0):
            wicky += 1
    need = max(1, math.ceil(0.25 * n)) if n else 1
    return {
        "symbols": n,
        "momentum_symbols": momentum,
        "wick_symbols": wicky,
        "momentum": bool(n) and momentum >= need,
        "wick": bool(n) and wicky >= need,
    }


def decide_micro_strategy(
    *,
    active_id: str,
    trades: Sequence[Mapping[str, Any]],
    regime: Mapping[str, Any],
    now: float,
    last_switch_ts: float,
    cooldown_seconds: float = MICRO_SWITCH_COOLDOWN_SECONDS,
    empty_scan_cycles: int = 0,
    open_positions: int = 0,
    last_reason: str = "",
    cascade_threshold: int = MICRO_CASCADE_EMPTY_CYCLES,
    min_dwell_seconds: float = MICRO_CASCADE_MIN_DWELL_SECONDS,
    cascade_enabled: bool = False,
) -> dict[str, Any]:
    """Pure decision: returns ``{"target": id, "switch": bool, "reason": str}``.

    ``trades`` are closed micro trades (any strategy), newest first, each with
    ``net_pnl``/``exit_reason``/``closed_ts``. Only trades closed after the last
    switch count, so a protection switch is not re-triggered by its own cause.

    NOTE: the zero-setup A->B->C cascade is DORMANT by default
    (``cascade_enabled=False``) — the engine now runs the Isolated Parallel
    Scalping Graph where every strategy is its own node with zero switching.
    The parameter remains for the explicit legacy test path only.
    """
    since = [t for t in trades if _f(t.get("closed_ts"), 0.0) >= last_switch_ts]
    consec_sl = 0
    for t in since:
        if _is_sl_exit(t):
            consec_sl += 1
        else:
            break
    last5 = since[:5]
    roll5 = sum(_f(t.get("net_pnl")) for t in last5)
    cooled = (now - last_switch_ts) >= cooldown_seconds
    # A cascade switch requires a real dwell window.  ``last_switch_ts <= 0``
    # means we have no prior switch anchor (fresh strategy), which already
    # satisfies the idle requirement.
    dwell_ok = last_switch_ts <= 0.0 or (now - last_switch_ts) >= float(min_dwell_seconds)
    out = {"target": active_id, "switch": False, "reason": "hold",
           "consecutive_sl": consec_sl, "rolling5_net": round(roll5, 6), "cooled": cooled,
           "empty_scan_cycles": int(empty_scan_cycles), "open_positions": int(open_positions),
           "dwell_ok": bool(dwell_ok), "min_dwell_seconds": float(min_dwell_seconds)}

    # 1. Loss-streak protection always wins over the cascade (>= 2 consecutive
    #    SLs or negative rolling-5) -> defensive strategy_c with the 10m
    #    cooldown acting as the loss-protection lock.
    if active_id != MICRO_C and (consec_sl >= 2 or (len(last5) >= 3 and roll5 < 0.0)):
        out.update(target=MICRO_C, switch=True,
                   reason="loss_protection:consecutive_sl" if consec_sl >= 2 else "loss_protection:negative_rolling5")
        return out

    # 2. Zero-setup sequential cascade (DORMANT: parallel-isolated
    #    architecture replaced switching; enabled only for the legacy test
    #    path via cascade_enabled=True).  Both the empty-cycle threshold and
    #    the minimum dwell window must be satisfied.
    loss_lock = (not cooled) and str(last_reason or "").strip().startswith("loss_protection")
    if (
        cascade_enabled
        and dwell_ok
        and int(empty_scan_cycles) >= max(1, int(cascade_threshold))
        and int(open_positions) <= 0
        and not loss_lock
    ):
        if active_id in (MICRO_A, MICRO_B):
            nxt, why = _CASCADE_NEXT[active_id]
            out.update(target=nxt, switch=True, reason=why)
            return out
        if active_id == MICRO_C:
            c_recent = [t for t in since if t.get("strategy_id") == MICRO_C][:3]
            # Wrap C -> A only when C is not actively bleeding (defensive mode
            # keeps C while its own recent trades are net negative).
            if sum(_f(t.get("net_pnl")) for t in c_recent) >= 0.0:
                nxt, why = _CASCADE_NEXT[MICRO_C]
                out.update(target=nxt, switch=True, reason=why)
                return out

    # 3. Legacy cooldown / C-recovery / regime routing (unchanged).
    if active_id == MICRO_C:
        c_recent = [t for t in since if t.get("strategy_id") == MICRO_C][:3]
        if not cooled:
            out["reason"] = "c_cooldown"
            return out
        if sum(_f(t.get("net_pnl")) for t in c_recent) < 0.0:
            out["reason"] = "c_recovering"
            return out
    elif not cooled:
        out["reason"] = "cooldown"
        return out

    if regime.get("momentum") and active_id != MICRO_B:
        out.update(target=MICRO_B, switch=True, reason="regime:momentum_burst")
    elif regime.get("wick") and not regime.get("momentum") and active_id != MICRO_A:
        out.update(target=MICRO_A, switch=True, reason="regime:wick_stop_hunt_range")
    return out


class LossTriggeredStrategySwitcher:
    """Inspect -> trigger -> DeepSeek design -> validate -> persist -> switch."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: Any | None = None,
        market_service: Any | None = None,
        telegram_service: Any | None = None,
        llm: Any | None = None,
        brain_db: Any | None = None,
        state_db_path: str | Path | None = None,
        trade_db_paths: Sequence[str | Path] | None = None,
        config: LossTriggerConfig | None = None,
        enable_llm: bool | None = None,
        clock: Any | None = None,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.market_service = market_service
        self.telegram_service = telegram_service
        self.llm = llm
        self.config = config or LossTriggerConfig.from_settings(settings)
        self.clock = clock or time.time
        self.enable_llm = (
            _b(_setting(settings, "loss_streak_llm_enabled", True), True)
            if enable_llm is None
            else bool(enable_llm)
        )
        self.apply_policy_overlay = _b(
            _setting(settings, "loss_streak_apply_policy_overlay", True), True
        )
        self.include_demo = _b(
            _setting(settings, "loss_streak_include_demo", True), True
        )
        self.lookback_trades = max(
            10, _i(_setting(settings, "loss_streak_lookback_trades", DEFAULT_LOOKBACK_TRADES))
        )
        self.llm_model = str(
            _setting(settings, "loss_streak_deepseek_model", DEFAULT_LLM_MODEL)
            or DEFAULT_LLM_MODEL
        )
        self.llm_fallback_model = str(
            _setting(
                settings,
                "loss_streak_fallback_model",
                DEFAULT_LLM_FALLBACK_MODEL,
            )
            or DEFAULT_LLM_FALLBACK_MODEL
        )
        self.llm_timeout = max(
            5.0,
            _f(_setting(settings, "loss_streak_llm_timeout", DEFAULT_LLM_TIMEOUT), DEFAULT_LLM_TIMEOUT),
        )
        self.llm_max_tokens = max(
            200,
            _i(
                _setting(settings, "loss_streak_llm_max_tokens", DEFAULT_LLM_MAX_TOKENS),
                DEFAULT_LLM_MAX_TOKENS,
            ),
        )
        self.state_db_path = Path(state_db_path) if state_db_path else self._default_state_db_path()
        self.store = LossSwitchStore(self.state_db_path)
        self.brain = brain_db
        if self.brain is None:
            from services.strategy_brain_db import get_strategy_brain_db

            self.brain = get_strategy_brain_db()
        self._trade_db_paths = [
            Path(p) for p in (trade_db_paths or []) if str(p or "").strip()
        ]
        self._run_lock = asyncio.Lock()
        self.last_result: dict[str, Any] = {}
        self.last_metrics: dict[str, Any] = {}
        self.last_run_ts = 0.0
        self.run_count = 0

    def _default_state_db_path(self) -> Path:
        env = str(os.getenv("LOSS_SWITCH_DB_PATH", "") or "").strip()
        if env:
            return Path(env)
        try:
            from services.strategy_brain_db import resolve_strategy_brain_db_path

            return resolve_strategy_brain_db_path()
        except Exception:
            return Path("data/strategy_brain.sqlite")

    # -------------------------- trade history --------------------------
    def _candidate_trade_db_paths(self) -> list[Path]:
        paths: list[Path] = []
        env_paths = str(os.getenv("LOSS_SWITCH_TRADE_DB_PATHS", "") or "").strip()
        if env_paths:
            paths.extend(Path(p.strip()) for p in env_paths.split(",") if p.strip())
        paths.extend(self._trade_db_paths)
        paths.append(self.state_db_path)
        try:
            trade_db = str(_setting(self.settings, "trade_db_path", "") or "").strip()
            if trade_db:
                paths.append(Path(trade_db))
        except Exception:
            pass
        for candidate in (
            Path("/app/logs/trading.db"),
            Path("/root/tv-webhook-receiver/logs/trading.db"),
            Path("logs/trading.db"),
        ):
            paths.append(candidate)
        try:
            checkpoint = str(_setting(self.settings, "checkpoint_db", "") or "").strip()
            if checkpoint:
                paths.append(Path(checkpoint).parent / "trading.db")
        except Exception:
            pass
        unique: list[Path] = []
        seen: set[str] = set()
        for path in paths:
            try:
                key = str(path.expanduser().resolve())
            except OSError:
                key = str(path)
            if key not in seen:
                seen.add(key)
                unique.append(path)
        return unique

    def _read_sqlite_path(self, path: Path, limit: int) -> list[dict[str, Any]]:
        if not path.exists() or not path.is_file():
            return []
        out: list[dict[str, Any]] = []
        try:
            conn = sqlite3.connect(str(path), timeout=3.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=3000;")
            try:
                tables = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "closed_trades" in tables:
                    try:
                        rows = conn.execute(
                            "SELECT payload_json, broker, mode, symbol, time_ms "
                            "FROM closed_trades ORDER BY time_ms DESC LIMIT ?",
                            (max(1, limit * 3),),
                        ).fetchall()
                    except sqlite3.Error:
                        rows = []
                    for row in rows:
                        try:
                            data = json.loads(row["payload_json"] or "{}")
                        except (TypeError, ValueError):
                            data = {}
                        if not isinstance(data, dict):
                            continue
                        data.setdefault("broker", row["broker"])
                        data.setdefault("mode", row["mode"])
                        data.setdefault("symbol", row["symbol"])
                        data.setdefault("time_ms", row["time_ms"])
                        out.append(data)
                if _TRADE_HISTORY_TABLE in tables:
                    try:
                        rows = conn.execute(
                            f"SELECT payload_json FROM {_TRADE_HISTORY_TABLE} "
                            "ORDER BY closed_at_ms DESC LIMIT ?",
                            (max(1, limit * 3),),
                        ).fetchall()
                    except sqlite3.Error:
                        rows = []
                    for row in rows:
                        try:
                            data = json.loads(row["payload_json"] or "{}")
                        except (TypeError, ValueError):
                            continue
                        if isinstance(data, dict):
                            out.append(data)
                if "trade_journal" in tables:
                    try:
                        rows = conn.execute(
                            "SELECT * FROM trade_journal ORDER BY rowid DESC LIMIT ?",
                            (max(1, limit * 3),),
                        ).fetchall()
                    except sqlite3.Error:
                        rows = []
                    for row in rows:
                        out.append(dict(row))
            finally:
                conn.close()
        except sqlite3.Error as exc:
            logger.debug("loss-switch SQLite read skipped (%s): %s", path, exc)
        except OSError as exc:
            logger.debug("loss-switch SQLite open skipped (%s): %s", path, exc)
        return out

    async def read_closed_trades(self) -> list[dict[str, Any]]:
        """Read receiver live/demo closed trades + SQLite journals, then dedupe."""
        collected: list[dict[str, Any]] = []
        mode = "all" if self.include_demo else "live"
        if self.gateway is not None:
            try:
                try:
                    rows = await self.gateway.list_closed_trades(
                        self.lookback_trades, mode=mode
                    )
                except TypeError:
                    rows = await self.gateway.list_closed_trades(self.lookback_trades)
                if isinstance(rows, list):
                    collected.extend(r for r in rows if isinstance(r, Mapping))
            except Exception as exc:
                logger.warning("LOSS_SWITCH_TRADES_GATEWAY_FAILED | %s", exc)
        for path in self._candidate_trade_db_paths():
            collected.extend(self._read_sqlite_path(path, self.lookback_trades))
        trades = dedupe_closed_trades(collected)
        if not self.include_demo:
            trades = [t for t in trades if str(t.get("mode") or "").lower() != "demo"]
        else:
            trades = [
                t
                for t in trades
                if str(t.get("mode") or "").lower() in {"live", "demo", ""}
            ]
        trades = trades[: self.lookback_trades]
        if trades:
            try:
                self.store.mirror_trades(trades)
            except Exception as exc:
                logger.debug("loss-switch mirror skipped: %s", exc)
        return trades

    # -------------------------- regime context --------------------------
    async def collect_market_regime(self) -> dict[str, Any]:
        regime: dict[str, Any] = {
            "captured_at_utc3": _now_utc3(self.clock()),
            "open_positions": {},
            "symbols": {},
        }
        if self.gateway is not None:
            try:
                positions = await self.gateway.list_live_positions()
            except Exception as exc:
                positions = []
                regime["positions_error"] = str(exc)[:240]
            summary: dict[str, Any] = {
                "count": len(positions or []),
                "by_broker": {},
                "by_side": {},
                "unrealized_pnl": 0.0,
            }
            for pos in positions or []:
                if not isinstance(pos, Mapping):
                    continue
                broker = str(pos.get("broker") or pos.get("exchange") or "").lower()
                side = _normalize_side(pos.get("side"))
                if broker:
                    summary["by_broker"][broker] = summary["by_broker"].get(broker, 0) + 1
                if side:
                    summary["by_side"][side] = summary["by_side"].get(side, 0) + 1
                summary["unrealized_pnl"] = round(
                    summary["unrealized_pnl"] + _f(pos.get("unrealized_pnl")), 6
                )
            regime["open_positions"] = summary

        if self.market_service is not None:
            for symbol in ("BTC/USDT:USDT", "ETH/USDT:USDT"):
                try:
                    raw15, raw1h = await asyncio.wait_for(
                        asyncio.gather(
                            self.market_service.fetch_ohlcv(symbol, "15m", limit=100),
                            self.market_service.fetch_ohlcv(symbol, "1h", limit=100),
                        ),
                        timeout=8.0,
                    )
                except Exception as exc:
                    regime["symbols"][symbol] = {"error": str(exc)[:200]}
                    continue
                item: dict[str, Any] = {}
                try:
                    from services.live_position_guardian import build_timeframe_snapshot

                    snap15 = build_timeframe_snapshot(raw15, "15m")
                    snap1h = build_timeframe_snapshot(raw1h, "1h")
                    if snap15 is not None:
                        item.update(
                            close_15m=snap15.close,
                            ema_20_15m=snap15.ema20,
                            ema_50_15m=snap15.ema50,
                            atr_pct_15m=snap15.atr_pct,
                            rsi_15m=snap15.rsi,
                            adx_15m=snap15.adx,
                        )
                    if snap1h is not None:
                        item.update(
                            close_1h=snap1h.close,
                            ema_20_1h=snap1h.ema20,
                            ema_50_1h=snap1h.ema50,
                        )
                except Exception as exc:
                    item["snapshot_error"] = str(exc)[:200]
                try:
                    if raw1h and len(raw1h) >= 3:
                        c0 = _f(raw1h[-2][4])
                        c1 = _f(raw1h[-3][4])
                        if c1 > 0:
                            item["change_1h_pct"] = round((c0 / c1 - 1.0) * 100.0, 4)
                except (IndexError, TypeError, ValueError):
                    pass
                close = _f(item.get("close_15m"))
                ema20 = _f(item.get("ema_20_15m"))
                ema50 = _f(item.get("ema_50_15m"))
                if close > 0 and ema20 > 0 and ema50 > 0:
                    if close > ema20 > ema50:
                        item["regime"] = "TRENDING_UP"
                    elif close < ema20 < ema50:
                        item["regime"] = "TRENDING_DOWN"
                    else:
                        item["regime"] = "RANGE"
                else:
                    item["regime"] = "UNKNOWN"
                regime["symbols"][symbol] = item
        return regime

    # -------------------------- trigger guardrails --------------------------
    def evaluate_guardrails(
        self,
        state: Mapping[str, Any],
        metrics: Mapping[str, Any],
        trades: Sequence[Mapping[str, Any]],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        now = self.clock() if now is None else float(now)
        last_switch = _f(state.get("last_switch_ts"))
        if last_switch > 0 and (now - last_switch) < self.config.cooldown_seconds:
            remaining = max(0.0, self.config.cooldown_seconds - (now - last_switch))
            return {
                "allowed": False,
                "reason": f"switch_cooldown_active remaining={remaining:.0f}s",
                "remaining_seconds": remaining,
            }
        circuit_until = _f(state.get("circuit_open_until"))
        if circuit_until > now:
            return {
                "allowed": False,
                "reason": f"circuit_breaker_open until={_now_utc3(circuit_until)}",
                "remaining_seconds": max(0.0, circuit_until - now),
            }
        switches = [
            float(ts) for ts in (state.get("switches") or []) if isinstance(ts, (int, float))
        ]
        recent = [ts for ts in switches if now - ts < 86400.0]
        if len(recent) >= self.config.max_switches_24h:
            return {
                "allowed": False,
                "reason": f"max_switches_24h={len(recent)}>={self.config.max_switches_24h}",
            }
        last_trade_ts = _i(state.get("last_switch_trade_ts_ms"))
        if last_trade_ts > 0:
            new_trades = [
                t for t in trades if _i(t.get("time_ms")) > last_trade_ts
            ]
            if len(new_trades) < self.config.min_new_trades_after_switch:
                return {
                    "allowed": False,
                    "reason": (
                        "awaiting_new_trades_after_switch "
                        f"({len(new_trades)}/{self.config.min_new_trades_after_switch})"
                    ),
                    "new_trades": len(new_trades),
                }
        return {"allowed": True, "reason": "ok", "new_trades": None}

    # -------------------------- LLM design --------------------------
    def _deepseek_key(self) -> str:
        return str(_setting(self.settings, "deepseek_api_key", "") or "").strip()

    async def _invoke_llm(self, model: str, prompt: str) -> dict[str, Any]:
        from services.llm_service import (
            build_chat_model,
            extract_json_object,
            extract_response_text,
            format_llm_error,
        )

        if self.llm is not None:
            response = await asyncio.wait_for(
                self.llm.ainvoke(prompt), timeout=self.llm_timeout
            )
            text = extract_response_text(response)
            parsed = extract_json_object(text)
            if not parsed:
                raise ValueError("LLM returned no JSON object")
            return parsed

        key = self._deepseek_key()
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is not configured")
        llm = build_chat_model(
            api_key=key,
            api_base=str(
                _setting(self.settings, "deepseek_api_base", "https://api.deepseek.com")
                or "https://api.deepseek.com"
            ),
            tier="core",
            model=model,
            max_tokens=self.llm_max_tokens,
            timeout=self.llm_timeout,
        )
        try:
            response = await asyncio.wait_for(
                llm.ainvoke(prompt), timeout=self.llm_timeout + 2.0
            )
        except Exception as exc:
            raise RuntimeError(format_llm_error(exc)) from exc
        text = extract_response_text(response)
        parsed = extract_json_object(text)
        if not parsed:
            raise ValueError("DeepSeek returned no JSON object")
        return parsed

    def build_prompt(
        self,
        *,
        metrics: Mapping[str, Any],
        trades: Sequence[Mapping[str, Any]],
        regime: Mapping[str, Any],
        current_strategy: Mapping[str, Any],
        trigger_reasons: Sequence[str],
        next_id: str,
    ) -> str:
        def _trade_view(trade: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "symbol": trade.get("symbol"),
                "side": trade.get("side"),
                "broker": trade.get("broker"),
                "mode": trade.get("mode"),
                "net_pnl_usdt": trade.get("net_pnl"),
                "roi_pct": trade.get("roi_pct"),
                "entry_price": trade.get("entry_price"),
                "exit_price": trade.get("exit_price"),
                "exit_reason": trade.get("exit_reason"),
                "closed_at_ms": trade.get("time_ms"),
                "strategy_id": trade.get("strategy_id"),
            }

        last5 = [_trade_view(t) for t in trades[:5]]
        last10 = [_trade_view(t) for t in trades[:10]]
        current_cfg = dict(current_strategy.get("config") or {})
        schema = {
            "strategy_id": next_id,
            "display_name": "Strategy C - Adaptive Loss-Recovery Regime",
            "diagnosis": "Concise diagnosis of why the last 5/10 trades lost money",
            "timeframe_rules": {
                "primary_tf": "15m",
                "htf_tf": "1h",
                "require_closed_candle": True,
            },
            "entry_rules": {
                "allowed_sides": ["LONG", "SHORT"],
                "min_adx": 20.0,
                "max_extension_atr": 0.5,
                "block_counter_trend_pump_shorts": True,
                "symbol_cooldown_minutes": 30,
            },
            "exit_and_risk_rules": {
                "leverage": 5,
                "margin_usdt": 5.5,
                "max_margin_usdt": 6.0,
                "sl_roi_pct": 0.075,
                "tp1_roi_pct": 0.11,
                "tp2_roi_pct": 0.16,
                "single_tp_only": False,
                "max_concurrent_positions": 3,
            },
            "sub_agent_bindings": {
                "market_agent": {"enabled": True},
                "strategy_agent": {"enabled": True},
                "backtest_rag_agent": {"enabled": True},
                "risk_auditor": {"enabled": True},
                "guardian_agent": {"enabled": True},
            },
        }
        return f"""You are the autonomous Loss-Streak Strategy Evolution Sub-Agent for a LIVE
multi-broker (BINANCE / BYBIT / OKX) 5x ISOLATED USDT perpetual trading engine.

A losing window has been detected. Design a *new complete strategy profile* that
has a credible edge on the recent market regime and fixes the observed failure
patterns. Do not merely tweak one number. Do not return prose.

RECENT LOSS WINDOW METRICS (last 5 and last 10 closed trades):
{json.dumps(dict(metrics), indent=2, default=str)[:6000]}

LAST 5 CLOSED TRADES (newest first):
{json.dumps(last5, indent=2, default=str)[:5000]}

LAST 10 CLOSED TRADES (newest first):
{json.dumps(last10, indent=2, default=str)[:7000]}

CURRENT ACTIVE STRATEGY THAT FAILED:
{json.dumps({"strategy_id": current_strategy.get("strategy_id"), "config": current_cfg}, indent=2, default=str)[:6000]}

MARKET REGIME / OPEN POSITION CONTEXT:
{json.dumps(dict(regime), indent=2, default=str)[:5000]}

TRIGGER REASONS:
{json.dumps(list(trigger_reasons))}

HARD SAFETY ENVELOPE (must obey; the engine re-clamps every value):
- leverage <= 5, isolated margin, margin_usdt and max_margin_usdt between 3.5 and 6.0
- sl_roi_pct between 0.03 and 0.12 (3%-12% ROI at 5x)
- tp1_roi_pct between 0.03 and 0.18; tp2_roi_pct >= tp1_roi_pct + 0.01 unless single_tp_only=true
- symbol_cooldown_minutes between 15 and 30
- allowed_sides must be a non-empty subset of ["LONG","SHORT"]
- max_concurrent_positions between 1 and 15
- NEVER return CAPITAL_PROTECTION_STANDBY or pause live trading
- strategy_id must be "{next_id}"

Return ONE JSON object only, exactly matching this schema (no markdown, no extra keys,
ROI fields are fractions of margin such as 0.075 for 7.5%):
{json.dumps(schema, indent=2)}"""
    def build_fallback_proposal(
        self,
        *,
        metrics: Mapping[str, Any],
        trades: Sequence[Mapping[str, Any]],
        regime: Mapping[str, Any],
        current_strategy: Mapping[str, Any],
        trigger_reasons: Sequence[str],
        next_id: str,
    ) -> dict[str, Any]:
        """Deterministic rule-based strategy mutator used when DeepSeek is unavailable."""
        current_cfg = dict(current_strategy.get("config") or {})
        base = sanitize_strategy_config(
            current_cfg,
            strategy_id=next_id,
            display_name=f"Loss-Streak Evolution {next_id}",
            base=current_cfg,
        )
        proposal: dict[str, Any] = dict(base)
        rationale: list[str] = []
        last10 = metrics.get("last_10") or {}
        by_side = metrics.get("by_side") or {}
        exit_reasons = metrics.get("by_exit_reason") or {}
        short_losses = _i((by_side.get("SHORT") or {}).get("losses"))
        long_losses = _i((by_side.get("LONG") or {}).get("losses"))

        if short_losses >= 3 and short_losses >= long_losses * 2:
            proposal["allowed_sides"] = ["LONG"]
            rationale.append(
                f"SHORT produced {short_losses}/{(short_losses + long_losses) or 1} recent losses; "
                "disable the losing side until the next strategy review"
            )
        elif long_losses >= 3 and long_losses >= short_losses * 2:
            proposal["allowed_sides"] = ["SHORT"]
            rationale.append(
                f"LONG produced {long_losses}/{(short_losses + long_losses) or 1} recent losses; "
                "disable the losing side until the next strategy review"
            )

        avg_loss = _f(metrics.get("avg_loss_usdt"))
        avg_win = _f(metrics.get("avg_win_usdt"))
        if avg_loss > 0 and avg_loss >= avg_win * 1.15:
            proposal["sl_roi_max"] = 0.12
            proposal["sl_roi_min"] = min(0.12, max(0.088, _f(proposal.get("sl_roi_min"), 0.088) + 0.004))
            proposal["min_rr"] = min(3.0, max(1.15, _f(proposal.get("min_rr"), 1.0) + 0.2))
            proposal["max_margin_usdt"] = 5.0
            rationale.append(
                "avg loss exceeds avg win; widen the stop to 8.8%-12% ROI and raise minimum R:R"
            )

        if _i(exit_reasons.get("SL")) >= 3:
            proposal["sl_roi_max"] = 0.12
            proposal["min_rr"] = min(3.0, max(1.2, _f(proposal.get("min_rr"), 1.0) + 0.15))
            proposal["require_htf_ema_vwap_alignment"] = True
            rationale.append("SL-heavy losses; require HTF EMA/VWAP alignment and wider ATR stop")

        manual_exits = _i(exit_reasons.get("MANUAL")) + _i(exit_reasons.get("BREAKEVEN"))
        if manual_exits >= 2:
            proposal["timed_positive_exit_enabled"] = True
            proposal["timed_positive_max_minutes"] = 35.0
            proposal["timed_positive_max_bars"] = 3
            rationale.append(
                "manual/breakeven exits indicate give-back; enable the timed positive-PnL exit guard"
            )

        if _i(metrics.get("consecutive_losses")) >= self.config.min_consecutive_losses:
            proposal["post_close_symbol_cooldown_minutes"] = 30
            proposal["max_chase_atr"] = 0.35
            proposal["min_volume_ratio"] = min(
                3.0, max(1.3, _f(proposal.get("min_volume_ratio"), 1.2) + 0.2)
            )
            proposal["min_momentum_score"] = min(
                1.0, max(0.6, _f(proposal.get("min_momentum_score"), 0.55) + 0.05)
            )
            proposal["max_margin_usdt"] = 5.0
            rationale.append(
                "consecutive-loss circuit: 30m symbol cooldown, stricter chase/volume/momentum gates, $5 margin"
            )

        if _f(last10.get("net_pnl")) < 0:
            proposal["min_rr"] = min(3.0, max(1.0, _f(proposal.get("min_rr"), 1.0)))
            proposal["require_htf_ema_vwap_alignment"] = True
            rationale.append("negative last-10 net PnL; demand stronger HTF structure")

        btc = ((regime.get("symbols") or {}).get("BTC/USDT:USDT") or {})
        btc_regime = str(btc.get("regime") or "UNKNOWN")
        if btc_regime == "TRENDING_UP":
            proposal["block_short_if_1h_pump_above_pct"] = 2.0
            rationale.append("BTC 15m/1h regime is trending up; protect against counter-trend shorts")
        elif btc_regime == "TRENDING_DOWN":
            proposal["block_short_if_1h_pump_above_pct"] = 3.0
            rationale.append("BTC 15m/1h regime is trending down; allow structural short continuation")

        # Preserve the exact trigger reason list in the audit metadata.
        proposal["strategy_id"] = next_id
        proposal["display_name"] = f"Loss-Streak Evolution {next_id}"
        proposal["rationale"] = "; ".join(dict.fromkeys(rationale)) or (
            "Loss window confirmed; tighten entry quality and risk sizing."
        )
        proposal["expected_impact"] = (
            "Reduce loss-streak bleed while keeping the account live with a validated profile."
        )
        proposal["confidence"] = 0.55
        proposal["trigger_reasons"] = list(trigger_reasons)
        return proposal

    def validate_proposal(
        self,
        parsed: Mapping[str, Any],
        *,
        current_strategy: Mapping[str, Any],
        next_id: str,
        trigger_reasons: Sequence[str],
    ) -> dict[str, Any]:
        existing_ids = set(
            (self.brain.get_brain_snapshot().get("strategies") or {}).keys()
        )
        proposed_id = str(parsed.get("strategy_id") or "").strip().lower()
        if STRATEGY_ID_RE.fullmatch(proposed_id) and proposed_id not in existing_ids:
            strategy_id = proposed_id
        else:
            strategy_id = next_id if next_id not in existing_ids else next_strategy_id(existing_ids)
        display_name = str(parsed.get("display_name") or f"Loss-Streak Evolution {strategy_id}")[:80]
        config = sanitize_strategy_config(
            parsed,
            strategy_id=strategy_id,
            display_name=display_name,
            base=current_strategy.get("config") or {},
        )
        config["trigger_reasons"] = list(trigger_reasons)
        diagnosis = str(
            parsed.get("diagnosis")
            or parsed.get("diagnosis_summary")
            or config.get("diagnosis")
            or ""
        ).strip()[:1200]
        if diagnosis:
            config["diagnosis"] = diagnosis
        config["rationale"] = str(
            parsed.get("rationale")
            or diagnosis
            or config.get("rationale")
            or "Loss-streak strategy evolution."
        )[:1200]
        config["expected_impact"] = str(
            parsed.get("expected_impact") or config.get("expected_impact") or ""
        )[:600]
        return config

    async def design_strategy(
        self,
        *,
        metrics: Mapping[str, Any],
        trades: Sequence[Mapping[str, Any]],
        regime: Mapping[str, Any],
        current_strategy: Mapping[str, Any],
        trigger_reasons: Sequence[str],
    ) -> dict[str, Any]:
        existing_ids = set(
            (self.brain.get_brain_snapshot().get("strategies") or {}).keys()
        )
        next_id = next_strategy_id(existing_ids)
        fallback_proposal = self.build_fallback_proposal(
            metrics=metrics,
            trades=trades,
            regime=regime,
            current_strategy=current_strategy,
            trigger_reasons=trigger_reasons,
            next_id=next_id,
        )
        errors: list[str] = []

        if not self.enable_llm:
            return {
                "proposal": fallback_proposal,
                "config": self.validate_proposal(
                    fallback_proposal,
                    current_strategy=current_strategy,
                    next_id=next_id,
                    trigger_reasons=trigger_reasons,
                ),
                "ai_used": False,
                "model_used": "deterministic_fallback",
                "errors": errors,
            }

        prompt = self.build_prompt(
            metrics=metrics,
            trades=trades,
            regime=regime,
            current_strategy=current_strategy,
            trigger_reasons=trigger_reasons,
            next_id=next_id,
        )
        for model in dict.fromkeys(
            [self.llm_model, self.llm_fallback_model, "deepseek-chat"]
        ):
            try:
                parsed = await self._invoke_llm(model, prompt)
                config = self.validate_proposal(
                    parsed,
                    current_strategy=current_strategy,
                    next_id=next_id,
                    trigger_reasons=trigger_reasons,
                )
                return {
                    "proposal": parsed,
                    "config": config,
                    "ai_used": True,
                    "model_used": model,
                    "errors": errors,
                }
            except Exception as exc:
                errors.append(f"{model}: {str(exc)[:400]}")
                logger.warning(
                    "LOSS_SWITCH_LLM_FALLBACK | model=%s | error=%s", model, exc
                )

        return {
            "proposal": fallback_proposal,
            "config": self.validate_proposal(
                fallback_proposal,
                current_strategy=current_strategy,
                next_id=next_id,
                trigger_reasons=trigger_reasons,
            ),
            "ai_used": False,
            "model_used": "deterministic_fallback",
            "errors": errors,
        }

    # -------------------------- apply / audit --------------------------
    def _apply_policy_overlay(self, config: Mapping[str, Any], strategy_id: str) -> Path | None:
        from services.strategy_policy import load_policy, save_policy

        current = load_policy(force=True)
        overlay = build_policy_overlay(config, strategy_id)
        merged = {**current, **overlay, "policy_updated": True}
        return save_policy(merged, notify_change=False)

    def _append_history(
        self,
        *,
        from_strategy_id: str | None,
        config: Mapping[str, Any],
        metrics: Mapping[str, Any],
        trades: Sequence[Mapping[str, Any]],
        trigger_reasons: Sequence[str],
        ai_used: bool,
        model_used: str,
        errors: Sequence[str],
        now: float,
    ) -> None:
        try:
            from services.strategy_policy import resolve_policy_path

            history_path = resolve_policy_path().parent / "strategy_evolution_history.jsonl"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "event": EVENT_NAME,
                "timestamp_utc": datetime.fromtimestamp(
                    now, tz=timezone.utc
                ).isoformat(),
                "from_strategy_id": from_strategy_id,
                "to_strategy_id": config.get("strategy_id"),
                "trigger_reasons": list(trigger_reasons),
                "metrics": dict(metrics),
                "last_5_trades": list(trades[:5]),
                "last_10_trades": list(trades[:10]),
                "strategy": dict(config),
                "ai_used": bool(ai_used),
                "model_used": model_used,
                "errors": list(errors),
            }
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except Exception as exc:
            logger.warning("LOSS_SWITCH_HISTORY_WRITE_FAILED | %s", exc)

    async def _notify(
        self,
        *,
        config: Mapping[str, Any],
        metrics: Mapping[str, Any],
        from_config: Mapping[str, Any],
        from_strategy_id: str | None,
        ai_used: bool,
        model_used: str,
        errors: Sequence[str],
    ) -> None:
        """Send the mandatory unified system/strategy change alert."""
        from services.system_change_alerts import is_system_change_alerts_enabled

        if not is_system_change_alerts_enabled(self.settings):
            return
        service = self.telegram_service
        if service is None:
            logger.warning(
                "LOSS_SWITCH_ALERT_SKIPPED | no Telegram service injected; "
                "the caller must wire TelegramService"
            )
            return
        try:
            from services.system_change_alerts import build_param_diff

            strategy_id = str(config.get("strategy_id") or "")
            trigger_reasons = ", ".join(
                str(x) for x in (config.get("trigger_reasons") or [])[:8]
            ) or "loss window"
            diagnosis = str(
                config.get("diagnosis")
                or config.get("rationale")
                or "Loss-streak evolution"
            )
            reason = (
                f"{diagnosis} | Trigger: {trigger_reasons} | "
                f"last5_net={_f(metrics.get('last_5_net_pnl')):+.4f} USDT "
                f"({_i(metrics.get('last_5_losses'))} losses), "
                f"last10_net={_f(metrics.get('last_10_net_pnl')):+.4f} USDT "
                f"({_i(metrics.get('last_10_losses'))} losses), "
                f"consecutive_losses={_i(metrics.get('consecutive_losses'))}"
            )
            source = (
                "Loss-Streak Sub-Agent | DeepSeek Evolution"
                if ai_used
                else "Loss-Streak Sub-Agent | Deterministic Fallback"
            )
            diff = build_param_diff(from_config, config, max_items=24)
            sender = getattr(service, "send_system_change_alert", None)
            if sender is not None:
                await sender(
                    event_type="STRATEGY_EVOLUTION_SWITCH",
                    trigger_source=source,
                    old_strategy=from_strategy_id or "n/a",
                    new_strategy=strategy_id or "n/a",
                    status="ACTIVE",
                    impact_summary=(
                        f"New entries now follow {strategy_id}; existing open positions "
                        "remain protected by Guardian (SL/TP untouched)."
                    ),
                    param_diff=diff,
                    reason=reason,
                    metadata={
                        "model": model_used,
                        "last_5_net_pnl": metrics.get("last_5_net_pnl"),
                        "last_5_losses": metrics.get("last_5_losses"),
                        "last_10_net_pnl": metrics.get("last_10_net_pnl"),
                        "last_10_losses": metrics.get("last_10_losses"),
                        "consecutive_losses": metrics.get("consecutive_losses"),
                        "errors": list(errors)[:4],
                    },
                )
                return
            # Legacy fallback for an injected/older Telegram service.
            text = (
                "🚨 <b>SYSTEM &amp; STRATEGY CHANGE ALERT</b>\n"
                f"• Event: STRATEGY_EVOLUTION_SWITCH\n"
                f"• Trigger / Source: {html.escape(source)}\n"
                f"• Strategy Change: {html.escape(from_strategy_id or 'n/a')} ➡️ "
                f"{html.escape(strategy_id)} (Status: ACTIVE)\n"
                f"• Execution Impact: new entries follow {html.escape(strategy_id)}; "
                "open positions are protected by Guardian\n"
                f"• AI / System Diagnosis (Why): {html.escape(reason[:900])}"
            )
            await service.send_html_messages([text])
        except Exception as exc:
            logger.debug("loss-switch Telegram skipped: %s", exc)

    async def apply_proposal(
        self,
        *,
        config: Mapping[str, Any],
        metrics: Mapping[str, Any],
        trades: Sequence[Mapping[str, Any]],
        trigger_reasons: Sequence[str],
        ai_used: bool,
        model_used: str,
        errors: Sequence[str],
        now: float | None = None,
    ) -> dict[str, Any]:
        now = self.clock() if now is None else float(now)
        snapshot = await asyncio.to_thread(self.brain.get_brain_snapshot)
        from_strategy_id = str(snapshot.get("active_strategy_id") or "").strip() or None
        from_config = dict((snapshot.get("active_strategy") or {}).get("config") or {})
        strategy_id = str(config.get("strategy_id") or "").strip()
        if not strategy_id:
            raise ValueError("generated strategy has no strategy_id")
        display_name = str(config.get("display_name") or strategy_id)

        await asyncio.to_thread(
            self.brain.register_strategy,
            strategy_id,
            display_name,
            dict(config),
            status="STANDBY",
            is_ab_candidate=True,
            notify_change=False,
        )
        reason = (
            "loss_streak_evolution "
            f"last5_net={_f(metrics.get('last_5_net_pnl')):+.4f} "
            f"last10_net={_f(metrics.get('last_10_net_pnl')):+.4f} "
            f"consecutive={_i(metrics.get('consecutive_losses'))} "
            f"model={model_used}"
        )
        switch_snapshot = await asyncio.to_thread(
            self.brain.stop_and_switch_strategy,
            from_strategy_id,
            strategy_id,
            reason,
            notify_change=False,
        )

        policy_path: Path | None = None
        policy_errors: list[str] = []
        if self.apply_policy_overlay:
            try:
                policy_path = await asyncio.to_thread(
                    self._apply_policy_overlay, dict(config), strategy_id
                )
            except Exception as exc:
                policy_errors.append(f"policy_overlay: {str(exc)[:300]}")
                logger.warning("LOSS_SWITCH_POLICY_OVERLAY_FAILED | %s", exc)

        all_errors = [*errors, *policy_errors]
        try:
            await asyncio.to_thread(
                self.store.write_audit,
                from_strategy_id=from_strategy_id,
                to_strategy_id=strategy_id,
                trigger_reasons=trigger_reasons,
                metrics=metrics,
                proposal=config,
                ai_used=ai_used,
                model_used=model_used,
                errors=all_errors,
                now=now,
            )
        except Exception as exc:
            logger.warning("LOSS_SWITCH_AUDIT_WRITE_FAILED | %s", exc)

        self._append_history(
            from_strategy_id=from_strategy_id,
            config=config,
            metrics=metrics,
            trades=trades,
            trigger_reasons=trigger_reasons,
            ai_used=ai_used,
            model_used=model_used,
            errors=all_errors,
            now=now,
        )

        last_trade_ts = max((_i(t.get("time_ms")) for t in trades), default=0)
        try:
            await asyncio.to_thread(
                self.store.record_switch,
                now=now,
                to_strategy_id=strategy_id,
                from_strategy_id=from_strategy_id,
                last_trade_ts_ms=last_trade_ts,
                reasons=trigger_reasons,
            )
        except Exception as exc:
            logger.warning("LOSS_SWITCH_STATE_WRITE_FAILED | %s", exc)

        try:
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            await asyncio.to_thread(
                get_qdrant_rag_memory().record_lesson,
                {
                    "diagnosis_summary": str(config.get("rationale") or reason),
                    "failures": list(trigger_reasons),
                    "policy_before": {"strategy_id": from_strategy_id},
                    "policy_after": dict(config),
                    "expected_impact": str(config.get("expected_impact") or ""),
                    "trigger": "loss_streak_strategy_evolution",
                    "timestamp": int(now * 1000),
                    "narrative": (
                        "Loss-streak evolution switched active strategy "
                        f"{from_strategy_id or 'NONE'} -> {strategy_id}. "
                        + str(config.get("rationale") or "")
                    ),
                },
            )
        except Exception as exc:
            logger.debug("loss-switch Qdrant lesson skipped: %s", exc)

        await self._notify(
            config=config,
            metrics=metrics,
            from_config=from_config,
            from_strategy_id=from_strategy_id,
            ai_used=ai_used,
            model_used=model_used,
            errors=all_errors,
        )

        logger.warning(
            "LOSS_SWITCH_APPLIED | from=%s | to=%s | ai=%s | model=%s | "
            "last5_net=%+.4f | last10_net=%+.4f | sides=%s | policy=%s",
            from_strategy_id or "NONE",
            strategy_id,
            ai_used,
            model_used,
            _f(metrics.get("last_5_net_pnl")),
            _f(metrics.get("last_10_net_pnl")),
            ",".join(config.get("allowed_sides") or []),
            policy_path or "skipped",
        )
        return {
            "applied": True,
            "from_strategy_id": from_strategy_id,
            "to_strategy_id": strategy_id,
            "strategy": dict(config),
            "policy_path": str(policy_path) if policy_path else "",
            "ai_used": ai_used,
            "model_used": model_used,
            "errors": all_errors,
            "switch_snapshot_active": (switch_snapshot or {}).get("active_strategy_id"),
        }

    # -------------------------- orchestration --------------------------
    # Providers installed by the micro-scalp runner (deterministic inputs, no LLM).
    micro_trade_provider: Any = None
    micro_regime_provider: Any = None

    async def run_micro_router(
        self,
        trigger: str = "micro_router",
        *,
        empty_scan_cycles: int = 0,
        open_positions: int = 0,
    ) -> dict[str, Any]:
        """Deterministic strategy_a/b/c router. Never calls the LLM; never touches open positions.

        ``empty_scan_cycles`` / ``open_positions`` come from the micro runner's
        live counters and drive the zero-setup A -> B -> C cascade.
        """
        from services.strategy_d_scalper import BLOCKED_NON_STRATEGY_D, is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            return {
                "target": "strategy_d",
                "switch": False,
                "applied": False,
                "skipped": True,
                "reason": BLOCKED_NON_STRATEGY_D,
            }
        now = self.clock()
        snap = await asyncio.to_thread(self.brain.get_brain_snapshot)
        active_id = str(snap.get("active_strategy_id") or "")
        state = await asyncio.to_thread(self.brain.get_micro_switch_state)
        trades = list(self.micro_trade_provider() if self.micro_trade_provider else [])
        regime = dict(self.micro_regime_provider() if self.micro_regime_provider else {})
        cascade_threshold = max(
            MICRO_CASCADE_EMPTY_CYCLES,
            _i(
                _setting(self.settings, "micro_cascade_empty_cycles", MICRO_CASCADE_EMPTY_CYCLES),
                MICRO_CASCADE_EMPTY_CYCLES,
            ),
        )
        min_dwell_seconds = max(
            MICRO_CASCADE_MIN_DWELL_SECONDS,
            _f(
                _setting(
                    self.settings,
                    "micro_cascade_min_dwell_seconds",
                    MICRO_CASCADE_MIN_DWELL_SECONDS,
                ),
                MICRO_CASCADE_MIN_DWELL_SECONDS,
            ),
        )
        last_switch_ts = _f(state.get("last_switch_ts"), 0.0)
        if last_switch_ts <= 0.0:
            # Anchor the dwell window to when the active strategy actually
            # started (or first observed), so a fresh boot cannot cascade
            # immediately after two empty ticks.
            active_row = (snap.get("strategies") or {}).get(active_id) or {}
            anchor = _iso_to_ts(active_row.get("started_at_utc3")) or now
            last_switch_ts = anchor
            try:
                await asyncio.to_thread(
                    self.brain.save_micro_switch_state,
                    last_switch_ts=anchor,
                    last_reason=str(state.get("last_reason") or "dwell_anchor"),
                    cooldown_until=_f(state.get("cooldown_until"), 0.0),
                    decision={
                        "reason": "dwell_anchor",
                        "active_id": active_id,
                        "cascade_threshold": cascade_threshold,
                        "min_dwell_seconds": min_dwell_seconds,
                    },
                )
            except Exception:
                pass
        decision = decide_micro_strategy(
            active_id=active_id, trades=trades, regime=regime, now=now,
            last_switch_ts=last_switch_ts,
            cooldown_seconds=MICRO_SWITCH_COOLDOWN_SECONDS,
            empty_scan_cycles=int(empty_scan_cycles),
            open_positions=int(open_positions),
            last_reason=str(state.get("last_reason") or ""),
            cascade_threshold=cascade_threshold,
            min_dwell_seconds=min_dwell_seconds,
            cascade_enabled=_b(
                _setting(self.settings, "micro_cascade_enabled", False), False
            ),
        )
        decision.update(
            trigger=trigger, active_id=active_id, regime=regime,
            cascade_threshold=cascade_threshold,
            min_dwell_seconds=min_dwell_seconds,
        )
        if decision["switch"] and decision["target"] in (MICRO_A, MICRO_B, MICRO_C):
            await asyncio.to_thread(
                self.brain.stop_and_switch_strategy, active_id or None, decision["target"], decision["reason"],
            )
            await asyncio.to_thread(
                self.brain.save_micro_switch_state, last_switch_ts=now, last_reason=decision["reason"],
                cooldown_until=now + MICRO_SWITCH_COOLDOWN_SECONDS, decision=decision,
            )
            reason = str(decision["reason"])
            if reason.startswith("no_setup_cascade_"):
                logger.info(
                    "STRATEGY_CASCADE_SWITCH | From=%s -> To=%s | EmptyCycles=%d | Reason=%s",
                    active_id, decision["target"], int(empty_scan_cycles), reason,
                )
            logger.info("MICRO_ROUTER_SWITCH | %s -> %s | reason=%s", active_id, decision["target"], decision["reason"])
        decision["applied"] = bool(decision["switch"])
        self.last_result = decision
        return decision

    async def run_once(self, trigger: str = "periodic") -> dict[str, Any]:
        """Full inspect -> trigger -> design -> switch pipeline (single-flight)."""
        from services.strategy_d_scalper import BLOCKED_NON_STRATEGY_D, is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            return {
                "trigger": trigger,
                "triggered": False,
                "applied": False,
                "skipped": True,
                "status": "strategy_d_exclusive_locked",
                "reason": BLOCKED_NON_STRATEGY_D,
            }
        if _b(_setting(self.settings, "micro_router_enabled", False), False):
            return await self.run_micro_router(trigger)
        async with self._run_lock:
            now = self.clock()
            self.run_count += 1
            trades = await self.read_closed_trades()
            metrics = compute_loss_window_metrics(trades)
            self.last_metrics = metrics
            trigger_result = evaluate_loss_trigger(metrics, self.config)
            state = self.store.load_state()
            try:
                self.store.save_trigger_reasons(trigger_result["reasons"])
            except Exception:
                pass
            base_result: dict[str, Any] = {
                "trigger": trigger,
                "timestamp_utc3": _now_utc3(now),
                "trades_available": len(trades),
                "metrics": metrics,
                "triggered": trigger_result["triggered"],
                "reasons": trigger_result["reasons"],
                "applied": False,
            }

            if not trigger_result["triggered"]:
                base_result["status"] = "no_loss_trigger"
                self.last_result = base_result
                self.last_run_ts = now
                logger.info(
                    "LOSS_SWITCH_SKIP | trigger=%s | trades=%s | last5_net=%+.4f | "
                    "last10_net=%+.4f | consecutive=%s",
                    trigger,
                    len(trades),
                    _f(metrics.get("last_5_net_pnl")),
                    _f(metrics.get("last_10_net_pnl")),
                    _i(metrics.get("consecutive_losses")),
                )
                return base_result

            guard = self.evaluate_guardrails(state, metrics, trades, now=now)
            base_result["guard"] = guard
            if not guard.get("allowed"):
                base_result["status"] = "guard_blocked"
                base_result["guard_reason"] = guard.get("reason")
                self.last_result = base_result
                self.last_run_ts = now
                logger.info(
                    "LOSS_SWITCH_GUARD_BLOCKED | trigger=%s | reasons=%s | guard=%s",
                    trigger,
                    trigger_result["reasons"],
                    guard.get("reason"),
                )
                return base_result

            try:
                regime = await self.collect_market_regime()
                current_strategy = await asyncio.to_thread(self.brain.get_brain_snapshot)
                design = await self.design_strategy(
                    metrics=metrics,
                    trades=trades,
                    regime=regime,
                    current_strategy=current_strategy,
                    trigger_reasons=trigger_result["reasons"],
                )
                applied = await self.apply_proposal(
                    config=design["config"],
                    metrics=metrics,
                    trades=trades,
                    trigger_reasons=trigger_result["reasons"],
                    ai_used=bool(design.get("ai_used")),
                    model_used=str(design.get("model_used") or ""),
                    errors=list(design.get("errors") or []),
                    now=now,
                )
                base_result.update(
                    {
                        "status": "switched",
                        "applied": True,
                        "regime": regime,
                        "design": {
                            "ai_used": design.get("ai_used"),
                            "model_used": design.get("model_used"),
                            "errors": design.get("errors"),
                        },
                        "switch": applied,
                    }
                )
                self.last_result = base_result
                self.last_run_ts = now
                return base_result
            except Exception as exc:
                logger.exception("LOSS_SWITCH_RUN_FAILED | %s", exc)
                try:
                    self.store.record_failure(
                        now=now,
                        error=str(exc),
                        cooldown_seconds=self.config.cooldown_seconds,
                    )
                except Exception:
                    pass
                base_result.update({"status": "error", "error": str(exc)[:500]})
                self.last_result = base_result
                self.last_run_ts = now
                return base_result


__all__ = [
    "classify_micro_regime",
    "decide_micro_strategy",
    "DEFAULT_COOLDOWN_SECONDS",
    "DEFAULT_LLM_FALLBACK_MODEL",
    "DEFAULT_LLM_MODEL",
    "EVENT_NAME",
    "LossSwitchStore",
    "LossTriggerConfig",
    "LossTriggeredStrategySwitcher",
    "build_policy_overlay",
    "compute_loss_window_metrics",
    "dedupe_closed_trades",
    "evaluate_loss_trigger",
    "next_strategy_id",
    "normalize_trade",
    "sanitize_strategy_config",
    "trade_dedup_key",
]
