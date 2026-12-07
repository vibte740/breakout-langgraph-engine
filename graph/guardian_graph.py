"""LangGraph cognitive architecture for the LIVE position guardian.

The guardian used to be a procedural loop with a single ad-hoc LLM call.  This
module replaces that decision brain with an explicit, stateful ``StateGraph``::

    inspect_live_position_node
                │
                ▼
    classify_risk_and_regime_node  ──(healthy)──────────────▶ END
                │
                ├──(naked / profit-lock)────────────────────┐
                │                                            ▼
                └──(danger / stop-hunt / regime flip)──▶ langgraph_ai_brain_node
                                                             │
                                                             ├──(hold)──▶ END
                                                             ▼
                                                  execute_and_notify_node ──▶ END

Every invocation is checkpointed under ``guardian:{broker}:{symbol}:{side}`` so
the graph has durable per-position memory while the actual exchange execution
stays in the ``tv-webhook-receiver`` container (``/internal/guardian/apply``).

The node contracts are deliberately small and serialisable: telemetry, candle
derived structure, the deterministic zone classification, the DeepSeek decision
and finally the execution/notification result all live in ``GuardianState``.
"""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from datetime import datetime, timezone
import inspect
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Awaitable, Callable, Protocol, TypedDict
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph

try:  # pragma: no cover - import guard for minimal test environments
    from langchain_openai import ChatOpenAI
except Exception:  # pragma: no cover
    ChatOpenAI = None  # type: ignore[assignment]

from services.strategy_policy import policy_get
from services.risk_guards import MIN_MARKET_CAP_USD
from services.llm_service import (
    DEFAULT_DEEPSEEK_API_BASE,
    DEFAULT_DEEPSEEK_MODEL,
    build_chat_model,
    clamp_confidence,
    extract_json_object,
    format_llm_error,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical guardian actions (reported to Telegram and persisted in state)
# ---------------------------------------------------------------------------

ACTION_ATTACH_MISSING_SL = "ATTACH_MISSING_SL"
ACTION_WIDEN_SL = "WIDEN_SL_TO_10_ROI"
ACTION_RESTORE_SL = "RESTORE_SL_TO_8_ROI"
ACTION_TIGHTEN_BREAKEVEN = "TIGHTEN_TO_BREAKEVEN"
ACTION_TIGHTEN_LOSS_SL = "TIGHTEN_LOSS_SL"
ACTION_RATCHET_PROFIT = "RATCHET_PROFIT_SL"
ACTION_EXIT = "EXIT_ON_BOUNCE"
ACTION_REGIME_FLIP_EXIT = "REGIME_FLIP_HARD_EXIT"
ACTION_PROFIT_TAKE_NO_TP = "PROFIT_TAKE_NO_TP_FALLBACK"
ACTION_TIMED_POSITIVE_EXIT = "TIMED_POSITIVE_PNL_EXIT"
ACTION_MAX_DRAWDOWN_EXIT = "MAX_DRAWDOWN_HARD_EXIT"
ACTION_SCALP_CONSOLIDATION_EXIT = "SCALP_CONSOLIDATION_EXIT_PLUS_0.01_ROI"
ACTION_MAX_1H_POSITIVE_EXIT = "MAX_1H_TIMER_POSITIVE_EXIT"
ACTION_HOLD = "HOLD_SL"
ACTION_NONE = "NO_ACTION"

# Atomic position flip / reversal. A confirmed 15m structural regime flip
# against a LIVE position is atomically reversed (close losing side -> open the
# opposite side) instead of being held to the exchange SL.
ACTION_FLIP_POSITION = "FLIP_POSITION"
REGIME_FLIP_REVERSAL = "REGIME_FLIP_REVERSAL"
MAX_FLIPS_PER_SYMBOL = 1
FLIP_MIN_HOLD_SECONDS = 600.0  # 10-minute minimum hold guard against whipsaw

GUARDIAN_ACTIONS = (
    ACTION_ATTACH_MISSING_SL,
    ACTION_WIDEN_SL,
    ACTION_RESTORE_SL,
    ACTION_TIGHTEN_BREAKEVEN,
    ACTION_TIGHTEN_LOSS_SL,
    ACTION_RATCHET_PROFIT,
    ACTION_EXIT,
    ACTION_REGIME_FLIP_EXIT,
    ACTION_PROFIT_TAKE_NO_TP,
    ACTION_TIMED_POSITIVE_EXIT,
    ACTION_MAX_DRAWDOWN_EXIT,
    ACTION_SCALP_CONSOLIDATION_EXIT,
    ACTION_MAX_1H_POSITIVE_EXIT,
)

# Router wording aliases accepted from operators / older state.
ACTION_ALIASES: dict[str, str] = {
    "ATTACH_DEFAULT_8_ROI_SL": ACTION_ATTACH_MISSING_SL,
    "ATTACH_MISSING_SL": ACTION_ATTACH_MISSING_SL,
    "PROTECT": ACTION_ATTACH_MISSING_SL,
    "WIDEN_SL": ACTION_WIDEN_SL,
    "WIDEN_SL_TO_10_ROI": ACTION_WIDEN_SL,
    "RESTORE_SL": ACTION_RESTORE_SL,
    "RESTORE_SL_TO_8_ROI": ACTION_RESTORE_SL,
    "TIGHTEN_SL": ACTION_TIGHTEN_BREAKEVEN,
    "TIGHTEN_TO_BREAKEVEN": ACTION_TIGHTEN_BREAKEVEN,
    "TIGHTEN_LOSS_SL": ACTION_TIGHTEN_LOSS_SL,
    "RATCHET_PROFIT_SL": ACTION_RATCHET_PROFIT,
    "RATCHET_PROFIT_SL_3_TO_5_ROI": ACTION_RATCHET_PROFIT,
    "EXIT_ON_BOUNCE": ACTION_EXIT,
    "REGIME_FLIP_HARD_EXIT": ACTION_REGIME_FLIP_EXIT,
    "PROFIT_TAKE_NO_TP_FALLBACK": ACTION_PROFIT_TAKE_NO_TP,
    "TIMED_POSITIVE_PNL_EXIT": ACTION_TIMED_POSITIVE_EXIT,
    "MAX_DRAWDOWN_HARD_EXIT": ACTION_MAX_DRAWDOWN_EXIT,
    "CLOSE": ACTION_EXIT,
    "HOLD": ACTION_HOLD,
    "HOLD_SL": ACTION_HOLD,
    "NO_ACTION": ACTION_NONE,
}

# Receiver-native verbs.  The receiver owns the exchange adapters and therefore
# keeps its existing verbs; canonical cognitive actions are translated here so
# both services stay decoupled.
# Automated blanket closes remain disabled; the Guardian may still request a
# targeted reduce-only EXIT_ON_BOUNCE through the authenticated guardian path.
AUTOMATED_CLOSE_ACTIONS = {
    ACTION_REGIME_FLIP_EXIT,
    ACTION_PROFIT_TAKE_NO_TP,
    "CLOSE",
}

RECEIVER_ACTION: dict[str, str] = {
    ACTION_ATTACH_MISSING_SL: "PROTECT",
    ACTION_WIDEN_SL: "WIDEN_SL",
    ACTION_RESTORE_SL: "RESTORE_SL",
    ACTION_TIGHTEN_BREAKEVEN: "TIGHTEN_SL",
    ACTION_TIGHTEN_LOSS_SL: "TIGHTEN_SL",
    ACTION_RATCHET_PROFIT: "TIGHTEN_SL",
    ACTION_EXIT: "EXIT_ON_BOUNCE",
    ACTION_TIMED_POSITIVE_EXIT: "EXIT_ON_BOUNCE",
    ACTION_MAX_DRAWDOWN_EXIT: "EXIT_ON_BOUNCE",
    ACTION_SCALP_CONSOLIDATION_EXIT: "EXIT_ON_BOUNCE",
    ACTION_MAX_1H_POSITIVE_EXIT: "EXIT_ON_BOUNCE",
}

INITIAL_SL_ROI_FRACTION = 0.088
# Deterministic bracket: ATR SL 8-12% ROI, single 100% TP1 at 12% (zero TP2).
MAX_DYNAMIC_SL_ROI = 0.12
MAX_SL_ROI = MAX_DYNAMIC_SL_ROI
# Progressive profit lock: +0.8% fee-covered breakeven at +4.5% ROI, then a
# +4.5% ratchet at +7.0% ROI, just shy of the 8.0% TP1.
BREAKEVEN_ARM_ROI = 4.5
BREAKEVEN_TARGET_ROI = 0.008
PROFIT_LOCK_TRIGGER_ROI = 7.0
RATCHET_TARGET_ROI = 0.045
# Regime-flip defense.
FLIP_PROFIT_ROI = 2.5
FLIP_PROFIT_SL_ROI = 0.015
FLIP_DRAWDOWN_MIN_ROI = -8.8
FLIP_DRAWDOWN_MAX_ROI = -4.0
FLIP_TIGHTEN_SL_ROI = 0.065
DANGER_AI_ROI = -6.0               # percent ROI on margin
ESCALATION_DANGER_ROI = -5.5       # pump/dump + opposite-signal escalation zone


def _ambiguous_live_deadlock(state: GuardianState) -> bool:
    """True only when 15m structure genuinely conflicts at a LIVE danger level.

    This is one trigger for the Guardian LLM. Healthy trends and routine SL/TP
    moves never satisfy it.
    """
    if str(state.get("mode") or "live").strip().lower() != "live":
        return False
    roi = _f(state.get("unrealized_roi"))
    if roi > ESCALATION_DANGER_ROI:
        return False
    tf15 = (state.get("timeframes") or {}).get("15m") or {}
    close15 = _f(tf15.get("close"))
    ema20 = _f(tf15.get("ema20"))
    ema50 = _f(tf15.get("ema50"))
    vwap15 = _f(tf15.get("vwap"))
    bos15 = str((state.get("bos") or {}).get("15m") or "none").lower()
    bos5 = str((state.get("bos") or {}).get("5m") or "none").lower()
    bias15 = str(
        ((state.get("structure") or {}).get("15m") or {}).get("bias") or "neutral"
    ).lower()
    adx15 = _f(tf15.get("adx"))

    if min(close15, ema20, ema50) <= 0:
        return False
    vwap_ok = vwap15 > 0
    bullish = close15 > ema20 and (not vwap_ok or close15 > vwap15) and bos15 == "bullish"
    bearish = close15 < ema20 and (not vwap_ok or close15 < vwap15) and bos15 == "bearish"
    # Mixed EMAs / VWAP / BOS, opposing 5m-vs-15m BOS, chop, or simultaneous
    # stop-hunt + regime-flip evidence = deterministic rules cannot choose.
    mixed_trend = not bullish and not bearish
    opposing_bos = {bos5, bos15} == {"bullish", "bearish"}
    chop = 0.0 < adx15 < 18.0
    hunt_and_flip = bool(state.get("hunt_detected")) and bool(
        state.get("regime_flipped") or state.get("regime_flipped_15m")
    )
    return bool(
        mixed_trend
        or opposing_bos
        or chop
        or hunt_and_flip
        or bias15 == "neutral"
    )


def _guardian_llm_escalation(state: GuardianState) -> bool:
    """LIVE pump/dump, opposite signal, or ambiguous danger -> DeepSeek.

    Routine attach/ratchet/restore actions never reach this gate because the
    deterministic classifier routes them straight to the executor.
    """
    if not bool(state.get("ai_allowed", False)):
        return False
    if str(state.get("mode") or "live").strip().lower() != "live":
        return False
    pump_dump = bool(state.get("hunt_detected"))
    opposite = bool(
        state.get("regime_flipped") or state.get("regime_flipped_15m")
    )
    ambiguous_danger = (
        _f(state.get("unrealized_roi")) <= ESCALATION_DANGER_ROI
        and _ambiguous_live_deadlock(state)
    )
    return bool(pump_dump or opposite or ambiguous_danger)


def _llm_emergency_allowed(state: GuardianState) -> bool:
    """Backward-compatible alias for the Guardian escalation gate."""
    return _guardian_llm_escalation(state)
REGIME_FLIP_MIN_HOLD_SECONDS = 900.0  # 15 minutes before discretionary exits
REGIME_FLIP_MIN_LOSS_ROI = -5.0       # mature flip exit threshold
EARLY_FLIP_MIN_LOSS_ROI = -5.0        # <15m discretionary exit only beyond -5% ROI
ANTI_HUNT_TARGET_ROI = -12.0       # percent ROI (hard cap)
ANTI_HUNT_SECOND_TARGET_ROI = -12.0
RESTORE_SL_ROI = -8.0
DEEPSEEK_TIMEOUT_SECONDS = 12.0

DEFAULT_AI_ACTIONS = {
    ACTION_WIDEN_SL,
    ACTION_RESTORE_SL,
    ACTION_TIGHTEN_BREAKEVEN,
    ACTION_TIGHTEN_LOSS_SL,
    ACTION_RATCHET_PROFIT,
    ACTION_EXIT,
    ACTION_REGIME_FLIP_EXIT,
    ACTION_PROFIT_TAKE_NO_TP,
    ACTION_HOLD,
    ACTION_FLIP_POSITION,
}

# Actions that route to the atomic flip/reversal node instead of the SL executor.
FLIP_ACTIONS = {ACTION_FLIP_POSITION}


# ---------------------------------------------------------------------------
# Per-(broker, symbol) flip session registry.  Enforces MAX_FLIPS_PER_SYMBOL
# and the 10-minute minimum hold guard against whipsaw loops.  This is process
# memory (not the checkpoint) because a flip closes one side and opens the
# opposite side, which lands in a *different* per-side checkpoint thread.
# ---------------------------------------------------------------------------

_FLIP_SESSION: dict[str, list[float]] = {}


def _flip_session_key(broker: str, symbol: str) -> str:
    from services.live_position_guardian import _normalize_symbol

    return f"{str(broker or '').strip().lower()}:{_normalize_symbol(symbol)}"


def flip_count_for(broker: str, symbol: str) -> int:
    """Number of flips already executed for ``(broker, symbol)`` this session."""
    return len(_FLIP_SESSION.get(_flip_session_key(broker, symbol), []))


def flip_last_ts(broker: str, symbol: str) -> float:
    """Timestamp of the most recent flip for ``(broker, symbol)`` (0 if none)."""
    entries = _FLIP_SESSION.get(_flip_session_key(broker, symbol), [])
    return entries[-1] if entries else 0.0


def record_flip(broker: str, symbol: str, *, now_ts: float | None = None) -> int:
    """Record a completed flip and return the new count."""
    ts = float(now_ts if now_ts is not None else time.time())
    key = _flip_session_key(broker, symbol)
    _FLIP_SESSION.setdefault(key, []).append(ts)
    return len(_FLIP_SESSION[key])


def reset_flip_sessions() -> None:
    """Clear the flip registry (used by tests)."""
    _FLIP_SESSION.clear()


class GuardianState(TypedDict, total=False):
    """Serialisable state carried through the LangGraph guardian workflow."""

    # Identity / checkpoint key
    thread_key: str
    position_key: str
    timestamp_utc: str

    # Live telemetry
    position: dict[str, Any]
    mode: str
    broker: str
    symbol: str
    side: str
    qty: float
    entry_price: float
    mark_price: float
    unrealized_roi: float
    peak_roi_pct: float
    leverage: float
    current_sl: float
    current_tp: float
    current_sl_roi: float | None
    tp_count: int
    tick_size: float

    # Market structure
    candles: dict[str, list[list[float]]]
    timeframes: dict[str, dict[str, Any]]
    wick_ratios: dict[str, dict[str, float]]
    atr: dict[str, float]
    ema20: dict[str, float]
    ema50: dict[str, float]
    structure: dict[str, dict[str, Any]]
    bos: dict[str, str]
    choch: dict[str, str]
    htf_trend: str
    hunt_detected: bool
    hunt_reason: str
    regime_flipped: bool
    flip_reason: str
    regime_flipped_15m: bool
    flip_15m_reason: str

    # Atomic flip / reversal
    market_cap_usd: float
    flip_count_for_symbol_session: int
    flip_decision: str
    flip_result: dict[str, Any]

    # Deterministic router
    zone: str
    route: str
    needs_ai: bool
    ai_allowed: bool
    position_age_seconds: float
    regime_flip_min_hold_seconds: float
    regime_flip_min_loss_roi: float
    badge: str

    # AI decision
    action: str
    target_sl_roi: float | None
    confidence: float
    reasoning: str
    regime_flip_confirmed: bool
    ai_used: bool
    ai_fallback: bool
    ai_error: str

    # Execution / notification
    old_sl_price: float
    old_sl_roi: float | None
    new_sl_price: float | None
    new_sl_roi: float | None
    executed: bool
    skipped: bool
    notify: bool
    notified: bool
    execution_result: dict[str, Any]
    action_row: dict[str, Any]
    errors: list[str]


class GuardianGateway(Protocol):
    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> list[list[float]]: ...

    async def apply_action(
        self,
        position: Any,
        action: str,
        *,
        sl_roi_pct: float | None,
        reason: str,
    ) -> dict[str, Any]: ...

    async def flip_position(
        self,
        *,
        broker: str,
        symbol: str,
        old_side: str,
        new_side: str,
        entry_price: float,
        mark_price: float,
        leverage: float,
        atr_pct_15m: float,
        mode: str,
        reason: str,
    ) -> dict[str, Any]: ...

    async def send_telegram(self, html: str) -> None: ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _normalize_action(value: Any) -> str:
    raw = str(value or "").strip().upper()
    return ACTION_ALIASES.get(raw, raw)


def _policy_sl_cap_fraction() -> float:
    try:
        return max(0.01, min(0.20, float(policy_get("sl_roi_max", MAX_DYNAMIC_SL_ROI))))
    except (TypeError, ValueError):
        return MAX_DYNAMIC_SL_ROI


def clamp_target_sl_roi(value: Any) -> float:
    """Clamp a signed SL ROI fraction inside the 7.5% hard cap.

    Positive values are profit-lock stops; negative values are loss-side stops.
    The magnitude is never allowed past ``MAX_DYNAMIC_SL_ROI`` (0.075).
    """
    number = _f(value, 0.0)
    if abs(number) > 1.0:  # tolerate callers sending percent (e.g. 10.0)
        number = number / 100.0
    cap = _policy_sl_cap_fraction()
    number = max(-cap, min(cap, number))
    return round(number, 6)


def _signed_percent(action: str, target_fraction: float | None) -> float | None:
    """Translate a canonical action + magnitude into a signed ROI percentage."""
    if action in {ACTION_EXIT, ACTION_REGIME_FLIP_EXIT, ACTION_PROFIT_TAKE_NO_TP, ACTION_TIMED_POSITIVE_EXIT, ACTION_MAX_DRAWDOWN_EXIT, ACTION_SCALP_CONSOLIDATION_EXIT, ACTION_MAX_1H_POSITIVE_EXIT, ACTION_HOLD, ACTION_NONE}:
        return None
    if target_fraction is None:
        return None
    magnitude = abs(float(target_fraction)) * 100.0
    magnitude = min(magnitude, _policy_sl_cap_fraction() * 100.0)
    if action in {ACTION_WIDEN_SL, ACTION_RESTORE_SL, ACTION_ATTACH_MISSING_SL, ACTION_TIGHTEN_LOSS_SL}:
        return -round(magnitude, 4)
    return round(magnitude, 4)


def _default_target_fraction(action: str, state: GuardianState) -> float | None:
    roi = _f(state.get("unrealized_roi"))
    current_sl_roi = state.get("current_sl_roi")
    if action == ACTION_ATTACH_MISSING_SL:
        return INITIAL_SL_ROI_FRACTION
    if action == ACTION_WIDEN_SL:
        if (
            current_sl_roi is not None
            and current_sl_roi <= ANTI_HUNT_TARGET_ROI + 0.1
            and roi <= -9.0
        ):
            return abs(ANTI_HUNT_SECOND_TARGET_ROI) / 100.0
        return abs(ANTI_HUNT_TARGET_ROI) / 100.0
    if action == ACTION_RESTORE_SL:
        return abs(RESTORE_SL_ROI) / 100.0
    if action == ACTION_TIGHTEN_BREAKEVEN:
        return BREAKEVEN_TARGET_ROI
    if action == ACTION_TIGHTEN_LOSS_SL:
        return FLIP_TIGHTEN_SL_ROI
    if action == ACTION_RATCHET_PROFIT:
        return RATCHET_TARGET_ROI
    return None


def _resolved_target(action: str, state: GuardianState) -> float | None:
    """Normalise an AI/router target into a signed fraction inside the cap."""
    raw = state.get("target_sl_roi")
    if raw is None:
        return _default_target_fraction(action, state)
    fraction = clamp_target_sl_roi(raw)
    signed = _signed_percent(action, fraction)
    if signed is None:
        return None
    return signed / 100.0


def _badge_for(action: str, state: GuardianState) -> str:
    roi = _f(state.get("unrealized_roi"))
    if action == ACTION_ATTACH_MISSING_SL:
        return "🛡️ Protected | Native SL + single 100% TP1 attached"
    if action == ACTION_WIDEN_SL:
        target = _resolved_target(action, state) or INITIAL_SL_ROI_FRACTION
        return f"🛡️ Anti-Hunt Active | SL 6.5%→{abs(target) * 100:.0f}% ROI"
    if action == ACTION_RESTORE_SL:
        return "🛡️ Active Tracking | Anti-Hunt SL restored 6.5% ROI"
    if action == ACTION_TIGHTEN_BREAKEVEN:
        return "🔒 Profit Lock | SL at fee-covered breakeven"
    if action == ACTION_TIGHTEN_LOSS_SL:
        return "🛡️ Regime Flip | SL tightened to 6.5% ROI"
    if action == ACTION_RATCHET_PROFIT:
        target = _resolved_target(action, state) or 0.03
        return f"🔒 Profit Ratchet | SL +{abs(target) * 100:.0f}% ROI"
    if action == ACTION_REGIME_FLIP_EXIT:
        return f"🚨 Regime Flip Hard Exit | Closing at {roi:+.2f}% ROI"
    if action == ACTION_PROFIT_TAKE_NO_TP:
        return f"💰 Profit Take Fallback | No TP attached at {roi:+.2f}% ROI"
    if action == ACTION_TIMED_POSITIVE_EXIT:
        return f"⏱️ Timed Positive-PnL Exit | Locking profit at {roi:+.2f}% ROI"
    if action == ACTION_SCALP_CONSOLIDATION_EXIT:
        return f"⏱️ Stagnation Exit | >25m consolidation close at {roi:+.2f}% ROI"
    if action == ACTION_MAX_1H_POSITIVE_EXIT:
        return f"⏱️ >1h Hard Cap | Instant +ROI exit at {roi:+.2f}% ROI"
    if action == ACTION_MAX_DRAWDOWN_EXIT:
        return f"🚨 Max Drawdown Hard Exit | Cutting runaway loss at {roi:+.2f}% ROI"
    if action == ACTION_FLIP_POSITION:
        return "🔄 Regime Flip Reversal | Atomic position flip"
    if action == ACTION_EXIT:
        return f"🚨 AI Exit | Bounce failed at {roi:+.2f}% ROI"
    if action == ACTION_HOLD:
        return "🛡️ Danger Watch | SL protected"
    return "🛡️ Active Tracking | Anti-Hunt SL: 6.5%→7.5% ROI"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _persist_action_row(state_path: Path | str | None, row: dict[str, Any]) -> None:
    """Merge one executed action into ``logs/live_guardian_state.json``."""
    if state_path is None:
        return
    path = Path(state_path)
    try:
        payload: dict[str, Any] = {}
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        payload.setdefault("schema", 1)
        payload["updated_at"] = row.get("ts") or _utc_now_iso()
        payload.setdefault("anti_hunt_sl", "6.5%→7.5% ROI")
        payload.setdefault("max_dynamic_sl_roi", MAX_DYNAMIC_SL_ROI)
        recent = payload.get("recent_actions")
        if not isinstance(recent, list):
            recent = []
        recent.append(row)
        payload["recent_actions"] = recent[-50:]
        positions = payload.get("positions")
        if not isinstance(positions, dict):
            positions = {}
        key = f"{row.get('broker')}:{row.get('symbol')}:{row.get('side')}"
        positions[key] = {
            "status": row.get("status") or "TRACKING_30S_CAP",
            "badge": row.get("badge") or "",
            "last_action": row.get("action"),
            "last_reason": row.get("reason"),
            "last_action_ts": time.time(),
        }
        payload["positions"] = positions
        _atomic_write_json(path, payload)
    except Exception as exc:  # pragma: no cover - best effort persistence
        logger.warning("guardian graph state persistence failed: %s", exc)


# ---------------------------------------------------------------------------
# Deterministic fallback used when DeepSeek times out / is unavailable
# ---------------------------------------------------------------------------


def deterministic_ai_fallback(state: GuardianState) -> dict[str, Any]:
    """Rule-based decision that mirrors the AI contract.

    This is the safety net that guarantees the graph cannot stall when the
    DeepSeek request times out.
    """
    roi = _f(state.get("unrealized_roi"))
    current_sl_roi = state.get("current_sl_roi")
    hunt = bool(state.get("hunt_detected"))
    flip = bool(state.get("regime_flipped"))
    side = str(state.get("side") or "").upper()

    # Atomic flip confirmation: a confirmed 15m regime flip against a LIVE
    # losing position reverses the position instead of holding the SL.
    if str(state.get("zone") or "") == REGIME_FLIP_REVERSAL:
        return {
            "action": ACTION_FLIP_POSITION,
            "target_sl_roi": None,
            "confidence": 0.95,
            "reasoning": (
                str(state.get("flip_15m_reason") or state.get("flip_reason"))
                or "confirmed 15m regime flip; atomic reversal"
            ),
            "regime_flipped": True,
        }

    if flip:
        if roi >= FLIP_PROFIT_ROI:
            return {
                "action": ACTION_TIGHTEN_BREAKEVEN,
                "target_sl_roi": FLIP_PROFIT_SL_ROI,
                "confidence": 0.98,
                "reasoning": (
                    f"regime flip while {roi:+.2f}% in profit; exchange SL snapped "
                    f"to +{FLIP_PROFIT_SL_ROI * 100:.1f}% ROI"
                ),
                "regime_flipped": True,
            }
        if FLIP_DRAWDOWN_MIN_ROI <= roi <= FLIP_DRAWDOWN_MAX_ROI:
            return {
                "action": ACTION_TIGHTEN_LOSS_SL,
                "target_sl_roi": FLIP_TIGHTEN_SL_ROI,
                "confidence": 0.95,
                "reasoning": (
                    f"confirmed regime flip at {roi:+.2f}% ROI; tightening exchange "
                    "SL 8.8% -> 6.5% ROI"
                ),
                "regime_flipped": True,
            }
        if roi < 0:
            age_s = _f(state.get("position_age_seconds"), -1.0)
            min_hold_s = _f(
                state.get("regime_flip_min_hold_seconds"),
                REGIME_FLIP_MIN_HOLD_SECONDS,
            )
            min_loss_roi = _f(
                state.get("regime_flip_min_loss_roi"), REGIME_FLIP_MIN_LOSS_ROI
            )
            if (age_s < 0 or age_s >= min_hold_s) and roi <= min_loss_roi:
                return {
                    "action": ACTION_HOLD,
                    "target_sl_roi": None,
                    "confidence": 0.90,
                    "reasoning": (
                        f"{state.get('flip_reason') or 'confirmed regime flip'} at "
                        f"{roi:+.2f}% ROI; automated market close disabled — the "
                        "exchange-native 8% SL / 12% TP1 remain in control"
                    ),
                    "regime_flipped": True,
                }
            return {
                "action": ACTION_HOLD,
                "target_sl_roi": None,
                "confidence": 0.65,
                "reasoning": (
                    f"{state.get('flip_reason') or 'early regime-flip signal'}; "
                    f"holding inside confirmation buffer (age={age_s:.0f}s, "
                    f"ROI={roi:+.2f}%)"
                ),
                "regime_flipped": True,
            }
        peak_roi = max(_f(state.get("peak_roi_pct"), roi), roi)
        if peak_roi < BREAKEVEN_ARM_ROI:
            return {
                "action": ACTION_HOLD,
                "target_sl_roi": None,
                "confidence": 0.60,
                "reasoning": (
                    f"{state.get('flip_reason') or 'regime flip'} at {roi:+.2f}% ROI; "
                    f"peak {peak_roi:+.2f}% < +{BREAKEVEN_ARM_ROI:.1f}% — "
                    "not locking breakeven before the target arm"
                ),
                "regime_flipped": True,
            }
        return {
            "action": ACTION_TIGHTEN_BREAKEVEN,
            "target_sl_roi": BREAKEVEN_TARGET_ROI,
            "confidence": 0.85,
            "reasoning": (
                f"{state.get('flip_reason') or 'confirmed regime flip'}; "
                f"exchange SL moved to fee-covered +{BREAKEVEN_TARGET_ROI * 100:.1f}% ROI"
            ),
            "regime_flipped": True,
        }

    if hunt:
        if (
            current_sl_roi is not None
            and current_sl_roi <= ANTI_HUNT_TARGET_ROI + 0.1
        ):
            return {
                "action": ACTION_HOLD,
                "target_sl_roi": None,
                "confidence": 0.70,
                "reasoning": (
                    f"{state.get('hunt_reason')}; SL already at "
                    f"{current_sl_roi:+.2f}% ROI (hard cap 10.0% ROI MAX)"
                ),
                "regime_flipped": False,
            }
        return {
            "action": ACTION_WIDEN_SL,
            "target_sl_roi": MAX_DYNAMIC_SL_ROI,
            "confidence": 0.76,
            "reasoning": (
                f"{state.get('hunt_reason')}; pump/dump wick with intact trend — "
                "deterministic widen within the ATR cap (LLM unavailable)"
            ),
            "regime_flipped": False,
        }

    if roi <= -(_policy_sl_cap_fraction() * 100.0):
        return {
            "action": ACTION_HOLD,
            "target_sl_roi": None,
            "confidence": 0.95,
            "reasoning": (
                f"ROI {roi:+.2f}% breached the 8.0% ROI envelope; automated market "
                "close disabled — exchange-native SL is the exit"
            ),
            "regime_flipped": False,
        }

    return {
        "action": ACTION_HOLD,
        "target_sl_roi": None,
        "confidence": 0.55,
        "reasoning": (
            f"ROI {roi:+.2f}% in danger zone but no confirmed sweep or regime "
            f"flip for {side}; holding the protected stop"
        ),
        "regime_flipped": False,
    }


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------


def create_guardian_graph(
    *,
    gateway: GuardianGateway,
    settings: Any | None = None,
    telegram_service: Any | None = None,
    state_path: Path | str | None = None,
    llm: Any | None = None,
    ai_enabled: bool = True,
    on_action: Callable[[dict[str, Any]], Any] | None = None,
) -> StateGraph:
    """Build the uncompiled guardian ``StateGraph``.

    ``gateway`` is closed over by the nodes (instead of living inside state) so
    every checkpoint remains JSON serialisable.  ``llm`` can be injected for
    tests; production resolves the official DeepSeek ``ChatOpenAI`` client.
    """

    resolved_llm = llm

    def _get_settings() -> Any:
        if settings is not None:
            return settings
        from config.settings import get_settings

        return get_settings()

    def _get_llm() -> Any | None:
        nonlocal resolved_llm
        if resolved_llm is not None:
            return resolved_llm
        if not ai_enabled:
            return None
        cfg = _get_settings()
        api_key = str(getattr(cfg, "deepseek_api_key", "") or "").strip()
        if not api_key:
            return None
        try:
            if ChatOpenAI is None:
                return None

            resolved_llm = build_chat_model(
                api_key=api_key,
                api_base=str(
                    getattr(cfg, "deepseek_api_base", "") or DEFAULT_DEEPSEEK_API_BASE
                ).strip(),
                model=str(
                    getattr(cfg, "deepseek_model", "") or DEFAULT_DEEPSEEK_MODEL
                ).strip(),
                max_tokens=int(
                    getattr(cfg, "guardian_ai_max_tokens", 80) or 80
                ),
                timeout=DEEPSEEK_TIMEOUT_SECONDS,
                client_cls=ChatOpenAI,
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("guardian graph ChatOpenAI init failed: %s", exc)
            return None
        return resolved_llm

    async def inspect_live_position_node(state: GuardianState) -> dict[str, Any]:
        """Pull live position telemetry + 1m/5m/15m structure."""
        from services.live_position_guardian import (
            LivePosition,
            build_timeframe_snapshot,
            ccxt_symbol,
            compute_roi_pct,
            detect_regime_flip,
            detect_stop_hunt,
        )

        errors: list[str] = list(state.get("errors") or [])
        raw_position = dict(state.get("position") or {})
        try:
            pos = LivePosition.from_raw(raw_position)
        except Exception as exc:
            errors.append(f"invalid_position: {exc}")
            return {"errors": errors, "route": "end", "zone": "INVALID"}

        side = pos.side
        entry = pos.entry_price
        mark = pos.mark_price or entry
        leverage = pos.leverage or 1.0
        roi = compute_roi_pct(entry, mark, side, leverage)

        # Verified market cap for the atomic flip gate. Comes from the position
        # payload when the receiver already carries it, otherwise from the
        # shared CoinGecko cache. Unverifiable (<=0) blocks the flip.
        market_cap_usd = _f(raw_position.get("market_cap_usd"))
        if market_cap_usd <= 0:
            try:
                from services.coin_universe_service import MarketCapProvider

                market_cap_usd = _f(
                    MarketCapProvider().get_market_cap(pos.symbol)
                )
            except Exception as cap_err:
                logger.debug("guardian market cap resolve failed: %s", cap_err)
                market_cap_usd = 0.0

        sl_roi = (
            compute_roi_pct(entry, pos.current_sl, side, leverage)
            if pos.current_sl > 0
            else None
        )
        current_tp = _f(
            raw_position.get("current_tp")
            or raw_position.get("tp1")
            or raw_position.get("take_profit")
        )

        symbol = ccxt_symbol(pos.symbol, pos.broker)
        raw_1m, raw_5m, raw_15m = await asyncio.gather(
            gateway.fetch_ohlcv(symbol, "1m", 90),
            gateway.fetch_ohlcv(symbol, "5m", 120),
            gateway.fetch_ohlcv(symbol, "15m", 120),
            return_exceptions=True,
        )
        candles: dict[str, list[list[float]]] = {}
        for tf, raw in (("1m", raw_1m), ("5m", raw_5m), ("15m", raw_15m)):
            if isinstance(raw, Exception):
                errors.append(f"ohlcv_{tf}: {raw}")
                candles[tf] = []
            else:
                candles[tf] = raw if isinstance(raw, list) else []

        snapshots: dict[str, Any] = {}
        for tf in ("1m", "5m", "15m"):
            snap = build_timeframe_snapshot(candles.get(tf), tf)
            if snap is not None:
                snapshots[tf] = snap

        snap1 = snapshots.get("1m")
        snap5 = snapshots.get("5m")
        snap15 = snapshots.get("15m")

        timeframes: dict[str, dict[str, Any]] = {}
        wick_ratios: dict[str, dict[str, float]] = {}
        atr: dict[str, float] = {}
        ema20: dict[str, float] = {}
        ema50: dict[str, float] = {}
        structure: dict[str, dict[str, Any]] = {}
        bos: dict[str, str] = {}
        choch: dict[str, str] = {}
        for tf, snap in snapshots.items():
            timeframes[tf] = snap.to_dict()
            wick_ratios[tf] = {
                "upper": round(snap.upper_wick_ratio, 4),
                "lower": round(snap.lower_wick_ratio, 4),
            }
            atr[tf] = round(snap.atr, 8)
            ema20[tf] = round(snap.ema20, 8)
            ema50[tf] = round(snap.ema50, 8)
            bos[tf] = snap.bos
            is_long = side in {"LONG", "BUY"}
            against = (
                snap.bos == "bearish" if is_long else snap.bos == "bullish"
            )
            choch[tf] = (
                f"{snap.bos}_choch_against_position" if against else "none"
            )
            structure[tf] = {
                "bos": snap.bos,
                "choch": choch[tf],
                "bias": snap.bias,
                "ema20_slope_pct": round(snap.ema20_slope, 4),
                "ema50_slope_pct": round(snap.ema50_slope, 4),
                "adx": round(snap.adx, 2),
                "rsi": round(snap.rsi, 2),
                "swing_high": round(snap.swing_high, 8),
                "swing_low": round(snap.swing_low, 8),
                "volume_ratio": round(snap.volume_ratio, 3),
            }

        if snap15 is not None and snap15.ema20 > 0 and snap15.ema50 > 0:
            if snap15.ema20 > snap15.ema50:
                htf_trend = "bullish"
            elif snap15.ema20 < snap15.ema50:
                htf_trend = "bearish"
            else:
                htf_trend = "neutral"
        else:
            htf_trend = "neutral"

        hunt, hunt_reason = detect_stop_hunt(side, snap5, snap15)
        flip, flip_reason = detect_regime_flip(side, snap5, snap15)

        # Fast 15m structural reversal: a closed 15m candle reclaiming/losing
        # EMA20 with a fresh BOS against the position. This is the trigger that
        # must never be ignored while a losing position bleeds.
        flip_15m = False
        flip_15m_reason = ""
        if snap15 is not None and snap15.ema20 > 0:
            bias5 = str(getattr(snap5, "bias", "neutral")) if snap5 is not None else "neutral"
            if str(side).upper() not in {"LONG", "BUY"}:
                if snap15.close > snap15.ema20 and (
                    snap15.bos == "bullish" or bias5 == "bullish"
                ):
                    flip_15m = True
                    flip_15m_reason = (
                        f"15m closed {snap15.close:.8g} above EMA20 "
                        f"{snap15.ema20:.8g} with bullish BOS/5m structure against SHORT"
                    )
            else:
                if snap15.close < snap15.ema20 and (
                    snap15.bos == "bearish" or bias5 == "bearish"
                ):
                    flip_15m = True
                    flip_15m_reason = (
                        f"15m closed {snap15.close:.8g} below EMA20 "
                        f"{snap15.ema20:.8g} with bearish BOS/5m structure against LONG"
                    )
        if flip_15m and not flip:
            flip = True
            flip_reason = flip_15m_reason

        return {
            "thread_key": (
                f"guardian:demo:{pos.broker}:{pos.symbol}:{pos.side}"
                if pos.mode == "demo"
                else f"guardian:{pos.broker}:{pos.symbol}:{pos.side}"
            ),
            "position_key": pos.key,
            "mode": pos.mode,
            "timestamp_utc": _utc_now_iso(),
            "broker": pos.broker,
            "symbol": pos.symbol,
            "side": side,
            "qty": pos.qty,
            "entry_price": entry,
            "mark_price": mark,
            "unrealized_roi": round(roi, 6),
            "leverage": leverage,
            "current_sl": pos.current_sl,
            "current_sl_roi": round(sl_roi, 4) if sl_roi is not None else None,
            "current_tp": current_tp,
            "tp_count": pos.tp_count,
            "tick_size": pos.tick_size,
            "candles": candles,
            "timeframes": timeframes,
            "wick_ratios": wick_ratios,
            "atr": atr,
            "ema20": ema20,
            "ema50": ema50,
            "structure": structure,
            "bos": bos,
            "choch": choch,
            "htf_trend": htf_trend,
            "hunt_detected": hunt,
            "hunt_reason": hunt_reason,
            "regime_flipped": flip,
            "flip_reason": flip_reason,
            "regime_flipped_15m": flip_15m,
            "flip_15m_reason": flip_15m_reason,
            "market_cap_usd": market_cap_usd,
            "flip_count_for_symbol_session": flip_count_for(
                pos.broker, pos.symbol
            ),
            "flip_decision": "",
            "flip_result": {},
            "errors": errors,
            # Clear transient decision/execution fields so a checkpointed
            # thread can never leak a previous tick's action into this one.
            "zone": "",
            "route": "",
            "needs_ai": False,
            "action": "",
            "target_sl_roi": None,
            "confidence": 0.0,
            "reasoning": "",
            "regime_flip_confirmed": False,
            "ai_used": False,
            "ai_fallback": False,
            "ai_error": "",
            "old_sl_price": 0.0,
            "old_sl_roi": None,
            "new_sl_price": None,
            "new_sl_roi": None,
            "executed": False,
            "skipped": False,
            "notify": False,
            "notified": False,
            "execution_result": {},
            "action_row": {},
        }

    async def classify_risk_and_regime_node(state: GuardianState) -> dict[str, Any]:
        """Deterministic telemetry & trigger router (no LLM)."""
        current_sl = _f(state.get("current_sl"))
        tp_count = int(_f(state.get("tp_count")))
        roi = _f(state.get("unrealized_roi"))
        flip = bool(state.get("regime_flipped"))
        flip_15m = bool(state.get("regime_flipped_15m"))
        hunt = bool(state.get("hunt_detected"))
        hunt_reason = str(state.get("hunt_reason") or "")
        flip_reason = str(state.get("flip_reason") or "")
        flip_15m_reason = str(state.get("flip_15m_reason") or flip_reason)

        # 0. NON-NEGOTIABLE 60-SECOND HARD TIMEOUT.  This must run before every
        # other rule (including naked-position protection and AI escalation):
        # no open position may ever be held longer than 60s, in profit or loss.
        try:
            from services.strategy_brain_db import (
                MAX_POSITION_HOLD_60S_EXIT,
                evaluate_hold_cap_exit,
            )

            _hard_cfg = _get_settings()
            _hard = evaluate_hold_cap_exit(
                age_seconds=_f(state.get("position_age_seconds"), 0.0),
                roi_pct=roi,
                pnl_usdt=_f(
                    (state.get("position") or {}).get("unrealized_pnl")
                    if isinstance(state.get("position"), dict)
                    else state.get("unrealized_pnl"),
                    0.0,
                ),
                max_hold_seconds=float(
                    getattr(_hard_cfg, "guardian_max_hold_seconds", 60.0) or 60.0
                ),
            )
            if _hard.get("triggered") and _hard.get("rule") == "max_hold_hard_close":
                return {
                    "zone": MAX_POSITION_HOLD_60S_EXIT,
                    "route": "execute",
                    "needs_ai": False,
                    "action": ACTION_MAX_1H_POSITIVE_EXIT,
                    "target_sl_roi": None,
                    "confidence": 1.0,
                    "reasoning": str(_hard.get("reason") or MAX_POSITION_HOLD_60S_EXIT)[:500],
                    "regime_flip_confirmed": flip,
                    "badge": f"⏱️ 60s Hard Cap | Instant close at {roi:+.2f}% ROI",
                }
        except Exception as _hard_exc:
            logger.debug("hard 60s timeout evaluation skipped: %s", _hard_exc)

        # 0b. Pump/dump, opposite signal, or ambiguous LIVE danger: escalate to
        # the DeepSeek Guardian brain. It may atomically FLIP_POSITION, exit on
        # a failed bounce, or hold the protected SL. Routine SL/TP actions are
        # still handled deterministically below with zero LLM cost.
        if _guardian_llm_escalation(state):
            flips = int(_f(state.get("flip_count_for_symbol_session")))
            evidence = (
                hunt_reason
                or flip_15m_reason
                or flip_reason
                or "ambiguous 5m/15m EMA/VWAP/BOS conflict"
            )
            return {
                "zone": "PUMP_DUMP_OPPOSITE_ESCALATION",
                "route": "ai",
                "needs_ai": True,
                "action": (
                    ACTION_FLIP_POSITION
                    if (flip or flip_15m or hunt)
                    else ACTION_HOLD
                ),
                "target_sl_roi": None,
                "confidence": 0.75,
                "reasoning": (
                    f"LIVE escalation: {evidence} | ROI={roi:+.2f}% | "
                    f"flips={flips}/{MAX_FLIPS_PER_SYMBOL}"
                ),
                "regime_flip_confirmed": bool(flip or flip_15m),
                "badge": "🚨 Guardian Escalation | DeepSeek reversal review",
            }

        # 1. Hard risk cut: never let a LIVE position bleed past the cap.
        if roi <= -(_policy_sl_cap_fraction() * 100.0):
            return {
                "zone": "HARD_RISK_CUT",
                "route": "execute",
                "needs_ai": False,
                "action": ACTION_HOLD,
                "target_sl_roi": None,
                "confidence": 1.0,
                "reasoning": (
                    f"ROI {roi:+.2f}% breached the {MAX_DYNAMIC_SL_ROI * 100:.1f}% "
                    "envelope; automated market close disabled — exchange SL is the exit"
                ),
                "regime_flip_confirmed": flip,
                "badge": f"🛡️ Exchange SL Exit | {roi:+.2f}% ROI",
            }

        # 1b. Profitable position with no exchange-side TP at all: take profit
        # now rather than letting a winner retrace all the way to breakeven.
        if roi >= 3.5 and tp_count < 1:
            return {
                "zone": "PROFIT_TAKE_NO_TP",
                "route": "execute",
                "needs_ai": False,
                "action": ACTION_ATTACH_MISSING_SL,
                "target_sl_roi": INITIAL_SL_ROI_FRACTION,
                "confidence": 1.0,
                "reasoning": (
                    f"ROI {roi:+.2f}% but no exchange-side TP1; attaching native "
                    "SL + single 100% TP1 instead of a market close"
                ),
                "regime_flip_confirmed": flip,
                "badge": "🛡️ Native SL + TP1 attached | No market close",
            }

        # 2. Regime flip while in profit: snap the exchange SL behind price.
        if (flip or flip_15m) and roi >= FLIP_PROFIT_ROI:
            return {
                "zone": "FLIP_PROFIT_LOCK",
                "route": "execute",
                "needs_ai": False,
                "action": ACTION_TIGHTEN_BREAKEVEN,
                "target_sl_roi": FLIP_PROFIT_SL_ROI,
                "confidence": 0.98,
                "reasoning": (
                    f"regime flip while {roi:+.2f}% in profit; snapping exchange SL "
                    f"to +{FLIP_PROFIT_SL_ROI * 100:.1f}% ROI (no market close)"
                ),
                "regime_flip_confirmed": True,
                "badge": f"🛡️ Flip Profit Lock | SL +{FLIP_PROFIT_SL_ROI * 100:.1f}% ROI",
            }

        # 2a. Atomic position flip / reversal: a confirmed 15m structural regime
        #     flip against a LIVE losing position is atomically reversed (close
        #     losing side -> open the opposite side) instead of being held to the
        #     exchange SL. Gated by MAX_FLIPS_PER_SYMBOL, a 10-minute minimum
        #     hold guard, and the >$500M market-cap universe.
        if flip_15m and roi < 0 and str(state.get("mode") or "live").strip().lower() == "live":
            flips = int(_f(state.get("flip_count_for_symbol_session")))
            mc = _f(state.get("market_cap_usd"))
            age_flip_s = _f(state.get("position_age_seconds"), -1.0)
            flips_ok = flips < MAX_FLIPS_PER_SYMBOL
            cap_ok = mc > MIN_MARKET_CAP_USD
            hold_ok = age_flip_s < 0 or age_flip_s >= FLIP_MIN_HOLD_SECONDS
            if flips_ok and cap_ok and hold_ok:
                emergency = _llm_emergency_allowed(state)
                return {
                    "zone": REGIME_FLIP_REVERSAL,
                    "route": "ai" if emergency else "flip",
                    "needs_ai": emergency,
                    "action": ACTION_FLIP_POSITION,
                    "target_sl_roi": None,
                    "confidence": 0.9,
                    "reasoning": (
                        f"{flip_15m_reason or 'confirmed 15m regime flip'} — "
                        f"atomic reversal candidate (flip {flips + 1}/{MAX_FLIPS_PER_SYMBOL}, "
                        f"age={age_flip_s:.0f}s)"
                    ),
                    "regime_flip_confirmed": True,
                    "badge": "🔄 Regime Flip Reversal | Atomic position flip",
                }

        # 2. Confirmed 5m/15m structural reversal against a losing position.
        #    Confirmation buffer: do not cut on the same 15m candle that was
        #    already known before entry, and do not fee-burn on <1.5% noise.
        if (flip or flip_15m) and roi < 0:
            age_s = _f(state.get("position_age_seconds"), -1.0)
            min_hold_s = _f(
                state.get("regime_flip_min_hold_seconds"),
                REGIME_FLIP_MIN_HOLD_SECONDS,
            )
            min_loss_roi = _f(
                state.get("regime_flip_min_loss_roi"), REGIME_FLIP_MIN_LOSS_ROI
            )
            # Confirmed flip in the -4.0%..-8.8% drawdown band: tighten the
            # exchange SL from 8.8% to 6.5% instead of an automated close.
            if FLIP_DRAWDOWN_MIN_ROI <= roi <= FLIP_DRAWDOWN_MAX_ROI:
                return {
                    "zone": "FLIP_DRAWDOWN_TIGHTEN",
                    "route": "execute",
                    "needs_ai": False,
                    "action": ACTION_TIGHTEN_LOSS_SL,
                    "target_sl_roi": FLIP_TIGHTEN_SL_ROI,
                    "confidence": 0.95,
                    "reasoning": (
                        f"confirmed {(flip_15m_reason if flip_15m else flip_reason) or 'regime flip'} "
                        f"at {roi:+.2f}% ROI; tightening exchange SL 8.8% -> 6.5% ROI"
                    ),
                    "regime_flip_confirmed": True,
                    "badge": "🛡️ Flip Defense | SL tightened to 6.5% ROI",
                }
            age_ok = (
                age_s < 0
                or age_s >= min_hold_s
                or (roi <= EARLY_FLIP_MIN_LOSS_ROI and flip_15m)
            )
            loss_ok = roi <= min_loss_roi
            reason_txt = flip_15m_reason if flip_15m else flip_reason
            if not (age_ok and loss_ok):
                return {
                    "zone": "REGIME_FLIP_BUFFER",
                    "route": "end",
                    "needs_ai": False,
                    "action": ACTION_HOLD,
                    "target_sl_roi": None,
                    "confidence": 0.8,
                    "reasoning": (
                        f"{reason_txt or 'early regime-flip signal'} suppressed by "
                        f"confirmation buffer (age={age_s:.0f}s/required {min_hold_s:.0f}s, "
                        f"ROI={roi:+.2f}%/required <= {min_loss_roi:+.2f}%)"
                    ),
                    "regime_flip_confirmed": True,
                    "badge": "🛡️ Flip Buffer | Waiting for full 15m candle / loss threshold",
                }
            return {
                "zone": "REGIME_FLIP_CUT",
                "route": "execute",
                "needs_ai": False,
                "action": ACTION_HOLD,
                "target_sl_roi": None,
                "confidence": 1.0,
                "reasoning": (
                    f"{reason_txt or 'confirmed 5m/15m regime flip'} at {roi:+.2f}% ROI "
                    f"after {age_s:.0f}s; automated market close disabled — the "
                    "exchange-native 8% SL / 12% TP1 remain in control"
                ),
                "regime_flip_confirmed": True,
                "badge": f"🛡️ Regime Flip | Exchange SL/TP Only",
            }

        # 2b. Flip while still in profit: lock breakeven+fees immediately.
        if (flip or flip_15m) and roi >= 0:
            _age_s = _f(state.get("position_age_seconds"), -1.0)
            _min_hold_s = _f(
                state.get("regime_flip_min_hold_seconds"),
                REGIME_FLIP_MIN_HOLD_SECONDS,
            )
            if _age_s >= 0 and _age_s < _min_hold_s:
                # Let the initial noise/spread settle; profit-ratchet rules below
                # still protect winners at +8%/+10%.
                pass
            else:
                peak_roi = max(_f(state.get("peak_roi_pct"), roi), roi)
                if peak_roi >= BREAKEVEN_ARM_ROI:
                    action = ACTION_TIGHTEN_BREAKEVEN
                    target = BREAKEVEN_TARGET_ROI
                    reason_txt = flip_15m_reason if flip_15m else flip_reason
                    return {
                        "zone": "REGIME_FLIP_BREAKEVEN",
                        "route": "execute",
                        "needs_ai": False,
                        "action": action,
                        "target_sl_roi": target,
                        "confidence": 1.0,
                        "reasoning": (
                            f"{reason_txt or 'confirmed 5m/15m regime flip'}; locking the "
                            f"{roi:+.2f}% profit at breakeven+fees before the reversal extends"
                        ),
                        "regime_flip_confirmed": True,
                        "badge": "⚠️ Regime Flip | Profit locked at +0.5% ROI",
                    }

        # 2c. Pure stop-hunt wick with intact higher-timeframe structure:
        #     let DeepSeek/deterministic fallback widen to the ATR hard cap,
        #     but never during a confirmed regime flip (handled above).
        if hunt and not (flip or flip_15m):
            current_sl_roi_val = state.get("current_sl_roi")
            if (
                current_sl_roi_val is not None
                and float(current_sl_roi_val) <= ANTI_HUNT_TARGET_ROI + 0.1
            ):
                return {
                    "zone": "ANTI_HUNT_ACTIVE",
                    "route": "end",
                    "needs_ai": False,
                    "action": ACTION_HOLD,
                    "target_sl_roi": None,
                    "confidence": 0.8,
                    "reasoning": (
                        f"{hunt_reason}; SL already at "
                        f"{float(current_sl_roi_val):+.2f}% ROI (hard cap "
                        f"{MAX_DYNAMIC_SL_ROI * 100:.1f}%)"
                    ),
                    "regime_flip_confirmed": False,
                    "badge": "🛡️ Anti-Hunt Active | SL already widened",
                }
            emergency = _llm_emergency_allowed(state)
            if emergency:
                return {
                    "zone": "ANTI_HUNT",
                    "route": "ai",
                    "needs_ai": True,
                    "action": ACTION_NONE,
                    "target_sl_roi": MAX_DYNAMIC_SL_ROI,
                    "confidence": 0.7,
                    "reasoning": (
                        f"{hunt_reason}; ambiguous stop-hunt / reversal deadlock "
                        "at <= -6% ROI — emergency LLM arbitration (600s cooldown)"
                    ),
                    "regime_flip_confirmed": False,
                    "badge": "🛡️ Anti-Hunt | Emergency arbitration",
                }
            return {
                "zone": "ANTI_HUNT",
                "route": "execute",
                "needs_ai": False,
                "action": ACTION_WIDEN_SL,
                "target_sl_roi": MAX_DYNAMIC_SL_ROI,
                "confidence": 0.8,
                "reasoning": (
                    f"{hunt_reason}; pure intrabar wick sweep with intact "
                    "5m/15m trend — deterministic widen within the ATR SL cap"
                ),
                "regime_flip_confirmed": False,
                "badge": "🛡️ Anti-Hunt | Deterministic widen",
            }

        # 3. Naked / orphaned position always wins. When native TP orders are disabled,
        # only missing protective SL counts as naked.
        _disable_native_tp = (
            os.getenv("DISABLE_NATIVE_TP_ORDERS", "true").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if current_sl <= 0 or ((not _disable_native_tp) and tp_count < 1):
            action = ACTION_ATTACH_MISSING_SL
            return {
                "zone": "NAKED",
                "route": "execute",
                "needs_ai": False,
                "action": action,
                "target_sl_roi": INITIAL_SL_ROI_FRACTION,
                "confidence": 1.0,
                "reasoning": (
                    f"naked live position (SL={current_sl:.8g}); "
                    "attaching protective native SL only"
                    if _disable_native_tp
                    else f"naked live position (SL={current_sl:.8g}, TPs={tp_count}); "
                    "attaching native SL + single 100% TP1 immediately"
                ),
                "regime_flip_confirmed": flip,
                "badge": _badge_for(action, {**state, "target_sl_roi": INITIAL_SL_ROI_FRACTION}),
            }

        # PnL/ROI/multi-stage exits are disabled when unconditional 30s time exit
        # is active; only protective SL management remains below.
        _unconditional_30s_only = True
        _max_dd_roi = abs(float(os.getenv("GUARDIAN_MAX_DRAWDOWN_EXIT_ROI", "15.0") or 15.0))
        if (not _unconditional_30s_only) and roi <= -_max_dd_roi:
            return {
                "zone": "MAX_DRAWDOWN_HARD_EXIT",
                "route": "execute",
                "needs_ai": False,
                "action": ACTION_MAX_DRAWDOWN_EXIT,
                "target_sl_roi": None,
                "confidence": 1.0,
                "reasoning": (
                    f"MAX_DRAWDOWN_HARD_EXIT | ROI {roi:+.2f}% <= -{_max_dd_roi:.1f}% hard floor; "
                    "closing immediately (reduce_only=True)"
                ),
                "regime_flip_confirmed": flip,
                "badge": _badge_for(ACTION_MAX_DRAWDOWN_EXIT, state),
            }

        # 1a-1. Hard hold-time caps (standard scalping envelope: 5-30m normal
        # target, unbreakable 60m ceiling).  Deterministic, zero LLM tokens,
        # checked on every 1s guardian tick for LIVE and DEMO alike.
        #   * >= 25m stagnation with any positive ROI -> instant close.
        #   * >= 60m hard cap: positive -> instant close; negative -> arm the
        #     fee-covered breakeven hunt guard (never a manual loss close).
        try:
            from services.strategy_brain_db import evaluate_hold_cap_exit

            _hc_pos = state.get("position") if isinstance(state.get("position"), dict) else {}
            _hc_raw_pnl = _hc_pos.get("unrealized_pnl")
            if _hc_raw_pnl is None:
                _hc_raw_pnl = state.get("unrealized_pnl")
            if _hc_raw_pnl is not None:
                _hc_pnl = _f(_hc_raw_pnl, 0.0)
            else:
                _hc_margin_est = _f(_hc_pos.get("margin_usdt"), 20.0)
                _hc_pnl = (roi / 100.0) * _hc_margin_est
            _hc_cfg = _get_settings()
            _hc = evaluate_hold_cap_exit(
                age_seconds=_f(state.get("position_age_seconds"), 0.0),
                roi_pct=roi,
                pnl_usdt=_hc_pnl,
                current_sl_roi=state.get("current_sl_roi"),
                stagnation_seconds=float(
                    getattr(_hc_cfg, "guardian_stagnation_exit_seconds", 1500.0) or 1500.0
                ),
                max_hold_seconds=float(
                    getattr(_hc_cfg, "guardian_max_hold_seconds", 60.0) or 60.0
                ),
                min_roi_pct=float(
                    getattr(_hc_cfg, "guardian_instant_exit_min_roi_pct", 0.01) or 0.01
                ),
            )
            if (not _unconditional_30s_only) and _hc.get("triggered"):
                _hc_rule = str(_hc.get("rule") or "")
                if _hc_rule in {"max_hold_hard_close", "max_1h_positive"}:
                    _hc_action = ACTION_MAX_1H_POSITIVE_EXIT
                elif _hc_rule == "stagnation_positive":
                    _hc_action = ACTION_SCALP_CONSOLIDATION_EXIT
                elif _hc_rule == "max_1h_breakeven_arm":
                    _hc_action = ACTION_TIGHTEN_BREAKEVEN
                else:  # max_1h_guard_hold
                    _hc_action = ACTION_HOLD
                return {
                    "zone": str(_hc.get("zone") or "HOLD_CAP"),
                    "route": "end" if _hc_action == ACTION_HOLD else "execute",
                    "needs_ai": False,
                    "action": _hc_action,
                    "target_sl_roi": _hc.get("sl_target_roi"),
                    "confidence": 1.0 if _hc_action != ACTION_HOLD else 0.9,
                    "reasoning": str(_hc.get("reason") or _hc_action)[:500],
                    "regime_flip_confirmed": flip,
                    "badge": _badge_for(_hc_action, state),
                }
        except Exception as _hc_exc:
            logger.debug("hold-cap evaluation skipped: %s", _hc_exc)

        # 1b. Strategy Brain Timed Positive-PnL Exit Guard (dual AND: elapsed >= threshold AND pnl > 0)
        try:
            from services.strategy_brain_db import (
                evaluate_timed_positive_pnl_exit,
                get_strategy_brain_db,
            )

            _brain_snap = get_strategy_brain_db().get_brain_snapshot()
            _active_sid = str(_brain_snap.get("active_strategy_id") or "")
            _active_cfg = ((_brain_snap.get("active_strategy") or {}).get("config")) or {}
            if (not _unconditional_30s_only) and _active_cfg.get("timed_positive_exit_enabled"):
                _pos_dict = state.get("position") if isinstance(state.get("position"), dict) else {}
                _elapsed_min = max(0.0, _f(state.get("position_age_seconds"), 0.0) / 60.0)
                _raw_pnl = _pos_dict.get("unrealized_pnl")
                if _raw_pnl is None:
                    _raw_pnl = state.get("unrealized_pnl")
                if _raw_pnl is not None:
                    _pnl_usdt = _f(_raw_pnl, 0.0)
                else:
                    _margin_est = _f(_pos_dict.get("margin_usdt") or _active_cfg.get("margin_usdt"), 20.0)
                    _pnl_usdt = (roi / 100.0) * _margin_est
                _tpe = evaluate_timed_positive_pnl_exit(
                    strategy_config=_active_cfg,
                    elapsed_minutes=_elapsed_min,
                    pnl_usdt=_pnl_usdt,
                    broker=str(state.get("broker") or _pos_dict.get("broker") or ""),
                    symbol=str(state.get("symbol") or _pos_dict.get("symbol") or ""),
                    strategy_id=_active_sid or "strategy_b",
                )
                if _tpe.get("triggered"):
                    return {
                        "zone": "TIMED_POSITIVE_PNL_EXIT",
                        "route": "execute",
                        "needs_ai": False,
                        "action": ACTION_TIMED_POSITIVE_EXIT,
                        "target_sl_roi": None,
                        "confidence": 1.0,
                        "reasoning": (
                            f"TIMED_POSITIVE_PNL_EXIT | Strategy={_active_sid or 'strategy_b'} | "
                            f"Held={_elapsed_min:.1f}m | PnL=+{_pnl_usdt:.4f} USDT"
                        ),
                        "regime_flip_confirmed": flip,
                        "badge": _badge_for(ACTION_TIMED_POSITIVE_EXIT, state),
                    }
        except Exception:
            pass

        # 2. Profit ratchet at +8.5% ROI: trail the exchange SL to +4.0% ROI.
        if roi >= PROFIT_LOCK_TRIGGER_ROI:
            action = ACTION_RATCHET_PROFIT
            target = RATCHET_TARGET_ROI
            return {
                "zone": "PROFIT_RATCHET",
                "route": "execute",
                "needs_ai": False,
                "action": action,
                "target_sl_roi": target,
                "confidence": 0.95,
                "reasoning": (
                    f"ROI {roi:+.2f}% >= +{PROFIT_LOCK_TRIGGER_ROI:.1f}%; "
                    f"ratcheting exchange SL to +{target * 100:.0f}% ROI (TP1 stays)"
                ),
                "regime_flip_confirmed": flip,
                "badge": _badge_for(action, {**state, "target_sl_roi": target}),
            }

        # 2a. Fee-covered breakeven at +5.0% ROI: move the exchange SL to
        # +0.6% ROI (not a market close) and leave the single TP1 active.
        if roi >= BREAKEVEN_ARM_ROI:
            _sl_roi_now = state.get("current_sl_roi")
            try:
                _sl_roi_num = float(_sl_roi_now) if _sl_roi_now is not None else None
            except (TypeError, ValueError):
                _sl_roi_num = None
            if _sl_roi_num is None or _sl_roi_num < (BREAKEVEN_TARGET_ROI * 100.0 - 0.05):
                return {
                    "zone": "BREAKEVEN_LOCK",
                    "route": "execute",
                    "needs_ai": False,
                    "action": ACTION_TIGHTEN_BREAKEVEN,
                    "target_sl_roi": BREAKEVEN_TARGET_ROI,
                    "confidence": 0.95,
                    "reasoning": (
                        f"ROI {roi:+.2f}% >= +{BREAKEVEN_ARM_ROI:.1f}%; moving exchange "
                        f"SL to fee-covered +{BREAKEVEN_TARGET_ROI * 100:.1f}% ROI "
                        "(single TP1 remains, no market close)"
                    ),
                    "regime_flip_confirmed": flip,
                    "badge": _badge_for(
                        ACTION_TIGHTEN_BREAKEVEN,
                        {**state, "target_sl_roi": BREAKEVEN_TARGET_ROI},
                    ),
                }

        # 3. Overwide legacy exchange SL: tighten it into the 10.0% hard cap now.
        current_sl_roi = state.get("current_sl_roi")
        if (
            current_sl_roi is not None
            and float(current_sl_roi) < -(_policy_sl_cap_fraction() * 100.0) - 0.01
        ):
            action = ACTION_RESTORE_SL
            target = INITIAL_SL_ROI_FRACTION if roi > -6.0 else MAX_DYNAMIC_SL_ROI
            return {
                "zone": "OVERWIDE_SL_TIGHTEN",
                "route": "execute",
                "needs_ai": False,
                "action": action,
                "target_sl_roi": target,
                "confidence": 1.0,
                "reasoning": (
                    f"exchange SL at {float(current_sl_roi):+.2f}% ROI exceeds the "
                    f"{MAX_DYNAMIC_SL_ROI * 100:.1f}% hard cap; tightening to "
                    f"{target * 100:.1f}% ROI immediately"
                ),
                "regime_flip_confirmed": flip,
                "badge": f"🛡️ Hard SL Cap Enforced | SL → {target * 100:.0f}% ROI MAX",
            }

        # Recovered from the widened envelope -> restore the tighter 6.5% stop.
        # Only touch a stop that is inside the guardian's widened 6.5%-7.5%
        # band; a legacy venue/system stop is handled above.
        if (
            current_sl_roi is not None
            and (RESTORE_SL_ROI - 0.5) >= float(current_sl_roi) >= (ANTI_HUNT_SECOND_TARGET_ROI - 0.5)
            and roi > -4.0
        ):
            action = ACTION_RESTORE_SL
            target = abs(RESTORE_SL_ROI) / 100.0
            return {
                "zone": "RECOVERED",
                "route": "execute",
                "needs_ai": False,
                "action": action,
                "target_sl_roi": target,
                "confidence": 0.95,
                "reasoning": (
                    f"ROI recovered to {roi:+.2f}%; restoring the tighter "
                    f"6.5% ROI stop from {float(current_sl_roi):+.2f}%"
                ),
                "regime_flip_confirmed": False,
                "badge": _badge_for(action, {**state, "target_sl_roi": target}),
            }

        # 4. Danger without a confirmed flip: keep the fixed ATR stop. Only a
        # genuine ambiguous deadlock (<= -6% + conflicting 15m structure) may
        # ask DeepSeek; otherwise this is deterministic and zero-token.
        if roi <= DANGER_AI_ROI:
            emergency = _llm_emergency_allowed(state)
            return {
                "zone": "DANGER_HOLD",
                "route": "ai" if emergency else "end",
                "needs_ai": emergency,
                "action": ACTION_HOLD,
                "target_sl_roi": None,
                "confidence": 0.8,
                "reasoning": (
                    f"ROI {roi:+.2f}% in danger zone; "
                    + (
                        "ambiguous 15m structure — emergency LLM arbitration"
                        if emergency
                        else "ATR-calibrated stop held fixed (deterministic)"
                    )
                ),
                "regime_flip_confirmed": False,
                "badge": "🛡️ Danger Hold | ATR SL fixed",
            }

        # 5. Healthy envelope.
        return {
            "zone": "HEALTHY",
            "route": "end",
            "needs_ai": False,
            "action": ACTION_NONE,
            "target_sl_roi": None,
            "confidence": 1.0,
            "reasoning": f"ROI {roi:+.2f}% within normal envelope",
            "regime_flip_confirmed": False,
            "badge": "🛡️ Active Tracking | Anti-Hunt SL: 6.5%→7.5% ROI",
        }

    async def langgraph_ai_brain_node(state: GuardianState) -> dict[str, Any]:
        """DeepSeek structured decision node with deterministic fallback."""
        fallback = deterministic_ai_fallback(state)
        # Routine SL/TP actions are handled deterministically by the classifier.
        # The DeepSeek brain is invoked for LIVE pump/dump, opposite signals,
        # and ambiguous danger (cooldown enforced by ai_allowed).
        emergency = _guardian_llm_escalation(state)
        llm = _get_llm() if emergency else None
        if llm is None:
            return {
                **fallback,
                "ai_used": False,
                "ai_fallback": True,
                "reasoning": fallback["reasoning"],
                "badge": _badge_for(fallback["action"], {**state, **fallback}),
            }

        prompt = f"""You are the LIVE perpetual-position Guardian brain. A sudden pump/dump, an opposite directional signal, or an ambiguous 5m/15m regime flip is threatening an open position. Decide whether to reverse it atomically, exit on a failed bounce, or hold the exchange SL.

POSITION: {state.get('broker')} {state.get('symbol')} {state.get('side')}
Entry={_f(state.get('entry_price')):.8g} Mark={_f(state.get('mark_price')):.8g} Lev={_f(state.get('leverage'),1):g}x
Unrealized ROI={_f(state.get('unrealized_roi')):+.2f}% | Current SL={_f(state.get('current_sl')):.8g} ({_f(state.get('current_sl_roi')):+.2f}% ROI)
1m: upperWick={((state.get('wick_ratios') or {}).get('1m') or {}).get('upper', 0):.2f} lowerWick={((state.get('wick_ratios') or {}).get('1m') or {}).get('lower', 0):.2f} ATR={((state.get('atr') or {}).get('1m', 0)):.8g}
5m: close={((state.get('timeframes') or {}).get('5m') or {}).get('close', 0):.8g} ema20={((state.get('timeframes') or {}).get('5m') or {}).get('ema20', 0):.8g} ema50={((state.get('timeframes') or {}).get('5m') or {}).get('ema50', 0):.8g} ADX={((state.get('timeframes') or {}).get('5m') or {}).get('adx', 0):.1f} ATR%={((state.get('timeframes') or {}).get('5m') or {}).get('atr_pct', 0):.2f} upperWick={((state.get('wick_ratios') or {}).get('5m') or {}).get('upper', 0):.2f} lowerWick={((state.get('wick_ratios') or {}).get('5m') or {}).get('lower', 0):.2f} BOS={((state.get('bos') or {}).get('5m', 'none'))} CHOCH={((state.get('choch') or {}).get('5m', 'none'))} bias={((state.get('structure') or {}).get('5m') or {}).get('bias', 'neutral')} vol={((state.get('structure') or {}).get('5m') or {}).get('volume_ratio', 1):.2f}x
15m: close={((state.get('timeframes') or {}).get('15m') or {}).get('close', 0):.8g} ema20={((state.get('timeframes') or {}).get('15m') or {}).get('ema20', 0):.8g} ema50={((state.get('timeframes') or {}).get('15m') or {}).get('ema50', 0):.8g} ADX={((state.get('timeframes') or {}).get('15m') or {}).get('adx', 0):.1f} BOS={((state.get('bos') or {}).get('15m', 'none'))} CHOCH={((state.get('choch') or {}).get('15m', 'none'))} bias={((state.get('structure') or {}).get('15m') or {}).get('bias', 'neutral')}
HTF TREND: {state.get('htf_trend')}
PUMP/DUMP EVIDENCE: {state.get('hunt_reason') or 'none'}
OPPOSITE-SIGNAL / REGIME-FLIP EVIDENCE: {state.get('flip_reason') or state.get('flip_15m_reason') or 'none'}
HARD CAP: target_sl_roi may NEVER exceed {MAX_DYNAMIC_SL_ROI:.3f} ({MAX_DYNAMIC_SL_ROI * 100:.1f}% ROI MAX).
PREFERRED BRACKET: SL 8.8% ROI, TP1 8.0% ROI (close 60%), TP2 12.0% ROI runner (close 40%).
ATOMIC FLIP: choose FLIP_POSITION when the 15m candle has closed through EMA20/EMA50 + VWAP with a BOS/CHOCH against this position. The receiver closes the current side reduce-only, confirms size == 0, then opens the opposite side with a fresh ATR SL and TP1. Cap: MAX_FLIPS_PER_SYMBOL=1 per wave.
EXIT_ON_BOUNCE: choose when a pump/dump or opposite momentum has clearly invalidated the position and the bounce has failed. The receiver closes reduce-only.
HOLD_SL: choose when the move is noise or the exchange-native SL/TP should be left to work.

Choose exactly one:
- FLIP_POSITION: atomic reverse after a confirmed opposite signal / 15m structure flip.
- EXIT_ON_BOUNCE: failed bounce / momentum invalidation; reduce-only market exit.
- HOLD_SL: keep the current stop and let it work.
- WIDEN_SL_TO_10_ROI: pure intrabar liquidity sweep with intact trend; widen only to the ATR cap.
- RESTORE_SL_TO_8_ROI: recovered; restore the tighter 8.8% ROI stop.
- TIGHTEN_TO_BREAKEVEN: ROI >= +{BREAKEVEN_ARM_ROI:.1f}%; move the exchange SL to +{BREAKEVEN_TARGET_ROI * 100:.1f}% ROI.
- RATCHET_PROFIT_SL: ROI >= +{PROFIT_LOCK_TRIGGER_ROI:.1f}%; trail the exchange SL to +{RATCHET_TARGET_ROI * 100:.1f}% ROI.

Respond with EXACT JSON only:
{{"action":"FLIP_POSITION"|"EXIT_ON_BOUNCE"|"HOLD_SL"|"WIDEN_SL_TO_10_ROI"|"RESTORE_SL_TO_8_ROI"|"TIGHTEN_TO_BREAKEVEN"|"RATCHET_PROFIT_SL","target_sl_roi":0.04,"confidence":0.0,"reasoning":"brief","regime_flipped":false}}"""

        try:
            resp = await asyncio.wait_for(
                llm.ainvoke(prompt), timeout=DEEPSEEK_TIMEOUT_SECONDS
            )
            content = getattr(resp, "content", resp)
            parsed = extract_json_object(
                content if isinstance(content, str) else str(content)
            )
            if not parsed:
                raise ValueError("DeepSeek returned no parsable JSON object")
        except asyncio.TimeoutError:
            logger.warning(
                "GUARDIAN_AI_TIMEOUT | %s %s | deterministic fallback",
                state.get("symbol"),
                state.get("side"),
            )
            return {
                **fallback,
                "ai_used": False,
                "ai_fallback": True,
                "ai_error": "timeout",
                "badge": _badge_for(fallback["action"], {**state, **fallback}),
            }
        except Exception as exc:
            logger.warning(
                "GUARDIAN_AI_ERROR | %s %s | %s | deterministic fallback",
                state.get("symbol"),
                state.get("side"),
                format_llm_error(exc),
            )
            return {
                **fallback,
                "ai_used": False,
                "ai_fallback": True,
                "ai_error": format_llm_error(exc),
                "badge": _badge_for(fallback["action"], {**state, **fallback}),
            }

        action = _normalize_action(parsed.get("action"))
        # Automated market closes are disabled at the graph, gateway and
        # receiver layers. Convert any LLM exit into a protected hold.
        if action in AUTOMATED_CLOSE_ACTIONS:
            logger.info(
                "GUARDIAN_MARKET_CLOSE_DISABLED | %s %s | %s -> HOLD_SL",
                state.get("symbol"), state.get("side"), action,
            )
            action = ACTION_HOLD
            parsed = {
                **parsed,
                "reasoning": (
                    "automated market close disabled; keeping exchange-native "
                    "SL/TP and holding"
                ),
                "target_sl_roi": None,
            }

        if action == ACTION_WIDEN_SL:
            action = ACTION_HOLD
            parsed = {
                **parsed,
                "reasoning": (
                    "uniform 8.0% ROI SL cap; stop widening is disabled"
                ),
                "target_sl_roi": None,
            }

        # Safety override: a confirmed regime flip against a losing position
        # must never be held/widened just because the LLM prefers patience.
        if bool(state.get("regime_flipped")) and _f(state.get("unrealized_roi")) < 0:
            age_s = _f(state.get("position_age_seconds"), -1.0)
            min_hold_s = _f(
                state.get("regime_flip_min_hold_seconds"),
                REGIME_FLIP_MIN_HOLD_SECONDS,
            )
            min_loss_roi = _f(
                state.get("regime_flip_min_loss_roi"), REGIME_FLIP_MIN_LOSS_ROI
            )
            exit_ready = (
                age_s < 0
                or age_s >= min_hold_s
                or (
                    _f(state.get("unrealized_roi")) <= EARLY_FLIP_MIN_LOSS_ROI
                    and bool(state.get("regime_flipped_15m"))
                )
            ) and (_f(state.get("unrealized_roi")) <= min_loss_roi)
            if exit_ready:
                action = ACTION_HOLD
                parsed = {
                    **parsed,
                    "reasoning": (
                        f"regime flip against a losing position "
                        f"({_f(state.get('unrealized_roi')):+.2f}% ROI); "
                        "automated market close disabled — exchange SL remains"
                    ),
                    "target_sl_roi": None,
                }
        # Never tighten to breakeven at ~0% ROI before the +5.0% arm. Let the
        # 8% SL / 12% TP work untouched.
        if action == ACTION_TIGHTEN_BREAKEVEN:
            peak_roi = max(
                _f(state.get("peak_roi_pct")),
                _f(state.get("unrealized_roi")),
            )
            if (
                peak_roi < BREAKEVEN_ARM_ROI
                and _f(state.get("unrealized_roi")) > -1.0
            ):
                action = ACTION_HOLD
                parsed = {
                    **parsed,
                    "reasoning": (
                        f"peak ROI {peak_roi:+.2f}% < +{BREAKEVEN_ARM_ROI:.1f}%; "
                        "breakeven/premature exit deferred, holding the 8% SL"
                    ),
                    "target_sl_roi": None,
                }

        # Confirmed 15m flip zone: the deterministic classifier already validated
        # the market-cap universe, flip-per-symbol cap and minimum hold guard.
        # Force the atomic reversal so an over-cautious LLM HOLD can never leave a
        # confirmed counter-trend position to bleed into the exchange SL.
        if str(state.get("zone") or "") == REGIME_FLIP_REVERSAL:
            action = ACTION_FLIP_POSITION
            parsed = {
                **parsed,
                "target_sl_roi": None,
                "reasoning": (
                    str(parsed.get("reasoning") or "")
                    or fallback["reasoning"]
                ),
            }

        if action not in DEFAULT_AI_ACTIONS:
            action = fallback["action"]
            target = fallback.get("target_sl_roi")
            ai_used = False
        else:
            target = parsed.get("target_sl_roi")
            if target is None:
                target = _default_target_fraction(action, state)
            ai_used = True
        fraction = _resolved_target(action, {**state, "target_sl_roi": target})
        reasoning = str(parsed.get("reasoning") or fallback["reasoning"])[:500]
        confidence = clamp_confidence(parsed.get("confidence"))
        if confidence <= 0:
            confidence = 0.5
        return {
            "action": action,
            "target_sl_roi": abs(fraction) if fraction is not None else None,
            "confidence": confidence,
            "reasoning": reasoning,
            "regime_flip_confirmed": bool(
                parsed.get("regime_flipped", state.get("regime_flipped"))
            ),
            "ai_used": ai_used,
            "ai_fallback": not ai_used,
            "ai_error": "" if ai_used else "invalid_action",
            "badge": _badge_for(action, {**state, "target_sl_roi": fraction}),
        }

    async def execute_and_notify_node(state: GuardianState) -> dict[str, Any]:
        """Apply the decision natively, persist state and notify Telegram."""
        from services.live_position_guardian import (
            LivePosition,
            compute_roi_pct,
            safe_sl_price,
        )

        action = _normalize_action(state.get("action"))
        if action in AUTOMATED_CLOSE_ACTIONS:
            logger.info(
                "GUARDIAN_MARKET_CLOSE_BLOCKED | %s %s | %s converted to HOLD_SL",
                state.get("broker"), state.get("symbol"), action,
            )
            return {
                "executed": False,
                "skipped": True,
                "notify": False,
                "notified": False,
                "new_sl_price": _f(state.get("current_sl")) or None,
                "new_sl_roi": state.get("current_sl_roi"),
            }
        if action in {ACTION_NONE, ACTION_HOLD, ""} or action not in RECEIVER_ACTION:
            return {
                "executed": False,
                "skipped": True,
                "notify": False,
                "notified": False,
                "new_sl_price": _f(state.get("current_sl")) or None,
                "new_sl_roi": state.get("current_sl_roi"),
            }

        errors: list[str] = list(state.get("errors") or [])
        position = dict(state.get("position") or {})
        pos = LivePosition.from_raw(position)
        old_sl = _f(state.get("current_sl"))
        old_sl_roi = state.get("current_sl_roi")
        roi = _f(state.get("unrealized_roi"))
        target_fraction = _resolved_target(action, state)
        if target_fraction is not None:
            target_fraction = clamp_target_sl_roi(target_fraction)
        signed_pct = _signed_percent(action, target_fraction)

        new_sl_price: float | None = None
        computed_sl_price: float | None = None
        if action not in {ACTION_EXIT, ACTION_REGIME_FLIP_EXIT, ACTION_PROFIT_TAKE_NO_TP, ACTION_TIMED_POSITIVE_EXIT, ACTION_MAX_DRAWDOWN_EXIT} and signed_pct is not None:
            computed_sl_price = safe_sl_price(
                entry_price=pos.entry_price,
                side=pos.side,
                target_roi_pct=signed_pct,
                leverage=pos.leverage,
                mark_price=pos.mark_price,
                tick_size=pos.tick_size,
            )
            new_sl_price = computed_sl_price

        # Avoid re-sending the exact same stop every 3 seconds (the receiver
        # would skip it anyway).  A new action still notifies if price/RoI moved
        # the old stop materially.
        if action in {ACTION_WIDEN_SL, ACTION_RESTORE_SL, ACTION_TIGHTEN_BREAKEVEN, ACTION_RATCHET_PROFIT}:
            if new_sl_price is not None and old_sl > 0:
                already_at_target = abs(new_sl_price - old_sl) <= max(
                    _f(state.get("tick_size")), abs(old_sl) * 1e-6
                )
                if already_at_target:
                    return {
                        "executed": False,
                        "skipped": True,
                        "notify": False,
                        "notified": False,
                        "new_sl_price": old_sl,
                        "new_sl_roi": old_sl_roi,
                    }

        native_action = RECEIVER_ACTION[action]
        try:
            result = await gateway.apply_action(
                pos,
                native_action,
                sl_roi_pct=signed_pct,
                reason=str(state.get("reasoning") or action)[:500],
            )
        except Exception as exc:
            errors.append(f"apply_action_{action}: {exc}")
            logger.warning(
                "GUARDIAN_ACTION_FAILED | %s %s %s | %s",
                state.get("broker"),
                state.get("symbol"),
                action,
                exc,
            )
            return {
                "executed": False,
                "skipped": False,
                "notify": False,
                "notified": False,
                "errors": errors,
                "new_sl_price": old_sl or None,
                "new_sl_roi": old_sl_roi,
            }

        if not isinstance(result, dict):
            result = {}
        skipped = bool(result.get("skipped"))
        ok = bool(result.get("ok", True))
        executed = ok and not skipped
        applied_sl = result.get("new_sl")
        if applied_sl is None:
            applied_sl = new_sl_price
        try:
            new_sl_price = float(applied_sl) if applied_sl is not None else None
        except (TypeError, ValueError):
            new_sl_price = new_sl_price

        new_sl_roi: float | None = None
        if new_sl_price is not None and new_sl_price > 0:
            new_sl_roi = round(
                compute_roi_pct(
                    pos.entry_price, new_sl_price, pos.side, pos.leverage
                ),
                4,
            )
            # The receiver must never place a loss-side stop wider than 7.5%
            # ROI.  If an adapter returns one anyway, report the capped plan
            # instead of advertising an out-of-envelope stop.
            if (
                new_sl_roi < -(_policy_sl_cap_fraction() * 100.0) - 0.05
                and computed_sl_price is not None
            ):
                new_sl_price = computed_sl_price
                new_sl_roi = round(
                    compute_roi_pct(
                        pos.entry_price, new_sl_price, pos.side, pos.leverage
                    ),
                    4,
                )


        row = {
            "ts": state.get("timestamp_utc") or _utc_now_iso(),
            "time_ms": int(time.time() * 1000),
            "broker": state.get("broker"),
            "symbol": state.get("symbol"),
            "side": state.get("side"),
            "roi_pct": round(roi, 4),
            "action": action,
            "receiver_action": native_action,
            "old_sl": round(old_sl, 8),
            "old_sl_roi_pct": round(old_sl_roi, 4) if old_sl_roi is not None else None,
            "new_sl": round(new_sl_price, 8) if new_sl_price else None,
            "new_sl_roi_pct": new_sl_roi,
            "sl_roi_pct": signed_pct,
            "target_sl_roi": target_fraction,
            "reason": str(state.get("reasoning") or ""),
            "confidence": round(_f(state.get("confidence"), 0.5), 4),
            "ai_used": bool(state.get("ai_used")),
            "ok": executed,
            "skipped": skipped,
            "status": "PROFIT_LOCK"
            if action == ACTION_RATCHET_PROFIT
            else "PROFIT_LOCK"
            if action in {ACTION_PROFIT_TAKE_NO_TP, ACTION_TIMED_POSITIVE_EXIT}
            else "REGIME_FLIP"
            if action in {ACTION_TIGHTEN_BREAKEVEN, ACTION_EXIT, ACTION_REGIME_FLIP_EXIT}
            else "ANTI_HUNT"
            if action in {ACTION_ATTACH_MISSING_SL, ACTION_WIDEN_SL}
            else "TRACKING_30S_CAP",
            "badge": state.get("badge") or _badge_for(action, state),
        }

        notified = False
        if executed:
            notified = await _notify_action(
                state=state,
                action=action,
                old_sl_price=old_sl,
                old_sl_roi=old_sl_roi,
                new_sl_price=new_sl_price,
                new_sl_roi=new_sl_roi,
                telegram_service=telegram_service,
            )
            row["notified"] = notified
            if on_action is not None:
                try:
                    outcome = on_action(row)
                    if inspect.isawaitable(outcome):
                        await outcome
                except Exception as exc:
                    errors.append(f"on_action: {exc}")
                    logger.warning("guardian on_action callback failed: %s", exc)
            else:
                _persist_action_row(state_path, row)

        return {
            "action": action,
            "new_sl_price": new_sl_price,
            "new_sl_roi": new_sl_roi,
            "executed": executed,
            "skipped": skipped,
            "notify": executed,
            "notified": notified,
            "execution_result": result,
            "action_row": row,
            "errors": errors,
        }

    def _opposite_side(side: str) -> str:
        return "SHORT" if str(side or "").strip().upper() in {"LONG", "BUY"} else "LONG"

    async def _send_flip_text(text: str) -> bool:
        svc = telegram_service or getattr(gateway, "telegram_service", None)
        if svc is not None and hasattr(svc, "send_html_messages"):
            try:
                await svc.send_html_messages([text])
                return True
            except Exception as exc:
                logger.warning("guardian flip Telegram service send failed: %s", exc)
        try:
            await gateway.send_telegram(text)
            return True
        except Exception as exc:
            logger.warning("guardian flip Telegram fallback send failed: %s", exc)
            return False

    async def flip_reversal_node(state: GuardianState) -> dict[str, Any]:
        """Atomically close the losing side and open the reversed side.

        The node is intentionally defensive: every gate (market cap, per-symbol
        flip cap, minimum hold) is re-checked here even though the classifier
        already filtered.  A gate failure leaves the exchange-native SL/TP in
        control and never opens a new position.
        """
        errors: list[str] = list(state.get("errors") or [])
        broker = str(state.get("broker") or "").strip().lower()
        symbol = str(state.get("symbol") or "").strip().upper()
        old_side = str(state.get("side") or "").strip().upper()
        new_side = _opposite_side(old_side)
        mode = str(state.get("mode") or "live").strip().lower()
        mc = _f(state.get("market_cap_usd"))
        flips = int(_f(state.get("flip_count_for_symbol_session")))
        age_s = _f(state.get("position_age_seconds"), -1.0)
        mark = _f(state.get("mark_price")) or _f(state.get("entry_price"))
        atr_15m = _f((state.get("atr") or {}).get("15m"))
        atr_pct_15m = (atr_15m / mark * 100.0) if mark > 0 and atr_15m > 0 else 0.0

        def _gate(reason: str) -> dict[str, Any]:
            result = {
                "ok": False,
                "skipped": True,
                "old_side": old_side,
                "new_side": new_side,
                "reason": reason,
            }
            return {
                "flip_decision": "FLIP_SKIPPED",
                "flip_result": result,
                "executed": False,
                "skipped": True,
                "notify": False,
                "notified": False,
            }

        if mode != "live":
            return _gate("atomic flip only applies to LIVE positions")
        if not broker or not symbol or not old_side:
            return _gate("missing broker/symbol/side")
        if mc <= MIN_MARKET_CAP_USD:
            return _gate(
                f"market cap unverified or <= ${MIN_MARKET_CAP_USD:,.0f} "
                f"(got {mc:,.0f})"
            )
        if flips >= MAX_FLIPS_PER_SYMBOL:
            return _gate(
                f"flip cap reached ({flips}/{MAX_FLIPS_PER_SYMBOL})"
            )
        if age_s >= 0 and age_s < FLIP_MIN_HOLD_SECONDS:
            return _gate(
                f"minimum hold guard ({age_s:.0f}s < {FLIP_MIN_HOLD_SECONDS:.0f}s)"
            )

        try:
            raw = await gateway.flip_position(
                broker=broker,
                symbol=symbol,
                old_side=old_side,
                new_side=new_side,
                entry_price=_f(state.get("entry_price")),
                mark_price=mark,
                leverage=_f(state.get("leverage"), 5.0) or 5.0,
                atr_pct_15m=atr_pct_15m,
                mode=mode,
                reason=str(state.get("reasoning") or state.get("flip_15m_reason") or "")[:300],
            )
        except Exception as exc:
            errors.append(f"flip_position: {exc}")
            raw = {"ok": False, "error": str(exc)}

        result = dict(raw) if isinstance(raw, dict) else {}
        ok = bool(result.get("ok"))
        if ok:
            count = record_flip(broker, symbol)
        else:
            count = flips
        result.setdefault("old_side", old_side)
        result.setdefault("new_side", new_side)
        result["flip_count"] = count
        return {
            "flip_decision": "FLIP_EXECUTED" if ok else "FLIP_FAILED",
            "flip_result": result,
            "flip_count_for_symbol_session": count,
            "executed": ok,
            "skipped": False,
            "notify": True,
            "notified": False,
            "errors": errors,
        }

    async def notify_and_rag_store_node(state: GuardianState) -> dict[str, Any]:
        """Telegram + Qdrant persistence for an atomic flip result."""
        action = _normalize_action(state.get("action"))
        if action != ACTION_FLIP_POSITION:
            return {}
        result = dict(state.get("flip_result") or {})
        if result.get("skipped"):
            return {"notify": False, "notified": False}

        broker = str(state.get("broker") or "").strip().lower()
        symbol = str(state.get("symbol") or "").strip().upper()
        old_side = str(result.get("old_side") or state.get("side") or "").upper()
        new_side = str(result.get("new_side") or _opposite_side(old_side)).upper()
        mode_label = str(state.get("mode") or "live").strip().upper()
        ok = bool(result.get("ok"))
        closed_pnl = result.get("closed_pnl")
        new_entry = result.get("new_entry")
        sl = result.get("sl")
        tp1 = result.get("tp1")
        reasoning = str(result.get("reason") or state.get("reasoning") or "")[:300]

        if ok:
            text = (
                f"🔄 LangGraph Atomic Flip | {broker.upper()} ({mode_label}) | "
                f"{symbol}: {old_side} ➡️ {new_side} | "
                f"Closed PnL: {_f(closed_pnl):+.4f} | "
                f"New Entry: {_f(new_entry):.8g} | "
                f"SL/TP1: {_f(sl):.8g}/{_f(tp1):.8g}"
            )
            try:
                from services.qdrant_rag_memory import get_qdrant_rag_memory

                lesson = {
                    "narrative": (
                        f"LangGraph atomic flip {symbol} {old_side}->{new_side} "
                        f"on {broker.upper()} ({mode_label}) closed_pnl="
                        f"{_f(closed_pnl):+.4f} entry={_f(new_entry):.8g} "
                        f"sl={_f(sl):.8g} tp1={_f(tp1):.8g} reason={reasoning}"
                    ),
                    "kind": "atomic_flip",
                    "origin": "lg_flip",
                    "broker": broker,
                    "symbol": symbol,
                    "old_side": old_side,
                    "new_side": new_side,
                    "mode": mode_label,
                    "closed_pnl": _f(closed_pnl),
                    "new_entry": _f(new_entry),
                    "sl": _f(sl),
                    "tp1": _f(tp1),
                    "leverage": _f(state.get("leverage"), 5.0),
                    "reason": reasoning,
                }
                await asyncio.to_thread(
                    get_qdrant_rag_memory().record_lesson, lesson
                )
            except Exception as exc:
                logger.warning("guardian flip Qdrant lesson failed: %s", exc)
        else:
            text = (
                f"⚠️ LangGraph Atomic Flip Failed | {broker.upper()} ({mode_label}) | "
                f"{symbol}: {old_side} ➡️ {new_side} | "
                f"Stayed flat: {result.get('error') or 'open_failed'} | "
                f"Closed PnL: {_f(closed_pnl):+.4f}"
            )

        delivered = await _send_flip_text(text)
        row = dict(state.get("action_row") or {})
        row.update(
            {
                "ts": state.get("timestamp_utc") or _utc_now_iso(),
                "time_ms": int(time.time() * 1000),
                "broker": broker,
                "symbol": symbol,
                "side": old_side,
                "action": ACTION_FLIP_POSITION,
                "receiver_action": ACTION_FLIP_POSITION,
                "new_side": new_side,
                "reason": reasoning,
                "ok": ok,
                "skipped": False,
                "status": "REGIME_FLIP" if ok else "FLIP_FAILED",
                "badge": (
                    "🔄 Atomic Flip Complete" if ok else "⚠️ Atomic Flip Failed | Flat"
                ),
                "notified": delivered,
                "flip_result": result,
            }
        )
        if on_action is not None:
            try:
                outcome = on_action(row)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception as exc:
                logger.warning("guardian flip on_action callback failed: %s", exc)
        else:
            _persist_action_row(state_path, row)
        return {
            "notify": True,
            "notified": delivered,
            "action_row": row,
        }

    async def _notify_action(
        *,
        state: GuardianState,
        action: str,
        old_sl_price: float,
        old_sl_roi: float | None,
        new_sl_price: float | None,
        new_sl_roi: float | None,
        telegram_service: Any | None,
    ) -> bool:
        svc = telegram_service or getattr(gateway, "telegram_service", None)
        if svc is not None and hasattr(svc, "send_guardian_action"):
            try:
                return bool(
                    await svc.send_guardian_action(
                        broker=str(state.get("broker") or ""),
                        symbol=str(state.get("symbol") or ""),
                        side=str(state.get("side") or ""),
                        unrealized_roi=_f(state.get("unrealized_roi")),
                        entry_price=_f(state.get("entry_price")),
                        mark_price=_f(state.get("mark_price")),
                        action=action,
                        old_sl_price=old_sl_price,
                        old_sl_roi=old_sl_roi,
                        new_sl_price=new_sl_price,
                        new_sl_roi=new_sl_roi,
                        reasoning=str(state.get("reasoning") or ""),
                        confidence=_f(state.get("confidence"), 0.5),
                        timestamp_utc=str(state.get("timestamp_utc") or _utc_now_iso()),
                    )
                )
            except Exception as exc:
                logger.warning("guardian Telegram service send failed: %s", exc)
        try:
            from services.telegram_service import format_guardian_action_message

            text = format_guardian_action_message(
                broker=str(state.get("broker") or ""),
                symbol=str(state.get("symbol") or ""),
                side=str(state.get("side") or ""),
                unrealized_roi=_f(state.get("unrealized_roi")),
                entry_price=_f(state.get("entry_price")),
                mark_price=_f(state.get("mark_price")),
                action=action,
                old_sl_price=old_sl_price,
                old_sl_roi=old_sl_roi,
                new_sl_price=new_sl_price,
                new_sl_roi=new_sl_roi,
                reasoning=str(state.get("reasoning") or ""),
                confidence=_f(state.get("confidence"), 0.5),
                timestamp_utc=str(state.get("timestamp_utc") or _utc_now_iso()),
            )
            await gateway.send_telegram(text)
            return True
        except Exception as exc:
            logger.warning("guardian Telegram fallback send failed: %s", exc)
            return False

    # -- graph wiring --------------------------------------------------
    workflow = StateGraph(GuardianState)
    workflow.add_node("inspect_live_position_node", inspect_live_position_node)
    workflow.add_node(
        "classify_risk_and_regime_node", classify_risk_and_regime_node
    )
    workflow.add_node("langgraph_ai_brain_node", langgraph_ai_brain_node)
    workflow.add_node("flip_reversal_node", flip_reversal_node)
    workflow.add_node("notify_and_rag_store_node", notify_and_rag_store_node)
    workflow.add_node("execute_and_notify_node", execute_and_notify_node)

    workflow.set_entry_point("inspect_live_position_node")
    workflow.add_edge("inspect_live_position_node", "classify_risk_and_regime_node")

    def _route_after_classify(state: GuardianState) -> str:
        route = str(state.get("route") or "end")
        return route if route in {"ai", "execute", "flip"} else "end"

    workflow.add_conditional_edges(
        "classify_risk_and_regime_node",
        _route_after_classify,
        {
            "ai": "langgraph_ai_brain_node",
            "execute": "execute_and_notify_node",
            "flip": "flip_reversal_node",
            "end": END,
        },
    )

    def flip_or_execute(state: GuardianState) -> str:
        """Route an AI decision to the atomic flip node, SL executor, or END."""
        action = _normalize_action(state.get("action"))
        if action == ACTION_FLIP_POSITION:
            return "flip"
        if action in {ACTION_NONE, ACTION_HOLD, ""}:
            return "end"
        return "execute" if action in RECEIVER_ACTION else "end"

    workflow.add_conditional_edges(
        "langgraph_ai_brain_node",
        flip_or_execute,
        {
            "flip": "flip_reversal_node",
            "execute": "execute_and_notify_node",
            "end": END,
        },
    )
    workflow.add_edge("flip_reversal_node", "notify_and_rag_store_node")
    workflow.add_edge("execute_and_notify_node", "notify_and_rag_store_node")
    workflow.add_edge("notify_and_rag_store_node", END)
    return workflow


def thread_id_for(broker: str, symbol: str, side: str) -> str:
    """Checkpoint key mandated by the guardian spec."""
    return f"guardian:{broker}:{symbol}:{side}"


async def compile_guardian_graph(
    *,
    gateway: GuardianGateway,
    settings: Any | None = None,
    telegram_service: Any | None = None,
    state_path: Path | str | None = None,
    llm: Any | None = None,
    ai_enabled: bool = True,
    on_action: Callable[[dict[str, Any]], Any] | None = None,
    checkpoint_db: str | Path | None = None,
    use_memory: bool = False,
    exit_stack: AsyncExitStack | None = None,
) -> Any:
    """Compile the guardian workflow with SQLite (or memory) checkpointing."""
    if settings is None:
        from config.settings import get_settings

        settings = get_settings()
    workflow = create_guardian_graph(
        gateway=gateway,
        settings=settings,
        telegram_service=telegram_service,
        state_path=state_path,
        llm=llm,
        ai_enabled=ai_enabled,
        on_action=on_action,
    )
    if use_memory:
        return workflow.compile(checkpointer=MemorySaver())

    db_path = checkpoint_db or getattr(
        settings, "guardian_checkpoint_db", ""
    ) or "data/guardian_checkpoints.sqlite"
    try:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        if exit_stack is None:
            exit_stack = AsyncExitStack()
        checkpointer = await exit_stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(db_path))
        )
        logger.info("guardian graph compiled with AsyncSqliteSaver: %s", db_path)
        return workflow.compile(checkpointer=checkpointer)
    except Exception as exc:  # pragma: no cover - filesystem defensive
        logger.warning(
            "guardian SQLite checkpointer unavailable (%s); using MemorySaver", exc
        )
        return workflow.compile(checkpointer=MemorySaver())


# Friendly aliases used by tests / callers that prefer workflow terminology.
build_guardian_graph = create_guardian_graph
compile_guardian_workflow = compile_guardian_graph


class GuardianGraphRunner:
    """Lifecycle wrapper around the compiled guardian graph."""

    def __init__(
        self,
        *,
        gateway: GuardianGateway,
        settings: Any | None = None,
        telegram_service: Any | None = None,
        state_path: Path | str | None = None,
        llm: Any | None = None,
        ai_enabled: bool = True,
        on_action: Callable[[dict[str, Any]], Any] | None = None,
        checkpoint_db: str | Path | None = None,
        use_memory: bool = False,
    ) -> None:
        self.gateway = gateway
        self.settings = settings
        self.telegram_service = telegram_service
        self.state_path = Path(state_path) if state_path else None
        self.llm = llm
        self.ai_enabled = ai_enabled
        self.on_action = on_action
        self.checkpoint_db = checkpoint_db
        self.use_memory = use_memory
        self._app: Any | None = None
        self._exit_stack: AsyncExitStack | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> Any:
        if self._app is not None:
            return self._app
        async with self._lock:
            if self._app is not None:
                return self._app
            self._loop = asyncio.get_running_loop()
            self._exit_stack = AsyncExitStack()
            try:
                self._app = await compile_guardian_graph(
                    gateway=self.gateway,
                    settings=self.settings,
                    telegram_service=self.telegram_service,
                    state_path=self.state_path,
                    llm=self.llm,
                    ai_enabled=self.ai_enabled,
                    on_action=self.on_action,
                    checkpoint_db=self.checkpoint_db,
                    use_memory=self.use_memory,
                    exit_stack=self._exit_stack,
                )
            except Exception:
                await self.close()
                raise
            return self._app

    async def close(self) -> None:
        stack, self._exit_stack = self._exit_stack, None
        self._app = None
        self._loop = None
        if stack is not None:
            try:
                await stack.aclose()
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("guardian graph checkpointer close failed: %s", exc)

    async def ainvoke(
        self,
        position_state: dict[str, Any],
        *,
        thread_key: str | None = None,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        if self._app is not None and self._loop is not loop:
            # Tests and replays often call ``asyncio.run`` per tick.  An
            # aiosqlite connection is bound to its original loop, so rebuild
            # the graph rather than raising "no active connection".
            logger.info("guardian graph event loop changed; recompiling checkpointer")
            self._app = None
            self._exit_stack = None
            self._loop = None
            self._lock = asyncio.Lock()
        app = await self.start()
        key = thread_key or str(position_state.get("thread_key") or "")
        if not key:
            position = position_state.get("position") or {}
            key = thread_id_for(
                str(position.get("broker") or ""),
                str(position.get("symbol") or ""),
                str(position.get("side") or ""),
            )
        elif not key.startswith("guardian:"):
            key = f"guardian:{key}"
        config = {"configurable": {"thread_id": key}}
        result = await app.ainvoke(position_state, config=config)
        return dict(result or {})


__all__ = [
    "ACTION_ALIASES",
    "ACTION_ATTACH_MISSING_SL",
    "ACTION_EXIT",
    "ACTION_FLIP_POSITION",
    "ACTION_HOLD",
    "ACTION_NONE",
    "ACTION_PROFIT_TAKE_NO_TP",
    "ACTION_RATCHET_PROFIT",
    "ACTION_RESTORE_SL",
    "ACTION_TIGHTEN_BREAKEVEN",
    "ACTION_WIDEN_SL",
    "DEEPSEEK_TIMEOUT_SECONDS",
    "FLIP_MIN_HOLD_SECONDS",
    "GUARDIAN_ACTIONS",
    "GuardianGraphRunner",
    "GuardianState",
    "MAX_DYNAMIC_SL_ROI",
    "MAX_FLIPS_PER_SYMBOL",
    "RECEIVER_ACTION",
    "REGIME_FLIP_REVERSAL",
    "build_guardian_graph",
    "clamp_target_sl_roi",
    "compile_guardian_graph",
    "compile_guardian_workflow",
    "create_guardian_graph",
    "deterministic_ai_fallback",
    "flip_count_for",
    "flip_last_ts",
    "record_flip",
    "reset_flip_sessions",
    "thread_id_for",
]
