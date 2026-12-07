"""Adaptive, fee/slippage/ATR-aware exit policy for Strategy D sessions.

This module is deliberately pure (no I/O, no broker calls) so the 1s
per-position session loop can evaluate it deterministically and tests can
exercise every branch without a live exchange.

Two lanes are supported. The DeepSeek entry node tags each signal with a lane;
when the LLM is unavailable :func:`resolve_lane` derives the same decision from
ATR and setup score.

``grab``
    Ultra-fast scalping lane. Close the instant the position is positive
    (``net_pnl_usdt >= 0.01`` or ``net_pnl_pct >= 0.01``) and cut any position
    that is still negative at ``5s``.

``extend``
    Hybrid TP1 partial + momentum extension + adaptive trailing. The TP1
    target is **not** a fixed dollar number: it is derived from the position
    notional, the round-trip fee/slippage cost, the ATR-implied move over the
    hold window, and the peak-to-current drawdown. When momentum is strong at
    TP1 only half the position is closed and the rest rides an adaptive
    trailing floor; otherwise the whole position is taken. Stagnation (90s),
    weak momentum (120s) and the hard 300s duration cap guarantee an exit.

All thresholds are net of both taker fees (the engine already subtracts them)
and an explicit slippage allowance, so a "profit" target is a real profit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import NamedTuple

GRAB_LANE = "grab"
EXTEND_LANE = "extend"

LANE_GRAB = GRAB_LANE
LANE_EXTEND = EXTEND_LANE

SOFT_EXIT_REASONS = frozenset(
    {
        "TP1_FULL",
        "TP1_PARTIAL_EXTEND",
        "TRAIL_PROTECT",
        "PEAK_DRAWDOWN",
        "STAGNATION_90S",
        "WEAK_MOMENTUM_120S",
    }
)
HARD_EXIT_REASONS = frozenset({"HARD_STOP", "MAX_DURATION_300S", "ADVERSE_5S_CUT", "POSITIVE_SCALP_GRAB"})


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def normalize_lane(value: object) -> str:
    """Coerce LLM/settings wording into one of the two supported lanes."""
    v = str(value or "").strip().lower()
    if v in {"grab", "scalp", "fast", "quick", "positive_scalp", "scalp_grab"}:
        return GRAB_LANE
    return EXTEND_LANE


def resolve_lane(atr_frac: float, score: float = 0.0) -> str:
    """Deterministic lane fallback when DeepSeek is unavailable or over budget.

    High ATR with a strong setup is allowed to ride (``extend``). Very low ATR
    or a weak score is treated as chop and takes the fast ``grab`` lane.
    """
    atr = max(0.0, float(atr_frac or 0.0))
    sc = float(score or 0.0)
    if atr >= 0.0035 and sc >= 70.0:
        return EXTEND_LANE
    if 0.0 < atr <= 0.0012:
        return GRAB_LANE
    if sc and sc < 55.0:
        return GRAB_LANE
    return EXTEND_LANE


@dataclass(slots=True)
class AdaptiveExitConfig:
    """Adaptive exit knobs (env-overridable, no fixed per-trade dollar target)."""

    default_lane: str = EXTEND_LANE

    # -- grab lane (ultra-fast scalping) --------------------------------
    grab_positive_usdt: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_GRAB_POSITIVE_USDT", 0.01)
    )
    grab_positive_pct: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_GRAB_POSITIVE_PCT", 0.01)
    )
    grab_adverse_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_GRAB_ADVERSE_SEC", 5.0)
    )

    # -- costs ----------------------------------------------------------
    taker_fee_pct: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TAKER_FEE_PCT", 0.055)
    )
    slippage_side_pct: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_SLIPPAGE_SIDE_PCT", 0.01)
    )

    # -- adaptive TP1 ---------------------------------------------------
    tp1_eval_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TP1_EVAL_SEC", 30.0)
    )
    tp1_base_roi: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TP1_BASE_ROI", 0.004)
    )
    tp1_cap_roi: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TP1_CAP_ROI", 0.02)
    )
    tp1_atr_capture: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TP1_ATR_CAPTURE", 1.0)
    )
    atr_hold_ref_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_ATR_HOLD_REF_SEC", 300.0)
    )
    tp1_min_edge_usdt: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TP1_MIN_EDGE_USDT", 0.02)
    )
    tp1_close_fraction: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TP1_CLOSE_FRACTION", 0.5)
    )

    # -- profit protection / adaptive trailing --------------------------
    protect_peak_usdt: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_PROTECT_PEAK_USDT", 0.06)
    )
    protect_arm_ratio: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_PROTECT_ARM_RATIO", 0.5)
    )
    initial_floor_usdt: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_INITIAL_FLOOR_USDT", 0.02)
    )
    trail_keep: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_TRAIL_KEEP", 0.5)
    )
    max_drawdown_usdt: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_MAX_DRAWDOWN_USDT", 0.04)
    )

    # -- time exits -----------------------------------------------------
    stagnation_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_STAGNATION_SEC", 90.0)
    )
    weak_momentum_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_WEAK_MOMENTUM_SEC", 120.0)
    )
    max_duration_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_MAX_DURATION_SEC", 300.0)
    )

    # -- momentum -------------------------------------------------------
    momentum_lookback_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_MOMENTUM_LOOKBACK_SEC", 10.0)
    )
    momentum_extend_threshold: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_MOMENTUM_EXTEND_THRESHOLD", 0.5)
    )
    momentum_weak_threshold: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_MOMENTUM_WEAK_THRESHOLD", 0.1)
    )
    momentum_extension_enabled: bool = field(
        default_factory=lambda: _env_bool("STRATEGY_D_MOMENTUM_EXTENSION_ENABLED", True)
    )

    # -- hard stop / early adverse -------------------------------------
    hard_stop_roi: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_HARD_STOP_ROI", 0.0015)
    )
    hard_stop_floor_usdt: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_HARD_STOP_FLOOR_USDT", 0.02)
    )
    early_adverse_sec: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_EARLY_ADVERSE_SEC", 30.0)
    )
    early_adverse_roi: float = field(
        default_factory=lambda: _env_float("STRATEGY_D_EARLY_ADVERSE_ROI", 0.0008)
    )


@dataclass(slots=True)
class TradeSnapshot:
    """Everything the exit policy needs, captured by the 1s session loop."""

    side: str
    entry_price: float
    qty: float
    initial_qty: float
    notional_usdt: float
    initial_notional_usdt: float
    hold_seconds: float
    net_pnl_usdt: float
    net_pnl_pct: float
    gross_pnl_usdt: float = 0.0
    fees_usdt: float = 0.0
    peak_pnl_usdt: float = 0.0
    trough_pnl_usdt: float = 0.0
    peak_pct: float = 0.0
    trough_pct: float = 0.0
    lane: str = EXTEND_LANE
    atr_frac: float = 0.0
    momentum: float = 0.0
    tp1_done: bool = False
    realized_net_usdt: float = 0.0


class ExitDecision(NamedTuple):
    action: str  # HOLD | TRAIL_ARMED | PARTIAL_CLOSE | CLOSE_MAKER | CLOSE_MARKET
    reason: str = ""
    close_fraction: float = 0.0
    detail: str = ""


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _remaining_scale(snap: TradeSnapshot) -> float:
    initial = float(snap.initial_notional_usdt or 0.0)
    remaining = float(snap.notional_usdt or 0.0)
    if initial <= 0:
        return 1.0
    return _clamp(remaining / initial, 0.0, 1.0)


def adaptive_targets(snap: TradeSnapshot, cfg: AdaptiveExitConfig) -> dict[str, float]:
    """Derive TP1/protection/stop levels from notional, fees, slippage and ATR.

    Nothing here is a fixed dollar target for every trade: a larger position, a
    wider ATR or a higher fee/slippage cost all move the target, and a partial
    close scales the remaining thresholds with the remaining notional.
    """
    scale = _remaining_scale(snap)
    notional = max(float(snap.notional_usdt or 0.0), 1e-9)
    slippage_usdt = notional * (2.0 * cfg.slippage_side_pct) / 100.0
    atr = max(0.0, float(snap.atr_frac or 0.0))
    atr_move_usdt = atr * math.sqrt(max(cfg.atr_hold_ref_sec, 1.0) / 60.0) * notional

    tp1_floor = max(cfg.tp1_min_edge_usdt * scale, slippage_usdt + cfg.tp1_min_edge_usdt * scale)
    tp1_raw = max(
        tp1_floor,
        notional * cfg.tp1_base_roi,
        cfg.tp1_atr_capture * atr_move_usdt,
    )
    tp1_cap = max(tp1_floor, notional * cfg.tp1_cap_roi)
    tp1_usdt = _clamp(tp1_raw, tp1_floor, tp1_cap)

    protect_arm_usdt = max(cfg.protect_peak_usdt * scale, tp1_usdt * cfg.protect_arm_ratio)
    initial_floor_usdt = max(cfg.initial_floor_usdt * scale, slippage_usdt)
    hard_stop_usdt = max(cfg.hard_stop_floor_usdt * scale, notional * cfg.hard_stop_roi)
    max_drawdown_usdt = max(cfg.max_drawdown_usdt * scale, tp1_usdt * 0.4)

    return {
        "scale": scale,
        "tp1_usdt": tp1_usdt,
        "tp1_pct": (tp1_usdt / notional) * 100.0,
        "protect_arm_usdt": protect_arm_usdt,
        "initial_floor_usdt": initial_floor_usdt,
        "hard_stop_usdt": hard_stop_usdt,
        "max_drawdown_usdt": max_drawdown_usdt,
        "slippage_usdt": slippage_usdt,
        "atr_move_usdt": atr_move_usdt,
    }


def evaluate_adaptive_exit(snap: TradeSnapshot, cfg: AdaptiveExitConfig | None = None) -> ExitDecision:
    """Return the next exit action for one position.

    Priority: hard stop -> max duration -> lane rules. The hard stop and the
    300s cap are never overridden by the LLM advisor.
    """
    cfg = cfg or AdaptiveExitConfig()
    notional = max(float(snap.notional_usdt or 0.0), 1e-9)
    net = float(snap.net_pnl_usdt or 0.0)
    net_pct = float(snap.net_pnl_pct or 0.0)
    if abs(net_pct) < 1e-12:
        net_pct = (net / notional) * 100.0
    hold = max(0.0, float(snap.hold_seconds or 0.0))
    lane = normalize_lane(snap.lane or cfg.default_lane)
    targets = adaptive_targets(snap, cfg)

    # Catastrophe stop and hard duration cap are unconditional.
    if net <= -targets["hard_stop_usdt"]:
        return ExitDecision("CLOSE_MARKET", "HARD_STOP", 1.0, f"net={net:.4f}")
    if hold >= cfg.max_duration_sec:
        return ExitDecision("CLOSE_MARKET", "MAX_DURATION_300S", 1.0, f"hold={hold:.0f}s")

    if lane == GRAB_LANE:
        if hold >= cfg.grab_adverse_sec and net < 0.0:
            return ExitDecision("CLOSE_MARKET", "ADVERSE_5S_CUT", 1.0, f"net={net:.4f}")
        if net >= cfg.grab_positive_usdt or net_pct >= cfg.grab_positive_pct:
            return ExitDecision("CLOSE_MARKET", "POSITIVE_SCALP_GRAB", 1.0, f"net={net:.4f}")
        return ExitDecision("HOLD")

    # -- extend lane: hybrid TP1 partial + momentum extension + trailing --
    peak_usdt = max(float(snap.peak_pnl_usdt or 0.0), net)
    floor_usdt = max(targets["initial_floor_usdt"], peak_usdt * cfg.trail_keep)

    if (
        hold >= cfg.early_adverse_sec
        and net < 0.0
        and net_pct <= -cfg.early_adverse_roi * 100.0
    ):
        return ExitDecision("CLOSE_MARKET", "EARLY_ADVERSE_30S", 1.0, f"net={net:.4f}")

    # Profit protection starts at the adaptive arm (>= $0.06 by default).
    if peak_usdt >= targets["protect_arm_usdt"]:
        if net <= floor_usdt:
            return ExitDecision(
                "CLOSE_MARKET", "TRAIL_PROTECT", 1.0,
                f"net={net:.4f} floor={floor_usdt:.4f}",
            )
        if (peak_usdt - net) >= targets["max_drawdown_usdt"]:
            return ExitDecision(
                "CLOSE_MARKET", "PEAK_DRAWDOWN", 1.0,
                f"dd={peak_usdt - net:.4f}",
            )
        if snap.tp1_done:
            return ExitDecision(
                "TRAIL_ARMED", "TRAILING_PROFIT", 0.0, f"floor={floor_usdt:.4f}"
            )

    # TP1 evaluation window: 30s by default, target derived above.
    if hold >= cfg.tp1_eval_sec and (net >= targets["tp1_usdt"] or net_pct >= targets["tp1_pct"]):
        if snap.tp1_done:
            return ExitDecision("TRAIL_ARMED", "TRAILING_PROFIT", 0.0, f"net={net:.4f}")
        strong_momentum = (
            cfg.momentum_extension_enabled
            and float(snap.momentum or 0.0) >= cfg.momentum_extend_threshold
        )
        if strong_momentum:
            return ExitDecision(
                "PARTIAL_CLOSE",
                "TP1_PARTIAL_EXTEND",
                _clamp(cfg.tp1_close_fraction, 0.05, 0.95),
                f"net={net:.4f} momentum={snap.momentum:.2f}",
            )
        return ExitDecision("CLOSE_MARKET", "TP1_FULL", 1.0, f"net={net:.4f}")

    if hold >= cfg.stagnation_sec and peak_usdt < targets["protect_arm_usdt"] and net < targets["tp1_usdt"]:
        return ExitDecision("CLOSE_MAKER", "STAGNATION_90S", 1.0, f"net={net:.4f}")

    if (
        hold >= cfg.weak_momentum_sec
        and float(snap.momentum or 0.0) < cfg.momentum_weak_threshold
        and net < targets["tp1_usdt"]
    ):
        return ExitDecision("CLOSE_MARKET", "WEAK_MOMENTUM_120S", 1.0, f"net={net:.4f}")

    return ExitDecision("HOLD")


def momentum_score(
    side: str,
    entry_price: float,
    current_price: float,
    reference_price: float | None,
    atr_frac: float,
) -> float:
    """Normalised short-horizon momentum in the trade's favour.

    ``0`` means no movement, ``1`` means the price moved one ATR in the
    profitable direction over the lookback window. Clamped to ``[-3, 3]``.
    """
    entry = float(entry_price or 0.0)
    current = float(current_price or 0.0)
    if entry <= 0 or current <= 0:
        return 0.0
    ref = float(reference_price) if reference_price is not None else current
    if ref <= 0:
        return 0.0
    sign = 1.0 if str(side or "").strip().upper() in {"LONG", "BUY"} else -1.0
    denom = entry * max(float(atr_frac or 0.0), 0.0005)
    if denom <= 0:
        return 0.0
    raw = sign * (current - ref) / denom
    return _clamp(raw, -3.0, 3.0)
