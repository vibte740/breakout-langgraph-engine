"""Hot-reloadable live strategy policy shared by every trading gate."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_POLICY: dict[str, Any] = {
    "policy_updated": True,
    "strategy_mode": "ACTIVE_LIVE_AND_DEMO",
    "allowed_sides": ["LONG", "SHORT"],
    "block_short_if_1h_pump_above_pct": 2.5,
    "require_htf_ema_vwap_alignment": False,
    "sl_atr_multiplier": 1.8,
    "sl_roi_min": 0.088,
    "sl_roi_max": 0.088,
    "single_tp_only": False,
    "tp1_roi": 0.08,
    "tp2_roi": 0.12,
    "tp1_close_pct": 0.60,
    "tp2_close_pct": 0.40,
    "post_close_symbol_cooldown_minutes": 15,
    "max_margin_usdt": 6.0,
    "diagnosis_summary": "Preferred 8.8% SL / 8.0% TP1 / 12.0% TP2 baseline",
    "expected_impact": "Protect capital and avoid counter-trend pump entries",
}

_LOCK = threading.Lock()
_CACHE: dict[str, Any] | None = None
_CACHE_MTIME: float = -1.0


def resolve_policy_path() -> Path:
    env = os.getenv("LIVE_STRATEGY_POLICY_PATH", "").strip()
    if env:
        return Path(env)
    for candidate in (Path("/app/data"), Path("data")):
        if candidate.exists() and os.access(candidate, os.W_OK):
            return candidate / "live_strategy_policy.json"
    return Path("data/live_strategy_policy.json")


def _normalize(policy: dict[str, Any]) -> dict[str, Any]:
    merged = {**DEFAULT_POLICY, **(policy or {})}
    try:
        merged["block_short_if_1h_pump_above_pct"] = max(
            0.5, float(merged.get("block_short_if_1h_pump_above_pct", 2.0))
        )
    except (TypeError, ValueError):
        merged["block_short_if_1h_pump_above_pct"] = 2.0
    try:
        merged["sl_atr_multiplier"] = min(
            3.0, max(1.0, float(merged.get("sl_atr_multiplier", 1.8)))
        )
    except (TypeError, ValueError):
        merged["sl_atr_multiplier"] = 1.8
    for key in ("sl_roi_min", "sl_roi_max", "tp1_roi", "tp2_roi"):
        try:
            merged[key] = max(0.01, float(merged.get(key, DEFAULT_POLICY[key])))
        except (TypeError, ValueError):
            merged[key] = DEFAULT_POLICY[key]
    # ATR stop band: 8%-12% ROI (never tighter than 8%, never wider than 12%).
    merged["sl_roi_min"] = min(0.12, max(0.08, float(merged["sl_roi_min"])))
    merged["sl_roi_max"] = min(0.12, max(0.08, float(merged["sl_roi_max"])))
    if merged["sl_roi_min"] > merged["sl_roi_max"]:
        merged["sl_roi_min"] = merged["sl_roi_max"]
    # Single-TP profile: TP2 is disabled (zero price / zero allocation).
    if bool(merged.get("single_tp_only", False)):
        merged["tp2_roi"] = 0.0
    elif merged["tp2_roi"] <= merged["tp1_roi"]:
        merged["tp2_roi"] = max(merged["tp1_roi"] + 0.01, DEFAULT_POLICY["tp2_roi"])
    for key in ("tp1_close_pct", "tp2_close_pct"):
        try:
            merged[key] = min(1.0, max(0.0, float(merged.get(key, DEFAULT_POLICY[key]))))
        except (TypeError, ValueError):
            merged[key] = DEFAULT_POLICY[key]
    if bool(merged.get("single_tp_only", False)):
        merged["tp1_close_pct"], merged["tp2_close_pct"] = 1.0, 0.0
    elif merged["tp1_close_pct"] + merged["tp2_close_pct"] <= 0:
        merged["tp1_close_pct"], merged["tp2_close_pct"] = 0.60, 0.40
    try:
        merged["max_margin_usdt"] = max(1.0, float(merged.get("max_margin_usdt", 6.0)))
    except (TypeError, ValueError):
        merged["max_margin_usdt"] = 6.0
    try:
        merged["post_close_symbol_cooldown_minutes"] = max(
            1, int(merged.get("post_close_symbol_cooldown_minutes", 15))
        )
    except (TypeError, ValueError):
        merged["post_close_symbol_cooldown_minutes"] = 15
    sides = merged.get("allowed_sides") or ["LONG", "SHORT"]
    if isinstance(sides, str):
        sides = [s.strip().upper() for s in sides.split(",") if s.strip()]
    merged["allowed_sides"] = [
        s for s in (str(x).upper() for x in sides) if s in {"LONG", "SHORT"}
    ] or ["LONG", "SHORT"]
    merged["single_tp_only"] = bool(merged.get("single_tp_only", False))
    merged["require_htf_ema_vwap_alignment"] = bool(
        merged.get("require_htf_ema_vwap_alignment", False)
    )
    return merged


def load_policy(force: bool = False) -> dict[str, Any]:
    """Read the policy every caller tick; hot changes apply immediately."""
    global _CACHE, _CACHE_MTIME
    path = resolve_policy_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return dict(DEFAULT_POLICY)
    with _LOCK:
        if not force and _CACHE is not None and mtime == _CACHE_MTIME:
            return dict(_CACHE)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            _CACHE = _normalize(raw if isinstance(raw, dict) else {})
        except Exception:
            _CACHE = dict(DEFAULT_POLICY)
        _CACHE_MTIME = mtime
        return dict(_CACHE)


def policy_get(key: str, default: Any = None) -> Any:
    return load_policy().get(key, DEFAULT_POLICY.get(key, default))


def save_policy(
    policy: dict[str, Any],
    *,
    notify_change: bool = True,
    source: str = "strategy_policy",
) -> Path:
    """Atomically persist the hot-reload policy.

    By default every persisted behavioural change emits the mandatory unified
    Telegram system-change alert. Callers that already send a richer alert
    (strategy switch, self-improvement diagnosis) pass ``notify_change=False``
    so the operator receives exactly one message per change.
    """
    global _CACHE, _CACHE_MTIME
    path = resolve_policy_path()
    before = load_policy(force=True)
    normalized = _normalize(policy)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{int(time.time() * 1000)}.tmp")
    tmp.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    with _LOCK:
        _CACHE = dict(normalized)
        try:
            _CACHE_MTIME = path.stat().st_mtime
        except OSError:
            _CACHE_MTIME = time.time()

    if notify_change:
        try:
            from services.system_change_alerts import (
                build_param_diff,
                notify_system_change,
            )

            diff = build_param_diff(before, normalized, max_items=24)
            if diff:
                notify_system_change(
                    event_type="POLICY_HOT_RELOAD",
                    trigger_source=str(source or "Policy Hot-Reload"),
                    old_strategy=str(before.get("strategy_mode") or "n/a"),
                    new_strategy=str(normalized.get("strategy_mode") or "n/a"),
                    status="ACTIVE",
                    impact_summary=(
                        "New entry ticks use the updated strategy policy; existing "
                        "open positions keep their Guardian SL/TP protection."
                    ),
                    param_diff=diff,
                    reason=str(
                        normalized.get("diagnosis_summary")
                        or normalized.get("expected_impact")
                        or "Strategy policy hot-reloaded."
                    ),
                    metadata={"path": str(path)},
                )
        except Exception as exc:  # pragma: no cover - never break a policy write
            logger.debug("policy change alert skipped: %s", exc)
    return path


def effective_allowed_sides(
    policy: dict[str, Any] | None = None,
    *,
    open_positions: int | None = None,
) -> list[str]:
    """Resolve entry sides, escaping a flat-state single-side deadlock.

    ``CAPITAL_PROTECTION_STANDBY`` may legitimately restrict LIVE to one side,
    but when the portfolio is flat and that sole side is circuit-breaker
    blocked, a single-sided lock means the engine can never evaluate any setup.
    If ``flat_state_bidirectional`` is explicitly enabled in the policy (and
    the mandatory 15m/1h EMA+VWAP alignment remains on), expose the opposite
    side for evaluation too.  The circuit breaker, anti-pump structure gate and
    RAG veto still decide whether either side actually executes.
    """
    p = policy if policy is not None else load_policy()
    sides = [str(x).strip().upper() for x in (p.get("allowed_sides") or ["LONG", "SHORT"])]
    sides = [s for s in sides if s in {"LONG", "SHORT"}] or ["LONG", "SHORT"]
    if (
        open_positions == 0
        and bool(p.get("flat_state_bidirectional", False))
        and len(set(sides)) == 1
        and bool(p.get("require_htf_ema_vwap_alignment", True))
    ):
        other = "SHORT" if sides[0] == "LONG" else "LONG"
        if other not in sides:
            sides.append(other)
    return sides


def side_allowed(
    side: str,
    policy: dict[str, Any] | None = None,
    *,
    open_positions: int | None = None,
) -> bool:
    """True when ``side`` may be evaluated under the effective policy."""
    return str(side or "").strip().upper() in set(
        effective_allowed_sides(policy, open_positions=open_positions)
    )


__all__ = [
    "DEFAULT_POLICY",
    "effective_allowed_sides",
    "load_policy",
    "policy_get",
    "resolve_policy_path",
    "save_policy",
    "side_allowed",
]
