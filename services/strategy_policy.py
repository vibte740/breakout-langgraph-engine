"""Hot-reloadable live strategy policy shared by every trading gate."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any

DEFAULT_POLICY: dict[str, Any] = {
    "policy_updated": True,
    "strategy_mode": "TREND_PULLBACK_15M",
    "allowed_sides": ["LONG", "SHORT"],
    "block_short_if_1h_pump_above_pct": 2.0,
    "require_htf_ema_vwap_alignment": True,
    "sl_atr_multiplier": 1.8,
    "sl_roi_min": 0.08,
    "sl_roi_max": 0.12,
    "single_tp_only": True,
    "tp1_roi": 0.12,
    "post_close_symbol_cooldown_minutes": 30,
    "max_margin_usdt": 6.0,
    "diagnosis_summary": "Safe baseline policy",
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
    for key in ("sl_roi_min", "sl_roi_max", "tp1_roi"):
        try:
            merged[key] = max(0.01, float(merged.get(key, DEFAULT_POLICY[key])))
        except (TypeError, ValueError):
            merged[key] = DEFAULT_POLICY[key]
    if merged["sl_roi_min"] > merged["sl_roi_max"]:
        merged["sl_roi_min"] = merged["sl_roi_max"]
    try:
        merged["max_margin_usdt"] = max(1.0, float(merged.get("max_margin_usdt", 6.0)))
    except (TypeError, ValueError):
        merged["max_margin_usdt"] = 6.0
    try:
        merged["post_close_symbol_cooldown_minutes"] = max(
            1, int(merged.get("post_close_symbol_cooldown_minutes", 30))
        )
    except (TypeError, ValueError):
        merged["post_close_symbol_cooldown_minutes"] = 30
    sides = merged.get("allowed_sides") or ["LONG", "SHORT"]
    if isinstance(sides, str):
        sides = [s.strip().upper() for s in sides.split(",") if s.strip()]
    merged["allowed_sides"] = [
        s for s in (str(x).upper() for x in sides) if s in {"LONG", "SHORT"}
    ] or ["LONG", "SHORT"]
    merged["single_tp_only"] = bool(merged.get("single_tp_only", True))
    merged["require_htf_ema_vwap_alignment"] = bool(
        merged.get("require_htf_ema_vwap_alignment", True)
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


def save_policy(policy: dict[str, Any]) -> Path:
    global _CACHE, _CACHE_MTIME
    path = resolve_policy_path()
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
    return path


__all__ = [
    "DEFAULT_POLICY",
    "load_policy",
    "policy_get",
    "resolve_policy_path",
    "save_policy",
]
