"""Permanent, zero-bypass hard coin blacklist shared across all brokers and modes.

Blocks blacklisted base assets (e.g. ``SUI``, ``ADA``) across every quote/swap/perp
format (``SUI``, ``SUIUSDT``, ``SUI-USDT-SWAP``, ``SUI/USDT:USDT``, ``SUI-PERP``,
``SUIUSDC``, etc.), every broker (``OKX``, ``BINANCE``, ``BYBIT``, etc.), and every
mode (``LIVE`` and ``DEMO``) with zero override or bypass.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any

BLOCKED_BLACKLIST = "BLOCKED_BLACKLIST"

HARD_BLACKLIST_BASES: frozenset[str] = frozenset({"SUI", "ADA"})

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"path": "", "mtime": -1.0, "bases": HARD_BLACKLIST_BASES}


def normalize_blacklist_base(symbol: str | None) -> str:
    """Normalize any trading pair/swap/perp format to its uppercase base asset."""
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    for suffix in (
        "/USDT:USDT",
        "-USDT-SWAP",
        "_USDT_SWAP",
        "-USDT-PERP",
        "_USDT_PERP",
        "-USDC-SWAP",
        "-USD-SWAP",
        ":USDT",
        ":USDC",
        "-SWAP",
        "_SWAP",
        "SWAP",
        "-PERP",
        "_PERP",
        "PERP",
        "-USDT",
        "/USDT",
        "_USDT",
        "-USDC",
        "/USDC",
        "_USDC",
        "-USD",
        "/USD",
        "_USD",
        "USDT",
        "USDC",
        "USD",
    ):
        if raw.endswith(suffix) and len(raw) > len(suffix):
            raw = raw[: -len(suffix)]
    raw = raw.replace("/", "").replace("-", "").replace(":", "").replace("_", "").strip()
    for tail in ("USDT", "USDC", "USD"):
        if raw.endswith(tail) and len(raw) > len(tail):
            raw = raw[: -len(tail)]
    return raw


def _resolve_blacklist_json_path() -> Path:
    env_path = str(os.getenv("COIN_BLACKLIST_PATH", "") or "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "coin_blacklist.json"


def load_hard_blacklist_bases() -> frozenset[str]:
    """Return mtime-cached union of static HARD_BLACKLIST_BASES and data/coin_blacklist.json."""
    path = _resolve_blacklist_json_path()
    path_str = str(path)
    try:
        mtime = path.stat().st_mtime if path.is_file() else -1.0
    except OSError:
        mtime = -1.0
    with _CACHE_LOCK:
        if _CACHE["path"] == path_str and _CACHE["mtime"] == mtime:
            return _CACHE["bases"]
    bases = set(HARD_BLACKLIST_BASES)
    if mtime >= 0.0:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for key in ("hard_blacklist_bases", "hard_blacklist_variants", "symbols"):
                    vals = loaded.get(key)
                    if isinstance(vals, list):
                        for item in vals:
                            b = normalize_blacklist_base(str(item))
                            if b:
                                bases.add(b)
        except Exception:
            pass
    frozen = frozenset(bases)
    with _CACHE_LOCK:
        _CACHE["path"] = path_str
        _CACHE["mtime"] = mtime
        _CACHE["bases"] = frozen
    return frozen


def is_hard_blacklisted(symbol: str | None) -> tuple[bool, str]:
    """Return ``(True, normalized_base)`` if ``symbol`` is permanently hard-blacklisted."""
    base = normalize_blacklist_base(symbol)
    if not base:
        return False, ""
    if base in load_hard_blacklist_bases():
        return True, base
    return False, base
