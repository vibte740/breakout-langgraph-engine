"""Hard, zero-bypass Coin Blacklist & $1B Market Cap Floor Guard.

Single source of truth for:
  * Hard $1,000,000,000 ($1B) minimum market cap floor (``BLOCKED_MARKET_CAP_LT_1B``)
  * Permanent coin blacklist (``BLOCKED_BLACKLIST``) loaded from
    ``data/coin_blacklist.json`` and unioned with hardcoded fail-safe defaults so
    no missing/corrupted file can ever fail open.
  * Symbol normalization stripping ``-``, ``/``, ``_``, ``:USDT``, ``-USDT-SWAP``,
    ``-SWAP``, ``USDT``, ``USDC``, ``USD``, ``BUSD``, ``PERP`` plus safe
    multiplier-variant matching (e.g. ``1000PEPE`` <-> ``PEPE``, ``1000INIT``)
    without false-positiving on unrelated tokens like ``CAKEUSDT``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BLOCKED_BLACKLIST_REASON = "BLOCKED_BLACKLIST"
BLOCKED_MARKET_CAP_REASON = "BLOCKED_MARKET_CAP_LT_1B"
MIN_MARKET_CAP_USD: float = 1_000_000_000.0

DEFAULT_BLACKLISTED_BASE_ASSETS: frozenset[str] = frozenset(
    {
        "BTW",
        "NIGHT",
        "VVV",
        "ASTER",
        "CC",
        "MMT",
        "INIT",
        "PIEVERSE",
        "BLESS",
        "AKE",
        "EVAA",
        "ACT",
        "ACE",
        "XDC",
        "LIT",
        "BLUR",
        "1000PEPE",
        "WLFI",
        "ARIA",
        "AGT",
        "ICNT",
        "FIGHT",
        "BULLA",
        "HANA",
        "VANA",
        "RIVER",
        "XAU",
    }
)

DEFAULT_BLACKLISTED_EXACT_SYMBOLS: frozenset[str] = frozenset(
    {
        "BTWUSDT",
        "NIGHTUSDT",
        "VVVUSDT",
        "ASTERUSDT",
        "CCUSDT",
        "MMTUSDT",
        "INITUSDT",
        "INIT-USDT-SWAP",
        "PIEVERSEUSDT",
        "PIEVERSE-USDT-SWAP",
        "BLESSUSDT",
        "AKEUSDT",
        "EVAAUSDT",
        "ACTUSDT",
        "ACT-USDT-SWAP",
        "ACEUSDT",
        "XDCUSDT",
        "LITUSDT",
        "BLURUSDT",
        "1000PEPEUSDT",
        "1000PEPE-USDT-SWAP",
        "PEPEUSDT",
        "PEPE-USDT-SWAP",
        "WLFIUSDT",
        "ARIAUSDT",
        "AGTUSDT",
        "ICNTUSDT",
        "FIGHTUSDT",
        "BULLAUSDT",
        "HANAUSDT",
        "VANAUSDT",
        "RIVERUSDT",
        "XAUUSDT",
        "XAUTUSDT",
    }
)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {
    "path": "",
    "mtime": -1.0,
    "base_assets": set(DEFAULT_BLACKLISTED_BASE_ASSETS),
    "exact_symbols": set(DEFAULT_BLACKLISTED_EXACT_SYMBOLS),
    "norm_exact_symbols": set(),
    "stripped_bases": set(),
}

_MULTIPLIER_PREFIX_RE = re.compile(r"^(?:1000000|100000|10000|1000|100|10|1M)(?=[A-Z])")
_QUOTE_SUFFIXES = (
    "/USDT:USDT",
    ":USDT",
    "-USDT-SWAP",
    "_USDT_SWAP",
    "-USD-SWAP",
    "-USDT-PERP",
    "-USD-PERP",
    "-PERP",
    "PERP",
    "-SWAP",
    "SWAP",
    "-USDT",
    "/USDT",
    "_USDT",
    "-USDC",
    "/USDC",
    "_USDC",
    "-BUSD",
    "/BUSD",
    "-USD",
    "/USD",
    "USDT",
    "USDC",
    "BUSD",
    "FDUSD",
    "USD",
)


def _candidate_blacklist_paths() -> list[Path]:
    paths: list[Path] = []
    env_path = str(os.getenv("COIN_BLACKLIST_PATH") or "").strip()
    if env_path:
        paths.append(Path(env_path))
    repo_root = Path(__file__).resolve().parent.parent
    paths.append(repo_root / "data" / "coin_blacklist.json")
    paths.append(Path("/app/data/coin_blacklist.json"))
    paths.append(Path("/app/engine_data/coin_blacklist.json"))
    return paths


def resolve_blacklist_path() -> Path:
    for candidate in _candidate_blacklist_paths():
        if candidate.exists():
            return candidate
    return _candidate_blacklist_paths()[0]


def normalize_symbol_for_blacklist(symbol: str | None) -> tuple[str, str]:
    """Return ``(normalized_symbol, base_asset)`` for blacklist matching.

    Strips whitespace, uppercases, removes exchange/contract suffixes
    (``:USDT``, ``-USDT-SWAP``, ``-SWAP``, ``USDT``, etc.) and separators
    (``-``, ``/``, ``_``, ``:``).
    """
    raw = str(symbol or "").strip().upper()
    if not raw:
        return "", ""

    # Preserve first delimited segment as a hint before stripping separators.
    parts = [p for p in re.split(r"[-/_:\s]+", raw) if p]
    first_token = parts[0] if parts else raw

    # Compact canonical symbol (e.g. INIT-USDT-SWAP -> INITUSDT, BTC/USDT:USDT -> BTCUSDT).
    compact = raw
    for rep in ("/USDT:USDT", "-USDT-SWAP", "_USDT_SWAP", "-USDT-PERP"):
        if compact.endswith(rep):
            compact = compact[: -len(rep)] + "USDT"
    compact = compact.replace(":USDT", "").replace("-SWAP", "").replace("SWAP", "")
    compact = re.sub(r"[-/_:\s]+", "", compact)

    # Extract base asset by iteratively stripping known quote/contract suffixes.
    base = raw
    changed = True
    while changed and base:
        changed = False
        for suffix in _QUOTE_SUFFIXES:
            if base.endswith(suffix) and len(base) > len(suffix):
                base = base[: -len(suffix)]
                changed = True
                break
    base = re.sub(r"[-/_:\s]+", "", base)
    if not base:
        base = re.sub(r"[-/_:\s]+", "", first_token)
    return compact, base


def _strip_multiplier(token: str) -> str:
    return _MULTIPLIER_PREFIX_RE.sub("", token)


def _rebuild_sets(
    base_assets: set[str],
    exact_symbols: set[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    bases = {b.strip().upper() for b in base_assets if b and b.strip()}
    exacts = {s.strip().upper() for s in exact_symbols if s and s.strip()}
    norm_exacts: set[str] = set()
    stripped_bases: set[str] = set()

    for b in bases:
        norm_sym, norm_base = normalize_symbol_for_blacklist(b)
        if norm_base:
            stripped_bases.add(norm_base)
            stripped_bases.add(_strip_multiplier(norm_base))
        if norm_sym:
            norm_exacts.add(norm_sym)

    for s in exacts:
        norm_sym, norm_base = normalize_symbol_for_blacklist(s)
        if norm_sym:
            norm_exacts.add(norm_sym)
        if norm_base:
            stripped_bases.add(norm_base)
            stripped_bases.add(_strip_multiplier(norm_base))

    # Remove empty strings defensively.
    bases.discard("")
    exacts.discard("")
    norm_exacts.discard("")
    stripped_bases.discard("")
    return (
        frozenset(bases),
        frozenset(exacts),
        frozenset(norm_exacts),
        frozenset(stripped_bases),
    )


def _load_blacklist_sets() -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    path = resolve_blacklist_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = -1.0

    with _LOCK:
        if (
            _CACHE["path"] == str(path)
            and _CACHE["mtime"] == mtime
            and _CACHE["norm_exact_symbols"]
        ):
            return (
                _CACHE["base_assets"],
                _CACHE["exact_symbols"],
                _CACHE["norm_exact_symbols"],
                _CACHE["stripped_bases"],
            )

        base_assets = set(DEFAULT_BLACKLISTED_BASE_ASSETS)
        exact_symbols = set(DEFAULT_BLACKLISTED_EXACT_SYMBOLS)

        if mtime >= 0.0:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    for item in payload.get("base_assets") or []:
                        if isinstance(item, str) and item.strip():
                            base_assets.add(item.strip().upper())
                    for item in payload.get("exact_symbols") or []:
                        if isinstance(item, str) and item.strip():
                            exact_symbols.add(item.strip().upper())
            except Exception as exc:
                logger.warning("coin_blacklist.json unreadable (%s): %s; using fail-safe defaults", path, exc)

        b_set, e_set, ne_set, sb_set = _rebuild_sets(base_assets, exact_symbols)
        _CACHE["path"] = str(path)
        _CACHE["mtime"] = mtime
        _CACHE["base_assets"] = b_set
        _CACHE["exact_symbols"] = e_set
        _CACHE["norm_exact_symbols"] = ne_set
        _CACHE["stripped_bases"] = sb_set
        return b_set, e_set, ne_set, sb_set


def get_blacklisted_assets() -> tuple[frozenset[str], frozenset[str]]:
    """Return ``(base_assets, exact_symbols)`` currently enforced."""
    b_set, e_set, _, _ = _load_blacklist_sets()
    return b_set, e_set


def is_blacklisted(symbol: str | None) -> bool:
    """Return True if ``symbol`` matches any blacklisted base asset or exact symbol.

    Handles raw exchange formats (``INIT-USDT-SWAP``, ``INIT/USDT:USDT``,
    ``1000PEPEUSDT``, ``PEPE-USDT-SWAP``, ``act_usdt``, ``XAU/USDT:USDT``) while
    avoiding false positives on unrelated symbols (e.g. ``CAKEUSDT`` != ``AKE``).
    """
    raw = str(symbol or "").strip().upper()
    if not raw:
        return False

    base_assets, exact_symbols, norm_exacts, stripped_bases = _load_blacklist_sets()

    if raw in exact_symbols or raw in base_assets:
        return True

    compact, base = normalize_symbol_for_blacklist(raw)
    if compact in norm_exacts or compact in exact_symbols or compact in base_assets:
        return True
    if base in base_assets or base in stripped_bases:
        return True

    stripped = _strip_multiplier(base)
    if stripped and (stripped in base_assets or stripped in stripped_bases):
        return True

    # Check delimited first token (e.g. "INIT-USD-250627" -> "INIT").
    parts = [p for p in re.split(r"[-/_:\s]+", raw) if p]
    if parts:
        tok = parts[0]
        if tok in base_assets or tok in stripped_bases or _strip_multiplier(tok) in stripped_bases:
            return True

    return False


def enforce_min_market_cap_floor(configured_min: float | None = None) -> float:
    """Return the effective minimum market cap, never below $1,000,000,000 ($1B)."""
    try:
        val = float(configured_min or 0.0)
    except (TypeError, ValueError):
        val = 0.0
    return max(MIN_MARKET_CAP_USD, val)


def resolve_cached_market_cap_usd(symbol: str | None) -> float | None:
    """Look up a symbol's base asset in ``data/market_cap_cache.json`` if present."""
    _, base = normalize_symbol_for_blacklist(symbol)
    if not base:
        return None
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        Path(str(os.getenv("MARKET_CAP_CACHE_PATH") or "").strip())
        if os.getenv("MARKET_CAP_CACHE_PATH")
        else None,
        repo_root / "data" / "market_cap_cache.json",
        Path("/app/data/market_cap_cache.json"),
    ]
    for path in candidates:
        if path is None or not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cache = data.get("cache") if isinstance(data, dict) else None
            if isinstance(cache, dict):
                if base in cache:
                    return float(cache[base])
                stripped = _strip_multiplier(base)
                if stripped and stripped in cache:
                    return float(cache[stripped])
        except Exception:
            continue
    return None


def is_market_cap_eligible(
    market_cap_usd: float | None,
    *,
    min_market_cap_usd: float = MIN_MARKET_CAP_USD,
) -> tuple[bool, str]:
    """Verify ``market_cap_usd >= $1,000,000,000``. Rejects missing/unverified caps."""
    floor = enforce_min_market_cap_floor(min_market_cap_usd)
    if market_cap_usd is None:
        return False, BLOCKED_MARKET_CAP_REASON
    try:
        mc = float(market_cap_usd)
    except (TypeError, ValueError):
        return False, BLOCKED_MARKET_CAP_REASON
    if mc < floor:
        return False, BLOCKED_MARKET_CAP_REASON
    return True, "ok"


def log_blacklist_block(
    symbol: str | None,
    *,
    broker: str = "",
    side: str = "",
    source: str = "",
    log: logging.Logger | None = None,
) -> str:
    """Emit standardized audit log line for every blocked blacklist attempt."""
    msg = (
        f"BLACKLIST_BLOCK | Broker={str(broker or 'UNKNOWN').upper()} "
        f"| Symbol={str(symbol or '').upper()} "
        f"| Side={str(side or 'NONE').upper()} "
        f"| Source={str(source or 'unknown')}"
    )
    (log or logger).warning(msg)
    return msg


def add_to_permanent_blacklist(symbol: str | None, *, reason: str = "repeat_whipsaw") -> bool:
    """Atomically append a repeat-whipsaw coin to ``data/coin_blacklist.json``."""
    compact, base = normalize_symbol_for_blacklist(symbol)
    if not base and not compact:
        return False
    path = resolve_blacklist_path()
    try:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            payload = {
                "version": 1,
                "reason": BLOCKED_BLACKLIST_REASON,
                "base_assets": sorted(DEFAULT_BLACKLISTED_BASE_ASSETS),
                "exact_symbols": sorted(DEFAULT_BLACKLISTED_EXACT_SYMBOLS),
            }
        if not isinstance(payload, dict):
            payload = {}
        bases = [str(x).strip().upper() for x in (payload.get("base_assets") or []) if x]
        exacts = [str(x).strip().upper() for x in (payload.get("exact_symbols") or []) if x]
        changed = False
        if base and base not in bases:
            bases.append(base)
            changed = True
        ticker = compact if compact.endswith("USDT") else (f"{base}USDT" if base else compact)
        if ticker and ticker not in exacts:
            exacts.append(ticker)
            changed = True
        if changed or not path.exists():
            payload["base_assets"] = bases
            payload["exact_symbols"] = exacts
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            with _LOCK:
                _CACHE["mtime"] = -1.0
            logger.warning(
                "BLACKLIST_AUTO_PROMOTE | Symbol=%s | Base=%s | Reason=%s",
                ticker,
                base,
                reason,
            )
        return True
    except Exception as exc:
        logger.warning("add_to_permanent_blacklist failed for %s: %s", symbol, exc)
        return False
