"""Canonical strategy display labels for the panel & dispatched payloads.

Every engine signal carries BOTH:
  * ``strategy_id`` — the exact registered node id (``scalp_vwap_reversion``),
  * ``strategy`` / ``strategy_label`` — the human panel badge
    (``STRATEGY_A`` / ``STRATEGY_B / BURST`` / ``STRATEGY_C``).

Mapping (parallel-isolated nodes -> legacy A/B/C badges):
  * liquidity-sweep family          -> STRATEGY_A
  * momentum-burst family           -> STRATEGY_B / BURST
  * vwap / ema / bb / rsi scalps    -> STRATEGY_C
"""
from __future__ import annotations

STRATEGY_A = "STRATEGY_A"
STRATEGY_B = "STRATEGY_B"
STRATEGY_C = "STRATEGY_C"
STRATEGY_D = "STRATEGY_D"
STRATEGY_E = "STRATEGY_E"
UNTAGGED = "EXTERNAL / UNTAGGED"


def strategy_display_label(strategy_id: str | None) -> str:
    """Map any internal strategy id to its panel badge label."""
    sid = str(strategy_id or "").strip().lower()
    if not sid:
        return UNTAGGED
    if sid in {"strategy_d", "strategy d", "strategy-d"}:
        return STRATEGY_D
    if sid in {"strategy_e", "strategy_e_micro", "strategy e", "strategy-e"}:
        return STRATEGY_E
    if "liquidity_sweep" in sid:
        return STRATEGY_A
    if "momentum_burst" in sid or "burst" in sid:
        return STRATEGY_B
    if sid in {"strategy_a", "strategy_a_micro"}:
        return STRATEGY_A
    if sid in {"strategy_b", "strategy_b_micro"}:
        return STRATEGY_B
    if sid.startswith("scalp_") or sid in {"strategy_c", "strategy_c_micro"}:
        return STRATEGY_C
    return sid.upper()
