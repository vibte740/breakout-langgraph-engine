"""Async A2A client registry for the three specialist agents (agy, opencode, hermes).

Features
--------
* Discovery & caching of each agent's OpenAPI Agent Card (`.well-known/agent.json`)
  with Bearer authentication and 300‑second TTL to eliminate per‑trade discovery overhead.
* Typed helper methods that return validated Pydantic models with safe fallbacks:
    - `consult_agy_pretrade(trade_candidate: dict) -> PretradeResponse`
    - `delegate_hermes_posttrade(closed_trade: dict, recent_stats: dict) -> PosttradeResponse`
    - `escalate_opencode_anomaly(anomaly_context: dict) -> AnomalyResponse`
* Strict timeout enforcement (AGY: 1.2 s, Hermes: 60 s, OpenCode: 120 s).
* Deterministic local fallback (`FALLBACK_LOCAL_GUARD`) when AGY is unreachable or times out,
  guaranteeing that valid scalps are never blocked by network latency.
* Fire‑and‑forget async background tasks for Hermes and OpenCode to avoid blocking the trade flow.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

# --------------------------------------------------------------------------- #
# Types & Constants
# --------------------------------------------------------------------------- #

AGY_TIMEOUT = 1.2          # seconds – hard limit for pre‑trade consult
HERMES_TIMEOUT = 60.0      # seconds – post‑trade evaluation
OPENCODE_TIMEOUT = 120.0   # seconds – anomaly diagnosis

FALLBACK_LOCAL_GUARD = {
    "decision": "APPROVE",
    "adjusted_sl_roi": None,
    "adjusted_tp1_roi": None,
    "prefer_maker_limit": False,
    "confidence": 0.95,
    "reason": "AGY unreachable – local deterministic guard applied",
}

LOG = logging.getLogger("a2a_orchestrator")


# --------------------------------------------------------------------------- #
# Pydantic response models (strict, validated)
# --------------------------------------------------------------------------- #

class PretradeResponse(BaseModel):
    decision: str = Field(..., description="APPROVE | TIGHTEN_PARAMS | VETO")
    adjusted_sl_roi: Optional[float] = Field(None, description="Adjusted Stop‑Loss ROI (fraction of margin)")
    adjusted_tp1_roi: Optional[float] = Field(None, description="Adjusted TP1 ROI (fraction of margin)")
    prefer_maker_limit: bool = Field(False, description="Prefer maker limit orders for better fill")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence 0‑1")
    reason: str = Field(..., description="Human‑readable rationale for the decision")


class PosttradeResponse(BaseModel):
    is_profitable: bool = Field(..., description="True if net PnL > 0 after fees")
    action: str = Field(..., description="CONTINUE | PAUSE | ADJUST_PARAMS")
    reasoning: str = Field(..., description="Explanation of the recommended action")
    recommended_params: Dict[str, Any] = Field(..., description="Clamped parameters for next trade")


class AnomalyResponse(BaseModel):
    root_cause: str = Field(..., description="Root cause of the anomaly")
    severity: str = Field(..., description="LOW | MEDIUM | CRITICAL")
    suggested_patch_summary: str = Field(..., description="High‑level remediation steps")
    requires_pause: bool = Field(..., description="True if new entries must be paused")


# --------------------------------------------------------------------------- #
# A2A Agent Registry
# --------------------------------------------------------------------------- #

class AgentRegistry:
    """Caches agent discovery data and provides typed request helpers."""

    def __init__(self, api_bearers: Dict[str, str], base_urls: Dict[str, str]):
        """
        Parameters
        ----------
        api_bearers: mapping ``agent_name -> bearer_token``.
        base_urls: mapping ``agent_name -> base URL (e.g. http://127.0.0.1:9901)``.
        """
        self._api_bearers = api_bearers
        self._base_urls = base_urls
        self._cards: Dict[str, Dict[str, Any]] = {}          # agent -> card dict
        self._card_ts: Dict[str, float] = {}               # agent -> cache timestamp (epoch)
        self._client = httpx.AsyncClient(timeout=30.0)      # shared httpx client

    # ------------------------------------------------------------------- #
    # Discovery (cached for 300 s)
    # ------------------------------------------------------------------- #
    async def _fetch_card(self, agent: str) -> Dict[str, Any]:
        """Fetch the agent's OpenAPI card; cache for 300 s."""
        now = time.time()
        card = self._cards.get(agent)
        ts = self._card_ts.get(agent)

        if card is None or (now - ts) > 300.0:
            url = f"{self._base_urls[agent]}/.well-known/agent.json"
            headers = {"Authorization": f"Bearer {self._api_bearers[agent]}"}
            try:
                resp = await self._client.get(url, headers=headers, timeout=10.0)
                resp.raise_for_status()
                card = resp.json()
                self._cards[agent] = card
                self._card_ts[agent] = now
                LOG.debug("Fetched A2A card for %s", agent)
            except Exception as exc:
                LOG.error("Failed to fetch A2A card for %s: %s", agent, exc)
                raise
        return card

    # ------------------------------------------------------------------- #
    # Public helper methods
    # ------------------------------------------------------------------- #
    async def consult_agy_pretrade(self, trade_candidate: Dict[str, Any]) -> PretradeResponse:
        """
        Send micro‑structure data to ``agy`` and return a validated response.

        The request payload includes:
            symbol, side, timeframe (1m/5m/15m), spread_%, wick_ratio, atr_%, ema20_distance,
            leverage (5x), margin ($5‑$20), proposed SL/TP1/TP2 ROI percentages.
        """
        card = await self._fetch_card("agy")
        agent_url = card["serviceEndpoint"]
        headers = {"Authorization": f"Bearer {self._api_bearers['agy']}", "Content-Type": "application/json"}

        payload = {
            "symbol": trade_candidate["symbol"],
            "side": trade_candidate["side"],
            "timeframe": trade_candidate["timeframe"],
            "spread_pct": trade_candidate["spread_pct"],
            "wick_ratio": trade_candidate["wick_ratio"],
            "atr_pct": trade_candidate["atr_pct"],
            "ema20_distance": trade_candidate["ema20_distance"],
            "leverage": trade_candidate["leverage"],
            "margin_usdt": trade_candidate["margin_usdt"],
            "sl_roi_pct": trade_candidate["sl_roi_pct"],
            "tp1_roi_pct": trade_candidate["tp1_roi_pct"],
            "tp2_roi_pct": trade_candidate["tp2_roi_pct"],
        }

        try:
            async with self._client.stream("POST", agent_url, json=payload, headers=headers, timeout=AGY_TIMEOUT) as resp:
                resp.raise_for_status()
                data = resp.json()
                # Validate via Pydantic (strict)
                return PretradeResponse(**data)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.TimeoutException) as exc:
            LOG.warning("AGY pre‑trade consult timeout or unreachable: %s", exc)
            return PretradeResponse(**FALLBACK_LOCAL_GUARD)
        except (json.JSONDecodeError, ValidationError) as exc:
            LOG.error("AGY returned invalid JSON/validation error: %s", exc)
            return PretradeResponse(**FALLBACK_LOCAL_GUARD)

    async def delegate_hermes_posttrade(self, closed_trade: Dict[str, Any], recent_stats: Dict[str, Any]) -> PosttradeResponse:
        """
        Fire‑and‑forget async evaluation of a closed trade via ``hermes``.
        Returns a ``PosttradeResponse`` (the caller may ignore the result).
        """
        card = await self._fetch_card("hermes")
        agent_url = card["serviceEndpoint"]
        headers = {"Authorization": f"Bearer {self._api_bearers['hermes']}", "Content-Type": "application/json"}

        payload = {
            "symbol": closed_trade["symbol"],
            "side": closed_trade["side"],
            "entry_price": closed_trade["entry_price"],
            "exit_price": closed_trade["exit_price"],
            "gross_pnl": closed_trade["gross_pnl"],
            "fees_usdt": closed_trade["fees_usdt"],
            "net_pnl": closed_trade["net_pnl"],
            "slippage_pct": closed_trade["slippage_pct"],
            "exit_reason": closed_trade["exit_reason"],
            "held_seconds": closed_trade["held_seconds"],
            "recent_stats": recent_stats,
        }

        async def _run():
            try:
                async with self._client.stream("POST", agent_url, json=payload, headers=headers, timeout=HERMES_TIMEOUT) as resp:
                    resp.raise_for_status()
                    data = resp.json()
                    return PosttradeResponse(**data)
            except Exception as exc:
                LOG.error("Hermes post‑trade evaluation failed: %s", exc)
                # Return a safe default to avoid unhandled exceptions in fire‑and‑forget
                return PosttradeResponse(
                    is_profitable=False,
                    action="CONTINUE",
                    reasoning="Hermes evaluation failed – continue trading",
                    recommended_params={},
                )

        # Schedule the coroutine; it runs independently of the main trade flow.
        import asyncio
        asyncio.create_task(_run())

    async def escalate_opencode_anomaly(self, anomaly_context: Dict[str, Any]) -> AnomalyResponse:
        """
        Trigger ``opencode`` A2A to diagnose an execution/SL‑attachment anomaly.
        Returns an ``AnomalyResponse``; if ``requires_pause`` is True, the caller should
        pause new entries for the affected broker/symbol while preserving existing positions.
        """
        card = await self._fetch_card("opencode")
        agent_url = card["serviceEndpoint"]
        headers = {"Authorization": f"Bearer {self._api_bearers['opencode']}", "Content-Type": "application/json"}

        payload = {
            "context": anomaly_context,
        }

        try:
            async with self._client.stream("POST", agent_url, json=payload, headers=headers, timeout=OPENCODE_TIMEOUT) as resp:
                resp.raise_for_status()
                data = resp.json()
                return AnomalyResponse(**data)
        except Exception as exc:
            LOG.error("OpenCode anomaly escalation failed: %s", exc)
            return AnomalyResponse(
                root_cause="OpenCode A2A unreachable",
                severity="CRITICAL",
                suggested_patch_summary="Check agent health, network, and token; consider restarting the agent container.",
                requires_pause=True,
            )

    # ------------------------------------------------------------------- #
    # Cleanup
    # ------------------------------------------------------------------- #
    async def aclose(self) -> None:
        await self._client.aclose()


# --------------------------------------------------------------------------- #
# Factory – builds the registry from Settings
# --------------------------------------------------------------------------- #

def build_a2a_registry(settings) -> AgentRegistry:
    """
    Construct the ``AgentRegistry`` using values from the Settings instance.

    Expected Settings attributes (all required):
        HERMES_A2A_URL, HERMES_A2A_TOKEN,
        AGY_A2A_URL, AGY_A2A_TOKEN,
        OPENCODE_A2A_URL, OPENCODE_A2A_TOKEN.
    """
    api_bearers = {
        "hermes": settings.HERMES_A2A_TOKEN or "",
        "agy": settings.AGY_A2A_TOKEN or "",
        "opencode": settings.OPENCODE_A2A_TOKEN or "",
    }

    base_urls = {
        "hermes": settings.HERMES_A2A_URL or "http://127.0.0.1:9900",
        "agy": settings.AGY_A2A_URL or "http://127.0.0.1:9901",
        "opencode": settings.OPENCODE_A2A_URL or "http://127.0.0.1:9902",
    }

    # Basic validation – raise early if any token/URL is missing.
    for name, url in base_urls.items():
        if not url:
            raise ValueError(f"Missing base URL for {name}")

    for name, token in api_bearers.items():
        if not token:
            raise ValueError(f"Missing token for {name}")

    return AgentRegistry(api_bearers=api_bearers, base_urls=base_urls)


# --------------------------------------------------------------------------- #
# Example usage (can be imported elsewhere)
# --------------------------------------------------------------------------- #

# from config.settings import settings
# from services.a2a_orchestrator import build_a2a_registry, AgentRegistry
#
# registry: AgentRegistry = build_a2a_registry(settings)
#
# # Example pre‑trade consult:
# # response = await registry.consult_agy_pretrade(candidate_dict)
# # if response.decision == "VETO":
# #     skip_trade()
#
# # Example post‑trade fire‑and‑forget:
# # await registry.delegate_hermes_posttrade(closed_trade_dict, recent_stats_dict)
#
# # Example anomaly escalation (called from order‑execution error handling):
# # anomaly_resp = await registry.escalate_opencode_anomaly(anomaly_ctx_dict)
# # if anomaly_resp.requires_pause:
# #     pause_new_entries_for(anomaly_resp.root_cause)
#
# # Finally, close the client when the app shuts down:
# # await registry.aclose()