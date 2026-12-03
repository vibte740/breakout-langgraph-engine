"""Async webhook service for sending trade signals to external trading bot."""
import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any
import urllib.parse

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
)

from config.settings import get_settings
from services.roi_levels import validate_roi_levels
from services.strategy_policy import policy_get
from services.risk_guards import (
    HARD_MAX_LEVERAGE,
    MAX_MARGIN_USDT,
    MAX_NOTIONAL_USDT,
    MIN_MARGIN_USDT,
    MIN_NOTIONAL_USDT,
)

logger = logging.getLogger(__name__)


class WebhookService:
    """Async HTTP client with retry logic for webhook delivery."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.webhook_timeout),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    def _generate_signature(self, payload: dict[str, Any]) -> str:
        """Generate HMAC signature for webhook authentication."""
        if not self.settings.webhook_secret:
            return ""
        message = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        signature = hmac.new(
            self.settings.webhook_secret.encode(),
            message.encode(),
            hashlib.sha256,
        ).hexdigest()
        return signature

    def _resolve_target_url(self, payload: dict[str, Any]) -> str:
        """Resolve the primary dual-mode URL or a broker-specific LIVE endpoint."""
        base = str(self.settings.webhook_url or "").strip()
        mode = str(getattr(self.settings, "live_webhook_mode", "all") or "all").lower()
        broker = str(payload.get("exchange") or "").strip().lower()
        if mode == "broker" and broker in {"binance", "bybit", "okx"} and base:
            try:
                parts = urllib.parse.urlsplit(base)
                if parts.scheme and parts.netloc:
                    return urllib.parse.urlunsplit(
                        (parts.scheme, parts.netloc, f"/webhook/{broker}", "", "")
                    )
            except Exception:
                pass
        return base

    def _validate_roi_bracket(self, payload: dict[str, Any]) -> tuple[bool, str]:
        """Reject a payload whose SL/TP1/TP2 deviate from the configured ROI profile."""
        entry = float(payload.get("entry_price") or payload.get("entry") or 0.0)
        sl = float(payload.get("stop_loss") or payload.get("sl") or 0.0)
        tp1 = float(payload.get("tp1") or payload.get("take_profit") or 0.0)
        tp2 = float(payload.get("tp2") or 0.0)
        if entry <= 0 or sl <= 0 or tp1 <= 0:
            # Auto-fallback payloads are completed by the receiver.
            return True, "roi_levels_not_in_payload"
        side = str(payload.get("side") or "").strip().lower()
        try:
            leverage = float(payload.get("leverage") or 5)
        except (TypeError, ValueError):
            leverage = 5.0
        return validate_roi_levels(
            entry,
            side,
            leverage,
            sl,
            tp1,
            tp2,
            sl_roi_pct=float(getattr(self.settings, "sl_roi_pct", 0.08)),
            tp1_roi_pct=float(getattr(self.settings, "tp1_roi_pct", 0.09)),
            tp2_roi_pct=float(getattr(self.settings, "tp2_roi_pct", 0.0)),
        )

    @retry(
        wait=wait_exponential_jitter(initial=0.5, max=3.0),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
        reraise=True,
    )
    async def _post_with_retry(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        """POST with automatic retry on network errors."""
        if not self._client:
            raise RuntimeError("WebhookService not initialized (use async context manager)")
        response = await self._client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response

    async def send_signal(self, payload: dict[str, Any], url: str | None = None) -> dict[str, Any]:
        """
        Send trade signal to external trading bot webhook.
        Returns response dict with success status and response data.

        ``url`` overrides the configured ``WEBHOOK_URL`` for a single dispatch
        (used to target one broker endpoint and avoid cross-broker duplicates).
        """
        if not self.settings.webhook_url:
            return {"success": False, "error": "Webhook URL not configured"}

        # Final policy + Qdrant veto guard for every direct webhook dispatch.
        side_raw = str(payload.get("side") or "").strip().upper()
        side_policy = "LONG" if side_raw in {"LONG", "BUY"} else "SHORT" if side_raw in {"SHORT", "SELL"} else ""
        if side_policy and side_policy not in set(policy_get("allowed_sides", ["LONG", "SHORT"]) or []):
            return {"success": False, "error": "policy_side_blocked"}
        if side_policy and str(os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() not in {"0","false","no","off"}:
            try:
                from services.qdrant_rag_memory import get_qdrant_rag_memory

                rag = await asyncio.to_thread(
                    get_qdrant_rag_memory().retrieve_similar_experiences,
                    {
                        "symbol": payload.get("symbol") or payload.get("perp_ticker") or "",
                        "side": side_policy,
                        "strategy": payload.get("strategy") or payload.get("source") or "LANGGRAPH",
                        "change_1h_pct": float(payload.get("change_1h_pct") or 0.0),
                        "atr_pct": float(payload.get("atr_pct_15m") or payload.get("atr_pct") or 0.0),
                        "market_regime_15m": payload.get("market_regime_15m") or payload.get("bias_15m") or "neutral",
                    },
                )
                if rag.get("rag_risk_veto"):
                    return {
                        "success": False,
                        "error": f"RAG_HISTORICAL_VETO: {rag.get('veto_reasons')}",
                        "historical_loss_ids": rag.get("matching_historical_loss_ids"),
                    }
            except Exception as rag_err:
                logger.debug("webhook RAG veto check skipped: %s", rag_err)

        # Determine broker-specific sizing
        broker = str(payload.get("exchange") or "").strip().lower()
        
        # Task 2: Block Demo Webhook Dispatch
        origin = str(payload.get("origin") or "lg").strip().lower()
        if origin == "demo" or payload.get("mode") == "DEMO":
            logger.warning(f"Blocked unauthorized Demo webhook dispatch to {broker}")
            return {"success": False, "error": "demo_webhook_dispatch_disabled"}

        if broker == "binance":
            balance_pct = float(getattr(self.settings, "binance_balance_pct", 0.20) or 0.20)
        else:
            balance_pct = float(getattr(self.settings, "position_balance_pct", 0.50) or 0.50)

        # Hard execution policy: automated signals are always 5x isolated with
        # a uniform $5-$7 margin ($25-$35 notional) on every broker. Never
        # inherit an 8x/10x leverage or a $15 Binance margin from env/payload.
        leverage = HARD_MAX_LEVERAGE
        policy_margin = float(policy_get("max_margin_usdt", MAX_MARGIN_USDT) or MAX_MARGIN_USDT)
        margin_usdt = float(
            getattr(self.settings, "max_position_margin_usdt", policy_margin)
            or policy_margin
        )
        margin_cap = min(MAX_MARGIN_USDT, max(MIN_MARGIN_USDT, policy_margin))
        margin_usdt = max(MIN_MARGIN_USDT, min(margin_cap, margin_usdt))
        max_notional = max(MIN_NOTIONAL_USDT, min(MAX_NOTIONAL_USDT, margin_usdt * leverage))

        # Inject the shared webhook secret into the JSON body — the execution
        # receiver validates payload["secret"] (not just the HMAC header).
        if isinstance(payload, dict):
            payload = {
                **payload,
                "origin": str(payload.get("origin") or "lg").strip() or "lg",
                "mode": "LIVE",
                "size_mode": "balance_pct",
                "balance_pct": balance_pct,
                "leverage": leverage,
                "margin_usdt": margin_usdt,
                "min_margin_usdt": MIN_MARGIN_USDT,
                "max_margin_usdt": MAX_MARGIN_USDT,
                "max_notional_usdt": max_notional,
                "margin_mode": "isolated",
                "market_type": "PERPETUAL",
                "sl_roi_pct": round(float(getattr(self.settings, "sl_roi_pct", 0.065)) * 100.0, 4),
                "tp1_roi_pct": round(float(policy_get("tp1_roi", 0.12)) * 100.0, 4),
                "single_tp": bool(policy_get("single_tp_only", True)),
                "tp2": 0,
                "tp2_roi_pct": 0.0,
                "tp1_close_pct": 1.0,
                "tp2_close_pct": 0.0,
            }
            if self.settings.webhook_secret:
                payload = {**payload, "secret": self.settings.webhook_secret}

        roi_ok, roi_reason = self._validate_roi_bracket(payload)
        if not roi_ok:
            logger.error(f"Webhook blocked: {roi_reason} | payload={payload.get('symbol')}")
            return {"success": False, "error": roi_reason}

        target_url = url or self._resolve_target_url(payload)

        # Add signature if secret configured
        headers = {"Content-Type": "application/json"}
        signature = self._generate_signature(payload)
        if signature:
            headers["X-Signature"] = signature
            headers["X-Timestamp"] = str(int(time.time()))

        try:
            response = await self._post_with_retry(
                target_url,
                payload,
                headers,
            )
            logger.info(f"Webhook delivered successfully: {response.status_code}")
            return {
                "success": True,
                "status_code": response.status_code,
                "response": response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text,
            }
        except httpx.HTTPStatusError as e:
            detail = (e.response.text or "")[:300]
            logger.error(f"Webhook HTTP error: {e.response.status_code} - {detail}")
            return {
                "success": False,
                "error": f"HTTP {e.response.status_code}: {detail}",
                "status_code": e.response.status_code,
                "response": detail,
            }
        except httpx.RequestError as e:
            logger.error(f"Webhook network error after retries: {e}")
            return {
                "success": False,
                "error": f"Network error: {str(e)}",
            }
        except Exception as e:
            logger.error(f"Webhook unexpected error: {e}")
            return {
                "success": False,
                "error": f"Unexpected error: {str(e)}",
            }

    async def send_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Send multiple signals concurrently."""
        tasks = [self.send_signal(p) for p in payloads]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        processed = []
        for payload, result in zip(payloads, results):
            if isinstance(result, Exception):
                processed.append({"success": False, "error": str(result)})
            else:
                processed.append(result)
        return processed


import asyncio  # noqa: E402


# Singleton instance getter
_webhook_service: WebhookService | None = None


async def get_webhook_service() -> WebhookService:
    """Get or create singleton WebhookService."""
    global _webhook_service
    if _webhook_service is None:
        _webhook_service = WebhookService()
        await _webhook_service.__aenter__()
    return _webhook_service


async def close_webhook_service() -> None:
    """Close singleton WebhookService."""
    global _webhook_service
    if _webhook_service:
        await _webhook_service.close()
        _webhook_service = None