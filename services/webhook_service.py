"""Async webhook service for sending trade signals to external trading bot."""
import hashlib
import hmac
import json
import logging
import time
from typing import Any

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
)

from config.settings import get_settings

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
        target_url = url or self.settings.webhook_url
        if not target_url:
            return {"success": False, "error": "Webhook URL not configured"}

        # Inject the shared webhook secret into the JSON body — the execution
        # receiver validates payload["secret"] (not just the HMAC header).
        if isinstance(payload, dict):
            if not str(payload.get("origin") or "").strip():
                payload = {**payload, "origin": "lg"}
            if self.settings.webhook_secret:
                payload = {**payload, "secret": self.settings.webhook_secret}
            # Receiver uses balance_pct sizing; pass an explicit margin so the
            # resulting notional stays in the $250-$500 fast-scalp band.
            margin = float(getattr(self.settings, "webhook_margin_usdt", 0.0) or 0.0)
            if margin > 0 and "margin_usdt" not in payload and "margin_pct" not in payload:
                payload = {**payload, "margin_usdt": margin}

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
            logger.error(f"Webhook HTTP error: {e.response.status_code} - {e.response.text}")
            return {
                "success": False,
                "error": f"HTTP {e.response.status_code}",
                "status_code": e.response.status_code,
                "response": e.response.text,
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