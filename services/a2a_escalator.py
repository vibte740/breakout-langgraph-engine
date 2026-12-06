"""Tier-3 A2A escalation to local coding agents.

Only used when the deterministic engine (Tier 1) and the non-blocking DeepSeek
assist (Tier 2) both fail to resolve a persistent operational issue.  Sends a
structured JSON-RPC A2A task/message to every configured endpoint
(``A2A_AGENT_ENDPOINTS``), with per-reason deduplication so a broken trading
loop never spams the coding agents.  Every network failure is swallowed: the
trading engine must keep running on Tier 1 regardless.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Mapping

from loguru import logger

from config.settings import get_settings

A2A_LOG_TAG = "[A2A_ESCALATION]"


def _endpoints(settings: Any) -> list[str]:
    raw = str(getattr(settings, "a2a_agent_endpoints", "") or "")
    return [part.strip() for part in raw.split(",") if part.strip()]


class A2AEscalator:
    """Fire-and-forget A2A JSON-RPC client with deduplication."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        client: Any | None = None,
        clock=time.time,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self.clock = clock
        self._last_sent: dict[str, float] = {}
        self.last_result: dict[str, Any] = {}

    async def _http(self) -> Any | None:
        if self._client is not None:
            return self._client
        try:
            import httpx

            self._client = httpx.AsyncClient(
                timeout=float(
                    getattr(self.settings, "a2a_escalation_timeout_seconds", 3.0)
                    or 3.0
                )
            )
        except Exception as exc:
            logger.warning("%s httpx unavailable: %s", A2A_LOG_TAG, exc)
            self._client = None
        return self._client

    def _dedup_key(self, context: Mapping[str, Any]) -> str:
        reason = str(
            context.get("error_code")
            or context.get("reason")
            or context.get("trigger")
            or "pipeline_unresolved"
        )
        broker = str(context.get("broker") or "-")
        symbol = str(context.get("symbol") or "-")
        return f"{reason}:{broker}:{symbol}"

    @staticmethod
    def _payload(task_id: str, context: Mapping[str, Any], method: str) -> dict[str, Any]:
        text = json.dumps(dict(context), indent=2, default=str)
        message = {
            "role": "user",
            "parts": [
                {
                    "type": "text",
                    "text": (
                        "AUTONOMOUS TRADING PIPELINE ESCALATION\n"
                        "Diagnose and patch the root cause while the engine keeps "
                        "running on the deterministic Tier-1 path.\n\n"
                        + text
                    ),
                }
            ],
        }
        if method == "message/send":
            params: dict[str, Any] = {
                "message": {**message, "messageId": task_id, "kind": "message"},
                "metadata": dict(context),
            }
        else:
            params = {
                "task": {
                    "id": task_id,
                    "sessionId": f"trading-engine-{time.strftime('%Y%m%d')}",
                    "kind": "task",
                    "message": message,
                    "metadata": dict(context),
                },
                "metadata": dict(context),
            }
        return {
            "jsonrpc": "2.0",
            "id": task_id,
            "method": method,
            "params": params,
        }

    async def escalate(
        self,
        context: Mapping[str, Any],
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Send one deduplicated escalation to all configured A2A endpoints."""
        settings = self.settings
        if not bool(getattr(settings, "a2a_escalation_enabled", True)):
            return {"sent": 0, "skipped": "disabled", "endpoints": []}
        endpoints = _endpoints(settings)
        if not endpoints:
            return {"sent": 0, "skipped": "no_endpoints", "endpoints": []}

        now = float(self.clock())
        key = self._dedup_key(context)
        cooldown = float(
            getattr(settings, "a2a_escalation_cooldown_seconds", 600.0) or 600.0
        )
        last = self._last_sent.get(key, 0.0)
        if not force and (now - last) < cooldown:
            return {
                "sent": 0,
                "skipped": "cooldown",
                "cooldown_remaining": round(cooldown - (now - last), 1),
                "endpoints": endpoints,
            }

        client = await self._http()
        if client is None:
            return {"sent": 0, "skipped": "no_client", "endpoints": endpoints}

        method = str(
            getattr(settings, "a2a_escalation_method", "tasks/send") or "tasks/send"
        ).strip()
        task_id = uuid.uuid4().hex
        payload = self._payload(task_id, context, method)
        sent = 0
        results: list[dict[str, Any]] = []
        for endpoint in endpoints:
            try:
                resp = await client.post(endpoint, json=payload)
                status = int(getattr(resp, "status_code", 0) or 0)
                if status in {404, 405, 400} and method != "message/send":
                    alt = self._payload(task_id, context, "message/send")
                    resp = await client.post(endpoint, json=alt)
                    status = int(getattr(resp, "status_code", 0) or 0)
                ok = 200 <= status < 300
                if ok:
                    sent += 1
                results.append(
                    {"endpoint": endpoint, "status": status, "ok": ok}
                )
            except Exception as exc:
                results.append(
                    {"endpoint": endpoint, "status": 0, "ok": False, "error": str(exc)}
                )
        if sent:
            self._last_sent[key] = now
        self.last_result = {
            "task_id": task_id,
            "method": method,
            "sent": sent,
            "endpoints": results,
            "reason": key,
            "timestamp": now,
        }
        logger.warning(
            "%s sent=%d/%d method=%s reason=%s task=%s",
            A2A_LOG_TAG,
            sent,
            len(endpoints),
            method,
            key,
            task_id,
        )
        return self.last_result

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None


_ESCALATOR: A2AEscalator | None = None


def get_a2a_escalator(
    *,
    settings: Any | None = None,
    client: Any | None = None,
) -> A2AEscalator:
    global _ESCALATOR
    if _ESCALATOR is None or client is not None:
        _ESCALATOR = A2AEscalator(settings=settings, client=client)
    return _ESCALATOR


def reset_a2a_escalator() -> None:
    global _ESCALATOR
    _ESCALATOR = None
