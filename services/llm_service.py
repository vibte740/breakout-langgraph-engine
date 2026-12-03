"""DeepSeek-backed AI gatekeeper helpers.

The LangGraph decision node talks to the official DeepSeek API through the
OpenAI-compatible ``ChatOpenAI`` client. This module keeps response parsing and
error formatting in one place so a transient API failure is logged with the
exact HTTP status/body and can never stall the tick loop.
"""
from __future__ import annotations

import json
from typing import Any

DEFAULT_DEEPSEEK_API_BASE = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

# Token budget policy: DEMO never touches DeepSeek; LIVE gatekeeper replies are
# capped to a single compact JSON line.
SKIP_LLM_FOR_DEMO = True
GATEKEEPER_MAX_TOKENS = 120


def format_rag_bullets(context: str | None, *, limit: int = 3, max_chars: int = 420) -> str:
    """Compress a Qdrant context block into at most ``limit`` short bullets."""
    if not context:
        return "- none"
    lines = [
        raw.strip().lstrip("-•* ").strip()
        for raw in str(context).splitlines()
    ]
    lines = [line for line in lines if line]
    if not lines:
        return "- none"
    # Keep the highest-signal lines: the RAG header plus the concrete lessons /
    # failure warnings, then any remaining metrics.
    header = [line for line in lines if "qdrant rag memory" in line.lower()]
    high_signal = [
        line
        for line in lines
        if ("lesson" in line.lower() or "warning" in line.lower())
        and line not in header
    ]
    rest = [line for line in lines if line not in header and line not in high_signal]
    ordered = (header + high_signal + rest)[:limit]
    return "\n".join(f"- {line}" for line in ordered)[:max_chars]


def extract_json_object(content: str | None) -> dict[str, Any] | None:
    """Return the first JSON object in an LLM response, tolerating fences."""
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def normalize_action(value: Any) -> str:
    """Map model wording to the lowercase actions the state schema accepts."""
    action = str(value or "").strip().lower()
    if action in {"approve", "approved", "buy", "long"}:
        return "approve"
    if action in {"reject", "rejected", "sell", "short"}:
        return "reject"
    if action in {"defer", "hold", "wait"}:
        return "defer"
    return "reject"


def clamp_confidence(value: Any) -> float:
    """Coerce model confidence into the schema's [0.0, 1.0] range."""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


def format_llm_error(exc: BaseException) -> str:
    """Format an OpenAI/DeepSeek exception with its exact status and body."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    response = getattr(exc, "response", None)

    if body is None and response is not None:
        try:
            body = response.text
        except Exception:
            body = None

    parts = [f"{type(exc).__name__}: {exc}"]
    if status is not None:
        parts.append(f"status={status}")
    if body:
        if isinstance(body, str):
            rendered = body
        else:
            try:
                rendered = json.dumps(body, default=str)
            except (TypeError, ValueError):
                rendered = str(body)
        parts.append(f"response={rendered[:800]}")
    return " | ".join(parts)
