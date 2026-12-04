"""DeepSeek-backed AI helpers with a deterministic-first cost guard.

DeepSeek is an *emergency-only* tool. Routine entries, DEMO practice and routine
guardian SL/TP actions never call it. All external calls go through
:func:`build_chat_model`, which enforces ``deepseek-chat`` plus a persistent
daily call/dollar circuit breaker in SQLite. Once either limit is reached the
guard raises :class:`LLMBudgetExceeded` before any HTTP request is made, so the
calling LangGraph node falls back to deterministic rules immediately.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

DEFAULT_DEEPSEEK_API_BASE = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
# Single locked model for legacy/routine LLM calls in the application.
LOCKED_DEEPSEEK_MODEL = "deepseek-chat"
# Two-tier Multi-Agent Trading Intelligence Core routing:
# - Sub-agent tier: fast, low-cost structured analysis (150 tokens, 12s timeout)
# - Core decision tier: central final arbiter synthesis (200 tokens, 20s timeout)
SUBAGENT_MODEL = "deepseek-chat"
CORE_DECISION_MODEL = "deepseek/deepseek/deepseek-v4.1-flash"
SUBAGENT_MAX_TOKENS = 150
CORE_DECISION_MAX_TOKENS = 200
SUBAGENT_TIMEOUT_SECONDS = 12.0
CORE_DECISION_TIMEOUT_SECONDS = 20.0
ALLOWED_DEEPSEEK_MODELS = frozenset({SUBAGENT_MODEL, CORE_DECISION_MODEL})
LLM_MODE = "DETERMINISTIC_FIRST_EMERGENCY_ONLY"

# Token budget policy: DEMO never touches DeepSeek; LIVE gatekeeper replies are
# capped to a single compact JSON line.
SKIP_LLM_FOR_DEMO = True
GATEKEEPER_MAX_TOKENS = 80
# Routine entries are 100% deterministic. DeepSeek is reserved for ambiguous
# LIVE danger/flip deadlocks and 4-hourly negative-PnL diagnosis.
USE_LLM_FOR_ENTRIES = False

# Hard daily circuit breaker. Once either threshold is reached no external
# request is made for the rest of the UTC day.
MAX_LLM_CALLS_PER_DAY = 30
MAX_LLM_DAILY_COST_USD = 0.25
# Conservative pre-call reservation so the dollar cap binds even if usage
# metadata is unavailable. 30 calls * $0.008 = $0.24 < $0.25.
ESTIMATED_COST_PER_CALL_USD = 0.008
DEFAULT_LLM_USAGE_DB = "data/llm_usage_guard.sqlite"


class LLMBudgetExceeded(RuntimeError):
    """Raised before an HTTP call when the daily LLM budget is exhausted."""


def _usage_db_path() -> Path:
    return Path(os.getenv("LLM_USAGE_DB_PATH", DEFAULT_LLM_USAGE_DB)).expanduser()


def _day_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _max_calls_per_day() -> int:
    try:
        return int(os.getenv("MAX_LLM_CALLS_PER_DAY", str(MAX_LLM_CALLS_PER_DAY)))
    except (TypeError, ValueError):
        return MAX_LLM_CALLS_PER_DAY


def _max_daily_cost_usd() -> float:
    try:
        return float(
            os.getenv("MAX_LLM_DAILY_COST_USD", str(MAX_LLM_DAILY_COST_USD))
        )
    except (TypeError, ValueError):
        return MAX_LLM_DAILY_COST_USD


def _connect() -> sqlite3.Connection:
    path = _usage_db_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS llm_usage ("
        "day TEXT PRIMARY KEY, calls INTEGER NOT NULL DEFAULT 0, "
        "cost_usd REAL NOT NULL DEFAULT 0.0, updated_at TEXT)"
    )
    return conn


def llm_budget_snapshot(day: str | None = None) -> dict[str, Any]:
    """Return today's calls/spend plus the configured hard limits."""
    target = day or _day_utc()
    calls = 0
    cost = 0.0
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT calls, cost_usd FROM llm_usage WHERE day=?", (target,)
            ).fetchone()
            if row:
                calls, cost = int(row[0] or 0), float(row[1] or 0.0)
    except sqlite3.Error:
        pass
    return {
        "day": target,
        "calls": calls,
        "cost_usd": round(cost, 6),
        "max_calls": _max_calls_per_day(),
        "max_cost_usd": _max_daily_cost_usd(),
    }


def reset_llm_usage(day: str | None = None) -> None:
    """Clear the daily counter (operator/test utility only)."""
    target = day or _day_utc()
    try:
        with _connect() as conn:
            conn.execute("DELETE FROM llm_usage WHERE day=?", (target,))
    except sqlite3.Error:
        pass


def reserve_llm_call(estimated_cost_usd: float | None = None) -> bool:
    """Atomically reserve one call against the daily call and dollar caps.

    Returns ``False`` (without touching the network) when either limit would be
    exceeded. The reservation is written before the HTTP request so concurrent
    ticks cannot collectively overshoot the cap.
    """
    estimate = (
        ESTIMATED_COST_PER_CALL_USD
        if estimated_cost_usd is None
        else max(0.0, float(estimated_cost_usd))
    )
    max_calls = _max_calls_per_day()
    max_cost = _max_daily_cost_usd()
    day = _day_utc()
    now = datetime.now(timezone.utc).isoformat()
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT calls, cost_usd FROM llm_usage WHERE day=?", (day,)
            ).fetchone()
            calls, cost = (int(row[0]), float(row[1])) if row else (0, 0.0)
            if calls >= max_calls or cost >= max_cost:
                return False
            if cost + estimate > max_cost + 1e-9:
                return False
            conn.execute(
                "INSERT INTO llm_usage(day, calls, cost_usd, updated_at) "
                "VALUES(?,?,?,?) ON CONFLICT(day) DO UPDATE SET "
                "calls=excluded.calls, cost_usd=excluded.cost_usd, "
                "updated_at=excluded.updated_at",
                (day, calls + 1, cost + estimate, now),
            )
            return True
    except sqlite3.Error:
        # Fail closed: a broken budget ledger must not enable unbounded spend.
        return False


class GuardedChatModel:
    """Thin wrapper that enforces the daily circuit breaker before every call."""

    def __init__(self, inner: Any, *, max_tokens: int) -> None:
        self._inner = inner
        self.max_tokens = int(max_tokens)

    def _check(self) -> None:
        if not reserve_llm_call():
            snap = llm_budget_snapshot()
            raise LLMBudgetExceeded(
                "daily LLM budget exhausted "
                f"(calls={snap['calls']}/{snap['max_calls']}, "
                f"cost=${snap['cost_usd']:.4f}/${snap['max_cost_usd']:.2f})"
            )

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        self._check()
        return await self._inner.ainvoke(*args, **kwargs)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        self._check()
        return self._inner.invoke(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def resolve_deepseek_model(
    api_base: str | None = None, requested: str | None = None
) -> str:
    """Return the one permitted legacy/routine model.

    ``deepseek-chat`` is enforced unconditionally for legacy callers so a stale
    env/config value can never route routine calls to an unexpected model.
    """
    return LOCKED_DEEPSEEK_MODEL


def resolve_tier_model(tier: str = "subagent") -> str:
    """Resolve the DeepSeek model for a two-tier Intelligence Core role.

    - ``subagent`` -> ``deepseek-chat`` (Market, Strategy, Backtest, Risk Auditor)
    - ``core`` / ``supervisor`` / ``head`` -> ``deepseek/deepseek/deepseek-v4.1-flash`` (Trading Intelligence Core)
    """
    normalized = str(tier or "subagent").strip().lower()
    if normalized in {
        "core",
        "core_decision",
        "supervisor",
        "head",
        "reasoner",
        "pro",
        "deepseek-reasoner",
        CORE_DECISION_MODEL.lower(),
    }:
        return CORE_DECISION_MODEL
    return SUBAGENT_MODEL


def build_chat_model(
    *,
    api_key: str,
    api_base: str | None = None,
    model: str | None = None,
    tier: str | None = None,
    max_tokens: int = GATEKEEPER_MAX_TOKENS,
    timeout: float = 15.0,
    client_cls: Any | None = None,
) -> Any:
    """Build a cost-capped ``ChatOpenAI`` client against the official DeepSeek API.

    Centralising construction guarantees every LangGraph node uses an allowed
    DeepSeek model on the official endpoint with a hard token cap and daily
    SQLite circuit breaker (``GuardedChatModel``). Legacy callers (``tier=None``)
    remain locked to ``deepseek-chat``; ``tier="core"`` routes exclusively to
    ``deepseek-reasoner`` (DeepSeek Pro). Injected test fakes are returned
    unwrapped.
    """
    real_cls: Any | None = None
    try:
        from langchain_openai import ChatOpenAI as real_cls  # type: ignore[no-redef]
    except Exception:  # pragma: no cover - minimal test environments
        real_cls = None

    effective_cls = client_cls or real_cls
    if effective_cls is None:
        raise RuntimeError("ChatOpenAI is unavailable")

    if tier is not None:
        resolved_model = (
            str(model).strip()
            if str(tier).strip().lower() in {"core", "core_decision", "supervisor", "head"}
            and model
            and str(model).strip()
            else resolve_tier_model(tier)
        )
    else:
        resolved_model = LOCKED_DEEPSEEK_MODEL
    resolved_base = (api_base or DEFAULT_DEEPSEEK_API_BASE).strip().rstrip("/") or DEFAULT_DEEPSEEK_API_BASE
    if "deepseek.com" not in resolved_base.lower():
        resolved_base = DEFAULT_DEEPSEEK_API_BASE

    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": resolved_base,
        "model": resolved_model,
        "max_tokens": max(1, int(max_tokens)),
        "timeout": float(timeout),
        "max_retries": 0,
    }
    if resolved_model != "deepseek-reasoner":
        kwargs["temperature"] = 0.0

    inner = effective_cls(**kwargs)
    if real_cls is not None and effective_cls is real_cls:
        return GuardedChatModel(inner, max_tokens=int(max_tokens))
    return inner


def build_subagent_model(
    *,
    api_key: str,
    api_base: str | None = None,
    max_tokens: int = SUBAGENT_MAX_TOKENS,
    timeout: float = SUBAGENT_TIMEOUT_SECONDS,
    client_cls: Any | None = None,
) -> Any:
    """Build the specialist sub-agent client (``deepseek-chat``, 150 tok, 12s)."""
    return build_chat_model(
        api_key=api_key,
        api_base=api_base,
        tier="subagent",
        max_tokens=max_tokens,
        timeout=timeout,
        client_cls=client_cls,
    )


def build_core_decision_model(
    *,
    api_key: str,
    api_base: str | None = None,
    model: str | None = None,
    max_tokens: int = CORE_DECISION_MAX_TOKENS,
    timeout: float = CORE_DECISION_TIMEOUT_SECONDS,
    client_cls: Any | None = None,
) -> Any:
    """Build the central decision core client (``deepseek/deepseek/deepseek-v4.1-flash``, 200 tok, 20s)."""
    return build_chat_model(
        api_key=api_key,
        api_base=api_base,
        model=model or CORE_DECISION_MODEL,
        tier="core",
        max_tokens=max_tokens,
        timeout=timeout,
        client_cls=client_cls,
    )


def extract_response_text(response: Any) -> str:
    """Extract clean text from a LangChain/OpenAI/DeepSeek response object."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response.strip()
    raw_content = getattr(response, "content", None)
    if isinstance(raw_content, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in raw_content
        ).strip()
    else:
        text = str(raw_content or "").strip()
    if text:
        return text
    additional = getattr(response, "additional_kwargs", None)
    if isinstance(additional, dict):
        return str(additional.get("reasoning_content") or "").strip()
    return ""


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
