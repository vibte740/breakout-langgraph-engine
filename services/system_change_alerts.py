"""Unified, mandatory Telegram alerts for every system/strategy change.

Any component that mutates strategy selection, execution policy, risk rules,
trading control, or a hot-reloaded parameter calls :func:`notify_system_change`.
The helper is deliberately sync-safe: it schedules the async Telegram send on
the running loop when one exists, otherwise it runs it in a short daemon thread.
It never raises into the trading path.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

# Keys that materially change live behaviour.  They are always surfaced first
# and never silently dropped from a diff.
WATCHED_PARAM_KEYS: tuple[str, ...] = (
    "strategy_id",
    "strategy_mode",
    "allowed_sides",
    "leverage",
    "margin_mode",
    "margin_usdt",
    "max_margin_usdt",
    "sl_roi_min",
    "sl_roi_max",
    "sl_atr_multiplier",
    "single_tp_only",
    "tp1_roi",
    "tp2_roi",
    "tp1_close_pct",
    "tp2_close_pct",
    "be_activation_roi",
    "trailing_activation_roi",
    "timed_positive_exit_enabled",
    "post_close_symbol_cooldown_minutes",
    "block_short_if_1h_pump_above_pct",
    "require_htf_ema_vwap_alignment",
    "min_rr",
    "min_adx",
    "min_volume_ratio",
    "min_momentum_score",
    "max_extension_atr",
    "max_chase_atr",
    "require_closed_candle",
    "max_concurrent_positions",
    "halted",
    "paused",
)

_IGNORED_DIFF_KEYS = {
    "policy_updated",
    "diagnosis_summary",
    "expected_impact",
    "updated_at",
    "updated_ts",
    "generated_at_utc3",
    "timestamp",
    "timestamp_utc",
}

_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def is_system_change_alerts_enabled(settings: Any | None = None) -> bool:
    """Return True only when system/strategy change Telegram alerts are explicitly enabled."""
    raw = os.getenv("SYSTEM_CHANGE_ALERTS_ENABLED")
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in {"1", "true", "yes", "on", "enabled"}
    if settings is not None:
        val = getattr(settings, "system_change_alerts_enabled", None)
        if val is not None:
            return bool(val)
    return False


def _enabled() -> bool:
    return is_system_change_alerts_enabled()


def _tests_allowed_to_send() -> bool:
    """Guard against real Telegram sends during an automated test run.

    The repository ships a populated ``.env``, so without this guard any unit
    test that exercises a halt/resume/switch path would broadcast a real alert.
    Tests that explicitly want to exercise the dispatch inject a fake service or
    set ``SYSTEM_CHANGE_ALERTS_IN_TESTS=true``.
    """
    if not os.getenv("PYTEST_CURRENT_TEST"):
        return True
    return str(os.getenv("SYSTEM_CHANGE_ALERTS_IN_TESTS", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _telegram_configured() -> bool:
    try:
        from config.settings import get_settings

        settings = get_settings()
        return bool(
            str(getattr(settings, "telegram_bot_token", "") or "").strip()
            and str(getattr(settings, "telegram_chat_id", "") or "").strip()
        )
    except Exception:
        return False


def format_param_value(key: str, value: Any, *, max_len: int = 180) -> str:
    """Human-readable, bounded rendering of a before/after value."""
    name = str(key or "").lower()
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        if not (number == number and abs(number) != float("inf")):
            return str(value)
        if isinstance(value, int) or number.is_integer():
            return f"{int(number):,}" if abs(number) >= 10_000 else str(int(number))
        if abs(number) >= 1000:
            text = f"{number:,.2f}"
        elif abs(number) >= 1:
            text = f"{number:.4f}".rstrip("0").rstrip(".")
        else:
            text = f"{number:.6f}".rstrip("0").rstrip(".")
        if ("roi" in name or name.endswith("_pct") or "fraction" in name) and abs(number) <= 1.0:
            return f"{text} ({number * 100.0:.2f}%)"
        return text
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if len(items) <= 8 and all(
            isinstance(x, (str, int, float, bool)) or x is None for x in items
        ):
            text = ", ".join(format_param_value("", x, max_len=40) for x in items) or "[]"
        else:
            text = f"[{len(items)} items]"
            if items:
                text += " " + ", ".join(
                    format_param_value("", x, max_len=30) for x in items[:4]
                )
        return text[:max_len]
    if isinstance(value, Mapping):
        try:
            text = json.dumps(dict(value), sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = str(value)
        if len(text) > max_len:
            text = f"{{{len(value)} keys}} " + text[: max_len - 20]
        return text
    text = str(value).replace("\n", " ").strip()
    return text[:max_len]


def normalize_param_diff(param_diff: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Normalise several accepted diff shapes into ``{key: {before, after}}``."""
    out: dict[str, dict[str, Any]] = {}
    for raw_key, raw_value in dict(param_diff or {}).items():
        key = str(raw_key)
        if isinstance(raw_value, Mapping):
            before = raw_value.get(
                "before",
                raw_value.get("old", raw_value.get("from")),
            )
            after = raw_value.get(
                "after",
                raw_value.get("new", raw_value.get("to")),
            )
        elif isinstance(raw_value, (tuple, list)) and len(raw_value) == 2:
            before, after = raw_value[0], raw_value[1]
        else:
            before, after = None, raw_value
        out[key] = {"before": before, "after": after}
    return out


def format_param_diff_lines(
    param_diff: Mapping[str, Any] | None,
    *,
    max_items: int = 24,
    indent: str = "  ",
    max_value_len: int = 170,
) -> list[str]:
    """Render ``- key: before ➡️ after`` lines from any accepted diff shape."""
    diff = normalize_param_diff(param_diff)
    if not diff:
        return [f"{indent}- (no parameter values changed)"]

    def _rank(key: str) -> tuple[int, str]:
        try:
            return (WATCHED_PARAM_KEYS.index(key), key)
        except ValueError:
            return (len(WATCHED_PARAM_KEYS), key)

    lines: list[str] = []
    for key in sorted(diff, key=_rank)[: max(1, max_items)]:
        before = format_param_value(key, diff[key]["before"], max_len=max_value_len)
        after = format_param_value(key, diff[key]["after"], max_len=max_value_len)
        lines.append(f"{indent}- {key}: {before} ➡️ {after}")
    if len(diff) > max_items:
        lines.append(f"{indent}- …and {len(diff) - max_items} more changed fields")
    return lines


def build_param_diff(
    before: Mapping[str, Any] | None,
    after: Mapping[str, Any] | None,
    *,
    keys: Iterable[str] | None = None,
    max_items: int = 24,
) -> dict[str, dict[str, Any]]:
    """Return changed fields as ``{key: {before, after}}`` in a stable order."""
    before_map = dict(before or {})
    after_map = dict(after or {})
    if keys is not None:
        candidates = [str(k) for k in keys]
    else:
        candidates = []
        for key in WATCHED_PARAM_KEYS:
            if key in before_map or key in after_map:
                candidates.append(key)
        for key in sorted(set(before_map) | set(after_map)):
            if key in _IGNORED_DIFF_KEYS or key in candidates:
                continue
            candidates.append(key)

    changes: dict[str, dict[str, Any]] = {}
    for key in candidates:
        if key in _IGNORED_DIFF_KEYS and keys is None:
            continue
        before_val = before_map.get(key)
        after_val = after_map.get(key)
        if before_val != after_val:
            changes[key] = {"before": before_val, "after": after_val}
        if len(changes) >= max_items:
            break
    return changes


async def _send_async(payload: dict[str, Any]) -> None:
    try:
        from services.telegram_service import get_telegram_service

        service = await get_telegram_service()
        sender = getattr(service, "send_system_change_alert", None)
        if sender is None:
            logger.debug("TelegramService has no send_system_change_alert; skipping")
            return
        await sender(**payload)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug("system-change Telegram alert skipped: %s", exc)


def _run_in_thread(payload: dict[str, Any]) -> None:
    try:
        asyncio.run(_send_async(payload))
    except Exception as exc:  # pragma: no cover - defensive thread boundary
        logger.debug("system-change Telegram thread failed: %s", exc)


def notify_system_change(**payload: Any) -> None:
    """Best-effort, never-throwing dispatch of a system/strategy change alert.

    ``payload`` matches ``TelegramService.send_system_change_alert``.  The alert
    is mandatory for every behavioural mutation, but a Telegram outage must
    never block trading, so failures are logged at debug level only.
    """
    if not _enabled():
        return
    if not _tests_allowed_to_send():
        logger.debug("System change alert suppressed during test run")
        return
    if not _telegram_configured():
        logger.debug("Telegram not configured; system change alert skipped")
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        thread = threading.Thread(
            target=_run_in_thread,
            args=(dict(payload),),
            name="system-change-alert",
            daemon=True,
        )
        thread.start()
        return
    task = loop.create_task(_send_async(dict(payload)))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)


def _resolve_receiver_base() -> tuple[str, str]:
    """Return ``(receiver_base_url, webhook_secret)`` derived from settings/env."""
    raw = ""
    secret = ""
    try:
        from config.settings import get_settings

        settings = get_settings()
        raw = str(getattr(settings, "webhook_url", "") or "").strip()
        secret = str(getattr(settings, "webhook_secret", "") or "").strip()
    except Exception:
        raw = ""
    if not raw:
        raw = str(os.getenv("WEBHOOK_URL", "") or "").strip()
    if not secret:
        secret = str(os.getenv("WEBHOOK_SECRET", "") or "").strip()
    if not raw:
        return "", secret
    try:
        from urllib.parse import urlsplit

        parts = urlsplit(raw)
        if not parts.scheme or not parts.netloc:
            return "", secret
        return f"{parts.scheme}://{parts.netloc}", secret
    except Exception:
        return "", secret


def _post_json_quiet(url: str, payload: dict[str, Any], *, timeout: float = 2.0) -> None:
    try:
        import urllib.request

        body = json.dumps(payload, default=str).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(200)
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("panel strategy-change ping failed: %s", exc)


def notify_panel_strategy_change(
    *,
    active_strategy_id: str,
    from_strategy_id: str | None = None,
    reason: str = "",
    event_type: str = "STRATEGY_SWITCH",
    source: str = "strategy_brain",
    execution_mode: str | None = None,
    timestamp_utc3: str | None = None,
) -> None:
    """Best-effort, non-blocking ping so the panel banner refreshes immediately.

    The authoritative state is still read from ``strategy_brain.sqlite`` by the
    receiver; this only advances the panel's lightweight revision counter.
    """
    if not _enabled():
        return
    if not _tests_allowed_to_send():
        return
    base, secret = _resolve_receiver_base()
    if not base:
        return
    payload = {
        "secret": secret,
        "active_strategy_id": str(active_strategy_id or ""),
        "from_strategy_id": str(from_strategy_id or ""),
        "reason": str(reason or "")[:500],
        "event_type": str(event_type or "STRATEGY_SWITCH"),
        "source": str(source or "strategy_brain"),
        "execution_mode": execution_mode,
        "timestamp_utc3": timestamp_utc3,
    }
    thread = threading.Thread(
        target=_post_json_quiet,
        args=(f"{base}/internal/strategy-changed", payload),
        name="panel-strategy-change",
        daemon=True,
    )
    thread.start()


__all__ = [
    "WATCHED_PARAM_KEYS",
    "build_param_diff",
    "format_param_diff_lines",
    "format_param_value",
    "normalize_param_diff",
    "notify_panel_strategy_change",
    "notify_system_change",
]
