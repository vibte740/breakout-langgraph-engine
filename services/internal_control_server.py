"""Authenticated internal HTTP control server for ``breakout_langgraph_engine``.

Exposes:
  * ``GET /internal/health`` -> liveness check
  * ``POST /internal/wake-and-scan`` -> restarts stalled hunter/controller loops,
    clears stale scan/entry/idempotency locks (without touching open exchange
    positions or protective ``reduce_only`` SL/TP orders), checks live open
    positions, and forces an immediate live market scan & entry pass.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hmac
import inspect
import logging
import os
from typing import Any

from aiohttp import web

logger = logging.getLogger(__name__)

UTC3_TZ = timezone(timedelta(hours=3))


def _now_utc3_iso(now_utc: datetime | None = None) -> str:
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(UTC3_TZ).isoformat(timespec="seconds")


def _secret_ok(provided: str | None, expected: str | None) -> bool:
    exp = str(expected or "").strip()
    if not exp:
        return True
    prov = str(provided or "").strip()
    if not prov:
        return False
    return hmac.compare_digest(prov, exp)


async def wake_and_force_scan(
    *,
    hunter: Any | None = None,
    controller: Any | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Unstick loops, clear stale scan/entry locks, check open positions, and force a live scan."""
    ts_utc3 = _now_utc3_iso(now_utc)
    loop_restarted = False

    if hunter is None:
        try:
            from services.opportunity_hunter import get_opportunity_hunter

            hunter = get_opportunity_hunter()
            if inspect.isawaitable(hunter):
                hunter = await hunter
        except Exception:
            hunter = None
    if controller is None:
        try:
            from services.position_controller import get_position_controller

            controller = get_position_controller()
            if inspect.isawaitable(controller):
                controller = await controller
        except Exception:
            controller = None

    # 1. Clear stale in-memory entry/scan/idempotency locks (never touches open positions or SL/TP)
    try:
        from services.risk_guards import clear_entry_inflight_locks

        clear_entry_inflight_locks()
    except Exception:
        pass
    try:
        from services.webhook_service import clear_producer_idempotency_cache

        clear_producer_idempotency_cache()
    except Exception:
        pass

    # 2. Restart stalled/stopped background loops if needed
    for svc in (hunter, controller):
        if svc is None:
            continue
        if hasattr(svc, "_opened_ts") and isinstance(getattr(svc, "_opened_ts"), dict):
            svc._opened_ts.clear()
        task = getattr(svc, "_task", None)
        needs_restart = task is None or (hasattr(task, "done") and task.done())
        if needs_restart and hasattr(svc, "start"):
            try:
                if hasattr(svc, "stop") and task is not None and not task.done():
                    await svc.stop()
                await svc.start()
                loop_restarted = True
            except Exception as exc:
                logger.warning("WAKE_SCAN_RESTART_ERROR | %s | %s", type(svc).__name__, exc)

    # 3. Check live open positions & force an immediate scan pass
    open_before = 0
    candidates_scanned = 0
    orders_dispatched: list[dict[str, Any]] = []
    action_tag = "NO_HUNTER"

    if hunter is not None:
        try:
            if hasattr(hunter, "_list_live_positions"):
                live_pos = await hunter._list_live_positions()
                open_before = len(live_pos or [])
        except Exception as exc:
            logger.warning("WAKE_SCAN_LIST_POS_ERROR | %s", exc)

        # Force an immediate tick bypassing sleep intervals
        try:
            tick_res = await hunter.tick()
            if isinstance(tick_res, dict):
                open_before = int(tick_res.get("open_count", open_before) or open_before)
                opened = tick_res.get("opened") or []
                if isinstance(opened, list):
                    orders_dispatched = opened
                regimes = tick_res.get("regimes") or {}
                candidates_scanned = int(
                    tick_res.get("candidates_scanned")
                    or len(getattr(hunter, "_candidates", []) or [])
                    or sum(int(v or 0) for v in regimes.values() if isinstance(v, (int, float)))
                )
                action_tag = str(tick_res.get("action") or "SCANNED")
        except Exception as exc:
            logger.warning("WAKE_SCAN_TICK_ERROR | %s", exc)
            action_tag = f"ERROR:{exc}"

    result = {
        "status": "triggered",
        "loop_restarted": loop_restarted,
        "open_positions_before": open_before,
        "candidates_scanned": candidates_scanned,
        "orders_dispatched": orders_dispatched,
        "action": action_tag,
        "timestamp_utc3": ts_utc3,
    }
    logger.info(
        "INTERNAL_WAKE_AND_SCAN | restarted=%s | open_before=%d | scanned=%d | dispatched=%d | action=%s",
        loop_restarted,
        open_before,
        candidates_scanned,
        len(orders_dispatched),
        action_tag,
    )
    return result


def create_internal_control_app(
    *,
    hunter: Any | None = None,
    controller: Any | None = None,
    webhook_secret: str | None = None,
) -> web.Application:
    """Create the internal aiohttp web application."""
    expected_secret = (
        webhook_secret
        if webhook_secret is not None
        else str(os.getenv("WEBHOOK_SECRET", "") or "").strip()
    )

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "timestamp_utc3": _now_utc3_iso()})

    async def handle_wake_and_scan(request: web.Request) -> web.Response:
        provided = request.headers.get("X-Webhook-Secret") or request.headers.get("x-webhook-secret")
        if not _secret_ok(provided, expected_secret):
            return web.json_response({"status": "error", "error": "unauthorized"}, status=401)
        res = await wake_and_force_scan(hunter=hunter, controller=controller)
        return web.json_response(res, status=200)

    app = web.Application()
    app.router.add_get("/internal/health", handle_health)
    app.router.add_post("/internal/wake-and-scan", handle_wake_and_scan)
    return app


async def start_internal_control_server(
    *,
    hunter: Any | None = None,
    controller: Any | None = None,
    host: str = "0.0.0.0",
    port: int | None = None,
    webhook_secret: str | None = None,
) -> web.AppRunner:
    """Start the non-blocking internal control HTTP server on ``host:port``."""
    bind_port = int(port or os.getenv("INTERNAL_CONTROL_PORT", "8085") or 8085)
    app = create_internal_control_app(
        hunter=hunter,
        controller=controller,
        webhook_secret=webhook_secret,
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=bind_port)
    await site.start()
    logger.info("INTERNAL_CONTROL_SERVER_STARTED | http://%s:%d/internal/wake-and-scan", host, bind_port)
    return runner
