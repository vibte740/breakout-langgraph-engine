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
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any

from aiohttp import web

from services.live_telemetry import get_telemetry_hub

logger = logging.getLogger(__name__)

UTC3_TZ = timezone(timedelta(hours=3))
_BACKGROUND_SCAN_TASKS: set[asyncio.Task[Any]] = set()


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


def _clear_expired_symbol_cooldowns() -> int:
    """Clear per-strategy symbol cooldowns so a manual wake can scan immediately."""
    cleared = 0
    state_dir = Path(os.getenv("PARALLEL_NODE_STATE_DIR", "data/node_state"))
    if not state_dir.exists():
        return 0
    for path in state_dir.glob("node_state_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if data.get("symbol_cooldowns"):
                cleared += len(data.get("symbol_cooldowns") or {})
                data["symbol_cooldowns"] = {}
            data.pop("last_error", None)
            path.write_text(json.dumps(data, sort_keys=True, default=str), encoding="utf-8")
        except Exception:
            continue
    return cleared


def _clear_symbol_standby_locks() -> int:
    """Delete persisted negative-PnL standby rows shared by engine + receiver."""
    try:
        from config.settings import get_settings
        from services.symbol_standby_store import resolve_standby_db

        path = resolve_standby_db(get_settings())
        if not path or path == ":memory:" or not Path(path).is_file():
            return 0
        conn = sqlite3.connect(str(path), timeout=5.0)
        try:
            cur = conn.execute("DELETE FROM symbol_standby")
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()
    except Exception:
        return 0


async def wake_and_force_scan(
    *,
    hunter: Any | None = None,
    controller: Any | None = None,
    now_utc: datetime | None = None,
    wait_timeout_sec: float = 1.5,
    skip_new_entries: bool = False,
    force_parallel_scan: bool = True,
) -> dict[str, Any]:
    """Unstick loops, clear stale scan/entry locks, and launch an immediate live scan.

    Returns within ``wait_timeout_sec`` (default 1.5s) with ``status="triggered_async"``
    if the live market scan continues running in the background so upstream HTTP
    proxies never hit 504 timeouts.
    """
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
    cooldowns_cleared = _clear_expired_symbol_cooldowns()
    standby_cleared = _clear_symbol_standby_locks()
    try:
        from services.risk_guards import clear_hourly_loss_tracker

        clear_hourly_loss_tracker()
    except Exception:
        pass

    # 2. Restart stalled/stopped background loops if needed
    for svc in (hunter, controller):
        if svc is None:
            continue
        if hasattr(svc, "_opened_ts") and isinstance(getattr(svc, "_opened_ts"), dict):
            svc._opened_ts.clear()
        if hasattr(svc, "_scan_cursor"):
            svc._scan_cursor = 0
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

    # 3. Check cached open count & launch immediate scan in a detached background task
    open_before = int(getattr(hunter, "_open_count", 0) or 0) if hunter is not None else 0
    candidates_scanned = len(getattr(hunter, "_candidates", []) or []) if hunter is not None else 0
    orders_dispatched: list[dict[str, Any]] = []
    action_tag = "NO_HUNTER"
    status_out = "triggered"

    from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

    exclusive_d = is_strategy_d_exclusive_enabled()

    if skip_new_entries:
        action_tag = "CLOSE_ALL_NO_NEW_ENTRIES"
        status_out = "triggered"
    elif exclusive_d:
        async def _run_strategy_d_wake() -> dict[str, Any]:
            nonlocal open_before, candidates_scanned, orders_dispatched, action_tag
            try:
                from services.ccxt_universe_scheduler import get_ccxt_universe_scheduler

                sched = get_ccxt_universe_scheduler()
                if sched is not None and not sched._run_lock.locked():
                    univ_res = await sched.trigger_now()
                    candidates_scanned = int((univ_res or {}).get("persisted_count") or candidates_scanned)
            except Exception as exc:
                logger.warning("WAKE_CCXT_UNIVERSE_ERROR | %s", exc)
            checker_res: dict[str, Any] = {}
            try:
                from config.settings import get_settings as _get_settings
                from services.position_checker import get_position_checker

                checker = get_position_checker(settings=_get_settings())
                checker_res = await checker.check(trigger="wake_scan", force_llm=False)
                open_before = int(checker_res.get("open_count") or open_before)
                orders_dispatched = list(checker_res.get("opened") or [])
                if not candidates_scanned:
                    candidates_scanned = len(checker._strategy_d_universe_items())
                action_tag = f"STRATEGY_D:{checker_res.get('action') or 'SCANNED'}"
            except Exception as exc:
                logger.warning("WAKE_STRATEGY_D_CHECKER_ERROR | %s", exc)
                action_tag = f"ERROR:{exc}"
            return {"position_checker": checker_res, "candidates_scanned": candidates_scanned}

        scan_task = asyncio.create_task(_run_strategy_d_wake(), name="manual-wake-scan-strategy-d")
        _BACKGROUND_SCAN_TASKS.add(scan_task)

        def _on_sd_done(t: asyncio.Task[Any]) -> None:
            _BACKGROUND_SCAN_TASKS.discard(t)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    logger.warning("WAKE_SCAN_BG_ERROR | %s", exc)
                else:
                    logger.info("WAKE_SCAN_BG_COMPLETE | result=%s", str(t.result())[:240])

        scan_task.add_done_callback(_on_sd_done)
        try:
            await asyncio.wait_for(asyncio.shield(scan_task), timeout=max(0.05, float(wait_timeout_sec)))
        except asyncio.TimeoutError:
            status_out = "triggered_async"
            action_tag = "STRATEGY_D_SCAN_RUNNING_IN_BACKGROUND"
        except Exception as exc:
            logger.warning("WAKE_SCAN_TICK_ERROR | %s", exc)
            action_tag = f"ERROR:{exc}"
    elif hunter is not None:
        async def _run_background_scan() -> dict[str, Any]:
            nonlocal open_before, candidates_scanned, orders_dispatched, action_tag
            try:
                from services.ccxt_universe_scheduler import get_ccxt_universe_scheduler

                sched = get_ccxt_universe_scheduler()
                if sched is not None and not sched._run_lock.locked():
                    asyncio.create_task(sched.trigger_now())
            except Exception:
                pass
            parallel_res: dict[str, Any] = {}
            if force_parallel_scan:
                try:
                    from graph.parallel_scalp_graph import (
                        run_parallel_scalp_once,
                        wake_parallel_scalp_scanner,
                    )

                    wake_parallel_scalp_scanner()
                    parallel_res = await run_parallel_scalp_once()
                except Exception as exc:
                    logger.warning("WAKE_PARALLEL_SCAN_ERROR | %s", exc)
            # Wake & Scan must also kick the zero-idle position_checker so a
            # flat book is refilled from live 1m/5m candidates immediately.
            checker_res: dict[str, Any] = {}
            try:
                from config.settings import get_settings as _get_settings
                from services.position_checker import get_position_checker

                checker = get_position_checker(settings=_get_settings(), hunter=hunter)
                checker_res = await checker.check(trigger="wake_scan", force_llm=True)
            except Exception as exc:
                logger.warning("WAKE_POSITION_CHECKER_ERROR | %s", exc)
            tick_res = await hunter.tick()
            if isinstance(tick_res, dict):
                open_before = int(tick_res.get("open_count", open_before) or open_before)
                opened = list(tick_res.get("opened") or [])
                opened.extend(list(checker_res.get("opened") or []))
                if isinstance(opened, list):
                    orders_dispatched = opened
                regimes = tick_res.get("regimes") or {}
                candidates_scanned = int(
                    tick_res.get("candidates_scanned")
                    or len(getattr(hunter, "_candidates", []) or [])
                    or sum(int(v or 0) for v in regimes.values() if isinstance(v, (int, float)))
                )
                action_tag = str(tick_res.get("action") or "SCANNED")
                parallel_enq = int(parallel_res.get("enqueued") or 0)
                if parallel_enq:
                    action_tag = f"{action_tag}+PARALLEL_ENQUEUED_{parallel_enq}"
            tick_res = dict(tick_res) if isinstance(tick_res, dict) else {}
            tick_res["parallel_scan"] = parallel_res
            tick_res["position_checker"] = checker_res
            return tick_res

        scan_task = asyncio.create_task(_run_background_scan(), name="manual-wake-scan")
        _BACKGROUND_SCAN_TASKS.add(scan_task)

        def _on_done(t: asyncio.Task[Any]) -> None:
            _BACKGROUND_SCAN_TASKS.discard(t)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    logger.warning("WAKE_SCAN_BG_ERROR | %s", exc)
                else:
                    logger.info("WAKE_SCAN_BG_COMPLETE | result=%s", str(t.result())[:240])

        scan_task.add_done_callback(_on_done)

        try:
            await asyncio.wait_for(asyncio.shield(scan_task), timeout=max(0.05, float(wait_timeout_sec)))
        except asyncio.TimeoutError:
            status_out = "triggered_async"
            action_tag = "SCAN_RUNNING_IN_BACKGROUND"
        except Exception as exc:
            logger.warning("WAKE_SCAN_TICK_ERROR | %s", exc)
            action_tag = f"ERROR:{exc}"

    result = {
        "status": status_out,
        "loop_restarted": loop_restarted,
        "background_scan_started": status_out == "triggered_async",
        "open_positions_before": open_before,
        "candidates_scanned": candidates_scanned,
        "orders_dispatched": orders_dispatched,
        "action": action_tag,
        "cooldowns_cleared": cooldowns_cleared,
        "standby_cleared": standby_cleared,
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
    try:
        get_telemetry_hub().publish(
            "SCANNER",
            "MANUAL_WAKE_SCAN",
            f"Wake & scan: {action_tag} · scanned={candidates_scanned} · "
            f"dispatched={len(orders_dispatched)}",
            candidates_scanned=candidates_scanned,
            orders_dispatched=orders_dispatched,
        )
    except Exception:
        pass
    return result


def create_internal_control_app(
    *,
    hunter: Any | None = None,
    controller: Any | None = None,
    webhook_secret: str | None = None,
    force_parallel_scan: bool = True,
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
        try:
            req_body = await request.json()
        except Exception:
            req_body = {}
        skip_new = bool(req_body.get("skip_new_entries", False)) if isinstance(req_body, dict) else False
        res = await wake_and_force_scan(
            hunter=hunter,
            controller=controller,
            skip_new_entries=skip_new,
            force_parallel_scan=force_parallel_scan,
        )
        return web.json_response(res, status=200)

    hub = get_telemetry_hub()

    def _request_secret(request: web.Request) -> str | None:
        return (
            request.headers.get("X-Webhook-Secret")
            or request.headers.get("x-webhook-secret")
            or request.query.get("secret")
        )

    def _authorized(request: web.Request) -> bool:
        return _secret_ok(_request_secret(request), expected_secret)

    async def handle_live_telemetry(request: web.Request) -> web.Response:
        if not _authorized(request):
            return web.json_response({"status": "error", "error": "unauthorized"}, status=401)
        return web.json_response(hub.snapshot(), status=200)

    async def handle_trading_halt_get(request: web.Request) -> web.Response:
        if not _authorized(request):
            return web.json_response({"status": "error", "error": "unauthorized"}, status=401)
        from services.trading_control import get_trading_control

        return web.json_response({"status": "ok", **get_trading_control().status()}, status=200)

    async def handle_trading_halt_post(request: web.Request) -> web.Response:
        if not _authorized(request):
            return web.json_response({"status": "error", "error": "unauthorized"}, status=401)
        from services.trading_control import get_trading_control

        try:
            body = await request.json()
        except Exception:
            body = {}
        halted = bool(body.get("halted", True)) if isinstance(body, dict) else True
        reason = (
            str(body.get("reason") or ("Manual stop from panel" if halted else "")).strip()
            if isinstance(body, dict)
            else ("Manual stop from panel" if halted else "")
        )
        source = str(body.get("source") or "panel").strip() if isinstance(body, dict) else "panel"
        ctrl = get_trading_control()
        state = ctrl.halt(reason=reason, source=source) if halted else ctrl.resume(source=source)
        return web.json_response({"status": "ok", **state}, status=200)

    async def handle_ws_telemetry(request: web.Request) -> web.WebSocketResponse:
        if not _authorized(request):
            return web.json_response({"status": "error", "error": "unauthorized"}, status=401)
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        hub.add_subscriber(ws)
        try:
            await ws.send_str(json.dumps(
                {"type": "snapshot", "timestamp_utc3": _now_utc3_iso(), "data": hub.snapshot()},
                default=str,
            ))
            async for _msg in ws:
                # Inbound frames are only used as a keep-alive / close detector.
                pass
        finally:
            hub.remove_subscriber(ws)
        return ws

    async def handle_stream_telemetry(request: web.Request) -> web.StreamResponse:
        if not _authorized(request):
            return web.json_response({"status": "error", "error": "unauthorized"}, status=401)
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)
        try:
            while True:
                frame = json.dumps(
                    {"type": "snapshot", "timestamp_utc3": _now_utc3_iso(), "data": hub.snapshot()},
                    default=str,
                )
                await resp.write(f"data: {frame}\n\n".encode("utf-8"))
                await asyncio.sleep(1.5)
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        return resp

    async def _start_broadcaster(_app: web.Application) -> None:
        hub.start()

    async def _stop_broadcaster(_app: web.Application) -> None:
        await hub.stop()

    app = web.Application()
    app.router.add_get("/internal/health", handle_health)
    app.router.add_post("/internal/wake-and-scan", handle_wake_and_scan)
    app.router.add_get("/internal/trading-halt", handle_trading_halt_get)
    app.router.add_post("/internal/trading-halt", handle_trading_halt_post)
    app.router.add_get("/internal/live-telemetry", handle_live_telemetry)
    app.router.add_get("/internal/ws/telemetry", handle_ws_telemetry)
    app.router.add_get("/internal/stream/telemetry", handle_stream_telemetry)
    app.on_startup.append(_start_broadcaster)
    app.on_cleanup.append(_stop_broadcaster)
    return app


async def start_internal_control_server(
    *,
    hunter: Any | None = None,
    controller: Any | None = None,
    host: str = "0.0.0.0",
    port: int | None = None,
    webhook_secret: str | None = None,
    force_parallel_scan: bool = True,
) -> web.AppRunner:
    """Start the non-blocking internal control HTTP server on ``host:port``."""
    bind_port = int(port or os.getenv("INTERNAL_CONTROL_PORT", "8085") or 8085)
    app = create_internal_control_app(
        hunter=hunter,
        controller=controller,
        webhook_secret=webhook_secret,
        force_parallel_scan=force_parallel_scan,
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=bind_port)
    await site.start()
    logger.info("INTERNAL_CONTROL_SERVER_STARTED | http://%s:%d/internal/wake-and-scan", host, bind_port)
    return runner
