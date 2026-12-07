"""Tests for the engine live telemetry REST / WebSocket / SSE endpoints."""
from __future__ import annotations

import asyncio
import sqlite3

import pytest
from aiohttp.test_utils import TestClient, TestServer

from services.internal_control_server import create_internal_control_app
from services.live_telemetry import TelemetryHub


@pytest.fixture
def telemetry_files(tmp_path, monkeypatch):
    """Isolated engine state files so telemetry tests never touch live DBs."""
    data = tmp_path / "data"
    logs = tmp_path / "logs"
    data.mkdir()
    logs.mkdir()
    (data / "engine_heartbeat.txt").write_text(str(int(__import__("time").time())))
    conn = sqlite3.connect(data / "strategy_brain.sqlite")
    conn.executescript(
        """
        CREATE TABLE strategy_brain_control (
            id INTEGER PRIMARY KEY, execution_mode TEXT, active_strategy_id TEXT,
            ab_ends_at_utc3 TEXT, updated_at_utc3 TEXT);
        CREATE TABLE strategies (
            strategy_id TEXT PRIMARY KEY, display_name TEXT, status TEXT,
            trades_count INTEGER, wins INTEGER, losses INTEGER,
            net_pnl_usdt REAL, gross_pnl_usdt REAL, fees_usdt REAL);
        CREATE TABLE strategy_switch_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT, from_strategy_id TEXT,
            to_strategy_id TEXT, reason TEXT, switched_at_utc3 TEXT);
        CREATE TABLE micro_switch_state (
            id INTEGER PRIMARY KEY, last_decision_json TEXT, last_reason TEXT);
        """
    )
    conn.execute(
        "INSERT INTO strategy_brain_control VALUES (1,'SINGLE_ACTIVE','strategy_c',NULL,'2026-12-05T00:00:00+03:00')"
    )
    for sid, status in (("strategy_a", "STOPPED"), ("strategy_b", "STANDBY"), ("strategy_c", "ACTIVE")):
        conn.execute(
            "INSERT INTO strategies VALUES (?,?,?,?,?,?,?,?,?)",
            (sid, sid, status, 3, 2, 1, 1.25, 2.0, 0.75),
        )
    conn.execute(
        "INSERT INTO strategy_switch_audit (from_strategy_id,to_strategy_id,reason,switched_at_utc3) "
        "VALUES ('strategy_b','strategy_c','no_setup_cascade_b_to_c','2026-12-05T00:00:00+03:00')"
    )
    conn.execute(
        "INSERT INTO micro_switch_state VALUES (1,'{\"empty_scan_cycles\":2}','no_setup_cascade')"
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr("services.live_telemetry._data_dir", lambda: data)
    monkeypatch.setattr("services.live_telemetry._logs_dir", lambda: logs)
    return data, logs


@pytest.mark.asyncio
async def test_live_telemetry_snapshot_is_comprehensive_and_authenticated(telemetry_files):
    app = create_internal_control_app(webhook_secret="top-secret")
    async with TestClient(TestServer(app)) as client:
        unauth = await client.get("/internal/live-telemetry")
        assert unauth.status == 401

        res = await client.get(
            "/internal/live-telemetry", headers={"X-Webhook-Secret": "top-secret"}
        )
        assert res.status == 200
        data = await res.json()
        assert data["engine_alive"] is True
        assert isinstance(data["uptime_seconds"], int)
        assert "last_tick_utc3" in data
        assert data["execution_mode"] in {"LIVE", "DEMO"}
        assert data["loop_status"] in {"SCANNING", "MANAGING_POSITIONS", "IDLE"}
        assert data["strategy"]["active_strategy_id"].startswith("strategy_")
        assert set(data["strategy"]["slots"]) == {"A", "B", "C", "D"}
        assert isinstance(data["strategy"]["empty_scan_cycles"], int)
        assert "timestamp_utc3" in data["strategy"]["last_switch"]
        assert isinstance(data["universe"]["total_subscribed_symbols"], int)
        assert isinstance(data["universe"]["top_tracked"], list)
        assert isinstance(data["scans"], list)
        assert isinstance(data["positions"], list)
        assert isinstance(data["activity"], list)


@pytest.mark.asyncio
async def test_telemetry_websocket_streams_live_json_frames(telemetry_files):
    app = create_internal_control_app(webhook_secret="top-secret")
    async with TestClient(TestServer(app)) as client:
        # aiohttp fails the handshake with HTTP 401 before upgrading.
        with pytest.raises(Exception):
            await client.ws_connect("/internal/ws/telemetry?secret=wrong")

        ws = await client.ws_connect("/internal/ws/telemetry?secret=top-secret")
        frame = await asyncio.wait_for(ws.receive_json(), timeout=8)
        assert frame["type"] == "snapshot"
        assert frame["data"]["engine_alive"] is True
        assert frame["data"]["strategy"]["active_strategy_id"]
        await ws.close()


@pytest.mark.asyncio
async def test_telemetry_sse_fallback_pushes_frames():
    app = create_internal_control_app(webhook_secret="top-secret")
    async with TestClient(TestServer(app)) as client:
        res = await client.get("/internal/stream/telemetry?secret=top-secret")
        assert res.status == 200
        assert res.headers["Content-Type"].startswith("text/event-stream")
        line = await asyncio.wait_for(res.content.readline(), timeout=8)
        assert line.startswith(b"data: ")
        assert b"engine_alive" in line


def test_telemetry_hub_event_feed_is_bounded_and_filterable():
    hub = TelemetryHub()
    hub.publish("SCANNER", "SETUP_REJECTED", "XRPUSDT rejected", exact_reason="duplicate")
    hub.publish("GUARDIAN", "SL_WIDEN", "BTCUSDT SL widened")
    assert len(hub.events(limit=1)) == 1
    assert hub.events(limit=10, category="guardian")[0]["category"] == "GUARDIAN"
    assert hub.events(limit=10)[0]["event_type"] == "SL_WIDEN"
