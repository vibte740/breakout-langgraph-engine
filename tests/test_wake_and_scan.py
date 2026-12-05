from aiohttp.test_utils import TestClient, TestServer
import pytest

from services.internal_control_server import create_internal_control_app
from services.risk_guards import acquire_entry_inflight_lock


class _FakeTask:
    def __init__(self, done: bool = True):
        self._done = done

    def done(self) -> bool:
        return self._done


class _FakeHunter:
    def __init__(self):
        self._task = _FakeTask(done=True)  # stalled/done loop
        self._opened_ts = {"SOLUSDT": 9999999999.0}
        self._candidates = ["SOLUSDT", "ETHUSDT", "BTCUSDT"]
        self.started = False
        self.tick_called = False

    async def start(self):
        self.started = True
        self._task = _FakeTask(done=False)

    async def _list_live_positions(self):
        return []

    async def tick(self):
        self.tick_called = True
        return {
            "open_count": 0,
            "candidates_scanned": 3,
            "opened": [{"broker": "okx", "symbol": "SOLUSDT", "side": "SHORT"}],
            "action": "OPENED_1",
        }


@pytest.mark.asyncio
async def test_internal_wake_and_scan_auth_restart_clears_locks_and_scans():
    hunter = _FakeHunter()
    # Seed a stale in-flight lock to confirm wake-and-scan clears it
    assert acquire_entry_inflight_lock("okx", "SOLUSDT", ttl_seconds=60.0) is True

    app = create_internal_control_app(hunter=hunter, webhook_secret="top-secret")
    async with TestClient(TestServer(app)) as client:
        # 1. Unauthorized rejected with 401
        r_unauth = await client.post("/internal/wake-and-scan", json={})
        assert r_unauth.status == 401

        # 2. Authorized request restarts stalled loop, clears locks, and forces immediate scan
        r_ok = await client.post(
            "/internal/wake-and-scan",
            headers={"X-Webhook-Secret": "top-secret"},
            json={"source": "panel"},
        )
        assert r_ok.status == 200
        data = await r_ok.json()
        assert data["status"] == "triggered"
        assert data["loop_restarted"] is True
        assert data["open_positions_before"] == 0
        assert data["candidates_scanned"] == 3
        assert len(data["orders_dispatched"]) == 1
        assert data["timestamp_utc3"].endswith("+03:00")
        assert hunter.started is True
        assert hunter.tick_called is True
        assert hunter._opened_ts == {}

        # Confirm in-flight lock was cleared (can be re-acquired immediately)
        assert acquire_entry_inflight_lock("okx", "SOLUSDT", ttl_seconds=60.0) is True
