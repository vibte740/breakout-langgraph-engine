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

    app = create_internal_control_app(hunter=hunter, webhook_secret="top-secret", force_parallel_scan=False)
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
        assert data["status"] in {"triggered", "triggered_async"}
        assert data["loop_restarted"] is True
        assert data["open_positions_before"] == 0
        assert data["timestamp_utc3"].endswith("+03:00")
        assert hunter.started is True
        import asyncio as _asyncio

        for _ in range(100):
            if hunter.tick_called:
                break
            await _asyncio.sleep(0.1)
        assert hunter.tick_called is True
        assert hunter._opened_ts == {}

        # Confirm in-flight lock was cleared (can be re-acquired immediately)
        assert acquire_entry_inflight_lock("okx", "SOLUSDT", ttl_seconds=60.0) is True


@pytest.mark.asyncio
async def test_wake_and_force_scan_returns_quickly_on_slow_scan():
    import asyncio
    import time
    from services.internal_control_server import wake_and_force_scan

    class _SlowHunter(_FakeHunter):
        async def tick(self):
            await asyncio.sleep(1.0)
            self.tick_called = True
            return {"open_count": 0, "candidates_scanned": 10, "opened": [], "action": "SCANNED"}

    hunter = _SlowHunter()
    t0 = time.monotonic()
    res = await wake_and_force_scan(hunter=hunter, wait_timeout_sec=0.1, force_parallel_scan=False)
    elapsed = time.monotonic() - t0

    assert elapsed < 0.5
    assert res["status"] == "triggered_async"
    assert res["background_scan_started"] is True
    assert res["loop_restarted"] is True
    assert hunter._opened_ts == {}
    # Let the detached background task finish cleanly (poll, don't race).
    for _ in range(150):
        if hunter.tick_called:
            break
        await asyncio.sleep(0.1)
    assert hunter.tick_called is True


@pytest.mark.asyncio
async def test_wake_and_force_scan_skip_new_entries_does_not_open_trades():
    from services.internal_control_server import wake_and_force_scan

    hunter = _FakeHunter()
    res = await wake_and_force_scan(hunter=hunter, skip_new_entries=True, force_parallel_scan=False)
    assert res["status"] == "triggered"
    assert res["action"] == "CLOSE_ALL_NO_NEW_ENTRIES"
    assert res["orders_dispatched"] == []
    assert hunter.tick_called is False
