"""Tests for Docker liveness heartbeat check and startup recovery Telegram alert."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from main import EngineRunner, is_heartbeat_fresh, write_heartbeat


def _run_healthcheck_cmd(hb_path: Path) -> int:
    """Execute the exact Docker HEALTHCHECK Python snippet against hb_path."""
    code = (
        f"import os, time, sys; p={str(hb_path)!r}; "
        "sys.exit(0 if os.path.exists(p) and (time.time() - os.path.getmtime(p)) < 120 else 1)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    return proc.returncode


def test_heartbeat_check_fresh_stale_and_missing(tmp_path: Path):
    """Heartbeat check exits 0 when <120s old, and exits 1 when >120s or missing."""
    hb = tmp_path / "engine_heartbeat.txt"

    # Missing -> exit 1
    assert is_heartbeat_fresh(hb) is False
    assert _run_healthcheck_cmd(hb) == 1

    # Fresh -> exit 0
    write_heartbeat(hb)
    assert is_heartbeat_fresh(hb) is True
    assert _run_healthcheck_cmd(hb) == 0

    # Stale (> 120s) -> exit 1
    stale_ts = time.time() - 180.0
    os.utime(hb, (stale_ts, stale_ts))
    assert is_heartbeat_fresh(hb) is False
    assert _run_healthcheck_cmd(hb) == 1


@pytest.mark.asyncio
async def test_startup_recovery_sends_telegram_alert_when_heartbeat_existed(tmp_path: Path, monkeypatch):
    """If engine_heartbeat.txt already existed on startup, send the Auto-Heal Telegram alert."""
    hb = tmp_path / "engine_heartbeat.txt"
    hb.write_text("1700000000.0\n", encoding="utf-8")
    monkeypatch.setenv("ENGINE_HEARTBEAT_PATH", str(hb))

    fake_engine = MagicMock()
    fake_engine.run_continuous = AsyncMock(return_value=None)
    fake_engine.stop = AsyncMock(return_value=None)

    fake_tg = MagicMock()
    fake_tg.send_html_messages = AsyncMock(return_value=True)

    runner = EngineRunner(fake_engine)
    with patch("services.telegram_service.get_telegram_service", AsyncMock(return_value=fake_tg)):
        await runner.start(monitor_interval=20, max_cycles=1)

    fake_tg.send_html_messages.assert_awaited_once()
    sent_args = fake_tg.send_html_messages.call_args[0][0]
    assert "Auto-Heal: breakout-langgraph-engine restarted and resumed scanning" in sent_args[0]
