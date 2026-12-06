"""Tests for the unified mandatory system/strategy change Telegram alerter."""
from __future__ import annotations

import sqlite3

import pytest

from config.settings import Settings
from services.system_change_alerts import (
    build_param_diff,
    format_param_diff_lines,
    format_param_value,
    normalize_param_diff,
)
from services.telegram_dedup_store import TelegramDedupStore
from services.trading_control import TradingControl
from services.telegram_service import (
    TelegramService,
    chunk_system_change_message,
    format_system_change_alert_message,
)


class _FakeResponse:
    status_code = 200
    text = ""
    headers: dict[str, str] = {}


class _FakeTelegramClient:
    def __init__(self) -> None:
        self.is_closed = False
        self.posts: list[dict] = []

    async def post(self, url, json=None, timeout=None):
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        return _FakeResponse()


def test_format_system_change_alert_contains_every_required_field():
    text = format_system_change_alert_message(
        event_type="STRATEGY_EVOLUTION_SWITCH",
        trigger_source="Loss-Streak Sub-Agent | DeepSeek Evolution",
        old_strategy="strategy_b",
        new_strategy="strategy_c",
        status="ACTIVE",
        impact_summary="New entries follow strategy_c; open positions stay protected.",
        param_diff={
            "allowed_sides": {"before": ["LONG", "SHORT"], "after": ["LONG"]},
            "sl_roi_min": {"before": 0.088, "after": 0.075},
        },
        reason="SHORT entries <script> bled during a BTC uptrend.",
        metadata={"model": "deepseek-reasoner"},
        timestamp_utc="2026-12-05T07:45:00+00:00",
    )
    assert "SYSTEM &amp; STRATEGY CHANGE ALERT" in text
    assert "Event:</b> STRATEGY_EVOLUTION_SWITCH" in text
    assert "Trigger / Source:</b> Loss-Streak Sub-Agent | DeepSeek Evolution" in text
    assert "strategy_b ➡️ strategy_c" in text
    assert "Status: <b>ACTIVE</b>" in text
    assert "Execution Impact:</b> New entries follow strategy_c" in text
    assert "Key Parameter Diff (Before ➡️ After)" in text
    assert "allowed_sides: LONG, SHORT ➡️ LONG" in text
    assert "sl_roi_min:" in text
    assert "AI / System Diagnosis (Why):</b> SHORT entries &lt;script&gt;" in text
    assert "2026-12-05 07:45:00 UTC" in text
    assert "2026-12-05 10:45:00 UTC+3" in text
    assert "<script>" not in text


def test_chunking_keeps_messages_below_limit_and_marks_continuations():
    params = {
        f"parameter_number_{i}": {
            "before": "x" * 120,
            "after": "y" * 120,
        }
        for i in range(40)
    }
    text = format_system_change_alert_message(
        event_type="BULK_POLICY_UPDATE",
        trigger_source="Test",
        old_strategy="strategy_b",
        new_strategy="strategy_c",
        param_diff=params,
        reason="many changes",
    )
    chunks = chunk_system_change_message(text, 900)
    assert len(chunks) > 1
    assert all(len(c) <= 900 for c in chunks)
    assert "continued 2/" in chunks[1]


def test_param_diff_helpers_normalize_and_format():
    normalized = normalize_param_diff(
        {
            "a": (1, 2),
            "b": {"old": "LONG", "new": "SHORT"},
            "c": {"before": True, "after": False},
            "d": 7,
        }
    )
    assert normalized["a"] == {"before": 1, "after": 2}
    assert normalized["b"] == {"before": "LONG", "after": "SHORT"}
    assert normalized["c"] == {"before": True, "after": False}
    assert normalized["d"] == {"before": None, "after": 7}

    diff = build_param_diff(
        {"allowed_sides": ["LONG", "SHORT"], "sl_roi_min": 0.088, "same": 1},
        {"allowed_sides": ["LONG"], "sl_roi_min": 0.075, "same": 1},
    )
    assert set(diff) == {"allowed_sides", "sl_roi_min"}
    lines = "\n".join(format_param_diff_lines(diff))
    assert "allowed_sides: LONG, SHORT ➡️ LONG" in lines
    assert "sl_roi_min" in lines
    assert format_param_value("sl_roi_min", 0.075).endswith("(7.50%)")


@pytest.mark.asyncio
async def test_send_system_change_alert_audits_and_dedupes(tmp_path):
    audit_db = tmp_path / "trading.db"
    service = TelegramService(
        settings=Settings(
            system_change_alerts_enabled=True,
            telegram_bot_token="tok",
            telegram_chat_id="12345",
            telegram_audit_db=str(audit_db),
            telegram_system_change_dedup_seconds=60.0,
        ),
        dedup_store=TelegramDedupStore(":memory:"),
    )
    fake_client = _FakeTelegramClient()
    service._client = fake_client  # type: ignore[assignment]

    kwargs = dict(
        event_type="STRATEGY_EVOLUTION_SWITCH",
        trigger_source="Loss-Streak Sub-Agent | DeepSeek Evolution",
        old_strategy="strategy_b",
        new_strategy="strategy_c",
        status="ACTIVE",
        impact_summary="New entries follow strategy_c.",
        param_diff={"allowed_sides": {"before": ["LONG", "SHORT"], "after": ["LONG"]}},
        reason="last_5_losses=4>=3",
    )
    first = await service.send_system_change_alert(**kwargs)
    assert first is True
    assert len(fake_client.posts) == 1
    sent = fake_client.posts[0]["json"]["text"]
    assert "strategy_b ➡️ strategy_c" in sent
    assert "allowed_sides: LONG, SHORT ➡️ LONG" in sent

    # Identical payload inside the short dedup window is suppressed.
    second = await service.send_system_change_alert(**kwargs)
    assert second is False
    assert len(fake_client.posts) == 1

    # force=True always sends.
    forced = await service.send_system_change_alert(**kwargs, force=True)
    assert forced is True
    assert len(fake_client.posts) == 2

    conn = sqlite3.connect(str(audit_db))
    try:
        rows = conn.execute(
            "SELECT service, origin, symbol, side, order_id, message_preview "
            "FROM telegram_logs ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 2
    service_name, origin, symbol, side, order_id, preview = rows[0]
    assert service_name == "breakout_langgraph_engine"
    assert origin == "lg"
    assert symbol == "SYSTEM"
    assert side == "UPDATE"
    assert order_id.startswith("system_change:STRATEGY_EVOLUTION_SWITCH:")
    assert "SYSTEM &amp; STRATEGY CHANGE ALERT" in preview


@pytest.mark.asyncio
async def test_large_alert_is_chunked_and_every_chunk_is_audited(tmp_path):
    audit_db = tmp_path / "trading.db"
    service = TelegramService(
        settings=Settings(
            system_change_alerts_enabled=True,
            telegram_bot_token="tok",
            telegram_chat_id="12345",
            telegram_audit_db=str(audit_db),
            telegram_system_change_dedup_seconds=60.0,
        ),
        dedup_store=TelegramDedupStore(":memory:"),
    )
    fake_client = _FakeTelegramClient()
    service._client = fake_client  # type: ignore[assignment]

    param_diff = {
        f"parameter_number_{i}": {"before": "a" * 180, "after": "b" * 180}
        for i in range(40)
    }
    sent = await service.send_system_change_alert(
        event_type="BULK_POLICY_UPDATE",
        trigger_source="Self-Improvement | periodic",
        old_strategy="strategy_b",
        new_strategy="strategy_b",
        status="ACTIVE",
        impact_summary="A large batch of policy parameters changed.",
        param_diff=param_diff,
        reason="many changes",
        force=True,
    )
    assert sent is True
    assert len(fake_client.posts) > 1
    assert all(len(p["json"]["text"]) <= 4096 for p in fake_client.posts)
    assert "continued 2/" in fake_client.posts[1]["json"]["text"]

    conn = sqlite3.connect(str(audit_db))
    try:
        count = conn.execute("SELECT COUNT(*) FROM telegram_logs").fetchone()[0]
    finally:
        conn.close()
    assert count == len(fake_client.posts)


def test_strategy_switch_emits_unified_alert(tmp_path, monkeypatch):
    from services.strategy_brain_db import StrategyBrainDB
    import services.system_change_alerts as sca

    captured: list[dict] = []
    monkeypatch.setattr(
        sca, "notify_system_change", lambda **kw: captured.append(kw), raising=True
    )

    brain = StrategyBrainDB(db_path=tmp_path / "brain.sqlite")
    brain.register_strategy(
        "strategy_a", "Strategy A", {"leverage": 5}, status="ACTIVE"
    )
    brain.register_strategy(
        "strategy_b", "Strategy B", {"leverage": 4}, status="STANDBY"
    )
    # Registration of a STANDBY strategy and the explicit switch are the only
    # events that must be broadcast; the initial ACTIVE registration did fire.
    captured.clear()

    brain.stop_and_switch_strategy("strategy_a", "strategy_b", reason="A/B phase B")

    events = [c["event_type"] for c in captured]
    assert "STRATEGY_SWITCH" in events
    switch = next(c for c in captured if c["event_type"] == "STRATEGY_SWITCH")
    assert switch["old_strategy"] == "strategy_a"
    assert switch["new_strategy"] == "strategy_b"
    assert switch["status"] == "ACTIVE"
    assert switch["param_diff"]  # leverage 5 -> 4
    assert "strategy_b" in switch["impact_summary"]
    assert "A/B phase B" in switch["reason"]


def test_trading_control_halt_resume_emits_unified_alert(tmp_path, monkeypatch):
    import services.system_change_alerts as sca

    captured: list[dict] = []
    monkeypatch.setattr(
        sca, "notify_system_change", lambda **kw: captured.append(kw), raising=True
    )

    control = TradingControl(tmp_path / "trading_control.json")
    control.halt("unit stop", source="pytest")
    # A repeated halt is not a new behavioural change and must not re-alert.
    control.halt("unit stop again", source="pytest")
    control.resume(source="pytest")
    # A repeated resume is likewise suppressed.
    control.resume(source="pytest")

    events = [c["event_type"] for c in captured]
    assert events == ["TRADING_CONTROL_HALT", "TRADING_CONTROL_RESUME"]

    halt, resume = captured
    assert halt["param_diff"]["halted"] == {"before": False, "after": True}
    assert halt["status"] == "HALTED"
    assert resume["param_diff"]["halted"] == {"before": True, "after": False}
    assert resume["status"] == "ACTIVE"
    assert "Guardian" in halt["impact_summary"]


@pytest.mark.asyncio
async def test_system_change_alert_suppressed_by_default(tmp_path, monkeypatch):
    import services.system_change_alerts as sca

    monkeypatch.delenv("SYSTEM_CHANGE_ALERTS_ENABLED", raising=False)
    service = TelegramService(
        settings=Settings(
            telegram_bot_token="tok",
            telegram_chat_id="12345",
            telegram_audit_db=str(tmp_path / "trading.db"),
        ),
        dedup_store=TelegramDedupStore(":memory:"),
    )
    fake_client = _FakeTelegramClient()
    service._client = fake_client  # type: ignore[assignment]

    sent = await service.send_system_change_alert(
        event_type="STRATEGY_SWITCH",
        trigger_source="UnitTest",
        old_strategy="strategy_a",
        new_strategy="strategy_d",
        status="ACTIVE",
        reason="disabled by default",
        force=True,
    )
    assert sent is False
    assert fake_client.posts == []

    monkeypatch.setenv("SYSTEM_CHANGE_ALERTS_ENABLED", "false")
    called = []
    monkeypatch.setattr(sca, "_send_async", lambda payload: called.append(payload))
    sca.notify_system_change(event_type="STRATEGY_SWITCH", trigger_source="UnitTest")
    assert called == []
