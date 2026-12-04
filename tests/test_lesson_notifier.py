"""Tests for scheduled & real-time Telegram notifications on newly learned trade lessons."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from services.lesson_notifier import (
    LessonNotifierService,
    extract_lessons_from_older_trades,
    lesson_fingerprint,
)
from services.telegram_service import (
    format_learned_lesson_message,
    format_learned_lessons_digest,
)


def _sample_older_trades() -> list[dict]:
    return [
        {"symbol": "SUIUSDT", "side": "LONG", "exit_reason": "SL", "net_realized_pnl": -2.1},
        {"symbol": "SUIUSDT", "side": "LONG", "exit_reason": "SL", "net_realized_pnl": -1.8},
        {"symbol": "SUIUSDT", "side": "LONG", "exit_reason": "SL", "net_realized_pnl": -2.4},
        {"symbol": "SOLUSDT", "side": "LONG", "exit_reason": "SL", "net_realized_pnl": -1.5},
        {"symbol": "ETHUSDT", "side": "SHORT", "exit_reason": "TP1", "net_realized_pnl": 3.2},
        {"symbol": "BTCUSDT", "side": "SHORT", "exit_reason": "TP1", "net_realized_pnl": 4.1},
        {"symbol": "LINKUSDT", "side": "SHORT", "exit_reason": "TP1", "net_realized_pnl": 2.6},
        {"symbol": "AVAXUSDT", "side": "SHORT", "exit_reason": "SL", "net_realized_pnl": -1.2},
    ]


def test_extract_lessons_from_older_trades_finds_loss_cluster_sl_rate_and_edge():
    lessons = extract_lessons_from_older_trades(_sample_older_trades())
    rules = [l["rule_applied"] for l in lessons]
    assert any(r.startswith("older_trades_loss_cluster:SUIUSDT:LONG") for r in rules)
    assert any(r.startswith("older_trades_side_sl_rate:LONG") for r in rules)
    assert any(r.startswith("older_trades_side_edge:SHORT") for r in rules)


def test_telegram_html_formatters():
    single = format_learned_lesson_message(
        source="Post-SL Forensic",
        symbol="SUIUSDT",
        side="LONG",
        net_pnl=-2.35,
        narrative="Avoid longing below 15m EMA20 during 1h dump.",
        rule_applied="15m_close_below_ema20",
    )
    assert "New Lesson Learned" in single
    assert "SUIUSDT" in single
    assert "-2.35 USDT" in single
    assert "15m_close_below_ema20" in single

    digest = format_learned_lessons_digest(
        lessons=[
            {"symbol": "SUIUSDT", "side": "LONG", "narrative": "Lesson A", "rule_applied": "rule_a"},
            {"symbol": "SOLUSDT", "side": "SHORT", "narrative": "Lesson B", "rule_applied": "rule_b"},
        ],
        trigger="scheduled",
        scanned_trades=40,
    )
    assert "New Lessons Learned (2)" in digest
    assert "Scanned 40 older closed trades" in digest
    assert "Lesson A" in digest and "Lesson B" in digest


@pytest.mark.asyncio
async def test_scheduled_scan_sends_once_and_persists_dedup_across_restarts(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    state_file = tmp_path / "sent_lessons_state.json"

    fake_tg = SimpleNamespace(
        send_learned_lesson=AsyncMock(return_value=True),
        send_learned_lessons_digest=AsyncMock(return_value=True),
    )
    fake_settings = SimpleNamespace(
        lesson_notifier_enabled=True,
        lesson_notify_interval_seconds=3600.0,
        lesson_notify_lookback_trades=100,
        lesson_notify_max_per_tick=5,
    )

    svc1 = LessonNotifierService(
        settings=fake_settings,
        telegram_service=fake_tg,
        state_path=state_file,
    )
    res1 = await svc1.scan_older_trades_and_notify(
        trigger="scheduled", trades_override=_sample_older_trades()
    )
    assert res1["new_lessons"] == 3
    assert res1["sent"] == 3
    assert fake_tg.send_learned_lesson.await_count == 3
    assert state_file.exists()

    # Second scan on same trades -> 0 new lessons, 0 duplicate Telegram messages
    res2 = await svc1.scan_older_trades_and_notify(
        trigger="scheduled", trades_override=_sample_older_trades()
    )
    assert res2["new_lessons"] == 0
    assert res2["sent"] == 0
    assert fake_tg.send_learned_lesson.await_count == 3

    # Simulate container restart -> fresh service loads sent_lessons_state.json -> still 0 duplicates
    svc2 = LessonNotifierService(
        settings=fake_settings,
        telegram_service=fake_tg,
        state_path=state_file,
    )
    res3 = await svc2.scan_older_trades_and_notify(
        trigger="startup_schedule", trades_override=_sample_older_trades()
    )
    assert res3["new_lessons"] == 0
    assert res3["sent"] == 0
    assert fake_tg.send_learned_lesson.await_count == 3


@pytest.mark.asyncio
async def test_more_than_three_lessons_batches_into_digest(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    # Seed 4 local post-SL rules so >3 new lessons are found in a single scan
    post_sl = {
        "rules": [
            {"symbol": f"COIN{i}USDT", "side": "LONG", "net_pnl": -1.5, "narrative": f"Lesson {i}", "block_if": [f"flag_{i}"]}
            for i in range(4)
        ]
    }
    (tmp_path / "post_sl_state.json").write_text(json.dumps(post_sl), encoding="utf-8")

    fake_tg = SimpleNamespace(
        send_learned_lesson=AsyncMock(return_value=True),
        send_learned_lessons_digest=AsyncMock(return_value=True),
    )
    fake_settings = SimpleNamespace(
        lesson_notifier_enabled=True,
        lesson_notify_interval_seconds=3600.0,
        lesson_notify_lookback_trades=100,
        lesson_notify_max_per_tick=5,
    )

    svc = LessonNotifierService(
        settings=fake_settings,
        telegram_service=fake_tg,
        state_path=tmp_path / "sent_lessons_state.json",
    )
    res = await svc.scan_older_trades_and_notify(trigger="scheduled", trades_override=[])
    assert res["new_lessons"] == 4
    assert res["sent"] == 4
    assert fake_tg.send_learned_lessons_digest.await_count == 1
    assert fake_tg.send_learned_lesson.await_count == 0


@pytest.mark.asyncio
async def test_realtime_notify_lesson_and_fingerprint_stability(tmp_path: Path):
    fake_tg = SimpleNamespace(send_learned_lesson=AsyncMock(return_value=True))
    fake_settings = SimpleNamespace(
        lesson_notifier_enabled=True,
        lesson_notify_interval_seconds=3600.0,
        lesson_notify_lookback_trades=100,
        lesson_notify_max_per_tick=5,
    )
    svc = LessonNotifierService(
        settings=fake_settings,
        telegram_service=fake_tg,
        state_path=tmp_path / "sent.json",
    )
    lesson = {
        "source": "Post-SL Forensic",
        "symbol": "SOLUSDT",
        "side": "SHORT",
        "net_pnl": -1.9,
        "narrative": "Do not short above 15m EMA20 during 1h pump.",
        "rule_applied": "15m_close_above_ema20",
    }
    assert lesson_fingerprint(lesson) == lesson_fingerprint(dict(lesson))
    assert await svc.notify_lesson(lesson) is True
    assert await svc.notify_lesson(lesson) is False
    assert fake_tg.send_learned_lesson.await_count == 1
