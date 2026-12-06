"""Unit tests for the persistent Telegram trading halt/resume switch."""
from __future__ import annotations

from services.trading_control import TradingControl
from services.telegram_control_bot import _allowed_chat_ids, _command_of


def test_halt_and_resume_persist_across_instances(tmp_path):
    path = tmp_path / "trading_control.json"
    control = TradingControl(path)
    assert control.is_halted() is False

    control.halt("unit test stop", source="test")
    assert control.is_halted() is True

    # A fresh instance (e.g. after a container restart) must still be halted.
    reopened = TradingControl(path)
    status = reopened.status()
    assert status["halted"] is True
    assert status["reason"] == "unit test stop"

    reopened.resume(source="test")
    assert reopened.is_halted() is False
    assert TradingControl(path).is_halted() is False


def test_command_parsing_strips_bot_username():
    assert _command_of("/stop") == "/stop"
    assert _command_of("/stop@vibte_ai_bot") == "/stop"
    assert _command_of("  /Resume  ") == "/resume"
    assert _command_of("hello") == "hello"


def test_allowed_chat_ids_merges_settings_and_env(monkeypatch):
    class Settings:
        telegram_chat_id = "111, 222"

    monkeypatch.setenv("TELEGRAM_CONTROL_CHAT_IDS", "333")
    assert _allowed_chat_ids(Settings()) == {"111", "222", "333"}
