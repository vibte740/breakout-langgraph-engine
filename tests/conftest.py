"""Shared deterministic test environment.

The production session/funding guards are intentionally active, but wall-clock
tests must not start failing merely because pytest runs near a funding stamp
(00/08/16 UTC) or inside the 19:00-23:30 UTC chop window.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _disable_wall_clock_session_guards(monkeypatch):
    monkeypatch.setenv("TRADING_HOURS_ENABLED", "false")
    monkeypatch.setenv("TRADING_HOURS_GUARD_ENABLED", "false")
    monkeypatch.setenv("FUNDING_GUARD_ENABLED", "false")
    from config.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
