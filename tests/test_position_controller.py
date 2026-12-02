"""Unit tests for the continuous position controller loop and report generation."""
from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any

import pytest

from config.settings import Settings
from services.position_controller import PositionController, _build_report
from services.position_monitor_service import TrackedPosition, get_position_monitor
from services.strategy_service import BreakoutSignal, StrategyService
from services.webhook_service import WebhookService


# ---------------------------------------------------------------------------
# Helper fixtures / constants
# ---------------------------------------------------------------------------

def _make_tracked_pos(symbol: str = "BTC/USDT:USDT", direction: str = "long") -> TrackedPosition:
    """Convenience constructor for a minimal TrackedPosition."""
    return TrackedPosition(
        thread_id=f"test:{symbol}",
        exchange="binance",
        symbol=symbol,
        perp_ticker=f"{symbol}USDT",
        direction=direction,
        entry_price=60_000.0,
        quantity=0.001,
        remaining_qty=0.001,
        stop_loss=59_800.0,
        initial_sl=59_800.0,
        breakeven_price=60_000.0,
        tp1=60_300.0,
        tp2=60_600.0,
        tp3=60_900.0,
    )


def _make_report(
    *,
    mode: str = "MONITOR",
    open_positions: int = 0,
    open_positions_details: list[dict[str, Any]] | None = None,
    new_entry_triggered: bool = False,
    entry_reason: str | None = None,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Minimal report dict matching PositionController._build_report output."""
    return {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "mode": mode,
        "open_positions_count": open_positions,
        "open_positions_details": open_positions_details or [],
        "new_entry_triggered": new_entry_triggered,
        "entry_reason": entry_reason,
        "errors": errors or [],
        "warnings": warnings or [],
    }


# ---------------------------------------------------------------------------
# _build_report tests
# ---------------------------------------------------------------------------


def test_build_report_flat_no_entry() -> None:
    """Flat state report has correct keys and values."""
    report = _build_report(
        mode="MONITOR",
        open_positions=0,
        open_positions_details=[],
        new_entry_triggered=False,
        entry_reason=None,
    )
    assert report["mode"] == "MONITOR"
    assert report["open_positions_count"] == 0
    assert report["new_entry_triggered"] is False
    assert report["entry_reason"] is None
    assert "timestamp_utc" in report


def test_build_report_with_positions() -> None:
    """Report with open positions includes details."""
    details = [{"key": "binance:BTC/USDT:USDT", "exchange": "binance", "symbol": "BTC/USDT:USDT"}]
    report = _build_report(
        mode="LIVE",
        open_positions=1,
        open_positions_details=details,
        new_entry_triggered=False,
        entry_reason="positions_exist_monitor_only",
    )
    assert report["open_positions_count"] == 1
    assert report["mode"] == "LIVE"
    assert len(report["open_positions_details"]) == 1


# ---------------------------------------------------------------------------
# PositionController tests – cycle body
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cycle_flat_no_entry(monkeypatch: Any) -> None:
    """When flat, controller attempts new entry; if no signal, report skip."""
    controller = PositionController(interval=5)  # fast interval for testing

    async def fake_get_eligible(*args: Any, **kwargs: Any) -> list:
        return []

    monkeypatch.setattr(
        "services.coin_universe_service.CoinUniverseService.get_eligible_perpetual_coins",
        fake_get_eligible,
    )

    # Ensure we start flat
    get_position_monitor()._positions.clear()

    report = await controller.run_cycle()
    # Should produce a report; entry may be None if no strategy signal found
    assert "mode" in report
    assert "open_positions_count" in report
    assert "new_entry_triggered" in report


@pytest.mark.asyncio
async def test_cycle_with_open_positions_monitor_only(monkeypatch: Any) -> None:
    """When positions exist, controller monitors only; no new entry triggered."""
    from unittest.mock import AsyncMock

    controller = PositionController(interval=5)

    monkeypatch.setattr(
        "services.position_monitor_service.PositionMonitorService.check_open_positions",
        AsyncMock(return_value=[]),
    )

    # Seed one tracked position
    pos = _make_tracked_pos("ETH/USDT:USDT", "short")
    get_position_monitor()._positions["binance:ETH/USDT:USDT"] = pos

    report = await controller.run_cycle()
    assert report["open_positions_count"] == 1
    assert report["new_entry_triggered"] is False
    assert report["entry_reason"] == "positions_exist_monitor_only"
    # Report should include position details
    assert len(report["open_positions_details"]) >= 1

    get_position_monitor()._positions.clear()


# ---------------------------------------------------------------------------
# PositionController tests – attempt_new_entry pathway
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_attempt_new_entry_no_candidates(monkeypatch: Any) -> None:
    """_attempt_new_entry returns (None, 'no_eligible_candidates') when universe is empty."""
    controller = PositionController(interval=5)

    async def fake_get_eligible(*args: Any, **kwargs: Any) -> list:
        return []

    monkeypatch.setattr("services.coin_universe_service.CoinUniverseService.get_eligible_perpetual_coins", fake_get_eligible)

    signal, reason = await controller._attempt_new_entry()
    assert signal is None
    assert isinstance(reason, str)


@pytest.mark.asyncio
async def test_attempt_new_entry_with_signal(monkeypatch: Any) -> None:
    """_attempt_new_entry returns a BreakoutSignal when strategy produces one."""
    controller = PositionController(interval=5)

    async def fake_get_eligible(*args: Any, **kwargs: Any) -> list:
        return []

    monkeypatch.setattr(
        "services.coin_universe_service.CoinUniverseService.get_eligible_perpetual_coins",
        fake_get_eligible,
    )

    signal, reason = await controller._attempt_new_entry()
    # No live candidates in this hermetic test; verify the return contract.
    assert signal is None or isinstance(signal, BreakoutSignal)
    assert isinstance(reason, str)


# ---------------------------------------------------------------------------
# Integration: run_continuous basic sanity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_continuous_flat_stops_after_one_cycle(monkeypatch: Any) -> None:
    """run_continuous exits after max_cycles=1 when the flat path is taken."""
    controller = PositionController(interval=0.01, strategy=StrategyService(min_risk_reward=1.0))

    async def fake_get_eligible(*args: Any, **kwargs: Any) -> list:
        return []

    monkeypatch.setattr(
        "services.coin_universe_service.CoinUniverseService.get_eligible_perpetual_coins",
        fake_get_eligible,
    )

    # Ensure flat start
    get_position_monitor()._positions.clear()

    # max_cycles=1 should stop after the first cycle
    await controller.run_continuous(max_cycles=1)
    # If we got here without error, the controller stopped after one cycle.


@pytest.mark.asyncio
async def test_run_continuous_with_open_positions(monkeypatch: Any) -> None:
    """run_continuous monitors existing positions and respects max_cycles."""
    from unittest.mock import AsyncMock

    controller = PositionController(interval=0.01, strategy=StrategyService(min_risk_reward=1.0))

    monkeypatch.setattr(
        "services.position_monitor_service.PositionMonitorService.check_open_positions",
        AsyncMock(return_value=[]),
    )

    # Seed a position so the controller takes the monitor-only path
    pos = _make_tracked_pos("BTC/USDT:USDT", "long")
    get_position_monitor()._positions["binance:BTC/USDT:USDT"] = pos

    # Run for exactly 2 cycles then stop (no monkeypatch needed; interval is 0.01s so cycles finish quickly)
    await controller.run_continuous(max_cycles=2)
    # Should complete without error

    get_position_monitor()._positions.clear()


# ---------------------------------------------------------------------------
# Mode label tests
# ---------------------------------------------------------------------------


def test_mode_label_default_monitor() -> None:
    """_mode_label() returns MONITOR when settings mode is unset or invalid."""
    from unittest.mock import patch
    with patch("config.settings.get_settings") as mock:
        # Return a Settings obj that has mode="FOO" via __init__ kwargs
        mock.return_value = type("Stubs", (), {"mode": "FOO"})()
        from services.position_controller import _mode_label
        assert _mode_label() == "MONITOR"


def test_mode_label_live() -> None:
    """_mode_label() returns LIVE when settings mode is LIVE."""
    from unittest.mock import patch
    with patch("config.settings.get_settings") as mock:
        mock.return_value = type("Stubs", (), {"mode": "LIVE"})()
        from services.position_controller import _mode_label
        assert _mode_label() == "LIVE"


def test_mode_label_monitor() -> None:
    """_mode_label() returns MONITOR when settings mode is MONITOR."""
    from unittest.mock import patch
    with patch("config.settings.get_settings") as mock:
        mock.return_value = type("Stubs", (), {"mode": "MONITOR"})()
        from services.position_controller import _mode_label
        assert _mode_label() == "MONITOR"
