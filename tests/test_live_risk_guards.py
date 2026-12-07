"""Live risk guards: 5x cap, $5-$7 margin, 12h SL lock, session/funding."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from config.settings import HARD_MAX_LEVERAGE, Settings
from services.risk_guards import (
    clamp_leverage,
    clamp_trade_margin,
    clamp_trade_notional,
    entry_time_allowed,
    is_blocked_hour,
    is_funding_window,
    is_symbol_eligible,
)
from services.symbol_standby_store import SymbolStandbyStore
from services.webhook_service import WebhookService


class _FakeResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def json(self):
        return {"status": "accepted"}

    def raise_for_status(self):
        return None


def test_settings_hard_cap_five_x_and_uniform_margin():
    s = Settings(
        default_leverage=25,
        target_leverage=10,
        binance_leverage=9,
        min_position_margin_usdt=1.0,
        max_position_margin_usdt=500.0,
    )
    assert s.default_leverage == HARD_MAX_LEVERAGE == 5
    assert s.target_leverage == 5
    assert s.binance_leverage == 5
    assert clamp_leverage(25) == 5
    assert clamp_leverage(1) == 1
    assert clamp_trade_margin(0.50) == 5.0
    assert clamp_trade_margin(3.0) == 5.0
    assert clamp_trade_margin(5.5) == 5.5
    assert clamp_trade_margin(999.0) == 6.0
    assert clamp_trade_notional(10.0) == 25.0
    assert clamp_trade_notional(28.0) == 28.0
    assert clamp_trade_notional(5_000.0) == 30.0


@pytest.mark.asyncio
async def test_webhook_payload_is_always_5x_and_5_to_6_margin():
    service = WebhookService(
        settings=Settings(
            webhook_url="https://receiver.example/webhook/all",
            webhook_secret="test-secret",
            target_leverage=10,
            binance_leverage=8,
        )
    )
    captured: dict = {}

    async def _fake_post(url, payload, headers):
        captured.update(payload)
        return _FakeResponse()

    service._post_with_retry = _fake_post  # type: ignore[assignment]
    await service.send_signal({"symbol": "SOLUSDT", "side": "LONG", "strategy_id": "mtf_regime_momentum_15m"})

    assert captured["leverage"] == 5
    assert 5.0 <= float(captured["margin_usdt"]) <= 6.0
    assert float(captured["max_notional_usdt"]) <= 30.0
    assert captured["margin_mode"] == "isolated"


@pytest.mark.asyncio
async def test_webhook_blocks_mismatched_roi_bracket():
    service = WebhookService(
        settings=Settings(
            webhook_url="https://receiver.example/webhook/okx",
            webhook_secret="test-secret",
        )
    )
    called = False

    async def _fake_post(url, payload, headers):
        nonlocal called
        called = True
        return _FakeResponse()

    service._post_with_retry = _fake_post  # type: ignore[assignment]
    result = await service.send_signal(
        {
            "symbol": "SOLUSDT",
            "side": "SHORT",
            "exchange": "okx",
            "origin": "manual",
            "strategy_id": "mtf_regime_momentum_15m",
            "entry_price": 100.0,
            "stop_loss": 130.0,
            "tp1": 98.4,
            "tp2": 97.6,
            "leverage": 5,
        }
    )

    assert result["success"] is False
    assert "invalid_roi_sl_tp" in result["error"]
    assert called is False


def test_live_margin_and_window_defaults():
    s = Settings(_env_file=None)
    assert s.target_leverage == 5
    assert s.min_position_margin_usdt == 5.0
    assert s.min_position_notional_usd == 25.0
    assert s.max_total_margin_pct == 0.85
    assert s.entry_window_seconds == 90.0
    assert s.sl_roi_pct == 0.088
    assert s.tp1_roi_pct == 0.08
    assert s.tp2_roi_pct == 0.12


def test_symbol_hitting_sl_is_locked_for_12_hours(tmp_path):
    store = SymbolStandbyStore(tmp_path / "standby.sqlite", ttl_seconds=43_200)
    now = 1_800_000_000.0
    store.set("SEIUSDT", seconds=43_200, reason="exit:SL_HIT", now=now)

    assert store.is_active("SEI-USDT-SWAP", now + 43_199) is True
    assert store.remaining_minutes("SEI/USDT:USDT", now + 60) >= 719
    assert store.is_active("SEIUSDT", now + 43_201) is False


def test_low_cap_and_thin_liquidity_symbols_are_blocked():
    assert is_symbol_eligible("PIEVERSEUSDT", 2_000_000_000.0)[0] is False
    assert is_symbol_eligible("INITUSDT", 2_000_000_000.0)[0] is False
    assert is_symbol_eligible("XAUUSDT", 2_000_000_000.0)[0] is False
    assert is_symbol_eligible("BLURUSDT", 2_000_000_000.0)[0] is False
    assert is_symbol_eligible("BTCUSDT", 400_000_000.0)[0] is False
    assert (
        is_symbol_eligible("BTCUSDT", 1_000_000_000.0, volume_24h_usd=20_000_000.0)[1]
        == "24h_volume_below_50m"
    )
    assert is_symbol_eligible("BTCUSDT", 1_000_000_000.0, volume_24h_usd=80_000_000.0)[0] is True


def test_late_ny_chop_and_funding_windows_are_blocked():
    assert is_blocked_hour(datetime(2026, 12, 3, 20, 0, tzinfo=timezone.utc))
    ok, reason = entry_time_allowed(datetime(2026, 12, 3, 20, 0, tzinfo=timezone.utc))
    assert (ok, reason) == (False, "blocked_hours_utc")

    # 11:20 UTC is outside the chop window and outside funding +/-5m.
    ok, reason = entry_time_allowed(datetime(2026, 12, 3, 11, 20, tzinfo=timezone.utc))
    assert (ok, reason) == (True, "ok")

    assert is_funding_window(datetime(2026, 12, 3, 8, 3, tzinfo=timezone.utc))
    assert not is_funding_window(datetime(2026, 12, 3, 8, 7, tzinfo=timezone.utc))
    assert entry_time_allowed(datetime(2026, 12, 3, 16, 0, tzinfo=timezone.utc))[0] is False


@pytest.fixture(autouse=True)
def _brain_allows_both_sides(monkeypatch):
    """Hermetic brain: live strategy_brain.sqlite may currently disable SHORT."""
    from services.strategy_brain_db import StrategyBrainDB

    monkeypatch.setattr(
        StrategyBrainDB,
        "is_strategy_allowed_for_entry",
        lambda self, strategy_id=None, side=None: (True, "OK"),
    )
    yield
