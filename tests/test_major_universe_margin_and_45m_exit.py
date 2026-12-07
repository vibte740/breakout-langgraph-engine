"""Tests for 45m max hold (no 30s close), 22-coin perp whitelist, symbol normalization, and $2.20-$2.50 sizing."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from config.blacklist import is_hard_blacklisted
from config.settings import Settings
from services.coin_universe_service import (
    CoinUniverseService,
    MarketCapProvider,
    PerpetualCandidate,
    normalize_to_perpetual,
)
from services.lifetime_exit import (
    REASON_MAX_HOLD_45M,
    UNCONDITIONAL_CLOSE_SECONDS,
    evaluate_lifetime_exit,
)
from services.live_position_guardian import (
    LivePosition,
    PositionGuardianState,
    evaluate_position,
)
from services.market_structure import atr_calibrated_levels
from services.risk_guards import (
    MAJOR_PERP_WHITELIST_BASES,
    evaluate_symbol_prefilter,
    is_major_perp_whitelisted,
    is_tradfi_or_non_crypto,
)
from services.webhook_service import WebhookService


def test_major_perp_whitelist_and_tradfi_exclusion():
    assert len(MAJOR_PERP_WHITELIST_BASES) == 22
    for sym in (
        "BTCUSDT", "ETH/USDT:USDT", "SOLUSDT", "XRPUSDT", "BNBUSDT",
        "LINKUSDT", "AVAXUSDT", "SUI-USDT-SWAP", "AAVEUSDT", "LTCUSDT",
        "ETCUSDT", "INJUSDT", "JUPUSDT", "WLDUSDT", "ARBUSDT", "NEARUSDT",
        "FILUSDT", "XMRUSDT", "TRXUSDT", "DOGEUSDT", "DOTUSDT", "ADAUSDT",
    ):
        assert is_major_perp_whitelisted(sym) is True, sym
        assert is_tradfi_or_non_crypto(sym) is False, sym
        hb, _ = is_hard_blacklisted(sym)
        assert hb is False, f"{sym} should be unblocked"
        pf = evaluate_symbol_prefilter(sym, side="LONG")
        assert pf["approved"] is True or pf["reason"].startswith("hour_"), f"{sym}: {pf}"

    for bad in (
        "DELL/USDT:USDT",
        "ZHIPU/USDT:USDT",
        "COHR/USDT:USDT",
        "DRAM/USDT:USDT",
        "BABAUSDT",
        "OPENAIUSDT",
        "NAORISUSDT",
        "BULLAUSDT",
        "ERAUSDT",
        "OPGUSDT",
        "AINUSDT",
    ):
        assert is_tradfi_or_non_crypto(bad) is True, bad
        assert is_major_perp_whitelisted(bad) is False, bad


def test_coin_universe_min_notional_routing_and_normalization(tmp_path):
    mock_exchanges = {
        "binance": SimpleNamespace(
            markets={
                "SOL/USDT:USDT": {"swap": True, "active": True, "quote": "USDT", "limits": {"cost": {"min": 5.0}}},
                "LTC/USDT:USDT": {"swap": True, "active": True, "quote": "USDT", "limits": {"cost": {"min": 20.0}}},
                "BTC/USDT:USDT": {"swap": True, "active": True, "quote": "USDT", "limits": {"cost": {"min": 50.0}}},
            }
        ),
        "bybit": SimpleNamespace(
            markets={
                "SOL/USDT:USDT": {"swap": True, "active": True, "quote": "USDT", "limits": {"cost": {"min": 5.0}}},
                "LTC/USDT:USDT": {"swap": True, "active": True, "quote": "USDT", "limits": {"cost": {"min": 5.0}}},
                "BTC/USDT:USDT": {"swap": True, "active": True, "quote": "USDT", "limits": {"cost": {"min": 5.0}}},
            }
        ),
    }
    # At max_notional=$12.50, LTC/USDT:USDT & BTC/USDT:USDT skip Binance ($20/$50) and resolve to Bybit ($5)
    assert (
        CoinUniverseService._resolve_perpetual_exchange(
            "LTC/USDT:USDT", "binance", mock_exchanges, max_notional=12.5, last_price=100.0
        )
        == "bybit"
    )
    assert (
        CoinUniverseService._resolve_perpetual_exchange(
            "BTC/USDT:USDT", "binance", mock_exchanges, max_notional=12.5, last_price=100000.0
        )
        == "bybit"
    )
    assert (
        CoinUniverseService._resolve_perpetual_exchange(
            "SOL/USDT:USDT", "binance", mock_exchanges, max_notional=12.5, last_price=65.0
        )
        == "binance"
    )
    assert normalize_to_perpetual("DELL/USDT:USDT") == ("DELL", "DELL/USDT:USDT", "DELLUSDT")


def test_45m_lifetime_exit_and_tp1_breakeven_lock():
    assert UNCONDITIONAL_CLOSE_SECONDS == 2700.0
    pos = {
        "symbol": "SOLUSDT",
        "broker": "bybit",
        "side": "LONG",
        "qty": 0.2,
        "entry_price": 100.0,
        "mark_price": 100.5,
        "opened_at": 1000.0,
    }
    # Does NOT close at 30s or 2699s
    assert evaluate_lifetime_exit(pos, now=1030.0)["should_close"] is False
    assert evaluate_lifetime_exit(pos, now=3699.0)["should_close"] is False
    # Closes unconditionally at 45 minutes (2700s)
    dec_45m = evaluate_lifetime_exit(pos, now=3700.0)
    assert dec_45m["should_close"] is True
    assert dec_45m["reason"] == REASON_MAX_HOLD_45M
    assert dec_45m["exit_reason"] == "Manual"

    # Guardian moves SL to fee-covered breakeven (+0.6% ROI) when TP1 (+5% ROI / +1% price) is hit
    live_pos = LivePosition(
        broker="bybit",
        symbol="SOLUSDT",
        side="LONG",
        qty=0.2,
        entry_price=100.0,
        mark_price=101.0,
        leverage=5.0,
        current_sl=98.8,
        tp_count=2,
        mode="live",
    )
    g_dec = evaluate_position(
        live_pos,
        state=PositionGuardianState(),
        snap5=SimpleNamespace(bos="none", choch="none", close=101.0, ema20=100.5, swing_high=101.5, swing_low=99.0, upper_wick_ratio=0.1, lower_wick_ratio=0.1),
        snap15=SimpleNamespace(bos="none", choch="none", bias="bullish", ema20=100.2, ema50=99.5, close=101.0),
    )
    assert g_dec.action == "TIGHTEN_SL"
    assert g_dec.sl_roi_pct == pytest.approx(0.6)
    assert g_dec.sl_price > 100.0


def test_fixed_sl_tp1_tp2_levels(monkeypatch):
    monkeypatch.setenv("MTF_FIXED_SL_TP_ENABLED", "true")
    levels = atr_calibrated_levels(entry_price=100.0, direction="long", atr_pct_15m=1.5, leverage=5.0)
    assert levels is not None
    assert levels.sl_price == pytest.approx(98.8)   # -1.2% price / -6% ROI
    assert levels.tp1_price == pytest.approx(101.0) # +1.0% price / +5% ROI
    assert levels.tp2_price == pytest.approx(102.0) # +2.0% price / +10% ROI
    assert levels.sl_roi_pct == pytest.approx(6.0)
    assert levels.tp1_roi_pct == pytest.approx(5.0)
    assert levels.tp2_roi_pct == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_webhook_service_normalizes_symbol_and_uses_2_2_to_2_5_margin(monkeypatch):
    monkeypatch.setenv("DISABLE_NATIVE_TP_ORDERS", "false")
    s = Settings(
        _env_file=None,
        webhook_url="http://127.0.0.1:8000/webhook/all",
        webhook_secret="test-secret",
        min_position_margin_usdt=2.2,
        max_position_margin_usdt=2.5,
        min_position_notional_usd=11.0,
        max_position_notional_usd=12.5,
    )
    ws = WebhookService(settings=s)
    sent: list[dict] = []

    async def _fake_post(url, payload, headers):
        sent.append(payload)
        return SimpleNamespace(status_code=202, headers={}, json=lambda: {"ok": True}, text="ok")

    ws._post_with_retry = _fake_post  # type: ignore[assignment]
    res = await ws.send_signal(
        {
            "symbol": "SOL/USDT:USDT",
            "exchange": "bybit",
            "side": "LONG",
            "entry": 100.0,
            "stop_loss": 98.8,
            "tp1": 101.0,
            "tp2": 102.0,
            "sl_roi_pct": 6.0,
            "tp1_roi_pct": 5.0,
            "tp2_roi_pct": 10.0,
            "tp1_close_pct": 0.5,
            "tp2_close_pct": 0.5,
            "single_tp": False,
            "strategy_id": "mtf_regime_momentum_15m",
            "strategy": "mtf_regime_momentum_15m",
            "market_cap_usd": 35_000_000_000.0,
        }
    )
    assert res["success"] is True
    assert len(sent) == 1
    p = sent[0]
    assert p["symbol"] == "SOLUSDT"
    assert p["ccxt_symbol"] == "SOL/USDT:USDT"
    assert 2.2 <= float(p["margin_usdt"]) <= 2.5
    assert float(p["max_notional_usdt"]) <= 12.5
    assert float(p["tp1"]) == pytest.approx(101.0)
    assert float(p["tp2"]) == pytest.approx(102.0)
    assert not p.get("backstop_only")
