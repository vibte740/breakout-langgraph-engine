"""Tests for Section 3: Tick Watchdog, Flat-State Auto-Entry & Mandatory ROI SL/TP Guard."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from loguru import logger as loguru_logger

from graph.nodes import execute_trade_node
from graph.workflow import BreakoutEngine, build_coin_thread_id
from models.state import (
    AIGatekeeperDecision,
    BreakoutSignal,
    MarketData,
    create_initial_state,
)
from services.position_monitor_service import PositionMonitorService, TrackedPosition
from services.profit_floor_store import ProfitFloorStore
from services.roi_levels import compute_roi_levels
from services.symbol_standby_store import SymbolStandbyStore


def _settings(**overrides):
    base = dict(
        exchange_id="binance",
        default_leverage=10,
        target_leverage=10,
        margin_mode="isolated",
        risk_per_trade_pct=1.0,
        max_concurrent_positions=5,
        max_position_notional_usd=500.0,
        min_position_notional_usd=250.0,
        max_total_margin_pct=0.50,
        max_sl_distance_pct=0.045,
        webhook_cooldown_seconds=900,
        strict_fresh_pulse_gate=False,
        tp_pullback_factor=1.0,
        exchange_order_sync_enabled=False,
        demo_only=True,
        exchange_sandbox=True,
        use_roi_sl_tp=True,
        min_risk_reward=1.0,
        trading_hours_enabled=False,
        funding_guard_enabled=False,
        sl_roi_pct=0.08,
        tp1_roi_pct=0.12,
        tp2_roi_pct=0.14,
        profit_floor_usdt=0.80,
        use_net_pnl=False,
        taker_fee_rate=0.00055,
        slippage_buffer_pct=0.0005,
        reversal_grace_seconds=300,
        trailing_atr_mult_5m=0.75,
        post_profit_floor_cooldown_seconds=180,
        post_sl_cooldown_seconds=180,
        protect_missing_tp_sl=True,
        cross_broker_symbol_lock_enabled=True,
        enforce_negative_pnl_standby=False,
        negative_pnl_standby_seconds=3600,
        primary_timeframe="5m",
        tick_trigger_interval_seconds=20,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _make_monitor(tmp_path: Path, **overrides) -> PositionMonitorService:
    return PositionMonitorService(
        settings=_settings(**overrides),
        store=ProfitFloorStore(tmp_path / "pf.sqlite"),
        standby_store=SymbolStandbyStore(tmp_path / "sb.sqlite", ttl_seconds=3600),
    )


@pytest.mark.asyncio
async def test_flat_state_purges_stale_locks_and_dispatches_entry(tmp_path: Path):
    """When market_service reports 0 live positions, stale locks/thread_id purge and a new entry dispatches."""
    engine = BreakoutEngine(use_memory=True)
    await engine.initialize()
    monitor = _make_monitor(tmp_path)

    # Seed stale position + thread_id lock
    stale_tid = build_coin_thread_id("binance", "ETH/USDT:USDT", "5m")
    engine.app.checkpointer.storage[stale_tid] = {"dummy": True}
    monitor.register_position(
        TrackedPosition(
            thread_id=stale_tid,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            perp_ticker="ETHUSDT",
            direction="long",
            entry_price=2000.0,
            quantity=0.1,
            remaining_qty=0.1,
            stop_loss=1984.0,
            initial_sl=1984.0,
            breakeven_price=2000.0,
            tp1=2024.0,
            tp2=2028.0,
            tp3=2028.0,
            opened_at_ts=1.0,
            peak_pnl_usdt=1.20,
            profit_floor_armed=True,
        )
    )

    dispatched_payloads: list[dict] = []

    async def _fake_send_signal(payload: dict, url=None):
        dispatched_payloads.append(payload)
        return {"success": True, "status_code": 202, "response": {"status": "queued"}}

    fake_webhook = MagicMock()
    fake_webhook.send_signal = AsyncMock(side_effect=_fake_send_signal)

    fake_ms = MagicMock()
    fake_ms._exchanges = {"binance": MagicMock()}
    fake_ms.fetch_open_positions = AsyncMock(return_value=[])
    fake_ms.fetch_account_balance_usdt = AsyncMock(return_value=10000.0)
    fake_ms.fetch_used_initial_margin_usdt = AsyncMock(return_value=0.0)

    cand = SimpleNamespace(
        exchange="binance",
        perp_ccxt="BTC/USDT:USDT",
        perp_ticker="BTCUSDT",
        market_cap_usd=1_500_000_000_000.0,
    )

    async def _fake_coin_cycle(c, iteration=1):
        levels = compute_roi_levels(50000.0, "long", 10, sl_roi_pct=0.08, tp1_roi_pct=0.12, tp2_roi_pct=0.14)
        sig = BreakoutSignal(
            symbol=c.perp_ccxt,
            direction="long",
            entry_price=50000.0,
            breakout_price=49950.0,
            stop_loss=levels.sl,
            take_profit=levels.tp1,
            take_profit_1=levels.tp1,
            take_profit_2=levels.tp2,
            take_profit_3=levels.tp2,
            atr=100.0,
            atr_pct=0.2,
            volume_ratio=2.0,
            breakout_strength=0.5,
            risk_reward=1.5,
            donchian_high=49950.0,
            donchian_low=49500.0,
            confirmed=True,
            breakout_candle_close=50000.0,
            breakout_candle_close_ts=int(time.time() * 1000),
        )
        ai = AIGatekeeperDecision(symbol=c.perp_ccxt, action="approve", confidence=0.9, reasoning="ok")
        state = create_initial_state(symbols=[c.perp_ccxt], exchange=c.exchange, market_type="PERPETUAL")
        state["market_data"][c.perp_ccxt] = MarketData(
            symbol=c.perp_ccxt, timeframe="5m", ohlcv=[], current_price=50000.0,
            atr=100.0, atr_pct=0.2, donchian_high=49950.0, donchian_low=49500.0,
            donchian_mid=49725.0, ema_20=49800.0, ema_50=49600.0, rsi=60.0, adx=30.0,
            volume_sma=1000.0, volume_avg_20=1000.0, volume_current=2000.0,
            volume_ratio=2.0, swing_low_5m=49700.0, swing_high_5m=50100.0,
        )
        state["breakout_signals"][c.perp_ccxt] = sig
        state["ai_decisions"][c.perp_ccxt] = ai
        return await execute_trade_node(state)

    try:
        with (
            patch("services.market_service.get_market_service", AsyncMock(return_value=fake_ms)),
            patch("services.position_monitor_service.get_position_monitor", return_value=monitor),
            patch("graph.nodes.get_position_monitor", return_value=monitor, create=True),
            patch("graph.nodes.get_settings", return_value=_settings()),
            patch("graph.nodes.get_webhook_service", AsyncMock(return_value=fake_webhook)),
            patch("graph.nodes.get_market_service", AsyncMock(return_value=fake_ms)),
            patch(
                "services.coin_universe_service.CoinUniverseService.get_eligible_perpetual_coins",
                AsyncMock(return_value=[cand]),
            ),
            patch.object(engine, "run_coin_cycle", side_effect=_fake_coin_cycle),
        ):
            await engine.run_continuous(monitor_interval=1, max_cycles=1)
            await asyncio.sleep(0)

        assert "binance:ETH/USDT:USDT" not in monitor.active_positions
        assert stale_tid not in engine.app.checkpointer.storage
        assert len(dispatched_payloads) == 1
        assert dispatched_payloads[0]["symbol"] == "BTCUSDT"
        assert dispatched_payloads[0]["market_type"] == "PERPETUAL"
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_naked_position_protected_with_roi_levels_and_losers_untouched(tmp_path: Path):
    """SL==0 gets 8%/12%/14% reduceOnly SL/TP attached next tick; negative PnL is never force-closed."""
    monitor = _make_monitor(tmp_path)
    placed: list[dict] = []
    closed: list[dict] = []

    fake_ms = MagicMock()
    fake_ms.place_protective_orders = AsyncMock(
        side_effect=lambda **kw: placed.append(kw) or {"sl_order_id": "sl1", "tp_order_ids": ["tp1", "tp2"]}
    )
    fake_ms.close_position_reduce_only = AsyncMock(side_effect=lambda **kw: closed.append(kw) or {"closed": True})
    fake_ms.fetch_open_positions = AsyncMock(
        return_value=[
            {
                "broker": "binance",
                "symbol": "SOL/USDT:USDT",
                "perp_ticker": "SOLUSDT",
                "side": "short",
                "qty": 3.0,
                "entry_price": 100.0,
                "mark_price": 100.5,
                "unrealized_pnl": -1.5,
                "leverage": 10.0,
                "stop_loss": 0.0,
                "take_profit": 0.0,
                "tp_count": 0,
            }
        ]
    )

    sync = await monitor.sync_live_positions(fake_ms, now_ts=500.0)
    await monitor.monitor_profit_floor(fake_ms, now_ts=500.0, live_positions=sync["positions"])

    assert sync["protected"] == 1
    assert len(placed) == 1
    expected = compute_roi_levels(100.0, "short", 10.0, sl_roi_pct=0.08, tp1_roi_pct=0.12, tp2_roi_pct=0.14)
    assert placed[0]["sl_price"] == pytest.approx(expected.sl)
    assert placed[0]["tp_levels"][0]["price"] == pytest.approx(expected.tp1)
    assert placed[0]["tp_levels"][1]["price"] == pytest.approx(expected.tp2)
    assert closed == []


@pytest.mark.asyncio
async def test_tick_exception_caught_and_logged_without_stopping_next_tick(tmp_path: Path):
    """An exception inside tick 1 is caught and logged via loguru without halting tick 2."""
    engine = BreakoutEngine(use_memory=True)
    await engine.initialize()
    monitor = _make_monitor(tmp_path)

    logs: list[str] = []
    sink_id = loguru_logger.add(lambda m: logs.append(str(m)), level="INFO")

    fake_ms = MagicMock()
    fake_ms._exchanges = {}
    fake_ms.fetch_open_positions = AsyncMock(return_value=[])

    try:
        with (
            patch("services.market_service.get_market_service", AsyncMock(return_value=fake_ms)),
            patch("services.position_monitor_service.get_position_monitor", return_value=monitor),
            patch(
                "services.coin_universe_service.CoinUniverseService.get_eligible_perpetual_coins",
                AsyncMock(side_effect=[RuntimeError("9Router timeout"), []]),
            ),
        ):
            await engine.run_continuous(monitor_interval=1, max_cycles=2)

        assert any("WATCHDOG_TICK_ERROR" in m and "9Router timeout" in m for m in logs)
        assert any("TICK_CHECK | Live Open Positions:" in m for m in logs)
    finally:
        loguru_logger.remove(sink_id)
        await engine.stop()
