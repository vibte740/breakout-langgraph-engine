"""Tests for the Continuous Tick-Trigger Watchdog, Live Position Sync & Purge,
Flat-State Auto-Entry, and Mandatory ROI SL/TP Guard."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from loguru import logger as loguru_logger

from graph.workflow import BreakoutEngine, build_coin_thread_id
from services.position_monitor_service import PositionMonitorService, TrackedPosition
from services.profit_floor_store import ProfitFloorStore
from services.roi_levels import compute_roi_levels
from services.symbol_standby_store import SymbolStandbyStore


def _make_monitor(tmp_path: Path, **overrides) -> PositionMonitorService:
    base = dict(
        profit_floor_usdt=0.80,
        use_net_pnl=False,
        taker_fee_rate=0.00055,
        slippage_buffer_pct=0.0005,
        reversal_grace_seconds=300,
        trailing_atr_mult_5m=0.75,
        post_profit_floor_cooldown_seconds=180,
        post_sl_cooldown_seconds=180,
        max_sl_distance_pct=0.045,
        protect_missing_tp_sl=True,
        cross_broker_symbol_lock_enabled=True,
        enforce_negative_pnl_standby=False,
        negative_pnl_standby_seconds=3600,
        target_leverage=10,
        sl_roi_pct=0.08,
        tp1_roi_pct=0.12,
        tp2_roi_pct=0.14,
        primary_timeframe="5m",
    )
    base.update(overrides)
    settings = SimpleNamespace(**base)
    return PositionMonitorService(
        settings=settings,
        store=ProfitFloorStore(tmp_path / "pf.sqlite"),
        standby_store=SymbolStandbyStore(tmp_path / "sb.sqlite", ttl_seconds=3600),
    )


@pytest.mark.asyncio
async def test_watchdog_tick_loop_survives_errors_and_logs_tick_check(tmp_path: Path):
    """run_continuous catches cycle errors via loguru, logs TICK_CHECK, and auto-scans when flat."""
    engine = BreakoutEngine(use_memory=True)
    await engine.initialize()

    messages: list[str] = []
    sink_id = loguru_logger.add(lambda m: messages.append(str(m)), level="INFO")

    try:
        monitor = _make_monitor(tmp_path)
        fake_ms = MagicMock()
        fake_ms._exchanges = {"binance": MagicMock()}
        fake_ms.fetch_open_positions = AsyncMock(
            side_effect=[RuntimeError("CCXT timeout"), []]
        )

        fake_cand = SimpleNamespace(
            exchange="binance",
            perp_ccxt="BTC/USDT:USDT",
            perp_ticker="BTCUSDT",
            market_cap_usd=1_000_000_000.0,
        )
        run_coin_mock = AsyncMock(return_value={})

        with (
            patch("services.market_service.get_market_service", AsyncMock(return_value=fake_ms)),
            patch("services.position_monitor_service.get_position_monitor", return_value=monitor),
            patch(
                "services.coin_universe_service.CoinUniverseService.get_eligible_perpetual_coins",
                AsyncMock(return_value=[fake_cand]),
            ),
            patch.object(engine, "run_coin_cycle", run_coin_mock),
        ):
            await engine.run_continuous(monitor_interval=1, max_cycles=2)

        assert any("TICK_CHECK | Live Open Positions: 0/5 | Action: SCANNING_FOR_ENTRY" in m for m in messages)
        assert run_coin_mock.await_count == 2
    finally:
        loguru_logger.remove(sink_id)
        await engine.stop()


@pytest.mark.asyncio
async def test_vanished_position_purges_locks_peak_and_thread_id(tmp_path: Path):
    """When a position disappears on exchange, local lock, peak_pnl_usdt, and thread_id are purged."""
    monitor = _make_monitor(tmp_path)
    purged_threads: list[str] = []

    async def _on_purge(tid: str) -> None:
        purged_threads.append(tid)

    monitor.set_thread_purge_callback(_on_purge)

    pos = TrackedPosition(
        thread_id=build_coin_thread_id("binance", "ETH/USDT:USDT", "5m"),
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
        opened_at_ts=100.0,
        peak_pnl_usdt=1.50,
        profit_floor_armed=True,
    )
    monitor.register_position(pos)
    monitor.get_store().upsert("binance", "ETH/USDT:USDT", "long", 2000.0, 1.50, True)

    fake_ms = MagicMock()
    fake_ms.fetch_open_positions = AsyncMock(return_value=[])

    sync = await monitor.sync_live_positions(fake_ms, now_ts=200.0)
    await asyncio.sleep(0)  # allow scheduled purge task to run

    assert sync["purged"] == 1
    assert "binance:ETH/USDT:USDT" not in monitor.active_positions
    assert monitor.get_store().get("binance", "ETH/USDT:USDT", "long", 2000.0) is None
    assert "perp_breakout:binance:ETH/USDT:USDT:5m" in purged_threads
    assert monitor.is_symbol_in_cooldown("ETHUSDT", now_ts=200.0)
    assert not monitor.is_symbol_in_cooldown("SOLUSDT", now_ts=200.0)


@pytest.mark.asyncio
async def test_every_tick_attaches_missing_roi_sl_tp_without_300s_skip(tmp_path: Path):
    """If SL or TP is missing on a live position, sync_live_positions attaches 8%/12%/14% ROI brackets."""
    monitor = _make_monitor(tmp_path)
    placed_calls: list[dict] = []

    async def _place_protective(**kwargs):
        placed_calls.append(kwargs)
        return {"sl_order_id": "sl_1", "tp_order_ids": ["tp_1", "tp_2"]}

    fake_ms = MagicMock()
    fake_ms.place_protective_orders = AsyncMock(side_effect=_place_protective)
    fake_ms.fetch_open_positions = AsyncMock(
        return_value=[
            {
                "broker": "bybit",
                "symbol": "SOL/USDT:USDT",
                "perp_ticker": "SOLUSDT",
                "side": "long",
                "qty": 2.0,
                "entry_price": 100.0,
                "mark_price": 100.2,
                "unrealized_pnl": 0.4,
                "leverage": 10.0,
                "stop_loss": 0.0,
                "take_profit": 0.0,
                "tp_count": 0,
            }
        ]
    )

    res = await monitor.sync_live_positions(fake_ms, now_ts=1000.0)
    assert res["protected"] == 1
    assert len(placed_calls) == 1
    call = placed_calls[0]
    expected = compute_roi_levels(100.0, "long", 10.0, sl_roi_pct=0.08, tp1_roi_pct=0.12, tp2_roi_pct=0.14)
    assert call["sl_price"] == pytest.approx(expected.sl)
    assert call["tp_levels"][0]["price"] == pytest.approx(expected.tp1)
    assert call["tp_levels"][1]["price"] == pytest.approx(expected.tp2)
    assert call["place_sl"] is True
    assert call["place_tp"] is True
