"""Tests for negative-PnL protection and the persistent 1-hour symbol standby."""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from graph.nodes import execute_trade_node
from models.state import (
    AIGatekeeperDecision,
    BreakoutSignal,
    MarketData,
    create_initial_state,
)
from services.position_monitor_service import PositionMonitorService, TrackedPosition, get_position_monitor
from services.profit_floor_store import ProfitFloorStore
from services.symbol_standby_store import SymbolStandbyStore


def _settings(**overrides):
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
        protect_missing_tp_sl=False,
        cross_broker_symbol_lock_enabled=True,
        enforce_negative_pnl_standby=True,
        negative_pnl_standby_seconds=3600,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class FakeLiveMarket:
    def __init__(self, positions: list[dict] | None = None):
        self.positions = positions or []
        self.closed: list[dict] = []

    async def fetch_open_positions(self):
        return [dict(p) for p in self.positions]

    async def close_position_reduce_only(self, **kwargs):
        self.closed.append(kwargs)
        return {"closed": True}


class Fake5mMarket(FakeLiveMarket):
    """Fake market that also serves closed 5m candles for the early-exit loop."""

    def __init__(self, positions: list[dict] | None = None, mark: float = 100.0):
        super().__init__(positions)
        self.mark = mark

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 40):
        now = int(time.time() * 1000)
        # Slightly descending candles so a 5m reversal is detectable.
        return [
            [now + i * 60_000, self.mark, self.mark, self.mark, self.mark, 1000.0]
            for i in range(40)
        ]

    def ohlcv_to_dataframe(self, ohlcv):
        from services.market_service import MarketService

        return MarketService.ohlcv_to_dataframe(ohlcv)


def _live_pos(entry: float = 100.0, mark: float = 100.0, qty: float = 1.0, side: str = "long") -> dict:
    return {
        "broker": "binance",
        "symbol": "BTC/USDT:USDT",
        "perp_ticker": "BTCUSDT",
        "side": side,
        "qty": qty,
        "entry_price": entry,
        "mark_price": mark,
        "unrealized_pnl": (mark - entry) * qty if side == "long" else (entry - mark) * qty,
        "initial_margin": 10.0,
        "leverage": 10.0,
        "stop_loss": 98.0,
        "take_profit": 102.0,
        "tp_count": 1,
    }


def _tracked(pos: dict) -> TrackedPosition:
    return TrackedPosition(
        thread_id="t",
        exchange=pos["broker"],
        symbol=pos["symbol"],
        perp_ticker=pos["perp_ticker"],
        direction=pos["side"],
        entry_price=pos["entry_price"],
        quantity=pos["qty"],
        remaining_qty=pos["qty"],
        stop_loss=pos["stop_loss"],
        initial_sl=pos["stop_loss"],
        breakeven_price=pos["entry_price"],
        tp1=pos["take_profit"],
        tp2=pos["take_profit"],
        tp3=pos["take_profit"],
    )


# ---------------------------------------------------------------------------
# 1. Negative unrealized PnL is never closed + 1h standby is armed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_negative_unrealized_pnl_not_closed_and_standby_3600s():
    settings = _settings()
    store = ProfitFloorStore(":memory:")
    standby = SymbolStandbyStore(":memory:", ttl_seconds=3600)
    monitor = PositionMonitorService(settings=settings, store=store, standby_store=standby)
    market = FakeLiveMarket([_live_pos(entry=100.0, mark=98.52)])  # -$1.48

    events = await monitor.monitor_profit_floor(market)

    assert events == []
    assert market.closed == [], "negative unarmed position must be left to exchange SL"
    assert monitor.is_symbol_in_standby("BTCUSDT")
    remaining = monitor.remaining_standby("BTCUSDT")
    assert 3590 <= remaining <= 3600
    # Cross-format normalization: all broker notations share the lockout.
    assert monitor.is_symbol_in_standby("BTC-USDT-SWAP")
    assert monitor.is_symbol_in_standby("BTC/USDT:USDT")


@pytest.mark.asyncio
async def test_negative_position_skipped_by_5m_early_exit_loop():
    settings = _settings()
    store = ProfitFloorStore(":memory:")
    standby = SymbolStandbyStore(":memory:", ttl_seconds=3600)
    monitor = PositionMonitorService(settings=settings, store=store, standby_store=standby)
    pos = _tracked(_live_pos(entry=100.0, mark=97.0))
    monitor._positions["binance:BTC/USDT:USDT"] = pos
    market = Fake5mMarket(mark=97.0)  # below the 98 SL *and* negative

    events = await monitor.check_open_positions(market)

    assert events == []
    assert market.closed == [], "losing position must be untouched by the local monitor"
    assert monitor.is_symbol_in_standby("BTCUSDT")


# ---------------------------------------------------------------------------
# 2. Standby blocks only the affected symbol until 3600s elapse
# ---------------------------------------------------------------------------


def _market_data(symbol: str, price: float = 10.0) -> MarketData:
    return MarketData(
        symbol=symbol,
        timeframe="5m",
        ohlcv=[],
        current_price=price,
        atr=0.1,
        atr_pct=1.0,
        volume_avg_20=1000.0,
        volume_current=2400.0,
        donchian_high=price,
        donchian_low=price - 0.2,
        donchian_mid=price - 0.1,
        ema_20=price - 0.05,
        ema_50=price - 0.1,
        rsi=60.0,
        adx=30.0,
    )


def _signal(symbol: str, price: float = 10.0) -> BreakoutSignal:
    return BreakoutSignal(
        symbol=symbol,
        direction="long",
        entry_price=price,
        breakout_price=price,
        breakout_strength=0.3,
        volume_ratio=2.0,
        atr=0.1,
        atr_pct=1.0,
        stop_loss=price * 0.98,
        take_profit=price * 1.02,
        risk_reward=2.0,
        donchian_high=price,
        donchian_low=price - 0.2,
        confirmed=True,
        breakout_detected_at=time.time(),
        breakout_candle_close=price,
        breakout_candle_close_ts=int(time.time() * 1000),
    )


def _state(*symbols: str, price: float = 10.0):
    state = create_initial_state(
        symbols=list(symbols),
        thread_id="perp_breakout:binance:BTC/USDT:USDT:5m",
        exchange="binance",
    )
    for sym in symbols:
        state["market_data"][sym] = _market_data(sym, price)
        state["breakout_signals"][sym] = _signal(sym, price)
        state["ai_decisions"][sym] = AIGatekeeperDecision(
            symbol=sym, action="approve", confidence=0.9, reasoning="ok"
        )
    return state


def _fake_monitor():
    return SimpleNamespace(
        active_positions={},
        is_symbol_in_cooldown=lambda *a, **k: False,
        remaining_cooldown=lambda *a, **k: 0.0,
        is_symbol_active_on_other_broker=lambda *a, **k: False,
        is_symbol_in_standby=lambda *a, **k: False,
        standby_minutes=lambda *a, **k: 0,
        register_position=lambda *a, **k: None,
    )


@pytest.mark.asyncio
async def test_standby_blocks_signal_but_other_symbols_trade():
    settings = _settings()
    standby = SymbolStandbyStore(":memory:", ttl_seconds=3600)
    standby.set("JSTUSDT", seconds=3600, reason="negative_unrealized_pnl")

    monitor = get_position_monitor()
    monitor._positions.clear()
    monitor._cooldown_until.clear()
    monitor._standby_store = standby
    monitor._profit_store = ProfitFloorStore(":memory:")

    state = _state("JST/USDT:USDT", "SOL/USDT:USDT")
    webhook = SimpleNamespace(
        send_signal=AsyncMock(return_value={"success": True, "status_code": 200})
    )
    fake_market = SimpleNamespace(
        fetch_account_balance_usdt=AsyncMock(return_value=None),
        fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
    )

    with patch("graph.nodes.get_webhook_service", AsyncMock(return_value=webhook)), \
         patch("graph.nodes.get_market_service", AsyncMock(return_value=fake_market)):
        result = await execute_trade_node(state)

    jst = result["trade_decisions"]["JST/USDT:USDT"]
    sol = result["trade_decisions"]["SOL/USDT:USDT"]

    assert jst.status == "rejected"
    assert "standby_1h_negative_pnl_volatility" in jst.error
    assert "remaining=" in jst.error
    assert sol.status == "executed"

    sent_symbols = [c.args[0].get("symbol") for c in webhook.send_signal.await_args_list]
    assert "JSTUSDT" not in sent_symbols
    assert "SOLUSDT" in sent_symbols

    # Cleanup global singletons for other tests.
    monitor._positions.clear()
    monitor._cooldown_until.clear()


@pytest.mark.asyncio
async def test_standby_expires_after_3600_seconds():
    standby = SymbolStandbyStore(":memory:", ttl_seconds=3600)
    now = time.time()
    standby.set("JSTUSDT", seconds=3600, reason="sl", now=now)

    assert standby.is_active("JSTUSDT", now=now + 3599)
    assert not standby.is_active("JSTUSDT", now=now + 3601)
    assert standby.remaining_minutes("JSTUSDT", now=now + 60) >= 59


def test_standby_persists_across_restart(tmp_path: Path):
    db = tmp_path / "symbol_standby.sqlite"
    first = SymbolStandbyStore(str(db), ttl_seconds=3600)
    first.set("JSTUSDT", seconds=3600, reason="negative_unrealized_pnl")
    first.close()

    second = SymbolStandbyStore(str(db), ttl_seconds=3600)
    assert second.is_active("JST-USDT-SWAP")
    assert second.remaining("JSTUSDT") > 3500
    second.close()
