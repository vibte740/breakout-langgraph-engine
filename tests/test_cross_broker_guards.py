"""Tests for cross-broker profit-floor persistence, post-SL reset, and live discovery."""
from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from config.settings import Settings
from services.coin_universe_service import CoinUniverseService
from services.position_monitor_service import PositionMonitorService
from services.profit_floor_store import ProfitFloorStore


def _settings(**overrides):
    base = dict(
        profit_floor_usdt=0.80,
        use_net_pnl=False,
        taker_fee_rate=0.00055,
        post_profit_floor_cooldown_seconds=180,
        post_sl_cooldown_seconds=180,
        max_sl_distance_pct=0.045,
        protect_missing_tp_sl=False,
        cross_broker_symbol_lock_enabled=True,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class FakeLiveMarket:
    """Minimal market adapter exposing live positions + reduceOnly close."""

    def __init__(self, positions: list[dict] | None = None):
        self.positions = positions or []
        self.closed: list[dict] = []
        self.protective_calls: list[dict] = []

    async def fetch_open_positions(self):
        return [dict(p) for p in self.positions]

    async def close_position_reduce_only(self, **kwargs):
        self.closed.append(kwargs)
        return {"closed": True}

    async def place_protective_orders(self, **kwargs):
        self.protective_calls.append(kwargs)
        return {"sl_order_id": "sl_1", "tp_order_ids": ["tp_1"]}


def _live_pos(
    broker: str = "binance",
    symbol: str = "BTC/USDT:USDT",
    side: str = "long",
    entry: float = 100.0,
    mark: float = 100.0,
    qty: float = 1.0,
) -> dict:
    return {
        "broker": broker,
        "symbol": symbol,
        "perp_ticker": symbol.replace("/USDT:USDT", "USDT").replace("/", ""),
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


# ---------------------------------------------------------------------------
# 1. $0.80 high-water floor across brokers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("broker", ["binance", "bybit", "okx"])
async def test_profit_floor_closes_after_peak_drops_below_080(broker: str):
    settings = _settings()
    store = ProfitFloorStore(":memory:")
    monitor = PositionMonitorService(settings=settings, store=store)
    market = FakeLiveMarket([_live_pos(broker=broker, mark=100.95)])

    # Peak +$0.95 >= $0.80: stay open (Rule A).
    events = await monitor.monitor_profit_floor(market)
    assert events == []
    assert market.closed == []
    rec = store.get(broker, "BTC/USDT:USDT", "long", 100.0)
    assert rec and rec["peak_pnl_usdt"] >= 0.80 and rec["armed"] is True

    # Drop to +$0.75 < $0.80: close immediately with reduceOnly (Rule B).
    market.positions[0]["mark_price"] = 100.75
    market.positions[0]["unrealized_pnl"] = 0.75
    events = await monitor.monitor_profit_floor(market)

    assert len(events) == 1
    assert events[0]["reason"] == "PROFIT_FLOOR_BREACH"
    assert events[0]["peak_pnl_usdt"] >= 0.95
    assert market.closed and market.closed[0]["qty"] == 1.0
    # State is cleared and the exact symbol enters a 180s cooldown.
    assert store.get(broker, "BTC/USDT:USDT", "long", 100.0) is None
    assert monitor.is_symbol_in_cooldown("BTCUSDT")
    assert monitor.remaining_cooldown("BTCUSDT") > 0


@pytest.mark.asyncio
async def test_profit_floor_never_closes_unarmed_loss():
    settings = _settings()
    store = ProfitFloorStore(":memory:")
    monitor = PositionMonitorService(settings=settings, store=store)
    market = FakeLiveMarket([_live_pos(mark=98.71, entry=100.0)])  # -$1.29

    events = await monitor.monitor_profit_floor(market)

    assert events == []
    assert market.closed == []
    rec = store.get("binance", "BTC/USDT:USDT", "long", 100.0)
    assert rec is not None
    assert rec["armed"] is False


@pytest.mark.asyncio
async def test_profit_floor_peak_survives_monitor_restart():
    settings = _settings()
    store = ProfitFloorStore(":memory:")
    first = PositionMonitorService(settings=settings, store=store)
    market = FakeLiveMarket([_live_pos(mark=100.95)])
    await first.monitor_profit_floor(market)

    # Simulate a restart: a brand-new monitor shares the persistent store.
    restarted = PositionMonitorService(settings=settings, store=store)
    market.positions[0]["mark_price"] = 100.75
    market.positions[0]["unrealized_pnl"] = 0.75
    events = await restarted.monitor_profit_floor(market)

    assert len(events) == 1
    assert market.closed


# ---------------------------------------------------------------------------
# 2. Post-SL reconciliation frees the slot immediately
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_sl_sync_purges_local_state_and_cools_only_symbol():
    settings = _settings()
    store = ProfitFloorStore(":memory:")
    monitor = PositionMonitorService(settings=settings, store=store)
    market = FakeLiveMarket([_live_pos(broker="binance", symbol="JST/USDT:USDT")])

    synced = await monitor.sync_live_positions(market, sync_grace_seconds=0)
    assert synced["registered"] == 1
    assert monitor.is_symbol_active_across_brokers("JSTUSDT")

    # Exchange SL fires: the position disappears from the live snapshot.
    market.positions.clear()
    purged = await monitor.sync_live_positions(market, sync_grace_seconds=0)

    assert purged["purged"] == 1
    assert not monitor.is_symbol_active_across_brokers("JSTUSDT")
    assert monitor.is_symbol_in_cooldown("JSTUSDT")
    # Only the stopped-out symbol is cooled; the engine is not globally stalled.
    assert not monitor.is_symbol_in_cooldown("SOLUSDT")


class FailingLiveMarket(FakeLiveMarket):
    """Market adapter that reports a broker read failure (e.g. bad API key)."""

    async def fetch_open_positions(self, failures=None):
        if failures is not None:
            failures.add("binance")
        return []


@pytest.mark.asyncio
async def test_broker_read_failure_does_not_purge_tracked_positions():
    """An auth/network failure must not be mistaken for 'position closed'."""
    settings = _settings()
    store = ProfitFloorStore(":memory:")
    monitor = PositionMonitorService(settings=settings, store=store)
    market = FakeLiveMarket([_live_pos(broker="binance", symbol="BTC/USDT:USDT")])

    await monitor.sync_live_positions(market, sync_grace_seconds=0)
    assert monitor.is_symbol_active_across_brokers("BTCUSDT")

    # Broker position read fails (401). The local position must survive.
    result = await monitor.sync_live_positions(FailingLiveMarket(), sync_grace_seconds=0)

    assert result["failed_brokers"] == ["binance"]
    assert result["purged"] == 0
    assert monitor.is_symbol_active_across_brokers("BTCUSDT")


@pytest.mark.asyncio
async def test_missing_tp_is_attached_on_sync():
    settings = _settings(protect_missing_tp_sl=True)
    store = ProfitFloorStore(":memory:")
    monitor = PositionMonitorService(settings=settings, store=store)
    pos = _live_pos(mark=100.1)
    pos["take_profit"] = 0.0
    pos["tp_count"] = 0
    market = FakeLiveMarket([pos])

    await monitor.sync_live_positions(market, sync_grace_seconds=0)

    assert market.protective_calls, "expected a protective TP/SL repair call"
    call = market.protective_calls[0]
    assert call["place_tp"] is True
    assert call["tp_levels"][0]["price"] > 0


# ---------------------------------------------------------------------------
# 3. Every-60s full-market discovery beyond the local DB
# ---------------------------------------------------------------------------


class _FakeCapProvider:
    def __init__(self, known: dict[str, float] | None = None):
        self.known = known or {}

    async def refresh(self) -> None:
        return None

    def get_market_cap(self, base_asset: str) -> float | None:
        return self.known.get(base_asset.upper())


class _FakeExchange:
    def __init__(self, tickers: dict, markets: dict, depth_usd: float = 1_000_000.0):
        self._tickers = tickers
        self.markets = markets
        self._depth_usd = depth_usd

    async def fetch_tickers(self):
        return self._tickers

    async def fetch_order_book(self, symbol: str, limit: int = 5):
        level = [100.0, self._depth_usd / 200.0]
        return {"bids": [level] * 5, "asks": [level] * 5}


def _make_trade_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE live_symbol_whitelist (
            symbol TEXT PRIMARY KEY,
            enabled INTEGER NOT NULL DEFAULT 1,
            rank INTEGER,
            score REAL NOT NULL DEFAULT 0.0,
            source TEXT NOT NULL DEFAULT 'agent',
            note TEXT NOT NULL DEFAULT '',
            updated_at_ms INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO live_symbol_whitelist (symbol, enabled, rank, score, source, note, updated_at_ms) "
        "VALUES ('BTCUSDT', 1, 1, 0.9, 'agent', '', 0)"
    )
    conn.commit()
    conn.close()


@pytest.mark.asyncio
async def test_live_discovery_finds_unlisted_liquid_perpetual(tmp_path: Path):
    trade_db = tmp_path / "trade.db"
    _make_trade_db(trade_db)
    settings = Settings(
        trade_db_path=str(trade_db),
        scanner_db_path=str(tmp_path / "missing_momentum.db"),
        checkpoint_db=str(tmp_path / "cp.sqlite"),
        min_market_cap_usd=500_000_000.0,
        min_live_quote_volume_usd=50_000_000.0,
        max_spread_pct=0.0004,
        min_orderbook_depth_usd=100_000.0,
        live_discovery_max_depth_checks=5,
        enable_live_market_discovery=True,
        restrict_major_perp_universe=False,
    )
    provider = _FakeCapProvider(
        {"BTC": 1_200_000_000_000.0, "NEWCOIN": 800_000_000.0}
    )  # NEWCOIN now verifiable and >$500M
    universe = CoinUniverseService(settings=settings, market_cap_provider=provider)

    markets = {
        "BTC/USDT:USDT": {"swap": True, "linear": True, "active": True, "quote": "USDT"},
        "NEWCOIN/USDT:USDT": {"swap": True, "linear": True, "active": True, "quote": "USDT"},
        "THIN/USDT:USDT": {"swap": True, "linear": True, "active": True, "quote": "USDT"},
    }
    tickers = {
        "BTC/USDT:USDT": {"quoteVolume": 900_000_000.0, "bid": 100.0, "ask": 100.01, "last": 100.0},
        # Passes volume + 0.01% spread, unknown cap -> depth gate.
        "NEWCOIN/USDT:USDT": {"quoteVolume": 80_000_000.0, "bid": 10.0, "ask": 10.001, "last": 10.0},
        # Fails the $50M volume gate.
        "THIN/USDT:USDT": {"quoteVolume": 1_000_000.0, "bid": 1.0, "ask": 1.001, "last": 1.0},
    }
    exchanges = {"binance": _FakeExchange(tickers, markets, depth_usd=5_000_000.0)}

    eligible = await universe.get_eligible_perpetual_coins(
        exchanges, include_live_discovery=True
    )
    tickers_out = {c.perp_ticker for c in eligible}

    assert "BTCUSDT" in tickers_out
    assert "NEWCOINUSDT" in tickers_out
    assert "THINUSDT" not in tickers_out

    # The newly discovered coin is auto-upserted so future cycles track it.
    conn = sqlite3.connect(trade_db)
    row = conn.execute(
        "SELECT enabled FROM live_symbol_whitelist WHERE symbol = 'NEWCOINUSDT'"
    ).fetchone()
    conn.close()
    assert row is not None and row[0] == 1


@pytest.mark.asyncio
async def test_live_discovery_rejects_wide_spread(tmp_path: Path):
    trade_db = tmp_path / "trade.db"
    _make_trade_db(trade_db)
    settings = Settings(
        trade_db_path=str(trade_db),
        scanner_db_path=str(tmp_path / "missing_momentum.db"),
        checkpoint_db=str(tmp_path / "cp.sqlite"),
        min_live_quote_volume_usd=50_000_000.0,
        max_spread_pct=0.0004,
        enable_live_market_discovery=True,
    )
    provider = _FakeCapProvider({"BTC": 1_200_000_000_000.0})
    universe = CoinUniverseService(settings=settings, market_cap_provider=provider)
    markets = {"WIDE/USDT:USDT": {"swap": True, "linear": True, "active": True, "quote": "USDT"}}
    tickers = {
        # 1.0% spread -> rejected even though volume is high.
        "WIDE/USDT:USDT": {"quoteVolume": 500_000_000.0, "bid": 100.0, "ask": 101.0, "last": 100.5}
    }
    exchanges = {"bybit": _FakeExchange(tickers, markets)}

    eligible = await universe.get_eligible_perpetual_coins(
        exchanges, include_live_discovery=True
    )
    assert all(c.perp_ticker != "WIDEUSDT" for c in eligible)
