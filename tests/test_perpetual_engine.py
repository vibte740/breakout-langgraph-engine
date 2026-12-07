"""Unit and integration tests for DB-driven perpetual breakout engine."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from config.settings import Settings
from graph.nodes import execute_trade_node
from graph.workflow import BreakoutEngine, build_coin_thread_id
from models.state import (
    AIGatekeeperDecision,
    BreakoutSignal,
    MarketData,
    create_initial_state,
)
from services.coin_universe_service import (
    CoinUniverseService,
    MarketCapProvider,
    normalize_to_perpetual,
)


def _create_mock_dbs(tmp_path: Path) -> tuple[Path, Path]:
    trade_db = tmp_path / "trade.db"
    c1 = sqlite3.connect(trade_db)
    c1.execute(
        "CREATE TABLE live_symbol_whitelist (symbol TEXT, enabled INTEGER, rank INTEGER, score REAL)"
    )
    c1.executemany(
        "INSERT INTO live_symbol_whitelist VALUES (?, ?, ?, ?)",
        [
            ("BTCUSDT", 1, 1, 95.0),       # > $500M -> keep
            ("SMALLCAPUSDT", 1, 2, 80.0),  # <= $500M -> reject
            ("DISABLEDUSDT", 0, 3, 99.0),  # disabled -> ignore
        ],
    )
    c1.commit()
    c1.close()

    momentum_db = tmp_path / "momentum.db"
    c2 = sqlite3.connect(momentum_db)
    c2.execute(
        "CREATE TABLE trading_signals (signal_id TEXT, timestamp_ms INTEGER, exchange TEXT, symbol TEXT, score REAL)"
    )
    c2.execute(
        "CREATE TABLE market_opportunities (id INTEGER, timestamp_ms INTEGER, exchange TEXT, symbol TEXT, score REAL)"
    )
    c2.execute(
        "CREATE TABLE hourly_scalper_watchlist (id INTEGER, created_at_ms INTEGER, exchange TEXT, symbol TEXT, scalp_score REAL)"
    )
    c2.executemany(
        "INSERT INTO trading_signals VALUES (?, ?, ?, ?, ?)",
        [
            ("s1", 1000, "okx", "ETH/USDT", 90.0),        # > $500M -> keep
            ("s2", 1001, "bybit", "SPOTONLYUSDT", 85.0),  # spot-only -> reject
            ("s3", 1002, "binance", "NOCAPUSDT", 75.0),   # missing market cap -> reject
        ],
    )
    c2.commit()
    c2.close()
    return trade_db, momentum_db


def test_normalize_to_perpetual():
    assert normalize_to_perpetual("BTCUSDT") == ("BTC", "BTC/USDT:USDT", "BTCUSDT")
    assert normalize_to_perpetual("eth/usdt") == ("ETH", "ETH/USDT:USDT", "ETHUSDT")
    assert normalize_to_perpetual("SOL-USDT-SWAP") == ("SOL", "SOL/USDT:USDT", "SOLUSDT")
    assert normalize_to_perpetual("XRP/USDT:USDT") == ("XRP", "XRP/USDT:USDT", "XRPUSDT")
    assert normalize_to_perpetual("BTC/EUR") is None
    assert normalize_to_perpetual("ETHBTC") is None


@pytest.mark.asyncio
async def test_db_universe_market_cap_and_perpetual_filter(tmp_path: Path, monkeypatch):
    trade_db, momentum_db = _create_mock_dbs(tmp_path)
    canonical_db = tmp_path / "canonical.sqlite"
    conn = sqlite3.connect(canonical_db)
    conn.execute(
        "CREATE TABLE active_strategy_tickers (exchange TEXT, symbol TEXT, base_asset TEXT, "
        "perp_ccxt TEXT, matched_strategy TEXT, side TEXT, score REAL, last_price REAL, "
        "atr_pct_15m REAL, atr_1m_pct REAL, atr_5m_pct REAL, volume_ratio_15m REAL, "
        "spread_pct REAL, quote_volume_24h REAL, metrics_json TEXT, run_id TEXT, updated_at_utc3 TEXT)"
    )
    rows = [
        ("binance", "BTCUSDT", "BTC", "BTC/USDT:USDT", "SCANNER", "LONG", 9.0),
        ("binance", "SMALLCAPUSDT", "SMALLCAP", "SMALLCAP/USDT:USDT", "SCANNER", "LONG", 8.0),
        ("binance", "NOCAPUSDT", "NOCAP", "NOCAP/USDT:USDT", "SCANNER", "LONG", 7.0),
        ("bybit", "SPOTONLYUSDT", "SPOTONLY", "SPOTONLY/USDT:USDT", "SCANNER", "LONG", 8.5),
        ("okx", "ETHUSDT", "ETH", "ETH/USDT:USDT", "SCANNER", "LONG", 9.0),
    ]
    conn.executemany(
        "INSERT INTO active_strategy_tickers (exchange, symbol, base_asset, perp_ccxt, "
        "matched_strategy, side, score, last_price, atr_pct_15m, atr_1m_pct, atr_5m_pct, "
        "volume_ratio_15m, spread_pct, quote_volume_24h, metrics_json, run_id, updated_at_utc3) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, '{}', 'test', 'now')",
        rows,
    )
    conn.commit()
    conn.close()
    monkeypatch.setenv("CANONICAL_UNIVERSE_DB_PATH", str(canonical_db))
    cache_file = tmp_path / "market_cap_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "ts": 9999999999.0,  # non-stale
                "cache": {
                    "BTC": 1_200_000_000_000.0,
                    "ETH": 350_000_000_000.0,
                    "SMALLCAP": 450_000_000.0,   # <= $500M
                    "SPOTONLY": 900_000_000.0,   # > $500M, but spot-only on exchange
                },
            }
        )
    )

    settings = Settings(
        trade_db_path=str(trade_db),
        scanner_db_path=str(momentum_db),
        checkpoint_db=str(tmp_path / "cp.sqlite"),
        min_market_cap_usd=500_000_000.0,
        universe_require_market_cap=True,
    )
    provider = MarketCapProvider(cache_file=cache_file, ttl_seconds=3600)
    universe = CoinUniverseService(settings=settings, market_cap_provider=provider)

    mock_exchanges = {
        "binance": SimpleNamespace(
            markets={
                "BTC/USDT:USDT": {"swap": True, "linear": True, "active": True},
                "SMALLCAP/USDT:USDT": {"swap": True, "linear": True, "active": True},
                "NOCAP/USDT:USDT": {"swap": True, "linear": True, "active": True},
            }
        ),
        "okx": SimpleNamespace(
            markets={
                "ETH/USDT:USDT": {"swap": True, "linear": True, "active": True},
            }
        ),
        "bybit": SimpleNamespace(
            markets={
                # Spot-only: swap=False
                "SPOTONLY/USDT:USDT": {"swap": False, "linear": False, "type": "spot", "active": True},
            }
        ),
    }

    eligible = await universe.get_eligible_perpetual_coins(mock_exchanges)
    tickers = [(c.perp_ticker, c.exchange, c.market_type) for c in eligible]
    assert tickers == [
        ("BTCUSDT", "binance", "PERPETUAL"),
        ("ETHUSDT", "okx", "PERPETUAL"),
    ]


@pytest.mark.asyncio
async def test_per_coin_thread_id_isolation_and_immediate_webhook_dispatch(tmp_path: Path):
    db_path = tmp_path / "checkpoints.sqlite"
    engine = BreakoutEngine(checkpoint_db=str(db_path), use_memory=False)
    await engine.initialize()

    try:
        tid_btc = build_coin_thread_id("binance", "BTC/USDT:USDT", "15m")
        tid_eth = build_coin_thread_id("okx", "ETH/USDT:USDT", "15m")
        assert tid_btc == "perp_breakout:binance:BTC/USDT:USDT:15m"
        assert tid_eth == "perp_breakout:okx:ETH/USDT:USDT:15m"
        assert tid_btc != tid_eth

        # Seed isolated checkpoints for BTC and ETH
        s_btc = create_initial_state(
            symbols=["BTC/USDT:USDT"],
            thread_id=tid_btc,
            exchange="binance",
            market_type="PERPETUAL",
            market_cap_usd=1_200_000_000_000.0,
        )
        s_eth = create_initial_state(
            symbols=["ETH/USDT:USDT"],
            thread_id=tid_eth,
            exchange="okx",
            market_type="PERPETUAL",
            market_cap_usd=350_000_000_000.0,
        )
        await engine.app.aupdate_state({"configurable": {"thread_id": tid_btc}}, s_btc)
        await engine.app.aupdate_state({"configurable": {"thread_id": tid_eth}}, s_eth)

        snap_btc = await engine.app.aget_state({"configurable": {"thread_id": tid_btc}})
        snap_eth = await engine.app.aget_state({"configurable": {"thread_id": tid_eth}})
        assert snap_btc.values["symbols"] == ["BTC/USDT:USDT"]
        assert snap_eth.values["symbols"] == ["ETH/USDT:USDT"]
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_execute_trade_node_dispatches_perpetual_and_enforces_cooldown():
    tid = "perp_breakout:binance:BTC/USDT:USDT:15m"
    sym = "BTC/USDT:USDT"
    state = create_initial_state(
        symbols=[sym],
        thread_id=tid,
        exchange="binance",
        market_type="PERPETUAL",
        market_cap_usd=1_200_000_000_000.0,
    )
    state["market_data"][sym] = MarketData(
        symbol=sym,
        timeframe="15m",
        ohlcv=[],
        current_price=60100.0,
        atr=200.0,
        atr_pct=0.33,
        volume_avg_20=1000.0,
        volume_current=2400.0,
        donchian_high=60000.0,
        donchian_low=59000.0,
        donchian_mid=59500.0,
        ema_20=59800.0,
        ema_50=59400.0,
        rsi=61.0,
        adx=28.0,
    )
    state["breakout_signals"][sym] = BreakoutSignal(
        symbol=sym,
        direction="long",
        entry_price=60100.0,
        breakout_price=60100.0,
        atr=200.0,
        atr_pct=0.33,
        volume_ratio=2.4,
        breakout_strength=0.5,
        stop_loss=59800.0,
        take_profit=60700.0,
        risk_reward=2.0,
        donchian_high=60000.0,
        donchian_low=59000.0,
        confirmed=True,
        breakout_candle_close=60100.0,
        breakout_candle_close_ts=int(time.time() * 1000),
    )
    state["ai_decisions"][sym] = AIGatekeeperDecision(
        symbol=sym,
        action="approve",
        confidence=0.88,
        reasoning="Strong volume breakout",
        risk_factors=[],
    )

    mock_webhook = AsyncMock()
    mock_webhook.send_signal = AsyncMock(return_value={"success": True, "status_code": 200})

    with patch("graph.nodes.get_webhook_service", return_value=mock_webhook), patch(
        "graph.nodes.get_market_service",
        AsyncMock(return_value=SimpleNamespace(
            fetch_account_balance_usdt=AsyncMock(return_value=None),
            fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
        )),
    ):
        cmd1 = await execute_trade_node(state)

    assert mock_webhook.send_signal.await_count == 1
    sent_payload = mock_webhook.send_signal.call_args[0][0]
    assert sent_payload["session_id"] == tid
    assert sent_payload["thread_id"] == tid
    assert sent_payload["market_type"] == "PERPETUAL"
    assert sent_payload["exchange"] == "binance"
    assert sent_payload["symbol"] == "BTCUSDT"
    assert sent_payload["side"] == "LONG"
    assert sent_payload["entry"] == 60100.0
    # Brackets at 5x: 6.0% SL (-1.2%), 5.0% TP1 (+1.0%, 50%), 10.0% TP2 (+2.0%, 50%).
    assert sent_payload["leverage"] == 5
    assert 5.5 <= sent_payload["sl_roi_pct"] <= 12.0 + 1e-6
    assert sent_payload["tp1_roi_pct"] >= 5.0 - 1e-6
    assert sent_payload["tp2"] > 0
    assert sent_payload["stop_loss"] == pytest.approx(
        60100.0 * (1 - sent_payload["sl_roi_pct"] / 100 / 5), abs=1e-6
    )
    assert sent_payload["take_profit"] == pytest.approx(
        60100.0 * (1 + sent_payload["tp1_roi_pct"] / 100 / 5), abs=1e-6
    )
    assert sent_payload["tp2"] > 0
    assert sent_payload["tp_levels"][0]["close_pct"] == pytest.approx(0.5)
    assert sent_payload["tp_levels"][1]["close_pct"] == pytest.approx(0.5)
    assert sent_payload["confidence"] == 0.88
    assert "timestamp" in sent_payload

    # Second immediate call with persisted cooldown state should NOT dispatch duplicate webhook
    state2 = cmd1
    with patch("graph.nodes.get_webhook_service", return_value=mock_webhook), patch(
        "graph.nodes.get_market_service",
        AsyncMock(return_value=SimpleNamespace(
            fetch_account_balance_usdt=AsyncMock(return_value=None),
            fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
        )),
    ):
        cmd2 = await execute_trade_node(state2)

    assert mock_webhook.send_signal.await_count == 1
    assert cmd2["trade_decisions"][sym].status == "rejected"
    assert "cooldown" in cmd2["trade_decisions"][sym].error.lower()
