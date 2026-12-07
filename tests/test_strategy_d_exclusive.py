"""Tests verifying Strategy D exclusive lockdown across engine & webhook receiver."""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.state import BreakoutSignal
from services.coin_universe_service import CoinUniverseService
from services.loss_triggered_strategy_switcher import LossTriggeredStrategySwitcher
from services.micro_scalp_runner import MicroScalpRunner
from services.opportunity_hunter import OpportunityHunter
from services.order_list_producer import OrderListProducer
from services.position_checker import CheckerResult, PositionChecker
from services.position_controller import PositionController
from services.strategy_brain_db import DEPRECATED_BY_STRATEGY_D_REASON, StrategyBrainDB
from services.strategy_d_scalper import (
    BLOCKED_NON_STRATEGY_D,
    STRATEGY_D_ID,
    is_strategy_d_allowed,
)
from services.webhook_service import WebhookService


def test_strategy_brain_db_lockdown_and_switch_block(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    db_path = tmp_path / "brain.sqlite"
    db = StrategyBrainDB(db_path=db_path)
    db.register_micro_scalp_strategies(start_strategy_id="strategy_c", force=True)
    db.set_execution_mode("PARALLEL_ISOLATED")
    for legacy_id in ("strategy_a", "strategy_b", "strategy_c", "strategy_baseline"):
        db.set_strategy_status(legacy_id, "ACTIVE", reason="pre_lockdown")

    # Enable exclusive mode and lock SQLite
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    summary = db.enforce_strategy_d_exclusive()
    assert summary["active_strategy_id"] == STRATEGY_D_ID
    assert summary["execution_mode"] == "SINGLE_ACTIVE"
    assert summary["stopped_count"] >= 4

    snap = db.get_brain_snapshot()
    assert snap["control"]["execution_mode"] == "SINGLE_ACTIVE"
    assert snap["active_strategy_id"] == STRATEGY_D_ID
    assert snap["strategies"][STRATEGY_D_ID]["status"] == "ACTIVE"

    for sid, row in snap["strategies"].items():
        if sid != STRATEGY_D_ID:
            assert row["status"] == "STOPPED", f"{sid} must be STOPPED"
            assert row["stop_reason"] == DEPRECATED_BY_STRATEGY_D_REASON

    # Mutators cannot re-enable legacy strategies or PARALLEL_ISOLATED
    res = db.stop_and_switch_strategy(STRATEGY_D_ID, "strategy_a", "should_fail")
    assert res["switched"] is False
    assert res["error"] == BLOCKED_NON_STRATEGY_D

    reg_res = db.register_micro_scalp_strategies(start_strategy_id="strategy_c", force=True)
    assert reg_res.get("locked") is True
    assert db.get_brain_snapshot()["active_strategy_id"] == STRATEGY_D_ID

    db.set_strategy_status("strategy_b", "ACTIVE", reason="attempt")
    assert db.get_strategy("strategy_b")["status"] == "STOPPED"

    db.set_execution_mode("PARALLEL_ISOLATED")
    assert db.get_brain_snapshot()["control"]["execution_mode"] == "SINGLE_ACTIVE"

    # Entry checks allow ONLY strategy_d
    assert db.is_strategy_allowed_for_entry("strategy_d", side="LONG") == (True, "OK")
    for blocked in ("strategy_a", "strategy_b", "strategy_c", "POSITION_CHECKER", "SCANNER"):
        ok, err = db.is_strategy_allowed_for_entry(blocked, side="LONG")
        assert ok is False
        assert err == BLOCKED_NON_STRATEGY_D


@pytest.mark.asyncio
async def test_legacy_scanners_and_switchers_disabled(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    settings = SimpleNamespace(
        strategy_d_exclusive_enabled=True,
        opportunity_hunter_enabled=True,
        order_list_enabled=True,
        micro_router_enabled=True,
        min_market_cap_usd=500_000_000.0,
        universe_require_market_cap=False,
        checkpoint_db=str(tmp_path / "ckpt.sqlite"),
        trade_db_path=str(tmp_path / "missing_trade.db"),
        scanner_db_path=str(tmp_path / "missing_scan.db"),
    )

    hunter = OpportunityHunter(settings=settings, state_path=tmp_path / "hunter.json")
    await hunter.start()
    assert hunter.running is False
    tick_res = await hunter.tick()
    assert tick_res["skipped"] is True
    assert tick_res["reason"] == BLOCKED_NON_STRATEGY_D

    univ = CoinUniverseService(settings=settings)
    coins = await univ.get_eligible_perpetual_coins(exchanges={})
    assert coins == []

    ctrl = PositionController(interval=5)
    sig, reason = await ctrl._attempt_new_entry()
    assert sig is None
    assert reason == BLOCKED_NON_STRATEGY_D

    switcher = LossTriggeredStrategySwitcher(settings=settings, enable_llm=False)
    sw_res = await switcher.run_once("test")
    assert sw_res["skipped"] is True
    assert sw_res["reason"] == BLOCKED_NON_STRATEGY_D
    mr_res = await switcher.run_micro_router("test")
    assert mr_res["switch"] is False
    assert mr_res["reason"] == BLOCKED_NON_STRATEGY_D

    producer = OrderListProducer(settings=settings, state_path=tmp_path / "ol.json")
    ol_res = await producer.refresh(force=True)
    assert ol_res["status"] == "DISABLED"


def test_strategy_d_whitelist_helper(monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "false")
    for sid in (
        "strategy_a",
        "strategy_b",
        "strategy_c",
        "strategy_d",
        "strategy_e",
        "strategy_baseline",
        "pulse15_scalp_guard",
        "POSITION_CHECKER",
    ):
        assert is_strategy_d_allowed(sid) == (True, "OK")
    assert is_strategy_d_allowed("", strategy="strategy_d") == (True, "OK")
    assert is_strategy_d_allowed("", strategy="MANUAL-PANEL", source="MANUAL", allow_manual=True) == (True, "OK")


@pytest.mark.asyncio
async def test_position_checker_and_webhook_service_gates(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    monkeypatch.setenv("STRATEGY_BRAIN_DB", str(tmp_path / "brain.sqlite"))

    class _FakeSettings:
        strategy_d_exclusive_enabled = True
        strategy_d_live_execution_enabled = True
        position_checker_enabled = True
        position_checker_require_market_cap = False
        webhook_url = "http://127.0.0.1:9999/webhook/all"
        webhook_secret = "unit-secret"
        webhook_timeout = 2.0
        live_webhook_mode = "broker"
        demo_training_lab_enabled = False
        sl_roi_pct = 0.03
        tp1_roi_pct = 0.025
        tp2_roi_pct = 0.045
        binance_balance_pct = 0.25
        okx_balance_allocation_pct = 0.72
        position_balance_pct = 0.25
        max_position_margin_usdt = 2.5

    checker = PositionChecker(settings=_FakeSettings(), state_path=tmp_path / "pc.json")
    bad_direct = await checker._dispatch_direct_setup(
        {"symbol": "SOLUSDT", "side": "LONG", "broker": "binance", "strategy_id": "strategy_a"},
        entry_price=150.0,
        now=1_700_000_000.0,
    )
    assert bad_direct["ok"] is False
    assert bad_direct["error"] == BLOCKED_NON_STRATEGY_D

    bad_queue = await checker._dispatch_order(
        {"symbol": "SOLUSDT", "side": "LONG", "broker": "binance", "strategy_id": "strategy_c"}
    )
    assert bad_queue["ok"] is False
    assert bad_queue["error"] == BLOCKED_NON_STRATEGY_D

    q_res = CheckerResult()
    await checker._consume_queue(q_res, {})
    assert any(BLOCKED_NON_STRATEGY_D in r for r in q_res.rejections)

    # WebhookService blocks strategy_a/b/c/POSITION_CHECKER/SCANNER, allows strategy_d + reduce_only
    ws = WebhookService(settings=_FakeSettings())
    captured: list[dict] = []

    class _FakeResp:
        status_code = 200
        headers = {"content-type": "application/json"}
        text = '{"status":"ok"}'

        def json(self):
            return {"status": "ok"}

    async def _fake_post(url, payload, headers):
        captured.append(dict(payload))
        return _FakeResp()

    monkeypatch.setattr(ws, "_post_with_retry", _fake_post)

    for bad_payload in (
        {"exchange": "binance", "symbol": "SOLUSDT", "side": "LONG", "strategy_id": "strategy_a"},
        {"exchange": "binance", "symbol": "SOLUSDT", "side": "LONG", "strategy_id": "POSITION_CHECKER"},
        {"exchange": "binance", "symbol": "SOLUSDT", "side": "LONG", "source": "SCANNER"},
    ):
        res = await ws.send_signal(dict(bad_payload))
        assert res["success"] is False
        assert res["error"] == BLOCKED_NON_STRATEGY_D

    good_payload = {
        "exchange": "binance",
        "symbol": "SOLUSDT",
        "side": "LONG",
        "strategy_id": "strategy_d",
        "strategy": "STRATEGY_D",
        "origin": "lg_strategy_d",
        "single_tp": False,
        "entry": 100.0,
        "entry_price": 100.0,
        "stop_loss": 99.5,
        "tp1": 100.5,
        "tp2": 100.9,
        "sl_roi_pct": 2.5,
        "tp1_roi_pct": 2.5,
        "tp2_roi_pct": 4.5,
        "tp1_close_pct": 0.5,
        "tp2_close_pct": 0.5,
        "leverage": 5,
    }
    good_res = await ws.send_signal(dict(good_payload))
    assert good_res["success"] is True
    assert captured[-1]["margin_usdt"] == pytest.approx(2.5)
    assert captured[-1]["leverage"] == 5
    assert captured[-1]["backstop_only"] is True
    assert captured[-1]["single_tp"] is False
    assert float(captured[-1]["tp1"]) == 0.0
    assert float(captured[-1]["tp2"]) == 0.0

    close_res = await ws.send_signal(
        {"exchange": "binance", "symbol": "SOLUSDT", "side": "close", "reduce_only": True, "strategy_id": "strategy_a"}
    )
    assert close_res["success"] is True


@pytest.mark.asyncio
async def test_execute_trade_node_blocks_non_strategy_d(monkeypatch):
    from graph import nodes

    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    monkeypatch.setattr(nodes, "get_settings", lambda: SimpleNamespace(
        strategy_d_exclusive_enabled=True,
        exchange_id="binance",
        blocked_hours_utc="19:00-23:30",
        funding_hours_utc="0,8,16",
        funding_guard_minutes=5,
        trading_hours_enabled=False,
        funding_guard_enabled=False,
        micro_scalp_session_agnostic=True,
    ))

    class _NeverSendWebhook:
        async def send_signal(self, payload, url=None):
            raise AssertionError("WebhookService.send_signal must never be invoked for blocked strategies")

    async def _fake_ws():
        return _NeverSendWebhook()

    monkeypatch.setattr(nodes, "get_webhook_service", _fake_ws)
    sig = BreakoutSignal(
        symbol="SOL/USDT:USDT",
        direction="long",
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=102.0,
        risk_reward=2.0,
        confidence=0.8,
        breakout_price=100.0,
        breakout_strength=0.8,
        volume_ratio=1.5,
        atr=0.5,
        atr_pct=0.5,
        donchian_high=100.0,
        donchian_low=98.0,
        confirmed=True,
        reason="legacy",
        setup_type="strategy_a",
    )
    cmd = await nodes.execute_trade_node(
        {
            "symbols": ["SOL/USDT:USDT"],
            "market_data": {},
            "breakout_signals": {"SOL/USDT:USDT": sig},
            "ai_decisions": {},
            "trade_decisions": {},
            "execution_results": {},
            "active_positions": 0,
            "last_webhook_dispatch_ts": {},
            "last_breakout_direction": {},
            "strategy_id": "strategy_a",
            "source": "LANGGRAPH",
            "errors": {},
        }
    )
    out = cmd if isinstance(cmd, dict) else cmd.update
    td = out["trade_decisions"]["SOL/USDT:USDT"]
    assert td.status == "rejected"
    assert td.error == BLOCKED_NON_STRATEGY_D
    assert out["errors"]["SOL/USDT:USDT"] == BLOCKED_NON_STRATEGY_D


def test_receiver_live_guards_strategy_d_exclusive(monkeypatch):
    guards_path = Path("/root/tv-webhook-receiver/core/live_guards.py")
    spec = importlib.util.spec_from_file_location("receiver_live_guards_test", guards_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    assert mod.check_strategy_d_exclusive({"strategy_id": "strategy_d"}) == (True, "OK")
    assert mod.check_strategy_d_exclusive(
        {"source": "MANUAL", "strategy": "MANUAL-PANEL", "alert": "manual_panel_binance"}
    ) == (True, "OK")
    for bad in (
        {"source": "SCANNER"},
        {"source": "SCANNER", "strategy_id": "strategy_d"},
        {"strategy": "SCANNER-PANEL", "source": "MANUAL"},
        {"symbol": "SOLUSDT", "side": "buy"},
    ):
        ok, err = mod.check_strategy_d_exclusive(bad)
        assert ok is False
        assert err == mod.BLOCKED_NON_STRATEGY_D

    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    for allowed_sid in (
        "strategy_a",
        "strategy_b",
        "strategy_c",
        "strategy_d",
        "strategy_e",
        "strategy_baseline",
        "pulse15_scalp_guard",
        "position_checker",
    ):
        assert mod.check_strategy_d_exclusive({"strategy_id": allowed_sid}) == (True, "OK")


@pytest.mark.asyncio
async def test_strategy_d_broad_ccxt_discovery_and_telemetry(tmp_path: Path, monkeypatch):
    import sqlite3
    import graph.ccxt_universe_subagent as cu
    import services.scalping_db as sdb
    from services.live_telemetry import TelemetryHub

    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    monkeypatch.setenv("ENGINE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ENGINE_LOG_DIR", str(tmp_path))

    brain_db = tmp_path / "strategy_brain.sqlite"
    canon_db = tmp_path / "canonical_strategy_universe.sqlite"
    scalp_db = tmp_path / "scalping_system.sqlite"
    monkeypatch.setenv("STRATEGY_BRAIN_DB", str(brain_db))
    monkeypatch.setenv("CANONICAL_UNIVERSE_DB_PATH", str(canon_db))
    monkeypatch.setattr(sdb, "SCALPING_DB_PATH", scalp_db)

    StrategyBrainDB(db_path=brain_db).enforce_strategy_d_exclusive()

    def _candles_1m():
        base_ts = 1_700_000_000_000
        return [
            [base_ts + i * 60_000, 100.0 + i * 0.05, 100.2 + i * 0.05, 99.9 + i * 0.05, 100.1 + i * 0.05, 1200.0]
            for i in range(40)
        ]

    def _candles_5m():
        base_ts = 1_700_000_000_000
        return [
            [base_ts + i * 300_000, 100.0 + i * 0.1, 100.5 + i * 0.1, 99.8 + i * 0.1, 100.2 + i * 0.1, 5000.0]
            for i in range(25)
        ]

    async def _fake_fetcher(ex_id: str) -> list[dict]:
        # Produce 40 unique symbols total across 3 exchanges (well above static 25 cap)
        idx_map = {"binance": range(1, 16), "bybit": range(16, 30), "okx": range(30, 41)}
        out = []
        for idx in idx_map.get(ex_id, []):
            sym = f"COIN{idx}USDT"
            out.append(
                {
                    "exchange": ex_id,
                    "symbol": sym,
                    "perp_ccxt": f"COIN{idx}/USDT:USDT",
                    "last_price": 100.0 + idx * 0.1,
                    "spread_pct": 0.02,
                    "quote_volume_24h": 25_000_000.0 + idx * 100_000.0,
                    "percentage_24h": 1.2 if idx % 2 == 0 else -1.1,
                    "high_24h": 105.0,
                    "low_24h": 95.0,
                    "ohlcv_1m": _candles_1m(),
                    "ohlcv_5m": _candles_5m(),
                    "ohlcv_15m": [],
                    "ohlcv_1h": [],
                }
            )
        return out

    res = await cu.run_ccxt_universe_scan(
        db_path=canon_db,
        exchanges=["binance", "bybit", "okx"],
        market_fetcher=_fake_fetcher,
    )
    assert res["persisted_count"] == 40

    conn_c = sqlite3.connect(str(canon_db))
    c_rows = conn_c.execute("SELECT matched_strategy, COUNT(*) FROM active_strategy_tickers GROUP BY matched_strategy").fetchall()
    conn_c.close()
    assert c_rows == [("STRATEGY_D", 40)]

    conn_s = sqlite3.connect(str(scalp_db))
    s_rows = conn_s.execute("SELECT active_strategy_id, COUNT(*) FROM scalp_universe_tickers GROUP BY active_strategy_id").fetchall()
    conn_s.close()
    assert s_rows == [("strategy_d", 40)]

    snap = TelemetryHub().snapshot()
    assert snap["strategy"]["active_strategy_id"] == "strategy_d"
    assert snap["strategy"]["slots"]["D"]["status"] == "ACTIVE"
    assert snap["universe"]["syms_active_count"] == 40
    assert len(snap["universe"]["top_tracked"]) == 40
    assert all(row["strategy"] == "STRATEGY_D" for row in snap["universe"]["top_tracked"])


@pytest.mark.asyncio
async def test_strategy_d_scan_records_evaluations_and_dispatches(tmp_path: Path, monkeypatch):
    import sqlite3
    import time as _time
    import services.live_status_service as lss
    import services.scalping_db as sdb
    from services.strategy_d_scalper import STRATEGY_D_ID
    from services.strategy_d_session_manager import reset_strategy_d_session_manager

    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    monkeypatch.setenv("ENGINE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STRATEGY_BRAIN_DB", str(tmp_path / "brain.sqlite"))
    monkeypatch.setenv("STRATEGY_D_SESSIONS_DB", str(tmp_path / "sd_sessions.sqlite"))
    monkeypatch.setenv("TINY_PROFIT_JOURNAL_CSV", str(tmp_path / "tiny_profit_journal.csv"))
    monkeypatch.setattr(sdb, "SCALPING_DB_PATH", tmp_path / "scalping.sqlite")
    reset_strategy_d_session_manager()
    lss.reset_cycle()

    # Populate 2 dynamic Strategy D coins in scalping DB
    sdb.replace_universe_tickers(
        [
            {
                "id": "binance:PASSUSDT",
                "exchange": "binance",
                "symbol": "PASSUSDT",
                "base_asset": "PASS",
                "volume_24h_usd": 50_000_000.0,
                "spread_pct": 0.02,
                "atr_1m_pct": 0.25,
                "atr_5m_pct": 0.50,
                "atr_15m_pct": 0.80,
                "scalp_score": 8.5,
                "bias": "long",
                "active_strategy_id": STRATEGY_D_ID,
                "last_price": 100.0,
                "updated_at_utc3": "2026-12-07T02:00:00+03:00",
            },
            {
                "id": "bybit:FAILUSDT",
                "exchange": "bybit",
                "symbol": "FAILUSDT",
                "base_asset": "FAIL",
                "volume_24h_usd": 30_000_000.0,
                "spread_pct": 0.02,
                "atr_1m_pct": 0.20,
                "atr_5m_pct": 0.40,
                "atr_15m_pct": 0.60,
                "scalp_score": 7.5,
                "bias": "neutral",
                "active_strategy_id": STRATEGY_D_ID,
                "last_price": 50.0,
                "updated_at_utc3": "2026-12-07T02:00:00+03:00",
            },
        ]
    )

    now = _time.time()
    base_ms = int((now - 60 * 35) // 60 * 60 * 1000)

    def _strong_long_candles():
        rows = []
        price = 100.0
        for i in range(36):
            # Stair-step uptrend with mild dips so RSI7 stays 55..75 and ext <= 1.5 ATR
            step = -0.04 if i in (8, 16, 24, 30) else 0.14
            o = price
            c = o + step
            h = max(o, c) + 0.03
            l = min(o, c) - 0.03
            vol = 1000.0 if i < 34 else 2200.0
            rows.append([base_ms + i * 60_000, o, h, l, c, vol])
            price = c
        return rows

    def _flat_candles():
        return [[base_ms + i * 60_000, 50.0, 50.01, 49.99, 50.0, 500.0] for i in range(36)]

    class _MockMarket:
        async def fetch_ohlcv(self, symbol, tf, limit=80, exchange_id=None):
            return _strong_long_candles() if symbol == "PASSUSDT" else _flat_candles()

        async def fetch_top_of_book(self, symbol, exchange_id=None):
            return {"bid": 99.99, "ask": 100.01, "mid": 100.0, "spread_pct": 0.0002, "exchange": exchange_id or "binance"}

        async def fetch_orderbook_depth_usd(self, ex_id, symbol, limit=5):
            return 120_000.0

        async def fetch_last_price(self, symbol, exchange_id=None):
            return 104.0

    class _MockWebhook:
        def __init__(self):
            self.sent = []

        async def send_signal(self, payload, url=None):
            self.sent.append(dict(payload))
            return {"success": True, "response": {"status": "ok", "entry": payload["entry"], "order_id": "ord-sd-1"}}

    class _FakeSettings:
        strategy_d_exclusive_enabled = True
        strategy_d_live_execution_enabled = True
        position_checker_enabled = True
        position_checker_require_market_cap = True  # Even if True, Strategy D bypasses CoinGecko
        position_checker_scan_batch_size = 20
        position_checker_scan_concurrency = 4
        position_checker_min_margin_usdt = 2.5
        order_list_leverage = 5
        dry_run = False

        @staticmethod
        def get_enabled_exchanges():
            return ["binance", "bybit", "okx"]

    checker = PositionChecker(settings=_FakeSettings(), market_service=_MockMarket(), webhook_service=_MockWebhook(), state_path=tmp_path / "pc.json")
    found = await checker._scan_live_candidates(now)
    # FAILUSDT rejected & recorded; PASSUSDT evaluated & recorded (and if approved, dispatchable)
    snaps = lss.candidate_snapshot(limit=25, direction="")
    eval_syms = {row["symbol"] for row in snaps}
    assert "FAILUSDT" in eval_syms
    assert "PASSUSDT" in eval_syms
    assert all(row.get("strategy") == "strategy_d" for row in snaps)
    fail_row = next(row for row in snaps if row["symbol"] == "FAILUSDT")
    assert fail_row["action"] == "reject"

    # Also verify direct dispatch works cleanly with Strategy D contract & origin="lg"
    disp = await checker._dispatch_direct_setup(
        {
            "symbol": "NEWPERPUSDT",
            "side": "LONG",
            "broker": "binance",
            "strategy": "STRATEGY_D",
            "strategy_id": "strategy_d",
            "source": "strategy_d_1m",
            "sl_roi_pct": 2.5,
            "tp1_roi_pct": 2.5,
            "tp2_roi_pct": 4.5,
            "market_cap_usd": 0.0,  # missing CoinGecko cap must NOT block Strategy D
        },
        entry_price=10.0,
        now=now,
    )
    assert disp["ok"] is True
    sent_payload = checker._webhook_service.sent[-1]
    assert sent_payload["strategy_id"] == "strategy_d"
    assert sent_payload["origin"] == "lg"
    assert sent_payload["leverage"] == 5
    assert sent_payload["max_margin_usdt"] == 2.5
