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


def test_strategy_d_whitelist_helper():
    assert is_strategy_d_allowed("strategy_d") == (True, "OK")
    assert is_strategy_d_allowed("", strategy="strategy_d") == (True, "OK")
    assert is_strategy_d_allowed("strategy_a") == (False, BLOCKED_NON_STRATEGY_D)
    assert is_strategy_d_allowed("strategy_b") == (False, BLOCKED_NON_STRATEGY_D)
    assert is_strategy_d_allowed("strategy_c") == (False, BLOCKED_NON_STRATEGY_D)
    assert is_strategy_d_allowed("POSITION_CHECKER") == (False, BLOCKED_NON_STRATEGY_D)
    assert is_strategy_d_allowed("strategy_d", source="SCANNER") == (False, BLOCKED_NON_STRATEGY_D)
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
    assert captured[-1]["single_tp"] is False
    assert captured[-1]["tp2"] == pytest.approx(100.9)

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
        {"strategy_id": "strategy_a"},
        {"strategy_id": "strategy_b"},
        {"strategy_id": "strategy_c"},
        {"source": "SCANNER"},
        {"source": "SCANNER", "strategy_id": "strategy_d"},
        {"strategy": "SCANNER-PANEL", "source": "MANUAL"},
        {"symbol": "SOLUSDT", "side": "buy"},
    ):
        ok, err = mod.check_strategy_d_exclusive(bad)
        assert ok is False
        assert err == mod.BLOCKED_NON_STRATEGY_D
