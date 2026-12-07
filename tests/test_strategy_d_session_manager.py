"""Tests for StrategyDSessionManager 5-state lifecycle, tiny_profit, backstop & guardian isolation."""
from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

import pytest

ENGINE_ROOT = Path("/root/breakout_langgraph_engine")
RECEIVER_ROOT = Path("/root/tv-webhook-receiver")


class _FakeExitExecutor:
    def __init__(self) -> None:
        self.maker_calls: list[dict[str, Any]] = []
        self.cancel_calls: list[dict[str, Any]] = []
        self.market_calls: list[dict[str, Any]] = []
        self.partial_calls: list[dict[str, Any]] = []
        self.order_statuses: dict[str, dict[str, Any]] = {}
        self._maker_seq = 0

    async def place_maker_exit(self, session, *, limit_price: float, reason: str) -> dict[str, Any]:
        self._maker_seq += 1
        oid = f"maker-{self._maker_seq}"
        self.maker_calls.append(
            {"session_id": session.session_id, "limit_price": limit_price, "reason": reason, "order_id": oid}
        )
        return {"ok": True, "order_id": oid}

    async def get_order_status(self, session, order_id: str) -> dict[str, Any]:
        return dict(self.order_statuses.get(order_id) or {"ok": True, "order_status": "OPEN", "filled": False})

    async def cancel_orders(self, session, order_ids: list[str]) -> dict[str, Any]:
        self.cancel_calls.append({"session_id": session.session_id, "order_ids": list(order_ids)})
        return {"ok": True, "cancelled": len(order_ids)}

    async def close_market(self, session, *, reason: str) -> dict[str, Any]:
        self.market_calls.append(
            {
                "session_id": session.session_id,
                "reason": reason,
                "backstop_order_id": session.exchange_backstop_order_id,
                "maker_order_id": session.maker_exit_order_id,
            }
        )
        return {"ok": True, "verified_flat": True, "reason": reason}

    async def close_partial(self, session, *, fraction: float, reason: str) -> dict[str, Any]:
        qty = float(session.qty) * float(fraction)
        self.partial_calls.append(
            {
                "session_id": session.session_id,
                "fraction": fraction,
                "reason": reason,
                "closed_qty": qty,
                "price": float(session.current_price),
            }
        )
        return {
            "ok": True,
            "closed_qty": qty,
            "remaining_qty": max(0.0, float(session.qty) - qty),
            "avg_price": float(session.current_price),
            "reason": reason,
        }


class _FakeMarketService:
    def __init__(self, price_fn) -> None:
        self._price_fn = price_fn

    async def fetch_top_of_book(self, symbol: str, exchange_id: str | None = None) -> dict[str, Any]:
        px = float(self._price_fn())
        return {"mid": px, "bid": px, "ask": px, "spread_pct": 0.0002}


def test_session_status_enum_has_exact_five_states():
    from services.strategy_d_session_manager import SessionStatus

    assert [s.value for s in SessionStatus] == [
        "ARMED_OPEN",
        "TRAILING_PROFIT",
        "SCRATCH_MAKER",
        "CLOSING_MARKET",
        "CLOSED",
    ]


@pytest.mark.asyncio
async def test_extend_lane_tp1_partial_then_trailing_then_peak_drawdown_close(tmp_path, caplog):
    from services.strategy_d_session_manager import (
        SessionStatus,
        StrategyDSessionManager,
    )
    from services.tiny_profit import TinyProfitConfig, protective_stop_price

    journal_csv = tmp_path / "tiny_profit_journal.csv"
    cfg = TinyProfitConfig(journal_path=journal_csv)
    entry = 457.91
    bs = protective_stop_price(entry, "LONG", cfg)
    dist_pct = (entry - bs) / entry * 100.0
    assert dist_pct == pytest.approx(0.51, abs=0.02)

    mgr = StrategyDSessionManager(db_path=tmp_path / "sessions.sqlite", config=cfg)
    t0 = 1_700_000_000.0
    pend = mgr.begin_pending_entry(
        broker="bybit",
        symbol="BNBUSDT",
        side="LONG",
        entry_price=entry,
        margin_usdt=2.5,
        leverage=5,
        backstop_price=bs,
        temp_id="tmp-1",
        lane="extend",
        atr_frac=0.0,
        now=t0,
    )
    sess = mgr.activate_session(
        pending_session_id=pend["session_id"],
        entry_order_id="ord-bnb-1",
        entry_price=entry,
        qty=0.0273,
        margin_usdt=2.5,
        notional_usdt=12.5,
        leverage=5,
        exchange_backstop_order_id="bs-bnb-1",
        backstop_price=bs,
        now=t0,
    )
    assert sess.status == SessionStatus.ARMED_OPEN
    assert sess.exit_lane == "extend"
    assert mgr.has_active_session("bybit", "BNB/USDT:USDT")

    ex = _FakeExitExecutor()

    # Flat tick: net -0.11% (inside the early-adverse grace) -> HOLD.
    ms = _FakeMarketService(lambda: entry)
    assert await mgr.tick_all(t0 + 10.0, market_service=ms, exit_executor=ex) == []
    assert sess.status == SessionStatus.ARMED_OPEN

    # +0.20% gross is still below the adaptive TP1 (fees + floor) -> HOLD.
    ms = _FakeMarketService(lambda: entry * 1.002)
    assert await mgr.tick_all(t0 + 20.0, market_service=ms, exit_executor=ex) == []
    assert sess.status == SessionStatus.ARMED_OPEN
    assert sess.tp1_done is False

    # +0.90% gross ~= +0.79% net clears the adaptive TP1 after 30s. Strong
    # momentum (price history) => close HALF, keep half running.
    with caplog.at_level(logging.INFO):
        ms = _FakeMarketService(lambda: entry * 1.009)
        acts = await mgr.tick_all(t0 + 31.0, market_service=ms, exit_executor=ex)
    assert len(acts) == 1
    assert acts[0]["action"] == "PARTIAL_CLOSE"
    assert acts[0]["reason"] == "TP1_PARTIAL_EXTEND"
    assert sess.tp1_done is True
    assert sess.qty == pytest.approx(0.01365, rel=1e-6)
    assert sess.realized_net_usdt > 0.02
    assert ex.partial_calls and ex.partial_calls[0]["fraction"] == pytest.approx(0.5)

    # Larger extension: peak >= protect arm and TP1 done -> TRAILING_PROFIT.
    with caplog.at_level(logging.INFO):
        ms = _FakeMarketService(lambda: entry * 1.012)
        acts = await mgr.tick_all(t0 + 32.0, market_service=ms, exit_executor=ex)
    assert len(acts) == 1 and acts[0]["status"] == "TRAILING_PROFIT"
    assert sess.status == SessionStatus.TRAILING_PROFIT
    assert sess.trail_floor_pct > 0

    # Give back ~0.25% of net from the peak -> PEAK_DRAWDOWN market close.
    with caplog.at_level(logging.INFO):
        ms = _FakeMarketService(lambda: entry * 1.008)
        acts = await mgr.tick_all(t0 + 40.0, market_service=ms, exit_executor=ex)
    assert len(acts) == 1 and acts[0]["action"] == "CLOSE_MARKET"
    assert acts[0]["reason"] == "PEAK_DRAWDOWN"
    assert sess.status == SessionStatus.CLOSED
    assert not mgr.has_active_session("bybit", "BNBUSDT")
    assert journal_csv.exists() and "PEAK_DRAWDOWN" in journal_csv.read_text(encoding="utf-8")
    assert mgr.engine.health_gate["healthy"] is True and mgr.engine.health_gate["total_trades"] == 1
    assert any("SESSION_TRANSITION" in rec.message and "TRAILING_PROFIT -> CLOSING_MARKET" in rec.message for rec in caplog.records)
    assert any("SESSION_TRANSITION" in rec.message and "CLOSING_MARKET -> CLOSED" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_grab_lane_positive_scalp_and_adverse_5s_cut(tmp_path):
    from services.strategy_d_session_manager import (
        SessionStatus,
        StrategyDSessionManager,
    )
    from services.tiny_profit import TinyProfitConfig

    cfg = TinyProfitConfig(journal_path=tmp_path / "grab_journal.csv")
    t0 = 1_700_000_000.0

    # 1. grab lane: any net profit of >= $0.01 / >= 0.01% closes immediately.
    mgr1 = StrategyDSessionManager(db_path=tmp_path / "g1.sqlite", config=cfg)
    s1 = mgr1.activate_session(
        broker="binance",
        symbol="G1USDT",
        side="LONG",
        entry_order_id="g1",
        entry_price=100.0,
        qty=0.125,
        margin_usdt=2.5,
        notional_usdt=12.5,
        exchange_backstop_order_id="g1-bs",
        lane="grab",
        now=t0,
    )
    ex1 = _FakeExitExecutor()
    acts = await mgr1.tick_all(
        t0 + 1.0, market_service=_FakeMarketService(lambda: 100.2), exit_executor=ex1
    )
    assert len(acts) == 1 and acts[0]["reason"] == "POSITIVE_SCALP_GRAB"
    assert s1.status == SessionStatus.CLOSED

    # 2. grab lane: still negative at 5s -> adverse cut (before the 30s grace).
    mgr2 = StrategyDSessionManager(db_path=tmp_path / "g2.sqlite", config=cfg)
    s2 = mgr2.activate_session(
        broker="bybit",
        symbol="G2USDT",
        side="LONG",
        entry_order_id="g2",
        entry_price=100.0,
        qty=0.125,
        margin_usdt=2.5,
        notional_usdt=12.5,
        exchange_backstop_order_id="g2-bs",
        lane="grab",
        now=t0,
    )
    ex2 = _FakeExitExecutor()
    ms2 = _FakeMarketService(lambda: 100.0)
    assert await mgr2.tick_all(t0 + 3.0, market_service=ms2, exit_executor=ex2) == []
    assert s2.status == SessionStatus.ARMED_OPEN
    acts = await mgr2.tick_all(t0 + 5.0, market_service=ms2, exit_executor=ex2)
    assert len(acts) == 1 and acts[0]["reason"] == "ADVERSE_5S_CUT"
    assert s2.status == SessionStatus.CLOSED


@pytest.mark.asyncio
async def test_stagnation_maker_then_filled_and_early_adverse_hard_stop_cap_300(tmp_path):
    from services.strategy_d_session_manager import (
        SessionStatus,
        StrategyDSessionManager,
    )
    from services.tiny_profit import TinyProfitConfig

    journal_csv = tmp_path / "journal2.csv"
    cfg = TinyProfitConfig(journal_path=journal_csv)
    ex = _FakeExitExecutor()
    t0 = 1_700_000_000.0

    # 1. extend lane, small positive drift but below TP1 -> 90s stagnation ->
    #    SCRATCH_MAKER -> maker FILLED -> CLOSED (STAGNATION_MAKER).
    mgr1 = StrategyDSessionManager(db_path=tmp_path / "s1.sqlite", config=cfg)
    s1 = mgr1.activate_session(
        broker="binance",
        symbol="SOLUSDT",
        side="LONG",
        entry_order_id="e1",
        entry_price=100.0,
        qty=0.125,
        margin_usdt=2.5,
        notional_usdt=12.5,
        exchange_backstop_order_id="bs1",
        lane="extend",
        now=t0,
    )
    ms1 = _FakeMarketService(lambda: 100.05)
    assert await mgr1.tick_all(t0 + 60.0, market_service=ms1, exit_executor=ex) == []
    acts = await mgr1.tick_all(t0 + 90.0, market_service=ms1, exit_executor=ex)
    assert len(acts) == 1 and acts[0]["status"] == "SCRATCH_MAKER"
    assert acts[0]["reason"] == "STAGNATION_90S"
    assert s1.status == SessionStatus.SCRATCH_MAKER
    assert s1.maker_since == pytest.approx(t0 + 90.0)
    assert s1.exit_reason == "STAGNATION_90S"

    ex.order_statuses[s1.maker_exit_order_id] = {
        "ok": True,
        "order_status": "FILLED",
        "filled": True,
        "avg_price": 100.05,
    }
    acts = await mgr1.tick_all(t0 + 95.0, market_service=ms1, exit_executor=ex)
    assert len(acts) == 1 and acts[0]["status"] == "CLOSED" and acts[0]["reason"] == "STAGNATION_MAKER"
    assert s1.status == SessionStatus.CLOSED
    assert ex.cancel_calls[-1]["order_ids"] == ["bs1"]

    # 2. ARMED_OPEN -> EARLY_ADVERSE_30S at net <= -0.08% after 30s.
    mgr2 = StrategyDSessionManager(db_path=tmp_path / "s2.sqlite", config=cfg)
    s2 = mgr2.activate_session(
        broker="bybit",
        symbol="LINKUSDT",
        side="LONG",
        entry_order_id="e2",
        entry_price=100.0,
        qty=0.125,
        margin_usdt=2.5,
        notional_usdt=12.5,
        exchange_backstop_order_id="bs2",
        lane="extend",
        now=t0,
    )
    ms2 = _FakeMarketService(lambda: 100.0)
    assert await mgr2.tick_all(t0 + 20.0, market_service=ms2, exit_executor=ex) == []
    acts = await mgr2.tick_all(t0 + 31.0, market_service=ms2, exit_executor=ex)
    assert len(acts) == 1 and acts[0]["reason"] == "EARLY_ADVERSE_30S"
    assert s2.status == SessionStatus.CLOSED

    # 3. HARD_STOP when net <= -$0.02 (adaptive floor: fees + slippage, never
    #    a fixed dollar target for every trade) + Symbol Cooldown / Breaker.
    mgr3 = StrategyDSessionManager(db_path=tmp_path / "s3.sqlite", config=cfg)
    s3 = mgr3.activate_session(
        broker="okx",
        symbol="ETHUSDT",
        side="SHORT",
        entry_order_id="e3",
        entry_price=2000.0,
        qty=0.00625,
        margin_usdt=2.5,
        notional_usdt=12.5,
        exchange_backstop_order_id="bs3",
        lane="extend",
        now=t0,
    )
    ms3 = _FakeMarketService(lambda: 2006.0)  # -0.30% short -> hard stop
    acts = await mgr3.tick_all(t0 + 15.0, market_service=ms3, exit_executor=ex)
    assert len(acts) == 1 and acts[0]["reason"] == "HARD_STOP"
    assert s3.status == SessionStatus.CLOSED
    assert mgr3.engine.symbol_cooldowns.get("ETHUSDT", 0.0) > t0 + 15.0
    assert mgr3.is_symbol_cooling_down("ETHUSDT", t0 + 20.0) is True
    assert mgr3.is_symbol_cooling_down("ETHUSDT", t0 + 1200.0) is False
    assert mgr3.engine.direction_breaker["SHORT"]["losses"] == 1

    # Cooldown survives a process restart (SQLite-backed).
    mgr3_reload = StrategyDSessionManager(db_path=tmp_path / "s3.sqlite", config=cfg)
    assert mgr3_reload.is_symbol_cooling_down("ETHUSDT", t0 + 20.0) is True

    # 4. Hard 300s duration cap is unconditional, even for a flat book.
    mgr4 = StrategyDSessionManager(db_path=tmp_path / "s4.sqlite", config=cfg)
    s4 = mgr4.activate_session(
        broker="bybit",
        symbol="XRPUSDT",
        side="LONG",
        entry_order_id="e4",
        entry_price=1.0,
        qty=12.5,
        margin_usdt=2.5,
        notional_usdt=12.5,
        exchange_backstop_order_id="bs4",
        lane="extend",
        now=t0,
    )
    ms4 = _FakeMarketService(lambda: 1.0)
    acts = await mgr4.tick_all(t0 + 301.0, market_service=ms4, exit_executor=ex)
    assert len(acts) == 1 and acts[0]["reason"] == "MAX_DURATION_300S"
    assert s4.status == SessionStatus.CLOSED


def test_strategy_d_brackets_always_include_native_sl_and_tp():
    from services.tiny_profit import (
        TinyProfitConfig,
        protective_stop_price,
        take_profit_price,
    )

    cfg = TinyProfitConfig()
    assert cfg.max_per_side == 1
    assert cfg.symbol_cooldown_sec == 900.0
    assert cfg.max_spread_pct == 0.0008
    assert cfg.min_rvol == 0.90
    assert cfg.min_body_ratio == 0.35

    entry = 100.0
    long_sl = protective_stop_price(entry, "LONG")
    long_tp = take_profit_price(entry, "LONG")
    short_sl = protective_stop_price(entry, "SHORT")
    short_tp = take_profit_price(entry, "SHORT")
    assert long_sl < entry < long_tp
    assert short_sl > entry > short_tp
    assert (entry - long_sl) / entry == pytest.approx(0.0051, abs=1e-6)
    assert (long_tp - entry) / entry == pytest.approx(0.0050, abs=1e-6)


@pytest.mark.asyncio
async def test_position_checker_heals_naked_strategy_d_position(tmp_path):
    from config.settings import Settings
    from services.position_checker import CheckerResult, PositionChecker

    class _FakeGateway:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def attach_strategy_d_protection(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(dict(kwargs))
            return {
                "ok": True,
                "sl_verified": True,
                "tp_verified": True,
                "new_sl": 99.49,
                "tp": 100.5,
            }

    gw = _FakeGateway()
    checker = PositionChecker(
        settings=Settings(),
        gateway=gw,
        state_path=tmp_path / "checker.json",
    )
    naked = {
        "broker": "bybit",
        "symbol": "NAORISUSDT",
        "side": "SHORT",
        "strategy_id": "strategy_d",
        "stop_loss": 0.0,
        "take_profit": 0.0,
        "tp_count": 0,
    }
    result = CheckerResult()
    await checker._ensure_strategy_d_exchange_brackets(
        [naked], gw, 1_700_000_000.0, result
    )
    assert len(gw.calls) == 1
    assert gw.calls[0]["symbol"] == "NAORISUSDT"
    assert gw.calls[0]["side"] == "SHORT"

    # Throttled inside 3s: no duplicate repair call.
    await checker._ensure_strategy_d_exchange_brackets(
        [naked], gw, 1_700_000_001.0, result
    )
    assert len(gw.calls) == 1

    # Fully protected positions are ignored even after the throttle expires.
    protected = dict(naked, stop_loss=0.0253, take_profit=0.0251, tp_count=1)
    await checker._ensure_strategy_d_exchange_brackets(
        [protected], gw, 1_700_000_010.0, result
    )
    assert len(gw.calls) == 1


def test_sqlite_reload_and_startup_reconciliation(tmp_path):
    from services.strategy_d_session_manager import (
        SessionStatus,
        StrategyDSessionManager,
    )

    db_file = tmp_path / "reconcile.sqlite"
    t0 = 1_700_000_000.0
    mgr1 = StrategyDSessionManager(db_path=db_file)
    s = mgr1.activate_session(
        broker="bybit",
        symbol="BNBUSDT",
        side="LONG",
        entry_order_id="live-99",
        entry_price=450.0,
        qty=0.02,
        margin_usdt=1.8,
        notional_usdt=9.0,
        exchange_backstop_order_id="bs-99",
        now=t0,
    )

    mgr2 = StrategyDSessionManager(db_path=db_file)
    assert s.session_id in mgr2.sessions

    summary = mgr2.reconcile_on_startup(
        [
            {"broker": "bybit", "symbol": "BNBUSDT", "side": "LONG", "qty": 0.02, "entry_price": 450.0, "mark_price": 450.5, "strategy": "STRATEGY_D"},
            {"broker": "binance", "symbol": "SOLUSDT", "side": "SHORT", "qty": 0.12, "entry_price": 100.0, "mark_price": 99.9, "strategy_id": "strategy_d", "opened_at": t0 + 5},
        ],
        now=t0 + 20.0,
    )
    assert summary["closed"] == 0 and summary["adopted"] == 1
    assert mgr2.get_active_session("binance", "SOLUSDT").status == SessionStatus.ARMED_OPEN


@pytest.mark.asyncio
async def test_legacy_live_guardian_and_receiver_validation_isolation(monkeypatch, tmp_path):
    from services.live_position_guardian import LivePositionGuardian

    class _FakeGateway:
        def __init__(self) -> None:
            self.actions: list[tuple[str, str, str]] = []

        async def list_live_positions(self):
            return [
                {
                    "broker": "bybit",
                    "symbol": "BNBUSDT",
                    "side": "LONG",
                    "qty": 0.02,
                    "entry_price": 457.91,
                    "mark_price": 457.69,
                    "leverage": 5.0,
                    "opened_at": 1000.0,
                    "strategy": "STRATEGY_D",
                    "strategy_id": "strategy_d",
                }
            ]

        async def apply_action(self, pos, action, sl_roi_pct=None, reason=""):
            self.actions.append((pos.symbol, action, reason))
            return {"ok": True}

    gw = _FakeGateway()
    # Inside 10s..60s (held=25s) guardian holds; >= 60s (held=200s) it closes unconditionally.
    guardian_hold = LivePositionGuardian(gateway=gw, state_path=tmp_path / "guardian_hold.json", clock=lambda: 1025.0)
    res_hold = await guardian_hold.tick()
    assert gw.actions == [] and res_hold["actions"] == []

    guardian = LivePositionGuardian(gateway=gw, state_path=tmp_path / "guardian.json", clock=lambda: 1200.0)
    res = await guardian.tick()
    assert gw.actions == [("BNBUSDT", "EXIT_ON_BOUNCE", "POST_1M_UNCONDITIONAL_EXIT")]
    assert len(res["actions"]) == 1 and guardian._states == {}

    monkeypatch.setenv("TRADING_HOURS_GUARD_ENABLED", "false")
    monkeypatch.setenv("FUNDING_GUARD_ENABLED", "false")
    monkeypatch.setenv("AUTO_ROI_TPSL", "true")
    monkeypatch.setenv("STRICT_ROI_SLTP_GUARD", "true")
    sys.path.insert(0, str(RECEIVER_ROOT))
    try:
        from core.config import reload_settings
        from core.position_monitor import _is_strategy_d_owned
        from exchanges.bybit import Handler as BybitHandler
        from services.tiny_profit import protective_stop_price

        reload_settings()
        entry = 457.91
        wide_sl = protective_stop_price(entry, "LONG")
        sl_roi = round((entry - wide_sl) / entry * 5.0 * 100.0, 4)

        class _TestBybitHandler(BybitHandler):
            @classmethod
            def _fetch_mark_price(cls, symbol: str, *, market_type: str = "futures") -> float:
                return entry

            @classmethod
            def _fetch_balance_usdt(cls, symbol: str | None = None, *, basis: str = "available") -> float:
                return 100.0

        order = _TestBybitHandler.validate_payload(
            {
                "symbol": "BNBUSDT",
                "side": "LONG",
                "entry": entry,
                "stop_loss": wide_sl,
                "tp1": 0.0,
                "tp2": 0.0,
                "sl_roi_pct": sl_roi,
                "leverage": 5,
                "margin_mode": "isolated",
                "margin_usdt": 2.5,
                "max_margin_usdt": 2.5,
                "strategy": "STRATEGY_D",
                "strategy_id": "strategy_d",
                "origin": "lg",
                "backstop_only": True,
                "market_cap_usd": 80_000_000_000.0,
                "qty": 0.02,
            }
        )
        # Strategy D is never naked: wide SL + a native +0.50% TP are mandatory.
        assert order["backstop_only"] is False
        assert order["tp1"] > entry and order["tp2"] == 0.0
        assert order["sl"] < entry
        assert _is_strategy_d_owned("bybit", "live", {"symbol": "BNBUSDT", "side": "LONG", "strategy": "STRATEGY_D"}) is True
    finally:
        if str(RECEIVER_ROOT) in sys.path:
            sys.path.remove(str(RECEIVER_ROOT))


@pytest.mark.asyncio
async def test_strategy_d_session_monitor_node_uses_receiver_gateway(monkeypatch, tmp_path):
    import graph.nodes as nodes_mod
    import services.live_position_guardian as guardian_mod
    import services.market_service as market_mod
    import services.strategy_d_session_manager as mgr_mod
    from models.state import create_initial_state
    from services.strategy_d_session_manager import StrategyDSessionManager

    monkeypatch.setenv("ADAPTIVE_POSITION_CHECKER_ENABLED", "true")
    monkeypatch.setenv("STRATEGY_D_SESSIONS_DB", str(tmp_path / "node_sessions.sqlite"))
    monkeypatch.setenv("TINY_PROFIT_JOURNAL_CSV", str(tmp_path / "node_journal.csv"))
    mgr = StrategyDSessionManager(db_path=tmp_path / "node_sessions.sqlite")
    mgr.activate_session(
        broker="binance",
        symbol="UNIUSDT",
        side="SHORT",
        entry_order_id="e-node-1",
        entry_price=4.0,
        qty=6.0,
        margin_usdt=2.5,
        notional_usdt=24.0,
        exchange_backstop_order_id="bs-node-1",
        now=1_700_000_000.0,
    )

    closed_called = []

    class _FakeReceiverGateway:
        def __init__(self, settings=None) -> None:
            self.settings = settings

        async def list_live_positions(self):
            return [
                {
                    "broker": "binance",
                    "symbol": "UNIUSDT",
                    "side": "SHORT",
                    "qty": 6.0,
                    "entry_price": 4.0,
                    "mark_price": 3.99,
                    "strategy_id": "strategy_d",
                }
            ]

        async def close(self) -> None:
            closed_called.append(True)

    async def _fake_get_market_service():
        return _FakeMarketService(lambda: 3.99)

    monkeypatch.setattr(guardian_mod, "ReceiverGateway", _FakeReceiverGateway)
    monkeypatch.setattr(market_mod, "get_market_service", _fake_get_market_service)
    monkeypatch.setattr(mgr_mod, "get_strategy_d_session_manager", lambda: mgr)

    out = await nodes_mod.strategy_d_session_monitor_node(create_initial_state([]))
    assert closed_called == [True]
    assert len(out["strategy_d_active_sessions"]) == 1
    assert out["strategy_d_active_sessions"][0]["symbol"] == "UNIUSDT"
    assert out["strategy_d_active_sessions"][0]["current_price"] == pytest.approx(3.99)


@pytest.mark.asyncio
async def test_strategy_d_position_session_node_ticks_only_its_session(monkeypatch, tmp_path):
    import graph.nodes as nodes_mod
    import services.live_position_guardian as guardian_mod
    import services.market_service as market_mod
    import services.strategy_d_session_manager as mgr_mod
    from models.state import create_initial_state
    from services.strategy_d_session_manager import SessionStatus, StrategyDSessionManager

    monkeypatch.setenv("TINY_PROFIT_JOURNAL_CSV", str(tmp_path / "pos_journal.csv"))
    mgr = StrategyDSessionManager(db_path=tmp_path / "pos_sessions.sqlite")
    # Use wall-clock open time: the node ticks with time.time().
    s1 = mgr.activate_session(
        broker="binance",
        symbol="UNIUSDT",
        side="SHORT",
        entry_order_id="e-pos-1",
        entry_price=4.0,
        qty=6.0,
        margin_usdt=2.5,
        notional_usdt=24.0,
        exchange_backstop_order_id="bs-pos-1",
        lane="grab",
    )
    s2 = mgr.activate_session(
        broker="bybit",
        symbol="ADAUSDT",
        side="LONG",
        entry_order_id="e-pos-2",
        entry_price=1.0,
        qty=12.5,
        margin_usdt=2.5,
        notional_usdt=12.5,
        exchange_backstop_order_id="bs-pos-2",
        lane="extend",
    )

    class _FakeReceiverGateway:
        def __init__(self, settings=None) -> None:
            self.settings = settings

        async def list_live_positions(self):
            return [
                {"broker": "binance", "symbol": "UNIUSDT", "side": "SHORT", "qty": 6.0, "entry_price": 4.0, "mark_price": 3.98},
                {"broker": "bybit", "symbol": "ADAUSDT", "side": "LONG", "qty": 12.5, "entry_price": 1.0, "mark_price": 1.0},
            ]

        async def close(self) -> None:
            return None

    async def _fake_get_market_service():
        return _FakeMarketService(lambda: 3.98)

    monkeypatch.setattr(guardian_mod, "ReceiverGateway", _FakeReceiverGateway)
    monkeypatch.setattr(market_mod, "get_market_service", _fake_get_market_service)
    monkeypatch.setattr(mgr_mod, "get_strategy_d_session_manager", lambda: mgr)
    monkeypatch.setattr(mgr_mod, "ReceiverStrategyDExitExecutor", _FakeExitExecutor)

    out = await nodes_mod.strategy_d_position_session_node(
        create_initial_state([]),
        session_id=s1.session_id,
        gateway=_FakeReceiverGateway(),
        advisor=None,
    )
    # grab lane short at -0.5% gross is positive -> closes only that session.
    assert any(
        a.get("session_id") == s1.session_id and a.get("reason") == "POSITIVE_SCALP_GRAB"
        for a in out["strategy_d_session_actions"]
    )
    assert s1.status == SessionStatus.CLOSED
    assert s2.status == SessionStatus.ARMED_OPEN
    assert {s["session_id"] for s in out["strategy_d_active_sessions"]} == {s2.session_id}



    from config.settings import Settings
    from services.position_monitor_service import PositionMonitorService

    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "false")
    monkeypatch.setenv("STRATEGY_D_SESSIONS_DB", str(tmp_path / "pms_sessions.sqlite"))

    class _FakePMSMarket:
        def __init__(self) -> None:
            self.protective_calls: list[dict[str, Any]] = []
            self.close_calls: list[dict[str, Any]] = []

        async def fetch_open_positions(self, failures=None):
            return [
                {
                    "broker": "binance",
                    "symbol": "MORPHOUSDT",
                    "side": "SHORT",
                    "qty": 10.1,
                    "entry_price": 1.25,
                    "mark_price": 1.24,
                    "stop_loss": 1.257,
                    "take_profit": 0.0,
                    "leverage": 5,
                    "unrealized_pnl": 0.50,
                    "strategy_id": "strategy_d",
                }
            ]

        async def place_protective_orders(self, **kwargs):
            self.protective_calls.append(kwargs)
            return {"sl_order_id": "sl-x", "tp_order_ids": ["tp-x"]}

        async def close_position_reduce_only(self, **kwargs):
            self.close_calls.append(kwargs)
            return {"ok": True}

    from services.profit_floor_store import ProfitFloorStore
    from services.symbol_standby_store import SymbolStandbyStore

    settings = Settings(protect_missing_tp_sl=True, profit_floor_usdt=0.80)
    svc = PositionMonitorService(
        settings=settings,
        store=ProfitFloorStore(tmp_path / "pf.sqlite"),
        standby_store=SymbolStandbyStore(tmp_path / "sb.sqlite"),
    )
    ms = _FakePMSMarket()
    sync_res = await svc.sync_live_positions(ms, protect_missing_orders=True)
    assert sync_res["live"] == 1
    assert sync_res["protected"] == 0
    assert ms.protective_calls == []

    # Simulate previously armed floor snapshot; monitor_profit_floor must still ignore strategy_d
    svc.get_store().upsert("binance", "MORPHOUSDT", "short", 1.25, 1.50, True)
    events = await svc.monitor_profit_floor(ms)
    assert events == []
    assert ms.close_calls == []

