"""End-to-end policy/RAG enforcement, guardian hold, and standby recovery tests."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from qdrant_client import QdrantClient

from config.settings import Settings
from graph.guardian_graph import (
    GuardianGraphRunner,
    ACTION_HOLD,
    ACTION_RATCHET_PROFIT,
    ACTION_TIGHTEN_BREAKEVEN,
    ACTION_TIGHTEN_LOSS_SL,
)
from graph.nodes import execute_trade_node
from graph.self_improvement_graph import evaluate_standby_recovery
from models.state import AIGatekeeperDecision, BreakoutSignal, MarketData, create_initial_state
from services.qdrant_rag_memory import QdrantRAGMemory, _HashedEmbedder
from services.strategy_policy import save_policy


def _rag() -> QdrantRAGMemory:
    return QdrantRAGMemory(client=QdrantClient(":memory:"), embedder=_HashedEmbedder(), dim=384)


def _losing_trade(i: int, side: str = "LONG", symbol: str = "XRPUSDT"):
    return {
        "broker": "binance", "mode": "live", "symbol": symbol, "side": side,
        "entry_price": 100.0, "exit_price": 98.0 if side == "LONG" else 102.0,
        "entry_order_id": f"e{i}", "exit_order_id": f"x{i}",
        "net_realized_pnl": -0.30, "roi_pct": -4.0, "exit_reason": "SL",
        "change_1h_pct": 0.0, "atr_pct": 2.0, "time_ms": 1_796_330_000_000 + i,
        "market_regime_15m": "normal_long" if side == "LONG" else "normal_short",
    }


def test_rag_historical_veto_flags_low_win_rate_and_returns_loss_ids():
    rag = _rag()
    for i in range(5):
        rag.upsert_trade(_losing_trade(i))
    # Hashed test embeddings can score slightly below 0; force the similarity
    # gate open so this test exercises the low-win-rate veto itself.
    result = rag.retrieve_similar_experiences(
        {"symbol": "XRPUSDT", "side": "LONG", "atr_pct": 2.0, "change_1h_pct": 0.0},
        min_similarity=-1.0,
    )
    assert result["rag_risk_veto"] is True
    assert result["historical_win_rate_similar"] == 0.0
    assert result["avg_pnl_similar"] < -0.15
    assert result["matching_historical_loss_ids"]


def _market(**overrides):
    data = dict(
        symbol="XRP/USDT:USDT", timeframe="5m", ohlcv=[], current_price=100.0,
        atr=2.0, atr_pct=2.0, volume_avg_20=1000.0, volume_current=2000.0,
        donchian_high=101.0, donchian_low=99.0, donchian_mid=100.0,
        ema_20=100.0, ema_50=99.0, rsi=60.0, adx=28.0,
        bias_5m_trend="bullish", bias_15m_trend="bullish", bias_1h_trend="bullish",
        bias_5m_bos="bullish", bias_15m_bos="bullish", bias_1h_bos="bullish",
        closed_candle_close_15m=100.0, ema_20_15m=99.0, ema_50_15m=97.0,
        vwap_15m=98.5, adx_15m=28.0, volume_ratio_15m=1.8, atr_pct_15m=2.0,
        change_1h_pct=0.0, change_4h_pct=0.0, rsi_15m=55.0, ema20_slope_15m=0.2,
        closed_candle_close_1h=101.0, ema_20_1h=99.5, ema_50_1h=97.5, vwap_1h=98.0,
        bias_15m_swing_high=105.0, bias_15m_swing_low=96.0,
        bias_1h_swing_high=106.0, bias_1h_swing_low=95.0,
    )
    data.update(overrides)
    return MarketData(**data)


def _signal(direction="long"):
    return BreakoutSignal(
        symbol="XRP/USDT:USDT", direction=direction, entry_price=100.0,
        breakout_price=100.0 if direction == "long" else 100.0,
        breakout_strength=0.5, volume_ratio=1.8, atr=2.0, atr_pct=2.0,
        stop_loss=97.0 if direction == "long" else 103.0,
        take_profit=102.0 if direction == "long" else 98.0,
        risk_reward=1.5, donchian_high=101.0, donchian_low=99.0, confirmed=True,
        setup_type="mtf_regime_momentum",
    )


class _Monitor:
    active_positions = {}
    def is_symbol_in_cooldown(self, *a, **k): return False
    def remaining_cooldown(self, *a, **k): return 0.0
    def is_symbol_active_on_other_broker(self, *a, **k): return False
    def is_symbol_in_standby(self, *a, **k): return False
    def standby_minutes(self, *a, **k): return 0
    def register_position(self, *a, **k): return None


@pytest.mark.asyncio
async def test_execute_gate_blocks_short_when_policy_allows_long_only():
    save_policy({"allowed_sides": ["LONG"], "single_tp_only": True})
    state = create_initial_state(symbols=["XRP/USDT:USDT"], exchange="binance")
    state["market_data"]["XRP/USDT:USDT"] = _market(bias_15m_trend="bearish", bias_1h_trend="bearish")
    state["breakout_signals"]["XRP/USDT:USDT"] = _signal("short")
    state["ai_decisions"]["XRP/USDT:USDT"] = AIGatekeeperDecision(
        symbol="XRP/USDT:USDT", action="approve", confidence=0.9, reasoning="ok"
    )
    with patch("graph.nodes.get_market_service", AsyncMock(return_value=SimpleNamespace(
        fetch_account_balance_usdt=AsyncMock(return_value=None),
        fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
    ))), patch("services.position_monitor_service.get_position_monitor", return_value=_Monitor()):
        result = await execute_trade_node(state)
    assert result["trade_decisions"]["XRP/USDT:USDT"].status == "rejected"
    assert "policy_side_blocked" in result["trade_decisions"]["XRP/USDT:USDT"].error


@pytest.mark.asyncio
async def test_execute_gate_blocks_rag_historical_veto(monkeypatch):
    monkeypatch.setenv("QDRANT_RAG_ENABLED", "true")
    rag = _rag()
    # Deterministic hashed embeddings can sit below 0.85; the veto requires
    # BOTH high similarity and negative expectancy, so open the similarity gate
    # to assert the negative-expectancy half of the rule.
    rag.veto_min_similarity = -1.0
    for i in range(5):
        rag.upsert_trade(_losing_trade(i, side="LONG"))
    monkeypatch.setattr("services.qdrant_rag_memory._memory", rag, raising=False)
    state = create_initial_state(symbols=["XRP/USDT:USDT"], exchange="binance")
    state["market_data"]["XRP/USDT:USDT"] = _market()
    state["breakout_signals"]["XRP/USDT:USDT"] = _signal("long")
    state["ai_decisions"]["XRP/USDT:USDT"] = AIGatekeeperDecision(
        symbol="XRP/USDT:USDT", action="approve", confidence=0.9, reasoning="ok"
    )
    webhook = SimpleNamespace(send_signal=AsyncMock(return_value={"success": True}))
    with patch("graph.nodes.get_webhook_service", AsyncMock(return_value=webhook)), patch(
        "services.position_monitor_service.get_position_monitor", return_value=_Monitor()
    ), patch("graph.nodes.get_market_service", AsyncMock(return_value=SimpleNamespace(
        fetch_account_balance_usdt=AsyncMock(return_value=None),
        fetch_used_initial_margin_usdt=AsyncMock(return_value=0.0),
    ))):
        result = await execute_trade_node(state)
    decision = result["trade_decisions"]["XRP/USDT:USDT"]
    assert decision.status == "rejected"
    assert "RAG_HISTORICAL_VETO" in decision.error
    webhook.send_signal.assert_not_awaited()


def test_standby_recovers_to_trend_mode_on_aligned_regime_and_52pct_rag():
    policy = {"strategy_mode": "CAPITAL_PROTECTION_STANDBY", "allowed_sides": ["LONG"]}
    report = {
        "open_positions": [{
            "side": "LONG", "close_15m": 101.0, "ema_20_15m": 99.0,
            "ema_50_15m": 97.0, "vwap_15m": 98.0, "adx_15m": 26.0,
            "change_1h_pct": 0.5,
        }],
        "demo_graduation_stats": {
            "LONG": {"count": 6, "wins": 4, "losses": 2, "win_rate": 0.6667, "net_pnl": 1.25},
        },
        "rag_recovery": {"LONG": {"historical_win_rate_similar": 0.6667}},
    }
    recovery = evaluate_standby_recovery(report, policy)
    assert recovery["recovered"] is True
    assert recovery["strategy_mode"] == "TREND_PULLBACK_15M"
    assert recovery["allowed_sides"] == ["LONG"]


class _FakeGuardianGateway:
    def __init__(self, c5, c15):
        self.c5, self.c15 = c5, c15
        self.actions = []
    async def fetch_ohlcv(self, symbol, timeframe, limit):
        return self.c5 if timeframe == "5m" else self.c15 if timeframe == "15m" else []
    async def apply_action(self, position, action, *, sl_roi_pct, reason):
        self.actions.append(action)
        return {"ok": True, "new_sl": position.mark_price}
    async def send_telegram(self, html): pass
    async def publish_state(self, state): pass
    async def close(self): pass


def _candles(closes):
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i else c
        rows.append([1_700_000_000_000 + i * 300_000, o, max(o, c) * 1.001, min(o, c) * 0.999, c, 1.0])
    return rows


def _flip_gateway():
    c5 = _candles([1.0 + i * 0.0002 for i in range(100)])
    c15 = _candles([0.95 + i * 0.0015 for i in range(80)])
    return _FakeGuardianGateway(c5, c15)


def _run_guardian(mark, age, tp_count=2):
    gw = _flip_gateway()
    pos = {"broker": "binance", "symbol": "XRPUSDT", "side": "SHORT", "qty": 10,
           "entry_price": 1.0, "mark_price": mark, "leverage": 5.0,
           "current_sl": 1.06, "tp_count": tp_count, "tick_size": 0.0001}
    async def _run():
        runner = GuardianGraphRunner(gateway=gw, ai_enabled=False, use_memory=True, state_path=None)
        try:
            return await runner.ainvoke({"position": pos, "position_age_seconds": age,
                "regime_flip_min_hold_seconds": 30, "regime_flip_min_loss_roi": -5.0})
        finally:
            await runner.close()
    return asyncio.run(_run()), gw


def test_guardian_blocks_early_breakeven_and_small_flip_exit():
    # 45s old, -1% ROI on a confirmed flip: under the 60s cap, held (not closed).
    result, gw = _run_guardian(mark=1.002, age=45)
    assert result["action"] == ACTION_HOLD
    assert not gw.actions


def test_guardian_tightens_loss_sl_on_confirmed_flip():
    # -6% ROI on a confirmed flip inside the 60s window: tighten the SL.
    result, gw = _run_guardian(mark=1.012, age=45)
    assert result["executed"] is True
    assert result["action"] == ACTION_TIGHTEN_LOSS_SL
    assert result["target_sl_roi"] == pytest.approx(0.065)
    assert gw.actions == ["TIGHTEN_SL"]


def test_guardian_flip_in_profit_snaps_sl_to_1_5pct():
    # +9% ROI SHORT + flip inside the 60s window: snap the SL to breakeven.
    result, gw = _run_guardian(mark=0.982, age=45)
    assert result["action"] == ACTION_TIGHTEN_BREAKEVEN
    assert result["target_sl_roi"] == pytest.approx(0.015)
    assert gw.actions == ["TIGHTEN_SL"]
