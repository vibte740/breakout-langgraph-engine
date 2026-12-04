"""Deterministic-first / emergency-only LLM architecture tests."""
from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import patch

import pytest

from config.settings import Settings
from graph import nodes
from graph.guardian_graph import (
    ACTION_ATTACH_MISSING_SL,
    ACTION_WIDEN_SL,
    GuardianGraphRunner,
    MAX_DYNAMIC_SL_ROI,
    _llm_emergency_allowed,
    deterministic_ai_fallback,
)
from graph.nodes import ai_gatekeeper_node
from graph.self_improvement_graph import (
    SelfImprovementGraphRunner,
    _llm_diagnosis_due,
    _mark_llm_diagnosis,
)
from models.state import BreakoutSignal, MarketData, create_initial_state
from services.llm_service import (
    GuardedChatModel,
    LLMBudgetExceeded,
    llm_budget_snapshot,
    reset_llm_usage,
    resolve_deepseek_model,
)

SYM = "BTC/USDT:USDT"


def _market_data() -> MarketData:
    return MarketData(
        symbol=SYM,
        timeframe="5m",
        ohlcv=[],
        current_price=60_100.0,
        atr=200.0,
        atr_pct=0.33,
        volume_avg_20=1000.0,
        volume_current=2400.0,
        donchian_high=60_000.0,
        donchian_low=59_000.0,
        donchian_mid=59_500.0,
        ema_20=59_800.0,
        ema_50=59_400.0,
        rsi=61.0,
        adx=28.0,
        bias_5m_trend="bullish",
        bias_15m_trend="bullish",
        bias_5m_bos="bullish",
        bias_15m_bos="bullish",
        bias_5m_swing_high=60_000.0,
        bias_5m_swing_low=59_000.0,
        bias_15m_swing_high=62_000.0,
        bias_15m_swing_low=58_000.0,
    )


def _signal() -> BreakoutSignal:
    return BreakoutSignal(
        symbol=SYM,
        direction="long",
        entry_price=60_100.0,
        breakout_price=60_000.0,
        atr=200.0,
        atr_pct=0.33,
        volume_ratio=2.4,
        breakout_strength=0.5,
        stop_loss=59_800.0,
        take_profit=60_700.0,
        risk_reward=2.0,
        donchian_high=60_000.0,
        donchian_low=59_000.0,
        confirmed=True,
        breakout_candle_close=60_100.0,
        breakout_candle_close_ts=int(time.time() * 1000),
    )


def _entry_state(*, mode: str, origin: str, active_positions: int) -> dict:
    state = create_initial_state(symbols=[SYM])
    state["market_data"][SYM] = _market_data()
    state["breakout_signals"][SYM] = _signal()
    state["mode"] = mode
    state["origin"] = origin
    state["active_positions"] = active_positions
    return state


@pytest.mark.asyncio
async def test_demo_and_live_entries_never_construct_deepseek():
    demo = _entry_state(mode="DEMO", origin="lg_demo_trainer", active_positions=0)
    live = _entry_state(mode="LIVE", origin="lg", active_positions=1)

    with patch("graph.nodes.build_chat_model") as fake_build:
        demo_result = await ai_gatekeeper_node(demo)
        live_result = await ai_gatekeeper_node(live)

    fake_build.assert_not_called()
    assert demo_result["ai_decisions"][SYM].action == "approve"
    assert live_result["ai_decisions"][SYM].action == "approve"
    assert live_result["ai_decisions"][SYM].risk_factors == [
        "deterministic_entry_no_llm"
    ]


def _candles(closes: list[float]) -> list[list[float]]:
    rows: list[list[float]] = []
    for idx, close in enumerate(closes):
        open_ = closes[idx - 1] if idx else close
        rows.append(
            [
                1_700_000_000_000 + idx * 300_000,
                open_,
                max(open_, close) * 1.0008,
                min(open_, close) * 0.9992,
                close,
                1.0,
            ]
        )
    return rows


class _FakeGuardianGateway:
    def __init__(self):
        self.actions: list[dict] = []
        self.telegram: list[str] = []

    async def fetch_ohlcv(self, symbol, timeframe, limit):
        return _candles([1.0 + (0.001 if i % 2 else 0.0) for i in range(80)])

    async def apply_action(self, position, action, *, sl_roi_pct, reason):
        self.actions.append(
            {"action": action, "sl_roi_pct": sl_roi_pct, "reason": reason}
        )
        return {"ok": True, "action": action, "new_sl": position.current_sl}

    async def send_telegram(self, html):
        self.telegram.append(html)

    async def flip_position(self, **kwargs):
        return {"ok": True}

    async def close(self):
        pass


def test_routine_guardian_attach_executes_without_llm():
    gateway = _FakeGuardianGateway()
    position = {
        "broker": "binance",
        "symbol": "XRPUSDT",
        "side": "LONG",
        "qty": 10.0,
        "entry_price": 1.0,
        "mark_price": 1.0,
        "leverage": 5.0,
        "current_sl": 0.0,
        "tp_count": 0,
    }

    async def _run():
        with patch("graph.guardian_graph.build_chat_model") as fake_build:
            runner = GuardianGraphRunner(
                gateway=gateway,
                settings=Settings(_env_file=None, deepseek_api_key="test-key"),
                ai_enabled=True,
                use_memory=True,
            )
            try:
                result = await runner.ainvoke({"position": position})
            finally:
                await runner.close()
        fake_build.assert_not_called()
        return result

    result = asyncio.run(_run())
    assert result["action"] == ACTION_ATTACH_MISSING_SL
    assert result["ai_used"] is False
    assert gateway.actions[0]["action"] == "PROTECT"


def test_routine_guardian_ratchet_executes_without_llm():
    gateway = _FakeGuardianGateway()
    position = {
        "broker": "binance",
        "symbol": "XRPUSDT",
        "side": "SHORT",
        "qty": 10.0,
        "entry_price": 1.0,
        "mark_price": 0.98,  # +10% ROI on 5x
        "leverage": 5.0,
        "current_sl": 1.016,
        "tp_count": 1,
    }

    async def _run():
        with patch("graph.guardian_graph.build_chat_model") as fake_build:
            runner = GuardianGraphRunner(
                gateway=gateway,
                settings=Settings(_env_file=None, deepseek_api_key="test-key"),
                ai_enabled=True,
                use_memory=True,
            )
            try:
                result = await runner.ainvoke({"position": position})
            finally:
                await runner.close()
        fake_build.assert_not_called()
        return result

    result = asyncio.run(_run())
    assert result["action"] == "RATCHET_PROFIT_SL"
    assert result["ai_used"] is False
    assert gateway.actions[0]["action"] == "TIGHTEN_SL"


def test_emergency_llm_requires_live_danger_and_ambiguous_structure():
    ambiguous = {
        "mode": "live",
        "ai_allowed": True,
        "unrealized_roi": -7.0,
        "timeframes": {
            "15m": {"close": 1.0, "ema20": 1.01, "ema50": 0.99, "vwap": 1.0, "adx": 10.0}
        },
        "bos": {"15m": "none", "5m": "none"},
        "structure": {"15m": {"bias": "neutral"}},
        "hunt_detected": True,
        "regime_flipped": False,
    }
    assert _llm_emergency_allowed(ambiguous) is True
    assert _llm_emergency_allowed({**ambiguous, "ai_allowed": False}) is False
    # Sudden pump/dump evidence escalates even before ROI reaches -5.5%.
    assert _llm_emergency_allowed({**ambiguous, "unrealized_roi": -2.0}) is True
    assert _llm_emergency_allowed({**ambiguous, "mode": "demo"}) is False
    # Clean aligned structure is deterministic even at <= -6% ROI.
    clean = {
        **ambiguous,
        "timeframes": {
            "15m": {"close": 1.05, "ema20": 1.0, "ema50": 0.95, "vwap": 1.0, "adx": 30.0}
        },
        "bos": {"15m": "bullish", "5m": "bullish"},
        "structure": {"15m": {"bias": "bullish"}},
        "hunt_detected": False,
    }
    assert _llm_emergency_allowed(clean) is False
    # Routine fallback still holds the deterministic protected stop.
    assert (
        deterministic_ai_fallback({"unrealized_roi": -2.0, "hunt_detected": False})[
            "action"
        ]
        == "HOLD_SL"
    )
    assert ACTION_WIDEN_SL == "WIDEN_SL_TO_10_ROI"


def test_daily_budget_blocks_http_before_call_and_cost_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_USAGE_DB_PATH", str(tmp_path / "llm_usage.sqlite"))
    monkeypatch.setenv("MAX_LLM_CALLS_PER_DAY", "2")
    monkeypatch.setenv("MAX_LLM_DAILY_COST_USD", "10")
    reset_llm_usage()

    class Inner:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            return "ok"

    inner = Inner()
    guarded = GuardedChatModel(inner, max_tokens=80)
    asyncio.run(guarded.ainvoke("one"))
    asyncio.run(guarded.ainvoke("two"))
    with pytest.raises(LLMBudgetExceeded):
        asyncio.run(guarded.ainvoke("three"))
    assert inner.calls == 2
    assert llm_budget_snapshot()["calls"] == 2

    # Dollar cap binds independently of the call count.
    monkeypatch.setenv("MAX_LLM_CALLS_PER_DAY", "100")
    monkeypatch.setenv("MAX_LLM_DAILY_COST_USD", "0.01")
    reset_llm_usage()
    inner2 = Inner()
    guarded2 = GuardedChatModel(inner2, max_tokens=80)
    asyncio.run(guarded2.ainvoke("one"))
    with pytest.raises(LLMBudgetExceeded):
        asyncio.run(guarded2.ainvoke("two"))
    assert inner2.calls == 1
    assert resolve_deepseek_model("https://api.deepseek.com", "anything") == "deepseek-chat"


def test_diagnosis_cooldown_state_is_persistent(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "LLM_DIAGNOSIS_STATE_PATH", str(tmp_path / "llm_diag_state.json")
    )
    assert _llm_diagnosis_due() is True
    _mark_llm_diagnosis()
    assert _llm_diagnosis_due() is False


def _trade(*, pnl: float) -> dict:
    return {
        "broker": "bybit",
        "mode": "live",
        "symbol": "BTCUSDT",
        "side": "LONG",
        "net_realized_pnl": pnl,
        "roi_pct": -4.0,
        "exit_reason": "SL",
        "time_ms": int(time.time() * 1000),
    }


@pytest.mark.asyncio
async def test_self_improvement_llm_only_on_due_negative_window(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(tmp_path / "policy.json"))
    monkeypatch.setenv(
        "LLM_DIAGNOSIS_STATE_PATH", str(tmp_path / "llm_diag_state.json")
    )
    monkeypatch.setenv("QDRANT_RAG_ENABLED", "false")
    calls = {"n": 0}

    class FakeLLM:
        async def ainvoke(self, prompt):
            return type(
                "Response",
                (),
                {
                    "content": json.dumps(
                        {
                            "policy_updated": True,
                            "strategy_mode": "ACTIVE_LIVE_AND_DEMO",
                            "allowed_sides": ["LONG", "SHORT"],
                            "single_tp_only": False,
                            "tp1_roi": 0.08,
                            "tp2_roi": 0.12,
                            "diagnosis_summary": "test diagnosis",
                            "expected_impact": "none",
                        }
                    )
                },
            )()

    def _fake_build(**kwargs):
        calls["n"] += 1
        return FakeLLM()

    def _runner(loader):
        return SelfImprovementGraphRunner(
            settings=Settings(_env_file=None, deepseek_api_key="test-key"),
            telemetry_loader=loader,
            llm=None,
            use_memory=True,
        )

    async def _positive():
        return {
            "closed_trades": [_trade(pnl=1.5)],
            "live_closed_trades": [_trade(pnl=1.5)],
            "open_positions": [],
            "metrics": {},
        }

    with patch("graph.self_improvement_graph.build_chat_model", _fake_build):
        runner = _runner(_positive)
        await runner.start()
        try:
            positive = await runner.run(trigger="test")
        finally:
            await runner.close()
        assert calls["n"] == 0
        assert positive.get("policy_updated") is not True

        async def _negative():
            return {
                "closed_trades": [_trade(pnl=-1.5)],
                "live_closed_trades": [_trade(pnl=-1.5)],
                "open_positions": [],
                "metrics": {},
            }

        runner = _runner(_negative)
        await runner.start()
        try:
            first = await runner.run(trigger="test")
            second = await runner.run(trigger="test")
        finally:
            await runner.close()

    assert calls["n"] == 1  # first negative run; second is inside 4h cooldown
    assert first["proposed_policy"]["tp2_roi"] == pytest.approx(0.12)
