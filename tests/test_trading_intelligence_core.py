"""Unit tests for the 5-agent LangGraph Trading Intelligence Core, model routing,
deterministic pre-filter, Telegram action hints, and periodic status heartbeat.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from config.settings import Settings
from graph.intelligence_core_graph import (
    IntelligenceCoreRunner,
    run_deterministic_prefilter,
)
from services.llm_service import (
    CORE_DECISION_MAX_TOKENS,
    CORE_DECISION_MODEL,
    CORE_DECISION_TIMEOUT_SECONDS,
    LLMBudgetExceeded,
    SUBAGENT_MAX_TOKENS,
    SUBAGENT_MODEL,
    SUBAGENT_TIMEOUT_SECONDS,
    build_core_decision_model,
    build_subagent_model,
)
from services.status_heartbeat import StatusHeartbeatService
from services.telegram_service import (
    TelegramService,
    format_intelligence_core_verdict_message,
    format_status_heartbeat_message,
    format_strategy_switch_hint_message,
    format_trade_closed_hint_message,
)


class _RecordingFakeClient:
    """Fake ChatOpenAI client that records constructor args and returns scripted JSON."""

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.model = kwargs.get("model")
        self.max_tokens = kwargs.get("max_tokens")
        self.timeout = kwargs.get("timeout")


class _ScriptedLLM:
    def __init__(self, model: str, responder):
        self.model = model
        self._responder = responder
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str):
        self.prompts.append(prompt)
        result = self._responder(prompt)
        if asyncio.iscoroutine(result):
            result = await result
        return SimpleNamespace(content=result)


def _valid_live_state(**overrides) -> dict:
    base = {
        "symbol": "BTCUSDT",
        "broker": "binance",
        "mode": "LIVE",
        "candidate_side": "LONG",
        "entry_price": 95_000.0,
        "market_snapshot": {
            "price": 95_000.0,
            "close_5m": 95_000.0,
            "close_15m": 95_000.0,
            "close_1h": 94_800.0,
            "close_1d": 93_500.0,
            "ema20_15m": 94_700.0,
            "ema50_15m": 94_200.0,
            "vwap_15m": 94_600.0,
            "supertrend_15m": "bullish",
            "bias_5m": "bullish",
            "bias_15m": "bullish",
            "bias_1h": "bullish",
            "bos_15m": "bullish",
            "choch_15m": "none",
            "swing_high_15m": 97_000.0,
            "swing_low_15m": 93_800.0,
            "adx_15m": 28.0,
            "rsi_15m": 58.0,
            "atr_pct": 0.65,
            "volume_ratio": 1.8,
            "volume_24h_usd": 1_500_000_000.0,
            "market_cap_usd": 1_800_000_000_000.0,
            "spread_pct": 0.0001,
            "setup_type": "pullback",
        },
        "open_positions": [],
        "available_margin_usdt": 30.0,
        "symbol_cooldown_remaining_s": 0.0,
        "proposed_sl_roi": 0.085,
        "proposed_tp1_roi": 0.12,
        "rag_override": {
            "historical_win_rate_similar": 0.64,
            "avg_pnl_similar": 0.18,
            "rag_risk_veto": False,
            "trades": [{"net_pnl": 0.3}, {"net_pnl": 0.2}, {"net_pnl": -0.1}],
            "relevant_lessons": ["Favor 15m pullback bounces above VWAP."],
            "matching_failure_warnings": [],
        },
    }
    base.update(overrides)
    return base


def test_two_tier_model_routing_config():
    sub = build_subagent_model(
        api_key="test-key",
        client_cls=_RecordingFakeClient,
    )
    core = build_core_decision_model(
        api_key="test-key",
        client_cls=_RecordingFakeClient,
    )

    assert sub.model == SUBAGENT_MODEL == "deepseek-chat"
    assert sub.max_tokens == SUBAGENT_MAX_TOKENS == 150
    assert sub.timeout == SUBAGENT_TIMEOUT_SECONDS == 12.0

    assert core.model == CORE_DECISION_MODEL == "deepseek/deepseek/deepseek-v4.1-flash"
    assert core.max_tokens == CORE_DECISION_MAX_TOKENS == 200
    assert core.timeout == CORE_DECISION_TIMEOUT_SECONDS == 20.0

    cfg = Settings(_env_file=None, deepseek_api_key="test-key")
    assert cfg.subagent_model == "deepseek-chat"
    assert cfg.core_decision_model == "deepseek/deepseek/deepseek-v4.1-flash"
    assert cfg.subagent_max_tokens == 150
    assert cfg.core_decision_max_tokens == 200
    assert cfg.subagent_timeout_seconds == 12.0
    assert cfg.core_decision_timeout_seconds == 20.0


def test_deterministic_prefilter_blocks_bad_candidates_and_passes_clean():
    cfg = Settings(_env_file=None)
    state = _valid_live_state()

    ok = run_deterministic_prefilter(
        symbol="BTCUSDT",
        side="LONG",
        market_snapshot=state["market_snapshot"],
        symbol_cooldown_remaining_s=0.0,
        rag_summary=state["rag_override"],
        settings=cfg,
    )
    assert ok["passed"] is True

    # Cooldown + wide spread + RAG veto must reject deterministically (zero LLM)
    bad = run_deterministic_prefilter(
        symbol="BTCUSDT",
        side="LONG",
        market_snapshot={**state["market_snapshot"], "spread_pct": 0.005},
        symbol_cooldown_remaining_s=600.0,
        rag_summary={"rag_risk_veto": True, "veto_reasons": ["win_rate < 35%"]},
        settings=cfg,
    )
    assert bad["passed"] is False
    assert any("post_close_cooldown" in r for r in bad["reasons"])
    assert any("wide_spread" in r for r in bad["reasons"])
    assert any("rag_risk_veto" in r for r in bad["reasons"])


@pytest.mark.asyncio
async def test_five_agent_stategraph_routes_subagents_to_chat_and_core_to_reasoner():
    subagent_calls: list[str] = []
    core_calls: list[str] = []

    def _sub_reply(prompt: str) -> str:
        if "Market Agent" in prompt:
            subagent_calls.append("market")
            return json.dumps(
                {
                    "regime": "TREND_UP",
                    "sr_room_to_tp1": "2.1%",
                    "liquidity_quality": "HIGH",
                    "directional_bias": "LONG",
                    "summary": "15m bullish BOS above VWAP with clean room to TP1",
                }
            )
        if "Strategy Agent" in prompt:
            subagent_calls.append("strategy")
            return json.dumps(
                {
                    "recommended_setup": "LONG",
                    "strategy_mode": "PULLBACK_BOUNCE",
                    "entry_trigger_type": "pullback",
                    "proposed_sl_roi": 0.085,
                    "proposed_tp1_roi": 0.12,
                    "rationale": "Clean pullback bounce in bullish regime",
                }
            )
        if "Backtest Agent" in prompt:
            subagent_calls.append("backtest")
            return json.dumps(
                {
                    "historical_win_rate": 0.64,
                    "expectancy_score": 0.18,
                    "lesson_warnings": [],
                    "summary": "64% RAG win rate in bullish pullback regime",
                }
            )
        subagent_calls.append("risk")
        return json.dumps(
            {
                "clearance": "PASS",
                "approved_margin_usdt": 5.5,
                "leverage": 5,
                "constraints": ["isolated_5x", "margin_5.0-6.0_usdt"],
                "summary": "Risk clearance PASS for $5.5 margin at 5x isolated",
            }
        )

    def _core_reply(prompt: str) -> str:
        core_calls.append(prompt)
        # Verify all 4 sub-agent reports were passed into Trading Intelligence Core
        assert "MarketAgent=" in prompt
        assert "StrategyAgent=" in prompt
        assert "BacktestAgent=" in prompt
        assert "RiskAuditor=" in prompt
        assert "TREND_UP" in prompt
        assert "PULLBACK_BOUNCE" in prompt
        return json.dumps(
            {
                "final_decision": "EXECUTE_LONG",
                "strategy_mode": "PULLBACK_BOUNCE",
                "symbol": "BTCUSDT",
                "margin_usdt": 5.5,
                "leverage": 5,
                "sl_roi": 0.085,
                "tp1_roi": 0.12,
                "confidence": 0.86,
                "core_reasoning": (
                    "Market Agent confirms 15m bullish BOS above VWAP, Strategy Agent selects "
                    "PULLBACK_BOUNCE, Backtest Agent shows 64% RAG win rate, Risk Auditor clears $5.5 margin."
                ),
            }
        )

    sub_llm = _ScriptedLLM(SUBAGENT_MODEL, _sub_reply)
    core_llm = _ScriptedLLM(CORE_DECISION_MODEL, _core_reply)

    runner = IntelligenceCoreRunner(
        settings=Settings(_env_file=None, deepseek_api_key="test-key"),
        use_memory=True,
        subagent_llm_factory=lambda: sub_llm,
        core_llm_factory=lambda: core_llm,
    )
    try:
        res = await runner.ainvoke(_valid_live_state())
    finally:
        await runner.close()

    # All 4 specialist sub-agents invoked deepseek-chat
    assert set(subagent_calls) == {"market", "strategy", "backtest", "risk"}
    assert len(sub_llm.prompts) == 4
    # Central Trading Intelligence Core invoked deepseek-reasoner once
    assert len(core_calls) == 1

    # Verify trace models
    trace_by_agent = {t["agent"]: t for t in res["agent_trace"]}
    for name in ("market_agent", "strategy_agent", "backtest_agent", "risk_auditor"):
        assert trace_by_agent[name]["model"] == "deepseek-chat"
    assert trace_by_agent["trading_intelligence_core"]["model"] == "deepseek/deepseek/deepseek-v4.1-flash"

    # Verify binding decision schema
    core = res["core_decision"]
    assert core["final_decision"] == "EXECUTE_LONG"
    assert core["strategy_mode"] == "PULLBACK_BOUNCE"
    assert core["symbol"] == "BTCUSDT"
    assert core["margin_usdt"] == 5.5
    assert core["leverage"] == 5
    assert core["sl_roi"] == 0.085
    assert core["tp1_roi"] == 0.12
    assert core["confidence"] == 0.86
    assert "PULLBACK_BOUNCE" in core["core_reasoning"]


@pytest.mark.asyncio
async def test_core_enforces_risk_auditor_hard_veto_even_if_reasoner_tries_to_execute():
    # Even if both Risk LLM and Core Reasoner try to approve, an active cooldown
    # triggers a hard deterministic VETO that forces SKIP.
    sub_llm = _ScriptedLLM(
        SUBAGENT_MODEL,
        lambda _p: json.dumps(
            {
                "regime": "TREND_UP",
                "directional_bias": "LONG",
                "recommended_setup": "LONG",
                "strategy_mode": "TREND_FOLLOW",
                "clearance": "PASS",
                "approved_margin_usdt": 5.5,
                "leverage": 5,
            }
        ),
    )
    core_llm = _ScriptedLLM(
        CORE_DECISION_MODEL,
        lambda _p: json.dumps(
            {
                "final_decision": "EXECUTE_LONG",
                "strategy_mode": "TREND_FOLLOW",
                "symbol": "BTCUSDT",
                "margin_usdt": 5.5,
                "leverage": 5,
                "sl_roi": 0.085,
                "tp1_roi": 0.12,
                "confidence": 0.92,
                "core_reasoning": "Attempting to override risk veto",
            }
        ),
    )

    runner = IntelligenceCoreRunner(
        settings=Settings(_env_file=None, deepseek_api_key="test-key"),
        use_memory=True,
        subagent_llm_factory=lambda: sub_llm,
        core_llm_factory=lambda: core_llm,
    )
    try:
        res = await runner.ainvoke(
            _valid_live_state(symbol_cooldown_remaining_s=600.0)
        )
    finally:
        await runner.close()

    assert res["risk_report"]["clearance"] == "VETO"
    assert res["core_decision"]["final_decision"] == "SKIP"
    assert res["core_decision"]["margin_usdt"] == 0.0


@pytest.mark.asyncio
async def test_timeout_and_budget_exhaustion_fall_back_deterministically_without_stalling():
    async def _slow(_prompt: str):
        await asyncio.sleep(2.0)
        return "{}"

    def _budget_err(_prompt: str):
        raise LLMBudgetExceeded("daily cap reached")

    runner = IntelligenceCoreRunner(
        settings=Settings(
            _env_file=None,
            deepseek_api_key="test-key",
            subagent_timeout_seconds=0.05,
            core_decision_timeout_seconds=0.05,
        ),
        use_memory=True,
        subagent_llm_factory=lambda: _ScriptedLLM(SUBAGENT_MODEL, _slow),
        core_llm_factory=lambda: _ScriptedLLM(CORE_DECISION_MODEL, _budget_err),
    )
    try:
        res = await runner.ainvoke(_valid_live_state())
    finally:
        await runner.close()

    assert res["market_report"]["fallback"] is True
    assert res["core_decision"]["fallback"] is True
    # Valid clean setup still executes via balanced deterministic fallback
    assert res["core_decision"]["final_decision"] == "EXECUTE_LONG"
    assert res["core_decision"]["leverage"] == 5


@pytest.mark.asyncio
async def test_demo_mode_uses_zero_llm_tokens():
    sub_llm = _ScriptedLLM(SUBAGENT_MODEL, lambda _p: "{}")
    core_llm = _ScriptedLLM(CORE_DECISION_MODEL, lambda _p: "{}")

    runner = IntelligenceCoreRunner(
        settings=Settings(_env_file=None, deepseek_api_key="test-key", skip_llm_for_demo=True),
        use_memory=True,
        subagent_llm_factory=lambda: sub_llm,
        core_llm_factory=lambda: core_llm,
    )
    try:
        res = await runner.ainvoke(_valid_live_state(mode="DEMO"))
    finally:
        await runner.close()

    assert len(sub_llm.prompts) == 0
    assert len(core_llm.prompts) == 0
    assert res["core_decision"]["final_decision"] == "EXECUTE_LONG"


@pytest.mark.asyncio
async def test_telegram_action_hints_and_status_heartbeat_audit(tmp_path):
    verdict_html = format_intelligence_core_verdict_message(
        broker="binance",
        symbol="BTCUSDT",
        market_report={"regime": "TREND_UP", "directional_bias": "LONG", "liquidity_quality": "HIGH"},
        strategy_report={"recommended_setup": "LONG", "entry_trigger_type": "pullback"},
        backtest_report={"historical_win_rate": 0.64, "expectancy_score": 0.18, "similar_wins": 7, "similar_losses": 4},
        risk_report={"clearance": "PASS", "approved_margin_usdt": 5.5},
        core_decision={
            "final_decision": "EXECUTE_LONG",
            "strategy_mode": "PULLBACK_BOUNCE",
            "margin_usdt": 5.5,
            "leverage": 5,
            "sl_roi": 0.085,
            "tp1_roi": 0.12,
            "confidence": 0.86,
            "core_reasoning": "Aligned 15m bullish BOS + 64% RAG WR.",
        },
    )
    assert "Trading Intelligence Core" in verdict_html
    assert "EXECUTE_LONG" in verdict_html
    assert "PULLBACK_BOUNCE" in verdict_html

    closed_html = format_trade_closed_hint_message(
        broker="bybit",
        symbol="ETHUSDT",
        side="SHORT",
        exit_reason="TP1",
        net_pnl=0.65,
        roi_pct=11.8,
        qdrant_ingested=True,
        learned_rules=1,
        policy_updated=True,
    )
    assert "Position Closed" in closed_html
    assert "ETHUSDT" in closed_html

    switch_html = format_strategy_switch_hint_message(
        trigger="live_position_closed",
        strategy_mode="ACTIVE_LIVE_AND_DEMO",
        allowed_sides=["LONG", "SHORT"],
        reason="Updated policy after SL audit",
    )
    assert "Strategy / Policy Updated" in switch_html

    hb_html = format_status_heartbeat_message(
        engine_status="ALIVE",
        active_sessions=["LONDON", "NEW_YORK"],
        monitored_coins=24,
        open_positions_count=2,
        positions_by_broker={"binance": 1, "bybit": 1},
        unrealized_pnl_usdt=1.42,
        llm_calls_today=5,
        llm_max_calls=30,
        llm_cost_usd=0.04,
        llm_max_cost_usd=0.25,
    )
    assert "Trading Engine Heartbeat" in hb_html
    assert "+1.42 USDT" in hb_html

    # Verify StatusHeartbeatService dispatches, deduplicates, and writes telegram_logs audit row
    audit_db = tmp_path / "audit.sqlite"
    cfg = Settings(
        _env_file=None,
        telegram_bot_token="fake-token",
        telegram_chat_id="123456",
        telegram_audit_db=str(audit_db),
    )
    tg = TelegramService(settings=cfg)
    fake_http = SimpleNamespace(
        is_closed=False,
        post=AsyncMock(return_value=SimpleNamespace(status_code=200, text="ok")),
        aclose=AsyncMock(),
    )
    tg._client = fake_http

    hb = StatusHeartbeatService(
        settings=cfg,
        telegram_service=tg,
        positions_provider=AsyncMock(
            return_value=[
                {"broker": "binance", "symbol": "BTCUSDT", "unrealized_pnl": 0.95},
                {"broker": "okx", "symbol": "SOLUSDT", "unrealized_pnl": -0.20},
            ]
        ),
        monitored_coins_provider=lambda: 18,
        interval_seconds=1200.0,
    )
    first = await hb.emit_once(force=False)
    second = await hb.emit_once(force=False)

    assert first["sent"] is True
    assert first["open_positions"] == 2
    assert first["unrealized_pnl_usdt"] == 0.75
    assert second["sent"] is False
    assert second["reason"] == "dedup_interval_active"

    # Confirm audit row written to telegram_logs
    conn = sqlite3.connect(str(audit_db))
    rows = conn.execute("SELECT symbol, side, status_code FROM telegram_logs").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0] == ("HEARTBEAT", "STATUS", 200)
