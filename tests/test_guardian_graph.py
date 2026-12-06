"""Tests for the LangGraph live-position guardian brain."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest

from config.settings import Settings
from graph.guardian_graph import (
    ACTION_ATTACH_MISSING_SL,
    ACTION_EXIT,
    ACTION_HOLD,
    ACTION_PROFIT_TAKE_NO_TP,
    ACTION_RATCHET_PROFIT,
    ACTION_REGIME_FLIP_EXIT,
    ACTION_RESTORE_SL,
    ACTION_TIGHTEN_BREAKEVEN,
    ACTION_TIGHTEN_LOSS_SL,
    ACTION_WIDEN_SL,
    GuardianGraphRunner,
    MAX_DYNAMIC_SL_ROI,
    RECEIVER_ACTION,
    clamp_target_sl_roi,
    create_guardian_graph,
    deterministic_ai_fallback,
)
from services.telegram_service import format_guardian_action_message


def _candles(
    closes: list[float],
    *,
    wick_high: float | None = None,
    volume_last: float = 1.0,
) -> list[list[float]]:
    rows: list[list[float]] = []
    last_closed = len(closes) - 2
    for idx, close in enumerate(closes):
        open_ = closes[idx - 1] if idx else close
        high = max(open_, close) * 1.0008
        low = min(open_, close) * 0.9992
        volume = 1.0
        if idx == last_closed:
            volume = volume_last
            if wick_high is not None and wick_high > high:
                high = wick_high
        rows.append([1_700_000_000_000 + idx * 300_000, open_, high, low, close, volume])
    return rows


def _bearish_15m() -> list[list[float]]:
    closes = [1.10 - (0.10 * i / 79.0) for i in range(80)]
    closes.append(closes[-1])
    return _candles(closes)


def _stop_hunt_5m() -> list[list[float]]:
    closes = [1.006 + (0.004 if i % 2 else 0.0) for i in range(88)]
    closes += [1.006, 1.007, 1.007]
    return _candles(closes, wick_high=1.020, volume_last=1.6)


def _position(**overrides):
    data = {
        "broker": "binance",
        "symbol": "XRPUSDT",
        "side": "SHORT",
        "qty": 86.5,
        "entry_price": 1.0,
        "mark_price": 1.012,
        "leverage": 5.0,
        "current_sl": 1.016,
        "tp_count": 2,
        "tick_size": 0.0001,
    }
    data.update(overrides)
    return data


class _FakeGateway:
    def __init__(self, c5=None, c15=None):
        self.c5 = c5 or []
        self.c15 = c15 or []
        self.actions: list[dict] = []
        self.telegram: list[str] = []

    async def fetch_ohlcv(self, symbol, timeframe, limit):
        if timeframe == "5m":
            return self.c5
        if timeframe == "15m":
            return self.c15
        return []

    async def apply_action(self, position, action, *, sl_roi_pct, reason):
        self.actions.append(
            {"action": action, "sl_roi_pct": sl_roi_pct, "reason": reason}
        )
        return {"ok": True, "action": action, "new_sl": position.current_sl}

    async def send_telegram(self, html):
        self.telegram.append(html)

    async def publish_state(self, state):
        pass

    async def close(self):
        pass


def test_guardian_graph_declares_flip_and_notify_nodes():
    gateway = _FakeGateway()
    workflow = create_guardian_graph(gateway=gateway, ai_enabled=False)
    assert set(workflow.nodes) == {
        "inspect_live_position_node",
        "classify_risk_and_regime_node",
        "langgraph_ai_brain_node",
        "flip_reversal_node",
        "notify_and_rag_store_node",
        "execute_and_notify_node",
    }


def test_naked_position_attaches_missing_sl_and_notifies():
    gateway = _FakeGateway()

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway,
            ai_enabled=False,
            use_memory=True,
            state_path=None,
        )
        try:
            return await runner.ainvoke(
                {"position": _position(current_sl=0.0, tp_count=0)}
            )
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["action"] == ACTION_ATTACH_MISSING_SL
    assert result["executed"] is True
    # Receiver-native verb + canonical action are both tracked.
    assert gateway.actions[0]["action"] == "PROTECT"
    assert gateway.actions[0]["sl_roi_pct"] == pytest.approx(-8.8)
    assert gateway.telegram
    assert ACTION_ATTACH_MISSING_SL in result["action_row"]["action"]


def test_stop_hunt_uses_deterministic_fallback_with_capped_widen():
    gateway = _FakeGateway(_stop_hunt_5m(), _bearish_15m())

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True
        )
        try:
            return await runner.ainvoke({"position": _position()})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    # Clean stop-hunt with intact structure is handled deterministically: widen
    # within the 12% cap, no DeepSeek call and no market close.
    assert result["action"] == ACTION_WIDEN_SL
    assert result["ai_used"] is False
    assert result["executed"] is True
    assert gateway.actions[0]["action"] == "WIDEN_SL"
    assert result["target_sl_roi"] <= MAX_DYNAMIC_SL_ROI


def test_profit_lock_ratchets_into_profit_at_plus_9_roi():
    gateway = _FakeGateway()
    position = _position(
        side="LONG",
        entry_price=1.0,
        mark_price=1.018,
        current_sl=0.99,
        tp_count=2,
    )

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True
        )
        try:
            return await runner.ainvoke({"position": position})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["action"] == ACTION_RATCHET_PROFIT
    assert result["target_sl_roi"] == pytest.approx(0.045)
    assert gateway.actions[0]["action"] == "TIGHTEN_SL"
    assert gateway.actions[0]["sl_roi_pct"] == pytest.approx(4.5)
    assert "RATCHET_PROFIT_SL" in gateway.telegram[0]


def test_deepseek_node_accepts_structured_json_and_caps_target():
    # Ambiguous 15m chop + stop-hunt at -7% ROI is the only emergency case.
    chop_15m = _candles([1.0 + (0.002 if i % 2 else 0.0) for i in range(80)])
    gateway = _FakeGateway(_stop_hunt_5m(), chop_15m)

    class FakeLLM:
        def __init__(self, **kwargs):
            assert kwargs["timeout"] == 12.0
            assert kwargs["base_url"].startswith("https://api.deepseek.com")
            assert kwargs["model"] == "deepseek-chat"

        async def ainvoke(self, prompt: str):
            return type(
                "Response",
                (),
                {
                    "content": json.dumps(
                        {
                            "action": "WIDEN_SL_TO_10_ROI",
                            "target_sl_roi": 0.15,
                            "confidence": 0.88,
                            "reasoning": "5m wick sweep; 15m trend still bearish",
                            "regime_flipped": False,
                        }
                    )
                },
            )()

    async def _run():
        with patch("graph.guardian_graph.ChatOpenAI", FakeLLM):
            runner = GuardianGraphRunner(
                gateway=gateway,
                settings=Settings(_env_file=None, deepseek_api_key="test-key"),
                ai_enabled=True,
                use_memory=True,
            )
            try:
                return await runner.ainvoke(
                    {"position": _position(mark_price=1.014), "ai_allowed": True}
                )
            finally:
                await runner.close()

    result = asyncio.run(_run())
    assert result["action"] == "HOLD_SL"
    assert result["ai_used"] is True
    assert result["confidence"] == pytest.approx(0.88)
    # Even when DeepSeek asks for 15% ROI, widening remains disabled and the
    # exchange-native ATR stop is held.
    assert result["target_sl_roi"] is None
    assert gateway.actions == []


def test_timeout_falls_back_deterministically():
    chop_15m = _candles([1.0 + (0.002 if i % 2 else 0.0) for i in range(80)])
    gateway = _FakeGateway(_stop_hunt_5m(), chop_15m)

    class TimeoutLLM:
        def __init__(self, **kwargs):
            pass

        async def ainvoke(self, prompt: str):
            raise asyncio.TimeoutError()

    async def _run():
        with patch("graph.guardian_graph.ChatOpenAI", TimeoutLLM):
            runner = GuardianGraphRunner(
                gateway=gateway,
                settings=Settings(_env_file=None, deepseek_api_key="test-key"),
                ai_enabled=True,
                use_memory=True,
            )
            try:
                return await runner.ainvoke(
                    {"position": _position(mark_price=1.014), "ai_allowed": True}
                )
            finally:
                await runner.close()

    result = asyncio.run(_run())
    assert result["ai_fallback"] is True
    assert result["action"] == "HOLD_SL"
    assert result["executed"] is False


def test_deterministic_fallback_holds_when_no_sweep():
    decision = deterministic_ai_fallback(
        {
            "unrealized_roi": -6.2,
            "current_sl_roi": -8.0,
            "hunt_detected": False,
            "regime_flipped": False,
        }
    )
    assert decision["action"] == ACTION_HOLD


def test_guardian_telegram_message_has_every_required_field():
    text = format_guardian_action_message(
        broker="binance",
        symbol="XRPUSDT",
        side="SHORT",
        unrealized_roi=-7.2,
        entry_price=1.0,
        mark_price=1.0144,
        action="WIDEN_SL_TO_10_ROI",
        old_sl_price=1.016,
        old_sl_roi=-8.0,
        new_sl_price=1.02,
        new_sl_roi=-10.0,
        reasoning="swept swing high without close",
        confidence=0.88,
        timestamp_utc="2026-12-03T12:00:00Z",
    )
    for expected in (
        "LangGraph Live Position Guardian | Action Executed",
        "BINANCE (LIVE) | XRPUSDT (SHORT)",
        "Current ROI: -7.20%",
        "Action Taken: WIDEN_SL_TO_10_ROI",
        "Stop-Loss Update:",
        "1.016 (-8.0% ROI) ➡️ 1.02 (-10.0% ROI)",
        "LangGraph AI Reason:",
        "Conf: 0.88",
        "Timestamp (UTC):",
    ):
        assert expected in text


def test_clamp_target_sl_roi_strictly_enforces_policy_cap():
    assert MAX_DYNAMIC_SL_ROI == 0.12
    assert clamp_target_sl_roi(-0.15) == pytest.approx(-0.088)
    assert clamp_target_sl_roi(0.088) == pytest.approx(0.088)
    assert clamp_target_sl_roi(-15.0) == pytest.approx(-0.088)
    assert clamp_target_sl_roi(-0.088) == pytest.approx(-0.088)


def test_regime_flip_in_drawdown_never_market_closes_never_widens():
    # Bullish 5m & 15m trend breakout against a losing SHORT (-6.5% ROI).
    closes_5m = [0.995 + (0.025 * i / 99.0) for i in range(100)]
    closes_5m[-1] = 1.025
    closes_5m.append(1.025)
    c5 = _candles(closes_5m, volume_last=2.0)

    closes_15m = [0.90 + (0.10 * i / 79.0) for i in range(80)]
    closes_15m.append(closes_15m[-1])
    c15 = _candles(closes_15m, volume_last=2.0)

    gateway = _FakeGateway(c5, c15)
    pos = _position(mark_price=1.013, current_sl=1.016)  # -6.5% ROI

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True, state_path=None
        )
        try:
            return await runner.ainvoke({"position": pos})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    # No market close: a confirmed flip tightens the exchange SL to 6.5% ROI.
    assert result["action"] == ACTION_TIGHTEN_LOSS_SL
    assert result["target_sl_roi"] == pytest.approx(0.065)
    assert gateway.actions[0]["action"] == "TIGHTEN_SL"
    assert gateway.actions[0]["sl_roi_pct"] == pytest.approx(-6.5)


def test_overwide_exchange_sl_is_immediately_tightened_to_8_pct_cap():
    gateway = _FakeGateway()
    # Live position with legacy 15% ROI exchange SL (1.03 at 5x) while at -2% ROI.
    pos = _position(mark_price=1.004, current_sl=1.03)

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True, state_path=None
        )
        try:
            return await runner.ainvoke({"position": pos})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["action"] == ACTION_RESTORE_SL
    assert result["executed"] is True
    assert gateway.actions[0]["action"] == "RESTORE_SL"
    assert abs(gateway.actions[0]["sl_roi_pct"]) <= 8.8
    assert gateway.actions[0]["sl_roi_pct"] == pytest.approx(-8.8)


def _flip_gateway() -> _FakeGateway:
    closes_5m = [0.995 + (0.025 * i / 99.0) for i in range(100)]
    closes_5m[-1] = 1.025
    closes_5m.append(1.025)
    closes_15m = [0.90 + (0.10 * i / 79.0) for i in range(80)]
    closes_15m.append(closes_15m[-1])
    return _FakeGateway(
        _candles(closes_5m, volume_last=2.0),
        _candles(closes_15m, volume_last=2.0),
    )


def _run_flip_case(mark_price: float, age_seconds: float):
    gateway = _flip_gateway()
    pos = _position(mark_price=mark_price, current_sl=1.06)

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True, state_path=None
        )
        try:
            return await runner.ainvoke(
                {
                    "position": pos,
                    "position_age_seconds": age_seconds,
                    "regime_flip_min_hold_seconds": 300.0,
                    "regime_flip_min_loss_roi": -1.5,
                }
            )
        finally:
            await runner.close()

    return asyncio.run(_run()), gateway


def test_new_position_is_not_fee_burned_on_early_15m_flip_noise():
    # JSTUSDT-style: ~10s old, only -0.5% ROI, 15m flip noise.
    result, gateway = _run_flip_case(mark_price=1.001, age_seconds=10)
    assert result["action"] == ACTION_HOLD
    assert result["executed"] is False
    assert gateway.actions == []


def test_young_position_is_not_closed_even_after_loss_threshold():
    # Under the 60s hard-cap contract no position can ever be "old"; a
    # position at the loss threshold but still under 60s must be held.
    result, gateway = _run_flip_case(mark_price=1.005, age_seconds=55)
    assert result["action"] == ACTION_HOLD
    assert gateway.actions == []


def test_late_position_with_meaningful_loss_does_not_market_close_before_60s():
    result, gateway = _run_flip_case(mark_price=1.005, age_seconds=58)
    assert result["action"] == ACTION_HOLD
    assert result["executed"] is False
    assert gateway.actions == []


def test_profitable_position_without_any_tp_attaches_native_tp1_not_market_close():
    gateway = _FakeGateway()
    # SHORT +4% ROI (mark 0.992 at 5x), no TP legs at all.
    pos = _position(mark_price=0.992, current_sl=0.985, tp_count=0)

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True, state_path=None
        )
        try:
            return await runner.ainvoke({"position": pos})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["action"] == ACTION_ATTACH_MISSING_SL
    assert result["executed"] is True
    assert gateway.actions[0]["action"] == "PROTECT"
    assert all(action["action"] != "CLOSE" for action in gateway.actions)


def test_profitable_position_with_tps_present_is_not_fallback_closed():
    gateway = _FakeGateway()
    pos = _position(mark_price=0.992, current_sl=0.985, tp_count=2)

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True, state_path=None
        )
        try:
            return await runner.ainvoke({"position": pos})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["action"] != ACTION_PROFIT_TAKE_NO_TP
    assert not gateway.actions


def test_plus_5_roi_moves_exchange_sl_to_fee_covered_breakeven_not_close():
    gateway = _FakeGateway()
    # LONG +5.0% ROI at 5x (mark 1.010), current SL still at -5% ROI.
    pos = _position(side="LONG", entry_price=1.0, mark_price=1.010, current_sl=0.99, tp_count=1)

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True, state_path=None
        )
        try:
            return await runner.ainvoke({"position": pos})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    assert result["action"] == ACTION_TIGHTEN_BREAKEVEN
    assert result["target_sl_roi"] == pytest.approx(0.008)
    assert gateway.actions[0]["action"] == "TIGHTEN_SL"
    assert gateway.actions[0]["sl_roi_pct"] == pytest.approx(0.8)
    assert all(action["action"] != "CLOSE" for action in gateway.actions)


def test_guardian_exit_has_targeted_receiver_verb_but_blanket_closes_do_not():
    assert RECEIVER_ACTION[ACTION_EXIT] == "EXIT_ON_BOUNCE"
    assert ACTION_REGIME_FLIP_EXIT not in RECEIVER_ACTION
    assert ACTION_PROFIT_TAKE_NO_TP not in RECEIVER_ACTION
