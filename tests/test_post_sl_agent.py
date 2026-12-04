"""Post-SL forensic learning + entry enforcement tests."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from config.settings import Settings
from services.post_sl_agent import PostSLAgent


class _FakeRag:
    def __init__(self):
        self.lessons = []

    def record_lesson(self, lesson):
        self.lessons.append(lesson)
        return "lesson-id"


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("POST_SL_STATE_PATH", str(tmp_path / "post_sl_state.json"))
    monkeypatch.setattr(
        "services.qdrant_rag_memory.get_qdrant_rag_memory", lambda: _FakeRag()
    )
    return PostSLAgent(settings=Settings(_env_file=None))


def test_symbol_side_lockout_blocks_reentry(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    agent._symbol_side_lockout["BTC:SHORT"] = time.time() + 600
    blocked, reason = agent.should_block("SHORT", "BTCUSDT", None)
    assert blocked is True
    assert "post_sl_symbol_side_lockout" in reason


def test_two_same_side_sl_never_pauses_direction(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    agent._same_side_sl["SHORT"] = 2
    blocked, reason = agent.should_block("SHORT", "BTCUSDT", None)
    assert blocked is False
    assert "direction_pause" not in reason


def test_legacy_rule_flag_is_inert_only_extreme_pump_blocks(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    agent._rules = [
        {"side": "SHORT", "block_if": ["15m_close_above_ema20_and_1h_pump_gt_2p2"]}
    ]
    md = SimpleNamespace(
        closed_candle_close_15m=1.02,
        ema_20_15m=1.00,
        vwap_15m=0.0,
        rsi_15m=50.0,
        change_1h_pct=0.5,
    )
    blocked, reason = agent.should_block("SHORT", "BTCUSDT", md)
    assert blocked is False
    assert reason == ""

    # Only the extreme >2.5% 1h pump with price above EMA20 blocks.
    md.change_1h_pct = 3.0
    blocked, reason = agent.should_block("SHORT", "BTCUSDT", md)
    assert blocked is True
    assert "post_sl_rule" in reason


def test_learn_from_closed_stores_rule_and_lockout(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    trade = {
        "broker": "bybit",
        "symbol": "AVAXUSDT",
        "side": "SHORT",
        "exit_reason": "SL",
        "net_realized_pnl": -0.59,
    }
    learned = asyncio.run(agent.learn_from_closed([trade]))

    assert learned == 1
    assert agent._rules[0]["side"] == "SHORT"
    assert any("AVAX:SHORT" in k for k in agent._symbol_side_lockout)
    assert agent._same_side_sl.get("SHORT") == 1


def test_direction_pauses_after_two_same_side_sl(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    trades = [
        {"broker": "bybit", "symbol": "AVAXUSDT", "side": "SHORT", "exit_reason": "SL", "net_realized_pnl": -0.5},
        {"broker": "binance", "symbol": "TAOUSDT", "side": "SHORT", "exit_reason": "SL", "net_realized_pnl": -1.2},
    ]
    asyncio.run(agent.learn_from_closed(trades))
    assert agent._same_side_sl["SHORT"] == 2
    blocked, _reason = agent.should_block("SHORT", "BTCUSDT", None)
    # Counter is analytics-only; a losing streak never freezes an entire side.
    assert blocked is False
