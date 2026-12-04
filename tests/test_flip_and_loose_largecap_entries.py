"""Atomic flip + >$500M large-cap entry/loosened-gate coverage."""
from __future__ import annotations

import asyncio

import pytest

from graph.guardian_graph import (
    ACTION_FLIP_POSITION,
    FLIP_MIN_HOLD_SECONDS,
    MAX_FLIPS_PER_SYMBOL,
    GuardianGraphRunner,
    flip_count_for,
    reset_flip_sessions,
)
from services.risk_guards import (
    MIN_MARKET_CAP_USD,
    is_low_cap_memecoin,
    is_symbol_eligible,
)


def _candles(closes: list[float], *, volume_last: float = 1.0) -> list[list[float]]:
    rows: list[list[float]] = []
    last_closed = len(closes) - 2
    for idx, close in enumerate(closes):
        open_ = closes[idx - 1] if idx else close
        high = max(open_, close) * 1.0008
        low = min(open_, close) * 0.9992
        volume = volume_last if idx == last_closed else 1.0
        rows.append([1_700_000_000_000 + idx * 300_000, open_, high, low, close, volume])
    return rows


def _bullish_15m() -> list[list[float]]:
    # 15m closes above EMA20 with a bullish BOS against a SHORT.
    closes = [0.90 + (0.10 * i / 79.0) for i in range(80)]
    closes.append(closes[-1])
    return _candles(closes, volume_last=2.0)


def _bullish_5m() -> list[list[float]]:
    closes = [0.995 + (0.025 * i / 99.0) for i in range(100)]
    closes[-1] = 1.025
    closes.append(1.025)
    return _candles(closes, volume_last=2.0)


class _FlipGateway:
    def __init__(self) -> None:
        self.flips: list[dict] = []
        self.actions: list[dict] = []
        self.telegram: list[str] = []

    async def fetch_ohlcv(self, symbol, timeframe, limit):
        if timeframe == "5m":
            return _bullish_5m()
        if timeframe == "15m":
            return _bullish_15m()
        return []

    async def apply_action(self, position, action, *, sl_roi_pct, reason):
        self.actions.append({"action": action, "sl_roi_pct": sl_roi_pct})
        return {"ok": True, "action": action, "new_sl": position.current_sl}

    async def flip_position(self, **kwargs):
        self.flips.append(dict(kwargs))
        old_side = kwargs["old_side"]
        new_side = kwargs["new_side"]
        entry = float(kwargs["mark_price"])
        lev = float(kwargs["leverage"])
        # Single 100% TP1 at +12% ROI, fresh ATR SL (8.8% default).
        sl = entry * (1 - 0.088 / lev) if new_side == "LONG" else entry * (1 + 0.088 / lev)
        tp1 = entry * (1 + 0.12 / lev) if new_side == "LONG" else entry * (1 - 0.12 / lev)
        return {
            "ok": True,
            "old_side": old_side,
            "new_side": new_side,
            "closed_pnl": -1.25,
            "new_entry": entry,
            "sl": sl,
            "tp1": tp1,
            "closed_to_zero": True,
        }

    async def send_telegram(self, html):
        self.telegram.append(html)


class _FakeRag:
    def __init__(self) -> None:
        self.lessons: list[dict] = []

    def record_lesson(self, lesson):
        self.lessons.append(dict(lesson))
        return "lesson-id"


def _position(**overrides):
    data = {
        "broker": "binance",
        "symbol": "XRPUSDT",
        "side": "SHORT",
        "qty": 25.0,
        "entry_price": 1.0,
        "mark_price": 1.012,
        "leverage": 5.0,
        "current_sl": 1.016,
        "tp_count": 1,
        "tick_size": 0.0001,
        "market_cap_usd": 2_500_000_000.0,
    }
    data.update(overrides)
    return data


def _run(gateway, state, *, use_memory=True):
    async def _inner():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=use_memory, state_path=None
        )
        try:
            return await runner.ainvoke(state)
        finally:
            await runner.close()

    return asyncio.run(_inner())


def test_sub_500m_and_meme_symbols_are_rejected_before_entry_and_flip(monkeypatch):
    # 1. Shared entry eligibility gate.
    ok, reason = is_symbol_eligible("ARIAUSDT", MIN_MARKET_CAP_USD - 1, 0.0001)
    assert ok is False and reason == "symbol_blocked_low_cap_memecoin"
    ok, reason = is_symbol_eligible("BTCUSDT", MIN_MARKET_CAP_USD - 1, 0.0001)
    assert ok is False and reason == "market_cap_below_500m"
    assert is_low_cap_memecoin("HANAUSDT") is True

    # 2. Atomic flip gate: sub-$500M / unverified never reaches the gateway.
    reset_flip_sessions()
    gateway = _FlipGateway()
    result = _run(
        gateway,
        {
            "position": _position(market_cap_usd=120_000_000.0),
            "position_age_seconds": FLIP_MIN_HOLD_SECONDS + 60,
        },
    )
    # The classifier falls back to the protected SL path; the flip node is never
    # reached, so no order is sent for the sub-$500M symbol.
    assert result.get("flip_decision") != "FLIP_EXECUTED"
    assert result.get("action") != ACTION_FLIP_POSITION
    assert gateway.flips == []

    # 3. Meme base is still blocked even when a fake cap claims >$500M.
    ok, reason = is_symbol_eligible("HANAUSDT", 9_000_000_000.0, 0.0001)
    assert ok is False and reason in {
        "symbol_blocked",
        "symbol_blocked_low_cap_memecoin",
    }


def test_valid_largecap_15m_5m_setup_is_not_blocked(monkeypatch):
    fake_rag = _FakeRag()
    monkeypatch.setattr(
        "services.qdrant_rag_memory.get_qdrant_rag_memory", lambda: fake_rag
    )
    reset_flip_sessions()
    gateway = _FlipGateway()
    result = _run(
        gateway,
        {
            "position": _position(market_cap_usd=5_000_000_000.0),
            "position_age_seconds": FLIP_MIN_HOLD_SECONDS + 120,
        },
    )
    assert result.get("flip_decision") == "FLIP_EXECUTED"
    assert result.get("action") == ACTION_FLIP_POSITION
    assert len(gateway.flips) == 1
    assert gateway.flips[0]["new_side"] == "LONG"


def test_confirmed_flip_opens_opposite_with_sl_tp1_and_logs(monkeypatch):
    fake_rag = _FakeRag()
    monkeypatch.setattr(
        "services.qdrant_rag_memory.get_qdrant_rag_memory", lambda: fake_rag
    )
    reset_flip_sessions()
    gateway = _FlipGateway()
    state = {
        "position": _position(market_cap_usd=8_000_000_000.0),
        "position_age_seconds": FLIP_MIN_HOLD_SECONDS + 300,
    }
    result = _run(gateway, state)

    assert result.get("executed") is True
    assert result.get("flip_decision") == "FLIP_EXECUTED"
    assert result.get("flip_result", {}).get("closed_to_zero") is True
    flip = gateway.flips[0]
    assert flip["old_side"] == "SHORT"
    assert flip["new_side"] == "LONG"
    assert flip["leverage"] == pytest.approx(5.0)
    assert flip["atr_pct_15m"] >= 0

    # Single TP1 at +12% ROI and a fresh SL on the reversed side.
    payload = result.get("flip_result") or {}
    assert payload["sl"] < payload["new_entry"] < payload["tp1"]
    assert payload["tp1"] == pytest.approx(payload["new_entry"] * (1 + 0.12 / 5.0))

    # Qdrant lesson with the mandated origin + Telegram alert.
    assert fake_rag.lessons, "expected a Qdrant flip lesson"
    assert fake_rag.lessons[0]["origin"] == "lg_flip"
    assert gateway.telegram, "expected a Telegram flip alert"
    assert "LangGraph Atomic Flip" in gateway.telegram[-1]
    assert "SHORT ➡️ LONG" in gateway.telegram[-1]

    # 4. Max one flip per symbol: a second tick cannot flip again.
    second = _run(gateway, state)
    assert flip_count_for("binance", "XRPUSDT") == MAX_FLIPS_PER_SYMBOL == 1
    assert len(gateway.flips) == 1
    assert second.get("flip_decision") != "FLIP_EXECUTED"
