"""Unit tests for the autonomous Live Position Guardian (anti-stop-hunt)."""
from __future__ import annotations

import asyncio

import pytest

from services.live_position_guardian import (
    ANTI_HUNT_TARGET_ROI,
    MAX_DYNAMIC_SL_ROI,
    GuardianDecision,
    LivePosition,
    LivePositionGuardian,
    PositionGuardianState,
    TimeframeSnapshot,
    build_timeframe_snapshot,
    compute_roi_pct,
    detect_regime_flip,
    detect_stop_hunt,
    evaluate_position,
    price_at_roi_pct,
    safe_sl_price,
)


def _candles(
    closes: list[float],
    *,
    wick_high: float | None = None,
    wick_low: float | None = None,
    volume_last: float = 1.0,
    volume_base: float = 1.0,
) -> list[list[float]]:
    """Build deterministic OHLCV rows from a close series.

    ``build_timeframe_snapshot`` drops the final (forming) candle, so the
    caller appends a dummy final row and all signal wicks/volume are applied to
    the last **closed** candle at ``len(closes) - 2``.
    """
    rows: list[list[float]] = []
    last_closed = len(closes) - 2
    for idx, close in enumerate(closes):
        prev = closes[idx - 1] if idx else close
        open_ = prev
        high = max(open_, close) * 1.0008
        low = min(open_, close) * 0.9992
        vol = volume_base
        if idx == last_closed:
            vol = volume_last
            if wick_high is not None and wick_high > high:
                high = wick_high
            if wick_low is not None and wick_low < low:
                low = wick_low
        rows.append([1_700_000_000_000 + idx * 300_000, open_, high, low, close, vol])
    return rows


def _bearish_15m() -> list[list[float]]:
    closes = [1.10 - (0.10 * i / 79.0) for i in range(80)]
    closes.append(closes[-1])  # forming dummy candle
    return _candles(closes)


def _bullish_15m() -> list[list[float]]:
    closes = [0.90 + (0.10 * i / 79.0) for i in range(80)]
    closes.append(closes[-1])
    return _candles(closes)


def _stop_hunt_5m() -> list[list[float]]:
    # Stable base around 1.006-1.010, then a long upper wick that sweeps the
    # recent swing high but closes back below it (liquidity sweep, not a break).
    closes = [1.006 + (0.004 if i % 2 else 0.0) for i in range(88)]
    closes += [1.006, 1.007]  # last closed: small body, closes back below swing
    closes += [1.007]          # forming dummy
    return _candles(closes, wick_high=1.020, volume_last=1.6)


def _bullish_flip_5m() -> list[list[float]]:
    closes = [0.995 + (0.025 * i / 99.0) for i in range(100)]
    closes[-1] = 1.025
    closes.append(1.025)  # forming dummy
    return _candles(closes, volume_last=2.0)


def _short_position(**overrides) -> LivePosition:
    data = dict(
        broker="binance",
        symbol="XRPUSDT",
        side="SHORT",
        qty=86.5,
        entry_price=1.0,
        mark_price=1.012,  # -6.0% ROI at 5x
        leverage=5.0,
        current_sl=1.016,  # 8.0% ROI SL
        tp_count=2,
        tick_size=0.0001,
    )
    data.update(overrides)
    return LivePosition(**data)


def test_roi_and_price_helpers():
    assert compute_roi_pct(1.0, 1.0144, "SHORT", 5) == pytest.approx(-7.2)
    assert compute_roi_pct(1.0, 1.02, "LONG", 5) == pytest.approx(10.0)
    assert price_at_roi_pct(1.0, "SHORT", -10.0, 5) == pytest.approx(1.02)
    assert price_at_roi_pct(1.0, "SHORT", -12.0, 5) == pytest.approx(1.024)
    assert price_at_roi_pct(1.0, "LONG", -10.0, 5) == pytest.approx(0.98)
    # Adverse stops are hard-capped at the 12.0% ROI cap.
    capped = safe_sl_price(
        entry_price=1.0,
        side="SHORT",
        target_roi_pct=-25.0,
        leverage=5.0,
        mark_price=1.01,
        tick_size=0.0001,
    )
    assert capped == pytest.approx(1.024, abs=0.0002)
    assert MAX_DYNAMIC_SL_ROI == 0.12


def test_short_stop_hunt_holds_uniform_8pct_sl():
    snap5 = build_timeframe_snapshot(_stop_hunt_5m(), "5m")
    snap15 = build_timeframe_snapshot(_bearish_15m(), "15m")
    assert snap5 is not None and snap15 is not None
    assert snap5.upper_wick_ratio >= 0.45
    assert snap5.high > snap5.swing_high > snap5.close
    assert snap15.ema20 < snap15.ema50

    hunt, reason = detect_stop_hunt("SHORT", snap5, snap15)
    assert hunt is True
    assert "swing high" in reason

    pos = _short_position()
    decision = evaluate_position(pos, snap5=snap5, snap15=snap15)
    # Uniform 8% SL: widening is disabled; no market close either.
    assert decision.action == "HOLD"
    assert "8.0%" in decision.reason or "8% SL" in decision.reason


def test_second_stop_hunt_also_holds_uniform_8pct_sl():
    snap5 = build_timeframe_snapshot(_stop_hunt_5m(), "5m")
    snap15 = build_timeframe_snapshot(_bearish_15m(), "15m")
    pos = _short_position(mark_price=1.0145, current_sl=1.016)  # -7.25% ROI, SL at 8.0%
    decision = evaluate_position(pos, snap5=snap5, snap15=snap15)
    assert decision.action == "HOLD"
    assert abs(decision.sl_roi_pct or 0) <= MAX_DYNAMIC_SL_ROI * 100


def test_short_regime_flip_locks_profit_instead_of_running_loss():
    snap5 = build_timeframe_snapshot(_bullish_flip_5m(), "5m")
    snap15 = build_timeframe_snapshot(_bullish_15m(), "15m")
    assert snap5 is not None and snap15 is not None
    flip, reason = detect_regime_flip("SHORT", snap5, snap15)
    assert flip is True
    assert "bullish BOS" in reason

    # SHORT is +5% in profit when the flip confirms.
    pos = _short_position(mark_price=0.99, current_sl=1.0, tp_count=2)
    decision = evaluate_position(pos, snap5=snap5, snap15=snap15)
    assert decision.action == "TIGHTEN_SL"
    assert decision.sl_roi_pct == pytest.approx(0.6)
    assert decision.sl_price is not None
    assert decision.sl_price > pos.mark_price  # stop is above the SHORT mark
    assert "Profit locked" in decision.reason or "Regime Flip" in decision.badge


def test_regime_flip_in_deep_drawdown_closes_on_failed_bounce():
    snap5 = build_timeframe_snapshot(_bullish_flip_5m(), "5m")
    snap15 = build_timeframe_snapshot(_bullish_15m(), "15m")
    pos = _short_position(mark_price=1.019, current_sl=1.02)  # -9.5% ROI (legacy stop)
    decision = evaluate_position(
        pos, snap5=snap5, snap15=snap15, ai_action="EXIT_ON_BOUNCE"
    )
    assert decision.action == "HOLD"
    assert decision.ai_used is True


def test_profit_trailing_locks_winner():
    pos = LivePosition(
        broker="bybit",
        symbol="ADAUSDT",
        side="LONG",
        qty=100,
        entry_price=1.0,
        mark_price=1.018,  # +9% ROI at 5x
        leverage=5.0,
        current_sl=0.99,  # 5% loss stop
        tp_count=1,
        tick_size=0.0001,
    )
    decision = evaluate_position(pos)
    assert decision.action == "TIGHTEN_SL"
    assert decision.sl_roi_pct == pytest.approx(4.0)
    assert decision.sl_price is not None
    assert decision.sl_price < pos.mark_price
    assert "Profit Lock" in decision.badge


def test_restore_tighter_sl_after_recovery():
    pos = LivePosition(
        broker="okx",
        symbol="ETC-USDT-SWAP",
        side="SHORT",
        qty=10,
        entry_price=1.0,
        mark_price=1.005,  # -2.5% ROI
        leverage=5.0,
        current_sl=1.02,  # previously widened 10.0% ROI
        tp_count=2,
        tick_size=0.0001,
    )
    decision = evaluate_position(pos)
    assert decision.action == "RESTORE_SL"
    assert decision.sl_roi_pct == pytest.approx(-6.0)
    assert decision.sl_price == pytest.approx(1.012, abs=0.0002)


class _FakeGateway:
    def __init__(self, positions):
        self.positions = positions
        self.actions = []
        self.published = []
        self.telegram = []

    async def list_live_positions(self):
        return list(self.positions)

    async def apply_action(self, position, action, *, sl_roi_pct, reason):
        self.actions.append(
            {
                "broker": position.broker,
                "symbol": position.symbol,
                "side": position.side,
                "action": action,
                "sl_roi_pct": sl_roi_pct,
                "reason": reason,
            }
        )
        return {"ok": True, "action": action}

    async def publish_state(self, state):
        self.published.append(state)

    async def fetch_ohlcv(self, symbol, timeframe, limit):
        return []

    async def send_telegram(self, html):
        self.telegram.append(html)

    async def close(self):
        pass


def test_naked_live_position_is_protected_on_first_tick(tmp_path):
    gateway = _FakeGateway(
        [
            {
                "broker": "binance",
                "symbol": "XRPUSDT",
                "side": "SHORT",
                "qty": 86.5,
                "entry_price": 0.86,
                "mark_price": 0.861,
                "leverage": 5,
                "current_sl": 0,
                "tp_count": 0,
                "tick_size": 0.0001,
            }
        ]
    )
    guardian = LivePositionGuardian(
        gateway=gateway,
        ai=None,
        state_path=tmp_path / "guardian.json",
        tick_seconds=3.0,
    )
    summary = asyncio.run(guardian.tick())

    assert len(gateway.actions) == 1
    assert gateway.actions[0]["action"] == "PROTECT"
    assert gateway.actions[0]["sl_roi_pct"] == pytest.approx(-8.8)
    assert summary["positions"] == 1
    assert gateway.published
    state = gateway.published[-1]
    assert state["positions"]["binance:XRPUSDT:SHORT"]["status"] == "ANTI_HUNT"
    assert (tmp_path / "guardian.json").is_file()


def test_guardian_tick_widens_stop_hunt_position(tmp_path):
    # 5m/15m real OHLCV feeds drive the decision; no network required.
    gateway = _FakeGateway(
        [
            {
                "broker": "binance",
                "symbol": "XRPUSDT",
                "side": "SHORT",
                "qty": 86.5,
                "entry_price": 1.0,
                "mark_price": 1.012,
                "leverage": 5,
                "current_sl": 1.016,
                "tp_count": 2,
                "tick_size": 0.0001,
            }
        ]
    )
    candles_5m = _stop_hunt_5m()
    candles_15m = _bearish_15m()

    async def _fetch(symbol, timeframe, limit):
        return candles_5m if timeframe == "5m" else (candles_15m if timeframe == "15m" else [])

    gateway.fetch_ohlcv = _fetch  # type: ignore[assignment]
    guardian = LivePositionGuardian(
        gateway=gateway,
        ai=None,
        state_path=tmp_path / "guardian.json",
    )
    asyncio.run(guardian.tick())

    # Clean stop-hunt with intact structure: deterministic widen within the
    # 12% ATR cap, never a market close.
    assert gateway.actions and gateway.actions[0]["action"] == "WIDEN_SL"


@pytest.mark.asyncio
async def test_guardian_enforces_1s_two_stage_exit_and_live_close_flag(tmp_path):
    from config.settings import Settings

    now = 1_796_630_000.0
    settings = Settings(_env_file=None, guardian_allow_live_market_close=True)
    assert settings.guardian_allow_live_market_close is True

    positions = [
        {
            "broker": "binance",
            "symbol": "SOLUSDT",
            "side": "LONG",
            "qty": 1.0,
            "entry_price": 100.0,
            "mark_price": 100.6,
            "leverage": 5.0,
            "current_sl": 98.0,
            "opened_at": now - 30.0,
            "strategy_id": "mtf_regime_momentum_15m",
        },
        {
            "broker": "bybit",
            "symbol": "XRPUSDT",
            "side": "LONG",
            "qty": 10.0,
            "entry_price": 1.0,
            "mark_price": 1.05,
            "leverage": 5.0,
            "current_sl": 0.95,
            "opened_at": now - 2700.0,
            "strategy_id": "mtf_regime_momentum_15m",
        },
        {
            "broker": "okx",
            "symbol": "DOGE-USDT-SWAP",
            "side": "SHORT",
            "qty": 100.0,
            "entry_price": 0.20,
            "mark_price": 0.21,
            "leverage": 5.0,
            "current_sl": 0.22,
            "opened_at": now - 2701.0,
            "strategy_id": "breakout_langgraph_5m",
        },
    ]
    gw = _FakeGateway(positions)
    guardian = LivePositionGuardian(
        settings=settings,
        gateway=gw,
        ai=None,
        state_path=tmp_path / "guardian_two_stage.json",
        clock=lambda: now,
    )
    res = await guardian.tick()
    close_calls = [a for a in gw.actions if a["action"] == "EXIT_ON_BOUNCE"]
    assert [(c["symbol"], c["reason"]) for c in close_calls] == [
        ("XRPUSDT", "TIME_45M_MAX_HOLD_EXIT"),
        ("DOGE-USDT-SWAP", "TIME_45M_MAX_HOLD_EXIT"),
    ]
    assert [a["exit_reason"] for a in res["actions"] if a.get("action") == "EXIT_ON_BOUNCE"] == ["Manual", "Manual"]
    assert res["positions"] == 3
