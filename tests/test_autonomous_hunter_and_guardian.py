"""Tests for the always-on hunter and the active regime-flip cutter."""
from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

from config.settings import Settings
from graph.guardian_graph import GuardianGraphRunner
from services.opportunity_hunter import OpportunityHunter
from services.roi_levels import compute_roi_levels

TF_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000}


@pytest.fixture(autouse=True)
def _pin_live_policy(monkeypatch):
    """Hermetic policy: tests assert the 8.8% SL / 8% TP1 / single-TP contract.

    The running self-improvement loop keeps rewriting
    ``data/live_strategy_policy.json`` (SL floor 0.092, dual TP), which would
    make these synthetic-candle assertions drift with live tuning.
    """
    from services import strategy_policy

    pinned = dict(strategy_policy.DEFAULT_POLICY)
    pinned.update(
        {
            "sl_atr_multiplier": 1.8,
            "sl_roi_min": 0.088,
            "sl_roi_max": 0.088,
            "single_tp_only": True,
            "tp1_roi": 0.08,
            "tp2_roi": 0.12,
            "post_close_symbol_cooldown_minutes": 15,
        }
    )
    monkeypatch.setattr(strategy_policy, "load_policy", lambda force=False: pinned)
    monkeypatch.setattr(
        strategy_policy,
        "policy_get",
        lambda key, default=None: pinned.get(key, default),
    )
    yield



def _candles(
    closes: list[float],
    timeframe: str,
    *,
    last_volume: float = 100.0,
    bullish_last: bool = False,
    bearish_last: bool = False,
    wick_low: bool = False,
) -> list[list[float]]:
    tf = TF_MS[timeframe]
    rows: list[list[float]] = []
    for idx, close in enumerate(closes):
        open_ = closes[idx - 1] if idx else close
        high = max(open_, close) * 1.001
        low = min(open_, close) * 0.999
        volume = last_volume if idx == len(closes) - 1 else 100.0
        if idx == len(closes) - 1:
            if bullish_last:
                open_ = close * 0.999
                high = max(high, close * 1.001)
                low = min(low, close * 0.998) if wick_low else low
            if bearish_last:
                open_ = close * 1.001
                high = max(high, close * 1.015)
            rows.append(
                [1_700_000_000_000 + idx * tf, open_, high, low, close, volume]
            )
        else:
            rows.append(
                [1_700_000_000_000 + idx * tf, open_, high, low, close, volume]
            )
    # Forming candle (dropped by the snapshot builder).
    rows.append(
        [
            1_700_000_000_000 + len(closes) * tf,
            closes[-1],
            closes[-1],
            closes[-1],
            closes[-1],
            100.0,
        ]
    )
    return rows


class _GuardianGateway:
    def __init__(self, candles: dict[str, list[list[float]]]):
        self.candles = candles
        self.actions: list[dict] = []
        self.telegram: list[str] = []

    async def fetch_ohlcv(self, symbol, timeframe, limit):
        return self.candles.get(timeframe, [])

    async def apply_action(self, position, action, *, sl_roi_pct, reason):
        self.actions.append(
            {
                "action": action,
                "sl_roi_pct": sl_roi_pct,
                "reason": reason,
            }
        )
        return {
            "ok": True,
            "action": action,
            "new_sl": sl_roi_pct,
            "reason": reason,
        }

    async def send_telegram(self, html):
        self.telegram.append(html)

    async def publish_state(self, state):
        pass

    async def close(self):
        pass


def test_losing_position_facing_15m_regime_flip_is_held_exchange_sl_only():
    candles = {
        "5m": _candles([0.995 + i * 0.0002 for i in range(40)], "5m"),
        "15m": _candles([0.95 + i * 0.0016 for i in range(40)], "15m", last_volume=190),
        "1h": _candles([0.90 + i * 0.003 for i in range(40)], "1h"),
    }
    gateway = _GuardianGateway(candles)
    position = {
        "broker": "bybit",
        "symbol": "MNTUSDT",
        "side": "SHORT",
        "qty": 69.5,
        "entry_price": 1.0,
        "mark_price": 1.012,  # -6.0% ROI (>=5% early-flip threshold)
        "leverage": 5.0,
        "current_sl": 1.065,
        "tp_count": 2,
        "tick_size": 0.0001,
    }

    async def _run():
        runner = GuardianGraphRunner(
            gateway=gateway, ai_enabled=False, use_memory=True, state_path=None
        )
        try:
            return await runner.ainvoke({"position": position})
        finally:
            await runner.close()

    result = asyncio.run(_run())
    # No market close: a confirmed flip tightens the exchange SL to 6.5% ROI.
    assert result["action"] == "TIGHTEN_LOSS_SL"
    assert result["executed"] is True
    assert gateway.actions and gateway.actions[0]["action"] == "TIGHTEN_SL"


def _hunter_market_data() -> dict[str, dict[str, list[list[float]]]]:
    breakout = [100 + i * 0.15 for i in range(40)]
    pullback = [100 + i * 0.30 for i in range(30)] + [
        109.0 - i * 0.12 for i in range(9)
    ] + [107.9]
    range_closes = [100 + 0.4 * math.sin(i * 1.1) for i in range(35)] + [
        99.7,
        99.5,
        99.3,
        99.1,
        98.9,
    ]
    htf = [100 + i * 0.20 for i in range(40)]
    out: dict[str, dict[str, list[list[float]]]] = {}
    for symbol, closes in (
        ("A/USDT:USDT", breakout),
        ("B/USDT:USDT", pullback),
        ("C/USDT:USDT", range_closes),
    ):
        # 5m bodies must dominate the ±0.1% synthetic wick padding or the
        # lightweight wick-chaos guard rejects every candle as heavy-wick.
        five = [closes[-1] - 15.6 + i * 0.40 for i in range(39)] + [closes[-1]]
        out[symbol] = {
            "5m": _candles(five, "5m", bullish_last=True, wick_low=True),
            "15m": _candles(closes, "15m", last_volume=190),
            "1h": _candles(htf, "1h"),
        }
    return out


class _HunterGateway:
    def __init__(self):
        self.last_balances = {}

    async def list_live_positions(self):
        return []


class _HunterMarket:
    def __init__(self, data):
        self.data = data

    async def fetch_ohlcv(self, symbol, timeframe, limit):
        return self.data[symbol][timeframe]


class _HunterUniverse:
    def __init__(self):
        self.candidates = [
            SimpleNamespace(
                exchange="binance",
                perp_ccxt="A/USDT:USDT",
                perp_ticker="AUSDT",
                market_cap_usd=1_000_000_000.0,
            ),
            SimpleNamespace(
                exchange="bybit",
                perp_ccxt="B/USDT:USDT",
                perp_ticker="BUSDT",
                market_cap_usd=1_000_000_000.0,
            ),
            SimpleNamespace(
                exchange="okx",
                perp_ccxt="C/USDT:USDT",
                perp_ticker="CUSDT",
                market_cap_usd=1_000_000_000.0,
            ),
        ]

    async def get_eligible_perpetual_coins(self, **kwargs):
        return self.candidates


def test_flat_hunter_detects_breakout_pullback_and_range_and_dispatches():
    captured: list[dict] = []

    async def _executor(candidate, signal, market_data):
        from services.market_structure import atr_calibrated_levels

        levels = atr_calibrated_levels(
            entry_price=signal.entry_price,
            direction=signal.direction,
            atr_pct_15m=float(getattr(market_data, "atr_pct_15m", 0.0) or 0.0),
            leverage=5.0,
        )
        captured.append(
            {
                "broker": candidate.exchange,
                "setup": signal.setup_type,
                "direction": signal.direction,
                "entry": signal.entry_price,
                "sl": signal.stop_loss,
                "tp1": signal.take_profit_1,
                "tp2": signal.take_profit_2,
                "expected_sl": levels.sl_price,
                "expected_tp1": levels.tp1_price,
                "expected_tp2": levels.tp2_price,
            }
        )
        return {"ok": True}

    async def _run():
        hunter = OpportunityHunter(
            settings=Settings(
                _env_file=None,
                target_positions_per_broker=1,
                hunter_tick_seconds=15.0,
            ),
            gateway=_HunterGateway(),
            market_service=_HunterMarket(_hunter_market_data()),
            universe_service=_HunterUniverse(),
            executor=_executor,
            state_path=None,
        )
        try:
            return await hunter.tick(), hunter
        finally:
            await hunter.stop()

    result, hunter = asyncio.run(_run())
    assert result["action"] == "OPENED_3"
    assert result["regimes"] == {"Breakout": 1, "Pullback": 1, "Range": 1}
    assert "- Current State: ACTIVE_POSITIONS: 3" in result["supervisor_log"]
    assert "- Action Taken: ORDER_EXECUTED" in result["supervisor_log"]
    assert "- Execution Details:" in result["supervisor_log"]
    assert "- Next Loop Trigger:" in result["supervisor_log"]
    assert {item["setup"] for item in captured} == {
        "hunter_breakout",
        "hunter_pullback",
        "hunter_range",
    }
    for item in captured:
        assert item["sl"] == pytest.approx(item["expected_sl"], rel=1e-6)
        assert item["tp1"] == pytest.approx(item["expected_tp1"], rel=1e-6)
        assert item["tp2"] == pytest.approx(item["expected_tp2"], rel=1e-6)
    assert "Open=0" in hunter.heartbeat_line()
    assert "Breakout:1" in hunter.heartbeat_line()
    assert "Pullback:1" in hunter.heartbeat_line()
    assert "Range:1" in hunter.heartbeat_line()


def test_flat_aggressive_5m_fallback_deploys_when_15m_has_no_setup():
    # Choppy 15m (no Breakout/Pullback/Range) but clean 5m micro-trend breakout.
    flat_15m = [100.0 + (0.05 if i % 2 else -0.05) for i in range(40)]
    uptrend_5m = [100.0 + i * 0.40 for i in range(40)]
    data = {
        "A/USDT:USDT": {
            "5m": _candles(uptrend_5m, "5m", last_volume=180, bullish_last=True),
            "15m": _candles(flat_15m, "15m", last_volume=90),
            "1h": _candles(flat_15m, "1h", last_volume=90),
        }
    }
    executed = []

    async def _executor(candidate, signal, market_data):
        executed.append((candidate.perp_ticker, signal.setup_type, signal.direction))
        return {"ok": True, "order_id": "ord-5m-1"}

    class _SingleUniverse:
        async def get_eligible_perpetual_coins(self, **kwargs):
            return [
                SimpleNamespace(
                    exchange="binance",
                    perp_ccxt="A/USDT:USDT",
                    perp_ticker="AUSDT",
                    market_cap_usd=1_000_000_000.0,
                )
            ]

    async def _run():
        hunter = OpportunityHunter(
            settings=Settings(
                _env_file=None,
                target_positions_per_broker=1,
                hunter_tick_seconds=15.0,
            ),
            gateway=_HunterGateway(),
            market_service=_HunterMarket(data),
            universe_service=_SingleUniverse(),
            executor=_executor,
            state_path=None,
        )
        try:
            return await hunter.tick()
        finally:
            await hunter.stop()

    result = asyncio.run(_run())
    assert result["action"] == "OPENED_1"
    # The flat 15m must never stall a flat book: a clean 5m trend deploys
    # through whichever deterministic path wins (5m micro-trend fallback,
    # bidirectional ACTIVE_LIVE_AND_DEMO breakout, brain range or pullback).
    assert executed and executed[0][2] == "long"
    assert executed[0][1] in {
        "hunter_breakout",
        "hunter_pullback",
        "hunter_range",
        "hunter_microtrend5m",
    }
    assert "ORDER_EXECUTED" in result["supervisor_log"]


def test_margin_mode_failure_aborts_symbol_and_moves_to_next_asset():
    data = _hunter_market_data()
    # Both A and B on binance: A fails with ISOLATED_MARGIN_REQUIRED, B succeeds.
    calls = []

    async def _executor(candidate, signal, market_data):
        calls.append(candidate.perp_ticker)
        if candidate.perp_ticker == "AUSDT":
            return {"ok": False, "error": "ISOLATED_MARGIN_REQUIRED: cross margin forbidden"}
        return {"ok": True, "order_id": "ord-b-ok"}

    class _TwoBinanceUniverse:
        async def get_eligible_perpetual_coins(self, **kwargs):
            return [
                SimpleNamespace(
                    exchange="binance",
                    perp_ccxt="A/USDT:USDT",
                    perp_ticker="AUSDT",
                    market_cap_usd=1_000_000_000.0,
                ),
                SimpleNamespace(
                    exchange="binance",
                    perp_ccxt="B/USDT:USDT",
                    perp_ticker="BUSDT",
                    market_cap_usd=1_000_000_000.0,
                ),
            ]

    async def _run():
        hunter = OpportunityHunter(
            settings=Settings(
                _env_file=None,
                target_positions_per_broker=1,
                hunter_tick_seconds=15.0,
            ),
            gateway=_HunterGateway(),
            market_service=_HunterMarket(data),
            universe_service=_TwoBinanceUniverse(),
            executor=_executor,
            state_path=None,
        )
        try:
            return await hunter.tick()
        finally:
            await hunter.stop()

    result = asyncio.run(_run())
    # AUSDT must NOT be retried after ISOLATED_MARGIN_REQUIRED; BUSDT must be executed next.
    assert calls.count("AUSDT") == 1
    assert "BUSDT" in calls
    assert result["action"] == "OPENED_1"
    assert result["opened"][0]["symbol"] == "BUSDT"


def test_watchdog_restarts_a_hung_scan_tick():
    class HangingHunter(OpportunityHunter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        async def tick(self):
            self.calls += 1
            if self.calls == 1:
                await asyncio.sleep(10)
            self._open_count = 0
            self._last_action = "TEST_OK"
            return {}

    async def _run():
        hunter = HangingHunter(
            settings=Settings(_env_file=None),
            gateway=_HunterGateway(),
            market_service=_HunterMarket(_hunter_market_data()),
            universe_service=_HunterUniverse(),
            tick_seconds=0.01,
            watchdog_seconds=0.05,
            max_tick_seconds=0.10,
            heartbeat_seconds=100,
            state_path=None,
        )
        await hunter.start()
        try:
            await asyncio.sleep(0.6)
            return hunter
        finally:
            await hunter.stop()

    hunter = asyncio.run(_run())
    assert hunter.restarts >= 1
    assert hunter.calls >= 2


def test_watchdog_survives_scan_exceptions():
    class FlakyHunter(OpportunityHunter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        async def tick(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient scan failure")
            self._last_action = "RECOVERED"
            return {}

    async def _run():
        hunter = FlakyHunter(
            settings=Settings(_env_file=None),
            gateway=_HunterGateway(),
            market_service=_HunterMarket(_hunter_market_data()),
            universe_service=_HunterUniverse(),
            tick_seconds=0.01,
            watchdog_seconds=0.05,
            max_tick_seconds=1.0,
            heartbeat_seconds=100,
            state_path=None,
        )
        await hunter.start()
        try:
            await asyncio.sleep(0.55)
            return hunter
        finally:
            await hunter.stop()

    hunter = asyncio.run(_run())
    assert hunter.calls >= 2
