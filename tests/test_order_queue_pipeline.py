"""Tests for the deterministic order_list producer / position_checker consumer.

Covers:
- ``vibte:order_list_queue`` is populated deterministically with LLM offline
  (TimeoutError / ConnectionError / HTTP 500 / invalid JSON).
- Same-symbol re-publish replaces the entry; stale entries expire.
- ``position_checker`` pops the top order, re-anchors entry/SL/TP to the live
  market price, dispatches a market entry and closes at 60s.
- A2A escalation fires after repeated unrecoverable failures and no-ops
  without endpoints.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from config.settings import Settings
from services.a2a_escalator import A2AEscalator, reset_a2a_escalator
from services.order_list_producer import OrderListProducer, reset_order_list_producer
from services.order_list_queue import OrderListQueue
from services.position_checker import PositionChecker, reset_position_checker

pytestmark = pytest.mark.asyncio


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        order_list_enabled=True,
        order_list_refresh_seconds=0.0,
        order_list_ttl_seconds=45.0,
        order_list_max_depth=10,
        order_list_min_rvol=1.0,
        order_list_max_spread_pct=0.01,
        order_list_min_margin_usdt=2.5,
        order_list_max_margin_usdt=10.0,
        order_list_min_notional_usdt=10.0,
        order_list_eval_limit=8,
        order_list_scan_concurrency=4,
        order_list_llm_timeout_seconds=0.05,
        position_checker_enabled=True,
        position_checker_entry_cooldown_seconds=0.0,
        position_checker_max_dispatch_attempts=1,
        position_checker_llm_timeout_seconds=0.05,
        position_checker_require_market_cap=False,
        guardian_max_hold_seconds=60.0,
        dry_run=False,
    )


def _signal(symbol: str = "SOLUSDT", direction: str = "long") -> Any:
    from models.state import BreakoutSignal

    return BreakoutSignal(
        symbol=symbol,
        direction=direction,
        entry_price=100.0,
        breakout_price=100.0,
        breakout_strength=1.2,
        volume_ratio=1.4,
        atr=0.5,
        atr_pct=0.005,
        stop_loss=96.5,
        take_profit=105.5,
        risk_reward=1.3,
        donchian_high=100.0,
        donchian_low=90.0,
        confirmed=True,
        breakout_detected_at=time.time(),
    )


def _market_data(symbol: str = "SOLUSDT") -> Any:
    from models.state import MarketData

    return MarketData(
        symbol=symbol,
        timeframe="15m",
        ohlcv=[],
        current_price=100.0,
        atr=0.5,
        atr_pct=0.005,
        volume_avg_20=1000.0,
        volume_current=1400.0,
        donchian_high=100.0,
        donchian_low=90.0,
        donchian_mid=95.0,
        ema_20=99.0,
        ema_50=97.0,
        rsi=58.0,
        adx=30.0,
        bias_15m_trend="bullish",
        closed_candle_close_15m=100.5,
        ema_20_15m=99.0,
        ema_50_15m=97.0,
    )


class _FakeHunter:
    def __init__(self) -> None:
        self.gateway = SimpleNamespace(
            last_balances={"binance": {"available": 200.0, "equity": 250.0}},
            last_snapshot={},
        )
        self.executed: list[dict[str, Any]] = []
        self.fail_dispatch = False

    async def _eligible_candidates(self) -> list[Any]:
        return [
            SimpleNamespace(
                perp_ticker="SOLUSDT",
                perp_ccxt="SOL/USDT:USDT",
                exchange="binance",
                market_cap_usd=1e9,
            ),
            SimpleNamespace(
                perp_ticker="DOGEUSDT",
                perp_ccxt="DOGE/USDT:USDT",
                exchange="bybit",
                market_cap_usd=1e9,
            ),
        ]

    async def evaluate_candidate(self, cand: Any, *, aggressive_flat: bool = False):
        return ("Breakout", _signal(), _market_data(), 4.2)

    async def get_market_service(self):
        return _FakeMarketService()

    async def _execute_with_retry(self, candidate, signal, market_data, *, is_flat=False):
        self.executed.append(
            {
                "symbol": getattr(candidate, "perp_ticker", ""),
                "broker": getattr(candidate, "exchange", ""),
                "entry": float(signal.entry_price),
                "sl": float(signal.stop_loss),
                "tp": float(signal.take_profit_1 or signal.take_profit),
                "side": str(signal.direction),
            }
        )
        if self.fail_dispatch:
            return {"ok": False, "error": "insufficient_balance"}
        return {"ok": True, "status": "executed", "entry_price": signal.entry_price}

    def _target_per_broker(self, broker: str) -> int:
        return 2


class _FakeMarketService:
    async def fetch_last_price(self, symbol: str, exchange_id: str | None = None) -> float:
        return 123.45

    async def fetch_spread_pct(self, symbol: str, market_type: str = "futures"):
        return 0.0004


class _FakeGateway:
    def __init__(self) -> None:
        self.positions: list[dict[str, Any]] = []
        self.closes: list[dict[str, Any]] = []

    async def list_live_positions(self):
        return [dict(p) for p in self.positions]

    async def apply_action(self, position, action, *, sl_roi_pct, reason, **kw):
        self.closes.append(
            {"symbol": position.symbol, "broker": position.broker, "action": action}
        )
        self.positions = [
            p for p in self.positions if p.get("symbol") != position.symbol
        ]
        return {"ok": True, "action": action, "closed": True}


class _FailingLLM:
    def __init__(self, exc: Exception | None = None, bad_json: bool = False) -> None:
        self.exc = exc or asyncio.TimeoutError("llm timeout")
        self.bad_json = bad_json

    async def ainvoke(self, messages):
        if self.bad_json:
            return SimpleNamespace(content="not json at all")
        raise self.exc


@pytest.fixture(autouse=True)
def _reset_singletons():
    reset_order_list_producer()
    reset_position_checker()
    reset_a2a_escalator()
    yield
    reset_order_list_producer()
    reset_position_checker()
    reset_a2a_escalator()


async def test_producer_fills_queue_with_llm_offline(tmp_path):
    """Tier 1 must keep the queue populated for every LLM failure mode."""
    hunter = _FakeHunter()
    queue = OrderListQueue(settings=_settings(tmp_path), use_memory=True)
    for llm in (
        _FailingLLM(asyncio.TimeoutError("t")),
        _FailingLLM(ConnectionError("c")),
        _FailingLLM(SimpleNamespace(status_code=500, message="boom")),
        _FailingLLM(bad_json=True),
    ):
        producer = OrderListProducer(
            settings=_settings(tmp_path),
            hunter=hunter,
            market_service=_FakeMarketService(),
            queue=queue,
            llm=llm,
            state_path=tmp_path / "order_list_state.json",
        )
        result = await producer.refresh(force=True)
        assert result["status"] == "READY"
        assert result["llm_status"] == "bypassed"
        assert result["depth"] >= 1
        assert result["orders"], "deterministic queue must survive LLM outages"
        top = result["orders"][0]
        assert top["symbol"] in {"SOLUSDT", "DOGEUSDT"}
        assert top["side"] in {"LONG", "SHORT"}
        assert top["margin_usdt"] * top["leverage"] >= 10.0
        assert top["strategy"] and top["strategy_detail"]


async def test_queue_replaces_duplicate_and_expires_stale(tmp_path):
    settings = _settings(tmp_path)
    queue = OrderListQueue(settings=settings, use_memory=True)
    order = {
        "symbol": "SOLUSDT",
        "broker": "binance",
        "side": "LONG",
        "conviction": 70.0,
        "created_at": 1000.0,
        "expires_at": 1045.0,
    }
    await queue.put(order, now_ts=1000.0)
    await queue.put({**order, "conviction": 90.0, "entry": 101.0}, now_ts=1010.0)
    snapshot = await queue.snapshot(now_ts=1011.0)
    assert len(snapshot) == 1, "same-symbol re-publish must replace, not duplicate"
    assert snapshot[0]["conviction"] == 90.0
    assert (await queue.pop_top(now_ts=1046.0)) is None, "stale entries must expire"


async def test_checker_pops_reprices_and_opens(tmp_path, monkeypatch):
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "false")
    settings = _settings(tmp_path)
    hunter = _FakeHunter()
    queue = OrderListQueue(settings=settings, use_memory=True)
    producer = OrderListProducer(
        settings=settings,
        hunter=hunter,
        market_service=_FakeMarketService(),
        queue=queue,
        llm=_FailingLLM(),
        state_path=tmp_path / "order_list_state.json",
    )
    await producer.refresh(force=True)

    gateway = _FakeGateway()
    checker = PositionChecker(
        settings=settings,
        gateway=gateway,
        hunter=hunter,
        market_service=_FakeMarketService(),
        queue=queue,
        llm=_FailingLLM(),
        state_path=tmp_path / "checker_state.json",
    )
    payload = await checker.check(trigger="test")
    assert payload["action"] == "QUEUE_MARKET_ENTRY"
    assert payload["llm_recovery"] == "not_needed"
    assert hunter.executed, "market entry must dispatch"
    executed = hunter.executed[0]
    # Re-anchored to the live market price, SL/TP recomputed around it.
    assert executed["entry"] == pytest.approx(123.45)
    assert executed["sl"] < executed["entry"] < executed["tp"]
    assert payload["opened"][0]["symbol"] == "SOLUSDT"


async def test_checker_closes_position_at_60s(tmp_path):
    settings = _settings(tmp_path)
    now = time.time()
    gateway = _FakeGateway()
    gateway.positions = [
        {
            "broker": "binance",
            "symbol": "ETHUSDT",
            "side": "LONG",
            "strategy": "parallel_scalp_node",
            "qty": 0.1,
            "entry_price": 3000.0,
            "mark_price": 3030.0,
            "leverage": 5,
            "opened_at": now - 61.0,
        }
    ]
    checker = PositionChecker(
        settings=settings,
        gateway=gateway,
        hunter=_FakeHunter(),
        market_service=_FakeMarketService(),
        queue=OrderListQueue(settings=settings, use_memory=True),
        llm=_FailingLLM(),
        state_path=tmp_path / "checker_state.json",
    )
    payload = await checker.check(trigger="test")
    assert payload["closed_60s"] == 1
    assert gateway.closes and gateway.closes[0]["symbol"] == "ETHUSDT"
    assert payload["closed"][0]["held_sec"] >= 60


async def test_checker_holds_unprofitable_until_safety_max(tmp_path):
    settings = _settings(tmp_path)
    now = time.time()
    gateway = _FakeGateway()
    gateway.positions = [
        {
            "broker": "binance",
            "symbol": "ETHUSDT",
            "side": "LONG",
            "strategy": "parallel_scalp_node",
            "qty": 0.1,
            "entry_price": 3000.0,
            "mark_price": 2970.0,
            "leverage": 5,
            "opened_at": now - 25.0,
        }
    ]
    checker = PositionChecker(
        settings=settings,
        gateway=gateway,
        hunter=_FakeHunter(),
        market_service=_FakeMarketService(),
        queue=OrderListQueue(settings=settings, use_memory=True),
        llm=_FailingLLM(),
        state_path=tmp_path / "checker_state.json",
    )
    payload = await checker.check(trigger="test")
    assert payload["closed_60s"] == 0
    assert not gateway.closes, "negative position past 10s must be held until 60s"

    gateway.positions[0]["opened_at"] = now - 31.0
    payload = await checker.check(trigger="test")
    assert payload["closed_60s"] == 1
    assert payload["closed"][0]["reason"] == "TIME_30S_UNCONDITIONAL_EXIT"
    assert payload["closed"][0]["exit_reason"] == "Manual"


class _FakeLiveMarketService:
    """Synthetic 1m/5m trend so the zero-idle live scan has candidates."""

    def __init__(self, down_symbols: set[str] | None = None) -> None:
        self.price = 200.0
        self.down_symbols = {str(s).upper() for s in (down_symbols or set())}

    async def fetch_ohlcv(self, symbol, timeframe, limit=80, exchange_id=None):
        down = str(symbol).upper() in self.down_symbols
        step = 0.05 if timeframe == "1m" else 0.03
        if down:
            step = -step
        base = 200.0 if down else 100.0
        noise = (0.0, 0.20, -0.15, 0.10)
        rows = []
        for idx in range(80):
            close = base + idx * step + noise[idx % len(noise)]
            rows.append(
                [
                    idx * 60_000,
                    close + 0.01 if down else close - 0.01,
                    close + 0.02,
                    close - 0.02,
                    close,
                    1_000.0 + (idx % 5) * 50.0,
                ]
            )
        self.price = rows[-1][4]
        return rows

    async def fetch_spread_pct(self, symbol, market_type="futures"):
        return 0.0004

    async def fetch_last_price(self, symbol, exchange_id=None):
        return self.price


class _FakeWebhook:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_signal(self, payload):
        self.sent.append(dict(payload))
        return {
            "success": True,
            "status_code": 200,
            "response": {"status": "ok", "entry": payload.get("entry")},
        }


async def test_zero_idle_direct_live_scan_fills_target(tmp_path, monkeypatch):
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "false")
    settings = _settings(tmp_path)
    settings.position_checker_target_positions = 3
    settings.position_checker_live_universe = "SOLUSDT,ETHUSDT,XRPUSDT"
    settings.position_checker_min_rvol = 0.70
    settings.position_checker_max_spread_pct = 0.0015
    settings.position_checker_entry_cooldown_seconds = 0.0
    settings.position_checker_max_entries_per_cycle = 3
    settings.position_checker_llm_timeout_seconds = 0.05
    gateway = _FakeGateway()
    gateway.last_balances = {
        "binance": {"available": 100.0, "equity": 100.0},
        "bybit": {"available": 100.0, "equity": 100.0},
        "okx": {"available": 100.0, "equity": 100.0},
    }
    webhook = _FakeWebhook()
    checker = PositionChecker(
        settings=settings,
        gateway=gateway,
        hunter=_FakeHunter(),
        market_service=_FakeLiveMarketService(down_symbols={"XRPUSDT"}),
        queue=OrderListQueue(settings=settings, use_memory=True),
        llm=_FailingLLM(asyncio.TimeoutError("llm timeout")),
        webhook_service=webhook,
        state_path=tmp_path / "checker_state.json",
    )
    payload = await checker.check(trigger="test", force_llm=True)
    assert payload["llm_selection"] == "deterministic"
    # Parallel mode fills up to target_positions across funded brokers.
    assert len(webhook.sent) == 3
    assert len(payload["opened"]) == 3
    assert {row["side"] for row in payload["opened"]} == {"LONG", "SHORT"}
    assert payload["opened"][0]["trigger"] == "direct_live_scan"
    assert len({row["broker"] for row in payload["opened"]}) >= 2
    top = webhook.sent[0]
    assert top["strategy"] == "POSITION_CHECKER"
    assert top["strategy_id"] == "POSITION_CHECKER"
    assert top["immediate_sync"] is True
    assert top["leverage"] == 5
    # Native TPs disabled: entry carries protective reduce-only SL only.
    assert float(top["stop_loss"]) > 0
    assert float(top["tp1"]) == 0.0
    assert float(top["tp2"]) == 0.0
    if top["side"] == "LONG":
        assert float(top["stop_loss"]) < float(top["entry"])
    assert top["backstop_only"] is True
    assert top["single_tp"] is False
    assert top["sl_roi_pct"] == 7.5
    assert top["tp1_roi_pct"] == 0.0
    assert top["breakout_candle_close"] > 0
    assert top["breakout_candle_close_ts"] > 0


async def test_llm_direct_selection_used_when_available(tmp_path, monkeypatch):
    monkeypatch.setenv("STRICT_TWO_STRATEGY_WHITELIST", "false")
    settings = _settings(tmp_path)
    settings.position_checker_target_positions = 2
    settings.position_checker_live_universe = "SOLUSDT,ETHUSDT"
    settings.position_checker_entry_cooldown_seconds = 0.0
    settings.position_checker_max_entries_per_cycle = 2
    settings.position_checker_llm_timeout_seconds = 0.5

    class _SelectingLLM:
        async def ainvoke(self, messages):
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "setups": [
                            {
                                "symbol": "ETHUSDT",
                                "side": "LONG",
                                "broker": "bybit",
                                "reason": "clean ema alignment",
                            }
                        ],
                        "reason": "one best setup",
                    }
                )
            )

    gateway = _FakeGateway()
    gateway.last_balances = {
        "binance": {"available": 100.0},
        "bybit": {"available": 100.0},
        "okx": {"available": 100.0},
    }
    webhook = _FakeWebhook()
    checker = PositionChecker(
        settings=settings,
        gateway=gateway,
        hunter=_FakeHunter(),
        market_service=_FakeLiveMarketService(),
        queue=OrderListQueue(settings=settings, use_memory=True),
        llm=_SelectingLLM(),
        webhook_service=webhook,
        state_path=tmp_path / "checker_state.json",
    )
    payload = await checker.check(trigger="test", force_llm=True)
    assert payload["llm_selection"] == "llm"
    assert len(webhook.sent) == 1
    assert webhook.sent[0]["symbol"] == "ETHUSDT"
    assert webhook.sent[0]["exchange"] == "bybit"


async def test_a2a_escalation_after_repeated_failures(tmp_path):
    settings = _settings(tmp_path)
    settings.position_checker_a2a_failure_threshold = 3
    hunter = _FakeHunter()
    hunter.fail_dispatch = True
    queue = OrderListQueue(settings=settings, use_memory=True)
    producer = OrderListProducer(
        settings=settings,
        hunter=hunter,
        market_service=_FakeMarketService(),
        queue=queue,
        llm=_FailingLLM(),
        state_path=tmp_path / "order_list_state.json",
    )
    await producer.refresh(force=True)

    escalations: list[dict[str, Any]] = []

    class _FakeA2A:
        async def escalate(self, context, *, force=False):
            escalations.append(dict(context))
            return {"sent": 1, "endpoints": [{"endpoint": "http://x", "ok": True}]}

    checker = PositionChecker(
        settings=settings,
        gateway=_FakeGateway(),
        hunter=hunter,
        market_service=_FakeMarketService(),
        queue=queue,
        llm=_FailingLLM(),
        a2a=_FakeA2A(),
        state_path=tmp_path / "checker_state.json",
    )
    for _ in range(3):
        await producer.refresh(force=True)  # keep the queue fed like the live loop
        payload = await checker.check(trigger="test")
    assert escalations, "repeated dispatch failures must escalate"
    ctx = escalations[0]
    assert ctx["error_code"] and ctx["repo_paths"] and "recent_logs" in ctx
    assert payload["a2a_escalated"] is True


async def test_a2a_escalator_noop_without_endpoints(tmp_path):
    escalator = A2AEscalator(
        settings=Settings(_env_file=None, a2a_agent_endpoints=""),
    )
    result = await escalator.escalate({"error_code": "test"})
    assert result["sent"] == 0
    assert result["skipped"] == "no_endpoints"
