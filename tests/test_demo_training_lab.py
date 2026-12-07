"""Unit tests for the 1:1 Live-Realistic 24/7 Demo Practice Lab -> Qdrant RAG -> Live Graduation pipeline."""
from __future__ import annotations

from types import SimpleNamespace
import time
from unittest.mock import AsyncMock

import pytest

from config.settings import Settings
from graph.self_improvement_graph import (
    SelfImprovementGraphRunner,
    evaluate_standby_recovery,
)
from services.demo_training_lab import (
    DEMO_LEVERAGE,
    DEMO_MARGIN_MODE,
    DEMO_MAX_MARGIN_USDT,
    DEMO_MAX_NOTIONAL_USDT,
    DEMO_MIN_MARGIN_USDT,
    DEMO_ORIGIN,
    DEMO_SIMULATED_EQUITY_USDT,
    DEMO_SYMBOL_COOLDOWN_SECONDS,
    DEMO_TP1_ROI,
    DemoTrainingLab,
    compute_1to1_demo_bracket,
    compute_atr_sl_roi,
    evaluate_demo_candidate,
)
from services.live_position_guardian import LivePositionGuardian
from services.qdrant_rag_memory import (
    LESSONS_COLLECTION,
    QdrantRAGMemory,
    TRADE_COLLECTION,
    _HashedEmbedder,
)
from services.strategy_policy import load_policy, save_policy
from services.webhook_service import WebhookService


def _trend_candles(start: float, step: float, count: int = 80, vol: float = 100.0) -> list[list[float]]:
    rows = []
    for i in range(count):
        c = start + i * step
        o = c - step * 0.5
        hi = max(o, c) * 1.004
        lo = min(o, c) * 0.996
        rows.append([1_700_000_000_000 + i * 300_000, o, hi, lo, c, vol])
    return rows


class _FakeQdrantClient:
    """In-memory Qdrant client for deterministic unit tests."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, SimpleNamespace]] = {}

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=n) for n in self.collections]
        )

    def create_collection(self, collection_name: str, vectors_config=None):
        self.collections.setdefault(collection_name, {})

    def upsert(self, collection_name: str, points: list, wait: bool = True):
        col = self.collections.setdefault(collection_name, {})
        for pt in points:
            col[str(pt.id)] = SimpleNamespace(
                id=str(pt.id), vector=pt.vector, payload=dict(pt.payload or {})
            )

    def count(self, collection_name: str, exact: bool = True):
        return SimpleNamespace(count=len(self.collections.get(collection_name, {})))

    def scroll(self, collection_name: str, scroll_filter=None, limit: int = 100, with_payload: bool = True):
        pts = list(self.collections.get(collection_name, {}).values())[:limit]
        return pts, None

    def query_points(self, collection_name: str, query=None, query_filter=None, limit: int = 8, with_payload: bool = True):
        pts = list(self.collections.get(collection_name, {}).values())
        if query_filter is not None and getattr(query_filter, "must", None):
            filtered = []
            for pt in pts:
                ok = True
                for cond in query_filter.must:
                    key = cond.key
                    expected = cond.match.value
                    if pt.payload.get(key) != expected:
                        ok = False
                        break
                if ok:
                    filtered.append(pt)
            pts = filtered
        return SimpleNamespace(points=pts[:limit])


def test_1to1_demo_bracket_enforces_exact_live_parameters():
    # Even if a caller passes oversized $25 margin or 20x leverage, 1:1 realism clamps it strictly.
    b = compute_1to1_demo_bracket(
        entry_price=100.0,
        side="SHORT",
        atr_pct_15m=1.1,
        leverage=20,
        margin_usdt=25.0,
    )
    assert DEMO_MIN_MARGIN_USDT <= b["margin_usdt"] <= DEMO_MAX_MARGIN_USDT
    assert b["margin_usdt"] == 4.2
    assert b["max_notional_usdt"] == 21.0
    assert b["leverage"] == DEMO_LEVERAGE == 5
    assert b["margin_mode"] == DEMO_MARGIN_MODE == "isolated"
    assert b["size_mode"] == "fixed_margin"
    assert 8.0 <= b["sl_roi_pct"] <= 12.0
    assert b["tp1_roi_pct"] == 12.0
    assert b["single_tp"] is True
    assert b["tp2"] == 0.0
    assert b["tp1_close_pct"] == 1.0
    assert b["tp2_close_pct"] == 0.0
    # ATR SL ROI clamping check
    assert compute_atr_sl_roi(0.2) == 0.08
    assert compute_atr_sl_roi(3.5) == 0.12


@pytest.mark.asyncio
async def test_demo_lab_opens_1to1_bidirectional_demo_trades_during_live_standby(tmp_path, monkeypatch):
    # Put LIVE policy strictly in CAPITAL_PROTECTION_STANDBY (LONG only)
    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    save_policy(
        {
            "strategy_mode": "CAPITAL_PROTECTION_STANDBY",
            "allowed_sides": ["LONG"],
            "max_margin_usdt": 4.2,
            "single_tp_only": True,
            "tp1_roi": 0.12,
            "post_close_symbol_cooldown_minutes": 30,
        }
    )

    # Bearish candles -> SHORT candidate even though LIVE only allows LONG!
    bear_1d = _trend_candles(120.0, -0.4, 40)
    bear_1h = _trend_candles(110.0, -0.2, 60)
    bear_15m = _trend_candles(105.0, -0.1, 80)
    bear_5m = _trend_candles(100.0, -0.05, 80)

    class _FakeMarket:
        async def fetch_ohlcv(self, symbol, tf, limit=80):
            return {"1d": bear_1d, "1h": bear_1h, "15m": bear_15m, "5m": bear_5m}[tf]

    class _FakeUniverse:
        async def get_candidates(self):
            return [
                SimpleNamespace(symbol="ETH/USDT:USDT"),
                SimpleNamespace(symbol="SOL/USDT:USDT"),
                SimpleNamespace(symbol="BNB/USDT:USDT"),
                SimpleNamespace(symbol="XRP/USDT:USDT"),
            ]

    class _FakeGateway:
        def __init__(self):
            self.live_called = False

        async def list_live_positions(self):
            self.live_called = True
            return []

        async def list_demo_positions(self):
            return []

    sent_payloads: list[tuple[str, dict]] = []

    settings = Settings(
        webhook_url="http://tv-webhook-receiver:8000/webhook/all-live",
        webhook_secret="test-secret",
        demo_training_lab_enabled=True,
        demo_simulated_equity_usdt=DEMO_SIMULATED_EQUITY_USDT,
        demo_max_total_open_positions=3,
        demo_max_open_positions_per_broker=2,
        demo_symbol_cooldown_seconds=DEMO_SYMBOL_COOLDOWN_SECONDS,
    )
    webhook = WebhookService(settings=settings)

    async def _fake_post(url, payload, headers):
        sent_payloads.append((url, dict(payload)))
        return SimpleNamespace(
            status_code=200,
            headers={"content-type": "application/json"},
            json=lambda: {"status": "ok"},
            text="ok",
        )

    webhook._post_with_retry = _fake_post  # type: ignore[method-assign]
    gw = _FakeGateway()
    lab = DemoTrainingLab(
        settings=settings,
        gateway=gw,
        market_service=_FakeMarket(),
        webhook_service=webhook,
        universe_service=_FakeUniverse(),
        state_path=tmp_path / "demo_state.json",
    )

    summary = await lab.tick()
    # Must NOT touch LIVE accounts
    assert gw.live_called is False
    # Must cap total concurrent DEMO positions at 3 (micro-account realism)
    assert len(summary["opened"]) == 3
    assert len(sent_payloads) == 3

    for url, payload in sent_payloads:
        assert url.endswith("/webhook/all")
        assert payload["mode"] == "DEMO"
        assert payload["origin"] == DEMO_ORIGIN
        assert payload["side"] == "SHORT"  # bidirectional practice even while LIVE blocks SHORT
        assert 5.0 <= payload["margin_usdt"] <= 6.0
        assert payload["max_notional_usdt"] <= 30.0
        assert payload["size_mode"] == "fixed_margin"
        assert payload["leverage"] == 5
        assert payload["margin_mode"] == "isolated"
        assert 8.0 <= payload["sl_roi_pct"] <= 12.0
        assert payload["tp1_roi_pct"] == 12.0
        assert payload["single_tp"] is True
        assert payload["tp2"] == 0

    # Verify 30m per-symbol cooldown is armed on opened symbols
    for row in summary["opened"]:
        assert lab.is_in_cooldown(row["symbol"]) is True


@pytest.mark.asyncio
async def test_guardian_manages_demo_positions_identically_to_live(tmp_path):
    """Guardian must apply >= +8% ROI profit-ratchet to DEMO positions with mode='demo'."""
    applied: list[dict] = []

    class _FakeGuardianGW:
        async def list_live_positions(self):
            return []

        async def list_demo_positions(self):
            return [
                {
                    "broker": "bybit",
                    "mode": "demo",
                    "symbol": "ETHUSDT",
                    "side": "LONG",
                    "qty": 0.01,
                    "entry_price": 3000.0,
                    "mark_price": 3054.0,  # +1.8% price * 5x = +9.0% ROI (>= +8% profit ratchet)
                    "leverage": 5.0,
                    "current_sl": 2952.0,  # -8% ROI SL
                    "tp_count": 1,
                    "tick_size": 0.1,
                    "opened_at": time.time() - 15.0,
                }
            ]

        async def fetch_ohlcv(self, symbol, tf, limit):
            return _trend_candles(3000.0, 0.5, 90)

        async def apply_action(self, position, action, *, sl_roi_pct, reason):
            applied.append(
                {
                    "mode": position.mode,
                    "broker": position.broker,
                    "symbol": position.symbol,
                    "action": action,
                    "sl_roi_pct": sl_roi_pct,
                }
            )
            return {"ok": True, "new_sl": 3018.0}

        async def publish_state(self, state):
            pass

        async def send_telegram(self, html):
            pass

        async def close(self):
            pass

    settings = Settings(demo_training_lab_enabled=True)
    guardian = LivePositionGuardian(
        settings=settings,
        gateway=_FakeGuardianGW(),
        ai=None,
        state_path=tmp_path / "guardian_state.json",
        use_memory_checkpointer=True,
    )
    await guardian.graph.start()
    summary = await guardian.tick()
    await guardian.stop()

    assert summary["positions"] == 1
    assert len(applied) == 1
    assert applied[0]["mode"] == "demo"
    assert applied[0]["action"] == "TIGHTEN_SL"
    assert applied[0]["sl_roi_pct"] >= 3.0


@pytest.mark.asyncio
async def test_demo_close_ingests_qdrant_weighted_rag_and_gates_live_graduation(tmp_path, monkeypatch):
    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    monkeypatch.setenv(
        "LLM_DIAGNOSIS_STATE_PATH", str(tmp_path / "llm_diag_state.json")
    )
    monkeypatch.setenv("QDRANT_RAG_ENABLED", "true")
    save_policy(
        {
            "strategy_mode": "CAPITAL_PROTECTION_STANDBY",
            "allowed_sides": ["LONG"],
            "max_margin_usdt": 4.2,
            "single_tp_only": True,
            "tp1_roi": 0.12,
            "post_close_symbol_cooldown_minutes": 30,
        }
    )

    fake_client = _FakeQdrantClient()
    rag = QdrantRAGMemory(client=fake_client, embedder=_HashedEmbedder())
    monkeypatch.setattr("services.qdrant_rag_memory.get_qdrant_rag_memory", lambda: rag)

    # 1. Verify LIVE (1.5x) vs DEMO (1.0x) weighting in retrieve_similar_experiences
    # 1 LIVE win (+0.60, weight 1.5) + 1 DEMO loss (-0.40, weight 1.0)
    # Weighted WR = 1.5 / 2.5 = 0.60; Weighted Avg PnL = (1.5*0.60 + 1.0*(-0.40)) / 2.5 = +0.20
    rag.upsert_trade(
        {
            "broker": "bybit",
            "mode": "LIVE",
            "symbol": "BTCUSDT",
            "side": "LONG",
            "entry_order_id": "L1",
            "exit_order_id": "L1E",
            "net_realized_pnl": 0.60,
            "roi_pct": 10.0,
            "atr_pct": 1.2,
            "change_1h_pct": 0.5,
            "margin_usdt": 4.2,
            "exit_reason": "TP",
        }
    )
    rag.upsert_trade(
        {
            "broker": "binance",
            "mode": "DEMO",
            "symbol": "BTCUSDT",
            "side": "LONG",
            "entry_order_id": "D1",
            "exit_order_id": "D1E",
            "net_realized_pnl": -0.40,
            "roi_pct": -8.0,
            "atr_pct": 1.2,
            "change_1h_pct": 0.5,
            "margin_usdt": 4.2,
            "exit_reason": "SL",
        }
    )
    res = rag.retrieve_similar_experiences(
        {"symbol": "BTCUSDT", "side": "LONG", "atr_pct": 1.2, "change_1h_pct": 0.5}
    )
    assert res["live_matches"] == 1
    assert res["demo_matches"] == 1
    assert abs(res["historical_win_rate_similar"] - 0.60) < 1e-3
    assert abs(res["avg_pnl_similar"] - 0.20) < 1e-3

    # 2. With only 1 DEMO trade (< 6), LIVE must NOT graduate out of CAPITAL_PROTECTION_STANDBY
    aligned_long_pos = {
        "side": "LONG",
        "close_15m": 105.0,
        "ema_20_15m": 102.0,
        "ema_50_15m": 99.0,
        "vwap_15m": 101.0,
        "adx_15m": 28.0,
        "change_1h_pct": 0.8,
    }
    rec_before = evaluate_standby_recovery(
        {
            "open_positions": [aligned_long_pos],
            "demo_graduation_stats": {"LONG": rag.get_recent_demo_performance(side="LONG")},
        },
        load_policy(force=True),
    )
    assert rec_before["recovered"] is False
    assert rec_before["strategy_mode"] == "CAPITAL_PROTECTION_STANDBY"

    # 3. Ingest 5 more winning 1:1 DEMO trades (total 6 DEMO trades: 5W/1L = 83.3% WR, net_pnl > 0)
    demo_wins = []
    for i in range(2, 7):
        t = {
            "broker": "okx",
            "mode": "DEMO",
            "symbol": f"COIN{i}USDT",
            "side": "LONG",
            "entry_order_id": f"D{i}",
            "exit_order_id": f"D{i}E",
            "net_realized_pnl": 0.68,
            "roi_pct": 12.0,
            "atr_pct": 1.2,
            "change_1h_pct": 0.6,
            "margin_usdt": 4.2,
            "supertrend_1d": "bullish",
            "market_regime_15m": "bull_trend_15m",
            "exit_reason": "TP",
        }
        demo_wins.append(t)

    async def _telemetry():
        return {
            "open_positions": [aligned_long_pos],
            "closed_trades": [
                {
                    "broker": "bybit",
                    "mode": "live",
                    "symbol": "BTCUSDT",
                    "side": "LONG",
                    "net_realized_pnl": -1.5,
                    "roi_pct": -4.0,
                    "exit_reason": "SL",
                    "time_ms": int(time.time() * 1000),
                }
            ],
            "live_closed_trades": [
                {
                    "broker": "bybit",
                    "mode": "live",
                    "symbol": "BTCUSDT",
                    "side": "LONG",
                    "net_realized_pnl": -1.5,
                    "roi_pct": -4.0,
                    "exit_reason": "SL",
                    "time_ms": int(time.time() * 1000),
                }
            ],
            "demo_closed_trades": demo_wins,
        }

    runner = SelfImprovementGraphRunner(
        settings=Settings(_env_file=None),
        telemetry_loader=_telemetry,
        llm=None,
        use_memory=True,
    )
    await runner.start()
    out = await runner.run(trigger="demo_position_closed")
    await runner.close()

    # Verify Qdrant ingested all DEMO trades + recorded a lesson
    counts = rag.count_points()
    assert counts[TRADE_COLLECTION] >= 7  # 1 LIVE + 6 DEMO
    assert counts[LESSONS_COLLECTION] >= 1

    # Verify LIVE graduated cleanly out of CAPITAL_PROTECTION_STANDBY while preserving LIVE caps
    updated = load_policy(force=True)
    assert updated["strategy_mode"] == "ACTIVE_LIVE_AND_DEMO"
    assert "LONG" in updated["allowed_sides"]
    assert updated["max_margin_usdt"] <= 6.0
    assert updated["single_tp_only"] is False
    assert updated["tp1_roi"] == pytest.approx(0.08)
    assert updated["tp2_roi"] == pytest.approx(0.12)
    assert updated["post_close_symbol_cooldown_minutes"] >= 15


@pytest.mark.asyncio
async def test_master_position_controller_wakes_scanner_and_emits_heartbeat(tmp_path, monkeypatch):
    from services.position_controller import MasterPositionController

    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    save_policy(
        {
            "strategy_mode": "CAPITAL_PROTECTION_STANDBY",
            "allowed_sides": ["LONG"],
            "max_margin_usdt": 4.2,
            "single_tp_only": True,
            "tp1_roi": 0.12,
            "post_close_symbol_cooldown_minutes": 30,
        }
    )

    class _FakeGW:
        async def list_live_positions(self):
            return []

        async def list_demo_positions(self):
            return []

    class _FakeHunter:
        def __init__(self):
            self.called = 0

        async def tick(self):
            self.called += 1
            return {"opened": [{"symbol": "ETHUSDT", "direction": "long"}]}

    class _FakeDemoLab:
        def __init__(self):
            self.called = 0

        async def tick(self):
            self.called += 1
            return {"opened": [{"symbol": "SOLUSDT", "side": "SHORT"}]}

    hunter = _FakeHunter()
    demo_lab = _FakeDemoLab()
    ctrl = MasterPositionController(
        settings=Settings(demo_training_lab_enabled=True),
        gateway=_FakeGW(),
        hunter=hunter,
        demo_lab=demo_lab,
        tick_seconds=15.0,
        target_live_slots=15,
        target_demo_slots=15,
    )
    summary = await ctrl.tick()
    assert hunter.called == 1
    assert demo_lab.called == 1
    assert summary["action"] == "OPENING_NEW"
    assert (
        summary["heartbeat"]
        == "CONTROLLER_TICK | LiveOpen=0/15 (Bin:0/0, Byb:0/0, Okx:0/0) | DemoOpen=0/15 | PolicyMode=CAPITAL_PROTECTION_STANDBY | Action=OPENING_NEW"
    )


def test_standby_long_multisetup_unblocks_valid_long_without_simultaneous_htf_and_volume(tmp_path, monkeypatch):
    from models.state import MarketData
    from services.strategy_service import StrategyService

    policy_path = tmp_path / "live_strategy_policy.json"
    monkeypatch.setenv("LIVE_STRATEGY_POLICY_PATH", str(policy_path))
    save_policy(
        {
            "strategy_mode": "CAPITAL_PROTECTION_STANDBY",
            "allowed_sides": ["LONG"],
            "max_margin_usdt": 4.2,
            "single_tp_only": True,
            "tp1_roi": 0.12,
            "post_close_symbol_cooldown_minutes": 30,
        }
    )

    # 15m bullish (close > EMA20), RSI=54 (in [35, 68]), 1h neutral, volume=1.1x (<1.6x),
    # 5m pullback bounce off EMA20 -> previously rejected, now approved as valid LONG!
    md = MarketData(
        symbol="SOL/USDT:USDT",
        timeframe="5m",
        ohlcv=[],
        current_price=151.0,
        volume_avg_20=1000.0,
        volume_current=1100.0,
        donchian_high=152.0,
        donchian_low=148.0,
        donchian_mid=150.0,
        ema_20=150.5,
        ema_50=149.5,
        adx=18.0,
        close_15m=151.0,
        ema_20_15m=150.0,
        ema_50_15m=149.0,
        vwap_15m=150.2,
        close_1h=151.0,
        ema_20_1h=151.5,
        ema_50_1h=152.0,
        vwap_1h=151.5,
        bias_15m_trend="bullish",
        bias_1h_trend="neutral",
        adx_15m=18.0,
        volume_ratio_15m=1.1,
        rsi=54.0,
        atr=0.8,
        atr_pct=0.53,
    )
    svc = StrategyService()
    sig = svc.detect_mtf_regime_momentum(md)
    assert sig is not None
    assert sig.direction == "long"
    assert sig.confirmed is True


@pytest.fixture(autouse=True)
def _brain_allows_both_sides(monkeypatch):
    """Hermetic brain: live strategy_brain.sqlite may currently disable SHORT."""
    from services.strategy_brain_db import StrategyBrainDB

    monkeypatch.setattr(
        StrategyBrainDB,
        "is_strategy_allowed_for_entry",
        lambda self, strategy_id=None, side=None: (True, "OK"),
    )
    yield
