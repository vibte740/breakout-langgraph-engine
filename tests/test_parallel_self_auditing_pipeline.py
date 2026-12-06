"""Isolated Parallel Scalping Graph + Self-Auditing History Reader pipeline.

Contract under test:
  1. The factory registers >= 5 distinct, non-overlapping strategies as
     ACTIVE / PARALLEL_ISOLATED with isolated ledgers.
  2. Strategy nodes are STRICT queue producers: they scan their own market
     slice in parallel and push setups EXCLUSIVELY into the Redis Streams
     queue — a broker/webhook call from a node fails the test.
  3. The per-node History Reader & Self-Audit Gate halts a losing node
     (>= 2 consecutive SLs / negative last-5), pauses only that node,
     records the forensic lesson, spins up a factory replacement, and
     leaves healthy nodes untouched.
  4. The producer dedupes competing nodes on the exact (broker, symbol).
  5. The legacy zero-setup cascade is disabled by default (zero switching).
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import graph.parallel_scalp_graph as psg
from graph.parallel_scalp_graph import (
    build_parallel_scalp_graph,
    evaluate_entry,
    market_slice_for,
    scalp_strategy_node,
)
from services.loss_triggered_strategy_switcher import decide_micro_strategy
from services.node_self_audit import (
    compute_own_metrics,
    own_trades,
    read_own_history_and_audit,
)
from services.redis_queue_producer import RedisQueueProducer
from services.scalp_strategy_factory import (
    built_in_strategies,
    register_parallel_strategies,
)
from services.strategy_brain_db import StrategyBrainDB

A, B, C = "strategy_a", "strategy_b", "strategy_c"
SID_OK = "scalp_vwap_reversion"
SID_LOSE = "scalp_momentum_burst"


@pytest.fixture()
def brain(tmp_path):
    db = StrategyBrainDB(tmp_path / "brain.sqlite")
    return db


@pytest.fixture()
def node_state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(psg, "NODE_STATE_DIR", tmp_path)
    psg.clear_graph_services()
    yield tmp_path
    psg.clear_graph_services()


# --------------------------------------------------------------------------- #
# 1. Factory registration
# --------------------------------------------------------------------------- #
def test_factory_registers_distinct_parallel_strategies(brain):
    out = register_parallel_strategies(brain, strategies=built_in_strategies())
    assert out["count"] >= 5

    snap = brain.get_brain_snapshot()
    rows = snap["strategies"]
    scalp_rows = {sid: r for sid, r in rows.items() if sid.startswith("scalp_")}
    assert len(scalp_rows) >= 5
    ids = set(scalp_rows)
    assert {
        "scalp_vwap_reversion",
        "scalp_liquidity_sweep",
        "scalp_ema_pullback",
        "scalp_bb_squeeze_breakout",
        "scalp_rsi_divergence",
        "scalp_momentum_burst",
    } <= ids
    # every node ACTIVE + PARALLEL_ISOLATED with its own parameter set
    timeframes = set()
    for sid, row in scalp_rows.items():
        assert row["status"] == "ACTIVE", sid
        cfg = row["config"]
        assert cfg["execution_mode"] == "PARALLEL_ISOLATED"
        assert 120 <= float(cfg["max_hold_seconds"]) <= 3600
        assert float(cfg["sl_roi"]) > 0 and float(cfg["tp1_roi"]) > 0
        timeframes.add(str(cfg.get("timeframe")))
    assert len(timeframes) >= 2  # distinct, non-overlapping profiles
    # control row flipped away from SINGLE_ACTIVE
    assert brain.get_brain_snapshot()["control"]["execution_mode"] == "PARALLEL_ISOLATED"
    # isolated ledgers: one node's result never mutates another node's row
    brain.record_trade_result(SID_OK, gross_pnl_usdt=0.4, fees_usdt=0.02, net_pnl_usdt=0.38, exit_reason="TP")
    snap2 = brain.get_brain_snapshot()["strategies"]
    assert snap2[SID_OK]["trades_count"] == 1
    assert snap2[SID_LOSE]["trades_count"] == 0


# --------------------------------------------------------------------------- #
# 2. Producer-only parallel nodes (no broker / webhook calls, ever)
# --------------------------------------------------------------------------- #
def _vwap_trigger_candles(n: int = 140):
    candles = []
    for i in range(n - 1):
        px = 100.0
        candles.append([1700000000000 + i * 60000, px, px + 0.02, px - 0.02, px, 10.0])
    # final candle: -0.6% below VWAP, long lower wick, volume spike -> LONG setup
    candles.append(
        [1700000000000 + (n - 1) * 60000, 99.40, 99.45, 99.00, 99.40, 15.0]
    )
    return candles


class _FakeProducer:
    def __init__(self):
        self.enqueue_calls: list[dict] = []

    async def enqueue_signal(self, **kw):
        self.enqueue_calls.append(kw)
        return {"enqueued": True, "reason": "ok", "signal_id": "sig-1", "idempotency_key": "idem-1"}

    async def claim_entry_lock(self, broker, symbol, **kw):
        return True


class _FakeMarketService:
    def __init__(self, candles):
        self._candles = candles
        self.fetch_calls: list[tuple[str, str]] = []

    async def fetch_ohlcv(self, symbol, timeframe, limit=100):
        self.fetch_calls.append((symbol, timeframe))
        return self._candles


def _strategies_pair():
    cfgs = {s["strategy_id"]: s for s in built_in_strategies()}
    return [cfgs[SID_OK], cfgs[SID_LOSE]]


@pytest.mark.asyncio
async def test_parallel_nodes_push_exclusively_to_redis(monkeypatch, brain, node_state_dir):
    slice_rows = [
        {"broker": "bybit", "symbol": "BTCUSDT", "price": 100.0, "atr_1m_pct": 0.10,
         "spread_pct": 0.02, "volume_24h_usd": 5e9},
        {"broker": "binance", "symbol": "ETHUSDT", "price": 100.0, "atr_1m_pct": 0.12,
         "spread_pct": 0.02, "volume_24h_usd": 4e9},
    ]
    monkeypatch.setattr(psg, "market_slice_for", lambda cfg, *, limit=8: list(slice_rows))

    fake_producer = _FakeProducer()
    monkeypatch.setattr(
        "services.redis_queue_producer.get_queue_producer", lambda: fake_producer
    )
    # any broker/webhook attempt from a node must fail the test
    async def _bomb(*a, **kw):
        raise AssertionError("strategy node called a broker/webhook directly")

    monkeypatch.setattr("services.webhook_service.WebhookService.send_signal", _bomb)
    market = _FakeMarketService(_vwap_trigger_candles())
    psg.register_graph_services(brain=brain, market_service=market)

    graph = build_parallel_scalp_graph()
    final = await graph.ainvoke(
        {
            "strategies": _strategies_pair(),
            "scan_ts": 1_700_000_000.0,
            "history": [],           # healthy history -> audit gate passes
            "open_positions": [],
            "brain": brain,
            "market_service": market,
            "node_results": [],
            "enqueue_events": [],
            "errors": [],
        },
        config={"recursion_limit": 40},
    )

    results = final.get("node_results") or []
    by_id = {r["strategy_id"]: r for r in results}
    # both isolated nodes ran in parallel with their own namespace
    assert set(by_id) == {SID_OK, SID_LOSE}
    # the vwap node found its setup on its own slice and ONLY enqueued to Redis
    vwap = by_id[SID_OK]
    assert vwap["scanned"] == 2
    assert vwap["setups_found"] >= 1
    assert vwap["enqueued"] >= 1
    assert fake_producer.enqueue_calls, "expected Redis XADD enqueues"
    enq = fake_producer.enqueue_calls[0]
    assert enq["strategy_id"] == SID_OK
    assert enq["broker"] in {"bybit", "binance"}
    assert enq["side"] == "LONG"
    assert 2.5 <= float(enq["margin_usdt"]) <= 3.0  # small-balance calibrated margin
    assert enq["leverage"] == 5
    # every node state namespace is isolated per strategy_id
    assert (node_state_dir / f"node_state_{SID_OK}.json").exists()
    assert (node_state_dir / f"node_state_{SID_LOSE}.json").exists()


def test_market_slice_respects_strategy_filter():
    cfgs = {s["strategy_id"]: s for s in built_in_strategies()}
    # each node carries its own market_filter + entry logic (non-overlapping
    # strategy profiles even where ATR bands touch)
    seen_rules: set[str] = set()
    for sid, cfg in cfgs.items():
        mf = cfg["market_filter"]
        assert 0 < mf["max_atr_1m_pct"] <= 1.5, sid
        assert 0 < mf["max_spread_pct"] <= 0.10, sid
        rules_key = json.dumps(cfg["entry_rules"], sort_keys=True)
        assert rules_key not in seen_rules, f"entry logic overlaps: {sid}"
        seen_rules.add(rules_key)
    # mean-reversion vs momentum endpoints differ (vwap bans trend chase,
    # momentum demands expansion)
    assert cfgs["scalp_vwap_reversion"]["market_filter"]["max_atr_1m_pct"] < \
        cfgs["scalp_momentum_burst"]["market_filter"]["min_atr_1m_pct"] + 0.26


def test_vwap_entry_evaluator_triggers_on_researched_setup():
    cfgs = {s["strategy_id"]: s for s in built_in_strategies()}
    found = evaluate_entry(cfgs[SID_OK], _vwap_trigger_candles())
    assert found and found["side"] == "LONG"
    assert "vwap_stretch" in found["reason"]


# --------------------------------------------------------------------------- #
# 3. Per-node History Reader & Self-Audit Gate
# --------------------------------------------------------------------------- #
def _sl_trade(sid, pnl=-0.20, ts=1_700_000_000):
    return {
        "strategy_id": sid, "symbol": "BTCUSDT", "side": "LONG",
        "net_pnl": pnl, "exit_reason": "SL", "closed_ts": ts,
    }


def test_own_trades_filters_ghost_rows_and_other_strategies():
    rows = [
        _sl_trade(SID_LOSE),
        _sl_trade(SID_LOSE),
        {**_sl_trade(SID_LOSE), "side": "-"},           # ghost row
        _sl_trade("scalp_other_node"),                  # foreign node
        {**_sl_trade(SID_LOSE), "strategy_id": ""},
    ]
    own = own_trades(rows, SID_LOSE)
    assert len(own) == 2
    m = compute_own_metrics(own)
    assert m["consecutive_sl"] == 2
    assert m["last_5_net_pnl"] < 0


def test_losing_node_halts_records_lesson_and_spins_replacement(brain, node_state_dir):
    losing_history = [_sl_trade(SID_LOSE, ts=1002), _sl_trade(SID_LOSE, ts=1001)]
    register_parallel_strategies(brain, strategies=built_in_strategies())

    audit = read_own_history_and_audit(
        SID_LOSE, closed_trades=losing_history, open_positions=[], brain=brain
    )
    assert audit["halted"] is True
    assert audit["allowed"] is False
    assert "consecutive_sl" in audit["diagnosis"]

    # only THIS node paused; forensic lesson recorded; replacement registered
    snap = brain.get_brain_snapshot()["strategies"]
    assert snap[SID_LOSE]["status"] == "SELF_PAUSED_AUDIT"
    assert snap[SID_OK]["status"] == "ACTIVE"
    assert f"{SID_LOSE}_v2" in snap, "factory replacement node expected"
    lessons = brain._connect()  # isolated lessons table persisted
    try:
        rows = lessons.execute(
            "SELECT strategy_id, diagnosis FROM node_audit_lessons ORDER BY id DESC LIMIT 1"
        ).fetchall()
    finally:
        lessons.close()
    assert rows and rows[0][0] == SID_LOSE


@pytest.mark.asyncio
async def test_halted_node_blocks_redis_enqueue_but_healthy_node_proceeds(
    monkeypatch, brain, node_state_dir
):
    register_parallel_strategies(brain, strategies=built_in_strategies())
    cfgs = {s["strategy_id"]: s for s in built_in_strategies()}
    slice_rows = [{"broker": "bybit", "symbol": "BTCUSDT", "price": 100.0,
                   "atr_1m_pct": 0.15, "spread_pct": 0.02, "volume_24h_usd": 5e9}]
    monkeypatch.setattr(psg, "market_slice_for", lambda cfg, *, limit=8: list(slice_rows))

    fake_producer = _FakeProducer()
    monkeypatch.setattr("services.redis_queue_producer.get_queue_producer", lambda: fake_producer)
    market = _FakeMarketService(_vwap_trigger_candles())
    psg.register_graph_services(brain=brain, market_service=market)

    losing_history = [_sl_trade(SID_LOSE, ts=1002), _sl_trade(SID_LOSE, ts=1001)]

    halt = await scalp_strategy_node(
        {
            "strategy": cfgs[SID_LOSE],
            "slice": list(slice_rows),
            "scan_ts": 1_700_000_000.0,
            "history": losing_history,
            "open_positions": [],
            "brain": brain,
            "market_service": market,
        }
    )
    halted_result = halt["node_results"][0]
    assert halted_result["halted"] is True
    assert halted_result["enqueued"] == 0
    assert fake_producer.enqueue_calls == [], "halted node must not enqueue"

    healthy = await scalp_strategy_node(
        {
            "strategy": cfgs[SID_OK],
            "slice": list(slice_rows),
            "scan_ts": 1_700_000_000.0,
            "history": [_sl_trade(SID_LOSE, ts=1002), _sl_trade(SID_LOSE, ts=1001)],
            "open_positions": [],
            "brain": brain,
            "market_service": market,
        }
    )
    ok_result = healthy["node_results"][0]
    assert ok_result["halted"] is False
    assert ok_result["enqueued"] >= 1, "healthy node unaffected and still producing"
    assert all(c["strategy_id"] == SID_OK for c in fake_producer.enqueue_calls)


# --------------------------------------------------------------------------- #
# 4. Cross-node (broker, symbol) dedupe
# --------------------------------------------------------------------------- #
class _FakeRedis:
    def __init__(self):
        self.kv: dict[str, str] = {}
        self.streams: list[tuple[str, dict]] = []

    async def ping(self):
        return True

    async def set(self, key, val, ex=None, nx=False):
        if nx and key in self.kv:
            return False
        self.kv[key] = val
        return True

    async def xadd(self, stream, fields, maxlen=None, approximate=False):
        self.streams.append((stream, fields))
        return f"1-{len(self.streams)}"


@pytest.mark.asyncio
async def test_producer_dedupes_same_broker_symbol_across_nodes(monkeypatch):
    fake = _FakeRedis()
    producer = RedisQueueProducer.__new__(RedisQueueProducer)
    producer.url = "redis://fake"
    producer._client = fake
    producer._lock = asyncio.Lock()

    async def _fake_redis(self):
        return fake

    monkeypatch.setattr(RedisQueueProducer, "_redis", _fake_redis)

    kw = dict(
        broker="bybit", symbol="BTCUSDT", side="LONG", strategy_id=SID_OK,
        entry_price=100.0, sl_price=99.0, tp1_price=101.0,
        margin_usdt=5.5,
    )
    first = await producer.enqueue_signal(**kw)
    assert first["enqueued"] is True
    second = await producer.enqueue_signal(**kw)  # competing node, same ticker
    assert second["enqueued"] is False
    assert second["reason"] == "duplicate_broker_symbol_lock"
    assert len(fake.streams) == 1  # exactly one XADD
    fields = fake.streams[0][1]
    payload = json.loads(fields["payload"])
    assert payload["origin"] == "lg" and payload["mode"] == "LIVE"
    assert payload["idempotency_key"].startswith("lg:bybit:BTCUSDT:LONG:")
    assert float(fields["expires_at_ts"]) > float(fields["enqueued_at"])  # 180s TTL


# --------------------------------------------------------------------------- #
# 5. Legacy cascade disabled by default (zero switching)
# --------------------------------------------------------------------------- #
def test_zero_setup_cascade_is_disabled_by_default():
    now = 10_000.0
    d = decide_micro_strategy(
        active_id=A, trades=[], regime={"momentum": False, "wick": False},
        now=now, last_switch_ts=now - 700,
        empty_scan_cycles=99, open_positions=0,  # NO cascade_enabled -> dormant
    )
    assert d["switch"] is False and d["reason"] == "hold"


# --------------------------------------------------------------------------- #
# 6. Broad universe slice: dedupe multi-venue rows + rotate every tick
# --------------------------------------------------------------------------- #
def test_market_slice_dedupes_and_rotates_across_full_universe(tmp_path, monkeypatch):
    import sqlite3

    db = tmp_path / "scalp.sqlite"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE scalp_universe_tickers ("
        "id TEXT PRIMARY KEY, exchange TEXT, symbol TEXT, base_asset TEXT, "
        "volume_24h_usd REAL, spread_pct REAL, atr_1m_pct REAL, atr_5m_pct REAL, "
        "atr_15m_pct REAL, scalp_score REAL, bias TEXT, active_strategy_id TEXT, "
        "last_price REAL, updated_at_utc3 TEXT)"
    )
    rows = []
    for i in range(40):
        sym = f"C{i:02d}USDT"
        # Each coin is listed on two venues; the slice must not waste slots.
        for exch in ("binance", "bybit"):
            rows.append((f"{exch}:{sym}", exch, sym, f"C{i:02d}", 50_000_000.0, 0.01,
                         0.20, 0.40, 0.60, 8.0 - i * 0.01, "neutral", "scalp_x", 1.0, "now"))
    conn.executemany("INSERT INTO scalp_universe_tickers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

    monkeypatch.setattr(psg, "UNIVERSE_DB", db)
    psg._SLICE_CURSORS.clear()
    cfg = {"strategy_id": "scalp_rotate_test", "market_filter": {}}
    first = psg.market_slice_for(cfg, limit=8)
    second = psg.market_slice_for(cfg, limit=8)
    assert len(first) == 8 and len(second) == 8
    assert len({r["symbol"] for r in first}) == 8          # no duplicate venue rows
    assert len({r["symbol"] for r in first + second}) == 16  # cursor advanced


# --------------------------------------------------------------------------- #
# 7. Legacy single-active slots are retired when parallel mode is enabled
# --------------------------------------------------------------------------- #
def test_parallel_registration_retires_legacy_active_slots(brain):
    brain.register_strategy(
        "strategy_c", "Legacy Slot C", {"timeframe": "5m"}, status="ACTIVE"
    )
    register_parallel_strategies(brain, strategies=built_in_strategies())
    snap = brain.get_brain_snapshot()
    scalp_active = [
        sid for sid, row in snap["strategies"].items()
        if sid.startswith("scalp_") and row["status"] == "ACTIVE"
    ]
    assert len(scalp_active) >= 6
    assert snap["strategies"]["strategy_c"]["status"] != "ACTIVE"
