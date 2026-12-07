"""Tests verifying complete Redis removal and pure in-memory Strategy D pipeline."""
from __future__ import annotations

import ast
import asyncio
import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest

ENGINE_ROOT = Path("/root/breakout_langgraph_engine")
RECEIVER_ROOT = Path("/root/tv-webhook-receiver")


def _iter_py_files(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(files)


def test_zero_redis_imports_or_compose_deps_across_both_repos():
    engine_files = _iter_py_files(
        [
            ENGINE_ROOT / "services",
            ENGINE_ROOT / "graph",
            ENGINE_ROOT / "config",
            ENGINE_ROOT / "main.py",
        ]
    )
    receiver_files = _iter_py_files(
        [
            RECEIVER_ROOT / "app",
            RECEIVER_ROOT / "core",
        ]
    )
    assert engine_files and receiver_files

    for path in engine_files + receiver_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("redis"), f"Found redis import in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("redis"), f"Found from redis import in {path}"
                assert mod != "core.redis_client", f"Found core.redis_client import in {path}"

    assert not (RECEIVER_ROOT / "core" / "redis_client.py").exists()

    eng_req = (ENGINE_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    rec_req = (RECEIVER_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "redis" not in eng_req
    assert "redis" not in rec_req

    eng_dc = (ENGINE_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    rec_dc = (RECEIVER_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "trade_redis" not in eng_dc
    assert "trade_redis" not in rec_dc
    assert "redis_data" not in rec_dc

    worker_src = (RECEIVER_ROOT / "core" / "queue_worker.py").read_text(encoding="utf-8")
    assert "WAITING_FOR_MARGIN" not in worker_src
    assert "xreadgroup" not in worker_src


@pytest.mark.asyncio
async def test_engine_in_memory_execution_queue_fifo_dedup_and_strategy_d_gate(monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    from services.in_memory_queue import (
        InMemoryExecutionQueue,
        reset_in_memory_execution_queue,
    )

    reset_in_memory_execution_queue()
    q = InMemoryExecutionQueue()

    # Legacy strategy is hard-blocked before touching any broker callback
    called = 0

    async def _exec(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"ok": True, "symbol": payload.get("symbol")}

    blocked = await q.execute_now(
        {
            "broker": "binance",
            "symbol": "SOLUSDT",
            "side": "LONG",
            "strategy": "STRATEGY_A",
            "strategy_id": "strategy_a",
            "source": "strategy_a",
        },
        _exec,
    )
    assert blocked["ok"] is False
    assert "BLOCKED_NON_STRATEGY_D" in str(blocked.get("error", ""))
    assert called == 0

    # Strategy D concurrent duplicate claims on same (broker, symbol) are deduplicated
    gate = asyncio.Event()
    started = asyncio.Event()

    async def _slow_exec(payload: dict[str, Any]) -> dict[str, Any]:
        started.set()
        await gate.wait()
        return {"ok": True, "symbol": payload.get("symbol")}

    t1 = asyncio.create_task(
        q.execute_now(
            {
                "broker": "bybit",
                "symbol": "ETHUSDT",
                "side": "LONG",
                "strategy": "STRATEGY_D",
                "strategy_id": "strategy_d",
                "source": "strategy_d_1m",
            },
            _slow_exec,
        )
    )
    await started.wait()

    dup = await q.execute_now(
        {
            "broker": "bybit",
            "symbol": "ETHUSDT",
            "side": "LONG",
            "strategy": "STRATEGY_D",
            "strategy_id": "strategy_d",
            "source": "strategy_d_1m",
        },
        _exec,
    )
    assert dup["ok"] is False
    assert dup.get("error") == "duplicate_in_flight"
    assert called == 0

    # Global symbol dedupe: the same asset on a different broker must also be
    # blocked while the first position/order is in flight.
    cross_broker = await q.execute_now(
        {
            "broker": "binance",
            "symbol": "ETH/USDT:USDT",
            "side": "LONG",
            "strategy": "STRATEGY_D",
            "strategy_id": "strategy_d",
            "source": "strategy_d_1m",
        },
        _exec,
    )
    assert cross_broker["ok"] is False
    assert cross_broker.get("error") == "duplicate_in_flight"
    assert called == 0

    gate.set()
    res1 = await t1
    assert res1["ok"] is True

    # FIFO enqueue + drain works for Strategy D and releases in-flight lock
    enq_ok, enq_err = await q.enqueue(
        {
            "broker": "okx",
            "symbol": "XRPUSDT",
            "side": "SHORT",
            "strategy": "STRATEGY_D",
            "strategy_id": "strategy_d",
            "source": "strategy_d_1m",
        },
    )
    assert enq_ok is True
    assert enq_err == "OK"
    results = await q.drain(_exec)
    assert len(results) == 1
    assert called == 1

    st = q.status()
    assert st["queue_mode"] == "in-memory"
    assert st["in_flight"] == 0


@pytest.mark.asyncio
async def test_receiver_in_memory_queue_and_drop_on_insufficient_margin(monkeypatch):
    monkeypatch.setenv("TRADING_HOURS_GUARD_ENABLED", "false")
    monkeypatch.setenv("FUNDING_GUARD_ENABLED", "false")
    sys.path.insert(0, str(RECEIVER_ROOT))
    try:
        from core import in_memory_queue as rec_q
        from core import queue_worker as rec_worker
        from exchanges import BROKER_HANDLERS

        await rec_q.reset_in_memory_queue()

        # In-memory queue status reports in-memory and connected
        status = await rec_q.get_queue_status()
        assert status["queue_mode"] == "in-memory"
        assert status["status"] == "in-memory"
        assert status["connected"] is True

        # Atomic broker-symbol lock prevents duplicate concurrent claims
        assert await rec_q.claim_broker_symbol_lock("binance", "BTC/USDT:USDT", "sig1") is True
        assert await rec_q.claim_broker_symbol_lock("binance", "BTCUSDT", "sig2") is False
        assert await rec_q.claim_broker_symbol_lock("binance", "BTC", "sig2b") is False
        await rec_q.release_broker_symbol_lock("binance", "BTCUSDT")
        assert await rec_q.claim_broker_symbol_lock("binance", "BTCUSDT", "sig3") is True
        await rec_q.release_broker_symbol_lock("binance", "BTCUSDT")

        # Insufficient margin drops immediately (no WAITING_FOR_MARGIN requeue loop)
        await rec_q.claim_broker_symbol_lock("bybit", "ETHUSDT", "sig4")
        called_exec = 0

        async def _fake_exec(*args: Any, **kwargs: Any) -> tuple[int, dict[str, Any]]:
            nonlocal called_exec
            called_exec += 1
            return 200, {"ok": True}

        async def _deny_margin(broker: str, payload: dict[str, Any]) -> tuple[bool, str]:
            return False, "insufficient_free_margin:1.10<2.50"

        outcome = await rec_worker.process_order_message(
            "bybit" if "bybit" in BROKER_HANDLERS else next(iter(BROKER_HANDLERS)),
            "mem-1",
            {
                "payload": {
                    "symbol": "ETHUSDT",
                    "side": "LONG",
                    "strategy_id": "strategy_d",
                    "strategy": "STRATEGY_D",
                    "source": "strategy_d_1m",
                    "idempotency_key": "idem-drop-test",
                },
                "symbol_hint": "ETHUSDT",
                "enqueued_at": 9999999999.0,
            },
            run_execution_pipeline=_fake_exec,
            check_margin_fn=_deny_margin,
        )
        assert outcome == "dropped"
        assert called_exec == 0
        # Ensure nothing was re-enqueued into any broker asyncio.Queue
        after = await rec_q.get_queue_status()
        assert after["depth"] == 0
        assert after["in_flight_count"] == 0
    finally:
        if str(RECEIVER_ROOT) in sys.path:
            sys.path.remove(str(RECEIVER_ROOT))


@pytest.mark.asyncio
async def test_relaxed_strategy_d_depth_none_approves_and_executes_in_memory(monkeypatch):
    monkeypatch.setenv("STRATEGY_D_EXCLUSIVE_ENABLED", "true")
    from services.in_memory_queue import InMemoryExecutionQueue, reset_in_memory_execution_queue
    from services.strategy_d_scalper import evaluate_strategy_d_signal
    from tests.test_strategy_d_scalper import _make_trend_candles

    reset_in_memory_execution_queue()
    rows, now_ts = _make_trend_candles(
        direction="LONG",
        include_unfinished_tail=True,
        last_body_ratio=0.50,
        last_rvol_mult=1.30,
    )
    sig = evaluate_strategy_d_signal(
        "IOTAUSDT",
        rows,
        spread_pct=None,
        spread_confirmed=False,
        orderbook_depth_usd=None,
        quote_volume_24h_usd=15_000_000.0,
        now_ts=now_ts,
    )
    assert sig.is_executable is True
    assert sig.signal_score >= 55.0

    q = InMemoryExecutionQueue()
    dispatched: list[str] = []

    async def _exec(p: dict[str, Any]) -> dict[str, Any]:
        dispatched.append(str(p.get("symbol")))
        return {"ok": True, "symbol": p.get("symbol")}

    res = await q.execute_now(
        {
            "broker": "bybit",
            "symbol": sig.symbol,
            "side": sig.direction,
            "strategy": "STRATEGY_D",
            "strategy_id": "strategy_d",
            "source": "strategy_d_1m",
        },
        _exec,
    )
    assert res["ok"] is True
    assert dispatched == ["IOTAUSDT"]
