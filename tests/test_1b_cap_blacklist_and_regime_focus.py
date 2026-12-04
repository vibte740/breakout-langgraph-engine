"""Tests for hard $1B market cap floor, zero-bypass 27-asset coin blacklist,
and market-condition-aware Tier 1 / Tier 2 ($1B-$10B) perpetual universe focus.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from config.blacklist import (
    BLOCKED_BLACKLIST_REASON,
    BLOCKED_MARKET_CAP_REASON,
    DEFAULT_BLACKLISTED_BASE_ASSETS,
    MIN_MARKET_CAP_USD,
    enforce_min_market_cap_floor,
    is_blacklisted,
    is_market_cap_eligible,
    log_blacklist_block,
    normalize_symbol_for_blacklist,
)
from config.settings import Settings
from graph.intelligence_core_graph import (
    IntelligenceCoreRunner,
    run_deterministic_prefilter,
)
from graph.nodes import (
    ai_gatekeeper_node,
    evaluate_breakout_node,
    execute_trade_node,
    fetch_market_data_node,
)
from graph.workflow import (
    BreakoutEngine,
    build_coin_thread_id,
    trading_intelligence_core_workflow_node,
)
from models.state import AIGatekeeperDecision, BreakoutSignal, create_initial_state
from services.coin_universe_service import (
    PerpetualCandidate,
    classify_coin_tier,
    classify_market_regime,
    rank_universe_candidates,
)
from services.opportunity_hunter import OpportunityHunter, score_candidate_ev
from services.risk_guards import is_symbol_eligible
from services.webhook_service import WebhookService


REQUIRED_BLACKLISTED_BASES = [
    "BTW", "NIGHT", "VVV", "ASTER", "CC", "MMT", "INIT", "PIEVERSE",
    "BLESS", "AKE", "EVAA", "ACT", "ACE", "XDC", "LIT", "BLUR",
    "1000PEPE", "WLFI", "ARIA", "AGT", "ICNT", "FIGHT", "BULLA",
    "HANA", "VANA", "RIVER", "XAU",
]

REQUIRED_EXACT_VARIANTS = [
    "BTWUSDT", "NIGHTUSDT", "VVVUSDT", "ASTERUSDT", "CCUSDT", "MMTUSDT",
    "INITUSDT", "INIT-USDT-SWAP", "INIT/USDT:USDT", "init_usdt",
    "PIEVERSEUSDT", "PIEVERSE-USDT-SWAP", "PIEVERSE/USDT:USDT",
    "BLESSUSDT", "AKEUSDT", "EVAAUSDT", "ACTUSDT", "ACT-USDT-SWAP",
    "ACEUSDT", "XDCUSDT", "LITUSDT", "BLURUSDT",
    "1000PEPEUSDT", "1000PEPE/USDT:USDT", "PEPE-USDT-SWAP", "PEPEUSDT",
    "WLFIUSDT", "ARIAUSDT", "AGTUSDT", "ICNTUSDT", "FIGHTUSDT",
    "BULLAUSDT", "HANAUSDT", "VANAUSDT", "RIVERUSDT", "XAUUSDT", "XAUTUSDT",
]

NON_BLACKLISTED_MAJORS_AND_MIDCAPS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "AVAXUSDT", "LINKUSDT", "DOTUSDT", "NEARUSDT", "LTCUSDT", "DOGEUSDT",
    "SUIUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "INJUSDT", "AAVEUSDT",
    # Guard against naive substring false positives (AKE in CAKE/BAKE, etc.)
    "CAKEUSDT", "BAKEUSDT", "TRACEUSDT",
]


# ---------------------------------------------------------------------------
# 1. Hard $1,000,000,000 ($1B) Market Cap Floor
# ---------------------------------------------------------------------------


def test_hard_1b_market_cap_floor_and_missing_cap_rejected():
    assert MIN_MARKET_CAP_USD == 1_000_000_000.0
    assert enforce_min_market_cap_floor(500_000_000.0) == 1_000_000_000.0
    assert enforce_min_market_cap_floor(0.0) == 1_000_000_000.0
    assert enforce_min_market_cap_floor(2_500_000_000.0) == 2_500_000_000.0

    for bad_cap in (None, 0.0, -100.0, 499_999_999.0, 500_000_000.0, 999_999_999.99):
        ok, reason = is_market_cap_eligible(bad_cap)
        assert not ok, f"Expected cap {bad_cap} to be rejected"
        assert reason == BLOCKED_MARKET_CAP_REASON

        elig, elig_reason = is_symbol_eligible("SUIUSDT", market_cap_usd=bad_cap)
        assert not elig
        assert elig_reason == BLOCKED_MARKET_CAP_REASON

    ok, reason = is_market_cap_eligible(1_000_000_000.0)
    assert ok and reason == "ok"

    elig, elig_reason = is_symbol_eligible(
        "SUIUSDT",
        market_cap_usd=2_500_000_000.0,
        volume_24h_usd=120_000_000.0,
        spread_pct=0.0002,
    )
    assert elig and elig_reason == "ok"


def test_settings_clamps_min_market_cap_to_1b(monkeypatch):
    monkeypatch.setenv("MIN_MARKET_CAP_USD", "500000000")
    s = Settings()
    assert s.min_market_cap_usd >= 1_000_000_000.0


# ---------------------------------------------------------------------------
# 2. Zero-Bypass Coin Blacklist Normalization & Logging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base", REQUIRED_BLACKLISTED_BASES)
def test_all_27_blacklisted_base_assets_blocked(base):
    assert base in DEFAULT_BLACKLISTED_BASE_ASSETS
    assert is_blacklisted(base)
    assert is_blacklisted(f"{base}USDT")
    assert is_blacklisted(f"{base}-USDT-SWAP")
    assert is_blacklisted(f"{base}/USDT:USDT")
    assert is_blacklisted(f"{base.lower()}_usdt")


@pytest.mark.parametrize("sym", REQUIRED_EXACT_VARIANTS)
def test_all_exact_and_formatted_variants_blocked(sym):
    assert is_blacklisted(sym), f"Expected {sym} to be blacklisted"
    elig, reason = is_symbol_eligible(
        sym,
        market_cap_usd=50_000_000_000.0,
        volume_24h_usd=500_000_000.0,
        spread_pct=0.0001,
    )
    assert not elig
    assert reason == BLOCKED_BLACKLIST_REASON


@pytest.mark.parametrize("sym", NON_BLACKLISTED_MAJORS_AND_MIDCAPS)
def test_non_blacklisted_majors_and_no_substring_false_positives(sym):
    assert not is_blacklisted(sym), f"Unexpected blacklist match for {sym}"


def test_log_blacklist_block_format(caplog):
    with caplog.at_level(logging.WARNING):
        msg = log_blacklist_block(
            "PIEVERSE-USDT-SWAP",
            broker="okx",
            side="long",
            source="unit_test",
        )
    assert msg == "BLACKLIST_BLOCK | Broker=OKX | Symbol=PIEVERSE-USDT-SWAP | Side=LONG | Source=unit_test"
    assert msg in caplog.text


# ---------------------------------------------------------------------------
# 3. Scanner, Hunter, LangGraph, Intelligence Core & Webhook Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_opportunity_hunter_blocks_blacklisted_and_sub_1b_before_fetch():
    hunter = OpportunityHunter(gateway=MagicMock())
    hunter._fetch_bundle = AsyncMock(side_effect=AssertionError("Must not fetch OHLCV for blocked coin"))

    bl_cand = PerpetualCandidate(
        exchange="binance",
        base_asset="INIT",
        perp_ccxt="INIT/USDT:USDT",
        perp_ticker="INITUSDT",
        market_cap_usd=5_000_000_000.0,
    )
    assert await hunter.evaluate_candidate(bl_cand) is None

    sub_1b_cand = PerpetualCandidate(
        exchange="binance",
        base_asset="MIDX",
        perp_ccxt="MIDX/USDT:USDT",
        perp_ticker="MIDXUSDT",
        market_cap_usd=650_000_000.0,
    )
    assert await hunter.evaluate_candidate(sub_1b_cand) is None

    fake_sig = SimpleNamespace(symbol="INIT/USDT:USDT", direction="long")
    exec_res = await hunter._execute_with_retry(bl_cand, fake_sig, None)
    assert exec_res["ok"] is False
    assert exec_res["error"] == BLOCKED_BLACKLIST_REASON


@pytest.mark.asyncio
async def test_langgraph_nodes_and_intelligence_core_short_circuit_blacklisted():
    state = create_initial_state(
        symbols=["PIEVERSE/USDT:USDT", "ACT-USDT-SWAP"],
        exchange="okx",
        market_type="PERPETUAL",
        market_cap_usd=2_000_000_000.0,
    )
    cmd_fetch = await fetch_market_data_node(state)
    assert cmd_fetch["errors"]["PIEVERSE/USDT:USDT"] == BLOCKED_BLACKLIST_REASON
    assert cmd_fetch["errors"]["ACT-USDT-SWAP"] == BLOCKED_BLACKLIST_REASON

    cmd_eval = await evaluate_breakout_node(state)
    assert cmd_eval["breakout_signals"]["PIEVERSE/USDT:USDT"] is None
    assert cmd_eval["errors"]["PIEVERSE/USDT:USDT"] == BLOCKED_BLACKLIST_REASON

    sig = BreakoutSignal(
        symbol="INIT/USDT:USDT",
        direction="long",
        entry_price=1.0,
        breakout_price=0.99,
        breakout_strength=1.2,
        volume_ratio=2.0,
        atr=0.01,
        atr_pct=1.0,
        stop_loss=0.98,
        take_profit=1.03,
        take_profit_1=1.03,
        take_profit_2=1.05,
        take_profit_3=1.08,
        breakeven_price=1.0,
        risk_reward=1.5,
        donchian_high=1.01,
        donchian_low=0.97,
        confirmed=True,
    )
    gate_state = create_initial_state(
        symbols=["INIT/USDT:USDT"],
        exchange="bybit",
        market_type="PERPETUAL",
        market_cap_usd=5_000_000_000.0,
    )
    gate_state["breakout_signals"]["INIT/USDT:USDT"] = sig
    gate_state["market_data"]["INIT/USDT:USDT"] = MagicMock()
    cmd_ai = await ai_gatekeeper_node(gate_state)
    ai_dec = cmd_ai["ai_decisions"]["INIT/USDT:USDT"]
    assert ai_dec.action == "reject"
    assert ai_dec.reasoning == BLOCKED_BLACKLIST_REASON

    # Workflow intelligence node rejects blacklisted symbol even in DEMO mode
    wf_state = dict(gate_state)
    wf_state["mode"] = "DEMO"
    wf_state["ai_decisions"] = {
        "INIT/USDT:USDT": AIGatekeeperDecision(
            symbol="INIT/USDT:USDT", action="approve", confidence=0.9, reasoning="test"
        )
    }
    wf_res = await trading_intelligence_core_workflow_node(wf_state)
    assert wf_res["ai_decisions"]["INIT/USDT:USDT"].action == "reject"
    assert wf_res["ai_decisions"]["INIT/USDT:USDT"].reasoning == BLOCKED_BLACKLIST_REASON

    # Execute node blocks blacklisted symbol even for DEMO trainer
    exec_state = dict(wf_state)
    exec_state["origin"] = "lg_demo_trainer"
    cmd_exec = await execute_trade_node(exec_state)
    assert cmd_exec["execution_results"]["INIT/USDT:USDT"]["error"] == BLOCKED_BLACKLIST_REASON

    # Prefilter blocks blacklisted and sub-$1B
    pf_bl = run_deterministic_prefilter(
        symbol="1000PEPEUSDT",
        side="LONG",
        market_snapshot={"market_cap_usd": 5_000_000_000.0, "volume_24h_usd": 200_000_000.0},
    )
    assert pf_bl["passed"] is False
    assert BLOCKED_BLACKLIST_REASON in pf_bl["reasons"]

    pf_cap = run_deterministic_prefilter(
        symbol="SUIUSDT",
        side="LONG",
        market_snapshot={"market_cap_usd": 750_000_000.0, "volume_24h_usd": 200_000_000.0},
    )
    assert pf_cap["passed"] is False
    assert BLOCKED_MARKET_CAP_REASON in pf_cap["reasons"]

    # IntelligenceCoreRunner short-circuits with zero LLM calls
    runner = IntelligenceCoreRunner(use_memory=True)
    runner.initialize = AsyncMock(side_effect=AssertionError("Must not initialize/invoke LLM for blacklisted coin"))
    intel_res = await runner.ainvoke(
        {"symbol": "BLURUSDT", "broker": "binance", "candidate_side": "LONG"}
    )
    assert intel_res["core_decision"]["final_decision"] == "SKIP"
    assert intel_res["core_decision"]["reason"] == BLOCKED_BLACKLIST_REASON


@pytest.mark.asyncio
async def test_webhook_service_blocks_blacklisted_and_sub_1b():
    fake_settings = SimpleNamespace(
        webhook_url="http://127.0.0.1:8082/webhook/binance",
        demo_training_lab_enabled=True,
    )
    svc = WebhookService(settings=fake_settings)
    res_bl = await svc.send_signal(
        {"symbol": "WLFIUSDT", "side": "LONG", "exchange": "binance", "mode": "LIVE"}
    )
    assert res_bl["success"] is False
    assert res_bl["error"] == BLOCKED_BLACKLIST_REASON

    res_cap = await svc.send_signal(
        {
            "symbol": "SUIUSDT",
            "side": "LONG",
            "exchange": "binance",
            "mode": "LIVE",
            "market_cap_usd": 800_000_000.0,
        }
    )
    assert res_cap["success"] is False
    assert res_cap["error"] == BLOCKED_MARKET_CAP_REASON


# ---------------------------------------------------------------------------
# 4. Market-Condition-Aware Tier 1 vs Tier 2 ($1B-$10B) Focus & Per-Coin Thread ID
# ---------------------------------------------------------------------------


def test_dynamic_tiering_and_regime_aware_universe_ranking():
    assert classify_coin_tier("BTC", 1_000_000_000_000.0) == "tier1_major"
    assert classify_coin_tier("SUI", 4_500_000_000.0) == "tier2_midcap"
    assert classify_coin_tier("MIDX", 900_000_000.0) == "ineligible"
    assert classify_coin_tier("INIT", 5_000_000_000.0) == "ineligible"

    assert classify_market_regime(adx_15m=26.0, atr_pct_15m=0.60, spread_pct=0.0001) == "trending"
    assert classify_market_regime(adx_15m=16.0, atr_pct_15m=0.20, spread_pct=0.0001) == "chop"
    assert classify_market_regime(adx_15m=25.0, atr_pct_15m=0.60, spread_pct=0.0005) == "chop"

    candidates = [
        PerpetualCandidate("binance", "BTC", "BTC/USDT:USDT", "BTCUSDT", "PERPETUAL", 1_000_000_000_000.0, "db", "tier1_major", 5_000_000_000.0, 0.0001),
        PerpetualCandidate("binance", "SUI", "SUI/USDT:USDT", "SUIUSDT", "PERPETUAL", 4_500_000_000.0, "db", "tier2_midcap", 600_000_000.0, 0.0002),
        PerpetualCandidate("binance", "INJ", "INJ/USDT:USDT", "INJUSDT", "PERPETUAL", 2_200_000_000.0, "db", "tier2_midcap", 300_000_000.0, 0.0002),
        PerpetualCandidate("binance", "INIT", "INIT/USDT:USDT", "INITUSDT", "PERPETUAL", 3_000_000_000.0, "db", "tier2_midcap", 100_000_000.0, 0.0002),
        PerpetualCandidate("binance", "SMALL", "SMALL/USDT:USDT", "SMALLUSDT", "PERPETUAL", 600_000_000.0, "db", "ineligible", 100_000_000.0, 0.0002),
    ]

    # Trending: eligible Tier 2 ($1B-$10B) prioritized ahead of Tier 1 majors; blacklisted & sub-$1B dropped
    trending_ranked = rank_universe_candidates(candidates, market_regime="trending")
    trending_syms = [c.base_asset for c in trending_ranked]
    assert "INIT" not in trending_syms
    assert "SMALL" not in trending_syms
    assert trending_syms[:2] == ["SUI", "INJ"]
    assert trending_syms[-1] == "BTC"

    # Chop: Tier 1 major prioritized ahead of Tier 2 mid-caps
    chop_ranked = rank_universe_candidates(candidates, market_regime="chop")
    chop_syms = [c.base_asset for c in chop_ranked]
    assert chop_syms[0] == "BTC"


def test_ev_scoring_boosts_tier2_in_trending_and_favors_tier1_in_chop():
    snap5 = SimpleNamespace(adx=24.0, volume_ratio=2.0)
    snap15 = SimpleNamespace(adx=26.0, volume_ratio=2.2, rsi=62.0)
    snap1h = SimpleNamespace(ema20=105.0, ema50=100.0)

    ev_t2_trend = score_candidate_ev(
        regime="Breakout", direction="long", snap5=snap5, snap15=snap15, snap1h=snap1h,
        risk_reward=1.5, tier="tier2_midcap", market_regime="trending", market_cap_usd=3_500_000_000.0,
    )
    ev_t1_trend = score_candidate_ev(
        regime="Breakout", direction="long", snap5=snap5, snap15=snap15, snap1h=snap1h,
        risk_reward=1.5, tier="tier1_major", market_regime="trending", market_cap_usd=500_000_000_000.0,
    )
    assert ev_t2_trend > ev_t1_trend

    ev_t2_chop = score_candidate_ev(
        regime="Breakout", direction="long", snap5=snap5, snap15=snap15, snap1h=snap1h,
        risk_reward=1.5, tier="tier2_midcap", market_regime="chop", market_cap_usd=3_500_000_000.0,
    )
    ev_t1_chop = score_candidate_ev(
        regime="Breakout", direction="long", snap5=snap5, snap15=snap15, snap1h=snap1h,
        risk_reward=1.5, tier="tier1_major", market_regime="chop", market_cap_usd=500_000_000_000.0,
    )
    assert ev_t1_chop > ev_t2_chop


def test_per_coin_thread_id_isolation_format():
    tid = build_coin_thread_id("OKX", "SUI/USDT:USDT", "5m")
    assert tid == "perp_breakout:okx:SUI/USDT:USDT:5m"
