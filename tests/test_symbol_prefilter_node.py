"""Unit tests for the fast (<0.05ms), purely in-memory Trade Execution Pre-Filter Node."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from graph.intelligence_core_graph import run_deterministic_prefilter
from graph.nodes import ai_gatekeeper_node, evaluate_breakout_node, execute_trade_node
from models.state import BreakoutSignal, create_initial_state
from services.coin_universe_service import PerpetualCandidate
from services.opportunity_hunter import OpportunityHunter
from services.risk_guards import (
    HARD_BLACKLIST,
    SECONDARY_BLACKLIST,
    SYMBOL_BLACKLISTED_HARD,
    SYMBOL_BLACKLISTED_SECONDARY,
    evaluate_symbol_prefilter,
    normalize_base_asset,
)
from services.webhook_service import WebhookService


HARD_ASSETS = [
    "INIT", "XRP", "WLD", "ADA", "ONDO", "AVAX", "DOGE", "FIL", "ETC", "BTC", "ZEC", "SKY", "1000PEPE", "ARB",
]

SECONDARY_ASSETS = [
    "TRX", "SEI", "LIT", "BTW", "VVV", "BNB", "BLUR", "MNT", "JUP", "AAVE", "NEAR", "QNT", "MORPHO", "JST", "XAU",
]

APPROVED_ASSETS = ["ETH", "SOL", "LINK", "SUI", "XMR", "APT", "OP", "INJ", "ATOM"]


@pytest.mark.parametrize("base", HARD_ASSETS)
def test_hard_blacklist_rejects_all_variants_with_zero_override(base):
    assert base in HARD_BLACKLIST
    for variant in (base, f"{base}USDT", f"{base}-USDT-SWAP", f"{base}/USDT:USDT", f"{base}-PERP", f"{base.lower()}usdt"):
        res = evaluate_symbol_prefilter(variant)
        assert res == {
            "approved": False,
            "normalized_symbol": base,
            "reason": SYMBOL_BLACKLISTED_HARD,
        }
        # Never overridable even when allow_secondary_override=True
        res_ovr = evaluate_symbol_prefilter(variant, allow_secondary_override=True)
        assert res_ovr["approved"] is False
        assert res_ovr["reason"] == SYMBOL_BLACKLISTED_HARD


@pytest.mark.parametrize("base", SECONDARY_ASSETS)
def test_secondary_blacklist_rejects_by_default_and_allows_explicit_override(base):
    assert base in SECONDARY_BLACKLIST
    for variant in (base, f"{base}USDT", f"{base}-USDT-SWAP", f"{base}/USDT:USDT"):
        res = evaluate_symbol_prefilter(variant)
        assert res == {
            "approved": False,
            "normalized_symbol": base,
            "reason": SYMBOL_BLACKLISTED_SECONDARY,
        }
        res_ovr = evaluate_symbol_prefilter(variant, allow_secondary_override=True)
        assert res_ovr == {
            "approved": True,
            "normalized_symbol": base,
            "reason": "OK",
        }


@pytest.mark.parametrize("base", APPROVED_ASSETS)
def test_approved_symbols_pass_with_normalized_base(base):
    assert normalize_base_asset(f"{base}-USDT-SWAP") == base
    res = evaluate_symbol_prefilter(f"{base}/USDT:USDT")
    assert res == {
        "approved": True,
        "normalized_symbol": base,
        "reason": "OK",
    }


@pytest.mark.asyncio
async def test_prefilter_enforced_across_hunter_nodes_core_and_webhook():
    hunter = OpportunityHunter(gateway=MagicMock())
    hunter._fetch_bundle = AsyncMock(side_effect=AssertionError("Must not fetch OHLCV for blacklisted coin"))
    cand_hard = PerpetualCandidate("okx", "BTC", "BTC/USDT:USDT", "BTCUSDT", "PERPETUAL", 1_000_000_000_000.0)
    assert await hunter.evaluate_candidate(cand_hard) is None
    exec_res = await hunter._execute_with_retry(cand_hard, SimpleNamespace(symbol="BTC/USDT:USDT"), None)
    assert exec_res == {"ok": False, "error": SYMBOL_BLACKLISTED_HARD}

    state = create_initial_state(symbols=["XRP/USDT:USDT", "BNB-USDT-SWAP"], exchange="bybit")
    eval_out = await evaluate_breakout_node(state)
    assert eval_out["errors"]["XRP/USDT:USDT"] == SYMBOL_BLACKLISTED_HARD
    assert eval_out["errors"]["BNB-USDT-SWAP"] == SYMBOL_BLACKLISTED_SECONDARY

    sig = BreakoutSignal(
        symbol="DOGE/USDT:USDT",
        direction="long",
        entry_price=0.2,
        breakout_price=0.19,
        breakout_strength=1.1,
        volume_ratio=2.0,
        atr=0.005,
        atr_pct=1.0,
        stop_loss=0.195,
        take_profit=0.21,
        take_profit_1=0.21,
        take_profit_2=0.22,
        take_profit_3=0.23,
        breakeven_price=0.2,
        risk_reward=1.5,
        donchian_high=0.205,
        donchian_low=0.19,
        confirmed=True,
    )
    gstate = create_initial_state(symbols=["DOGE/USDT:USDT"], exchange="binance")
    gstate["breakout_signals"]["DOGE/USDT:USDT"] = sig
    gstate["market_data"]["DOGE/USDT:USDT"] = MagicMock()
    ai_out = await ai_gatekeeper_node(gstate)
    assert ai_out["ai_decisions"]["DOGE/USDT:USDT"].action == "reject"
    assert ai_out["ai_decisions"]["DOGE/USDT:USDT"].reasoning == SYMBOL_BLACKLISTED_HARD

    exec_out = await execute_trade_node(gstate)
    assert exec_out["execution_results"]["DOGE/USDT:USDT"]["error"] == SYMBOL_BLACKLISTED_HARD

    pf = run_deterministic_prefilter(symbol="AVAXUSDT", side="SHORT", market_snapshot={})
    assert pf["passed"] is False
    assert SYMBOL_BLACKLISTED_HARD in pf["reasons"]

    wh = WebhookService(settings=SimpleNamespace(webhook_url="http://127.0.0.1:8082/webhook/binance"))
    wh_res = await wh.send_signal({"symbol": "NEARUSDT", "side": "LONG", "exchange": "binance"})
    assert wh_res == {"success": False, "error": SYMBOL_BLACKLISTED_SECONDARY}
