from datetime import datetime, timezone

import pytest

from config.blacklist import BLOCKED_BLACKLIST, is_hard_blacklisted
from services.risk_guards import (
    acquire_entry_inflight_lock,
    clear_entry_inflight_locks,
    clear_hourly_loss_tracker,
    evaluate_symbol_prefilter,
    evaluate_unified_entry_gate,
)
from services.strategy_brain_db import STRATEGY_B_ID, StrategyBrainDB


@pytest.mark.parametrize(
    "variant",
    [
        "SUI",
        "sui",
        "SUIUSDT",
        "SUI-USDT-SWAP",
        "SUI/USDT:USDT",
        "SUI_USDT_SWAP",
        "SUI-PERP",
        "SUIUSDC",
        "ADA",
        "ADAUSDT",
        "ADA-USDT-SWAP",
        "ADA/USDT:USDT",
    ],
)
def test_sui_and_ada_permanently_hard_blacklisted_zero_bypass(variant: str):
    clear_hourly_loss_tracker()
    blocked, base = is_hard_blacklisted(variant)
    assert blocked is True
    assert base in {"SUI", "ADA"}

    # Zero bypass even with allow_secondary_override=True
    pf = evaluate_symbol_prefilter(
        variant,
        side="SHORT",
        allow_secondary_override=True,
        now_utc=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    assert pf["approved"] is False
    assert pf["reason"] == BLOCKED_BLACKLIST


def test_unified_entry_gate_blocks_rogue_scanner_long_and_duplicates(tmp_path, monkeypatch):
    clear_hourly_loss_tracker()
    clear_entry_inflight_locks()
    brain = StrategyBrainDB(db_path=tmp_path / "brain.sqlite")
    brain.stop_and_switch_strategy("strategy_baseline", STRATEGY_B_ID, reason="Bidirectional + override test")
    monkeypatch.setattr("services.strategy_brain_db.get_strategy_brain_db", lambda: brain)

    # 0. Default strategy_b allows both LONG and SHORT
    res_long_default = evaluate_unified_entry_gate(
        "SOLUSDT",
        side="LONG",
        broker="okx",
        source="SCANNER",
        open_positions=[],
        now_utc=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    assert res_long_default["approved"] is True

    # 1. Explicit SHORT-only config still blocks rogue SCANNER LONG
    brain.register_strategy(
        STRATEGY_B_ID,
        "Strategy B (SHORT-only override)",
        {"allowed_sides": ["SHORT"], "long_entries_block_reason": "long_entries_disabled_downtrend"},
        status="ACTIVE",
    )
    res_long = evaluate_unified_entry_gate(
        "SOLUSDT",
        side="LONG",
        broker="okx",
        source="SCANNER",
        open_positions=[],
        now_utc=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    assert res_long["approved"] is False
    assert res_long["reason"] == "long_entries_disabled_downtrend"

    # 2. Valid SHORT on non-blacklisted symbol approved when no duplicate exists
    res_short = evaluate_unified_entry_gate(
        "SOLUSDT",
        side="SHORT",
        broker="okx",
        source="SCANNER",
        open_positions=[],
        now_utc=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    assert res_short["approved"] is True

    # 3. Duplicate open position on same (broker, normalized_symbol) rejected
    res_dup = evaluate_unified_entry_gate(
        "SOL-USDT-SWAP",
        side="SHORT",
        broker="okx",
        source="SCANNER",
        open_positions=[{"broker": "okx", "symbol": "SOLUSDT"}],
        now_utc=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    assert res_dup["approved"] is False
    assert res_dup["reason"] == "SKIP: duplicate_open_position"

    # 4. In-flight entry lock blocks concurrent duplicate on same (broker, symbol)
    assert acquire_entry_inflight_lock("bybit", "ETHUSDT", ttl_seconds=30.0) is True
    assert acquire_entry_inflight_lock("bybit", "ETH-USDT-SWAP", ttl_seconds=30.0) is False
    res_inflight = evaluate_unified_entry_gate(
        "ETHUSDT",
        side="SHORT",
        broker="bybit",
        source="SCANNER",
        open_positions=[],
    )
    assert res_inflight["approved"] is False
    assert res_inflight["reason"] == "SKIP: duplicate_open_position"
    clear_entry_inflight_locks()
