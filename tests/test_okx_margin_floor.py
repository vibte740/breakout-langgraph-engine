"""OKX per-broker live margin floor tests."""

from __future__ import annotations

from config.settings import Settings
from services.opportunity_hunter import OpportunityHunter


def test_okx_585_balance_passes_350_floor(tmp_path):
    settings = Settings(_env_file=None)
    hunter = OpportunityHunter(
        settings=settings,
        gateway=None,
        state_path=tmp_path / "hunter.json",
    )

    # $5.85 * 0.85 = $4.97 headroom >= $3.50 floor on every small-balance venue.
    assert hunter._broker_margin_ok(
        "okx", {"okx": {"equity": 5.85, "used_margin": 0.0}}
    ) is True
    assert hunter._broker_margin_ok(
        "bybit", {"bybit": {"equity": 5.85, "used_margin": 0.0}}
    ) is True
    # Below the floor it is refused.
    assert hunter._broker_margin_ok(
        "bybit", {"bybit": {"equity": 3.90, "used_margin": 0.0}}
    ) is False


def test_okx_is_capped_to_one_live_slot(tmp_path):
    settings = Settings(_env_file=None)
    hunter = OpportunityHunter(
        settings=settings,
        gateway=None,
        state_path=tmp_path / "hunter.json",
    )

    assert hunter._target_per_broker("okx") == 1
    assert hunter._target_per_broker("binance") >= 2
    assert hunter._target_per_broker("bybit") >= 2


def test_okx_margin_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.okx_min_margin_usdt == 3.50
    assert settings.okx_max_margin_usdt == 3.80
    assert settings.okx_max_open_positions == 1
    assert 0.70 <= settings.okx_balance_allocation_pct <= 0.75
