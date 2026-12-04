from datetime import datetime, timezone

from services.risk_guards import (
    SYMBOL_HOUR_BLOCKLISTED,
    clear_hourly_loss_tracker,
    evaluate_symbol_prefilter,
    get_hourly_whitelist_focus,
)


def test_morpho_long_blocked_only_in_hour_00_utc3():
    clear_hourly_loss_tracker()
    # 2026-12-04 21:27 UTC == 2026-12-05 00:27 UTC+3
    dt_0027_utc3 = datetime(2026, 12, 4, 21, 27, tzinfo=timezone.utc)
    res_long = evaluate_symbol_prefilter("MORPHOUSDT", side="LONG", now_utc=dt_0027_utc3)
    assert res_long["approved"] is False
    assert res_long["reason"] == SYMBOL_HOUR_BLOCKLISTED
    assert res_long["hour_utc3"] == 0

    res_short = evaluate_symbol_prefilter("MORPHOUSDT", side="SHORT", now_utc=dt_0027_utc3)
    assert res_short["approved"] is True

    # 2026-12-04 22:00 UTC == 2026-12-05 01:00 UTC+3
    dt_0100_utc3 = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)
    res_next_hour = evaluate_symbol_prefilter("MORPHOUSDT", side="LONG", now_utc=dt_0100_utc3)
    assert res_next_hour["approved"] is True


def test_hour_23_whitelist_focus_symbols():
    focus = get_hourly_whitelist_focus(23)
    symbols = [item["symbol"] for item in focus]
    assert symbols[:4] == ["SOL", "LIT", "KAS", "ETC"]
    assert all(item["preferred_side"] == "SHORT" for item in focus[:4])
