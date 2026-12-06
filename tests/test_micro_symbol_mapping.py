"""Raw <-> unified ccxt symbol mapping for the micro-scalp feed.

Contract under test:
  * ``BTCUSDT`` maps to ``BTC/USDT:USDT`` for every exchange-facing call
    (``watch_trades`` / ``watch_order_book`` / REST ticker fallback).
  * Bars, snapshots, strategy-brain keys and webhook payloads are stored
    under the *raw* ticker (``BTCUSDT``) — never the unified notation.
  * The runner normalizes a mixed-format watchlist to raw tickers.
"""
from __future__ import annotations

from services.micro_scalp_runner import parse_micro_symbols
from services.micro_timeframe_feed import (
    MicroBarAggregator,
    MicroFeed,
    raw_symbol,
    unified_symbol,
)

RAW_MAJORS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "LTCUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "TRXUSDT", "ARBUSDT",
]


# --------------------------------------------------------------------------- #
# pure mapping helpers
# --------------------------------------------------------------------------- #
def test_unified_symbol_maps_raw_tickers() -> None:
    assert unified_symbol("BTCUSDT") == "BTC/USDT:USDT"
    assert unified_symbol("ETHUSDT") == "ETH/USDT:USDT"


def test_unified_symbol_is_idempotent() -> None:
    assert unified_symbol("BTC/USDT:USDT") == "BTC/USDT:USDT"
    assert unified_symbol(unified_symbol("SOLUSDT")) == unified_symbol("SOLUSDT")


def test_unified_symbol_maps_all_watchlist_majors() -> None:
    for sym in RAW_MAJORS:
        u = unified_symbol(sym)
        base = sym[:-4]
        assert u == f"{base}/USDT:USDT"


def test_raw_symbol_is_inverse_of_unified() -> None:
    assert raw_symbol("BTC/USDT:USDT") == "BTCUSDT"
    assert raw_symbol("BTC/USDT") == "BTCUSDT"
    for sym in RAW_MAJORS:
        assert raw_symbol(unified_symbol(sym)) == sym


def test_raw_symbol_passes_raw_through() -> None:
    assert raw_symbol("BTCUSDT") == "BTCUSDT"
    assert raw_symbol(" btcusdt ") == "BTCUSDT"


# --------------------------------------------------------------------------- #
# feed wiring: unified for ccxt, raw for the aggregator
# --------------------------------------------------------------------------- #
def test_feed_builds_unified_ccxt_map_with_raw_keys() -> None:
    feed = MicroFeed("bybit", ["BTCUSDT", "ETHUSDT"], MicroBarAggregator())
    assert feed.symbols == ["BTCUSDT", "ETHUSDT"]                      # internal keys raw
    assert feed._ccxt_map["BTCUSDT"] == "BTC/USDT:USDT"                # exchange-facing unified
    assert feed._ccxt_map["ETHUSDT"] == "ETH/USDT:USDT"


def test_feed_ingests_bars_under_raw_key_not_unified() -> None:
    agg = MicroBarAggregator()
    agg.on_trade("BTCUSDT", 1_730_000_000_000, 43_250.0, 0.01, "buy")   # feed handlers pass raw
    snap = agg.snapshot("BTCUSDT", now_ms=1_730_000_000_500)
    assert snap is not None
    assert snap["symbol"] == "BTCUSDT"
    assert snap["price"] == 43_250.0
    # the unified notation is never an aggregator key
    assert agg.snapshot("BTC/USDT:USDT") is None
    assert "BTC/USDT:USDT" not in agg.symbols


def test_tick_size_registry_uses_raw_keys() -> None:
    feed = MicroFeed("bybit", ["BTCUSDT"], MicroBarAggregator())
    feed.tick_size["BTCUSDT"] = 0.1
    assert "BTC/USDT:USDT" not in feed.tick_size


# --------------------------------------------------------------------------- #
# runner watchlist normalization
# --------------------------------------------------------------------------- #
def test_parse_micro_symbols_accepts_mixed_formats() -> None:
    raw = "BTC/USDT:USDT, ethusdt ,SOLUSDT,ETH/USDT:USDT,"
    assert parse_micro_symbols(raw) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def test_parse_micro_symbols_dedupes_and_preserves_order() -> None:
    assert parse_micro_symbols("BTCUSDT,BTCUSDT,ETHUSDT") == ["BTCUSDT", "ETHUSDT"]


def test_parse_micro_symbols_handles_empty_config() -> None:
    assert parse_micro_symbols("") == []
    assert parse_micro_symbols(" , , ") == []


def test_parse_micro_symbols_covers_full_watchlist() -> None:
    watch = ",".join(RAW_MAJORS)
    assert parse_micro_symbols(watch) == RAW_MAJORS
