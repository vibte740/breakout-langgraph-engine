# 2026-12-03 — Minimum Meaningful Margin + Per-Broker Replenishment

## 1. Minimum position margin floor

Receiver sizing (`core/trading_defaults.py::calculate_balance_pct_sizing`):

```text
max_allowed_margin = 0.80 * target_balance
remaining_headroom = max(0, max_allowed_margin - used_margin)
desired_margin     = 0.25 * target_balance
trade_margin       = min(desired_margin, remaining_headroom)

if trade_margin < 15.0:
    if free_balance >= 15.0 and headroom >= 15.0:
        trade_margin = 15.0
    else:
        reject: insufficient_balance_for_min_margin
```

- `POSITION_BALANCE_PCT=0.25`
- `MAX_TOTAL_MARGIN_PCT=0.80` (3 × 25% positions fit)
- `MIN_MARGIN_USDT=15.0`
- `MIN_NOTIONAL_USDT=75.0` (15 USDT × 5x)
- Exchange `minQty` / `minNotional` still apply.
- No $2.50–$3.00 dust positions: either the trade is at least 15 USDT margin /
  75 USDT notional, or it is rejected cleanly.

Engine mirrors the floor in `graph/nodes.py` for its internal quantity estimate:
`min_position_margin_usdt=15`, `min_position_notional_usd=75`.

## 2. Per-broker replenishment

- `services/replenishment.py`:
  - `broker_open_counts()` / `broker_open_symbols()`.
  - `ReplenishTracker` keeps per-broker counts (Demo positions from the engine
    monitor + LIVE counts from the receiver).
  - Emits `POSITION_CLOSED_REPLENISH | Broker=... | Closed=... | OpenNow=N/3`.
  - `wait_for_replenish()` wakes the scanner immediately on a close.
- Receiver `POST /internal/live-positions` returns read-only Bybit/OKX LIVE
  position counts (shared-secret authenticated).
- `graph/workflow.py`:
  - Fast 1s loop syncs positions and observes per-broker counts.
  - Main loop reports `TICK_CHECK | ... per_broker={...} | below_min=[...]`.
  - Any broker below `MIN_POSITIONS_PER_BROKER=3` triggers a scan, prioritizing
    candidates for the short broker.
  - Sleep is replaced by `wait_for_replenish()`; a close event wakes the ticker
    with zero added sleep.
  - `MAX_CONCURRENT_POSITIONS=15` (3 per broker/mode group).

## 3. Tests

- `tests/test_min_margin_and_replenish.py`
  - tiny risk sizing is bumped to at least 75 USDT notional,
  - 3 → 2 positions sets the immediate replenish event,
  - LIVE counts count toward the per-broker minimum,
  - per-broker grouping.
- Receiver `test_balance_pct_sizing.py`
  - 25% of $50 is bumped to $15 / $75,
  - $10 free balance is rejected (`insufficient_balance_for_min_margin`),
  - 3 × 25% fits under 80%; 4th is capped by remaining headroom,
  - OKX ctVal still exact.

## 4. Deployment

- Engine pytest: 93 passed.
- Receiver targeted pytest: 26 passed.
- ROI/panel scripts passed.
- Both containers rebuilt and restarted.
