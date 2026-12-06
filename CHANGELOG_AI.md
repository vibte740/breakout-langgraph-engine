# CHANGELOG_AI.md — Breakout LangGraph Engine

Newest first. Each entry records what changed, why, and any operational impact.
Human- and AI-readable. Update this file in the same change as the code.

---

## 2026-12-06 — v1.6.0 — Producer/consumer order pipeline, 60s hard cap, 1.0x volume gates

### Added

- **`position_checker` graph entry node** (`services/position_checker.py`,
  `graph/nodes.py`):
  - Enforces the non-negotiable **60s** position timeout first, every cycle,
    with a reduceOnly market close routed through the receiver guardian action
    `EXIT_ON_BOUNCE` (the receiver rejects automated `CLOSE`).
  - Pops the top fresh order from `vibte:order_list_queue`, fetches the live
    market price, re-anchors entry/SL/TP to it, and dispatches Market
    immediately.
  - Deterministic rotation on failure, then a non-blocking ≤4s LLM assist,
    then A2A escalation.
- **`order_list` producer node** (`services/order_list_producer.py`):
  deterministic EMA 9/21/50 + RSI slope + ATR + `RVOL >= 1.0` + spread scan,
  balance/minNotional sizing, 5x isolated, ROI brackets SL 7.5% / TP1 8.0% /
  TP2 12.0%, `strategy` / `strategy_detail` tags.
- **Redis ready-order queue** (`services/order_list_queue.py`):
  key `vibte:order_list_queue`, zset + payload hash, max depth 10, 45s TTL,
  same-symbol atomic replacement, candle-bucketed `signal_id` dedupe,
  in-process memory fallback.
- **Order utilities** (`services/order_utils.py`):
  `confirmed_direction`, `reprice_signal_to_market`.
- **A2A escalator** (`services/a2a_escalator.py` + `core/a2a_escalator.py`):
  JSON-RPC `tasks/send` / `message/send`, per-endpoint timeout, dedupe
  cooldown, no-op when `A2A_AGENT_ENDPOINTS` is empty.
- **Settings**: `order_list_*`, `position_checker_*`, `a2a_*` blocks.
- **State fields**: `position_checker_*`, `order_list_*` in
  `models/state.py`.
- **Telemetry**: `order_list` + `position_checker` snapshots in
  `services/live_telemetry.py`; receiver `/panel/status` widgets.
- **Tests**: `tests/test_order_queue_pipeline.py` covers TTL/dedupe, live
  re-price, 60s close precedence, LLM outage resilience and A2A escalation.
- **Docs**: `AGENTS.md`, `ARCHITECTURE_STATE.md`, `CHANGELOG_AI.md`
  (+ `CLAUDE.md` symlink) and `/root/PROJECT_CONTEXT.md`.

### Changed

- Workflow entry is now `position_checker → order_list → hourly_scanner`.
- **Volume gates are strictly 1.0x**: `MIN_VOLUME_RATIO`,
  `MIN_REGIME_VOLUME_RATIO`, `SHORT_CONTINUATION_MIN_VOLUME_RATIO`,
  `order_list_min_rvol`, and all `RVOL >= 1.0` checks in
  `strategy_service`, `micro_scalp_strategies`, `scalp_strategy_factory`,
  `market_structure.anti_pump_rejection` and graph nodes.
- `MAX_POSITION_HOLD_SECONDS=60` is enforced in both engine and receiver.
- Sizing profile: min margin `2.5 USDT` at 5x isolated; min notional from the
  exchange.
- Version bumped to `1.6.0`.

### Fixed

- Stale fixtures/tests updated to the new 60s precedence contract (flip and
  stagnation rules cannot fire after the hard cap).
- MTF/micro volume fixtures, guardian/flip/rag fixtures, hunter candles and
  demo-lab fixtures aligned with the new gates.
- Hermetic strategy-brain pinning in tests.

### Operational impact

- Redis must be reachable for the shared queue; otherwise the memory fallback
  keeps the engine alive but the receiver will not see queued orders.
- `/panel/status` now shows `Ready Order Queue` and `Position Checker`
  widgets.
- Full suite: **376 passed** (`python3 -m pytest -q`).

---

## 2026-12-03 — prior baseline

See `docs/CHANGES_2026-12-03*.md` and `docs/SYSTEM_PRD_AND_ARCHITECTURE.md`
for the MTF regime-momentum migration, 5x hybrid scalping, 25% live sizing,
min-margin replenish and stall fixes.
