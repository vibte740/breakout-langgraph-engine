# CHANGELOG_AI.md — Breakout LangGraph Engine

Newest first. Each entry records what changed, why, and any operational impact.
Human- and AI-readable. Update this file in the same change as the code.

---

## 2026-12-07 — v1.6.6 — Strategy D adaptive LLM-gated scalping exit engine

### Why

Strategy D used fixed dollar/percent thresholds for every position, which
under-earns on clean momentum and gives back profit on fading moves. The exit
must combine net PnL in USDT, PnL relative to notional, fees + slippage,
ATR-implied movement and peak-to-current drawdown, and DeepSeek must be able
to tag each entry as a fast `grab` or a runner `extend`.

### Changed

- New `services/strategy_d_adaptive_exit.py` (pure, no I/O):
  `AdaptiveExitConfig` (all env-overridable), `TradeSnapshot`,
  `adaptive_targets()`, `evaluate_adaptive_exit()`, `momentum_score()`,
  `resolve_lane()` / `normalize_lane()`. Deterministic lanes:
  `grab` (close at `>= $0.01` or `>= 0.01%` net; cut if negative at 5s) and
  `extend` (adaptive TP1 at 30s, 50% partial on strong momentum, adaptive
  trailing, 90s stagnation, 120s weak momentum, 300s cap, fee+slippage hard
  stop).
- `services/tiny_profit.py`: `TinyProfitConfig.adaptive`, lane /
  ATR / initial-qty / TP1 / realized-PnL state, per-tick price history and
  momentum, `partial_close()`, and an adaptive `on_tick` that returns
  `HOLD | TRAILING_PROFIT | PARTIAL_CLOSE | CLOSE_MAKER | CLOSE_MARKET`.
- `services/strategy_d_session_manager.py`: persists lane/ATR/TP1/realized
  fields (with SQLite migration), adds `tick_one()` for the per-position node,
  `_tick_session()` (shared with `tick_all`), `_attempt_partial_close()`, an
  `advisor` hook for soft exits, and a `close_partial()` executor method.
- `services/strategy_d_exit_advisor.py` (new): timeout-bounded DeepSeek
  `HOLD | PARTIAL | CLOSE` soft-exit advisor, fail-open to deterministic.
- `graph/nodes.py`: new `strategy_d_position_session_node` (one session per
  invocation). `graph/workflow.py`: the 1s loop now fetches live positions
  once and runs one node per active session instead of `tick_all`.
- `services/position_checker.py`: DeepSeek selection prompt returns
  `lane` + `confidence`; deterministic fast ticks derive the lane from ATR and
  score; lane/ATR flow through `strategy_detail`, `begin_pending_entry` and
  `activate_session`.
- Receiver `app/main.py`: `CLOSE_PARTIAL` action performs a reduce-only market
  close of a fraction while keeping the resting SL/TP for the remainder.

### Tests

- New `tests/test_strategy_d_adaptive_exit.py` (lane/target/precedence
  branches) and a rewritten `tests/test_strategy_d_session_manager.py`
  (grab, extend TP1 partial + trailing + drawdown, stagnation maker, early
  adverse, hard stop, 300s cap, per-position node isolation).
- Full engine suite: `443 passed`, same 3 pre-existing unrelated failures
  (`test_cross_broker_guards`, two `test_hourly_policy_guards`).

---

## 2026-12-07 — v1.6.4 — Strategy D 2-gate + weighted setup score (no 100% rejection)

### Why

The previous all-or-nothing `AND` gate stack rejected nearly every 1m setup:
one weak metric (body, RVOL, ADX, extension, liquidity) vetoed the whole trade.
That caused long no-trade droughts while still admitting the occasional bad
trade. Entry quality is now a small set of true safety gates plus a graded
score.

### Changed

- **Only three hard safety gates remain** in `strategy_d_scalper.py`:
  1. 5m trend alignment (`5m close > EMA20` LONG / `< EMA20` SHORT).
  2. Non-exhausted RSI(7): LONG `42-65`, SHORT `35-58`.
  3. Spread `<= 0.08%`; execution guards for open position / duplicate candle /
     900s post-SL cooldown. `max_per_side = 1` is now enforced **globally per
     direction** (max 1 LONG + 1 SHORT = 2 concurrent), not per broker.
- **Weighted 0-100 setup score** replaces single-metric hard failures:
  - 1m EMA9 directional alignment: `+25`
  - 2-bar high/low breakout: `+30` (`+15` for a 1-bar break)
  - RVOL `>= 0.90`: `+25` (`+15` when `>= 0.75`)
  - Candle body `>= 0.35`: `+20` (`+10` when `>= 0.25`)
  - Approve at `score >= 65`; `55-65` is WATCHLIST; `85+` is STRONG.
- Liquidity, ATR, ADX, VWAP and overextension are no longer hard vetoes.
- `tiny_profit.py` entry mirrors updated to `max_spread_pct=0.0008`,
  `min_rvol=0.90`, `min_body_ratio=0.35`, keeping `max_per_side=1` and the
  900s SQLite-backed symbol cooldown.
- Receiver Strategy D spread cap raised to `0.08%` to match the engine.
- Tests cover each hard gate, partial/full score tiers, the 65-point approval
  boundary, and the global per-direction cap.

---

## 2026-12-07 — v1.6.3 — Zero naked positions + stricter Strategy D entry quality

### Why

Live Strategy D shorts entered exhausted 1m extremes with dead volume and wide
spreads, then sat naked without exchange-side TP legs. That produced immediate
adverse moves and liquidation exposure.

### Changed

- **Mandatory native bracket**: every Strategy D entry now sends an explicit
  reduce-only catastrophe SL (`protective_stop_price`, `~0.51%`) **and** a
  native TP (`take_profit_price`, `+0.50%` price = `+2.5% ROI` at 5x).
  `backstop_only` no longer means "no TP".
- **Self-heal on every checker tick** (`3s` throttle): any Strategy D position
  missing SL or TP is repaired through the receiver
  `ATTACH_STRATEGY_D_PROTECTION` action; the receiver retries 3x and
  emergency-closes with `EMERGENCY_NO_SL_ROLLBACK` if SL cannot be verified.
- **5m + 1m trend alignment**: `5m close > EMA20` for LONG and `< EMA20` for
  SHORT; a true 5m feed is fetched by `position_checker`, with a complete-5m
  resample fallback for backtests.
- **Sweet-spot gates**: LONG RSI 46-64, SHORT 36-54, RVOL >= 1.15, body >= 0.45,
  spread <= 0.05%, 3-bar 1m breakout/breakdown.
- **Risk caps**: `max_per_side = 1` (max 2 concurrent), global
  `1 symbol = 1 position` queue claim, and a SQLite-backed `900s` post-SL
  symbol cooldown that survives restarts.
- Tests cover bracket pricing, naked-position healing, rollback, cooldown
  persistence, 5m counter-trend rejection, and the in-memory global dedupe.

---

## 2026-12-06 — v1.6.2 — 5-position floor routing, $0.50 lifetime profit exit, 12s loop

### Why

The graph still ended after `position_checker` regardless of how many positions
were open, so a flat or thin book could park until the next monitor tick. The
fee-aware exit also fired on any positive net PnL, which closed marginal
+$0.01–$0.10 trades and paid fees for no useful gain.

### Changed

- **Exact scalp exit ladder** (`npnl` = unrealized PnL minus estimated exit fee):
  `t>60s & npnl>=+$0.12` → `LIFETIME_60S_PROFIT_EXIT`;
  `peak>=+$0.06 & npnl<=+$0.02` → `LIFETIME_GIVEBACK_GUARD`;
  `t>=180s & npnl<+$0.03` → `LIFETIME_180S_TIME_STOP`;
  `t>=300s` → `LIFETIME_300S_MAX_HOLD_EXIT`. **Scope: scalp lanes only**
  (`parallel_scalp_node`, `STRATEGY_B/E`, `scalp_*`, `POSITION_CHECKER`,
  `micro_scalp`). `mtf_regime_momentum_15m` and untagged/EXTERNAL positions
  keep their own exchange-side TP/SL. Implemented in the receiver 1s reaper
  and the engine `position_checker` / 1s guardian backup.
- **Graph routing**: `position_checker` now conditionally routes to the entry
  pipeline when `open_count < MIN_OPEN_POSITIONS (5)`, otherwise to the new
  `manage_positions` node. The outer `run_continuous` loop runs every **12s**
  and re-enters the checker; it no longer parks at `END` after a thin book.
- **Stale-lock purge**: when below the 5-position floor the checker clears
  in-memory entry/idempotency locks; confirmed closes also clear the matching
  LangGraph `guardian`/`position_checker` thread rows best-effort.
- **Config**: `MIN_OPEN_POSITIONS=5`,
  `POSITION_CHECKER_LOOP_INTERVAL_SECONDS=12`,
  `POSITION_CHECKER_PROFIT_LOCK_MIN_NET_PNL_USDT=0.10`,
  `POSITION_PROFIT_LOCK_MIN_NET_PNL_USDT=0.50`; `MAX_CONCURRENT_POSITIONS`
  stays `10` (≥ 6).

---

## 2026-12-06 — v1.6.1 — Always-on zero-idle position_checker + fee-aware 60s profit lock

### Why

After the `12:58:52` closes (`LINK-USDT-SWAP`, `QNTUSDT`, `TAOUSDT`) the book
sat at **0 open positions**. `position_checker` was only a passive per-coin
graph node and only consumed `vibte:order_list_queue`; when the producer had no
1.0x setups and the scanner rejected every coin with
`no_qualifying_setup_on_live_candles`, the queue was empty and nothing refilled
the book.

### Added

- **Always-on background loop** (`PositionChecker.run_forever` /
  `start_background`): every **3s** independently of per-coin graph candidates,
  with a **60s** LLM audit/recovery pass. Wired in
  `graph/workflow.py::run_continuous` and stopped cleanly with the engine.
- **Zero-idle direct live scan** in `services/position_checker.py`:
  - liquid 18-symbol universe (`SOLUSDT … QNTUSDT`)
  - live 1m/5m closes vs EMA9/EMA21, RSI, `spread <= 0.15%`,
    `RVOL >= 0.70`
  - top-8 candidates + broker balances → DeepSeek selection of 3–5
    directional setups with a **4s** timeout
  - failure logs `[LLM_FALLBACK_DETERMINISTIC]` and ranks deterministically
  - direct execution via `POST /webhook/{broker}?sync=true`, tagged
    `strategy=POSITION_CHECKER` / `strategy_detail`, SL `7.5%` ROI, TP1 `8.0%`
    ROI, `MIN_MARGIN_USDT=2.5` at 5x isolated, per-broker headroom assignment
- **Wake & Scan** (`services/internal_control_server.py`) now also triggers an
  immediate `position_checker` pass (`force_llm=True`) and includes its opened
  positions in the response/dispatched count.
- **Direct-scan robustness** (`services/position_checker.py`): warm the
  exchange market maps before the concurrent 18-symbol fan-out (a cold
  `MarketService` previously raced on `load_markets()` and returned 0/0
  candles for all but the first two symbols), apply the engine's
  `evaluate_symbol_prefilter` guard before ranking, and keep recently rejected
  symbols out of selection for
  `POSITION_CHECKER_DIRECT_REJECT_COOLDOWN_SECONDS` (default 90s) so a blocked
  top candidate rotates to the next one instead of starving the book.
- **Webhook sync routing** (`services/webhook_service.py`): payloads with
  `immediate_sync`/`sync` append `?sync=true` so the engine sees the real
  fill instead of a 202 async ack. `POSITION_CHECKER` uses the $2.50 minimum
  margin lane.

### Changed

- **Position lifetime** is now fee-aware: at `held >= 60s` close only when net
  PnL after round-trip taker fees is **positive**; otherwise hold for recovery
  until the **300s** absolute safety cap, then close regardless of PnL. The
  receiver reaper implements the same rule (see receiver v2.8.1).
- `position_checker` now fills up to `position_checker_target_positions`
  (default 6) even when some positions are already open, instead of only
  acting on a flat book.

### Tests

- `tests/test_order_queue_pipeline.py` extended: fee-aware hold vs 60s close,
  300s safety close, zero-idle direct live scan filling 3 positions across
  brokers, LLM-selected setup, deterministic fallback, sync payload tags.
- Full engine suite: **399 passed** (`python3 -m pytest -q`).

### Live verification (2026-12-06)

`Wake & Scan` → `position_checker` direct live entries on all three brokers:

```
[POSITION_CHECKER] DIRECT_LIVE_ENTRY | broker=bybit symbol=LINKUSDT side=SHORT source=deterministic rvol=2.095 rsi=50.0 live_entry=7.45300000
[POSITION_CHECKER] DIRECT_LIVE_ENTRY | broker=binance symbol=WLDUSDT side=LONG source=deterministic rvol=2.214 rsi=50.0 live_entry=0.19950000
[POSITION_CHECKER] DIRECT_LIVE_ENTRY | broker=okx symbol=TAOUSDT side=LONG source=deterministic rvol=1.261 rsi=50.0 live_entry=151.93000000
```

Receiver accepted the matching live orders (`status=accepted`,
`sl_verified=True tp_verified=True`) on `/webhook/bybit`, `/webhook/binance`
and `/webhook/okx`. LLM audit hit the daily budget and logged
`[LLM_FALLBACK_DETERMINISTIC] reason=LLMBudgetExceeded`; the deterministic
selection completed the entries without stalling.

### Operational impact

- New settings/env: `POSITION_CHECKER_INTERVAL_SECONDS=3`,
  `POSITION_CHECKER_AUDIT_SECONDS=60`, `POSITION_CHECKER_TARGET_POSITIONS=6`,
  `POSITION_CHECKER_MIN_RVOL=0.70`,
  `POSITION_CHECKER_MAX_SPREAD_PCT=0.0015`,
  `POSITION_CHECKER_SCAN_TIMEOUT_SECONDS=20`,
  `POSITION_CHECKER_SCAN_BATCH_SIZE=6`,
  `POSITION_CHECKER_CYCLE_TIMEOUT_SECONDS=90`,
  `POSITION_CHECKER_SYNC_EXECUTION=true`, `WEBHOOK_TIMEOUT=20` and the
  `position_checker_*` profit-lock/safety/fee fields.
- The primary scanner/order_list volume gate remains **1.0x**; the 0.70 RVOL
  gate is only the dedicated zero-idle recovery lane.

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
