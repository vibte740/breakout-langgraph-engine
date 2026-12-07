# ARCHITECTURE_STATE.md — Breakout LangGraph Engine

Last updated: 2026-12-06
Version: `1.6.0`
Status: **stable / shipped** — deterministic-first producer–consumer order pipeline.

## 1. Current topology

```
                    ┌───────────────────────────────┐
                    │        main.py monitor        │
                    │  (continuous graph cycles)    │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   position_checker (entry)    │
                    │  - enforce 60s hard close      │
                    │  - pop queue / re-price / fire │
                    │  - Tier-2 LLM, Tier-3 A2A      │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │          order_list           │
                    │  deterministic scan + queue   │
                    │  optional ≤4s LLM re-rank     │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │        hourly_scanner         │
                    └───────────────┬───────────────┘
                                    │
                         …existing graph nodes…

        Redis: vibte:order_list_queue (zset + payload hash)
        Files: data/order_list_state.json
               data/position_checker_state.json
```

The receiver (`../tv-webhook-receiver`) is the execution adapter and the
authoritative fast closer (1s reaper). The engine node is the queue consumer
and a belt-and-suspenders 60s enforcer.

## 2. Ready-order queue contract

- Key: `vibte:order_list_queue`
- Structure: sorted set (member = `SYMBOL`, score = `conviction`) plus hash
  `vibte:order_list_queue:payloads` (member = `SYMBOL`, value = JSON payload).
- Depth: `order_list_max_depth = 10`.
- TTL: `order_list_ttl_seconds = 45`. Expired items are removed on every
  read/write; Redis key expiry is only a leak guard.
- Same-symbol publish atomically replaces the previous order (no duplicates).
- Fallback: if Redis is unreachable the queue uses an in-process memory backend
  so the engine still trades and tests need no Redis.
- Read path: `snapshot(limit=...)` returns fresh orders sorted by conviction,
  decorated with `age_sec` / `expires_in`.
- Pop path: `position_checker` removes/consumes the top fresh order.

Payload fields: `symbol`, `broker`, `side`, `strategy`, `strategy_detail`,
`score`, `conviction`, `entry`, `sl`, `tp1`, `tp2`, ROI percentages,
`created_at`, `expires_at`.

## 3. Producer (`order_list`)

`services/order_list_producer.py`

Tier 1 — deterministic, zero LLM dependency:

1. Scan the liquid USDT perpetual universe (priority symbols first).
2. Evaluate candidates through the existing `OpportunityHunter` pipeline:
   - EMA 9/21/50 alignment
   - RSI slope / momentum
   - ATR / spread filters
   - `RVOL >= 1.0` (`order_list_min_rvol`)
   - max spread `order_list_max_spread_pct`
3. Pre-size 5x isolated margin from broker balance, respecting
   `order_list_min_margin_usdt` / `order_list_max_margin_usdt` /
   `order_list_min_notional_usdt`.
4. Compute ROI brackets: SL `7.5%`, TP1 `8.0%`, TP2 `12.0%`.
5. Publish ranked ready orders with `strategy` / `strategy_detail` tags.

Tier 2 — non-blocking LLM re-rank:

- DeepSeek receives the deterministic shortlist and may re-rank or veto.
- Hard timeout `order_list_llm_timeout_seconds = 4.0`.
- Any timeout / HTTP error / credit exhaustion / invalid JSON logs
  `[LLM_BYPASSED_FALLBACK_CODE]` and leaves the deterministic queue untouched.
- State: `data/order_list_state.json` with `status`, `depth`, `queued`,
  `llm_status`, `orders[]`.

Refresh throttle: `order_list_refresh_seconds = 2.0`.

## 4. Consumer (`position_checker`)

`services/position_checker.py`

Order of operations per cycle:

1. **Fee-aware 60s profit lock first.** At `held >= 60s`, close at market
   (`reduceOnly` via the receiver guardian action `EXIT_ON_BOUNCE`) when net
   PnL after the estimated exit fee satisfies the exact ladder (`t>60s & npnl>=+$0.12`; `peak>=+$0.06 & npnl<=+$0.02`; `t>=180s & npnl<+$0.03`; `t>=300s`). If not, hold for
   recovery until the absolute **300s safety cap**, then close regardless.
   This runs before any new entry.
2. **Pop + live re-price.** If a broker has a free slot and headroom, pop the
   top fresh queue order, fetch the exact live market price, and re-anchor
   `entry` / `sl` / `tp` to that price using the queued ROI distances
   (`services/order_utils.reprice_signal_to_market`). Dispatch Market
   immediately — no stale-limit drift.
3. **Zero-idle direct live scan.** Always-on background loop every **3s**
   (plus a **60s** LLM audit pass). When `open_count < MIN_OPEN_POSITIONS (5)`, route to the entry scanner; otherwise `manage_positions`. Scan the
   liquid 18-symbol universe directly from live 1m/5m candles:
   `close vs EMA9/EMA21`, RSI, `spread <= 0.15%`, `RVOL >= 0.70`. Select 3–5
   directional setups with a ≤4s DeepSeek pass; on timeout/failure log
   `[LLM_FALLBACK_DETERMINISTIC]` and rank deterministically. This path does
   **not** depend on the ready-order queue or the scanner's
   `no_qualifying_setup_on_live_candles` gate.
4. **Synchronous execution.** Direct setups are sized to per-broker headroom
   (`MIN_MARGIN_USDT = 2.5`, 5x isolated, `~90%` headroom cap), tagged
   `strategy=POSITION_CHECKER` / `strategy_detail`, with SL `7.5%` ROI and TP1
   `8.0%` ROI, and fired via `POST /webhook/{broker}?sync=true`.
5. **Deterministic rotation (Tier 1).** On failure
   (`below_min_notional`, `insufficient_balance`, `duplicate_signal_id`,
   `regime_volume`, symbol-rule rejection), rotate to the next eligible
   liquid symbol/broker with headroom. No LLM wait.
6. **LLM assist (Tier 2).** After deterministic rotation fails, DeepSeek gets
   the exact errors + remaining queue + balances with a hard 4s timeout.
   Failure logs `[LLM_BYPASSED_FALLBACK_CODE]` and continues Tier 1.
7. **A2A escalation (Tier 3).** After `>= 3` consecutive dispatch failures or
   `>= 5` zero-position cycles with available balance, send a structured
   JSON-RPC task to `A2A_AGENT_ENDPOINTS` (`tasks/send` or `message/send`).
   Per-endpoint timeout `3s`, dedupe cooldown `600s`. No endpoints → no-op.

State: `data/position_checker_state.json` with `open_count`, `action`,
`llm_recovery`, `closed[]`, `dispatch`, `errors[]`.
Log tag: `[POSITION_CHECKER] open_count=... llm_recovery=... action=...`.

### Cooldowns / guards

| Setting | Default | Purpose |
|---|---|---|
| `position_checker_entry_cooldown_seconds` | 15 | Min seconds between flat-book dispatches |
| `position_checker_symbol_cooldown_seconds` | 120 | Per-symbol re-entry cooldown |
| `position_checker_max_dispatch_attempts` | 3 | Deterministic attempts before LLM |
| `position_checker_scan_concurrency` | 6 | Concurrent candidate evaluation |
| `position_checker_a2a_failure_threshold` | 3 | Consecutive failures before A2A |
| `position_checker_a2a_zero_cycle_threshold` | 5 | Zero-position cycles before A2A |
| `position_checker_llm_timeout_seconds` | 4.0 | Hard LLM timeout |

## 5. Volume gates

All entry gates require at least 1.0x relative volume:

- `MIN_VOLUME_RATIO=1.0`
- `MIN_REGIME_VOLUME_RATIO=1.0`
- `SHORT_CONTINUATION_MIN_VOLUME_RATIO=1.0`
- `order_list_min_rvol=1.0`
- `RVOL >= 1.0` in `strategy_service`, `micro_scalp_strategies`,
  `scalp_strategy_factory`, `market_structure.anti_pump_rejection` and graph
  nodes.

Do not lower these for “more signals”. The 60s horizon needs immediate volume.

## 6. Settings added in this release

`config/settings.py`:

```
position_checker_enabled                       default True
position_checker_interval_seconds              default 3.0
position_checker_audit_seconds                 default 60.0
position_checker_target_positions              default 6
position_checker_max_scan                      default 12
position_checker_scan_concurrency              default 6
position_checker_entry_cooldown_seconds        default 15.0
position_checker_symbol_cooldown_seconds       default 120.0
position_checker_max_dispatch_attempts         default 3
position_checker_max_entries_per_cycle         default 5
position_checker_live_universe                 default 18 liquid symbols
position_checker_min_rvol                      default 0.70
position_checker_max_spread_pct                default 0.0015
position_checker_llm_max_candidates            default 8
position_checker_min_margin_usdt               default 2.5
position_checker_min_notional_usdt             default 5.0
position_checker_profit_lock_seconds           default 60.0
position_checker_safety_max_seconds            default 300.0
position_checker_fee_pct                       default 0.055
position_checker_sync_execution                default True
position_checker_a2a_failure_threshold         default 3
position_checker_a2a_zero_cycle_threshold      default 5
position_checker_llm_timeout_seconds           default 4.0

order_list_enabled                             default True
order_list_redis_key                           "vibte:order_list_queue"
order_list_max_depth                           default 10
order_list_ttl_seconds                         default 45.0
order_list_refresh_seconds                     default 2.0
order_list_max_candidates                      default 30
order_list_eval_limit                          default 16
order_list_scan_concurrency                    default 8
order_list_min_rvol                            default 1.0
order_list_max_spread_pct                      default 0.003
order_list_min_margin_usdt                     default 2.5
order_list_max_margin_usdt                     default 10.0
order_list_min_notional_usdt                   default 10.0
order_list_sl_roi_pct                          default 7.5
order_list_tp1_roi_pct                         default 8.0
order_list_tp2_roi_pct                         default 12.0
order_list_leverage                            default 5
order_list_llm_timeout_seconds                 default 4.0

a2a_escalation_enabled                         default True
a2a_agent_endpoints                            default ""
a2a_escalation_method                          "tasks/send"
a2a_escalation_cooldown_seconds                default 600.0
a2a_escalation_timeout_seconds                 default 3.0
```

## 6.1 Strategy D adaptive exit sessions (LLM-gated)

Strategy D entries are tagged by the DeepSeek selection pass with an exit
**lane** (`grab` or `extend`) plus `atr_frac`. When DeepSeek is unavailable or
over budget, `services.strategy_d_adaptive_exit.resolve_lane()` derives the
lane deterministically from ATR and setup score, so the lane is never missing.

Each open position is one `StrategyDSessionManager` session
(`session_id = {broker}:{symbol}:{order_id}`) advanced by its own LangGraph
node, `strategy_d_position_session_node`, every **1s** (`graph/workflow.py`
`_strategy_d_session_loop`). A slow exchange call for one symbol cannot delay
another symbol's exit. The one-shot `strategy_d_session_monitor_node` (`tick_all`)
remains as an orchestrator fallback.

Exit decisions come from `services/strategy_d_adaptive_exit.py`
(`evaluate_adaptive_exit`), which is pure and testable:

- **grab**: close on `net_pnl_usdt >= $0.01` **or** `net_pnl_pct >= 0.01%`
  (`POSITIVE_SCALP_GRAB`); cut if still negative at `hold >= 5s`
  (`ADVERSE_5S_CUT`).
- **extend**: TP1 at `hold >= 30s`, where the target is derived from notional,
  round-trip taker fees, an explicit slippage allowance, and the ATR-implied
  move over the hold window — never a fixed per-trade dollar number. Strong
  momentum closes 50% and keeps the rest (`TP1_PARTIAL_EXTEND`); otherwise the
  whole position is taken (`TP1_FULL`). The remainder trails an adaptive floor
  (`max(initial_floor, 0.5 * peak)`), with a peak-to-current drawdown guard
  (`TRAIL_PROTECT` / `PEAK_DRAWDOWN`). Stagnation `90s`, weak momentum `120s`
  and the unconditional `300s` cap guarantee an exit.
- Hard stop (`fees + slippage` floor) and the `300s` cap always execute and
  are never overridden by the LLM.

`services/strategy_d_exit_advisor.py` is the DeepSeek soft-exit advisor. It is
consulted only on soft exits (`TP1_*`, `TRAIL_PROTECT`, `PEAK_DRAWDOWN`,
`STAGNATION_90S`, `WEAK_MOMENTUM_120S`), is bounded to 3s, may return
`HOLD | PARTIAL | CLOSE`, and fails open to the deterministic decision. A HOLD
answer grants at most a 30s grace window and is throttled to one call per 15s
per session.

The receiver side (`app/main.py` `_strategy_d_exit_sync`) implements
`CLOSE_PARTIAL`: a reduce-only market close of a fraction of the live position
that deliberately leaves the resting reduce-only SL/TP legs in place to protect
the remainder.

## 7. Telemetry / UI

`services/live_telemetry.py` exposes:

- `order_list`: `queue_key`, `status`, `updated_at_utc`, `llm_status`,
  `depth`, `queued`, `orders[]` (top 10 with symbol/broker/side/strategy/
  score/age).
- `position_checker`: `open_count`, `action`, `llm_recovery`, last close and
  dispatch details.

The receiver `/panel/status` renders this as:

- **Ready Order Queue (order_list)** widget — symbol, broker, side, strategy,
  score, age.
- **Position Checker** widget — open count, action, LLM recovery label,
  60s-cap state (`HELD / 60S CAP`).

## 8. Tests

```
python3 -m pytest -q
# 399 passed
```

Key suites:

- `tests/test_order_queue_pipeline.py` — TTL, dedupe, live re-price, 60s
  close, LLM outage resilience, A2A escalation.
- `tests/test_redis_queue_producer.py` — producer/queue integration.
- guardian/flip/rag/brain suites — ensure existing risk gates still hold.

Tests must remain hermetic: no live network, no live broker keys, no
production DB. The queue memory backend and fixtures supply state.

## 9. Operational notes

- Engine heartbeat: `data/engine_heartbeat.txt` (compose healthcheck, 300s).
- Scanner heartbeat: `logs/supertrend_heartbeat.txt` (900s).
- The engine shares the `webhook_net` Docker network with the receiver.
- Runtime state JSON and SQLite files are gitignored and must not be committed.
- If you change the queue key or payload shape, update the receiver widgets and
  `/root/PROJECT_CONTEXT.md` in the same release.
