# AGENTS.md — Breakout LangGraph Engine

> **MANDATORY FIRST READ.** Any human or AI agent working in this repository
> must read this file, `ARCHITECTURE_STATE.md` and `CHANGELOG_AI.md` before
> changing code. The sibling receiver lives in
> `../tv-webhook-receiver` (see `/root/PROJECT_CONTEXT.md` for the cross-repo
> contract). If a fact here contradicts the code, the code wins — update this
> document in the same change.

---

## 1. What this service is

A deterministic-first, low-latency crypto perpetual-futures engine built on
LangGraph. It scans liquid USDT perps, produces ready-to-fire orders into a
Redis queue, consumes that queue from the **`position_checker`** node, and
enforces a hard **60-second** position lifetime. LLM calls are optional,
bounded accelerants — never a dependency for trading.

Runtime: Python 3.12, LangGraph, CCXT (async), Pydantic settings, DeepSeek via
`services/llm_service.py`, Redis, Docker Compose.

Containers: `breakout-langgraph-engine`, `supertrend-scanner`,
`qdrant-trade-memory`, `autoheal`.

## 2. Non-negotiable invariants

| Invariant | Value / behavior |
|---|---|
| Hard position timeout | Fee-aware scalp-lane exit ladder (only `parallel_scalp_node`, `STRATEGY_B/E`, `scalp_*`, `POSITION_CHECKER`, `micro_scalp`): `t>60s` and `npnl>=+$0.12` → take profit; `peak>=+$0.06` and `npnl<=+$0.02` → give-back guard; `t>=180s` and `npnl<+$0.03` → time stop; `t>=300s` → hard cap. `npnl` is unrealized PnL minus the estimated exit fee. `mtf_regime_momentum_15m` and untagged/EXTERNAL positions keep their own exchange-side TP/SL. |
| Volume gates | `RVOL >= 1.0` for the primary scanner/order_list. The dedicated zero-idle `position_checker` recovery scan uses `RVOL >= 0.70` and `spread <= 0.15%` so a flat book is never starved; this recovery lane is not the primary entry gate. |
| Signal dedupe | `signal_id` is candle-bucketed, so the same symbol cannot be queued twice in the same candle. |
| Queue | Redis key `vibte:order_list_queue`, max depth `10`, TTL `45s`, replace-on-same-symbol, sorted by conviction. Memory fallback when Redis is down. |
| Queue payload | `symbol`, `broker`, `side`, `strategy`, `strategy_detail`, `score`, `conviction`, ROI distances, `created_at`, `expires_at`. |
| Sizing | 5x isolated, min margin `2.5 USDT`, min notional honoured from the exchange. Producer pre-sizes; the receiver still validates real exchange rules. |
| Brackets | SL `7.5%` ROI, TP1 `8.0%` ROI, TP2 `12.0%` ROI, recomputed against the live price at execution. |
| LLM resilience | Tier-2 LLM calls use a ≤ 4s timeout and full `try/except`. Any failure logs `[LLM_BYPASSED_FALLBACK_CODE]` and continues deterministically. |
| A2A escalation | Tier 3 only after ≥ 3 consecutive dispatch failures or ≥ 5 zero-position cycles with available balance. Dedupe cooldown. No-op when `A2A_AGENT_ENDPOINTS` is empty. |
| Secrets | Never commit `.env`, API keys, DBs, SQLite files, logs or runtime data. `.gitignore` already covers them. |

Strategy D positions are **not** governed by the fixed 60s scalp ladder above.
Each open Strategy D position runs as its own `StrategyDSessionManager` session
(`{broker}:{symbol}:{order_id}`) in a dedicated 1s LangGraph node
(`strategy_d_position_session_node`). Exits are decided by
`services/strategy_d_adaptive_exit.py` (DeepSeek-tagged `grab`/`extend` lanes,
fee/slippage/ATR-derived TP1, 50% partial + adaptive trailing, 300s hard cap).
Hard stop and the 300s cap always execute; the DeepSeek soft-exit advisor can
only soften soft exits and fails open. See `ARCHITECTURE_STATE.md` §6.1.

## 3. Workflow shape

```
position_checker  ──▶  order_list  ──▶  hourly_scanner  ──▶  …rest of graph
```

- **`position_checker`** (`services/position_checker.py`, node in
  `graph/nodes.py`) is the graph entry point **and** runs as an always-on
  background loop every **3s** (60s LLM audit pass), independent of per-coin
  scanner candidates.
  1. Observe open positions on Binance/Bybit/OKX.
  2. **First** fee-aware exit enforcement: at `held >= 60s` close when net PnL
     after fees is above +$0.12 (or give-back/time-stop/hard-cap); then
     close at market (`reduceOnly`, guardian `EXIT_ON_BOUNCE`).
  3. Pop the top fresh order from `vibte:order_list_queue`, fetch live price,
     re-anchor entry/SL/TP (`services/order_utils.reprice_signal_to_market`),
     dispatch Market immediately.
  4. **Zero-idle direct scan** when the book is below
     `position_checker_target_positions` (5–6): scan the liquid 18-symbol
     universe directly from live 1m/5m candles (close vs EMA9/EMA21, RSI,
     spread ≤ 0.15%, RVOL ≥ 0.70), select 3–5 setups with a ≤4s LLM pass, and
     fall back immediately to deterministic ranking
     (`[LLM_FALLBACK_DETERMINISTIC]`). Execute via
     `POST /webhook/{broker}?sync=true` with `strategy=POSITION_CHECKER`,
     SL 7.5% ROI / TP1 8.0% ROI and per-broker headroom sizing.
  5. Graph routing: `open_count < MIN_OPEN_POSITIONS(5)` → entry scanner; otherwise → `manage_positions`; the outer 12s loop re-enters the checker.
  6. On failure rotate deterministically; use the LLM recovery path only
     after deterministic rotation fails.
  6. Escalate to A2A after the failure/zero-cycle thresholds.
- **`order_list`** (`services/order_list_producer.py`) refreshes the queue from
  the deterministic hunter pipeline (EMA 9/21/50, RSI slope, ATR, RVOL ≥ 1.0,
  spread, balance/minNotional sizing). It then optionally asks the LLM to
  re-rank/veto with a 4s timeout. The LLM can never empty the queue.
- **`order_list_queue.py`** owns the Redis zset + payload hash, TTL cleanup,
  depth trimming, same-symbol replacement and the in-process fallback.
- **`a2a_escalator.py`** sends JSON-RPC (`tasks/send` or `message/send`) to
  `A2A_AGENT_ENDPOINTS` with a per-endpoint timeout and a dedupe cooldown.

Telemetry is written to `data/order_list_state.json` and
`data/position_checker_state.json`, and surfaced by
`services/live_telemetry.py` for the receiver's `/panel/status` widgets.

## 4. Repository map

```
config/           pydantic settings (all thresholds/toggles)
graph/            LangGraph workflow, nodes, guardian/self-improvement/micro graphs
models/           CoinMonitorState and domain models
services/         market, strategy, execution, telemetry, order queue, checker, A2A
tests/            pytest suite (hermetic; no live network)
main.py           CLI: scan | monitor | test
supertrend_scanner.py
docker-compose.yml
```

Important files:

- `services/order_list_queue.py` — Redis zset/hash queue, TTL, dedupe, fallback.
- `services/order_list_producer.py` — deterministic producer + LLM re-rank.
- `services/position_checker.py` — queue consumer, 60s enforcer, LLM/A2A recovery.
- `services/order_utils.py` — `confirmed_direction`, `reprice_signal_to_market`.
- `services/a2a_escalator.py` — Tier-3 JSON-RPC client.
- `graph/workflow.py` / `graph/nodes.py` — node wiring and implementations.
- `models/state.py` — `position_checker_*` / `order_list_*` state fields.
- `config/settings.py` — every new threshold and kill switch.
- `services/live_telemetry.py` — `/panel/status` snapshot source.

## 5. Commands

```bash
# Full test suite (must stay green)
python3 -m pytest -q

# Single area
python3 -m pytest -q tests/test_order_queue_pipeline.py

# Run the engine locally
python3 main.py monitor --interval 12
python3 main.py scan

# Containers
docker compose up -d --build
docker ps --filter name=breakout-langgraph-engine
curl -s http://127.0.0.1:8082/health        # via receiver network
```

Tests are hermetic: they must not require live broker credentials, network
calls, a live Redis, or the production DB. Use the memory queue backend or
fixtures.

## 6. Change protocol

1. Read `ARCHITECTURE_STATE.md` and `CHANGELOG_AI.md`.
2. Keep deterministic behavior first; any LLM path must be timeout-bounded and
   fail-open to deterministic logic.
3. Never weaken the 60s timeout, the 1.0x volume gates, dedupe, or the
   reduceOnly close semantics.
4. Add/adjust tests for every behavior change; the full suite must pass.
5. Update `ARCHITECTURE_STATE.md` and prepend an entry to `CHANGELOG_AI.md`.
6. Never commit `.env`, keys, DBs, logs or runtime JSON state.

## 7. Related repositories

- `../tv-webhook-receiver` — FastAPI execution gateway, broker adapters,
  `/panel/status` widgets, receiver-side 1s reaper.
- `/root/PROJECT_CONTEXT.md` — cross-repo contract, containers, ports and
  release history.
