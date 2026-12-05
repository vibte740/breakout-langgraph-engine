# Product Requirements Document (PRD) & System Architecture Blueprint

**Platform:** Automated Multi-Broker Perpetual Futures Trading System (`breakout-langgraph-engine` + `tv-webhook-receiver`)  
**Brokers:** `BINANCE` (USDT-M Futures), `BYBIT` (Linear Perps), `OKX` (USDT-M SWAP) — `LIVE` & `DEMO`  
**Timezone Standard:** `UTC+3` (`Europe/Istanbul`)  
**Document Status:** Authoritative Onboarding & Architecture Reference  

---

## 1. Executive Summary & Product Vision

This platform is a production, multi-broker perpetual futures trading system split across two decoupled services:

1. **`breakout-langgraph-engine`** (`/root/breakout_langgraph_engine`): The autonomous **quantitative research, LangGraph multi-agent orchestration, strategy brain, and live position guardian** engine. It holds **no exchange API keys** by design.
2. **`tv-webhook-receiver`** (`/root/tv-webhook-receiver`): The **authenticated execution gateway, Redis Streams FIFO queue worker, exchange adapter layer, SQLite trade journal, `/panel` control UI, and `/analyze` daily analytics dashboard**. It is the sole owner of `BINANCE`, `BYBIT`, and `OKX` API credentials.

### Core Design Principles
- **Strict Credential Isolation:** `breakout-langgraph-engine` never holds exchange `apiKey` / `secret` / `passphrase` values. All live/demo broker reads and order placements route over the internal Docker network (`tv-webhook-receiver_default`) through authenticated `WEBHOOK_SECRET` endpoints.
- **Single Reference Databases:**
  - `data/strategy_brain.sqlite` (SQLite WAL) is the sole source of truth for active strategy definitions (`strategy_baseline`, `pulse15_scalp_guard`, `strategy_b`), A/B test window state, sub-agent role references, and atomic strategy switches.
  - `data/canonical_strategy_universe.sqlite` (SQLite WAL) is the sole reference universe populated continuously via `ccxt` by the LangGraph Strategy A/B sub-agent.
  - `qdrant-trade-memory` is reserved strictly for vector RAG workloads (`trade_outcomes_memory`, `strategy_lessons_memory`).
- **Zero-Bypass Risk Rails:** `5x` isolated leverage ceiling, permanent zero-bypass coin blacklists (`SUI`, `ADA`, `BLOCKED_BLACKLIST`), single open position per `(broker, normalized_symbol)` with in-flight deduplication (`SKIP: duplicate_open_position`), UTC+3 hour-of-day guardrails (`SYMBOL_HOUR_BLOCKLISTED`), and mandatory exchange-native `reduce_only=True` `SL`/`TP` brackets.

---

## 2. Project Evolution Timeline (From v1 Scanner to Multi-Agent LangGraph + Redis + Qdrant)

Grounded in the git history of `breakout-langgraph-engine` and `tv-webhook-receiver`:

| Phase | Key Milestones & Commits | Architectural Shift |
| :--- | :--- | :--- |
| **Phase 1: Security & Fixed Sizing** | `03c3465`, `a332b7f`, `ca769ca`, `18a8117` | Locked down live webhooks (`WEBHOOK_SECRET`), added `/analyze`, enforced `5x` isolated leverage cap, `15m` post-SL cooldown, and `19:00-23:30 UTC` chop guard. |
| **Phase 2: Multi-Broker & Isolated Margin** | `653fdee`, `aca1422`, `5689d1f`, `2a92822`, `88fbc79` | Enforced zero-tolerance `ISOLATED` margin verification across `BINANCE`, `BYBIT`, `OKX`, unlocked simultaneous `LIVE` + `DEMO` execution, and introduced dynamic per-broker balance-headroom slots (`services/capacity.py`). |
| **Phase 3: Live Position Guardian & MTF 15m** | `2e31432`, `0c98f88`, `6a84ed9`, `64bd7aa`, `a8a275e` | Replaced one-sided 5m breakout with bidirectional `mtf_regime_momentum_15m`, launched `LivePositionGuardian` (`StateGraph` + `AsyncSqliteSaver`), `10%–12%` ROI hard SL cap, regime-flip hard exit, and atomic position reversal. |
| **Phase 4: Qdrant RAG & 5-Agent Intelligence Core** | `845369c`, `cb1e124`, `09aca06`, `2c3a24a`, `85fd382`, `v2026.12.03-rag-guardian-hardening` | Added `qdrant-trade-memory` (`trade_outcomes_memory`, `strategy_lessons_memory`), `PostSLAgent` forensic learning, deterministic zero-token default gating (`$0.25/day` LLM cap), and the 5-agent `TradingIntelligenceCore` (`deepseek-chat` specialists + `deepseek-reasoner` arbiter). |
| **Phase 5: UTC+3 Hourly Guards & Fluctuation Filter** | `b90816f`, `8251f9b`, `479f0fb`, `96bf31a` | Replaced blanket 24/7 symbol bans with `UTC+3` hour-of-day guardrails (`hourly_symbol_guard.json`), hourly pump/momentum whitelists (`hourly_symbol_whitelist.json`), and `<2ms` wick-chaos fluctuation filters. |
| **Phase 6: SQLite Strategy Brain & `Pulse15_Scalp_Guard` (`v1.4.0` / `v2.6.0`)** | `4090e07`, `45dc6f1`, `b6c3863`, `e663ad8` | Created `data/strategy_brain.sqlite` for A/B strategy control & `stop_and_switch_strategy`, implemented `Pulse15_Scalp_Guard` (`strategy_b` with `TIMED_POSITIVE_PNL_EXIT`), enforced `SUI`/`ADA` zero-bypass hard blacklist (`BLOCKED_BLACKLIST`), `(broker, symbol)` duplicate lock, and Guardian `MAX_DRAWDOWN_HARD_EXIT`. |
| **Phase 7: Unified Redis Queue, Manual Wake & CCXT Sub-Agent** | `46aa920`, `1ab351f`, `05ac20e`, `143c5ab`, `ee75351` | Routed LangGraph entries into `tv-webhook-receiver`'s Redis Streams queue (`SET NX` idempotency, `WAITING_FOR_MARGIN`, price-drift re-validation), added `/panel` **`⚡ Wake & Scan LangGraph`** button (`POST /internal/wake-and-scan`), quantized Binance `/fapi/v1/algoOrder` `TP2` precision (`-1111` fix), deprecated legacy `trade.db`/`momentum.db`, and launched the scheduled LangGraph CCXT Strategy A/B Sub-Agent (`canonical_strategy_universe.sqlite`). |

---

## 3. End-to-End System Architecture

```
+-----------------------------------------------------------------------------------+
|                        breakout-langgraph-engine (UID 1000)                       |
|                                                                                   |
|  [CCXTUniverseScheduler (90s + Watchdog)]                                         |
|      |-> graph/ccxt_universe_subagent.py (BINANCE, BYBIT, OKX public ccxt)        |
|      |-> Evaluate strictly against STRATEGY_A & STRATEGY_B                        |
|      +-> Atomic WAL write -> data/canonical_strategy_universe.sqlite              |
|                                                                                   |
|  [OpportunityHunter (15s)] + [EngineRunner] + [InternalControlServer :8085]       |
|      |-> Reads canonical_strategy_universe.sqlite + strategy_brain.sqlite         |
|      |-> Unified Gate: Hard Blacklist -> Dup (broker,sym) -> Brain -> UTC+3 Hour  |
|      |-> TradingIntelligenceCore (4 parallel deepseek-chat + deepseek-reasoner)   |
|      |-> Qdrant RAG Veto (trade_outcomes_memory / strategy_lessons_memory)        |
|      +-> WebhookService (adds idempotency_key, UTC+3 TTL, max_price_drift_pct)    |
|                                                                                   |
|  [LivePositionGuardian] + [PositionMonitorService] + [PostSLAgent]                |
|      |-> Reads live positions via ReceiverGateway -> tv-webhook-receiver          |
|      +-> Enforces MAX_DRAWDOWN_HARD_EXIT, TIMED_POSITIVE_PNL_EXIT, BE, Ratchet SL |
+----------------------------------------+------------------------------------------+
                                         | HTTP + X-Webhook-Secret
                                         | (Docker net: tv-webhook-receiver_default)
                                         v
+-----------------------------------------------------------------------------------+
|                          tv-webhook-receiver (:8082)                              |
|                                                                                   |
|  POST /webhook/{binance|bybit|okx|all}   POST /api/langgraph/wake-scan            |
|  GET  /panel  |  GET /analyze            GET  /api/strategy-brain                 |
|                                          GET  /api/canonical-universe             |
|      |                                                                            |
|      +-> Guardrails (BLOCKED_BLACKLIST, allowed_sides, strategy_brain.sqlite RO)  |
|      +-> Redis SET NX: idemp:queue:<key> & lock:entry:<broker>:<sym>              |
|      +-> XADD stream:orders:{binance|bybit|okx} (trade_redis)                     |
|                                                                                   |
|  [Smart Queue Worker (core/queue_worker.py)]                                      |
|      |-> TTL check -> EXPIRED_IN_QUEUE (release locks)                            |
|      |-> Margin check -> WAITING_FOR_MARGIN (re-enqueue within TTL)               |
|      |-> Re-validate (0 open pos, blacklist, allowed_sides, price drift)          |
|      +-> Exchange Adapters (BINANCE / BYBIT / OKX) -> reduce_only=True SL/TP      |
+----------------------------------------+------------------------------------------+
                                         |
             +---------------------------+---------------------------+
             v                           v                           v
      [BINANCE USDT-M]             [BYBIT Linear]              [OKX USDT-SWAP]
```

---

## 4. Repository & Module Breakdown

### 4.1 `/root/breakout_langgraph_engine`
- **Entry & Orchestration:**
  - `main.py`: CLI (`monitor --interval 45`), starts `EngineRunner`, `InternalControlServer` (`:8085`), and `CCXTUniverseScheduler` (`90s`).
  - `graph/workflow.py`, `graph/nodes.py`: Core LangGraph workflow & evaluation/execution nodes with `AsyncSqliteSaver` checkpoints (`breakout_checkpoints.sqlite`).
  - `graph/ccxt_universe_subagent.py` & `services/ccxt_universe_scheduler.py`: 3-node LangGraph CCXT ingestion + Strategy A/B scoring + `canonical_strategy_universe.sqlite` writer + self-healing `90s` scheduler.
  - `graph/intelligence_core_graph.py`: 5-agent LangGraph Decision Core (`market_agent_node`, `strategy_agent_node`, `backtest_agent_node`, `risk_auditor_node` in parallel on `deepseek-chat` -> `trading_intelligence_core_node` on `deepseek-reasoner`), with deterministic fallback.
  - `graph/guardian_graph.py` & `services/live_position_guardian.py`: Position Guardian `StateGraph` (`guardian_checkpoints.sqlite`), `ReceiverGateway` HTTP client, `MAX_DRAWDOWN_HARD_EXIT`, `TIMED_POSITIVE_PNL_EXIT`, fee-aware breakeven, profit ratchet, and atomic flip/reversal.
  - `graph/self_improvement_graph.py` & `services/self_improvement_loop.py`: Closed-trade forensic loop updating `live_strategy_policy.json` and `Qdrant`.
- **Strategy, Risk & Services:**
  - `services/strategy_brain_db.py`: Dedicated WAL SQLite Strategy Brain (`strategy_brain.sqlite`), A/B window management, `stop_and_switch_strategy(...)`, `evaluate_timed_positive_pnl_exit(...)`, and last-valid-snapshot fallback.
  - `services/pulse15_scalp_guard.py`: Modular `Pulse15ScalpGuardStrategy` (`on_bar`, `on_tick`, `evaluate_entry`, `evaluate_exit`, sizing, structural SL, TP1/TP2, BE, trailing, stagnation/max-duration timers, candle-close `ChoCH` guard).
  - `services/risk_guards.py` & `config/blacklist.py`: Permanent zero-bypass hard blacklist (`SUI`, `ADA`), `(broker, symbol)` in-flight entry locks, `evaluate_unified_entry_gate(...)`, `UTC+3` hourly guard/whitelist (`hourly_symbol_guard.json`, `hourly_symbol_whitelist.json`), and high-fluctuation wick filter.
  - `services/opportunity_hunter.py`: `15s` slot-aware scanner across regimes (`Breakout`, `Pullback`, `Range`), clears `_opened_ts` automatically on strategy switches.
  - `services/webhook_service.py`: Enriches non-`reduce_only` LangGraph entries with `build_redis_queue_envelope(...)` (`idempotency_key`, `signal_id`, `expires_at_utc3`, `setup_reference_price`, `max_price_drift_pct`) and enforces Strategy Brain & Qdrant RAG vetoes before dispatch.
  - `services/internal_control_server.py`: Authenticated `POST /internal/wake-and-scan` and `GET /internal/health` on `:8085`.
  - `services/qdrant_rag_memory.py`, `services/post_sl_agent.py`: Vector RAG memory (`trade_outcomes_memory`, `strategy_lessons_memory`).
  - `services/status_heartbeat.py`, `services/live_status_service.py`, `services/lesson_notifier.py`, `services/telegram_control_bot.py`, `services/trading_control.py`: Operational heartbeats and Telegram alerts/controls.

### 4.2 `/root/tv-webhook-receiver`
- **Web & API:**
  - `app/main.py`: FastAPI server (`:8082`) hosting `/webhook/{binance|bybit|okx|all}`, `/webhooks/*`, `/all-live`, `POST /api/langgraph/wake-scan`, `GET /api/strategy-brain`, `GET /api/canonical-universe`, and `/health`.
  - `app/panel.py`: Operator control UI (`/panel`) with **`⚡ Wake & Scan LangGraph`** button (`#btnWakeScanLangGraph`), portfolio/positions tables, risk popovers, and manual order controls.
  - `app/analyze.py`: Daily live analytics UI (`/analyze`) and JSON endpoints (`/api/analyze/overview`, `/api/analyze/brain`, `/api/analyze/daily`, `/api/analyze/brokers`).
  - `app/portfolio.py`: Unified live & demo portfolio aggregator across `BINANCE`, `BYBIT`, and `OKX`.
- **Queue, Guards & Adapters:**
  - `core/redis_client.py` & `core/queue_worker.py`: `stream:orders:{broker}` producer/consumer, `SET NX` idempotency & `(broker, symbol)` locks, `WAITING_FOR_MARGIN` re-queueing, `EXPIRED_IN_QUEUE`, `evaluate_price_drift`, and `REDIS_QUEUE_EXECUTED` telemetry.
  - `core/live_guards.py`: `mtime`-cached `/app/engine_data/coin_blacklist.json` (`BLOCKED_BLACKLIST`), `/app/engine_data/hourly_symbol_guard.json` (`SYMBOL_HOUR_BLOCKLISTED`), read-only `strategy_brain.sqlite` check (`immutable=1` fallback), and in-flight deduplication.
  - `exchanges/binance.py`, `exchanges/bybit.py`, `exchanges/okx.py`: Isolated-margin order placement, `reduce_only=True` SL/TP brackets, Binance `/fapi/v1/algoOrder` `tick`/`step`/`min_qty` quantization (skipping sub-`min_qty` `TP2`), and OKX `ctVal`/`lotSz` contract conversion.
  - `core/trade_journal.py`, `core/position_monitor.py`, `core/telegram_notifier.py`, `core/security.py`: SQLite journal (`trading.db`), self-healing bracket monitor, Telegram notifications, and HMAC/secret + IP/network lockdown.

---

## 5. Active Trading Strategies (`Strategy A`, `Strategy B`, MTF Structure & Exit Guards)

### 5.1 Strategy Registry (`data/strategy_brain.sqlite`)
- **`strategy_b` (Currently `ACTIVE`):** Inherits `Pulse15_Scalp_Guard` (`15m` primary timeframe, `1h`/`4h` HTF bias) plus the **Timed Positive-PnL Exit Guard**.
- **`pulse15_scalp_guard` (`STANDBY` A/B Candidate):** Standalone 15m scalping module (`services/pulse15_scalp_guard.py`).
- **`strategy_baseline` (`STOPPED`):** Baseline multi-broker momentum (`8.8%` SL / `8.0%` TP1 / `12.0%` TP2, `60%/40%` split).

### 5.2 Indicators & Entry Gates
- **Indicators:** `EMA9` / `EMA21` (`15m` & `1h`), `EMA20` / `EMA50` / `EMA200`, `VWAP`, `ADX`, `RSI`, `ATR%`, `Supertrend` (`1D` / `1H`), `BOS`/`ChoCH` swing structure.
- **`Pulse15_Scalp_Guard` Entry Rules (`evaluate_entry`):**
  - **HTF Alignment:** Aligned with `1h`/`4h` bias by default (`allow_counter_htf=False`; counter-HTF requires `volume_ratio >= 1.8` & `momentum_score >= 0.80`).
  - **Volatility & Momentum Gate:** `0.0035 <= atr_pct_15m <= 0.045`, `volume_ratio_15m >= 1.20`, `momentum_score >= 0.55`, `extension_atr <= 2.2`.
  - **Structure-Aware SL:** Beyond 15m swing level (`swing_low` / `swing_high`), bounded strictly to `5.0%–6.0%` ROI at `5x` leverage (`~1.0%–1.2%` spot move). Setup is skipped if structural SL exceeds `6.0%` ROI.
  - **Maker-First Execution:** `prefer_limit_orders=True`, `post_only_entries=True`, `allow_market_fallback=True` for protective/emergency exits.

### 5.3 Exit Mechanics & Protective Guards
| Exit Reason Code | Trigger Rule | Order Type & Action |
| :--- | :--- | :--- |
| **`TP1`** | `unrealized_roi >= +9.0% + fee_roi` | `LIMIT` `reduce_only=True` close `50%`, move SL to fee-covered BE |
| **`TP2`** | `unrealized_roi >= +15.0% + fee_roi` | `LIMIT` `reduce_only=True` close remaining `50%` |
| **`BREAK_EVEN`** | `unrealized_roi >= +6.0%` or post-`TP1` (never on `2–3%` noise) | Move SL to `entry +/- fee_buffer` (`0.6%` ROI buffer) |
| **`TRAILING_STOP`** | Post-`TP1` or `peak_roi >= +8.0%` | Monotonic SL trail (`peak_roi - 3.0%` ROI step) |
| **`TIMED_POSITIVE_PNL_EXIT`** | **Dual `AND` Condition (`strategy_b`):** `(held >= 45m OR bars >= 3)` **AND** `(pnl_usdt > 0 AND pnl_usdt >= $0.05)` | Immediate `reduce_only=True` close + cancel leftover SL/TP; **never** closes negative PnL as timed positive exit |
| **`TIMER_STAGNATION`** | `bars >= 5` (`75m`) AND `peak_roi < +4.0%` | `MARKET` `reduce_only=True` close |
| **`TIMER_MAX_DURATION`** | `bars >= 8` (`120m`) | `MARKET` `reduce_only=True` close |
| **`CHOCH_REVERSAL`** | Opposing 15m `ChoCH` confirmed on **candle close** (`choch_require_close=True`) | Immediate `reduce_only=True` close if near BE/profit or drawdown `<= -1.5%` ROI |
| **`MAX_DRAWDOWN_HARD_EXIT`** | Guardian safety floor `roi <= -15.0%` (`GUARDIAN_MAX_DRAWDOWN_EXIT_ROI`) | Immediate `EXIT_ON_BOUNCE` `reduce_only=True` close |

---

## 6. Order Execution Pipeline, Redis Queue & Multi-Broker Adapters

1. **LangGraph Producer (`services/webhook_service.py`):**
   - Attaches `queue_mode="redis"`, deterministic `idempotency_key` (`lg:{broker}:{base}:{side}:{5m_bucket}`), unique `signal_id`, `enqueued_at_utc3`, `expires_at_utc3` (`240s` default TTL), `setup_reference_price`, `max_price_drift_pct` (`0.60%`), and `max_atr_chase` (`1.2`).
2. **Webhook Ingestion (`tv-webhook-receiver/app/main.py`):**
   - Authenticates `WEBHOOK_SECRET` / HMAC + allowed network/IP.
   - Runs prefilter (`BLOCKED_BLACKLIST`, `SYMBOL_HOUR_BLOCKLISTED`), Strategy Brain `allowed_sides` & `STOPPED` check, and Redis `SET ... NX EX ...` on `idemp:queue:{idempotency_key}` and `lock:entry:{broker}:{symbol}` before `XADD stream:orders:{broker}`.
3. **Smart Queue Consumer (`core/queue_worker.py`):**
   - Checks TTL deadline (`now >= expires_at_ts` -> `EXPIRED_IN_QUEUE` + release locks).
   - Checks broker margin headroom (`insufficient_free_margin` within TTL -> re-enqueues as `WAITING_FOR_MARGIN` preserving original `enqueued_at` and `expires_at_ts`).
   - Re-validates before broker call: `0` open positions on `(broker, symbol)`, not blacklisted, `allowed_sides` permitted, and live price within `max_price_drift_pct` (`evaluate_price_drift`).
   - Executes via `BINANCE` / `BYBIT` / `OKX` adapter with `reduce_only=True` SL/TP, marks `idemp:queue:{key} = EXECUTED:{order_id}`, and logs `REDIS_QUEUE_EXECUTED`.

---

## 7. Risk Management, Blacklists, Position Guardian & Security Architecture

- **Leverage & Margin Rails:** Hard `5x` isolated leverage ceiling (`HARD_MAX_LEVERAGE = 5`); uniform `$5.00–$6.00` live execution rail (or `$20.00` capped by `35%` available balance in `Pulse15_Scalp_Guard`); zero leverage escalation.
- **Hard Blacklist (`config/blacklist.py` + `data/coin_blacklist.json`):** Permanent zero-bypass block on `SUI` and `ADA` across all symbol formats (`SUI`, `SUIUSDT`, `SUI-USDT-SWAP`, `SUI/USDT:USDT`, etc.), all brokers, and both `LIVE` and `DEMO` (`BLOCKED_BLACKLIST`).
- **Single Position Per `(broker, symbol)`:** Enforced in `evaluate_unified_entry_gate`, `acquire_entry_inflight_lock`, and Redis `lock:entry:{broker}:{symbol}` (`SKIP: duplicate_open_position`).
- **UTC+3 Hourly Guard & Whitelist:** `data/hourly_symbol_guard.json` (`SYMBOL_HOUR_BLOCKLISTED`, e.g., `MORPHO LONG` in hour `00`) and `data/hourly_symbol_whitelist.json` (`SOL`, `LIT`, `KAS`, `ETC` `SHORT` focus in hour `23`).
- **Market Cap & Fluctuation Hygiene:** `$500M`–`$1B` market-cap gate, spread check, and `<2ms` wick-chaos guard (`wick > 0.68 * range` on `>= 70%` of last 10 bars).

---

## 8. Data Layer & Persistence

| Store / File | Engine / Format | Purpose & Notes |
| :--- | :--- | :--- |
| `data/strategy_brain.sqlite` | SQLite (WAL, FK) | Central Strategy Registry (`strategy_brain_control`, `strategies`, `sub_agent_references`, `strategy_switch_audit`). |
| `data/canonical_strategy_universe.sqlite` | SQLite (WAL, FK) | Sole active ticker universe (`active_strategy_tickers`, `universe_scan_runs`) written by CCXT Strategy A/B Sub-Agent. |
| `data/breakout_checkpoints.sqlite` | SQLite | LangGraph `AsyncSqliteSaver` per-coin `thread_id` workflow state. |
| `data/guardian_checkpoints.sqlite` | SQLite | `LivePositionGuardian` per-position `StateGraph` state. |
| `logs/trading.db` (`tv-webhook-receiver`) | SQLite | Authoritative closed-trade & execution journal (`closed_trades`). |
| `trade_redis` (`:6379`) | Redis 7 | `stream:orders:{binance|bybit|okx}`, `stream:strategy:eval`, `dlq:orders`, `idemp:queue:*`, `lock:entry:*`. |
| `qdrant-trade-memory` (`:6333`) | Qdrant | Vector RAG collections: `trade_outcomes_memory` & `strategy_lessons_memory`. |
| `data/deprecated_dbs/` | Archive | Legacy `trade.db` / `momentum.db` / session DBs marked deprecated (no longer read for universe discovery). |

---

## 9. Control Panel (`/panel`), Daily Analytics (`/analyze`) & Telegram Observability

- **`/panel` (`app/panel.py`):** Unified order ticket, risk/SL/TP popovers, live/demo positions & portfolio tables, and **`⚡ Wake & Scan LangGraph`** (`POST /api/langgraph/wake-scan` -> `POST http://breakout-langgraph-engine:8085/internal/wake-and-scan`) with spinner, instant status banner, and portfolio refresh.
- **`/analyze` (`app/analyze.py`):** Daily live & demo performance breakdown (`/api/analyze/overview`, `/api/analyze/brain`, `/api/analyze/daily`, `/api/analyze/brokers`).
- **Inspect Endpoints:** `GET /api/strategy-brain` and `GET /api/canonical-universe` on `tv-webhook-receiver` (`:8082`).
- **Telegram & Heartbeats:** `StatusHeartbeatService`, `lesson_notifier` (scheduled Qdrant lesson digests), and `telegram_control_bot`.

---

## 10. Deployment, Operations & Current Roadmap

### 10.1 Docker Compose Stack
- `breakout-langgraph-engine` (`breakout_langgraph_engine-breakout-engine`, UID `1000` `trader`, ports internal `:8085`)
- `supertrend-scanner` (`breakout_langgraph_engine-supertrend-scanner`)
- `tv-webhook-receiver` (`:8082`, `tv-webhook-receiver_default` network)
- `trade_redis` (`redis:7-alpine`)
- `qdrant-trade-memory` (`qdrant/qdrant:latest`, `:6333`)
- `autoheal` (`willfarrell/autoheal:latest`)

### 10.2 Testing & Verification
Run automated unit tests inside each repository:
```bash
cd /root/breakout_langgraph_engine && python3 -m pytest -q
cd /root/tv-webhook-receiver && python3 -m pytest -q
```

### 10.3 Next Milestones
1. Execute a controlled multi-hour **A/B Test Window (`AB_TEST_WINDOW`)** in `strategy_brain.sqlite` comparing `strategy_baseline` vs `strategy_b` (`Pulse15_Scalp_Guard` + `TIMED_POSITIVE_PNL_EXIT`).
2. Add live panel chart/badge visualization for `canonical_strategy_universe.sqlite` (`STRATEGY_A` vs `STRATEGY_B` setups) and `WAITING_FOR_MARGIN` queue depth.
3. Expand automated E2E integration tests covering full `ccxt` -> `OpportunityHunter` -> `Redis` -> `tv-webhook-receiver` dry-run flows.
