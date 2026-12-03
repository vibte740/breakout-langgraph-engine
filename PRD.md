# Product Requirements Document (PRD)
## Breakout LangGraph Trading Engine — Hybrid Deterministic + AI Gatekeeper

---

## 1. Executive Summary

**Product Name:** Breakout LangGraph Engine  
**Version:** 1.0.0  
**Type:** Low-latency, event-driven cryptocurrency breakout trading orchestration engine  
**Architecture:** Hybrid Deterministic (Python) + AI Gatekeeper (official DeepSeek API)
**Target Users:** Quantitative traders, algorithmic trading teams, hedge funds  
**Deployment:** Docker container (production), local venv (development)

---

## 2. Problem Statement

Current crypto trading bots suffer from:
- **High false-positive rates** on breakout signals (liquidity traps/fakeouts)
- **LLM cost explosion** when invoking AI on every candle
- **No unified framework** combining deterministic math with AI context filtering
- **Fragile state management** — no checkpointing, no crash recovery
- **Hardcoded parameters** — no config-driven risk/strategy tuning
- **Single-exchange dependency** — no multi-venue support

---

## 3. Solution Overview

A production-ready LangGraph workflow engine that:
1. **Scans hourly** for top 20 liquid USDT perpetual pairs (Bybit/Binance)
2. **Monitors continuously** (30s intervals) for Donchian channel breakouts
3. **Computes risk mathematically** — ATR-based SL/TP, position sizing, R:R validation
4. **Invokes AI Gatekeeper ONLY on confirmed breakouts** — filters fakeouts via market structure analysis
5. **Delivers via webhook** to external trading bot with HMAC-signed payloads
6. **Persists state** via SQLite checkpointer for crash recovery

---

## 4. Core Features

### 4.1 Hourly Trending Scanner
- **Source:** CCXT async (Bybit default, configurable)
- **Filter:** 24h volume ≥ $5M, USDT perpetual pairs only
- **Ranking:** By 24h quote volume descending
- **Output:** Top 20 symbols → monitoring universe
- **Schedule:** Every 60 minutes (configurable)

### 4.2 Continuous Monitor Loop (30s default)
For each symbol in universe:
| Step | Component | Latency |
|------|-----------|---------|
| 1 | Fetch OHLCV (15m + 1h) | ~50-100ms |
| 2 | Compute indicators (ATR, EMA, RSI, ADX, Donchian, Volume) | ~1-5ms |
| 3 | Detect breakout (Donchian + volume spike ≥ 2x) | ~1ms |
| 4 | Confirm on 1h candle close | ~1ms |
| 5 | AI Gatekeeper (if confirmed) | ~500-2000ms |
| 6 | Position sizing + webhook delivery | ~100-300ms |

### 4.3 Deterministic Breakout Detection (Zero LLM Cost)
**Long Entry:**
- Close > Donchian High (20-period)
- Volume > 20-bar average × 2.0
- R:R ≥ 2.0 (ATR-based SL/TP)

**Short Entry:**
- Close < Donchian Low (20-period)
- Volume > 20-bar average × 2.0
- R:R ≥ 2.0

**Risk Calculations:**
- SL = Entry ± (ATR × 1.5)
- TP = Entry ± (ATR × 3.0)
- Position Size = (Equity × Risk%) / |Entry - SL|

### 4.4 AI Gatekeeper (Official DeepSeek API)
**Trigger:** ONLY on mathematically confirmed breakouts  
**Model:** Configurable (default: `deepseek-chat`; optional `deepseek-reasoner`)
**Timeout:** 15s (configurable)
**Prompt Context:** Symbol, direction, entry, breakout strength (ATR multiples), volume ratio, ATR%, SL/TP, R:R, trend, momentum, RSI, ADX, EMA alignment

**Decision Schema:**
```json
{
  "action": "APPROVE|REJECT",
  "confidence": 0.0-1.0,
  "reasoning": "brief",
  "risk_factors": ["rsi_overbought", "near_resistance", "counter_trend"]
}
```

**Built-in Rejection Heuristics:**
- Breakout strength < 0.5 ATR
- RSI > 70 (long) / < 30 (short)
- ADX < 20 (chop)
- Counter-trend breakout
- Near key resistance/support

### 4.5 Webhook Execution
- **Protocol:** Async HTTP POST (httpx)
- **Auth:** HMAC-SHA256 signature + timestamp
- **Retry:** Exponential backoff (3 attempts default)
- **Payload:**
```json
{
  "symbol": "BTCUSDT",
  "side": "buy",
  "entry_price": 67450.5,
  "stop_loss": 66890.2,
  "take_profit": 69120.8,
  "quantity": 0.015,
  "risk_reward": 2.15,
  "strategy": "breakout_langgraph",
  "timestamp": "2026-01-15T14:30:00.123456",
  "metadata": {
    "breakout_strength": 1.23,
    "volume_ratio": 3.45,
    "atr": 375.2,
    "ai_confidence": 0.87,
    "ai_reasoning": "Strong trend alignment, volume confirmed"
  }
}
```

### 4.6 State Persistence & Recovery
- **Checkpointer:** LangGraph AsyncSqliteSaver (SQLite)
- **Thread ID:** Per-engine (`breakout_main`)
- **State Schema:** `CoinMonitorState` (TypedDict)
- **Recoverable:** Symbols, market data, signals, AI decisions, trade decisions, execution results, position count, equity

---

## 5. Configuration (Environment Variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `EXCHANGE_ID` | `bybit` | CCXT exchange |
| `EXCHANGE_MARKET_TYPE` | `swap` | `spot` or `swap` |
| `DEEPSEEK_API_KEY` | *required* | Official DeepSeek API key |
| `DEEPSEEK_API_BASE` | `https://api.deepseek.com` | DeepSeek OpenAI-compatible endpoint |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Model for gatekeeper (`deepseek-reasoner` optional) |
| `WEBHOOK_URL` | *required* | Trading bot webhook |
| `WEBHOOK_SECRET` | *required* | HMAC secret |
| `RISK_PER_TRADE_PCT` | `1.0` | % equity per trade |
| `ATR_MULTIPLIER_SL` | `1.5` | SL = Entry ± ATR × mult |
| `ATR_MULTIPLIER_TP` | `3.0` | TP = Entry ± ATR × mult |
| `MIN_RISK_REWARD` | `2.0` | Minimum R:R |
| `VOLUME_SPIKE_MULTIPLIER` | `2.0` | Volume threshold |
| `MAX_CONCURRENT_POSITIONS` | `5` | Position limit |
| `SCAN_INTERVAL_MINUTES` | `60` | Hourly scan interval |
| `MONITOR_INTERVAL_SECONDS` | `30` | Monitor loop interval |
| `CHECKPOINT_DB` | `breakout_checkpoints.sqlite` | Persistence file |

**DeepSeek aliases:** `OPENAI_API_KEY` / `OPENAI_API_BASE` are also accepted; `DEEPSEEK_*` wins when both are set.

---

## 6. CLI Commands

```bash
# Test mode (mock symbols, no API calls)
python main.py test --cycles 3

# Single scan (requires API keys)
python main.py scan --symbols "BTCUSDT,ETHUSDT" --memory

# Continuous monitor loop (production)
python main.py monitor --interval 30 --max-cycles 100
```

---

## 7. Docker Deployment

### 7.1 Dockerfile
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "main.py", "monitor"]
```

### 7.2 docker-compose.yml
```yaml
services:
  breakout-engine:
    build: .
    env_file: .env
    volumes:
      - ./breakout_checkpoints.sqlite:/app/breakout_checkpoints.sqlite
      - ./logs:/app/logs
    restart: unless-stopped
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"
```

---

## 8. Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                      HOURLY SCANNER (60min)                          │
│  CCXT.fetch_tickers() → filter USDT swap vol≥$5M → top 20 symbols   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  CONTINUOUS MONITOR LOOP (30s)                       │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐                │
│  │ FETCH DATA  │─▶│ EVAL BREAKOUT│─▶│ AI GATEKEEPER│                │
│  │ (CCXT Async)│  │ (Determinist)│  │ (DeepSeek)  │                │
│  └─────────────┘  └──────────────┘  └──────┬───────┘                │
│                                            │                          │
│                          ┌─────────────────┴─────────────────┐      │
│                          ▼                                   ▼      │
│                   ┌───────────┐                         ┌────────┐  │
│                   │  APPROVE  │                         │ REJECT │  │
│                   └─────┬─────┘                         └────────┘  │
│                         │                                       │
│                         ▼                                       │
│                  ┌────────────┐                                  │
│                  │  WEBHOOK   │                                  │
│                  │ (Trading   │                                  │
│                  │   Bot)     │                                  │
│                  └────────────┘                                  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 9. Technical Architecture

### 9.1 Project Structure
```
breakout_langgraph_engine/
├── main.py                      # Entry point: scan / monitor / test
├── config/settings.py           # Pydantic BaseSettings + DeepSeek endpoint/key aliases
├── models/state.py              # TypedDict + Pydantic (CoinMonitorState, TradeDecision, etc.)
├── services/
│   ├── market_service.py        # CCXT async wrapper (singleton)
│   ├── strategy_service.py      # Pure Python breakout math + ATR risk
│   └── webhook_service.py       # Async httpx + HMAC + tenacity retry
├── graph/
│   ├── nodes.py                 # LangGraph nodes (fetch, evaluate, gatekeep, execute)
│   └── workflow.py              # StateGraph builder + BreakoutEngine
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### 9.2 Key Design Patterns
- **Repository Pattern:** `MarketService` abstracts exchange access
- **Strategy Pattern:** `StrategyService` encapsulates breakout logic
- **Singleton Services:** Market/Webhook services cached globally
- **Functional State Updates:** `update_bulk_state()` for immutable transitions
- **Conditional Edges:** LangGraph routing via pure functions

---

## 10. Non-Functional Requirements

| Requirement | Target |
|-------------|--------|
| **Latency (deterministic path)** | < 10ms per symbol per cycle |
| **AI Gatekeeper latency** | < 2s (5s timeout) |
| **Throughput** | 20 symbols × 30s = 40 evals/min |
| **Availability** | 99.9% (crash recovery via checkpoint) |
| **Security** | HMAC-signed webhooks, no secrets in logs |
| **Observability** | Structured logging (JSON), file + stdout |
| **Configurability** | 100% via env vars / .env |

---

## 11. Testing Strategy

| Test Type | Coverage |
|-----------|----------|
| **Unit** | Indicators, position sizing, breakout detection, state updates |
| **Integration** | CCXT fetch, webhook delivery, LLM invocation |
| **E2E** | `main.py test --cycles 3` (mock symbols, full workflow) |
| **Chaos** | Kill container mid-cycle → verify state recovery |

---

## 12. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Exchange API rate limits | Medium | High | Semaphore (10 concurrent), `enableRateLimit=true` |
| LLM hallucination | Low | Medium | Strict JSON schema, low temperature (0.0), rejection heuristics |
| Webhook delivery failure | Medium | High | Exponential backoff retry (3x), dead-letter logging |
| State corruption | Low | Critical | SQLite WAL mode, atomic checkpoint writes |
| Market data gaps | Medium | Medium | Skip symbol on empty OHLCV, log warning |
| DeepSeek API outage | Low | Medium | 15s timeout, exact status/body logging, deterministic fallback approval |

---

## 13. Future Enhancements (Post-MVP)

1. **Multi-Exchange Support** — Binance, OKX, Bybit simultaneous
2. **Regime Filter** — ADX/ATR regime classifier before breakout eval
3. **Portfolio Risk** — Correlation-based position limits
4. **Backtest Engine** — Historical replay with same deterministic logic
5. **Prometheus Metrics** — `/metrics` endpoint for Grafana
6. **Strategy Registry** — Versioned strategy genomes (trend/mean-reversion/breakout)
7. **Telegram Alerts** — Native bot integration (currently webhook-only)

---

## 14. Acceptance Criteria

- [ ] `main.py test --cycles 3` completes without errors
- [ ] Hourly scan returns ≥ 10 liquid USDT perpetual pairs
- [ ] Breakout detection fires on historical Donchian breaks
- [ ] AI Gatekeeper returns valid JSON with `approve|reject|defer`
- [ ] Webhook delivers HMAC-signed payload to test endpoint
- [ ] Checkpoint DB recovers state after container restart
- [ ] Position limit respected (max 5 concurrent)
- [ ] All config via `.env` — no hardcoded secrets

---

## 15. Appendix: Official DeepSeek API Integration

The AI Gatekeeper calls the official DeepSeek API directly through the OpenAI-compatible `ChatOpenAI` client:

```python
ChatOpenAI(
    api_key=settings.deepseek_api_key,
    base_url="https://api.deepseek.com",
    model="deepseek-chat",  # or deepseek-reasoner
    timeout=15.0,
)
```

`DEEPSEEK_API_KEY` is required. `DEEPSEEK_API_BASE` and `DEEPSEEK_MODEL` are optional overrides, and the standard `OPENAI_API_KEY` / `OPENAI_API_BASE` aliases are also accepted. Keys are stored only in `.env` (gitignored).

---

**Document Version:** 1.0  
**Last Updated:** 2026-12-02  
**Author:** Senior Quantitative Systems Architect  
**Status:** Ready for Implementation