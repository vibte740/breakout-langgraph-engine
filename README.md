# Breakout LangGraph Engine

Production-ready, low-latency hybrid cryptocurrency breakout trading engine using LangGraph, CCXT (Async), Pydantic, and the official DeepSeek API.

## Trading Strategy & Evolution

> **Current active brain:** `mtf_regime_momentum_15m` — bidirectional 15m regime + momentum, confirmed by 1h EMA/VWAP structure, with a same-side SL circuit breaker and uniform $5–$7 risk-capped sizing on Binance, Bybit and OKX.
>
> **Retired brain:** `breakout_langgraph_5m` — one-sided 5m Donchian / short-continuation scalper with a 15% ROI SL against 10%/15% ROI TPs. On 2026-12-03 it went 5W/3L but lost **−$2.4506** because three consecutive counter-trend SHORTs stopped out at −15% to −16.9% ROI after the market flipped bullish.

| Feature | Previous: `breakout_langgraph_5m` | Current: `mtf_regime_momentum_15m` |
|---|---|---|
| Direction | One-sided SHORT continuation bias | **Bidirectional** LONG + SHORT |
| Regime filter | 5m/15m EMA/BOS | **15m + 1h** `close > EMA20 > EMA50` and `close > VWAP` (mirror for SHORT) |
| Momentum gates | Donchian + 5m volume | **15m BOS/CHOCH**, ADX(14) ≥ 22, volume ≥ 1.60x |
| Stop loss | 15% ROI (3.00% price at 5x) | **6.5% ROI** (1.30% price at 5x), Guardian hard cap **7.5%** |
| Take profits | TP1 10% / TP2 15% ROI | **TP1 9% / TP2 15% ROI** (TP1 closes 50%, SL → +0.5% breakeven) |
| Reward:risk | ~0.67:1 to TP1 | **~1.38:1 to TP1 / ~2.31:1 to TP2** |
| Same-side losses | No direction lock | **2 same-side SLs in 2h → block direction 2h + 15m BOS/CHOCH before opposite** |
| Sizing | Binance up to $15 vs $5 Bybit/OKX | **Uniform $5–$7 margin ($25–$35 notional) on all 3 brokers** |
| AI gatekeeper | 5m/15m momentum approval | Requires 15m+1h EMA/VWAP polarity and **R:R ≥ 1.60**, rejects counter-trend |

**Full incident review and strategy specification:**
- 📄 [`docs/STRATEGY_EVOLUTION.md`](https://github.com/vibte740/breakout-langgraph-engine/blob/master/docs/STRATEGY_EVOLUTION.md)
- 🧠 [`graph/workflow.py`](https://github.com/vibte740/breakout-langgraph-engine/blob/master/graph/workflow.py)
- ⚙️ [`graph/nodes.py`](https://github.com/vibte740/breakout-langgraph-engine/blob/master/graph/nodes.py)
- 🛡️ [`graph/guardian_graph.py`](https://github.com/vibte740/breakout-langgraph-engine/blob/master/graph/guardian_graph.py)

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    HOURLY TRENDING SCANNER                       │
│  (Fetches top 20 USDT perpetual pairs by 24h volume)            │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    CONTINUOUS MONITOR LOOP (30s)                 │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐            │
│  │ FETCH DATA  │─▶│ EVAL BREAKOUT│─▶│ AI GATEKEEPER│            │
│  │ (CCXT Async)│  │ (Deterministic)│ │  (DeepSeek)  │            │
│  └─────────────┘  └──────────────┘  └──────┬───────┘            │
│                                             │                    │
│                          ┌──────────────────┴──────────────────┐ │
│                          ▼                                     ▼ │
│                   ┌───────────┐                           ┌────────┐ │
│                   │  APPROVE  │                           │ REJECT │ │
│                   └─────┬─────┘                           └────────┘ │
│                         │                                       │
│                         ▼                                       │
│                  ┌────────────┐                                  │
│                  │  WEBHOOK   │                                  │
│                  │ (Trading   │                                  │
│                  │   Bot)     │                                  │
│                  └────────────┘                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Hybrid Deterministic + AI Gatekeeper Pattern

| Layer | Technology | Responsibility | Latency |
|-------|------------|----------------|---------|
| **Data** | CCXT Async | Market data, OHLCV, orderbook | ~50-100ms |
| **Detection** | Pure Python/NumPy | Donchian breakout, ATR SL/TP, volume filter | ~1-5ms |
| **Gatekeeper** | DeepSeek (`deepseek-chat`) | Fakeout filtering, context analysis | ~500-2000ms |
| **Execution** | httpx Async | Webhook delivery with retry | ~100-300ms |

**Key Principle**: Deterministic math runs on every candle (zero LLM cost). AI Gatekeeper only invoked on *confirmed* mathematical breakouts — acts as high-speed filter, not primary signal generator.

## Features

- **Hourly Trending Scanner**: Auto-discovers top 20 liquid USDT perpetual pairs
- **Bidirectional Multi-Timeframe Analysis**: 15m setup + 1h EMA/VWAP regime
- **Regime Momentum Entries**: 15m BOS/CHOCH, ADX(14) ≥ 22, volume ≥ 1.60x
- **Risk-capped ROI brackets**: 6.5% ROI SL, 9%/15% ROI TPs
- **Same-side SL Circuit Breaker**: 2 same-direction SLs in 2h blocks that side for 2h
- **Always-on Opportunity Hunter**: 15s slot-aware loop across Breakout, Pullback and low-ADX Range setups
- **Active Regime-Flip Cutter**: closes losing LIVE positions when 15m structure reverses or ROI breaches −7.5%
- **Minimum R:R Filter**: Enforces ≥1.60 blended risk/reward
- **AI Fakeout Filter**: LLM evaluates market structure, RSI, ADX, trend alignment
- **Position Sizing**: Risk-per-trade % of equity with contract rounding
- **Concurrency Control**: Max concurrent positions limit
- **Persistence**: SQLite checkpointing via LangGraph AsyncSqliteSaver
- **Per-Symbol Isolation**: Independent thread_id for each symbol
- **Graceful Shutdown**: Signal handling for SIGTERM/SIGINT

## Quick Start

### 1. Install Dependencies

```bash
cd /root/breakout_langgraph_engine
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your credentials
```

Required settings:
- `DEEPSEEK_API_KEY` - Get from https://platform.deepseek.com
- `WEBHOOK_URL` - Your external trading bot webhook endpoint
- `EXCHANGE_API_KEY` / `EXCHANGE_API_SECRET` - Bybit/Binance API credentials

### 3. Run

```bash
# Single hourly scan (test)
python main.py scan

# Continuous monitoring (production)
python main.py monitor --interval 30

# Test mode (no API calls needed)
python main.py test --cycles 5
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `scan` | Run single hourly trending scan + one monitor cycle |
| `monitor` | Run continuous 30s monitor loop with hourly rescans |
| `test` | Run test cycles with in-memory checkpointing |

## Telegram Operator Controls

The `@vibte_ai_bot` server-commander bot exposes the trading kill switch:

| Command | Action |
|---------|--------|
| `/stop` | Persist a global halt, set the receiver hard gate, and market-close **all LIVE + DEMO positions** |
| `/resume` | Clear the receiver gate + engine halt and restart scanning |
| `/tradestatus` | Show halt state and per-broker open-position counts |

How it is wired:

1. `server-commander-bot` writes `data/trading_control.json` (engine halt flag),
   posts `/internal/trading-halt` to the receiver, then calls
   `/internal/flatten-all`.
2. Every entry loop (`run_continuous`, `execute_trade_node`, opportunity hunter,
   master controller, demo lab, live guardian) checks the flag and stops.
3. The receiver independently rejects every non-reduce-only webhook while the
   gate is set, so TradingView alerts and the supertrend scanner cannot open
   positions either.
4. `/resume` clears both gates; no container restart is required.

The engine also ships a standalone long-polling bot
(`services/telegram_control_bot.py`). It is disabled by default
(`TELEGRAM_CONTROL_BOT_ENABLED=false`) because a Telegram bot token can only
have one poller; enable it only with a dedicated bot token.

## Configuration

All settings via `.env` (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `EXCHANGE_ID` | `bybit` | CCXT exchange (bybit, binance, okx, etc.) |
| `EXCHANGE_MARKET_TYPE` | `swap` | `spot` or `swap` (perpetual) |
| `DEEPSEEK_API_BASE` | `https://api.deepseek.com` | DeepSeek OpenAI-compatible API base |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Locked LLM for the gatekeeper |
| `DEEPSEEK_TIMEOUT` | `15.0` | LLM request timeout (seconds) |
| `RISK_PER_TRADE_PCT` | `1.0` | % of equity per trade |
| `ATR_MULTIPLIER_SL` | `1.5` | Stop loss = entry - ATR × mult |
| `ATR_MULTIPLIER_TP` | `3.0` | Take profit = entry + ATR × mult |
| `MIN_RISK_REWARD` | `1.6` | Minimum blended R:R ratio |
| `BREAKOUT_LOOKBACK` | `20` | Donchian channel period |
| `VOLUME_SPIKE_MULTIPLIER` | `1.6` | 15m volume must exceed 20-bar avg × mult |
| `MAX_CONCURRENT_POSITIONS` | `5` | Position limit |
| `SCAN_INTERVAL_MINUTES` | `60` | Hourly trending scan interval |
| `MONITOR_INTERVAL_SECONDS` | `30` | Monitor loop interval |
| `CHECKPOINT_DB` | `breakout_checkpoints.sqlite` | Persistence file |
| `SL_ROI_PCT` | `0.065` | 6.5% ROI hard stop |
| `TP1_ROI_PCT` / `TP2_ROI_PCT` | `0.09` / `0.15` | 9% / 15% ROI take profits |
| `MAX_POSITION_MARGIN_USDT` | `7.0` | Uniform cap on all 3 brokers |

## Webhook Payload

The engine sends this JSON to your trading bot:

```json
{
  "symbol": "BTC/USDT",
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
    "ai_reasoning": "Strong trend alignment, volume confirmed, no resistance overhead"
  }
}
```

## AI Gatekeeper Prompt

The LLM receives structured context and must respond with exact JSON:

```json
{
  "action": "approve|reject|defer",
  "confidence": 0.85,
  "reasoning": "Brief explanation",
  "risk_factors": ["rsi_overbought", "near_resistance"]
}
```

**Rejection criteria** (built into prompt):
- Breakout strength < 0.5 ATR
- RSI > 70 (long) / < 30 (short)
- ADX < 20 (choppy)
- Counter-trend breakout
- Near key resistance/support

## Project Structure

```
breakout_langgraph_engine/
├── main.py                      # Entry point: scan / monitor / test
├── config/settings.py           # Pydantic BaseSettings
├── models/state.py              # TypedDict + Pydantic models
├── services/
│   ├── market_service.py        # CCXT async wrapper
│   ├── strategy_service.py      # Deterministic breakout math
│   └── webhook_service.py       # Async httpx with retry
├── graph/
│   ├── nodes.py                 # LangGraph nodes
│   └── workflow.py              # StateGraph builder + Engine
├── requirements.txt
├── .env.example
└── README.md
```

## Development

### Run Tests

```bash
python -m pytest tests/ -v
```

### Code Quality

```bash
ruff check .
mypy .
```

## Production Deployment

1. **Systemd Service**:
```ini
[Unit]
Description=Breakout LangGraph Engine
After=network.target

[Service]
Type=simple
User=trader
WorkingDirectory=/opt/breakout_langgraph_engine
ExecStart=/opt/breakout_langgraph_engine/.venv/bin/python main.py monitor
Restart=always
RestartSec=10
Environment=PYTHONPATH=/opt/breakout_langgraph_engine

[Install]
WantedBy=multi-user.target
```

2. **Docker**:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "main.py", "monitor"]
```

3. **Monitoring**:
- Logs: `breakout_engine.log` (structured JSON available)
- Metrics: Checkpoint DB for state inspection
- Health: Webhook delivery success rate in logs

## License

MIT