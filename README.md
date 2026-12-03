# Breakout LangGraph Engine

Production-ready, low-latency hybrid cryptocurrency breakout trading engine using LangGraph, CCXT (Async), Pydantic, and the official DeepSeek API.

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
- **Multi-Timeframe Analysis**: 15m primary + 1h confirmation
- **Donchian Channel Breakout**: 20-period with volume spike confirmation (2x avg)
- **ATR-Based Risk**: Dynamic SL/TP with configurable multipliers (default 1.5x / 3.0x)
- **Minimum R:R Filter**: Enforces 2:1 risk/reward minimum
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

## Configuration

All settings via `.env` (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `EXCHANGE_ID` | `bybit` | CCXT exchange (bybit, binance, okx, etc.) |
| `EXCHANGE_MARKET_TYPE` | `swap` | `spot` or `swap` (perpetual) |
| `DEEPSEEK_API_BASE` | `https://api.deepseek.com` | DeepSeek OpenAI-compatible API base |
| `DEEPSEEK_MODEL` | `deepseek-chat` | LLM for gatekeeper (or `deepseek-reasoner`) |
| `DEEPSEEK_TIMEOUT` | `15.0` | LLM request timeout (seconds) |
| `RISK_PER_TRADE_PCT` | `1.0` | % of equity per trade |
| `ATR_MULTIPLIER_SL` | `1.5` | Stop loss = entry - ATR × mult |
| `ATR_MULTIPLIER_TP` | `3.0` | Take profit = entry + ATR × mult |
| `MIN_RISK_REWARD` | `2.0` | Minimum R:R ratio |
| `BREAKOUT_LOOKBACK` | `20` | Donchian channel period |
| `VOLUME_SPIKE_MULTIPLIER` | `2.0` | Volume must exceed 20-bar avg × mult |
| `MAX_CONCURRENT_POSITIONS` | `5` | Position limit |
| `SCAN_INTERVAL_MINUTES` | `60` | Hourly trending scan interval |
| `MONITOR_INTERVAL_SECONDS` | `30` | Monitor loop interval |
| `CHECKPOINT_DB` | `breakout_checkpoints.sqlite` | Persistence file |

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