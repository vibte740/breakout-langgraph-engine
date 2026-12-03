# Breakout LangGraph Engine

**Production-oriented, low-latency, multi-exchange cryptocurrency perpetual futures signal engine.**

Built with Python, LangGraph, Async CCXT, Pydantic, NumPy, HTTPX and the official DeepSeek API.

The engine combines deterministic multi-timeframe market analysis with AI-assisted signal validation to identify high-quality LONG and SHORT opportunities across Binance, Bybit and OKX.

**Core principle:** Deterministic strategy first. AI validation second. Risk management always. Manual approval before execution.

---

## 1. Active Trading Strategy

### Current Strategy: `mtf_regime_momentum_15m`

A bidirectional, multi-timeframe momentum strategy designed to identify established market trends and confirmed breakout opportunities.

| Component | Configuration |
|---|---|
| Primary timeframe | 15 minutes |
| Trend confirmation | 1 hour |
| Direction | LONG + SHORT |
| Trend indicators | EMA20, EMA50, VWAP |
| Breakout confirmation | BOS / CHOCH |
| Minimum ADX | 22 |
| Minimum volume ratio | 1.60x |
| Stop loss | 6.5% margin ROI |
| Take profit 1 | 10% margin ROI |
| Take profit 2 | 16% margin ROI |
| TP1 position reduction | 50% |
| Post-TP1 stop | +0.5% ROI |
| Minimum blended R:R | 1.60 |
| Same-side circuit breaker | 2 SLs within 2 hours |
| Circuit-breaker duration | 2 hours |
| Margin allocation | $5–$7 |
| Maximum leverage | 5x |

### LONG conditions

1. 15m and 1h market structure must confirm bullish alignment.
2. Price must be above EMA20 and EMA50.
3. Price must be above VWAP.
4. A valid bullish BOS or CHOCH confirmation must exist on the 15m timeframe.
5. ADX(14) must be at least 22.
6. Volume must exceed the 20-candle average by at least 1.60x.
7. Entry must pass the risk/reward and liquidity checks.
8. AI Gatekeeper must approve the setup.

### SHORT conditions

Apply the inverse bearish conditions:

1. 15m and 1h market structure must confirm bearish alignment.
2. Price must be below EMA20 and EMA50.
3. Price must be below VWAP.
4. A valid bearish BOS or CHOCH confirmation must exist.
5. ADX(14) must be at least 22.
6. Volume must exceed the 20-candle average by at least 1.60x.
7. Entry must pass risk/reward and liquidity checks.
8. AI Gatekeeper must approve the setup.

**Important:** A strong breakout signal is not sufficient when the higher-timeframe trend contradicts the trade direction.

### Retired strategy

`breakout_langgraph_5m`

The previous short-continuation strategy was retired following the December 3, 2026 incident.

The incident demonstrated that consecutive counter-trend SHORT positions could produce negative net PnL despite a positive win/loss count.

The new strategy introduces:
- Bidirectional market analysis.
- Higher-timeframe trend confirmation.
- Same-side stop-loss circuit breaker.
- Smaller, standardized margin allocation.
- Stronger risk/reward validation.

---

## 2. System Architecture

```text
                 MARKET DATA PROVIDERS
              Binance | Bybit | OKX
                         |
                         v
              HOURLY MARKET SCANNER
               Top 20 USDT Perpetuals
                         |
                         v
                ASYNC MARKET ENGINE
             OHLCV | Orderbook | Volume
                         |
                         v
              MULTI-TIMEFRAME ENGINE
                  15m + 1h Analysis
                         |
                         v
               REGIME IDENTIFICATION
                 LONG / SHORT / NONE
                         |
                         v
               MOMENTUM VALIDATION
              BOS / CHOCH / ADX / RVOL
                         |
                         v
                RISK CALCULATION
                SL / TP / SIZE / R:R
                         |
                         v
                 AI GATEKEEPER
                   DeepSeek API
                    /       \
               APPROVE     REJECT
                  |           |
                  v           v
             RISK GUARD    REJECTION LOG
                  |
                  v
             SIGNAL GENERATOR
                  |
                  v
             WEBHOOK DELIVERY
                  |
                  v
              MANUAL APPROVAL
                  |
                  v
           EXTERNAL EXECUTION BOT
             (Disabled by default)
```

### Technology stack

| Layer | Technology | Responsibility |
|---|---|---|
| Exchange connectivity | Async CCXT | Market data |
| Strategy | Python / NumPy | Deterministic indicators |
| Workflow | LangGraph | State and execution flow |
| Validation | Pydantic | Input/output validation |
| AI | DeepSeek API | Signal quality assessment |
| HTTP | HTTPX Async | Webhook delivery |
| Persistence | SQLite | Checkpoints and state |
| Configuration | Pydantic Settings | Environment management |

### AI architecture principle

The AI must never invent a trading signal.

The deterministic engine generates the candidate first. DeepSeek receives the structured market context and decides whether the candidate should be approved, rejected or deferred.

AI failures, timeouts and malformed responses must fail closed: no approval and no webhook execution.

---

## 3. Risk Management

Risk management takes priority over signal frequency.

### Position sizing

Default allocation:

- Minimum margin: $5
- Maximum margin: $7
- Maximum leverage: 5x
- Target notional: $25–$35

The final position quantity must respect the exchange's:
- Minimum quantity.
- Quantity step size.
- Minimum notional.
- Contract size.
- Available margin.

Never round quantity upward in a way that exceeds the approved risk budget.

### ROI versus market-price movement

ROI percentages refer to leveraged margin ROI, not the underlying asset's price movement.

At 5x leverage, assuming linear USDT contracts:

| Parameter | Margin ROI | Approx. price movement |
|---|---:|---:|
| Stop loss | 6.5% | 1.30% |
| TP1 | 10% | 2.00% |
| TP2 | 16% | 3.20% |
| Guardian hard cap | 7.5% | 1.50% |

These are approximate calculations before fees, funding and slippage.

### Take-profit management

1. Initial entry with protective stop.
2. TP1 closes 50% of the position.
3. After confirmed TP1 execution, move the remaining stop to +0.5% ROI.
4. TP2 closes the remaining position.
5. If TP1 is not filled, the original stop remains active.

Never move the stop based only on an unconfirmed webhook response.

### Same-side circuit breaker

Trigger conditions:

- Two LONG stop-losses within two hours: block new LONG entries for two hours.
- Two SHORT stop-losses within two hours: block new SHORT entries for two hours.

The opposite direction is not automatically approved. It must independently pass the complete strategy validation.

Circuit-breaker state must survive application restarts.

### Additional protections

- Maximum concurrent positions: 5.
- No duplicate signals for the same symbol and direction.
- No entries with insufficient liquidity.
- No entries when exchange market data is stale.
- No entries when the risk calculation is invalid.
- No new entries when the system is in a suspended or unhealthy state.

---

## 4. AI Gatekeeper

Model: `deepseek-chat`

The AI evaluates:

- 15m and 1h trend alignment.
- EMA20 / EMA50 structure.
- VWAP positioning.
- BOS / CHOCH confirmation.
- RSI and ADX.
- Volume strength.
- Nearby support and resistance.
- Potential breakout fakeouts.
- Risk/reward quality.

### Required response format

```json
{
  "action": "approve",
  "confidence": 0.87,
  "reasoning": "Bullish 15m momentum aligned with 1h trend.",
  "risk_factors": []
}
```

Allowed actions:

- `approve`
- `reject`
- `defer`

### Rejection conditions

- Counter-trend setup.
- ADX below the required threshold.
- Insufficient volume.
- Breakout strength below 0.5 ATR.
- RSI above 70 for LONG or below 30 for SHORT.
- Price too close to significant resistance/support.
- Invalid risk/reward.
- Insufficient or inconsistent market data.

AI approval cannot override deterministic risk controls.

A confidence score is informational and must not independently increase position size.

---

## 5. Multi-Exchange Integration

Supported exchanges:

| Exchange | Market | Integration |
|---|---|---|
| Binance | USDT Perpetual | CCXT |
| Bybit | USDT Linear Perpetual | CCXT |
| OKX | USDT Perpetual | CCXT |

Each exchange adapter must normalize:

- Symbol identifiers.
- Contract specifications.
- Minimum order quantity.
- Quantity precision.
- Price precision.
- Funding information.
- Orderbook data.
- Market status.

### Exchange safety

The engine is a signal-generation system, not an unrestricted trading executor.

Default configuration:

```env
TRADING_ENABLED=false
MANUAL_APPROVAL_REQUIRED=true
LIVE_EXECUTION_ENABLED=false
WEBHOOK_ENABLED=true
```

These are proposed safety settings and must be implemented and verified in the actual configuration before relying on them.

No live order should be submitted by this engine without an explicit execution authorization.

---

## 6. Webhook Protocol

The engine delivers validated signals to the external trading application.

### Recommended payload

```json
{
  "event": "trade_signal",
  "signal_id": "unique-signal-id",
  "strategy": "mtf_regime_momentum_15m",
  "symbol": "BTC/USDT",
  "exchange": "bybit",
  "market_type": "swap",
  "side": "buy",
  "timeframe": "15m",
  "entry_price": 67450.5,
  "stop_loss": 66573.64,
  "take_profit_1": 68800.0,
  "take_profit_2": 69608.0,
  "margin_usdt": 5,
  "leverage": 5,
  "quantity": 0.00037,
  "risk_reward": 1.60,
  "approval_status": "pending_manual_approval",
  "execution_enabled": false,
  "timestamp": "2026-12-03T14:30:00Z",
  "metadata": {
    "adx": 28.5,
    "volume_ratio": 1.85,
    "trend_15m": "bullish",
    "trend_1h": "bullish",
    "vwap_alignment": true,
    "ai_confidence": 0.87
  }
}
```

*Example schema only. Prices and quantities must be calculated from actual market data and exchange specifications.*

### Delivery requirements

- Unique signal ID.
- HMAC webhook authentication.
- Timestamp validation.
- Duplicate-event protection.
- Configurable request timeout.
- Exponential retry with bounded attempts.
- Delivery acknowledgment.
- Persistent delivery status.
- Rejection and failure logging.

A successful HTTP response means the signal was delivered, not that an order was filled.

---

## 7. CLI Commands

```bash
# Run one market scan
python main.py scan

# Start continuous monitoring
python main.py monitor --interval 30

# Run test cycles
python main.py test --cycles 5

# Run unit tests
python -m pytest tests/ -v

# Check code quality
ruff check .
mypy .
```

| Command | Description |
|---|---|
| `scan` | One market discovery and monitoring cycle |
| `monitor` | Continuous monitoring with hourly rescans |
| `test` | Test execution using in-memory checkpoints |

---

## 8. Environment Configuration

Create the environment file:

```bash
cp .env.example .env
```

### Core configuration

```env
# Exchange
EXCHANGE_ID=bybit
EXCHANGE_MARKET_TYPE=swap

# AI
DEEPSEEK_API_KEY=
DEEPSEEK_API_BASE=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_TIMEOUT=15

# Strategy
RISK_PER_TRADE_PCT=1.0
MIN_RISK_REWARD=1.6
VOLUME_SPIKE_MULTIPLIER=1.6

# Risk
MAX_CONCURRENT_POSITIONS=5
MAX_POSITION_MARGIN_USDT=7.0
SL_ROI_PCT=0.065
TP1_ROI_PCT=0.10
TP2_ROI_PCT=0.16

# Monitoring
SCAN_INTERVAL_MINUTES=60
MONITOR_INTERVAL_SECONDS=30

# Persistence
CHECKPOINT_DB=breakout_checkpoints.sqlite

# Safety
TRADING_ENABLED=false
MANUAL_APPROVAL_REQUIRED=true
LIVE_EXECUTION_ENABLED=false

# Webhook
WEBHOOK_URL=
WEBHOOK_SECRET=
WEBHOOK_ENABLED=true
```

**Configuration integrity:** The actual code must be audited to ensure every environment variable is read and applied. Unsupported or unused variables must not be presented as operational settings.

---

## 9. Project Structure

```text
breakout_langgraph_engine/
│
├── main.py
│
├── config/
│   └── settings.py
│
├── models/
│   └── state.py
│
├── services/
│   ├── market_service.py
│   ├── strategy_service.py
│   ├── risk_service.py
│   ├── webhook_service.py
│   └── exchange_service.py
│
├── graph/
│   ├── nodes.py
│   ├── workflow.py
│   └── guardian_graph.py
│
├── exchanges/
│   ├── binance.py
│   ├── bybit.py
│   └── okx.py
│
├── risk/
│   ├── position_sizing.py
│   ├── circuit_breaker.py
│   └── position_manager.py
│
├── tests/
│   ├── test_strategy.py
│   ├── test_risk.py
│   ├── test_webhook.py
│   └── test_workflow.py
│
├── docs/
│   └── STRATEGY_EVOLUTION.md
│
├── requirements.txt
├── .env.example
└── README.md
```

This is the recommended target structure; verify it against the actual repository before treating it as the current file inventory.

---

## 10. Production Deployment

### Installation

```bash
cd /root/breakout_langgraph_engine

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
```

Configure credentials securely before starting.

### Initial validation

```bash
python -m pytest tests/ -v

ruff check .

mypy .
```

### Test mode

```bash
python main.py test --cycles 5
```

### Production monitoring

```bash
python main.py monitor --interval 30
```

Start in signal-only mode. Verify market data, signal calculations, webhook delivery, duplicate protection and circuit-breaker persistence before considering any execution integration.

### Systemd

```ini
[Unit]
Description=Breakout LangGraph Engine
After=network.target

[Service]
Type=simple
User=trader
WorkingDirectory=/opt/breakout_langgraph_engine
ExecStart=/opt/breakout_langgraph_engine/.venv/bin/python main.py monitor --interval 30
Restart=always
RestartSec=10
Environment=PYTHONPATH=/opt/breakout_langgraph_engine

[Install]
WantedBy=multi-user.target
```

---

## 11. Monitoring and Observability

The production system should record:

- Scanner cycle duration.
- Number of symbols scanned.
- LONG and SHORT candidates.
- Rejection reasons.
- AI approval and rejection rates.
- API latency and timeout rates.
- Webhook delivery success.
- Exchange connectivity.
- Current positions and exposure.
- Realized and unrealized PnL.
- Same-side circuit-breaker status.
- Current system health.

### Health status

Recommended states:

- `HEALTHY`
- `DEGRADED`
- `SUSPENDED`
- `STOPPED`

If critical market data, exchange connectivity, risk calculations or persistence become unreliable, the engine must stop producing executable signals.

---

## 12. Testing Requirements

Before production deployment, validate:

1. LONG and SHORT symmetry.
2. 15m and 1h regime alignment.
3. BOS / CHOCH calculations.
4. ADX and relative-volume thresholds.
5. SL and TP calculations.
6. Net risk/reward after estimated fees.
7. Exchange quantity precision.
8. Minimum notional validation.
9. Partial TP handling.
10. Stop-loss persistence.
11. Circuit-breaker recovery after restart.
12. DeepSeek timeout and invalid JSON handling.
13. Webhook duplicate protection.
14. Exchange disconnection handling.
15. Manual approval enforcement.

Backtests must include trading fees, funding where applicable, slippage and realistic execution assumptions.

---

## 13. Development Roadmap

| Priority | Feature | Objective |
|---|---|---|
| P0 | Strategy/config reconciliation | One source of truth |
| P0 | Risk validation | Prevent invalid orders |
| P0 | Manual approval enforcement | Prevent unauthorized execution |
| P0 | Circuit-breaker persistence | Protect against repeated losses |
| P1 | Webhook reliability | Idempotency and delivery tracking |
| P1 | Multi-exchange normalization | Consistent contract handling |
| P1 | Health monitoring | Detect degraded operation |
| P2 | Performance analytics | Compare LONG vs SHORT |
| P2 | Strategy diagnostics | Identify weak market regimes |
| P2 | Historical signal evaluation | Measure forward performance |

---

## 14. Important Design Principles

1. Never let AI override deterministic risk controls.
2. Never enter a trade solely because of an AI confidence score.
3. Never use a counter-trend signal without explicit strategy validation.
4. Never exceed the approved margin or risk budget.
5. Never assume a webhook acknowledgment means an order was filled.
6. Never allow duplicate signal delivery to create duplicate orders.
7. Never loosen strategy thresholds automatically to increase trading frequency.
8. Never enable live execution without explicit authorization.
9. Preserve risk and circuit-breaker state across restarts.
10. Prefer no trade over a low-quality trade.

---

## License

MIT

## Project

**Breakout LangGraph Engine**

A deterministic-first, AI-assisted cryptocurrency perpetual futures signal engine designed for disciplined, multi-exchange market analysis and controlled execution.
