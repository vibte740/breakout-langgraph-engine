# Live Bybit/OKX Routing + 25% Target-Account Sizing

Supersedes the sizing/leverage notes in
`docs/CHANGES_2026-12-03_5x_hybrid_1m.md`. The 1m trigger, 5m/15m bias, 5x
leverage and 8%/8%/12% ROI policy remain in effect.

## 1. Live routing

### Receiver

- `BYBIT_LIVE_ENABLED=true`, `OKX_LIVE_ENABLED=true`, `BINANCE_LIVE_ENABLED=false`.
- Bybit live uses `https://api.bybit.com`.
- OKX live uses `https://www.okx.com` without `x-simulated-trading`.
- `POST /webhook/bybit` and `POST /webhook/okx` default to LIVE.
  - Payload `{"mode": "DEMO"}` overrides to Demo.
  - Aliases `/webhooks/bybit` and `/webhooks/okx` are registered.
- `POST /webhook/binance` is forced to Demo, even if the payload requests LIVE.
- `POST /webhook/all` (and `/webhooks/all`) is dual-mode:
  - Demo execution for Binance/Bybit/OKX,
  - simultaneous LIVE execution for Bybit/OKX when the signal is LIVE or
    `origin='lg'`,
  - Binance never appears in the LIVE target set.
- `/all-live` remains a LIVE-only broadcast for Bybit/OKX (Binance live is
  disabled by the master flag).
- Cross-broker symbol locking applies independently to Demo and Live accounts.

### Engine

- Every webhook payload now includes:
  - `mode: "LIVE"`
  - `size_mode: "balance_pct"`
  - `balance_pct: 0.25`
  - `leverage: 5`
  - `margin_mode: "isolated"`
  - `market_type: "PERPETUAL"`
- `LIVE_WEBHOOK_MODE=all` keeps `/webhook/all` as the single primary endpoint
  (receiver performs Demo+LIVE dual dispatch).
- `LIVE_WEBHOOK_MODE=broker` sends Bybit/OKX signals to `/webhook/bybit` or
  `/webhook/okx` instead, avoiding duplicate live execution.
- Fixed `WEBHOOK_MARGIN_USDT` injection is removed (`0`); raw `quantity` is
  ignored by the receiver's balance sizing.

## 2. Per-account 25% balance sizing

Formula implemented in `tv-webhook-receiver/core/trading_defaults.py`:

```
max_allowed_margin = 0.50 * target_balance_usdt
remaining_headroom = max(0, max_allowed_margin - used_margin_usdt)
trade_margin_usdt  = min(0.25 * target_balance_usdt, remaining_headroom)
notional_usdt      = trade_margin_usdt * leverage      # leverage = 5
base_qty           = notional_usdt / entry_price
contracts          = base_qty / ctVal                  # OKX ctVal; 1 elsewhere
```

- The balance and used-margin queries run under the **target account mode**:
  - Demo wallet for `/webhook/all` Demo leg,
  - Bybit LIVE wallet for the Bybit LIVE leg,
  - OKX LIVE wallet for the OKX LIVE leg.
- Demo and Live are always sized independently.
- Raw payload `qty`/`contracts`/`margin_usdt`/`margin_pct` are ignored in
  `balance_pct` mode.
- Quantity is rounded down to the exchange `stepSize` / `lotSz`; `minQty` and
  `minNotional` are enforced.
- If remaining headroom cannot fund the minimum order, the receiver returns
  `max_50pct_margin_cap_reached` and submits nothing.
- The third 25% position is blocked once two positions already consume 50% of
  the account margin.

## 3. Live fail-safe protection

- SL/TP are attached as reduce-only exchange orders:
  - SL = 8% ROI (1.60% price at 5x),
  - TP1 = 8% ROI (1.60% price at 5x) for 50%,
  - TP2 = 12% ROI (2.40% price at 5x) for the remaining 50%.
- Bybit verifies the SL after entry, retries once with fresh tick rules, then
  emergency-closes the position and sends a critical Telegram alert on failure.
- OKX verifies attached algo orders, emergency-closes on missing SL, and now
  also sends the critical Telegram alert.
- Binance (Demo only) gained a fresh-tick SL retry and the same critical alert
  before its reduce-only emergency close.

## 4. Configuration

Receiver `.env.example`:

```env
BYBIT_LIVE_ENABLED=true
OKX_LIVE_ENABLED=true
BINANCE_LIVE_ENABLED=false
POSITION_BALANCE_PCT=0.25
MAX_TOTAL_MARGIN_PCT=0.50
DEFAULT_LEVERAGE=5
CAP_NOTIONAL_TO_MAX=false
MAX_RISK_USDT=0.0
```

Engine `.env.example`:

```env
POSITION_BALANCE_PCT=0.25
LIVE_WEBHOOK_MODE=all
WEBHOOK_MARGIN_USDT=0
DEFAULT_LEVERAGE=5
TARGET_LEVERAGE=5
MAX_TOTAL_MARGIN_PCT=0.50
```

## 5. Tests

Receiver:

- `test_balance_pct_sizing.py`
  - Demo $50,000 → $12,500 margin / $62,500 notional.
  - Live $200 → $50 margin / $250 notional.
  - 50% cap blocks the third 25% position.
  - OKX ctVal 0.01 / 0.1 / 10 yields exact notional.
- `test_live_dispatch_helpers.py`
  - payload mode resolution, Binance demo lock, 5x isolated dual payload.
- `test_live_dual_routing.py`
  - Bybit/OKX live base URLs, Binance live disabled,
  - `/webhook/bybit` LIVE, `/webhook/okx` Demo override,
  - `/webhook/all` Demo + Bybit/OKX LIVE, Binance skipped in live results.
- Existing ROI, risk, source-tracking and live-panel scripts updated.

Engine:

- `tests/test_lg_origin_and_telegram_audit.py`
  - payload carries `mode=LIVE`, `balance_pct=0.25`, 5x isolated,
  - fixed `margin_usdt` is no longer injected,
  - broker-mode dispatch targets `/webhook/bybit`/`/webhook/okx`.

## 6. Verification

- Live Bybit authentication/balance read succeeded (read-only).
- Live OKX authentication/balance read succeeded without simulated-trading mode.
- Live used-margin reads returned successfully.
- Receiver `/health` and panel remain healthy after rebuild.
