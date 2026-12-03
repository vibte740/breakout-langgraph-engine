# 2026-12-03 — Restore 5m Confirmation, Hard Exposure Caps, Grid Scalper

## 1. 1m loss bleed removed

- Engine primary timeframe reverted to **5m closed-candle confirmation**.
- 15m remains the bias/clear-path timeframe.
- 1m chasing disabled.
- 5m impulse window: 30s engine / 35s receiver.
- AI prompt and strategy label restored to `breakout_langgraph_5m`.

## 2. Hard exposure caps

- `MAX_NOTIONAL_USDT=250` / `MAX_MARGIN_USDT=50` at 5x.
- `MIN_MARGIN_USDT=15` / minimum notional `75`.
- `POSITION_BALANCE_PCT=0.25`.
- `MAX_TOTAL_MARGIN_PCT=0.50`.
- Sizing order: 25% balance → floor to 15 → cap at 50 margin / 250 notional.
- `$5,256–$18,960` notional orders are impossible now.
- Engine mirrors the caps for its internal quantity estimate.

## 3. Market cap / spread / symbol guard

- Reject `market_cap_usd <= $500M`.
- Reject `spread_pct > 0.04%` (0.0004).
- Hard blocklist: `LIGHTUSDT`, `BARDUSDT`, `HANAUSDT`, `AGTUSDT`, `AKEUSDT`.
- Enforced in the engine before AI/execution and again in the receiver
  `validate_payload()` as a backstop.

## 4. No premature negative manual closes

- Panel `/api/panel/close` now looks up the target position and rejects with
  `manual_close_blocked_negative_pnl` when `net_pnl <= 0.80`.
- Exchange-side SL 8% ROI and TP1/TP2 8%/12% ROI own the exit.
- `services/risk_guards.manual_close_allowed()` exposes the same rule.

## 5. ATR-adaptive grid scalper

`services/grid_scalper.py`:

- Regime:
  - ADX(14) < 25 and 0.35% ≤ ATR%(14) ≤ 2.5% → symmetric **range**.
  - ADX ≥ 25 + EMA50 > EMA200 → **trend_long** (buy rungs only above EMAs).
  - ADX ≥ 25 + EMA50 < EMA200 → **trend_short** (sell rungs only below EMAs).
  - Otherwise inactive.
- Step: `clamp(0.6 × ATR%_15m, 0.45%, 1.20%)`.
- 4 rungs: 2 entry + 2 reduce-only TP, post-only LIMIT maker orders.
- Total entry notional capped at `$250` (`$50` margin at 5x).
- Envelope `STOP_MARKET` at 8% ROI beyond the outer grid boundary.
- Recalibrate only with zero inventory after `> 2.5 × step` drift.

## 6. Tests

- Engine: 99 passed.
- `tests/test_grid_scalper_and_caps.py`:
  - notional clamped to `$75–$250`,
  - ADX regime selection, 0.6×ATR step and counter-trend block,
  - sub-$500M and wide-spread rejection,
  - negative-PnL manual close blocked.
- Receiver: 26 targeted tests passed; ROI/panel scripts passed.
