# 5x Default + 8%/8%/12% ROI + Hybrid 5m/15m Structure with 1m Trigger

Supersedes the leverage/ROI/timeframe parts of `docs/CHANGES_2026-12-03.md`.
The `origin='lg'` attribution and Telegram audit-tab changes from that document
remain in effect.

---

## 1. Leverage: 5x isolated by default

- Engine `config/settings.py`: `target_leverage=5`, `default_leverage=5`.
- Engine `.env`: `DEFAULT_LEVERAGE=5`, `TARGET_LEVERAGE=5`.
- Engine `models/state.py`: `TradeDecision.leverage=5` and `margin_mode='isolated'`.
- Engine position monitor fallbacks use 5x, not 10x.
- Receiver `core/trading_defaults.py`: `DEFAULT_LEVERAGE=5`, `margin_mode='isolated'`.
- Receiver `core/perp_sltp.py`: `TradeConfig.leverage=5.0`.
- Receiver `.env`: demo and live max leverage are `5` for Binance, OKX, and Bybit.
- Receiver panel calculator (`/api/perp-levels`) defaults to `leverage=5`.
- Total used margin across open positions remains capped at 50% of account balance.

## 2. ROI targets: 8% SL / 8% TP1 / 12% TP2

At 5x isolated leverage:

| Level | ROI on margin | Price distance |
|---|---:|---:|
| SL | 8% | 1.60% |
| TP1 | 8% | 1.60% (close 50%) |
| TP2 | 12% | 2.40% (close remaining 50%) |

Formulas:

```
LONG:  sl = entry * (1 - 0.08 / L)
       tp1 = entry * (1 + 0.08 / L)
       tp2 = entry * (1 + 0.12 / L)

SHORT: sl = entry * (1 + 0.08 / L)
       tp1 = entry * (1 - 0.08 / L)
       tp2 = entry * (1 - 0.12 / L)
```

Updated in:

- Engine `services/roi_levels.py` (`SL_ROI_PCT=0.08`, `TP1_ROI_PCT=0.08`,
  `TP2_ROI_PCT=0.12`).
- Engine `graph/nodes.py` pre-order and execution ROI guard.
- Engine `config/settings.py`: `sl_roi_pct=0.08`, `tp1_roi_pct=0.08`,
  `tp2_roi_pct=0.12`, close shares `0.50 / 0.50 / 0.0`.
- Engine `models/state.py` TP allocation defaults `[0.50, 0.50, 0.0]`.
- Engine `services/position_monitor_service.py` TP close defaults.
- Receiver `core/trading_defaults.py`:
  `AUTO_SL=8.0`, `AUTO_TP1=8.0`, `AUTO_TP2=12.0`, `AUTO_TP=8.0`;
  fallback price percentages `1.60 / 1.60 / 2.40`.
- Receiver `.env` and `.env.example` ROI variables.
- Receiver split-TP allocation remains 50/50 with `reduce_only=True`.

The receiver strict ROI guard now also validates single-TP mode correctly
(TP2 is optional in that mode) instead of always requiring a TP2 leg.

## 3. Hybrid entry: 5m/15m structure + closed 1m trigger

### Higher-timeframe bias (`5m` / `15m`)

- Engine fetches 1m trigger candles, 5m structure candles, and 15m confirmation candles.
- `StrategyService.evaluate_timeframe_bias()` computes:
  - EMA20 vs EMA50 trend,
  - BOS/CHOCH against the prior 20-bar swing high/low,
  - prior swing levels for the clear-path check.
- LONG requires `bias_5m_trend == bullish` and `bias_15m_trend == bullish`.
- SHORT requires both to be `bearish`.
- Misalignment → `htf_bias_misaligned`.

### Clear path to TP1

- `StrategyService.clear_path_to_tp1()` rejects:
  - `opposing_15m_resistance_before_tp1` for LONG,
  - `opposing_15m_support_before_tp1` for SHORT.
- The check uses the 15m swing levels between entry and the ROI TP1 price
  (1.60% at 5x).

### Closed 1m trigger candle

The just-closed 1m candle must:

- close beyond the prior 1m Donchian level in the 5m/15m bias direction,
- have a directional body,
- have a rejection wick `<= 0.35 × candle_range`,
- print `>= 1.75×` the 20-bar 1m average volume,
- not be exhausted:
  - range `> 1.8 × ATR(1m)` → `exhausted_1m_candle`,
  - single-bar range `> 1.0%` → `single_bar_spike_exhausted`.

Live price must still be beyond the breakout level; a bounce back inside the
channel → `price_reentered_channel`.

### 15-second next-bar window

- Entry is allowed only within the first **15 seconds** after the 1m candle closes.
- Hard rejects:
  - `late_1m_window_elapsed` — age `> 15s`, missing close timestamp, or future timestamp,
  - `overextended_entry` — live price more than `0.25 × ATR(1m)` from the 1m close.
- The gate runs before the AI gatekeeper and again before webhook dispatch.

### Receiver 1m freshness guard

`tv-webhook-receiver/core/freshness_guard.py` now rejects LangGraph 1m signals:

- arriving more than **20 seconds** after the 1m candle close,
- with live mark drift more than **0.25% (25 bps)** from the 1m breakout close,
- with missing LangGraph metadata (fail closed),
- when mark price is unavailable (fail closed).

Reason: `REJECTED_STALE_1M_SIGNAL` (`REJECTED_STALE_5M_SIGNAL` remains a
backward-compatible alias). HTTP `409`.

The guard runs in `/webhook/all` before enqueue and again in
`_run_execution_pipeline`. Reduce-only/close orders are exempt.

## 4. Configuration added/changed

Engine `.env.example`:

```env
PRIMARY_TIMEFRAME=1m
STRUCTURE_TIMEFRAME=5m
CONFIRMATION_TIMEFRAME=15m
DEFAULT_LEVERAGE=5
TARGET_LEVERAGE=5
SL_ROI_PCT=0.08
TP1_ROI_PCT=0.08
TP2_ROI_PCT=0.12
TP1_CLOSE_PCT=0.50
TP2_CLOSE_PCT=0.50
TP3_CLOSE_PCT=0.0
VOLUME_SPIKE_MULTIPLIER=1.75
MIN_BREAKOUT_VOLUME_MULTIPLIER=1.75
MAX_BREAKOUT_WICK_RATIO=0.35
EXHAUSTION_ATR_MULT=1.8
MAX_SINGLE_BAR_SPIKE_PCT=0.01
IMPULSE_WINDOW_SECONDS=15
MAX_ENTRY_CHASE_ATR_MULT=0.25
```

Receiver `.env.example`:

```env
DEFAULT_LEVERAGE=5
AUTO_SL_ROI_PCT=8.0
AUTO_TP1_ROI_PCT=8.0
AUTO_TP2_ROI_PCT=12.0
AUTO_TP_ROI_PCT=8.0
TP1_CLOSE_PCT=50
TP2_CLOSE_PCT=50
STALE_1M_MAX_AGE_SEC=20
MAX_1M_MARK_DRIFT_PCT=0.25
```

## 5. Tests

Engine:

- `tests/test_hybrid_1m_impulse_entry.py`
  - valid LONG/SHORT 1m breakouts aligned with 5m/15m bias,
  - exact 5x ROI levels: `98.40 / 101.60 / 102.40` on a 100 entry,
  - 50/50 TP allocation,
  - stale `>15s`, exhausted 1m range, >1% single-bar spike, >35% wick,
  - HTF misalignment, opposing 15m swing, chase >0.25 ATR.
- `tests/test_roi_sltp.py`
  - exact 8%/8%/12% formulas at 5x (and 10x formula coverage),
  - tick rounding and long/short level ordering.

Receiver:

- `test_1m_freshness_guard.py` — 20s window, 25 bps drift, missing metadata,
  unavailable mark, exact-20s boundary.
- `test_5x_leverage_roi_defaults.py` — 5x isolated default and exact
  8%/8%/12% LONG/SHORT prices.
- `test_roi_tpsl.py` — updated calibrated defaults and UI/backend parity.

## 6. Operational notes

- `USE_CLOSED_CANDLES=true` remains required.
- The primary/trigger timeframe is now `1m`; 5m/15m are structure/bias only.
- `ENABLE_MACD_FALLBACK` remains `false`; if enabled, fallback signals must still
  carry 1m candle metadata and pass both the bias and 15s gates.
- Existing open positions keep their exchange-side brackets; new positions use
  the 5x / 8%-8%-12% policy.
