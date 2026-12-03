# Strategy Evolution: `breakout_langgraph_5m` → `mtf_regime_momentum_15m`

> Production incident review and strategy replacement for the **2026-12-03** LIVE session.
>
> Repository: [vibte740/breakout-langgraph-engine](https://github.com/vibte740/breakout-langgraph-engine)

---

## 1. Previous Strategy (retired): `breakout_langgraph_5m`

The previous LangGraph brain was a **5m-scalping Donchian breakout engine** with an optional `CM_MacD_Ult_MTF` fallback and a one-sided bearish continuation path.

### Entry logic

| Component | Previous implementation |
|---|---|
| Primary trigger | Closed **5m** Donchian channel breakout (`BREAKOUT_LOOKBACK = 10`) |
| Confirmation | **15m** EMA/BOS bias |
| Fallback | `CM_MacD_Ult_MTF` breakout (disabled by default) |
| Direction bias | Bearish **SHORT continuation / pullback** was enabled by default |
| Leverage | **5x isolated** |
| Daily trend sync | Daily Supertrend state synchronized from the scanner DB, but not a hard gate against counter-trend SHORT scalps |
| AI gatekeeper | `deepseek-chat`, permissive on “aligned 5m/15m momentum”; did **not** require 1h EMA/VWAP confirmation |

### Risk profile (the fatal inversion)

| Parameter | Previous value | Effect at 5x |
|---|---:|---|
| `SL_ROI_PCT` | **0.15** (15% ROI) | Stop 3.00% adverse price move |
| `TP1_ROI_PCT` | **0.10** (10% ROI) | Only 2.00% favourable move |
| `TP2_ROI_PCT` | **0.15** (15% ROI) | Only 3.00% favourable move |
| Reward:risk | **0.67 : 1** to TP1 | Needed ~60% win rate just to break even before fees |
| Sizing | Binance used up to **$15 margin** while Bybit/OKX used **$5** | One Binance loss carried 3x the dollar weight of a normal win |

The bracket was inverted: a single stop-out wiped out roughly **1.5–2 winning TP1 trades**, and three consecutive stop-outs erased five wins.

---

## 2. Exact 2026-12-03 LIVE Ledger (`trading.db`)

Source rows: `closed_trades.source = LANGGRAPH`, `mode = live`, ordered by `time_ms`.

| # | UTC time | Broker | Symbol | Side | Net PnL | ROI | Margin | Exit |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | 05:22:20 | Bybit | `CCUSDT` | SHORT | **+$0.0975** | +7.07% | $1.38 | TP |
| 2 | 05:22:27 | Bybit | `CCUSDT` | SHORT | **+$0.1082** | +7.77% | $1.39 | TP |
| 3 | 12:09:40 | Binance | `XRPUSDT` | SHORT | **+$0.3812** | +7.63% | $4.99 | TP |
| 4 | 12:10:03 | Binance | `XRPUSDT` | SHORT | **+$0.5198** | +10.41% | $4.99 | TP |
| 5 | 12:10:03 | Binance | `XRPUSDT` | SHORT | **+$0.5226** | manual reconciliation | n/a | Manual/partial |
| 6 | 14:05:48 | Bybit | `ADAUSDT` | SHORT | **−$0.8418** | **−16.92%** | $4.98 | **SL** |
| 7 | 14:10:39 | OKX | `ETC-USDT-SWAP` | SHORT | **−$0.7402** | **−15.00%** | $4.94 | **SL** |
| 8 | 14:34:47 | Binance | `XRPUSDT` | SHORT | **−$2.4979** | **−16.72%** | **$14.94** | **SL** |

### Session summary

- **Wins:** 5 (+$1.6293, ~7%–10.4% ROI each)
- **Losses:** 3 (−$4.0799)
- **Net PnL:** **−$2.4506**
- **Win rate:** **62.5%** (5W / 3L)
- **Profit factor:** **≈0.40**

### Why a 62.5% win rate still lost money

1. **Regime reversal ignored.** Around **14:00 UTC** the market reversed upward, but the brain kept producing one-sided `SHORT` continuation signals because there was no hard 1h EMA/VWAP trend-polarity gate.
2. **Three consecutive same-side SLs.** ADA, ETC and XRP SHORT all stopped out inside 29 minutes. No circuit breaker blocked the second and third SHORT after the first two failed.
3. **Inverted risk:reward.** The 15%–16.9% ROI stops were 1.5–1.7x larger than the 10% ROI TP1. Five small wins could not absorb three full-size losses.
4. **Uneven Binance sizing.** Binance executed XRP with **$14.94 margin** while Bybit/OKX used ≈$5. The single XRP loss (`−$2.4979`) was larger than all five wins combined (`+$1.6293`).
5. **No post-SL direction lock.** The engine could re-enter the same failing side immediately after a stop-out.

---

## 3. Current Active Strategy: `mtf_regime_momentum_15m`

The previous 5m Donchian/short-continuation brain has been replaced by a **bidirectional, multi-timeframe regime + momentum** strategy.

### 3.1 Strict bidirectional trend alignment

A trade is allowed only when **both** the 15m setup and 1h regime agree:

| Direction | 15m requirement | 1h requirement |
|---|---|---|
| **LONG** | `close > EMA20 > EMA50` and `close > VWAP` | `close > EMA20 > EMA50` and `close > VWAP` |
| **SHORT** | `close < EMA20 < EMA50` and `close < VWAP` | `close < EMA20 < EMA50` and `close < VWAP` |

Hard gates on the 15m closed candle:

- `ADX(14) >= 22`
- Volume spike `>= 1.60x` the 20-bar average
- Fresh 15m **BOS/CHOCH** in the trade direction
- Blended R:R `>= 1.60`

A SHORT is **never** allowed while either 15m or 1h is bullish. This directly prevents the 14:00 UTC failure mode.

### 3.2 Same-side SL circuit breaker

Implemented in `services/regime_circuit_breaker.py` and enforced in `graph/nodes.py`:

- **2 consecutive SL hits in the same direction within 2 hours** →
- block that direction for **2 hours**, and
- require a fresh **15m BOS/CHOCH confirmation** before entering the opposite direction.

State is persisted in SQLite (`regime_circuit_breaker.sqlite`) on the shared data volume, so a restart cannot forget the lockout. Exchange-side stop-outs are fed into the breaker from `services/position_monitor_service.py` when a vanished position's last mark crossed its stop.

### 3.3 Corrected risk:reward

| Parameter | New value | 5x price move |
|---|---:|---:|
| `SL_ROI_PCT` | **0.065** (6.5% ROI) | 1.30% |
| `TP1_ROI_PCT` | **0.10** (10% ROI) | 2.00% |
| `TP2_ROI_PCT` | **0.16** (16% ROI) | 3.20% |
| Guardian hard cap | **`MAX_DYNAMIC_SL_ROI = 0.075`** | 1.50% |
| Reward:risk to TP1 | **1.54 : 1** | |
| Reward:risk to TP2 | **2.46 : 1** | |
| TP1 handling | Close 50%, move SL to **+0.5% ROI** breakeven+fees | |
| TP2 handling | Close remaining 50% | |

The Live Position Guardian can never widen a stop past **7.5% ROI**. A −15% to −17% ROI loss is now structurally impossible for a guardian-managed position.

### 3.4 Uniform risk-capped sizing on all three brokers

| Limit | New value |
|---|---:|
| `MIN_MARGIN_USDT` | **$5.00** |
| `MAX_MARGIN_USDT` | **$7.00** |
| `MIN_NOTIONAL_USDT` | **$25.00** |
| `MAX_NOTIONAL_USDT` | **$35.00** |
| Leverage | **5x isolated** |

`services/webhook_service.py` forces the same `$5–$7` margin envelope for Binance, Bybit and OKX regardless of inherited payload or env values. Binance can no longer place a $15 margin trade against $5 Bybit/OKX trades.

### 3.5 DeepSeek gatekeeper update

The `deepseek-chat` prompt in `graph/nodes.py` now explicitly:

- checks 15m **and** 1h `EMA20/EMA50` polarity,
- checks 15m **and** 1h VWAP side,
- requires `ADX(14) >= 22` and 15m volume `>= 1.60x`,
- requires R:R `>= 1.60`,
- rejects **any** counter-trend entry, including a SHORT while either timeframe is bullish.

---

## 4. Code Map

| File | Responsibility |
|---|---|
| `services/strategy_service.py` | `detect_mtf_regime_momentum()` — bidirectional 15m + 1h regime/momentum detector |
| `graph/nodes.py` | fetches 5m/15m/1h candles, builds EMA/VWAP/ADX fields, applies the circuit breaker and new DeepSeek prompt |
| `graph/workflow.py` | LangGraph workflow remains `hourly_scanner → fetch_market_data → evaluate_breakout → ai_gatekeeper → execute_trade` |
| `graph/guardian_graph.py` | LIVE position guardian: 6.5% attach, 7.5% hard cap, profit ratchet |
| `services/live_position_guardian.py` | 3s LIVE position loop and guardian state |
| `services/regime_circuit_breaker.py` | persistent 2-strike same-side SL breaker |
| `services/risk_guards.py` | `$5–$7` margin / `$25–$35` notional clamps |
| `services/roi_levels.py` | 6.5% / 10% / 16% ROI bracket calculator |
| `config/settings.py` | strategy, timeframe, risk, sizing and breaker settings |

---

## 5. Expected Behaviour Change

| Scenario | Previous brain | `mtf_regime_momentum_15m` |
|---|---|---|
| 15m bearish, 1h bullish | SHORT allowed (counter-trend) | **No trade** — 1h polarity veto |
| Price above 15m/1h VWAP | SHORT continuation still allowed | **No SHORT** — VWAP veto |
| Second same-side SL within 2h | Another SHORT allowed | **Direction blocked 2h**; opposite needs 15m BOS/CHOCH |
| 6.5% adverse move | SL at 15% ROI | **Stopped at 6.5% ROI** (guardian max 7.5%) |
| Binance vs Bybit/OKX sizing | Up to $15 vs $5 | **Uniform $5–$7 on all three** |
| R:R < 1.6 | Allowed | **Rejected** |

---

## 6. Verification

Run:

```bash
cd /root/breakout_langgraph_engine
python3 -m pytest tests -q
```

New coverage lives in `tests/test_mtf_regime_momentum.py`:

- 15m + 1h bidirectional trend filtering,
- counter-trend SHORT rejection when 1h is bullish,
- ADX(14) ≥ 22 and volume ≥ 1.6x hard gates,
- two same-side SLs ⇒ 2h direction block + opposite BOS/CHOCH requirement,
- exact 6.5% ROI SL / 10% ROI TP1 / 16% ROI TP2 bracket,
- 7.5% Guardian cap,
- uniform $5–$7 margin / $25–$35 notional across brokers.
