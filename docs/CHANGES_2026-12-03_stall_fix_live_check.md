# 2026-12-03 — Engine Stall Fix + Live End-to-End Check

## 1. Root cause of the stall

The engine was running (containers healthy, 63 symbols scanned, webhooks returning
202). It was not stopped.

Every near-entry was filtered with:

```
entry skip | ... reason=late_1m_window_elapsed age=21.4s .. 73.4s
```

The 1m impulse window was **15 seconds**, but a full 63-coin cycle took
**20.8–40.0 seconds** (fetching 1m + 5m + 15m for every symbol, then AI/protection
processing). By the time a candidate reached `evaluate_breakout_node`, the just-
closed 1m candle was already 20–70 seconds old.

Secondary filters also blocked some symbols, but correctly:

- `opposing_15m_support_before_tp1` / `opposing_15m_resistance_before_tp1`
- subsequent same-symbol `webhook_cooldown_seconds=900`
- `overextended_entry` once price had moved

## 2. Fix

- Engine `IMPULSE_WINDOW_SECONDS=90` (default 90s).
- Receiver `STALE_1M_MAX_AGE_SEC=105` (90s + transport/AI margin).
- Receiver `MAX_1M_MARK_DRIFT_PCT=0.50` (was 0.25) so live duplicates are not
  rejected after the 20–40s scan latency; the engine's
  `0.25 × ATR(1m)` anti-chase gate remains the primary late-entry guard.
- All other gates remain: HTF 5m/15m bias, closed 1m body/wick/volume,
  exhaustion, clear-path, 5x isolated leverage, 8%/8%/12% ROI.

After rebuild, the engine fired new entries:

- `EULUSDT SHORT` (demo Binance) at 00:06.
- `CCUSDT SHORT` (live Bybit) at 00:10.
- Engine `Live Open Positions: 2/5` and continuing to scan.

## 3. Controlled live check-trade results

### Bybit LIVE — MMTUSDT LONG

| Field | Value |
|---|---|
| Entry order ID | `38bf9f1f-95eb-4cd9-805a-77af4c348460` |
| Fill / qty | `0.1179` / `118 MMT` |
| Notional / margin | `13.9128 USDT` / `2.7826 USDT` |
| Leverage | `5x isolated` |
| SL | `0.116` — conditional order `8fc0f4e7-e95e-4f1b-89f6-d2bd848b03d1` |
| TP1 | `0.1198` (`59`) — order `2ad96b58-ba55-43a4-8152-827ad514c102` |
| TP2 | `0.1208` (`59`) — order `2321ece1-2341-4604-8650-219a0088a1b4` |
| Live balance / used margin | `11.1303` / `2.7862 USDT` |
| Verification | `sl_verified=true`, `tp_verified=true` |

### OKX LIVE — SEI-USDT-SWAP SHORT

| Field | Value |
|---|---|
| Entry order ID | `4152487192643858433` |
| Fill / qty | `0.03523` / `24 contracts` (`ctVal 10` = `240 SEI`) |
| Notional / margin | `8.579 USDT` / `1.7158 USDT` |
| Leverage | `5x isolated` |
| SL | `0.0358` — algo `4152487192643858441` |
| TP1 | `0.03466` (`12`) — algo `4152487201871327233` |
| TP2 | `0.03438` (`12`) — algo `4152487210494816257` |
| Live balance / used margin | `6.8632` / `1.6856 USDT` |
| Verification | `sl_verified=true`, `tp_verified=true` |

Both positions appeared in the live panel portfolio and both Telegram trade-open
alerts were written.

## 4. Additional live engine activity

The engine subsequently opened:

- `CCUSDT SHORT` on Bybit LIVE at `0.07491`, qty `185`, entry order
  `773771c5-a98f-4e63-b08e-65d579e1a271`, SL `0.0762`, TP1 `0.07379`,
  TP2 `0.0732` (SL verified).

Bybit live margin reached the 50% cap (`5.567 / 11.115`), so the next AAVE live
duplicate was correctly rejected with `max_50pct_margin_cap_reached`.

OKX live SUI was rejected at `micro-trade $4.50 < MIN_VIABLE_NOTIONAL_USDT=$5.00`
(pure step-size rounding on a small account), not a routing failure.

## 5. Tests / deployment

- Engine pytest: `87 passed`.
- Receiver targeted pytest: `35 passed`.
- `test_roi_tpsl.py` and `test_all_live_and_panel.py` passed.
- Both containers rebuilt and restarted; receiver `/health` 200.
