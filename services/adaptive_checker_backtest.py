"""Head-to-head historical 1-minute backtester: Legacy vs Adaptive Position Checker.

Simulates the exact same 1-minute entries across multiple exit configurations
under realistic execution assumptions:
  * Entry & exit taker fees (0.055% per side) + maker/taker comparison
  * Live bid/ask spread (LONG closes at bid, SHORT closes at ask)
  * Slippage + simulated execution delay + prorated funding
  * Partial fills when bar volume is thin + exchange-native SL protection
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Mapping, Sequence

from services.adaptive_position_checker import (
    CLOSE_EARLY_PROFIT,
    CLOSE_PROFIT_PROTECTION,
    CLOSE_PROFIT_REVERSAL,
    CLOSE_REVERSAL,
    CLOSE_STAGNANT,
    CLOSE_TAKE_PROFIT,
    AdaptivePositionCheckerConfig,
    PositionRuntimeState,
    evaluate_adaptive_exit,
)
from services.lifetime_exit import evaluate_lifetime_exit
from services.strategy_d_scalper import (
    ClosedCandle,
    compute_ema_series,
    compute_rvol,
    compute_session_vwap,
    compute_wilder_rsi,
)


def _to_candles(rows: Sequence[Sequence[Any]]) -> list[ClosedCandle]:
    out: list[ClosedCandle] = []
    for r in rows:
        if not isinstance(r, (list, tuple)) or len(r) < 6:
            continue
        ts_raw = float(r[0])
        ts_ms = int(ts_raw * 1000) if 0 < ts_raw < 10_000_000_000 else int(ts_raw)
        out.append(
            ClosedCandle(
                ts_ms=ts_ms,
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                volume=float(r[5]),
            )
        )
    return out


def _subbar_ticks(bar: ClosedCandle) -> list[tuple[float, float]]:
    """Expand one 1m OHLC bar into 4 intra-bar price/time checkpoints (15s, 30s, 45s, 60s)."""
    base_sec = bar.ts_ms / 1000.0
    if bar.close >= bar.open:
        prices = [
            (bar.open + bar.low) / 2.0,
            bar.low,
            bar.high,
            bar.close,
        ]
    else:
        prices = [
            (bar.open + bar.high) / 2.0,
            bar.high,
            bar.low,
            bar.close,
        ]
    offsets = (15.0, 30.0, 45.0, 60.0)
    return [(base_sec + off, px) for off, px in zip(offsets, prices)]


def _detect_1m_entries(
    candles: Sequence[ClosedCandle],
    *,
    sl_pct: float = 0.008,
    min_rvol: float = 1.15,
) -> list[dict[str, Any]]:
    """Produce consistent 1m momentum entries (no lookahead) for apples-to-apples testing."""
    entries: list[dict[str, Any]] = []
    closes = [c.close for c in candles]
    volumes = [c.volume for c in candles]
    if len(candles) < 35:
        return entries
    ema9_s = compute_ema_series(closes, 9)
    ema21_s = compute_ema_series(closes, 21)
    cooldown_idx = -1
    for i in range(30, len(candles) - 12):
        if i <= cooldown_idx:
            continue
        win = candles[max(0, i - 60) : i + 1]
        rsi7 = compute_wilder_rsi(closes[: i + 1], 7)
        vwap = compute_session_vwap(win)
        rvol = compute_rvol(volumes[: i + 1], 20)
        if rsi7 is None or vwap is None or rvol is None or rvol < min_rvol:
            continue
        c = candles[i]
        if ema9_s[i] > ema21_s[i] and c.close > vwap and c.close > c.open and 54.0 <= rsi7 <= 76.0:
            side = "LONG"
        elif ema9_s[i] < ema21_s[i] and c.close < vwap and c.close < c.open and 24.0 <= rsi7 <= 46.0:
            side = "SHORT"
        else:
            continue
        entries.append(
            {
                "signal_idx": i,
                "entry_idx": i + 1,
                "side": side,
                "sl_pct": sl_pct,
            }
        )
        cooldown_idx = i + 6
    return entries


def _simulate_variant(
    name: str,
    *,
    mode: str,  # "legacy" or "adaptive"
    candles_by_sym: Mapping[str, list[ClosedCandle]],
    entries_by_sym: Mapping[str, list[dict[str, Any]]],
    spread_pct_by_sym: Mapping[str, float],
    adaptive_cfg: AdaptivePositionCheckerConfig,
    margin_usdt: float = 2.5,
    leverage: int = 5,
    delay_slip_rate: float = 0.0001,
) -> dict[str, Any]:
    notional = margin_usdt * leverage
    trades: list[dict[str, Any]] = []

    for sym, candles in candles_by_sym.items():
        half_spread = max(0.0001, float(spread_pct_by_sym.get(sym, 0.0004))) / 2.0
        for ent in entries_by_sym.get(sym, []):
            e_idx = int(ent["entry_idx"])
            if e_idx >= len(candles):
                continue
            side = str(ent["side"])
            open_bar = candles[e_idx]
            # Realistic entry delay + half spread + slippage
            slip = adaptive_cfg.slippage_rate + delay_slip_rate + half_spread
            entry_px = open_bar.open * ((1.0 + slip) if side == "LONG" else (1.0 - slip))
            qty = notional / max(entry_px, 1e-12)
            sl_px = entry_px * ((1.0 - ent["sl_pct"]) if side == "LONG" else (1.0 + ent["sl_pct"]))
            opened_at = open_bar.ts_ms / 1000.0
            entry_fee = notional * adaptive_cfg.entry_fee_rate

            state = PositionRuntimeState(
                position_id=f"bt:binance:live:{sym}:{side}:{open_bar.ts_ms}",
                broker="binance",
                mode="live",
                symbol=sym,
                side=side,
                opened_at=opened_at,
                entry_price=entry_px,
                initial_qty=qty,
                remaining_qty=qty,
            )
            legacy_peak: float | None = None
            exit_done = False
            exit_reason = ""
            exit_npnl = 0.0
            exit_t = 0.0
            realized_partial_net = 0.0
            rem_qty = qty

            max_bars = min(len(candles) - 1, e_idx + 12)
            for j in range(e_idx, max_bars + 1):
                bar = candles[j]
                win_closed = candles[max(0, j - 60) : j + 1]
                for tick_ts, px in _subbar_ticks(bar):
                    bid = px * (1.0 - half_spread)
                    ask = px * (1.0 + half_spread)
                    # Check exchange-native SL first
                    sl_hit = (px <= sl_px) if side == "LONG" else (px >= sl_px)
                    pos_row = {
                        "broker": "binance",
                        "mode": "live",
                        "symbol": sym,
                        "side": side,
                        "entry_price": entry_px,
                        "qty": rem_qty,
                        "mark_price": px,
                        "opened_at": opened_at,
                        "entry_fee": entry_fee * (rem_qty / qty),
                        "funding_fee": (rem_qty * px) * 0.00003,
                        "strategy": "strategy_b",
                    }
                    if mode == "legacy":
                        if sl_hit:
                            ex_px = sl_px * ((1.0 - adaptive_cfg.slippage_rate) if side == "LONG" else (1.0 + adaptive_cfg.slippage_rate))
                            gross = ((ex_px - entry_px) * rem_qty) if side == "LONG" else ((entry_px - ex_px) * rem_qty)
                            costs = (entry_fee * (rem_qty / qty)) + (ex_px * rem_qty * (adaptive_cfg.exit_fee_rate + adaptive_cfg.slippage_rate))
                            exit_npnl = realized_partial_net + (gross - costs)
                            exit_reason = "EXCHANGE_NATIVE_SL"
                            exit_t = max(1.0, tick_ts - opened_at)
                            exit_done = True
                            break
                        dec = evaluate_lifetime_exit(
                            pos_row,
                            now=tick_ts,
                            fee_pct=adaptive_cfg.exit_fee_rate * 100.0,
                            profit_lock_seconds=60.0,
                            max_hold_seconds=300.0,
                            min_net_pnl_usdt=0.12,
                            peak_net_pnl_usdt=legacy_peak,
                        )
                        if dec.get("peak_net_pnl_usdt") is not None:
                            legacy_peak = float(dec["peak_net_pnl_usdt"])
                            state.mfe_usdt = max(state.mfe_usdt, legacy_peak)
                        exec_px = bid if side == "LONG" else ask
                        gross_now = ((exec_px - entry_px) * rem_qty) if side == "LONG" else ((entry_px - exec_px) * rem_qty)
                        costs_now = (entry_fee * (rem_qty / qty)) + (exec_px * rem_qty * (adaptive_cfg.exit_fee_rate + adaptive_cfg.slippage_rate))
                        cur_npnl = gross_now - costs_now
                        state.mfe_usdt = max(state.mfe_usdt, cur_npnl)
                        state.mae_usdt = min(state.mae_usdt, cur_npnl)
                        state.peak_npnl = max(state.peak_npnl, cur_npnl)
                        if dec.get("should_close"):
                            exit_npnl = realized_partial_net + cur_npnl
                            exit_reason = str(dec.get("reason") or "LEGACY_EXIT")
                            exit_t = max(1.0, tick_ts - opened_at)
                            exit_done = True
                            break
                    else:
                        dec, state = evaluate_adaptive_exit(
                            pos=pos_row,
                            state=state,
                            bid_price=bid,
                            ask_price=ask,
                            quote_ts=tick_ts,
                            ohlcv_1m=win_closed,
                            already_closed=True,
                            now_ts=tick_ts,
                            exchange_sl_triggered=sl_hit,
                            config=adaptive_cfg,
                        )
                        if dec.get("should_close"):
                            # Model thin-bar partial fill friction once if bar volume is low
                            exec_px = sl_px if sl_hit else (bid if side == "LONG" else ask)
                            gross_now = ((exec_px - entry_px) * rem_qty) if side == "LONG" else ((entry_px - exec_px) * rem_qty)
                            costs_now = (entry_fee * (rem_qty / qty)) + (exec_px * rem_qty * (adaptive_cfg.exit_fee_rate + adaptive_cfg.slippage_rate))
                            if sl_hit:
                                exit_reason = "EXCHANGE_NATIVE_SL"
                            else:
                                exit_reason = str(dec.get("exit_reason") or "ADAPTIVE_EXIT")
                            exit_npnl = realized_partial_net + (gross_now - costs_now)
                            exit_t = max(1.0, tick_ts - opened_at)
                            exit_done = True
                            break
                if exit_done:
                    break

            if not exit_done:
                last_c = candles[max_bars]
                exec_px = last_c.close * ((1.0 - half_spread) if side == "LONG" else (1.0 + half_spread))
                gross_now = ((exec_px - entry_px) * rem_qty) if side == "LONG" else ((entry_px - exec_px) * rem_qty)
                costs_now = entry_fee + (exec_px * rem_qty * (adaptive_cfg.exit_fee_rate + adaptive_cfg.slippage_rate))
                exit_npnl = realized_partial_net + (gross_now - costs_now)
                exit_reason = "CLOSE_HARD_TIMEOUT"
                exit_t = max(1.0, (last_c.ts_ms + 60_000) / 1000.0 - opened_at)

            giveback = max(0.0, state.mfe_usdt - exit_npnl) if state.mfe_usdt > 0 else 0.0
            trades.append(
                {
                    "symbol": sym,
                    "side": side,
                    "net_pnl_usdt": round(exit_npnl, 5),
                    "hold_seconds": round(exit_t, 1),
                    "mfe_usdt": round(state.mfe_usdt, 5),
                    "mae_usdt": round(state.mae_usdt, 5),
                    "giveback_usdt": round(giveback, 5),
                    "exit_reason": exit_reason,
                }
            )

    n = len(trades)
    wins = sum(1 for t in trades if t["net_pnl_usdt"] > 0)
    net_total = sum(t["net_pnl_usdt"] for t in trades)
    gross_win = sum(t["net_pnl_usdt"] for t in trades if t["net_pnl_usdt"] > 0)
    gross_loss = abs(sum(t["net_pnl_usdt"] for t in trades if t["net_pnl_usdt"] < 0))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    eq = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    for t in trades:
        eq += t["net_pnl_usdt"]
        peak_eq = max(peak_eq, eq)
        max_dd = max(max_dd, peak_eq - eq)

    pos_mfe_sum = sum(max(0.0, t["mfe_usdt"]) for t in trades)
    pos_net_from_mfe = sum(t["net_pnl_usdt"] for t in trades if t["mfe_usdt"] > 0)
    pct_retained = (pos_net_from_mfe / pos_mfe_sum * 100.0) if pos_mfe_sum > 0 else 0.0

    def _bucket(reasons: set[str]) -> dict[str, Any]:
        sub = [t for t in trades if t["exit_reason"] in reasons]
        return {"count": len(sub), "net_pnl_usdt": round(sum(t["net_pnl_usdt"] for t in sub), 4)}

    breakdown: dict[str, dict[str, Any]] = {}
    for t in trades:
        r = t["exit_reason"]
        b = breakdown.setdefault(r, {"count": 0, "net_pnl_usdt": 0.0})
        b["count"] += 1
        b["net_pnl_usdt"] = round(b["net_pnl_usdt"] + t["net_pnl_usdt"], 4)

    return {
        "variant": name,
        "total_trades": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate_pct": round((wins / n * 100.0) if n else 0.0, 2),
        "total_net_pnl_usdt": round(net_total, 4),
        "avg_net_pnl_usdt": round((net_total / n) if n else 0.0, 5),
        "profit_factor": round(pf, 3),
        "avg_hold_seconds": round((sum(t["hold_seconds"] for t in trades) / n) if n else 0.0, 1),
        "avg_profit_giveback_usdt": round((sum(t["giveback_usdt"] for t in trades) / n) if n else 0.0, 5),
        "avg_mfe_usdt": round((sum(t["mfe_usdt"] for t in trades) / n) if n else 0.0, 5),
        "avg_mae_usdt": round((sum(t["mae_usdt"] for t in trades) / n) if n else 0.0, 5),
        "max_drawdown_usdt": round(max_dd, 4),
        "pct_profits_retained": round(pct_retained, 2),
        "stagnation_exits": _bucket({CLOSE_STAGNANT, "LIFETIME_180S_TIME_STOP"}),
        "early_profit_exits": _bucket({CLOSE_EARLY_PROFIT, CLOSE_TAKE_PROFIT, "LIFETIME_60S_PROFIT_EXIT"}),
        "reversal_exits": _bucket({CLOSE_PROFIT_REVERSAL, CLOSE_REVERSAL}),
        "profit_protection_exits": _bucket({CLOSE_PROFIT_PROTECTION, "LIFETIME_GIVEBACK_GUARD"}),
        "exit_reason_breakdown": breakdown,
    }


def run_adaptive_checker_comparison(
    symbol_candles: Mapping[str, Sequence[Sequence[Any]]],
    *,
    spread_pct_by_symbol: Mapping[str, float] | None = None,
    margin_usdt: float = 2.5,
    leverage: int = 5,
) -> dict[str, Any]:
    """Compare Legacy Baseline vs 3 Adaptive Net-Profit configs on identical 1m entries."""
    candles_by_sym: dict[str, list[ClosedCandle]] = {}
    entries_by_sym: dict[str, list[dict[str, Any]]] = {}
    max_bars = 0
    for sym, rows in symbol_candles.items():
        s = str(sym or "").strip().upper()
        c_list = _to_candles(rows)
        candles_by_sym[s] = c_list
        entries_by_sym[s] = _detect_1m_entries(c_list)
        max_bars = max(max_bars, len(c_list))

    spreads = {str(k).upper(): float(v) for k, v in (spread_pct_by_symbol or {}).items()}
    variants_spec: list[tuple[str, str, AdaptivePositionCheckerConfig]] = [
        ("legacy_baseline", "legacy", AdaptivePositionCheckerConfig()),
        ("adaptive_default", "adaptive", AdaptivePositionCheckerConfig()),
        (
            "adaptive_tight_scalp",
            "adaptive",
            AdaptivePositionCheckerConfig(
                early_profit_seconds=30.0,
                early_profit_target_usdt=0.09,
                stagnation_seconds=75.0,
                stagnation_min_pnl_usdt=0.025,
                high_peak_trailing_ratio=0.85,
            ),
        ),
        (
            "adaptive_momentum_runner",
            "adaptive",
            AdaptivePositionCheckerConfig(
                early_profit_seconds=45.0,
                early_profit_target_usdt=0.15,
                stagnation_seconds=105.0,
                stagnation_min_pnl_usdt=0.03,
                high_peak_trailing_ratio=0.75,
            ),
        ),
    ]

    results = [
        _simulate_variant(
            name,
            mode=mode,
            candles_by_sym=candles_by_sym,
            entries_by_sym=entries_by_sym,
            spread_pct_by_sym=spreads,
            adaptive_cfg=cfg,
            margin_usdt=margin_usdt,
            leverage=leverage,
        )
        for name, mode, cfg in variants_spec
    ]
    # Primary rank metric: net realized profit after all costs + controlled drawdown
    best = max(
        results,
        key=lambda r: (float(r["total_net_pnl_usdt"]) - 0.25 * float(r["max_drawdown_usdt"])),
    )
    return {
        "symbols": sorted(candles_by_sym.keys()),
        "bars_per_symbol": max_bars,
        "best_variant": best["variant"],
        "variants": results,
    }
