"""Historical 1-minute backtester for Strategy D (1m Pure Momentum Scalper).

Runs ``evaluate_strategy_d_signal`` and ``evaluate_strategy_d_exit`` strictly
sequentially bar-by-bar (no lookahead) with realistic taker fees, slippage,
prorated funding, TP1 50% partial close -> fee-adjusted breakeven + trailing,
momentum reversal, stagnation exit (3-5 bars), and 10-bar hard duration cap.
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Mapping, Sequence

from services.strategy_d_scalper import (
    ClosedCandle,
    StrategyDConfig,
    _resample_closed_1m_to_5m,
    evaluate_strategy_d_exit,
    evaluate_strategy_d_signal,
)


def _to_closed_candles(rows: Sequence[Sequence[Any]]) -> list[ClosedCandle]:
    out: list[ClosedCandle] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        ts_raw = float(row[0])
        ts_ms = int(ts_raw * 1000) if 0 < ts_raw < 10_000_000_000 else int(ts_raw)
        out.append(
            ClosedCandle(
                ts_ms=ts_ms,
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
            )
        )
    return out


def run_strategy_d_backtest(
    symbol_candles: Mapping[str, Sequence[Sequence[Any]]],
    *,
    config: StrategyDConfig | None = None,
    spread_pct_by_symbol: Mapping[str, float] | None = None,
    depth_usd_by_symbol: Mapping[str, float] | None = None,
    quote_volume_by_symbol: Mapping[str, float] | None = None,
    default_spread_pct: float | None = None,
    default_depth_usd: float | None = None,
    spread_is_fraction: bool = True,
) -> dict[str, Any]:
    """Run a realistic bar-by-bar 1m backtest across one or more symbols."""
    cfg = config or StrategyDConfig()
    lev = cfg.effective_leverage()
    notional = cfg.margin_usdt * lev

    trades: list[dict[str, Any]] = []
    signal_counts: dict[str, int] = {}
    rejection_counts: dict[str, int] = {}
    per_symbol: dict[str, dict[str, Any]] = {}
    max_bars = 0

    for raw_sym, rows in symbol_candles.items():
        sym = str(raw_sym or "").strip().upper()
        candles = _to_closed_candles(rows)
        max_bars = max(max_bars, len(candles))
        sym_spread = (spread_pct_by_symbol or {}).get(sym, default_spread_pct)
        sym_depth = (depth_usd_by_symbol or {}).get(sym, default_depth_usd)
        sym_qvol = (quote_volume_by_symbol or {}).get(sym)

        pos: dict[str, Any] | None = None
        last_sl_ts = -1e18
        seen_signal_candles: set[int] = set()
        sym_trades = 0
        sym_wins = 0
        sym_net = 0.0

        start_idx = max(cfg.min_closed_candles, 35)
        for i in range(start_idx, len(candles)):
            bar = candles[i]
            bar_ts_sec = (bar.ts_ms + 60_000) / 1000.0

            # 1) Manage open position on current bar
            if pos is not None:
                entry = float(pos["entry_price"])
                side = str(pos["side"])
                sl = float(pos["sl"])
                tp1 = float(pos["tp1"])
                tp2 = float(pos["tp2"])
                rem_frac = float(pos["rem_frac"])
                tp1_hit = bool(pos["tp1_hit"])
                peak_px = float(pos["peak_price"])

                closed_here = False
                exit_px = bar.close
                exit_reason = ""
                realized_gross = float(pos["realized_gross"])
                realized_fees = float(pos["realized_fees"])

                if side == "LONG":
                    peak_px = max(peak_px, bar.high)
                    pos["peak_price"] = peak_px
                    # Conservative ordering: check SL before TP inside the same 1m bar
                    if bar.low <= sl:
                        exit_px = sl * (1.0 - cfg.slippage_rate)
                        leg_notional = notional * rem_frac
                        realized_gross += leg_notional * ((exit_px - entry) / entry)
                        realized_fees += leg_notional * (cfg.taker_fee_rate + cfg.funding_rate * 0.5)
                        exit_reason = "STRATEGY_D_TP1_BE_SL" if tp1_hit else "STRATEGY_D_STOP_LOSS"
                        closed_here = True
                    else:
                        if not tp1_hit and bar.high >= tp1:
                            tp1_frac = cfg.tp1_close_pct
                            leg_notional = notional * tp1_frac
                            tp1_fill = tp1 * (1.0 - cfg.slippage_rate)
                            realized_gross += leg_notional * ((tp1_fill - entry) / entry)
                            realized_fees += leg_notional * cfg.taker_fee_rate
                            rem_frac = max(0.0, rem_frac - tp1_frac)
                            tp1_hit = True
                            pos["tp1_hit"] = True
                            pos["rem_frac"] = rem_frac
                            if cfg.breakeven_after_tp1:
                                round_cost = (2.0 * cfg.taker_fee_rate) + (2.0 * cfg.slippage_rate) + cfg.funding_rate
                                sl = max(sl, entry * (1.0 + round_cost))
                        if tp1_hit and rem_frac > 0 and bar.high >= tp2:
                            leg_notional = notional * rem_frac
                            tp2_fill = tp2 * (1.0 - cfg.slippage_rate)
                            realized_gross += leg_notional * ((tp2_fill - entry) / entry)
                            realized_fees += leg_notional * (cfg.taker_fee_rate + cfg.funding_rate * 0.5)
                            exit_px = tp2_fill
                            exit_reason = "STRATEGY_D_TP2"
                            closed_here = True
                        elif tp1_hit and cfg.trailing_after_tp1:
                            trail = peak_px * (1.0 - cfg.trailing_callback_pct)
                            sl = max(sl, trail)
                            pos["sl"] = sl
                else:
                    peak_px = min(peak_px, bar.low)
                    pos["peak_price"] = peak_px
                    if bar.high >= sl:
                        exit_px = sl * (1.0 + cfg.slippage_rate)
                        leg_notional = notional * rem_frac
                        realized_gross += leg_notional * ((entry - exit_px) / entry)
                        realized_fees += leg_notional * (cfg.taker_fee_rate + cfg.funding_rate * 0.5)
                        exit_reason = "STRATEGY_D_TP1_BE_SL" if tp1_hit else "STRATEGY_D_STOP_LOSS"
                        closed_here = True
                    else:
                        if not tp1_hit and bar.low <= tp1:
                            tp1_frac = cfg.tp1_close_pct
                            leg_notional = notional * tp1_frac
                            tp1_fill = tp1 * (1.0 + cfg.slippage_rate)
                            realized_gross += leg_notional * ((entry - tp1_fill) / entry)
                            realized_fees += leg_notional * cfg.taker_fee_rate
                            rem_frac = max(0.0, rem_frac - tp1_frac)
                            tp1_hit = True
                            pos["tp1_hit"] = True
                            pos["rem_frac"] = rem_frac
                            if cfg.breakeven_after_tp1:
                                round_cost = (2.0 * cfg.taker_fee_rate) + (2.0 * cfg.slippage_rate) + cfg.funding_rate
                                sl = min(sl, entry * (1.0 - round_cost))
                        if tp1_hit and rem_frac > 0 and bar.low <= tp2:
                            leg_notional = notional * rem_frac
                            tp2_fill = tp2 * (1.0 + cfg.slippage_rate)
                            realized_gross += leg_notional * ((entry - tp2_fill) / entry)
                            realized_fees += leg_notional * (cfg.taker_fee_rate + cfg.funding_rate * 0.5)
                            exit_px = tp2_fill
                            exit_reason = "STRATEGY_D_TP2"
                            closed_here = True
                        elif tp1_hit and cfg.trailing_after_tp1:
                            trail = peak_px * (1.0 + cfg.trailing_callback_pct)
                            sl = min(sl, trail)
                            pos["sl"] = sl

                pos["realized_gross"] = realized_gross
                pos["realized_fees"] = realized_fees

                if not closed_here:
                    window = candles[max(0, i - 60) : i + 1]
                    ex_eval = evaluate_strategy_d_exit(
                        side=side,
                        entry_price=entry,
                        mark_price=bar.close,
                        qty=(notional * rem_frac) / entry,
                        opened_at=float(pos["opened_at"]),
                        now_ts=bar_ts_sec,
                        closed_candles_1m=window,
                        tp1_hit=tp1_hit,
                        peak_price=peak_px,
                        already_closed=True,
                        config=cfg,
                    )
                    if ex_eval.get("should_close"):
                        fill = bar.close * ((1.0 - cfg.slippage_rate) if side == "LONG" else (1.0 + cfg.slippage_rate))
                        leg_notional = notional * rem_frac
                        move = ((fill - entry) / entry) if side == "LONG" else ((entry - fill) / entry)
                        realized_gross += leg_notional * move
                        realized_fees += leg_notional * (cfg.taker_fee_rate + cfg.funding_rate * 0.5)
                        exit_px = fill
                        exit_reason = str(ex_eval.get("reason") or "STRATEGY_D_EXIT")
                        closed_here = True

                if closed_here:
                    net = realized_gross - realized_fees
                    held_bars = max(1, int(i - int(pos["entry_idx"]) + 1))
                    trades.append(
                        {
                            "symbol": sym,
                            "side": side,
                            "entry_price": round(entry, 8),
                            "exit_price": round(exit_px, 8),
                            "score": pos["score"],
                            "held_bars": held_bars,
                            "gross_pnl_usdt": round(realized_gross, 5),
                            "fees_usdt": round(realized_fees, 5),
                            "net_pnl_usdt": round(net, 5),
                            "exit_reason": exit_reason,
                        }
                    )
                    sym_trades += 1
                    if net > 0:
                        sym_wins += 1
                    else:
                        last_sl_ts = bar_ts_sec
                    sym_net += net
                    pos = None
                continue

            # 2) Flat -> evaluate closed 1m bars up to index i, enter on bar i+1 open
            if i + 1 >= len(candles):
                break
            window_rows = [
                [c.ts_ms, c.open, c.high, c.low, c.close, c.volume]
                for c in candles[max(0, i - 79) : i + 1]
            ]
            close_ts_ms = bar.ts_ms + 60_000
            dup = close_ts_ms in seen_signal_candles
            in_cd = (bar_ts_sec - last_sl_ts) < cfg.loss_cooldown_seconds
            window_5m = _resample_closed_1m_to_5m(
                candles[max(0, i - 119) : i + 1]
            )
            rows_5m = [
                [c.ts_ms, c.open, c.high, c.low, c.close, c.volume]
                for c in window_5m
            ]
            sig = evaluate_strategy_d_signal(
                sym,
                window_rows,
                ohlcv_5m=rows_5m or None,
                spread_pct=sym_spread,
                spread_confirmed=(sym_spread is not None),
                spread_is_fraction=spread_is_fraction,
                orderbook_depth_usd=sym_depth,
                quote_volume_24h_usd=sym_qvol,
                has_open_position=False,
                is_duplicate_candle=dup,
                in_loss_cooldown=in_cd,
                now_ts=bar_ts_sec,
                already_closed=True,
                config=cfg,
            )
            signal_counts[sig.signal_status] = signal_counts.get(sig.signal_status, 0) + 1
            if sig.rejection_reason:
                key = sig.rejection_reason.split(":")[0].split(";")[0]
                rejection_counts[key] = rejection_counts.get(key, 0) + 1

            if sig.is_executable:
                seen_signal_candles.add(close_ts_ms)
                next_bar = candles[i + 1]
                slip = (1.0 + cfg.slippage_rate) if sig.direction == "LONG" else (1.0 - cfg.slippage_rate)
                fill_entry = next_bar.open * slip
                # Re-center brackets relative to fill price using same % distances
                sl_dist = abs(sig.entry_price - float(sig.stop_loss or sig.entry_price)) / max(sig.entry_price, 1e-12)
                tp1_dist = cfg.tp1_pct
                tp2_dist = cfg.tp2_pct
                if sig.direction == "LONG":
                    sl_px = fill_entry * (1.0 - sl_dist)
                    tp1_px = fill_entry * (1.0 + tp1_dist)
                    tp2_px = fill_entry * (1.0 + tp2_dist)
                else:
                    sl_px = fill_entry * (1.0 + sl_dist)
                    tp1_px = fill_entry * (1.0 - tp1_dist)
                    tp2_px = fill_entry * (1.0 - tp2_dist)
                pos = {
                    "symbol": sym,
                    "side": sig.direction,
                    "entry_price": fill_entry,
                    "sl": sl_px,
                    "tp1": tp1_px,
                    "tp2": tp2_px,
                    "rem_frac": 1.0,
                    "tp1_hit": False,
                    "peak_price": fill_entry,
                    "opened_at": bar_ts_sec,
                    "entry_idx": i + 1,
                    "score": sig.signal_score,
                    "realized_gross": 0.0,
                    "realized_fees": notional * (cfg.taker_fee_rate + cfg.funding_rate * 0.5),
                }

        per_symbol[sym] = {
            "bars": len(candles),
            "trades": sym_trades,
            "wins": sym_wins,
            "losses": sym_trades - sym_wins,
            "net_pnl_usdt": round(sym_net, 5),
        }

    total_trades = len(trades)
    wins = sum(1 for t in trades if t["net_pnl_usdt"] > 0)
    losses = total_trades - wins
    gross_pnl = sum(t["gross_pnl_usdt"] for t in trades)
    total_fees = sum(t["fees_usdt"] for t in trades)
    net_pnl = sum(t["net_pnl_usdt"] for t in trades)
    gross_win = sum(t["net_pnl_usdt"] for t in trades if t["net_pnl_usdt"] > 0)
    gross_loss = abs(sum(t["net_pnl_usdt"] for t in trades if t["net_pnl_usdt"] < 0))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    eq = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    for t in trades:
        eq += t["net_pnl_usdt"]
        peak_eq = max(peak_eq, eq)
        max_dd = max(max_dd, peak_eq - eq)

    exit_reasons: dict[str, int] = {}
    for t in trades:
        r = str(t["exit_reason"])
        exit_reasons[r] = exit_reasons.get(r, 0) + 1

    avg_hold = (sum(t["held_bars"] for t in trades) / total_trades) if total_trades else 0.0
    return {
        "strategy_id": "strategy_d",
        "timeframe": cfg.timeframe,
        "symbols": sorted(per_symbol.keys()),
        "bars_per_symbol": max_bars,
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / total_trades * 100.0) if total_trades else 0.0, 2),
        "profit_factor": round(profit_factor, 3),
        "total_gross_pnl_usdt": round(gross_pnl, 4),
        "total_fees_usdt": round(total_fees, 4),
        "total_net_pnl_usdt": round(net_pnl, 4),
        "max_drawdown_usdt": round(max_dd, 4),
        "avg_hold_bars": round(avg_hold, 2),
        "exit_reasons": exit_reasons,
        "signal_counts": signal_counts,
        "rejection_counts": dict(sorted(rejection_counts.items(), key=lambda kv: -kv[1])[:12]),
        "per_symbol": per_symbol,
        "config": asdict(cfg),
    }
