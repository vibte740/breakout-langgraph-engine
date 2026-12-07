"""Deterministic fee-aware exit engine for Strategy D 5-state sessions.

All lifecycle thresholds are expressed as **net-of-fee fractions** (``npnl``)
where ``0.0015 == +0.15%`` after entry + exit taker fees:

  * ``ARMED_OPEN`` 0-45s "Prove-It" window:
      - ``npnl <= -0.0015``                       -> HARD_STOP (market)
      - ``hold >= 30s`` and ``npnl <= -0.0008``   -> EARLY_ADVERSE_30S
      - ``peak_npnl >= +0.0022``                  -> TRAILING_PROFIT
      - ``hold >= 45s`` and ``peak < +0.0010``    -> SCRATCH_MAKER
  * ``TRAILING_PROFIT`` (winners only, up to 300s):
      - ``trail_floor = max(0.0008, 0.55 * peak_npnl)``
      - ``npnl <= trail_floor``                   -> TRAIL
      - ``hold >= 300s``                          -> CAP_300
  * ``SCRATCH_MAKER`` (15s post-only breakeven):
      - maker filled                             -> CLOSED (TIME_45_MAKER)
      - ``15s`` elapsed or ``npnl <= -0.0015``   -> CLOSING_MARKET

The wide exchange catastrophe backstop is ``1.6x`` the hard stop plus fees
(``~0.51%`` on the underlying price), never a tight spread-noise stop.
"""
from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Any

from services.strategy_d_adaptive_exit import (
    AdaptiveExitConfig,
    EXTEND_LANE,
    TradeSnapshot,
    evaluate_adaptive_exit,
    momentum_score,
    normalize_lane,
    resolve_lane,
)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default


def _normalize_side(side: Any) -> str:
    s = str(side or "").strip().upper()
    return "SHORT" if s in {"SHORT", "SELL"} else "LONG"


def _default_journal_path() -> Path:
    env_p = os.getenv("TINY_PROFIT_JOURNAL_CSV", "").strip()
    if env_p:
        return Path(env_p)
    return Path(__file__).resolve().parent.parent / "data" / "tiny_profit_journal.csv"


@dataclass(slots=True)
class TinyProfitConfig:
    """Fee-aware Strategy D exit policy (net PnL values are fractions)."""

    # 5-state lifecycle (net-of-fee fractions)
    hard_stop_net: float = field(default_factory=lambda: _env_float("TINY_PROFIT_HARD_STOP_NET", 0.0015))
    early_adverse_sec: float = field(default_factory=lambda: _env_float("TINY_PROFIT_EARLY_ADVERSE_SEC", 30.0))
    early_adverse_net: float = field(default_factory=lambda: _env_float("TINY_PROFIT_EARLY_ADVERSE_NET", 0.0008))
    prove_it_peak_net: float = field(default_factory=lambda: _env_float("TINY_PROFIT_PROVE_IT_PEAK_NET", 0.0022))
    stall_sec: float = field(default_factory=lambda: _env_float("TINY_PROFIT_STALL_SEC", 45.0))
    stall_peak_below_net: float = field(default_factory=lambda: _env_float("TINY_PROFIT_STALL_PEAK_BELOW_NET", 0.0010))
    trail_floor_min_net: float = field(default_factory=lambda: _env_float("TINY_PROFIT_TRAIL_FLOOR_MIN_NET", 0.0008))
    trail_floor_ratio: float = field(default_factory=lambda: _env_float("TINY_PROFIT_TRAIL_FLOOR_RATIO", 0.55))
    scratch_timeout_sec: float = field(default_factory=lambda: _env_float("TINY_PROFIT_SCRATCH_TIMEOUT_SEC", 15.0))
    cap_sec: float = field(default_factory=lambda: _env_float("TINY_PROFIT_CAP_SEC", 300.0))

    # Wide exchange catastrophe backstop: 1.6x hard stop + round-trip fees.
    hard_stop_pct: float = field(default_factory=lambda: _env_float("TINY_PROFIT_HARD_STOP_PCT", 0.25))
    backstop_multiplier: float = field(default_factory=lambda: _env_float("TINY_PROFIT_BACKSTOP_MULT", 1.6))

    # Costs (percentage points per side)
    taker_fee_pct: float = field(default_factory=lambda: _env_float("TINY_PROFIT_TAKER_FEE_PCT", 0.055))
    maker_fee_pct: float = field(default_factory=lambda: _env_float("TINY_PROFIT_MAKER_FEE_PCT", 0.02))

    # Entry quality mirrors (fraction unless noted)
    min_move_mult: float = field(default_factory=lambda: _env_float("TINY_PROFIT_MIN_MOVE_MULT", 2.2))
    max_spread_pct: float = field(default_factory=lambda: _env_float("TINY_PROFIT_MAX_SPREAD_PCT", 0.0008))
    min_rvol: float = field(default_factory=lambda: _env_float("TINY_PROFIT_MIN_RVOL", 0.90))
    min_body_ratio: float = field(default_factory=lambda: _env_float("TINY_PROFIT_MIN_BODY_RATIO", 0.35))
    max_per_side: int = field(default_factory=lambda: _env_int("TINY_PROFIT_MAX_PER_SIDE", 1))

    # Risk ledger
    symbol_cooldown_sec: float = field(default_factory=lambda: _env_float("TINY_PROFIT_SYMBOL_COOLDOWN_SEC", 900.0))
    direction_breaker_losses: int = field(default_factory=lambda: _env_int("TINY_PROFIT_DIRECTION_BREAKER_LOSSES", 3))
    direction_breaker_sec: float = field(default_factory=lambda: _env_float("TINY_PROFIT_DIRECTION_BREAKER_SEC", 300.0))
    health_gate_max_consec_losses: int = field(default_factory=lambda: _env_int("TINY_PROFIT_HEALTH_GATE_MAX_LOSSES", 5))
    journal_path: Path | None = None

    # Adaptive fee/slippage/ATR exit policy (hybrid TP1 partial + momentum
    # extension + adaptive trailing). Kept as a nested config so every knob is
    # env-overridable and tests can swap it wholesale.
    adaptive: AdaptiveExitConfig = field(default_factory=AdaptiveExitConfig)


def protective_stop_price(
    entry_price: float,
    side: str,
    config: TinyProfitConfig | None = None,
) -> float:
    """Compute the wide exchange-side catastrophe backstop price (``~0.51%``)."""
    entry = float(entry_price or 0.0)
    if entry <= 0:
        return 0.0
    cfg = config or TinyProfitConfig()
    dist_pct = (cfg.backstop_multiplier * cfg.hard_stop_pct) + (2.0 * cfg.taker_fee_pct)
    if _normalize_side(side) == "LONG":
        return round(entry * (1.0 - dist_pct / 100.0), 10)
    return round(entry * (1.0 + dist_pct / 100.0), 10)


def take_profit_price(
    entry_price: float,
    side: str,
    config: TinyProfitConfig | None = None,
) -> float:
    """Return the mandatory exchange-side TP (+0.50% price == +2.5% ROI at 5x)."""
    entry = float(entry_price or 0.0)
    if entry <= 0:
        return 0.0
    cfg = config or TinyProfitConfig()
    move_pct = 0.50
    if _normalize_side(side) == "LONG":
        return round(entry * (1.0 + move_pct / 100.0), 10)
    return round(entry * (1.0 - move_pct / 100.0), 10)


def breakeven_maker_price(
    entry_price: float,
    side: str,
    config: TinyProfitConfig | None = None,
) -> float:
    """Fee-covered breakeven post-only maker exit price (entry taker + exit maker)."""
    entry = float(entry_price or 0.0)
    if entry <= 0:
        return 0.0
    cfg = config or TinyProfitConfig()
    buf_pct = cfg.taker_fee_pct + cfg.maker_fee_pct
    if _normalize_side(side) == "LONG":
        return round(entry * (1.0 + buf_pct / 100.0), 10)
    return round(entry * (1.0 - buf_pct / 100.0), 10)


def compute_trail_floor_pct(
    peak_net_pnl: float,
    config: TinyProfitConfig | None = None,
) -> float:
    """Return dynamic trailing floor as a net fraction.

    ``max(0.0008, 0.55 * peak_npnl)``: lock at least ``+0.08%`` net above all
    fees while retaining 55% of the peak so a fast reversal never turns a
    green trade red.
    """
    cfg = config or TinyProfitConfig()
    return max(cfg.trail_floor_min_net, cfg.trail_floor_ratio * float(peak_net_pnl or 0.0))


# Explicit alias used by callers/tests that reason in net fractions.
compute_trail_floor_net = compute_trail_floor_pct


def compute_pnl_breakdown(
    side: str,
    entry_price: float,
    current_price: float,
    qty: float,
    *,
    taker_fee_pct: float = 0.055,
    exit_is_maker: bool = False,
    maker_fee_pct: float = 0.02,
) -> dict[str, float]:
    """Return exact gross PnL, fees, net PnL USDT, net %, and net fraction."""
    entry = float(entry_price or 0.0)
    curr = float(current_price or 0.0)
    q = max(0.0, float(qty or 0.0))
    if entry <= 0 or curr <= 0:
        return {
            "gross_pnl_usdt": 0.0,
            "fees_usdt": 0.0,
            "net_pnl_usdt": 0.0,
            "net_pnl_pct": 0.0,
            "npnl": 0.0,
        }
    if _normalize_side(side) == "LONG":
        gross_move_pct = ((curr - entry) / entry) * 100.0
        gross_usdt = (curr - entry) * q
    else:
        gross_move_pct = ((entry - curr) / entry) * 100.0
        gross_usdt = (entry - curr) * q
    exit_fee_pct = float(maker_fee_pct) if exit_is_maker else float(taker_fee_pct)
    total_fee_pct = float(taker_fee_pct) + exit_fee_pct
    entry_notional = entry * q
    exit_notional = curr * q
    fees_usdt = (entry_notional * (float(taker_fee_pct) / 100.0)) + (
        exit_notional * (exit_fee_pct / 100.0)
    )
    net_usdt = gross_usdt - fees_usdt
    net_pct = gross_move_pct - total_fee_pct
    return {
        "gross_pnl_usdt": gross_usdt,
        "fees_usdt": fees_usdt,
        "net_pnl_usdt": net_usdt,
        "net_pnl_pct": net_pct,
        "npnl": net_pct / 100.0,
    }


def compute_net_pnl(
    side: str,
    entry_price: float,
    current_price: float,
    qty: float,
    *,
    taker_fee_pct: float = 0.055,
) -> tuple[float, float]:
    """Return ``(net_pnl_usdt, net_pnl_pct)`` assuming taker round-trip fees."""
    bd = compute_pnl_breakdown(
        side,
        entry_price,
        current_price,
        qty,
        taker_fee_pct=taker_fee_pct,
        exit_is_maker=False,
    )
    return bd["net_pnl_usdt"], bd["net_pnl_pct"]


@dataclass
class _TradeState:
    session_id: str
    side: str
    entry_price: float
    qty: float
    opened_at: float
    current_price: float
    broker: str = ""
    symbol: str = ""
    hold_seconds: float = 0.0
    gross_pnl_usdt: float = 0.0
    fees_usdt: float = 0.0
    net_pnl_usdt: float = 0.0
    net_npnl: float = 0.0
    peak_npnl: float = 0.0
    trough_npnl: float = 0.0
    trail_floor_net: float = 0.0
    trailing_active: bool = False
    maker_pending: bool = False
    maker_since: float = 0.0
    # -- adaptive lane state -------------------------------------------
    lane: str = EXTEND_LANE
    atr_frac: float = 0.0
    initial_qty: float = 0.0
    tp1_done: bool = False
    realized_gross_usdt: float = 0.0
    realized_fees_usdt: float = 0.0
    realized_net_usdt: float = 0.0
    pending_close_fraction: float = 0.0
    price_history: deque = field(default_factory=lambda: deque(maxlen=180))


class Engine:
    """Stateful tick-by-tick exit evaluator and risk ledger for Strategy D trades."""

    def __init__(self, config: TinyProfitConfig | None = None) -> None:
        self.config = config or TinyProfitConfig()
        self._trades: dict[str, _TradeState] = {}
        self.health_gate: dict[str, Any] = {
            "healthy": True,
            "consecutive_losses": 0,
            "total_trades": 0,
            "total_net_pnl_usdt": 0.0,
            "last_reason": "",
        }
        self.direction_breaker: dict[str, dict[str, Any]] = {
            "LONG": {"losses": 0, "blocked_until": 0.0},
            "SHORT": {"losses": 0, "blocked_until": 0.0},
        }
        self.symbol_cooldowns: dict[str, float] = {}

    def open_trade(
        self,
        session_id: str,
        *,
        side: str,
        entry_price: float,
        qty: float,
        opened_at: float,
        broker: str = "",
        symbol: str = "",
        peak_npnl: float | None = None,
        trough_npnl: float | None = None,
        trailing_active: bool = False,
        maker_pending: bool = False,
        maker_since: float = 0.0,
        lane: str = EXTEND_LANE,
        atr_frac: float = 0.0,
        initial_qty: float | None = None,
        tp1_done: bool = False,
        realized_net_usdt: float = 0.0,
    ) -> None:
        entry = float(entry_price or 0.0)
        q = max(0.0, float(qty or 0.0))
        norm_side = _normalize_side(side)
        bd = compute_pnl_breakdown(
            norm_side, entry, entry, q, taker_fee_pct=self.config.taker_fee_pct
        )
        init_npnl = bd["npnl"]
        peak = max(float(peak_npnl) if peak_npnl is not None else init_npnl, init_npnl)
        trough = min(float(trough_npnl) if trough_npnl is not None else init_npnl, init_npnl)
        trail_on = bool(
            trailing_active or ((not maker_pending) and peak >= self.config.prove_it_peak_net)
        )
        floor = compute_trail_floor_pct(peak, self.config) if trail_on else 0.0
        self._trades[str(session_id)] = _TradeState(
            session_id=str(session_id),
            side=norm_side,
            entry_price=entry,
            qty=q,
            opened_at=float(opened_at or time.time()),
            current_price=entry,
            broker=str(broker or "").lower(),
            symbol=str(symbol or "").upper(),
            gross_pnl_usdt=bd["gross_pnl_usdt"],
            fees_usdt=bd["fees_usdt"],
            net_pnl_usdt=bd["net_pnl_usdt"],
            net_npnl=init_npnl,
            peak_npnl=peak,
            trough_npnl=trough,
            trail_floor_net=floor,
            trailing_active=trail_on,
            maker_pending=bool(maker_pending),
            maker_since=float(maker_since or 0.0),
            lane=normalize_lane(lane),
            atr_frac=max(0.0, float(atr_frac or 0.0)),
            initial_qty=max(q, float(initial_qty or q)),
            tp1_done=bool(tp1_done),
            realized_net_usdt=float(realized_net_usdt or 0.0),
            price_history=deque([(float(opened_at or time.time()), entry)], maxlen=180),
        )

    def mark_maker_pending(self, session_id: str, maker_since: float | None = None) -> None:
        tr = self._trades.get(str(session_id))
        if tr is not None:
            tr.maker_pending = True
            tr.trailing_active = False
            tr.maker_since = float(maker_since if maker_since is not None else time.time())

    def get_metrics(self, session_id: str) -> dict[str, Any] | None:
        tr = self._trades.get(str(session_id))
        if tr is None:
            return None
        notional = max(0.0, tr.entry_price * tr.qty)
        initial_notional = max(notional, tr.entry_price * max(tr.initial_qty, tr.qty))
        return {
            "hold_seconds": tr.hold_seconds,
            "current_price": tr.current_price,
            "gross_pnl_usdt": tr.gross_pnl_usdt,
            "fees_usdt": tr.fees_usdt,
            "net_pnl_usdt": tr.net_pnl_usdt,
            "net_pnl_pct": tr.net_npnl * 100.0,
            "npnl": tr.net_npnl,
            "npnl_pct": tr.net_npnl * 100.0,
            "peak_npnl": tr.peak_npnl,
            "peak_net_pnl_pct": tr.peak_npnl * 100.0,
            "peak_pnl_usdt": tr.peak_npnl * notional,
            "trough_npnl": tr.trough_npnl,
            "trough_net_pnl_pct": tr.trough_npnl * 100.0,
            "trough_pnl_usdt": tr.trough_npnl * notional,
            "trail_floor_net": tr.trail_floor_net,
            "trail_floor_pct": tr.trail_floor_net * 100.0,
            "lane": tr.lane,
            "atr_frac": tr.atr_frac,
            "qty": tr.qty,
            "initial_qty": tr.initial_qty,
            "notional_usdt": notional,
            "initial_notional_usdt": initial_notional,
            "tp1_done": tr.tp1_done,
            "realized_net_usdt": tr.realized_net_usdt,
            "pending_close_fraction": tr.pending_close_fraction,
        }

    def on_tick(
        self,
        now: float,
        session_id: str,
        mark_price: float,
    ) -> tuple[str, str | None]:
        tr = self._trades.get(str(session_id))
        if tr is None:
            return "HOLD", None
        px = float(mark_price or 0.0)
        if px <= 0:
            return "HOLD", None

        cfg = self.config
        adaptive_cfg = cfg.adaptive
        hold_seconds = max(0.0, float(now) - tr.opened_at)
        bd = compute_pnl_breakdown(
            tr.side,
            tr.entry_price,
            px,
            tr.qty,
            taker_fee_pct=cfg.taker_fee_pct,
            exit_is_maker=False,
        )
        npnl = bd["npnl"]
        tr.current_price = px
        tr.hold_seconds = hold_seconds
        tr.gross_pnl_usdt = bd["gross_pnl_usdt"]
        tr.fees_usdt = bd["fees_usdt"]
        tr.net_pnl_usdt = bd["net_pnl_usdt"]
        tr.net_npnl = npnl
        tr.peak_npnl = max(tr.peak_npnl, npnl)
        tr.trough_npnl = min(tr.trough_npnl, npnl)
        tr.price_history.append((float(now), px))

        # SCRATCH_MAKER: poll is handled by the session manager; here we only
        # enforce the 15s maker deadline and catastrophic protection.
        if tr.maker_pending:
            if npnl <= -cfg.hard_stop_net:
                return "CLOSE_MARKET", "HARD_STOP"
            if tr.maker_since > 0 and (float(now) - tr.maker_since) >= cfg.scratch_timeout_sec:
                return "CLOSE_MARKET", "TIME_45_MARKET"
            return "SCRATCH_MAKER", None

        notional = max(0.0, tr.entry_price * tr.qty)
        initial_notional = max(notional, tr.entry_price * max(tr.initial_qty, tr.qty))
        ref_price = self._reference_price(tr, float(now), adaptive_cfg.momentum_lookback_sec)
        momentum = momentum_score(tr.side, tr.entry_price, px, ref_price, tr.atr_frac)
        snap = TradeSnapshot(
            side=tr.side,
            entry_price=tr.entry_price,
            qty=tr.qty,
            initial_qty=max(tr.initial_qty, tr.qty),
            notional_usdt=notional,
            initial_notional_usdt=initial_notional,
            hold_seconds=hold_seconds,
            net_pnl_usdt=bd["net_pnl_usdt"],
            net_pnl_pct=bd["net_pnl_pct"],
            gross_pnl_usdt=bd["gross_pnl_usdt"],
            fees_usdt=bd["fees_usdt"],
            peak_pnl_usdt=tr.peak_npnl * notional,
            trough_pnl_usdt=tr.trough_npnl * notional,
            peak_pct=tr.peak_npnl * 100.0,
            trough_pct=tr.trough_npnl * 100.0,
            lane=tr.lane,
            atr_frac=tr.atr_frac,
            momentum=momentum,
            tp1_done=tr.tp1_done,
            realized_net_usdt=tr.realized_net_usdt,
        )
        decision = evaluate_adaptive_exit(snap, adaptive_cfg)
        tr.pending_close_fraction = (
            float(decision.close_fraction) if decision.action == "PARTIAL_CLOSE" else 0.0
        )

        if decision.action == "TRAIL_ARMED":
            tr.trailing_active = True
            tr.trail_floor_net = compute_trail_floor_pct(tr.peak_npnl, cfg)
            return "TRAILING_PROFIT", decision.reason or "TRAILING_PROFIT"
        if decision.action == "PARTIAL_CLOSE":
            return "PARTIAL_CLOSE", decision.reason
        if decision.action == "CLOSE_MAKER":
            return "CLOSE_MAKER", decision.reason
        if decision.action == "CLOSE_MARKET":
            return "CLOSE_MARKET", decision.reason
        return "HOLD", None

    @staticmethod
    def _reference_price(tr: _TradeState, now: float, lookback_s: float) -> float | None:
        if not tr.price_history:
            return None
        target = float(now) - max(1.0, float(lookback_s or 10.0))
        ref: float | None = None
        for ts, px in tr.price_history:
            if ts <= target:
                ref = float(px)
            else:
                break
        if ref is None:
            # Not enough history yet: use the oldest sample (never the current
            # price, which would make momentum always zero).
            ref = float(tr.price_history[0][1])
        return ref

    def partial_close(
        self,
        session_id: str,
        fraction: float,
        exit_price: float,
        now: float,
        *,
        exit_is_maker: bool = False,
    ) -> dict[str, Any] | None:
        """Realize a fraction of an open trade and keep the remainder running."""
        tr = self._trades.get(str(session_id))
        if tr is None:
            return None
        frac = max(0.0, min(1.0, float(fraction or 0.0)))
        close_qty = tr.qty * frac
        if close_qty <= 0:
            return None
        cfg = self.config
        bd = compute_pnl_breakdown(
            tr.side,
            tr.entry_price,
            float(exit_price or tr.current_price or tr.entry_price),
            close_qty,
            taker_fee_pct=cfg.taker_fee_pct,
            exit_is_maker=bool(exit_is_maker),
            maker_fee_pct=cfg.maker_fee_pct,
        )
        tr.realized_gross_usdt += float(bd["gross_pnl_usdt"])
        tr.realized_fees_usdt += float(bd["fees_usdt"])
        tr.realized_net_usdt += float(bd["net_pnl_usdt"])
        tr.qty = max(0.0, tr.qty - close_qty)
        tr.tp1_done = True
        return {
            "session_id": tr.session_id,
            "closed_qty": close_qty,
            "remaining_qty": tr.qty,
            "exit_price": float(exit_price or tr.current_price or tr.entry_price),
            "gross_pnl_usdt": float(bd["gross_pnl_usdt"]),
            "fees_usdt": float(bd["fees_usdt"]),
            "net_pnl_usdt": float(bd["net_pnl_usdt"]),
            "realized_net_usdt": tr.realized_net_usdt,
            "closed_at": float(now),
        }

    def _append_journal(self, row: dict[str, Any]) -> None:
        jpath = self.config.journal_path or _default_journal_path()
        try:
            jpath.parent.mkdir(parents=True, exist_ok=True)
            write_header = not jpath.exists()
            fieldnames = [
                "closed_at_utc",
                "session_id",
                "broker",
                "symbol",
                "side",
                "entry_price",
                "exit_price",
                "qty",
                "hold_s",
                "peak_npnl_pct",
                "trough_npnl_pct",
                "gross_pnl",
                "fees",
                "net_pnl",
                "reason",
            ]
            with jpath.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                if write_header:
                    writer.writeheader()
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        except Exception:
            pass

    def close_trade(
        self,
        session_id: str,
        exit_price: float,
        reason: str,
        closed_at: float | None = None,
        *,
        broker: str = "",
        symbol: str = "",
        exit_is_maker: bool = False,
    ) -> dict[str, Any]:
        tr = self._trades.pop(str(session_id), None)
        now = float(closed_at if closed_at is not None else time.time())
        if tr is None:
            return {
                "session_id": str(session_id),
                "reason": reason,
                "closed": False,
                "gross_pnl": 0.0,
                "fees": 0.0,
                "net_pnl": 0.0,
            }

        cfg = self.config
        px = float(exit_price or tr.current_price or tr.entry_price)
        use_maker = bool(exit_is_maker or reason == "TIME_45_MAKER")
        bd = compute_pnl_breakdown(
            tr.side,
            tr.entry_price,
            px,
            tr.qty,
            taker_fee_pct=cfg.taker_fee_pct,
            exit_is_maker=use_maker,
            maker_fee_pct=cfg.maker_fee_pct,
        )
        hold_s = max(0.0, now - tr.opened_at)
        peak_pct = max(tr.peak_npnl, bd["npnl"]) * 100.0
        trough_pct = min(tr.trough_npnl, bd["npnl"]) * 100.0
        eff_broker = broker or tr.broker
        eff_symbol = symbol or tr.symbol

        gross_total = float(bd["gross_pnl_usdt"]) + float(tr.realized_gross_usdt)
        fees_total = float(bd["fees_usdt"]) + float(tr.realized_fees_usdt)
        net_usdt = float(bd["net_pnl_usdt"]) + float(tr.realized_net_usdt)
        initial_notional = max(
            tr.entry_price * max(tr.initial_qty, tr.qty), 1e-9
        )
        net_pct_total = (net_usdt / initial_notional) * 100.0

        # Update Health Gate, Direction Breaker, Symbol Cooldown
        self.health_gate["total_trades"] = int(self.health_gate["total_trades"]) + 1
        self.health_gate["total_net_pnl_usdt"] = round(
            float(self.health_gate["total_net_pnl_usdt"]) + net_usdt, 6
        )
        self.health_gate["last_reason"] = reason
        if net_usdt < 0:
            self.health_gate["consecutive_losses"] = int(self.health_gate["consecutive_losses"]) + 1
            if self.health_gate["consecutive_losses"] >= cfg.health_gate_max_consec_losses:
                self.health_gate["healthy"] = False
            db = self.direction_breaker.setdefault(tr.side, {"losses": 0, "blocked_until": 0.0})
            db["losses"] = int(db["losses"]) + 1
            if db["losses"] >= cfg.direction_breaker_losses:
                db["blocked_until"] = max(float(db["blocked_until"]), now + cfg.direction_breaker_sec)
            if eff_symbol:
                self.symbol_cooldowns[eff_symbol] = max(
                    self.symbol_cooldowns.get(eff_symbol, 0.0),
                    now + cfg.symbol_cooldown_sec,
                )
        else:
            self.health_gate["consecutive_losses"] = 0
            self.health_gate["healthy"] = True
            db = self.direction_breaker.setdefault(tr.side, {"losses": 0, "blocked_until": 0.0})
            db["losses"] = 0

        # ANY stop-loss style close (even fee-adjusted scratch) blocks same-symbol
        # re-entry for 900s. This is what prevents duplicate back-to-back shorts
        # like STRKUSDT immediately re-entering on the next 1m candle.
        reason_u = str(reason or "").upper()
        is_sl_close = any(
            tok in reason_u for tok in ("SL", "HARD_STOP", "EARLY_ADVERSE")
        )
        if is_sl_close and eff_symbol:
            self.symbol_cooldowns[eff_symbol] = max(
                self.symbol_cooldowns.get(eff_symbol, 0.0),
                now + cfg.symbol_cooldown_sec,
            )

        summary = {
            "session_id": tr.session_id,
            "broker": eff_broker,
            "symbol": eff_symbol,
            "side": tr.side,
            "entry_price": tr.entry_price,
            "exit_price": px,
            "qty": tr.initial_qty,
            "remaining_qty": tr.qty,
            "hold_seconds": hold_s,
            "hold_s": hold_s,
            "gross_pnl": gross_total,
            "fees": fees_total,
            "net_pnl": net_usdt,
            "gross_pnl_usdt": gross_total,
            "fees_usdt": fees_total,
            "net_pnl_usdt": net_usdt,
            "net_pnl_pct": net_pct_total,
            "npnl": net_pct_total / 100.0,
            "peak_net_pnl_pct": peak_pct,
            "peak_npnl_pct": peak_pct,
            "trough_net_pnl_pct": trough_pct,
            "reason": reason,
            "lane": tr.lane,
            "tp1_done": tr.tp1_done,
            "realized_net_usdt": tr.realized_net_usdt,
            "health_gate": dict(self.health_gate),
            "direction_breaker": {k: dict(v) for k, v in self.direction_breaker.items()},
            "symbol_cooldown_until": self.symbol_cooldowns.get(eff_symbol, 0.0),
            "closed_at_utc": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(timespec="seconds"),
            "closed": True,
        }
        self._append_journal(summary)
        return summary


def check_min_move(
    expected_move_pct: float,
    config: TinyProfitConfig | None = None,
) -> tuple[bool, str]:
    """Verify expected price move >= ``min_move_mult`` * round-trip taker fees."""
    cfg = config or TinyProfitConfig()
    rt_fee_pct = 2.0 * float(cfg.taker_fee_pct)
    req_pct = float(cfg.min_move_mult) * rt_fee_pct
    if float(expected_move_pct or 0.0) < req_pct:
        return False, f"MOVE_TOO_SMALL:{expected_move_pct:.3f}%<{req_pct:.3f}%"
    return True, "OK"


Cfg = TinyProfitConfig
ExitManager = Engine
