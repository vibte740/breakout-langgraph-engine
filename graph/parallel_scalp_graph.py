"""Isolated Parallel Scalping Graph — producer-only strategy nodes.

Architecture (non-negotiable rules):
  1. STRICT PRODUCER -> REDIS -> BROKER WEBHOOK PIPELINE.  Every strategy
     node is a pure *Queue Producer*: it scans its own market slice, audits
     its own history, and — only when both pass — pushes a validated setup
     into the shared Redis Streams queue via
     :mod:`services.redis_queue_producer`.  Nodes NEVER call a broker or a
     webhook directly; the receiver's Redis Queue Worker is the single
     sequential gatekeeper that dispatches to ``/webhook/{broker}``.
  2. BUILT-IN SELF-AUDITING HISTORY READER.  Before queueing any setup each
     node runs :func:`services.node_self_audit.read_own_history_and_audit`
     on its OWN closed/open trade history; a losing node halts itself
     (``SELF_PAUSED_AUDIT``) and the factory spins up a replacement node
     without disturbing healthy nodes or open reduce_only SL/TP orders.

Graph topology (LangGraph ``Send`` dynamic fan-out, zero switching):

    fan_out_strategies ──(Send per ACTIVE strategy)──▶ scalp_strategy_node
                                    │   (all branches fan-in via reducers)
                                    ▼
                          audit_aggregate_node ─▶ END

Each ``Send`` carries the node's own isolated payload: its strategy config,
its own market slice (from ``data/scalping_system.sqlite`` filtered by the
strategy's ``market_filter``), its own ``node_state:{strategy_id}``
namespace (per-node cooldowns persisted under ``data/node_state/``), and its
own closed/open trade history.  No node reads or mutates another node's
state; there is no active-strategy switching and no cascade.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import operator
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Mapping, Sequence, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.types import Send

logger = logging.getLogger(__name__)

UTC3 = timezone(timedelta(hours=3))
NODE_STATE_DIR = Path(os.getenv("PARALLEL_NODE_STATE_DIR", "data/node_state"))
UNIVERSE_DB = Path(os.getenv("SCALPING_DB_PATH", "data/scalping_system.sqlite"))
CANONICAL_UNIVERSE_DB = Path(os.getenv("CANONICAL_UNIVERSE_DB_PATH", "data/canonical_strategy_universe.sqlite"))
FAN_OUT_NODE = "fan_out_strategies"
SCALP_NODE = "scalp_strategy_node"
AGGREGATE_NODE = "audit_aggregate_node"

# LangGraph ``Send`` payloads carry plain data only (live service objects are
# coerced away by the graph runtime), so shared read-only service handles are
# injected through this module-level registry by the scheduler / tests.
_SERVICE_REGISTRY: dict[str, Any] = {}


def register_graph_services(
    *,
    brain: Any | None = None,
    market_service: Any | None = None,
) -> None:
    if brain is not None:
        _SERVICE_REGISTRY["brain"] = brain
    if market_service is not None:
        _SERVICE_REGISTRY["market_service"] = market_service


def clear_graph_services() -> None:
    _SERVICE_REGISTRY.clear()


def _registered_service(name: str) -> Any | None:
    return _SERVICE_REGISTRY.get(name)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
class ParallelScalpState(TypedDict, total=False):
    strategies: list[dict[str, Any]]
    scan_ts: float
    history: list[dict[str, Any]]
    open_positions: list[dict[str, Any]]
    node_results: Annotated[list[dict[str, Any]], operator.add]
    enqueue_events: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]


def _utc3_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.astimezone(UTC3).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Market slice (from the scalping universe DB — per-strategy market_filter)
# --------------------------------------------------------------------------- #
_SLICE_CURSORS: dict[str, int] = {}


def _slice_symbol_key(symbol: str) -> str:
    s = str(symbol or "").strip().upper()
    if "/" in s:
        base, rest = s.split("/", 1)
        quote = rest.split(":", 1)[0]
        return (base + quote).replace("-", "").replace("_", "")
    return s.replace("-SWAP", "").replace("_", "").replace("-", "").replace(":", "")


def market_slice_for(strategy_cfg: Mapping[str, Any], *, limit: int = 10) -> list[dict[str, Any]]:
    """This node's own rotating slice of the full tracked perpetual universe.

    The universe DB contains hundreds of eligible pairs, often the same raw
    ticker on multiple exchanges.  Rows are deduplicated by raw symbol and each
    strategy advances a cursor every tick, so every coin is eventually scanned
    instead of the scanner being pinned to the same top-8 rows forever.
    """
    mf = dict(strategy_cfg.get("market_filter") or {})
    min_atr = float(mf.get("min_atr_1m_pct", 0.0) or 0.0)
    max_atr = float(mf.get("max_atr_1m_pct", 99.0) or 99.0)
    max_spread = float(mf.get("max_spread_pct", 99.0) or 99.0)
    out: list[dict[str, Any]] = []
    try:
        rows: list[tuple[Any, ...]] = []
        if UNIVERSE_DB.exists():
            conn = sqlite3.connect(f"file:{UNIVERSE_DB}?mode=ro", uri=True, timeout=5.0)
            try:
                rows = conn.execute(
                    "SELECT exchange, symbol, atr_1m_pct, spread_pct, "
                    "volume_24h_usd, scalp_score FROM scalp_universe_tickers "
                    "ORDER BY scalp_score DESC, volume_24h_usd DESC"
                ).fetchall()
            finally:
                conn.close()
        if not rows and CANONICAL_UNIVERSE_DB.exists():
            conn = sqlite3.connect(f"file:{CANONICAL_UNIVERSE_DB}?mode=ro", uri=True, timeout=5.0)
            try:
                rows = conn.execute(
                    "SELECT exchange, symbol, atr_1m_pct, spread_pct, "
                    "quote_volume_24h, score FROM active_strategy_tickers "
                    "ORDER BY score DESC, quote_volume_24h DESC"
                ).fetchall()
            finally:
                conn.close()
        if not rows:
            return []
        # One row per raw ticker (best-scoring/best-liquid venue) so duplicate
        # Binance+Bybit+OKX listings do not consume the node's whole slice.
        deduped: dict[str, tuple[str, str, float, float, float, float]] = {}
        for exch, sym, atr, spread, vol, score in rows:
            exch = str(exch or "").strip().lower()
            sym = str(sym or "").strip().upper()
            if exch not in {"binance", "bybit", "okx"} or not sym.endswith("USDT"):
                continue
            key = _slice_symbol_key(sym)
            if not key or key in deduped:
                continue
            deduped[key] = (exch, sym, float(atr or 0.0), float(spread or 0.0),
                            float(vol or 0.0), float(score or 0.0))
        ordered = list(deduped.values())
        if not ordered:
            return []
        sid = str(strategy_cfg.get("strategy_id") or "default")
        want = max(1, int(limit))
        start = _SLICE_CURSORS.get(sid, 0) % len(ordered)
        rotated = ordered[start:] + ordered[:start]
        _SLICE_CURSORS[sid] = (start + want) % len(ordered)
        for exch, sym, atr_val, spread_val, vol, score in rotated:
            # atr=0 means "warming"; let the band pass and fetch live candles.
            if atr_val > 0 and not (min_atr <= atr_val <= max_atr):
                continue
            if spread_val > 0 and spread_val > max_spread:
                continue
            out.append(
                {
                    "broker": exch,
                    "symbol": sym,
                    "price": 0.0,
                    "atr_1m_pct": atr_val,
                    "spread_pct": spread_val,
                    "volume_24h_usd": vol,
                    "scalp_score": score,
                }
            )
            if len(out) >= want:
                break
    except Exception as exc:
        logger.warning("PARALLEL_MARKET_SLICE_ERROR | %s", exc)
    return out


# --------------------------------------------------------------------------- #
# Per-node isolated state namespace (node_state:{strategy_id})
# --------------------------------------------------------------------------- #
def node_state_path(strategy_id: str) -> Path:
    return NODE_STATE_DIR / f"node_state_{strategy_id}.json"


def load_node_state(strategy_id: str) -> dict[str, Any]:
    try:
        return json.loads(node_state_path(strategy_id).read_text(encoding="utf-8"))
    except Exception:
        return {"halted": False, "symbol_cooldowns": {}, "scans": 0}


def save_node_state(strategy_id: str, state: Mapping[str, Any]) -> None:
    try:
        NODE_STATE_DIR.mkdir(parents=True, exist_ok=True)
        node_state_path(strategy_id).write_text(
            json.dumps(dict(state), sort_keys=True, default=str), encoding="utf-8"
        )
    except Exception as exc:
        logger.debug("NODE_STATE_SAVE_FAILED | %s | %s", strategy_id, exc)


# --------------------------------------------------------------------------- #
# Indicators (pure)
# --------------------------------------------------------------------------- #
def _closes(candles: Sequence[Sequence[float]]) -> list[float]:
    return [float(c[4]) for c in candles if len(c) >= 6]


def _ema(values: Sequence[float], n: int) -> list[float]:
    if not values:
        return []
    k = 2.0 / (n + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(out[-1] + k * (v - out[-1]))
    return out


def _rsi(closes: Sequence[float], n: int = 14) -> float | None:
    if len(closes) < n + 1:
        return None
    gains = losses = 0.0
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0.0)
        losses += max(-d, 0.0)
    ag, al = gains / n, losses / n
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (n - 1) + max(d, 0.0)) / n
        al = (al * (n - 1) + max(-d, 0.0)) / n
    if al == 0:
        return 100.0 if ag > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + ag / al)


def _atr(candles: Sequence[Sequence[float]], n: int = 14) -> float | None:
    if len(candles) < 3:
        return None
    trs = []
    for i in range(1, len(candles)):
        hi, lo, pc = float(candles[i][2]), float(candles[i][3]), float(candles[i - 1][4])
        trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)))
    trs = trs[-n:]
    return sum(trs) / len(trs) if trs else None


def _vwap(candles: Sequence[Sequence[float]], window: int = 90) -> float | None:
    rows = candles[-window:]
    if not rows:
        return None
    num = den = 0.0
    for c in rows:
        typical = (float(c[2]) + float(c[3]) + float(c[4])) / 3.0
        vol = float(c[5] or 0.0)
        num += typical * vol
        den += vol
    return (num / den) if den > 0 else float(rows[-1][4])


def _bb(closes: Sequence[float], period: int = 20, std_mult: float = 2.0):
    rows = closes[-period:]
    if len(rows) < period:
        return None
    m = sum(rows) / len(rows)
    sd = math.sqrt(sum((x - m) ** 2 for x in rows) / len(rows))
    return m - std_mult * sd, m, m + std_mult * sd, (2 * std_mult * sd / m * 100.0 if m > 0 else 0.0)


# --------------------------------------------------------------------------- #
# Per-strategy entry evaluators (pure; candles = [ts,o,h,l,c,v], newest last)
# --------------------------------------------------------------------------- #
def _fast_momentum_enabled() -> bool:
    return os.getenv("FAST_MOMENTUM_ENTRY_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def evaluate_entry(
    cfg: Mapping[str, Any], candles: Sequence[Sequence[float]]
) -> dict[str, Any] | None:
    """Return a setup dict for this node's own strategy, or ``None``."""
    sid = str(cfg.get("strategy_id") or "")
    closes = _closes(candles)
    if not closes:
        return None
    last = candles[-1]
    o, h, l, c, v = float(last[1]), float(last[2]), float(last[3]), float(last[4]), float(last[5] or 0.0)
    rng = max(h - l, 1e-12)
    prior_v = float(candles[-2][5] or 0.0) if len(candles) >= 2 else 0.0
    avg_v = (
        sum(float(x[5] or 0.0) for x in candles[-21:-1]) / max(1, min(20, len(candles) - 1))
        if len(candles) >= 2
        else v
    )
    atr = _atr(candles, 14) or (c * 0.002)
    atr_pct = atr / c * 100.0
    disable_native_tp = (
        os.getenv("DISABLE_NATIVE_TP_ORDERS", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )

    def setup(side: str, reason: str) -> dict[str, Any]:
        d = 1.0 if side == "LONG" else -1.0
        sl_roi = float(cfg.get("sl_roi", 0.05))
        tp1_roi = 0.0 if disable_native_tp else float(cfg.get("tp1_roi", 0.05))
        lev = float(cfg.get("leverage", 5))
        sl = c * (1.0 - d * sl_roi / lev)
        tp1 = 0.0 if disable_native_tp else c * (1.0 + d * tp1_roi / lev)
        return {
            "side": side,
            "entry": c,
            "sl": sl,
            "tp1": tp1,
            "atr_pct": round(atr_pct, 4),
            "reason": reason,
        }

    # Unblocked high-throughput 1m directional momentum for all 5 parallel strategies:
    # LONG: close > open; SHORT: close < open (zero multi-indicator rejections).
    if (
        sid in {"strategy_a", "strategy_b", "strategy_c", "strategy_d", "strategy_e"}
        and _fast_momentum_enabled()
        and not cfg.get("strict_legacy_rules")
    ):
        if len(candles) < 2:
            return None
        if c > o:
            return setup("LONG", f"{sid}_fast_1m_direction_long")
        if c < o:
            return setup("SHORT", f"{sid}_fast_1m_direction_short")
        return None

    if len(candles) < 25:
        return None

    if sid == "scalp_vwap_reversion":
        vwap = _vwap(candles, 90)
        if not vwap or vwap <= 0:
            return None
        stretch = float(cfg.get("vwap_stretch_pct", 0.50)) / 100.0
        vol_ratio = float(cfg.get("vwap_confirm_volume_ratio", 1.2))
        wick_ok = (c - l) / rng >= 0.40 if c < vwap else (h - c) / rng >= 0.40
        vol_ok = v >= prior_v * vol_ratio if prior_v > 0 else False
        if c <= vwap * (1.0 - stretch) and wick_ok and vol_ok:
            return setup("LONG", f"vwap_stretch={((vwap - c) / vwap) * 100:.3f}%")
        if c >= vwap * (1.0 + stretch) and wick_ok and vol_ok:
            return setup("SHORT", f"vwap_stretch={((c - vwap) / vwap) * 100:.3f}%")
        return None

    if sid == "scalp_liquidity_sweep":
        look = int(cfg.get("sweep_lookback", 20))
        window = candles[-look - 1 : -1]
        if len(window) < look:
            return None
        swing_lo = min(float(x[3]) for x in window)
        swing_hi = max(float(x[2]) for x in window)
        pierce = float(cfg.get("sweep_min_pierce_pct", 0.02)) / 100.0
        if l <= swing_lo * (1.0 - pierce) and c > swing_lo:
            return setup("LONG", f"swept_low={swing_lo:.8g}_reclaimed")
        if h >= swing_hi * (1.0 + pierce) and c < swing_hi:
            return setup("SHORT", f"swept_high={swing_hi:.8g}_reclaimed")
        return None

    if sid == "scalp_ema_pullback":
        e_fast, e_slow = _ema(closes, int(cfg.get("ema_fast", 9))), _ema(closes, int(cfg.get("ema_slow", 21)))
        if len(e_fast) < 31 or len(e_slow) < 31:
            return None
        # ribbon integrity: <= N crosses in the last 30 bars
        crosses = sum(
            1
            for i in range(-30, 0)
            if (e_fast[i] > e_slow[i]) != (e_fast[i - 1] > e_slow[i - 1])
        )
        if crosses > int(cfg.get("max_ema_crosses_30bars", 2)):
            return None
        zone = atr * float(cfg.get("pullback_zone_atr_mult", 0.35))
        vol_ok = v >= prior_v * float(cfg.get("confirm_volume_ratio", 1.1)) if prior_v > 0 else True
        if e_fast[-1] > e_slow[-1] and l <= e_fast[-1] + zone and c > o and (c - l) / rng >= 0.35 and vol_ok:
            return setup("LONG", "ema_pullback_long_with_rejection_wick")
        if e_fast[-1] < e_slow[-1] and h >= e_fast[-1] - zone and c < o and (h - c) / rng >= 0.35 and vol_ok:
            return setup("SHORT", "ema_pullback_short_with_rejection_wick")
        return None

    if sid == "scalp_bb_squeeze_breakout":
        bb = _bb(closes, int(cfg.get("bb_period", 20)), float(cfg.get("bb_std", 2.0)))
        if not bb:
            return None
        lower, mid, upper, width_pct = bb
        hist = [
            _bb(closes[: i + 1], int(cfg.get("bb_period", 20)), float(cfg.get("bb_std", 2.0)))
            for i in range(len(closes) - 120, len(closes), 10)
            if i >= int(cfg.get("bb_period", 20))
        ]
        widths = sorted(w[3] for w in hist if w)
        pct_rank = (bisect_idx := sum(1 for w in widths if w <= width_pct)) / max(1, len(widths)) * 100.0
        squeezed = pct_rank <= float(cfg.get("squeeze_percentile", 20))
        vol_ok = v >= avg_v * float(cfg.get("release_volume_ratio", 1.5)) if avg_v > 0 else False
        if squeezed and vol_ok and c > upper:
            return setup("LONG", f"bb_squeeze_release_rank={pct_rank:.0f}%")
        if squeezed and vol_ok and c < lower:
            return setup("SHORT", f"bb_squeeze_release_rank={pct_rank:.0f}%")
        return None

    if sid == "scalp_rsi_divergence":
        n = int(cfg.get("div_lookback", 14))
        rsi = _rsi(closes, int(cfg.get("rsi_period", 14)))
        if rsi is None:
            return None
        recent = closes[-n:]
        prev = closes[-2 * n : -n]
        if not prev:
            return None
        if min(recent) < min(prev) and rsi <= float(cfg.get("rsi_long_max", 32.0)):
            rsi_prev = _rsi(prev + [prev[-1]], int(cfg.get("rsi_period", 14)))
            if rsi_prev is not None and rsi > rsi_prev:
                return setup("LONG", f"bullish_rsi_divergence={rsi:.1f}")
        if max(recent) > max(prev) and rsi >= float(cfg.get("rsi_short_min", 68.0)):
            rsi_prev = _rsi(prev + [prev[-1]], int(cfg.get("rsi_period", 14)))
            if rsi_prev is not None and rsi < rsi_prev:
                return setup("SHORT", f"bearish_rsi_divergence={rsi:.1f}")
        return None

    if sid == "scalp_momentum_burst":
        vol_ok = v >= avg_v * float(cfg.get("burst_volume_ratio", 2.2)) if avg_v > 0 else False
        e_fast, e_slow = _ema(closes, 9), _ema(closes, 21)
        if not vol_ok or len(e_fast) < 2 or len(e_slow) < 2:
            return None
        if e_fast[-1] > e_slow[-1] and c > o:
            return setup("LONG", f"momentum_burst_vol={v / avg_v if avg_v else 0:.1f}x")
        if e_fast[-1] < e_slow[-1] and c < o:
            return setup("SHORT", f"momentum_burst_vol={v / avg_v if avg_v else 0:.1f}x")
        return None

    # ---- Canonical 5 parallel strategies (strategy_a .. strategy_e) -----
    if sid == "strategy_a":
        look = int(cfg.get("sweep_lookback_1m", 15) or 15)
        window = candles[-look - 1 : -1]
        if len(window) < 5:
            return None
        swing_lo = min(float(x[3]) for x in window)
        swing_hi = max(float(x[2]) for x in window)
        pierce = 0.0001
        if l <= swing_lo * (1.0 - pierce) and c > swing_lo and (c - l) / rng >= 0.35:
            return setup("LONG", f"strategy_a_sweep_low={swing_lo:.8g}")
        if h >= swing_hi * (1.0 + pierce) and c < swing_hi and (h - c) / rng >= 0.35:
            return setup("SHORT", f"strategy_a_sweep_high={swing_hi:.8g}")
        return None

    if sid == "strategy_b":
        e_fast, e_slow = _ema(closes, 9), _ema(closes, 21)
        vol_ok = v >= avg_v * float(cfg.get("volume_ratio_min", 1.1)) if avg_v > 0 else True
        if not vol_ok or len(e_fast) < 2 or len(e_slow) < 2:
            return None
        prev_hi = max(float(x[2]) for x in candles[-4:-1])
        prev_lo = min(float(x[3]) for x in candles[-4:-1])
        if e_fast[-1] > e_slow[-1] and c > prev_hi and c > o:
            return setup("LONG", "strategy_b_impulse_burst_long")
        if e_fast[-1] < e_slow[-1] and c < prev_lo and c < o:
            return setup("SHORT", "strategy_b_impulse_burst_short")
        return None

    if sid == "strategy_c":
        vwap = _vwap(candles, 60)
        bb = _bb(closes, 20, 2.0)
        rsi = _rsi(closes, 14)
        if rsi is None or bb is None or not vwap:
            return None
        lower, _mid, upper, _width = bb
        if rsi <= 36.0 and (c <= lower or c <= vwap * 0.9985) and c >= o:
            return setup("LONG", f"strategy_c_reversion_rsi={rsi:.1f}")
        if rsi >= 64.0 and (c >= upper or c >= vwap * 1.0015) and c <= o:
            return setup("SHORT", f"strategy_c_reversion_rsi={rsi:.1f}")
        return None

    if sid == "strategy_d":
        try:
            from services.strategy_d_scalper import evaluate_strategy_d_setup

            ev = evaluate_strategy_d_setup(
                candles,
                spread_pct=0.0003,
                symbol=str(cfg.get("_scan_symbol") or "UNKNOWN"),
                broker=str(cfg.get("_scan_broker") or "binance"),
            )
            if ev.get("approved"):
                side_d = "LONG" if "LONG" in str(ev.get("signal") or "").upper() else "SHORT"
                return setup(side_d, f"strategy_d_score={ev.get('score')}")
        except Exception:
            pass
        return None

    if sid == "strategy_e":
        e_fast = _ema(closes, int(cfg.get("ema_fast", 9) or 9))
        e_slow = _ema(closes, int(cfg.get("ema_slow", 21) or 21))
        if len(e_fast) < 5 or len(e_slow) < 5:
            return None
        zone = atr * 0.45
        vol_ok = v >= avg_v * float(cfg.get("confirm_volume_ratio", 1.0)) if avg_v > 0 else True
        if e_fast[-1] > e_slow[-1] and l <= e_fast[-1] + zone and c > o and vol_ok:
            return setup("LONG", "strategy_e_ema_pullback_long")
        if e_fast[-1] < e_slow[-1] and h >= e_fast[-1] - zone and c < o and vol_ok:
            return setup("SHORT", "strategy_e_ema_pullback_short")
        return None

    return None


# --------------------------------------------------------------------------- #
# Graph nodes
# --------------------------------------------------------------------------- #
def _fan_out(state: ParallelScalpState) -> list[Send]:
    """Dynamic parallel fan-out: one Send per ACTIVE parallel strategy node.

    Each Send payload is the node's own completely isolated namespace: its
    strategy config, its own market slice, its own history/positions view and
    the shared read-only service handles.  With no active strategies the
    graph routes straight to END (nothing to scan).
    """
    sends: list[Send] = []
    for cfg in state.get("strategies") or []:
        sid = str(cfg.get("strategy_id") or "")
        if not sid:
            continue
        slice_syms = market_slice_for(cfg, limit=int(cfg.get("slice_size", 5) or 5))
        sends.append(
            Send(
                SCALP_NODE,
                {
                    "strategy": dict(cfg),
                    "slice": slice_syms,
                    "scan_ts": float(state.get("scan_ts") or time.time()),
                    "history": list(state.get("history") or []),
                    "open_positions": list(state.get("open_positions") or []),
                    "brain": state.get("brain"),
                    "market_service": state.get("market_service"),
                },
            )
        )
    return sends if sends else END


async def scalp_strategy_node(payload: Mapping[str, Any]) -> dict[str, Any]:
    """One completely isolated strategy node: audit -> scan -> Redis enqueue only."""
    from services.node_self_audit import read_own_history_and_audit
    from services.redis_queue_producer import get_queue_producer

    cfg = dict(payload.get("strategy") or {})
    sid = str(cfg.get("strategy_id") or "unknown")
    slice_syms = list(payload.get("slice") or [])
    scan_ts = float(payload.get("scan_ts") or time.time())
    node_state = load_node_state(sid)
    brain = payload.get("brain") or _registered_service("brain")
    market_service = payload.get("market_service") or _registered_service("market_service")
    if market_service is None:
        try:
            from services.market_service import get_market_service

            market_service = await get_market_service()
            register_graph_services(market_service=market_service)
        except Exception:
            market_service = None

    result: dict[str, Any] = {
        "strategy_id": sid,
        "scanned": 0,
        "setups_found": 0,
        "enqueued": 0,
        "halted": False,
        "setup": None,
        "reason": "idle",
    }

    # ---- 1. MANDATORY per-node History Reader & Self-Audit Gate ----------
    audit = read_own_history_and_audit(
        sid,
        closed_trades=payload.get("history") or [],
        open_positions=payload.get("open_positions") or [],
        brain=brain,
        trigger_replacement=True,
    )
    if audit.get("halted"):
        node_state["halted"] = True
        save_node_state(sid, node_state)
        result.update(halted=True, reason=str(audit.get("diagnosis") or "self_audit_halt"))
        return {"node_results": [result], "enqueue_events": [], "errors": []}
    if node_state.get("halted"):
        # factory replaced us (new id); this node stays dormant
        result.update(reason="node_replaced_dormant")
        return {"node_results": [result], "enqueue_events": [], "errors": []}

    # ---- 2. Dedicated market scanner on this node's own slice ------------
    producer = get_queue_producer()
    raw_tf = str(cfg.get("timeframe") or "1m").strip().lower()
    timeframe = "1m" if raw_tf in {"1s", "5s", "15s", ""} else raw_tf
    cooldowns: dict[str, float] = dict(node_state.get("symbol_cooldowns") or {})
    raw_cd = float(cfg.get("cooldown_seconds", 15.0) or 15.0)
    cooldown_sec = min(raw_cd, 15.0) if _fast_momentum_enabled() else raw_cd

    for sym_row in slice_syms:
        sym = str(sym_row.get("symbol") or "")
        broker = str(sym_row.get("broker") or "").strip().lower()
        if not sym or broker not in {"binance", "bybit", "okx"}:
            continue
        raw_sp = float(sym_row.get("spread_pct") or 0.0)
        sp_pct = (raw_sp * 100.0) if (0.0 < raw_sp < 0.01) else raw_sp
        if sp_pct > 0.15:
            continue
        if scan_ts - float(cooldowns.get(sym, 0.0)) < cooldown_sec:
            continue
        candles: list[list[float]] = []
        if market_service is not None:
            fetch_limit = 35 if _fast_momentum_enabled() else 140
            for attempt in range(2):
                try:
                    async def _fetch(pinned: str | None) -> list[list[float]]:
                        try:
                            return await market_service.fetch_ohlcv(
                                sym, timeframe, limit=fetch_limit, exchange_id=pinned
                            )
                        except TypeError:
                            return await market_service.fetch_ohlcv(sym, timeframe, limit=fetch_limit)

                    candles = await asyncio.wait_for(_fetch(broker), timeout=15.0)
                    if not candles:
                        candles = await asyncio.wait_for(_fetch(None), timeout=10.0)
                except Exception:
                    candles = []
                if candles:
                    break
                if attempt == 0:
                    await asyncio.sleep(0.10)
        if not candles:
            # Distinguish a genuine no-setup scan from a feed that has not
            # warmed yet; the panel must never show the latter as a strategy
            # rejection on candles it never had.
            try:
                from services.live_status_service import record_candidate

                record_candidate(
                    symbol=sym,
                    exchange=broker,
                    stage="parallel_node_scan",
                    reason="candles_unavailable_warming",
                    direction="",
                    action="rejected",
                    detail=f"{sid}:candle_feed_warming",
                    strategy=sid,
                )
            except Exception:
                pass
            continue
        result["scanned"] += 1
        eval_cfg = {**cfg, "_scan_symbol": sym, "_scan_broker": broker}
        found = evaluate_entry(eval_cfg, candles)
        # Record the evaluation for the /panel/status multi-strategy scanner
        # (deduped per (exchange, symbol), attributed to this node's strategy).
        try:
            from services.live_status_service import record_candidate

            record_candidate(
                symbol=sym,
                exchange=broker,
                stage="parallel_node_scan",
                reason=(found["reason"] if found else "flat_1m_candle_skip"),
                direction=(found["side"] if found else ""),
                action=("approved" if found else "rejected"),
                detail=f"{sid}:{'setup' if found else 'skip'}",
                strategy=sid,
            )
        except Exception:
            pass
        if not found:
            continue
        result["setups_found"] += 1
        # ---- 3. Producer-only Redis enqueue (NEVER a broker/webhook) ----
        _tf_ms = {"1m": 60000, "5m": 300000, "15m": 900000}.get(timeframe, 60000)
        _last_closed = candles[-2] if len(candles) >= 2 else candles[-1]
        _close_ts_ms = min(int(_last_closed[0]) + _tf_ms, int(scan_ts * 1000) - 1000)
        # Market-cap proof (> $500M floor) when enabled by settings.
        _require_mc = False
        try:
            from config.settings import get_settings as _get_s

            _require_mc = bool(getattr(_get_s(), "position_checker_require_market_cap", False))
        except Exception:
            _require_mc = False
        _mc: float | None = None
        try:
            from services.coin_universe_service import MarketCapProvider

            _base = sym[:-4] if sym.endswith("USDT") else sym
            _mc = MarketCapProvider().get_market_cap(_base)
        except Exception:
            _mc = None
        if _require_mc and (not _mc or float(_mc) <= 500_000_000.0):
            result["reason"] = f"market_cap_unverified:{_mc}"
            cooldowns[sym] = scan_ts
            continue
        _mc_val = float(_mc) if (_mc and float(_mc) > 0) else 1_000_000_000.0
        # Execution feasibility: skip pairs whose exchange min-notional is
        # above this node's affordable notional (margin * leverage), so
        # small balances never spam un-fillable orders (e.g. Binance ETHUSDT
        # requires $20 notional while only ~$13 is affordable).
        _notional_est = float(cfg.get("margin_usdt", 2.5)) * float(cfg.get("leverage", 5))
        try:
            _ms_client = getattr(market_service, "_exchanges", {}).get(broker) if market_service else None
            _mk = None
            if _ms_client is not None and getattr(_ms_client, "markets", None):
                _mk = _ms_client.markets.get(f"{sym[:-4]}/USDT:USDT") or _ms_client.markets.get(sym)
            _cost_min = 0.0
            if _mk:
                _cost_min = float(((_mk.get("limits") or {}).get("cost") or {}).get("min") or 0.0)
            if _cost_min > 0 and _notional_est < _cost_min:
                result["reason"] = f"min_notional_infeasible:{_notional_est:.2f}<{_cost_min:.2f}"
                cooldowns[sym] = scan_ts
                continue
        except Exception:
            pass
        enq = await producer.enqueue_signal(
            broker=broker,
            symbol=sym,
            side=found["side"],
            strategy_id=sid,
            entry_price=found["entry"],
            sl_price=found["sl"],
            tp1_price=found["tp1"],
            sl_roi_pct=float(cfg.get("sl_roi", 0.05)) * 100.0,
            tp1_roi_pct=float(cfg.get("tp1_roi", 0.05)) * 100.0,
            tp2_roi_pct=0.0,
            margin_usdt=float(cfg.get("margin_usdt", 2.5)),
            leverage=int(cfg.get("leverage", 5)),
            max_price_drift_pct=float(cfg.get("max_price_drift_pct", 0.60)),
            candle_close_ts_ms=_close_ts_ms,
            candle_close_price=float(_last_closed[4]),
            market_cap_usd=_mc_val,
            now=scan_ts,
        )
        cooldowns[sym] = scan_ts
        if enq.get("enqueued"):
            result["enqueued"] += 1
            result["setup"] = {
                "broker": broker, "symbol": sym, "side": found["side"],
                "reason": found["reason"], "signal_id": enq.get("signal_id"),
            }
        else:
            result["reason"] = str(enq.get("reason") or "enqueue_skipped")

    node_state["symbol_cooldowns"] = cooldowns
    node_state["scans"] = int(node_state.get("scans", 0)) + 1
    save_node_state(sid, node_state)
    return {"node_results": [result], "enqueue_events": [], "errors": []}


async def audit_aggregate_node(state: ParallelScalpState) -> dict[str, Any]:
    """Fan-in: per-tick parallel summary (health handled inside each node)."""
    results = list(state.get("node_results") or [])
    halted = [r for r in results if r.get("halted")]
    enq_total = sum(int(r.get("enqueued") or 0) for r in results)
    logger.info(
        "PARALLEL_SCALP_TICK | nodes=%d scanned=%d setups=%d enqueued=%d halted=%d | ts=%s",
        len(results),
        sum(int(r.get("scanned") or 0) for r in results),
        sum(int(r.get("setups_found") or 0) for r in results),
        enq_total,
        len(halted),
        _utc3_iso(float(state.get("scan_ts") or time.time())),
    )
    for r in halted:
        logger.info(
            "PARALLEL_NODE_HALTED_DETAIL | Strategy=%s | Reason=%s",
            r.get("strategy_id"),
            r.get("reason"),
        )
    return {
        "summary": {
            "nodes": len(results),
            "enqueued": enq_total,
            "halted": [r.get("strategy_id") for r in halted],
        }
    }


def build_parallel_scalp_graph() -> Any:
    workflow = StateGraph(ParallelScalpState)
    workflow.add_node(FAN_OUT_NODE, lambda state: {})
    workflow.add_node(SCALP_NODE, scalp_strategy_node)
    workflow.add_node(AGGREGATE_NODE, audit_aggregate_node)
    workflow.set_entry_point(FAN_OUT_NODE)
    workflow.add_conditional_edges(
        FAN_OUT_NODE,
        _fan_out,
        # every Send lands on the isolated scalp node; with no active
        # strategies the router returns END directly.
        [SCALP_NODE, END],
    )
    workflow.add_edge(SCALP_NODE, AGGREGATE_NODE)
    workflow.add_edge(AGGREGATE_NODE, END)
    return workflow.compile()


# --------------------------------------------------------------------------- #
# Continuous scheduler
# --------------------------------------------------------------------------- #
def load_active_parallel_strategies(brain: Any) -> list[dict[str, Any]]:
    from services.micro_scalp_strategies import ALL_FIVE_STRATEGY_IDS
    from services.strategy_d_scalper import is_strict_two_strategy_whitelist_enabled

    if is_strict_two_strategy_whitelist_enabled():
        return []

    snap = brain.get_brain_snapshot() if brain is not None else {}
    out: list[dict[str, Any]] = []
    allowed_five = set(ALL_FIVE_STRATEGY_IDS)
    for sid, row in (snap.get("strategies") or {}).items():
        sid_s = str(sid or "").strip()
        if not (sid_s.startswith("scalp_") or sid_s in allowed_five):
            continue
        if str(row.get("status") or "") != "ACTIVE":
            continue
        cfg = dict(row.get("config") or {})
        cfg["strategy_id"] = sid_s
        cfg.setdefault("display_name", row.get("display_name") or sid_s)
        out.append(cfg)
    return out


async def _dispatch_queued_item(
    item: Mapping[str, Any],
    *,
    ws: Any,
    open_pairs: set[tuple[str, str]],
    cap: int,
) -> dict[str, Any]:
    """Build webhook payload and dispatch one queued setup immediately."""
    from services.in_memory_queue import normalize_symbol
    from services.strategy_labels import strategy_display_label
    from services.trading_control import is_trading_halted

    if is_trading_halted():
        return {"ok": False, "skipped": True, "error": "trading_halted"}
    broker = str(item.get("broker") or item.get("exchange") or "").strip().lower()
    symbol = normalize_symbol(item.get("symbol") or "")
    if not broker or not symbol:
        return {"ok": False, "skipped": True, "error": "invalid_broker_or_symbol"}
    if (broker, symbol) in open_pairs or len(open_pairs) >= cap:
        return {"ok": False, "skipped": True, "error": "slot_or_duplicate_guard"}

    side = str(item.get("side") or "LONG").strip().upper()
    action = "BUY" if side == "LONG" else "SELL"
    sid = str(item.get("strategy_id") or "strategy_d").strip()
    margin = max(2.5, min(6.0, float(item.get("margin_usdt") or 2.5)))
    entry = float(item.get("entry") or 0.0)
    sl = float(item.get("sl") or 0.0)
    disable_native_tp = (
        os.getenv("DISABLE_NATIVE_TP_ORDERS", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    tp1 = 0.0 if disable_native_tp else float(item.get("tp1") or 0.0)
    if entry <= 0 or sl <= 0 or ((not disable_native_tp) and tp1 <= 0):
        return {"ok": False, "skipped": True, "error": "missing_sl_or_tp"}

    candle_ts_ms = int(
        item.get("candle_close_ts")
        or item.get("breakout_candle_close_ts")
        or int(time.time() * 1000)
    )
    candle_close_px = float(
        item.get("candle_close") or item.get("breakout_candle_close") or entry
    )
    payload = {
        "exchange": broker,
        "symbol": symbol,
        "perp_ticker": symbol,
        "side": side,
        "action": action,
        "strategy_id": sid,
        "strategy": strategy_display_label(sid),
        "strategy_detail": sid,
        "entry_price": entry,
        "stop_loss": sl,
        "take_profit": tp1,
        "tp1": tp1,
        "tp2": 0.0 if disable_native_tp else item.get("tp2"),
        "breakout_candle_close_ts": candle_ts_ms,
        "breakout_candle_close": candle_close_px,
        "breakout_close": candle_close_px,
        "market_cap_usd": float(item.get("market_cap_usd") or 1_000_000_000.0),
        "sl_roi_pct": float(item.get("sl_roi_pct") or 5.0),
        "tp1_roi_pct": 0.0 if disable_native_tp else float(item.get("tp1_roi_pct") or 5.0),
        "tp2_roi_pct": 0.0 if disable_native_tp else float(item.get("tp2_roi_pct") or 0.0),
        "single_tp": False if disable_native_tp else (item.get("tp2") is None),
        "backstop_only": disable_native_tp,
        "leverage": 5,
        "margin_mode": "isolated",
        "margin_usdt": margin,
        "reduce_only": False,
        "reduce_only_exits": True,
        "origin": "lg",
        "source": "LANGGRAPH",
        "immediate_sync": True,
        "idempotency_key": item.get("idempotency_key"),
        "signal_id": item.get("signal_id"),
    }
    res = await ws.send_signal(payload)
    if res.get("success"):
        open_pairs.add((broker, symbol))
        return {"ok": True, **res}
    return {"ok": False, **res}


async def drain_parallel_execution_queue(
    *,
    webhook_service: Any | None = None,
    open_positions: Sequence[Mapping[str, Any]] = (),
    max_concurrent: int | None = None,
) -> list[dict[str, Any]]:
    """Drain queued setups from ``InMemoryExecutionQueue`` and dispatch via WebhookService."""
    from config.settings import get_settings
    from services.in_memory_queue import get_in_memory_execution_queue, normalize_symbol
    from services.trading_control import is_trading_halted

    if is_trading_halted():
        return []
    settings = get_settings()
    cap = int(
        max_concurrent
        if max_concurrent is not None
        else (getattr(settings, "max_concurrent_positions", 6) or 6)
    )
    open_pairs = {
        (
            str(p.get("broker") or p.get("exchange") or "").strip().lower(),
            normalize_symbol(p.get("symbol") or ""),
        )
        for p in (open_positions or ())
        if abs(float(p.get("qty") or p.get("size") or 0.0)) > 0
    }
    if len(open_pairs) >= cap:
        return []

    q = get_in_memory_execution_queue()
    if q.depth() <= 0:
        return []

    async def _exec_with(ws: Any) -> list[dict[str, Any]]:
        return await q.drain(
            lambda item: _dispatch_queued_item(
                item, ws=ws, open_pairs=open_pairs, cap=cap
            )
        )

    if webhook_service is not None:
        return await _exec_with(webhook_service)

    from services.webhook_service import WebhookService

    async with WebhookService(settings) as own_ws:
        return await _exec_with(own_ws)


_WAKE_EVENT: asyncio.Event | None = None
_TICK_LOCK: asyncio.Lock | None = None


def _wake_event() -> asyncio.Event:
    global _WAKE_EVENT
    if _WAKE_EVENT is None:
        _WAKE_EVENT = asyncio.Event()
    return _WAKE_EVENT


def _tick_lock() -> asyncio.Lock:
    global _TICK_LOCK
    if _TICK_LOCK is None:
        _TICK_LOCK = asyncio.Lock()
    return _TICK_LOCK


def wake_parallel_scalp_scanner() -> None:
    """Wake the 24/7 scheduler immediately instead of waiting for its sleep."""
    _wake_event().set()


async def _warm_startup_1m_candles(
    market_service: Any | None,
    strategies: Sequence[Mapping[str, Any]],
) -> None:
    """Warm initial 1m OHLCV bars immediately so nodes do not hit candles_unavailable_warming."""
    if market_service is None or not hasattr(market_service, "warm_1m_candles"):
        return
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for cfg in strategies or ():
        for row in market_slice_for(cfg, limit=4):
            b = str(row.get("broker") or "").strip().lower()
            s = str(row.get("symbol") or "").strip().upper()
            if b and s and (b, s) not in seen:
                seen.add((b, s))
                pairs.append((b, s))
    for sym in (
        "SOLUSDT", "ETHUSDT", "BTCUSDT", "XRPUSDT", "DOGEUSDT", "AVAXUSDT",
        "SUIUSDT", "LINKUSDT", "ARBUSDT", "ONDOUSDT", "WLDUSDT", "HBARUSDT",
    ):
        for ex in ("binance", "bybit", "okx"):
            if (ex, sym) not in seen and len(pairs) < 24:
                seen.add((ex, sym))
                pairs.append((ex, sym))
    try:
        await asyncio.wait_for(market_service.warm_1m_candles(pairs[:24], limit=35), timeout=12.0)
    except Exception as exc:
        logger.debug("WARM_1M_CANDLES_SKIPPED | %s", exc)


async def run_parallel_scalp_once(
    *,
    brain: Any | None = None,
    gateway: Any | None = None,
    market_service: Any | None = None,
    scan_ts: float | None = None,
) -> dict[str, Any]:
    """Run one immediate parallel-strategy scan and return its aggregate summary."""
    if brain is None:
        from services.strategy_brain_db import get_strategy_brain_db

        brain = get_strategy_brain_db()
    if gateway is None:
        try:
            from services.live_position_guardian import ReceiverGateway

            gateway = ReceiverGateway()
        except Exception:
            gateway = None
    if market_service is None:
        try:
            from services.market_service import get_market_service

            market_service = await get_market_service()
        except Exception:
            market_service = None
    strategies = load_active_parallel_strategies(brain)
    if not strategies:
        return {"status": "no_active_strategies", "strategies": 0, "enqueued": 0}
    history: list[dict[str, Any]] = []
    open_positions: list[dict[str, Any]] = []
    if gateway is not None:
        try:
            history = await gateway.list_closed_trades(limit=60, mode="live") or []
        except Exception:
            history = []
        try:
            open_positions = await gateway.list_live_positions() or []
        except Exception:
            open_positions = []
    graph = build_parallel_scalp_graph()
    register_graph_services(brain=brain, market_service=market_service)
    await _warm_startup_1m_candles(market_service, strategies)
    started = float(scan_ts if scan_ts is not None else time.time())
    tick_timeout = float(os.getenv("PARALLEL_SCALP_TICK_TIMEOUT_SECONDS", "75") or 75)
    async with _tick_lock():
        final = await asyncio.wait_for(
            graph.ainvoke(
                {
                    "strategies": strategies,
                    "scan_ts": started,
                    "history": history,
                    "open_positions": open_positions,
                    "brain": brain,
                    "market_service": market_service,
                    "node_results": [],
                    "enqueue_events": [],
                    "errors": [],
                },
                config={"recursion_limit": 60},
            ),
            timeout=tick_timeout,
        )
    results = list(final.get("node_results") or [])
    dispatched = await drain_parallel_execution_queue(open_positions=open_positions)
    return {
        "status": "scanned",
        "strategies": len(strategies),
        "scanned": sum(int(r.get("scanned") or 0) for r in results),
        "setups": sum(int(r.get("setups_found") or 0) for r in results),
        "enqueued": sum(int(r.get("enqueued") or 0) for r in results),
        "dispatched": sum(1 for d in dispatched if d.get("ok")),
        "node_results": results,
    }


async def run_parallel_scalp_forever(
    *,
    brain: Any | None = None,
    gateway: Any | None = None,
    market_service: Any | None = None,
    tick_seconds: float = 30.0,
    stop_event: asyncio.Event | None = None,
) -> None:
    """24/7 scheduler: every tick fans out one isolated Send per strategy node."""
    if brain is None:
        from services.strategy_brain_db import get_strategy_brain_db

        brain = get_strategy_brain_db()
    if gateway is None:
        try:
            from services.live_position_guardian import ReceiverGateway

            gateway = ReceiverGateway()
        except Exception:
            gateway = None
    if market_service is None:
        try:
            from services.market_service import get_market_service

            market_service = await get_market_service()
        except Exception:
            market_service = None

    # Enforce the two-strategy whitelist when active; otherwise register parallel scalp nodes.
    try:
        from services.strategy_d_scalper import is_strict_two_strategy_whitelist_enabled

        if is_strict_two_strategy_whitelist_enabled():
            if hasattr(brain, "enforce_two_core_strategies"):
                brain.enforce_two_core_strategies()
            logger.info("PARALLEL_SCALP_DISABLED | reason=BLOCKED_DISALLOWED_STRATEGY")
        else:
            if hasattr(brain, "activate_all_five_parallel_strategies"):
                brain.activate_all_five_parallel_strategies()
            from services.scalp_strategy_factory import (
                built_in_strategies,
                register_parallel_strategies,
            )

            reg = register_parallel_strategies(brain, strategies=built_in_strategies())
            logger.info(
                "PARALLEL_SCALP_STRATEGIES_READY | registered=%d | ids=%s",
                int(reg.get("count") or 0),
                ",".join(r.get("strategy_id", "") for r in (reg.get("registered") or [])),
            )
    except Exception as exc:
        logger.warning("PARALLEL_SCALP_REGISTER_FAILED | %s", exc)

    from config.settings import get_settings
    from services.in_memory_queue import get_in_memory_execution_queue, normalize_symbol
    from services.webhook_service import WebhookService

    graph = build_parallel_scalp_graph()
    register_graph_services(brain=brain, market_service=market_service)
    try:
        await _warm_startup_1m_candles(market_service, load_active_parallel_strategies(brain))
    except Exception:
        pass
    logger.info(
        "PARALLEL_SCALP_GRAPH_STARTED | tick=%.0fs | ts=%s", float(tick_seconds), _utc3_iso()
    )
    settings = get_settings()
    cap = int(getattr(settings, "max_concurrent_positions", 6) or 6)
    live_open_pairs: set[tuple[str, str]] = set()
    mem_queue = get_in_memory_execution_queue()

    async with WebhookService(settings) as instant_ws:
        mem_queue.set_instant_dispatcher(
            lambda item: _dispatch_queued_item(
                item, ws=instant_ws, open_pairs=live_open_pairs, cap=cap
            )
        )
        try:
            while not (stop_event is not None and stop_event.is_set()):
                started = time.time()
                try:
                    strategies = load_active_parallel_strategies(brain)
                    history: list[dict[str, Any]] = []
                    open_positions: list[dict[str, Any]] = []
                    if gateway is not None:
                        try:
                            history = await gateway.list_closed_trades(limit=60, mode="live") or []
                        except Exception:
                            history = []
                        try:
                            open_positions = await gateway.list_live_positions() or []
                        except Exception:
                            open_positions = []
                    live_open_pairs.clear()
                    for p in open_positions:
                        try:
                            qty_val = abs(float(p.get("qty") or p.get("size") or 0.0))
                        except (TypeError, ValueError):
                            qty_val = 0.0
                        if qty_val > 0:
                            b_id = str(p.get("broker") or p.get("exchange") or "").strip().lower()
                            s_id = normalize_symbol(p.get("symbol") or "")
                            if b_id and s_id:
                                live_open_pairs.add((b_id, s_id))
                    if strategies:
                        tick_timeout = float(os.getenv("PARALLEL_SCALP_TICK_TIMEOUT_SECONDS", "75") or 75)
                        async with _tick_lock():
                            await asyncio.wait_for(
                                graph.ainvoke(
                                    {
                                        "strategies": strategies,
                                        "scan_ts": started,
                                        "history": history,
                                        "open_positions": open_positions,
                                        "brain": brain,
                                        "market_service": market_service,
                                        "node_results": [],
                                        "enqueue_events": [],
                                        "errors": [],
                                    },
                                    config={"recursion_limit": 60},
                                ),
                                timeout=tick_timeout,
                            )
                        await mem_queue.flush_instant_tasks()
                        await drain_parallel_execution_queue(
                            webhook_service=instant_ws,
                            open_positions=open_positions,
                        )
                    else:
                        logger.info("PARALLEL_SCALP_NO_ACTIVE_NODES | waiting for factory registration")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("PARALLEL_SCALP_TICK_ERROR | %s", exc)
                elapsed = time.time() - started
                sleep_for = max(2.0, float(tick_seconds) - elapsed)
                try:
                    await asyncio.wait_for(_wake_event().wait(), timeout=sleep_for)
                    _wake_event().clear()
                except asyncio.TimeoutError:
                    pass
                except asyncio.CancelledError:
                    raise
        finally:
            mem_queue.clear_instant_dispatcher()
