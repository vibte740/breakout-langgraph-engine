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
        if not UNIVERSE_DB.exists():
            return []
        conn = sqlite3.connect(f"file:{UNIVERSE_DB}?mode=ro", uri=True, timeout=5.0)
        try:
            rows = conn.execute(
                "SELECT exchange, symbol, atr_1m_pct, spread_pct, "
                "volume_24h_usd, scalp_score FROM scalp_universe_tickers "
                "ORDER BY scalp_score DESC, volume_24h_usd DESC"
            ).fetchall()
        finally:
            conn.close()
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
def evaluate_entry(
    cfg: Mapping[str, Any], candles: Sequence[Sequence[float]]
) -> dict[str, Any] | None:
    """Return a setup dict for this node's own strategy, or ``None``."""
    if len(candles) < 25:
        return None
    sid = str(cfg.get("strategy_id") or "")
    closes = _closes(candles)
    last = candles[-1]
    o, h, l, c, v = float(last[1]), float(last[2]), float(last[3]), float(last[4]), float(last[5] or 0.0)
    rng = max(h - l, 1e-12)
    prior_v = float(candles[-2][5] or 0.0)
    avg_v = sum(float(x[5] or 0.0) for x in candles[-21:-1]) / 20.0
    atr = _atr(candles, 14) or (c * 0.002)
    atr_pct = atr / c * 100.0

    def setup(side: str, reason: str) -> dict[str, Any]:
        d = 1.0 if side == "LONG" else -1.0
        sl_roi = float(cfg.get("sl_roi", 0.05))
        tp1_roi = float(cfg.get("tp1_roi", 0.05))
        lev = float(cfg.get("leverage", 5))
        sl = c * (1.0 - d * sl_roi / lev)
        tp1 = c * (1.0 + d * tp1_roi / lev)
        return {
            "side": side,
            "entry": c,
            "sl": sl,
            "tp1": tp1,
            "atr_pct": round(atr_pct, 4),
            "reason": reason,
        }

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
        slice_syms = market_slice_for(cfg, limit=int(cfg.get("slice_size", 10)))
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
    timeframe = str(cfg.get("timeframe") or "1m")
    cooldowns: dict[str, float] = dict(node_state.get("symbol_cooldowns") or {})
    cooldown_sec = float(cfg.get("cooldown_seconds", 900.0) or 900.0)

    for sym_row in slice_syms:
        sym = str(sym_row.get("symbol") or "")
        broker = str(sym_row.get("broker") or "").strip().lower()
        if not sym or broker not in {"binance", "bybit", "okx"}:
            continue
        if scan_ts - float(cooldowns.get(sym, 0.0)) < cooldown_sec:
            continue
        candles: list[list[float]] = []
        if market_service is not None:
            for attempt in range(2):
                try:
                    async def _fetch() -> list[list[float]]:
                        try:
                            return await market_service.fetch_ohlcv(
                                sym, timeframe, limit=140, exchange_id=broker
                            )
                        except TypeError:
                            # Backwards-compatible with lightweight test doubles.
                            return await market_service.fetch_ohlcv(sym, timeframe, limit=140)

                    candles = await asyncio.wait_for(_fetch(), timeout=8.0)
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
        found = evaluate_entry(cfg, candles)
        # Record the evaluation for the /panel/status multi-strategy scanner
        # (deduped per (exchange, symbol), attributed to this node's strategy).
        try:
            from services.live_status_service import record_candidate

            record_candidate(
                symbol=sym,
                exchange=broker,
                stage="parallel_node_scan",
                reason=(found["reason"] if found else "no_qualifying_setup_on_live_candles"),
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
        # Market-cap proof (> $500M floor) required by the receiver's
        # engine-entry gate; resolve from the shared CoinGecko cache.
        _mc: float | None = None
        try:
            from services.coin_universe_service import MarketCapProvider

            _base = sym[:-4] if sym.endswith("USDT") else sym
            _mc = MarketCapProvider().get_market_cap(_base)
        except Exception:
            _mc = None
        if not _mc or float(_mc) <= 500_000_000.0:
            result["reason"] = f"market_cap_unverified:{_mc}"
            cooldowns[sym] = scan_ts
            continue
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
            market_cap_usd=float(_mc),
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
    snap = brain.get_brain_snapshot() if brain is not None else {}
    out: list[dict[str, Any]] = []
    for sid, row in (snap.get("strategies") or {}).items():
        if not str(sid).startswith("scalp_"):
            continue
        if str(row.get("status") or "") != "ACTIVE":
            continue
        cfg = dict(row.get("config") or {})
        cfg["strategy_id"] = sid
        cfg.setdefault("display_name", row.get("display_name") or sid)
        out.append(cfg)
    return out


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
    return {
        "status": "scanned",
        "strategies": len(strategies),
        "scanned": sum(int(r.get("scanned") or 0) for r in results),
        "setups": sum(int(r.get("setups_found") or 0) for r in results),
        "enqueued": sum(int(r.get("enqueued") or 0) for r in results),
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

    # Ensure the six built-in parallel scalp strategies are registered and
    # ACTIVE, and retire any legacy single-active slots on every boot.
    try:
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

    graph = build_parallel_scalp_graph()
    register_graph_services(brain=brain, market_service=market_service)
    logger.info(
        "PARALLEL_SCALP_GRAPH_STARTED | tick=%.0fs | ts=%s", float(tick_seconds), _utc3_iso()
    )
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
