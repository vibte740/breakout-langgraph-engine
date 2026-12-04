"""5-Agent LangGraph Trading Intelligence Core StateGraph.

Architecture (Deterministic-First, Supervisor-Led):
  Stage 1 — Fast Deterministic Pre-Filter (Zero LLM):
    ``run_deterministic_prefilter(...)`` validates liquidity, spread, ATR%,
    15m/1h structure, per-symbol post-close cooldown, and Qdrant RAG risk veto
    before any LLM token is spent. DEMO cycles stay strictly zero-token
    (``SKIP_LLM_FOR_DEMO = True``).

  Stage 2 — 5-Agent LangGraph ``StateGraph`` (``AsyncSqliteSaver``):
    1. ``market_agent_node``    (``deepseek-chat``, 150 tok, 12s)
    2. ``strategy_agent_node``  (``deepseek-chat``, 150 tok, 12s)
    3. ``backtest_agent_node``  (``deepseek-chat``, 150 tok, 12s)  [parallel]
    4. ``risk_auditor_node``    (``deepseek-chat``, 150 tok, 12s)  [parallel]
    5. ``trading_intelligence_core_node`` (``deepseek-reasoner`` / DeepSeek Pro,
       200 tok, 20s) — Central Brain & Supreme Execution Authority.

Every node enforces bounded ``asyncio.wait_for`` timeouts and deterministic
structured fallbacks so the graph never stalls on API latency, timeouts, or
daily LLM budget exhaustion.
"""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from datetime import datetime, timezone
import json
import logging
import operator
import os
from pathlib import Path
import sqlite3
import time
from typing import Annotated, Any, Callable, Mapping, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph

from config.settings import HARD_MAX_LEVERAGE, HARD_MAX_SL_ROI, get_settings
from services.llm_service import (
    CORE_DECISION_MAX_TOKENS,
    CORE_DECISION_MODEL,
    CORE_DECISION_TIMEOUT_SECONDS,
    LLMBudgetExceeded,
    SKIP_LLM_FOR_DEMO,
    SUBAGENT_MAX_TOKENS,
    SUBAGENT_MODEL,
    SUBAGENT_TIMEOUT_SECONDS,
    build_core_decision_model,
    build_subagent_model,
    clamp_confidence,
    extract_json_object,
    extract_response_text,
    format_llm_error,
)

logger = logging.getLogger(__name__)

VALID_REGIMES = frozenset({"TREND_UP", "TREND_DOWN", "RANGE_CHOP"})
VALID_STRATEGY_MODES = frozenset({"TREND_FOLLOW", "PULLBACK_BOUNCE", "RANGE_SCALP"})
VALID_FINAL_DECISIONS = frozenset({"EXECUTE_LONG", "EXECUTE_SHORT", "SKIP"})

CORE_MANDATE = (
    "From this point forward, THIS Trading Intelligence Core is the central "
    "brain deciding how, when, and which positions to open."
)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def _norm_symbol(symbol: Any) -> str:
    return (
        str(symbol or "")
        .strip()
        .upper()
        .replace("/USDT:USDT", "USDT")
        .replace("/", "")
    )


def _norm_side(side: Any) -> str:
    raw = str(side or "").strip().upper()
    if raw in {"LONG", "BUY", "EXECUTE_LONG"}:
        return "LONG"
    if raw in {"SHORT", "SELL", "EXECUTE_SHORT"}:
        return "SHORT"
    return "SKIP"


def _load_brain_policy_safe(override: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(override, Mapping) and override:
        return dict(override)
    try:
        from services.strategy_brain import load_brain_policy

        return dict(load_brain_policy() or {})
    except Exception:
        return {
            "enabled": True,
            "allowed_sides": ["LONG", "SHORT"],
            "strategy_modes": {
                "trend_follow": True,
                "pullback_bounce": True,
                "range_scalp": True,
            },
            "guardrails": {"post_sl_cooldown_minutes": 15},
            "sizing": {
                "leverage": 5,
                "margin_mode": "isolated",
                "min_margin_usdt": 5.0,
                "max_margin_usdt": 6.0,
            },
        }


# ---------------------------------------------------------------------------
# Stage 1: Fast Deterministic Pre-Filter (Zero LLM)
# ---------------------------------------------------------------------------


def build_market_snapshot(
    market_data: Any,
    signal: Any | None = None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact JSON-serializable snapshot from ``MarketData`` + ``BreakoutSignal``."""
    g = lambda obj, attr, default=0.0: getattr(obj, attr, default) if obj is not None else default
    close_5m = _f(g(market_data, "closed_candle_close", 0.0)) or _f(g(market_data, "current_price", 0.0))
    close_15m = _f(g(market_data, "closed_candle_close_15m", 0.0)) or close_5m
    close_1h = _f(g(market_data, "closed_candle_close_1h", 0.0)) or close_15m
    ema20_15m = _f(g(market_data, "ema_20_15m", 0.0)) or _f(g(market_data, "ema_20", 0.0))
    ema50_15m = _f(g(market_data, "ema_50_15m", 0.0)) or _f(g(market_data, "ema_50", 0.0))
    vwap_15m = _f(g(market_data, "vwap_15m", 0.0)) or close_15m
    ema20_1h = _f(g(market_data, "ema_20_1h", 0.0)) or ema20_15m
    ema50_1h = _f(g(market_data, "ema_50_1h", 0.0)) or ema50_15m
    vwap_1h = _f(g(market_data, "vwap_1h", 0.0)) or close_1h
    atr_pct = _f(g(market_data, "atr_pct_15m", 0.0)) or _f(g(market_data, "atr_pct", 0.0))
    adx_15m = _f(g(market_data, "adx_15m", 0.0)) or _f(g(market_data, "adx", 0.0))
    rsi_15m = _f(g(market_data, "rsi_15m", 50.0)) or _f(g(market_data, "rsi", 50.0))
    spread_pct = _f(g(signal, "spread_pct", 0.0))
    market_cap_usd = _f(g(signal, "market_cap_usd", 0.0))
    vol_ratio = _f(g(signal, "volume_ratio", 0.0)) or _f(g(market_data, "volume_ratio_15m", 1.0))

    # Derive simple Supertrend direction proxy when not supplied explicitly.
    st_dir = "bullish" if close_15m >= ema20_15m >= ema50_15m else (
        "bearish" if close_15m <= ema20_15m <= ema50_15m else "neutral"
    )

    snap: dict[str, Any] = {
        "price": _f(g(market_data, "current_price", close_5m)),
        "close_5m": close_5m,
        "close_15m": close_15m,
        "close_1h": close_1h,
        "close_1d": close_1h,
        "ema20_15m": ema20_15m,
        "ema50_15m": ema50_15m,
        "vwap_15m": vwap_15m,
        "ema20_1h": ema20_1h,
        "ema50_1h": ema50_1h,
        "vwap_1h": vwap_1h,
        "supertrend_15m": st_dir,
        "bias_5m": str(g(market_data, "bias_5m_trend", "neutral") or "neutral"),
        "bias_15m": str(g(market_data, "bias_15m_trend", "neutral") or "neutral"),
        "bias_1h": str(g(market_data, "bias_1h_trend", "neutral") or "neutral"),
        "bos_15m": str(g(market_data, "bias_15m_bos", "none") or "none"),
        "choch_15m": str(g(market_data, "bias_15m_choch", "none") or "none"),
        "swing_high_15m": _f(g(market_data, "bias_15m_swing_high", 0.0)),
        "swing_low_15m": _f(g(market_data, "bias_15m_swing_low", 0.0)),
        "adx_15m": adx_15m,
        "rsi_15m": rsi_15m,
        "atr_pct": atr_pct,
        "change_1h_pct": _f(g(market_data, "change_1h_pct", 0.0)),
        "change_4h_pct": _f(g(market_data, "change_4h_pct", 0.0)),
        "volume_ratio": vol_ratio,
        "volume_24h_usd": _f(g(market_data, "volume_24h_usd", 0.0)),
        "market_cap_usd": market_cap_usd,
        "spread_pct": spread_pct,
        "setup_type": str(g(signal, "setup_type", "breakout") or "breakout"),
        "risk_reward": _f(g(signal, "risk_reward", 1.2), 1.2),
    }
    if extra:
        snap.update(dict(extra))
    return snap


def run_deterministic_prefilter(
    *,
    symbol: str,
    side: str,
    market_snapshot: Mapping[str, Any],
    symbol_cooldown_remaining_s: float = 0.0,
    rag_summary: Mapping[str, Any] | None = None,
    settings: Any | None = None,
) -> dict[str, Any]:
    """Stage 1 zero-LLM deterministic pre-filter.

    Blocks clearly illiquid, wide-spread, dead-volatility, cooled-down, or
    hard-RAG-vetoed candidates before spending any LLM tokens, while never
    over-blocking valid liquid setups.
    """
    from config.blacklist import (
        BLOCKED_BLACKLIST_REASON,
        BLOCKED_MARKET_CAP_REASON,
        MIN_MARKET_CAP_USD,
        enforce_min_market_cap_floor,
        is_blacklisted,
        is_market_cap_eligible,
        log_blacklist_block,
    )

    cfg = settings or get_settings()
    reasons: list[str] = []
    warnings: list[str] = []

    sym = _norm_symbol(symbol)
    if is_blacklisted(symbol) or is_blacklisted(sym):
        log_blacklist_block(
            symbol or sym,
            broker=str(market_snapshot.get("broker") or "ALL"),
            side=_norm_side(side),
            source="intelligence_core.run_deterministic_prefilter",
            log=logger,
        )
        return {
            "passed": False,
            "symbol": sym,
            "side": _norm_side(side),
            "reasons": [BLOCKED_BLACKLIST_REASON],
            "warnings": [],
            "stage": "deterministic_prefilter",
        }

    blocked_raw = str(getattr(cfg, "blocked_symbols", "") or "")
    blocked_set = {x.strip().upper() for x in blocked_raw.split(",") if x.strip()}
    if sym and sym in blocked_set:
        reasons.append(BLOCKED_BLACKLIST_REASON)

    if float(symbol_cooldown_remaining_s or 0.0) > 0:
        reasons.append(f"post_close_cooldown:{int(symbol_cooldown_remaining_s)}s")

    spread = _f(market_snapshot.get("spread_pct"), 0.0)
    max_spread = _f(getattr(cfg, "max_spread_pct", 0.0004), 0.0004)
    # Allow small tolerance (2x configured max_spread) before hard rejecting in prefilter.
    if spread > 0 and max_spread > 0 and spread > max(max_spread * 2.5, 0.0015):
        reasons.append(f"wide_spread:{spread:.5f}")

    mcap_raw = market_snapshot.get("market_cap_usd")
    min_mcap = enforce_min_market_cap_floor(
        _f(getattr(cfg, "min_market_cap_usd", MIN_MARKET_CAP_USD), MIN_MARKET_CAP_USD)
    )
    if mcap_raw is not None:
        cap_ok, cap_reason = is_market_cap_eligible(mcap_raw, min_market_cap_usd=min_mcap)
        if not cap_ok:
            reasons.append(cap_reason)

    vol24 = _f(market_snapshot.get("volume_24h_usd"), 0.0)
    min_vol24 = _f(getattr(cfg, "min_24h_volume_usd", 50_000_000.0), 50_000_000.0)
    if vol24 > 0 and min_vol24 > 0 and vol24 < min_vol24:
        reasons.append(f"low_24h_volume:{vol24:.0f}")

    atr_pct = _f(market_snapshot.get("atr_pct"), 0.0)
    if atr_pct > 0 and atr_pct < 0.05:
        warnings.append(f"low_atr_pct:{atr_pct:.3f}")
    elif atr_pct > 6.0:
        reasons.append(f"extreme_atr_pct:{atr_pct:.2f}")

    if isinstance(rag_summary, Mapping) and rag_summary.get("rag_risk_veto"):
        veto_txt = "; ".join(str(x) for x in (rag_summary.get("veto_reasons") or []))
        reasons.append(f"rag_risk_veto:{veto_txt or 'historical_loss_cluster'}")

    return {
        "passed": len(reasons) == 0,
        "symbol": sym,
        "side": _norm_side(side),
        "reasons": reasons,
        "warnings": warnings,
        "stage": "deterministic_prefilter",
    }


# ---------------------------------------------------------------------------
# Stage 2: 5-Agent LangGraph StateGraph Schema
# ---------------------------------------------------------------------------


class IntelligenceCoreState(TypedDict, total=False):
    """Typed state shared across the 5-agent Trading Intelligence StateGraph."""

    # Request inputs
    symbol: str
    broker: str
    mode: str  # LIVE | DEMO
    candidate_side: str  # LONG | SHORT
    entry_price: float
    market_snapshot: dict[str, Any]
    brain_policy: dict[str, Any]
    open_positions: list[dict[str, Any]]
    available_margin_usdt: float
    symbol_cooldown_remaining_s: float
    proposed_sl_roi: float
    proposed_tp1_roi: float
    rag_override: dict[str, Any]
    recent_trades: list[dict[str, Any]]

    # Specialist Sub-Agent Outputs (deepseek-chat)
    market_report: dict[str, Any]
    strategy_report: dict[str, Any]
    backtest_report: dict[str, Any]
    risk_report: dict[str, Any]

    # Central Decision Core Output (deepseek-reasoner / DeepSeek Pro)
    core_decision: dict[str, Any]

    # Parallel-safe execution trace & operator summaries
    agent_trace: Annotated[list[dict[str, Any]], operator.add]
    summary_log: str


# ---------------------------------------------------------------------------
# Deterministic Fallback Helpers (Never Stall)
# ---------------------------------------------------------------------------


def _deterministic_market_report(state: IntelligenceCoreState) -> dict[str, Any]:
    snap = state.get("market_snapshot") or {}
    close_15m = _f(snap.get("close_15m") or snap.get("price"), 0.0)
    ema20 = _f(snap.get("ema20_15m"), close_15m)
    ema50 = _f(snap.get("ema50_15m"), close_15m)
    vwap = _f(snap.get("vwap_15m"), close_15m)
    adx = _f(snap.get("adx_15m"), 20.0)
    bias_15m = str(snap.get("bias_15m") or "neutral").lower()
    bias_1h = str(snap.get("bias_1h") or "neutral").lower()
    bos = str(snap.get("bos_15m") or "none").lower()
    spread = _f(snap.get("spread_pct"), 0.0002)
    vol24 = _f(snap.get("volume_24h_usd"), 100_000_000.0)
    swing_hi = _f(snap.get("swing_high_15m"), 0.0)
    swing_lo = _f(snap.get("swing_low_15m"), 0.0)

    if adx < 18.0 and bos == "none":
        regime = "RANGE_CHOP"
    elif (close_15m >= ema20 >= ema50 and close_15m >= vwap) or (
        bias_15m == "bullish" and bias_1h != "bearish"
    ):
        regime = "TREND_UP"
    elif (close_15m <= ema20 <= ema50 and close_15m <= vwap) or (
        bias_15m == "bearish" and bias_1h != "bullish"
    ):
        regime = "TREND_DOWN"
    else:
        regime = "RANGE_CHOP"

    if regime == "TREND_UP":
        directional_bias = "LONG"
    elif regime == "TREND_DOWN":
        directional_bias = "SHORT"
    else:
        directional_bias = _norm_side(state.get("candidate_side"))
        if directional_bias == "SKIP":
            directional_bias = "NEUTRAL"

    room_pct = 1.5
    if close_15m > 0:
        if directional_bias == "LONG" and swing_hi > close_15m:
            room_pct = ((swing_hi - close_15m) / close_15m) * 100.0
        elif directional_bias == "SHORT" and 0 < swing_lo < close_15m:
            room_pct = ((close_15m - swing_lo) / close_15m) * 100.0

    liq = "HIGH" if (spread <= 0.0004 and (vol24 == 0 or vol24 >= 50_000_000)) else (
        "MEDIUM" if spread <= 0.001 else "LOW"
    )
    return {
        "regime": regime,
        "sr_room_to_tp1": f"{room_pct:.2f}%",
        "liquidity_quality": liq,
        "directional_bias": directional_bias,
        "summary": (
            f"{regime} | bias={directional_bias} | ADX={adx:.1f} | "
            f"BOS={bos} | liq={liq} | room={room_pct:.2f}%"
        ),
        "model": SUBAGENT_MODEL,
        "fallback": True,
    }


def _deterministic_strategy_report(state: IntelligenceCoreState) -> dict[str, Any]:
    market = state.get("market_report") or _deterministic_market_report(state)
    policy = _load_brain_policy_safe(state.get("brain_policy"))
    snap = state.get("market_snapshot") or {}
    regime = str(market.get("regime") or "RANGE_CHOP").upper()
    candidate_side = _norm_side(state.get("candidate_side"))
    bias = str(market.get("directional_bias") or candidate_side).upper()
    allowed_sides = {str(s).upper() for s in (policy.get("allowed_sides") or ["LONG", "SHORT"])}
    modes_cfg = policy.get("strategy_modes") or {}
    setup_hint = str(snap.get("setup_type") or "").lower()

    if regime in {"TREND_UP", "TREND_DOWN"}:
        if "pullback" in setup_hint and modes_cfg.get("pullback_bounce", True):
            strategy_mode = "PULLBACK_BOUNCE"
            trigger = "pullback"
        elif modes_cfg.get("trend_follow", True):
            strategy_mode = "TREND_FOLLOW"
            trigger = "breakout"
        else:
            strategy_mode = "PULLBACK_BOUNCE"
            trigger = "pullback"
    else:
        strategy_mode = "RANGE_SCALP" if modes_cfg.get("range_scalp", True) else "PULLBACK_BOUNCE"
        trigger = "range_mean_reversion" if strategy_mode == "RANGE_SCALP" else "pullback"

    rec_side = candidate_side if candidate_side in {"LONG", "SHORT"} else (
        bias if bias in {"LONG", "SHORT"} else "SKIP"
    )
    if rec_side not in allowed_sides:
        rec_side = "SKIP"

    sl_roi = min(HARD_MAX_SL_ROI, max(0.03, _f(state.get("proposed_sl_roi"), 0.085)))
    tp1_roi = max(0.06, _f(state.get("proposed_tp1_roi"), 0.12))

    return {
        "recommended_setup": rec_side,
        "strategy_mode": strategy_mode,
        "entry_trigger_type": trigger,
        "proposed_sl_roi": round(sl_roi, 4),
        "proposed_tp1_roi": round(tp1_roi, 4),
        "rationale": f"{strategy_mode} ({trigger}) aligned with {regime} -> {rec_side}",
        "model": SUBAGENT_MODEL,
        "fallback": True,
    }


def _query_recent_trade_db_outcomes(symbol: str, side: str, limit: int = 10) -> list[dict[str, Any]]:
    """Read recent closed trades for (symbol, side) from trade.db / trading.db if available."""
    settings = get_settings()
    candidates = [
        Path(str(getattr(settings, "trade_db_path", "") or "")),
        Path("data/trading.db"),
        Path("data/trade.db"),
        Path("/data/trade.db"),
    ]
    sym = _norm_symbol(symbol)
    for path in candidates:
        if not str(path) or not path.exists():
            continue
        try:
            conn = sqlite3.connect(str(path), timeout=2.0)
            conn.row_factory = sqlite3.Row
            try:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "trades" in tables:
                    rows = conn.execute(
                        "SELECT symbol, side, net_realized_pnl, roi_pct, exit_reason "
                        "FROM trades WHERE UPPER(symbol)=? ORDER BY id DESC LIMIT ?",
                        (sym, limit),
                    ).fetchall()
                    return [dict(r) for r in rows]
            finally:
                conn.close()
        except Exception:
            continue
    return []


def _collect_backtest_evidence(state: IntelligenceCoreState) -> dict[str, Any]:
    symbol = _norm_symbol(state.get("symbol"))
    strategy = state.get("strategy_report") or {}
    market = state.get("market_report") or {}
    snap = state.get("market_snapshot") or {}
    side = _norm_side(strategy.get("recommended_setup") or state.get("candidate_side"))
    strategy_mode = str(strategy.get("strategy_mode") or "TREND_FOLLOW")
    regime = str(market.get("regime") or "RANGE_CHOP")

    rag: dict[str, Any] = dict(state.get("rag_override") or {})
    if not rag and str(os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }:
        try:
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            rag = get_qdrant_rag_memory().retrieve_similar_experiences(
                {
                    "symbol": symbol,
                    "side": side,
                    "strategy": strategy_mode,
                    "market_regime_15m": regime,
                    "change_1h_pct": _f(snap.get("change_1h_pct"), 0.0),
                    "atr_pct": _f(snap.get("atr_pct"), 0.5),
                    "bias_15m": str(snap.get("bias_15m") or "neutral"),
                    "bias_1h": str(snap.get("bias_1h") or "neutral"),
                }
            )
        except Exception as exc:
            logger.debug("Backtest Agent Qdrant retrieval skipped for %s: %s", symbol, exc)
            rag = {}

    recent_trades = list(state.get("recent_trades") or [])
    if not recent_trades:
        recent_trades = _query_recent_trade_db_outcomes(symbol, side, limit=10)

    rag_trades = list(rag.get("trades") or [])
    rag_wins = sum(1 for t in rag_trades if _f(t.get("net_pnl")) > 0)
    rag_losses = sum(1 for t in rag_trades if _f(t.get("net_pnl")) < 0)
    db_wins = sum(
        1
        for t in recent_trades
        if _f(t.get("net_realized_pnl", t.get("net_pnl", 0.0))) > 0
    )
    db_losses = sum(
        1
        for t in recent_trades
        if _f(t.get("net_realized_pnl", t.get("net_pnl", 0.0))) < 0
    )

    total_samples = rag_wins + rag_losses + db_wins + db_losses
    if rag.get("historical_win_rate_similar") is not None and (rag_wins + rag_losses) > 0:
        win_rate = _f(rag.get("historical_win_rate_similar"), 0.5)
    elif total_samples > 0:
        win_rate = (rag_wins + db_wins) / total_samples
    else:
        win_rate = 0.55  # Neutral prior when no historical cluster exists

    expectancy = _f(rag.get("avg_pnl_similar"), 0.0)
    lessons = list(rag.get("relevant_lessons") or []) + list(
        rag.get("matching_failure_warnings") or []
    )
    # Deduplicate preserving order
    dedup_lessons: list[str] = []
    for item in lessons:
        txt = str(item or "").strip()
        if txt and txt not in dedup_lessons:
            dedup_lessons.append(txt)

    return {
        "historical_win_rate": round(max(0.0, min(1.0, win_rate)), 4),
        "expectancy_score": round(expectancy, 4),
        "similar_wins": rag_wins + db_wins,
        "similar_losses": rag_losses + db_losses,
        "rag_risk_veto": bool(rag.get("rag_risk_veto", False)),
        "lesson_warnings": dedup_lessons[:4],
        "summary": (
            f"WR={win_rate:.0%} ({rag_wins + db_wins}W/{rag_losses + db_losses}L) | "
            f"exp={expectancy:+.3f} | rag_veto={bool(rag.get('rag_risk_veto', False))}"
        ),
        "model": SUBAGENT_MODEL,
        "fallback": True,
    }


def _deterministic_risk_report(state: IntelligenceCoreState) -> dict[str, Any]:
    settings = get_settings()
    policy = _load_brain_policy_safe(state.get("brain_policy"))
    sizing = policy.get("sizing") or {}
    guardrails = policy.get("guardrails") or {}
    strategy = state.get("strategy_report") or {}

    symbol = _norm_symbol(state.get("symbol"))
    broker = str(state.get("broker") or "binance").strip().lower()
    open_positions = list(state.get("open_positions") or [])
    available_margin = _f(state.get("available_margin_usdt"), 25.0)
    cooldown_s = _f(state.get("symbol_cooldown_remaining_s"), 0.0)
    sl_roi = _f(
        strategy.get("proposed_sl_roi"),
        _f(state.get("proposed_sl_roi"), getattr(settings, "sl_roi_pct", 0.088)),
    )
    tp1_roi = _f(
        strategy.get("proposed_tp1_roi"),
        _f(state.get("proposed_tp1_roi"), getattr(settings, "tp1_roi_pct", 0.12)),
    )

    is_okx = broker == "okx"
    min_margin = (
        _f(getattr(settings, "okx_min_margin_usdt", 3.5), 3.5)
        if is_okx
        else _f(sizing.get("min_margin_usdt"), getattr(settings, "min_position_margin_usdt", 5.0))
    )
    max_margin = (
        _f(getattr(settings, "okx_max_margin_usdt", 3.8), 3.8)
        if is_okx
        else _f(sizing.get("max_margin_usdt"), getattr(settings, "max_position_margin_usdt", 6.0))
    )
    leverage = min(HARD_MAX_LEVERAGE, max(1, int(sizing.get("leverage") or HARD_MAX_LEVERAGE)))

    veto_reasons: list[str] = []
    constraints: list[str] = [
        f"isolated_{leverage}x",
        f"margin_{min_margin:.1f}-{max_margin:.1f}_usdt",
    ]

    # 1. Per-symbol post-SL cooldown check (10-15m policy window)
    if cooldown_s > 0:
        veto_reasons.append(f"symbol_cooldown_active:{int(cooldown_s)}s")

    # 2. Cross-broker duplicate symbol lock & max concurrent positions
    max_concurrent = int(getattr(settings, "max_concurrent_positions", 10) or 10)
    if len(open_positions) >= max_concurrent:
        veto_reasons.append(f"max_concurrent_positions_reached:{len(open_positions)}/{max_concurrent}")
    for pos in open_positions:
        p_sym = _norm_symbol(pos.get("symbol"))
        p_broker = str(pos.get("broker") or pos.get("exchange") or "").strip().lower()
        if p_sym and p_sym == symbol:
            veto_reasons.append(f"duplicate_open_symbol:{p_sym}@{p_broker or broker}")
            break
    if is_okx:
        okx_open = sum(
            1
            for pos in open_positions
            if str(pos.get("broker") or pos.get("exchange") or "").strip().lower() == "okx"
        )
        okx_cap = int(getattr(settings, "okx_max_open_positions", 1) or 1)
        if okx_open >= okx_cap:
            veto_reasons.append(f"okx_slot_full:{okx_open}/{okx_cap}")

    # 3. Available margin headroom
    if available_margin < min_margin:
        veto_reasons.append(f"insufficient_margin:{available_margin:.2f}<{min_margin:.2f}")

    # 4. SL/TP ROI symmetry & hard ceiling
    if sl_roi > HARD_MAX_SL_ROI + 1e-6:
        veto_reasons.append(f"sl_roi_exceeds_cap:{sl_roi:.4f}>{HARD_MAX_SL_ROI:.4f}")
    if tp1_roi <= 0 or (sl_roi > 0 and (tp1_roi / sl_roi) < 0.80):
        veto_reasons.append(f"poor_sl_tp_symmetry:tp1={tp1_roi:.4f}/sl={sl_roi:.4f}")

    approved_margin = round(
        min(max_margin, max(min_margin, min(available_margin * 0.28, max_margin))),
        2,
    )
    if approved_margin < min_margin:
        approved_margin = round(min_margin, 2)

    clearance = "VETO" if veto_reasons else "PASS"
    cooldown_min = int(guardrails.get("post_sl_cooldown_minutes") or 15)
    constraints.append(f"post_sl_cooldown_{cooldown_min}m")

    return {
        "clearance": clearance,
        "approved_margin_usdt": 0.0 if clearance == "VETO" else approved_margin,
        "leverage": leverage,
        "constraints": constraints,
        "veto_reasons": veto_reasons,
        "hard_veto": bool(veto_reasons),
        "summary": (
            f"{clearance} | margin=${approved_margin:.2f} | {leverage}x isolated"
            + (f" | vetoes={','.join(veto_reasons)}" if veto_reasons else "")
        ),
        "model": SUBAGENT_MODEL,
        "fallback": True,
    }


def _deterministic_core_decision(state: IntelligenceCoreState) -> dict[str, Any]:
    symbol = _norm_symbol(state.get("symbol"))
    market = state.get("market_report") or _deterministic_market_report(state)
    strategy = state.get("strategy_report") or _deterministic_strategy_report(state)
    backtest = state.get("backtest_report") or _collect_backtest_evidence(state)
    risk = state.get("risk_report") or _deterministic_risk_report(state)

    rec_setup = _norm_side(strategy.get("recommended_setup"))
    strategy_mode = str(strategy.get("strategy_mode") or "TREND_FOLLOW").upper()
    if strategy_mode not in VALID_STRATEGY_MODES:
        strategy_mode = "TREND_FOLLOW"

    leverage = min(HARD_MAX_LEVERAGE, max(1, int(risk.get("leverage") or HARD_MAX_LEVERAGE)))
    margin = round(_f(risk.get("approved_margin_usdt"), 5.5), 2)
    sl_roi = round(min(HARD_MAX_SL_ROI, max(0.03, _f(strategy.get("proposed_sl_roi"), 0.085))), 4)
    tp1_roi = round(max(0.06, _f(strategy.get("proposed_tp1_roi"), 0.12)), 4)

    if str(risk.get("clearance") or "").upper() == "VETO":
        return {
            "final_decision": "SKIP",
            "strategy_mode": strategy_mode,
            "symbol": symbol,
            "margin_usdt": 0.0,
            "leverage": leverage,
            "sl_roi": sl_roi,
            "tp1_roi": tp1_roi,
            "confidence": 0.95,
            "core_reasoning": (
                f"Risk Auditor VETO enforced: {', '.join(risk.get('veto_reasons') or ['risk_veto'])}."
            ),
            "model": CORE_DECISION_MODEL,
            "fallback": True,
        }

    if backtest.get("rag_risk_veto"):
        return {
            "final_decision": "SKIP",
            "strategy_mode": strategy_mode,
            "symbol": symbol,
            "margin_usdt": 0.0,
            "leverage": leverage,
            "sl_roi": sl_roi,
            "tp1_roi": tp1_roi,
            "confidence": 0.90,
            "core_reasoning": (
                f"Backtest Agent RAG risk veto active (WR={_f(backtest.get('historical_win_rate')):.0%})."
            ),
            "model": CORE_DECISION_MODEL,
            "fallback": True,
        }

    if rec_setup not in {"LONG", "SHORT"}:
        return {
            "final_decision": "SKIP",
            "strategy_mode": strategy_mode,
            "symbol": symbol,
            "margin_usdt": 0.0,
            "leverage": leverage,
            "sl_roi": sl_roi,
            "tp1_roi": tp1_roi,
            "confidence": 0.70,
            "core_reasoning": f"Strategy Agent returned SKIP in {market.get('regime', 'RANGE_CHOP')}.",
            "model": CORE_DECISION_MODEL,
            "fallback": True,
        }

    final_action = "EXECUTE_LONG" if rec_setup == "LONG" else "EXECUTE_SHORT"
    wr = _f(backtest.get("historical_win_rate"), 0.55)
    conf = clamp_confidence(0.65 + (0.20 if market.get("directional_bias") == rec_setup else 0.0) + (wr - 0.5) * 0.25)
    return {
        "final_decision": final_action,
        "strategy_mode": strategy_mode,
        "symbol": symbol,
        "margin_usdt": margin,
        "leverage": leverage,
        "sl_roi": sl_roi,
        "tp1_roi": tp1_roi,
        "confidence": round(conf, 3),
        "core_reasoning": (
            f"Market Agent={market.get('regime')}, Strategy Agent={strategy_mode} ({rec_setup}), "
            f"Backtest WR={wr:.0%}, Risk Auditor=PASS (${margin:.2f} @ {leverage}x)."
        ),
        "model": CORE_DECISION_MODEL,
        "fallback": True,
    }


# ---------------------------------------------------------------------------
# Bounded Async LLM Invocation Helper
# ---------------------------------------------------------------------------


async def _invoke_json_with_timeout(
    llm: Any,
    prompt: str,
    *,
    timeout_s: float,
    role: str,
) -> dict[str, Any] | None:
    """Call an LLM with a hard ``asyncio.wait_for`` guard and parse JSON."""
    if llm is None:
        return None
    try:
        response = await asyncio.wait_for(llm.ainvoke(prompt), timeout=float(timeout_s))
        text = extract_response_text(response)
        parsed = extract_json_object(text)
        if parsed is None:
            logger.warning("%s returned non-JSON payload; falling back deterministically", role)
        return parsed
    except asyncio.TimeoutError:
        logger.warning("%s timed out after %.1fs; falling back deterministically", role, timeout_s)
        return None
    except LLMBudgetExceeded as exc:
        logger.warning("%s skipped due to daily LLM budget cap: %s", role, exc)
        return None
    except Exception as exc:
        logger.warning("%s failed (%s); falling back deterministically", role, format_llm_error(exc))
        return None


# ---------------------------------------------------------------------------
# 5-Agent LangGraph Nodes & Graph Builder
# ---------------------------------------------------------------------------


def create_intelligence_core_graph(
    *,
    settings: Any | None = None,
    subagent_llm_factory: Callable[[], Any] | None = None,
    core_llm_factory: Callable[[], Any] | None = None,
) -> StateGraph:
    """Build the 5-Agent Trading Intelligence Core ``StateGraph``."""
    cfg = settings or get_settings()

    def _is_zero_token_demo(state: IntelligenceCoreState) -> bool:
        mode = str(state.get("mode") or "LIVE").strip().upper()
        skip_demo = bool(getattr(cfg, "skip_llm_for_demo", SKIP_LLM_FOR_DEMO))
        return mode == "DEMO" and skip_demo

    def _get_subagent_llm() -> Any:
        if subagent_llm_factory is not None:
            return subagent_llm_factory()
        api_key = str(getattr(cfg, "deepseek_api_key", "") or "").strip()
        if not api_key:
            return None
        return build_subagent_model(
            api_key=api_key,
            api_base=getattr(cfg, "deepseek_api_base", None),
            max_tokens=int(getattr(cfg, "subagent_max_tokens", SUBAGENT_MAX_TOKENS) or SUBAGENT_MAX_TOKENS),
            timeout=float(getattr(cfg, "subagent_timeout_seconds", SUBAGENT_TIMEOUT_SECONDS) or SUBAGENT_TIMEOUT_SECONDS),
        )

    core_model_name = str(getattr(cfg, "core_decision_model", CORE_DECISION_MODEL) or CORE_DECISION_MODEL).strip()

    def _get_core_llm() -> Any:
        if core_llm_factory is not None:
            return core_llm_factory()
        api_key = str(getattr(cfg, "deepseek_api_key", "") or "").strip()
        if not api_key:
            return None
        return build_core_decision_model(
            api_key=api_key,
            api_base=getattr(cfg, "deepseek_api_base", None),
            model=core_model_name,
            max_tokens=int(getattr(cfg, "core_decision_max_tokens", CORE_DECISION_MAX_TOKENS) or CORE_DECISION_MAX_TOKENS),
            timeout=float(getattr(cfg, "core_decision_timeout_seconds", CORE_DECISION_TIMEOUT_SECONDS) or CORE_DECISION_TIMEOUT_SECONDS),
        )

    sub_timeout = float(getattr(cfg, "subagent_timeout_seconds", SUBAGENT_TIMEOUT_SECONDS) or SUBAGENT_TIMEOUT_SECONDS)
    core_timeout = float(getattr(cfg, "core_decision_timeout_seconds", CORE_DECISION_TIMEOUT_SECONDS) or CORE_DECISION_TIMEOUT_SECONDS)

    # 1. Market Agent (deepseek-chat)
    async def market_agent_node(state: IntelligenceCoreState) -> dict[str, Any]:
        baseline = _deterministic_market_report(state)
        if _is_zero_token_demo(state):
            return {
                "market_report": baseline,
                "agent_trace": [{"agent": "market_agent", "model": "deterministic_demo", "verdict": baseline["regime"]}],
            }
        snap = state.get("market_snapshot") or {}
        prompt = (
            "You are the Market Agent (Market Structure & Live Data Analyst). "
            f"Analyze {state.get('symbol')} ({state.get('candidate_side')}) using 5m/15m/1h/1d metrics: "
            f"{json.dumps(snap, default=str)[:900]}. "
            "Return compact JSON only: "
            '{"regime":"TREND_UP"|"TREND_DOWN"|"RANGE_CHOP","sr_room_to_tp1":"<pct>",'
            '"liquidity_quality":"HIGH"|"MEDIUM"|"LOW","directional_bias":"LONG"|"SHORT"|"NEUTRAL","summary":"<15 words>"}'
        )
        parsed = await _invoke_json_with_timeout(
            _get_subagent_llm(), prompt, timeout_s=sub_timeout, role="MarketAgent"
        )
        report = dict(baseline)
        if parsed:
            regime = str(parsed.get("regime") or baseline["regime"]).upper()
            if regime in VALID_REGIMES:
                report["regime"] = regime
            bias = str(parsed.get("directional_bias") or baseline["directional_bias"]).upper()
            if bias in {"LONG", "SHORT", "NEUTRAL"}:
                report["directional_bias"] = bias
            report["sr_room_to_tp1"] = str(parsed.get("sr_room_to_tp1") or baseline["sr_room_to_tp1"])
            report["liquidity_quality"] = str(parsed.get("liquidity_quality") or baseline["liquidity_quality"]).upper()
            report["summary"] = str(parsed.get("summary") or baseline["summary"])[:180]
            report["fallback"] = False
        return {
            "market_report": report,
            "agent_trace": [{"agent": "market_agent", "model": SUBAGENT_MODEL, "verdict": report["regime"], "fallback": report["fallback"]}],
        }

    # 2. Strategy Agent (deepseek-chat)
    async def strategy_agent_node(state: IntelligenceCoreState) -> dict[str, Any]:
        baseline = _deterministic_strategy_report(state)
        if _is_zero_token_demo(state):
            return {
                "strategy_report": baseline,
                "agent_trace": [{"agent": "strategy_agent", "model": "deterministic_demo", "verdict": baseline["recommended_setup"]}],
            }
        market = state.get("market_report") or {}
        policy = _load_brain_policy_safe(state.get("brain_policy"))
        prompt = (
            "You are the Strategy Agent (Strategy Design & Setup Selection). "
            "Approve valid setups rather than over-blocking. "
            f"Symbol={state.get('symbol')} Candidate={state.get('candidate_side')} "
            f"MarketReport={json.dumps(market, default=str)[:450]} "
            f"PolicyModes={json.dumps(policy.get('strategy_modes') or {})} "
            f"AllowedSides={json.dumps(policy.get('allowed_sides') or ['LONG', 'SHORT'])}. "
            "Return compact JSON only: "
            '{"recommended_setup":"LONG"|"SHORT"|"SKIP","strategy_mode":"TREND_FOLLOW"|"PULLBACK_BOUNCE"|"RANGE_SCALP",'
            '"entry_trigger_type":"breakout"|"pullback"|"range_mean_reversion",'
            '"proposed_sl_roi":0.085,"proposed_tp1_roi":0.12,"rationale":"<15 words>"}'
        )
        parsed = await _invoke_json_with_timeout(
            _get_subagent_llm(), prompt, timeout_s=sub_timeout, role="StrategyAgent"
        )
        report = dict(baseline)
        if parsed:
            rec = _norm_side(parsed.get("recommended_setup"))
            report["recommended_setup"] = rec
            mode = str(parsed.get("strategy_mode") or baseline["strategy_mode"]).upper()
            if mode in VALID_STRATEGY_MODES:
                report["strategy_mode"] = mode
            report["entry_trigger_type"] = str(parsed.get("entry_trigger_type") or baseline["entry_trigger_type"])
            sl = _f(parsed.get("proposed_sl_roi"), baseline["proposed_sl_roi"])
            tp1 = _f(parsed.get("proposed_tp1_roi"), baseline["proposed_tp1_roi"])
            if 0.01 <= sl <= HARD_MAX_SL_ROI:
                report["proposed_sl_roi"] = round(sl, 4)
            if tp1 >= 0.04:
                report["proposed_tp1_roi"] = round(tp1, 4)
            report["rationale"] = str(parsed.get("rationale") or baseline["rationale"])[:180]
            report["fallback"] = False
        return {
            "strategy_report": report,
            "agent_trace": [{"agent": "strategy_agent", "model": SUBAGENT_MODEL, "verdict": f"{report['strategy_mode']}:{report['recommended_setup']}", "fallback": report["fallback"]}],
        }

    # 3. Backtest / RAG Agent (deepseek-chat)
    async def backtest_agent_node(state: IntelligenceCoreState) -> dict[str, Any]:
        baseline = await asyncio.to_thread(_collect_backtest_evidence, state)
        if _is_zero_token_demo(state):
            return {
                "backtest_report": baseline,
                "agent_trace": [{"agent": "backtest_agent", "model": "deterministic_demo", "verdict": baseline["summary"]}],
            }
        prompt = (
            "You are the Backtest Agent (Historical & Qdrant RAG Outcome Evaluator). "
            f"Symbol={state.get('symbol')} Evidence={json.dumps(baseline, default=str)[:700]}. "
            "Return compact JSON only: "
            '{"historical_win_rate":0.60,"expectancy_score":0.12,"lesson_warnings":["..."],"summary":"<15 words>"}'
        )
        parsed = await _invoke_json_with_timeout(
            _get_subagent_llm(), prompt, timeout_s=sub_timeout, role="BacktestAgent"
        )
        report = dict(baseline)
        if parsed:
            report["historical_win_rate"] = round(
                clamp_confidence(parsed.get("historical_win_rate", baseline["historical_win_rate"])), 4
            )
            report["expectancy_score"] = round(
                _f(parsed.get("expectancy_score"), baseline["expectancy_score"]), 4
            )
            if isinstance(parsed.get("lesson_warnings"), list):
                report["lesson_warnings"] = [str(x)[:140] for x in parsed["lesson_warnings"][:4]]
            report["summary"] = str(parsed.get("summary") or baseline["summary"])[:180]
            report["fallback"] = False
        return {
            "backtest_report": report,
            "agent_trace": [{"agent": "backtest_agent", "model": SUBAGENT_MODEL, "verdict": f"WR={report['historical_win_rate']:.0%}", "fallback": report["fallback"]}],
        }

    # 4. Risk Auditor (deepseek-chat)
    async def risk_auditor_node(state: IntelligenceCoreState) -> dict[str, Any]:
        baseline = _deterministic_risk_report(state)
        if _is_zero_token_demo(state):
            return {
                "risk_report": baseline,
                "agent_trace": [{"agent": "risk_auditor", "model": "deterministic_demo", "verdict": baseline["clearance"]}],
            }
        prompt = (
            "You are the Risk Auditor (Risk, Sizing & Error Control Gatekeeper). "
            f"Symbol={state.get('symbol')} Broker={state.get('broker', 'binance')} "
            f"OpenPositions={len(state.get('open_positions') or [])} "
            f"AvailableMargin={_f(state.get('available_margin_usdt'), 0.0):.2f} "
            f"DeterministicAudit={json.dumps(baseline, default=str)[:600]}. "
            "Never override a hard_veto to PASS. Return compact JSON only: "
            '{"clearance":"PASS"|"VETO","approved_margin_usdt":5.5,"leverage":5,"constraints":["..."],"summary":"<15 words>"}'
        )
        parsed = await _invoke_json_with_timeout(
            _get_subagent_llm(), prompt, timeout_s=sub_timeout, role="RiskAuditor"
        )
        report = dict(baseline)
        if parsed:
            llm_clearance = str(parsed.get("clearance") or baseline["clearance"]).upper()
            # Hard deterministic veto is immutable; LLM may add a veto but cannot lift one.
            if baseline.get("hard_veto"):
                report["clearance"] = "VETO"
            elif llm_clearance in {"PASS", "VETO"}:
                report["clearance"] = llm_clearance
            if report["clearance"] == "VETO":
                report["approved_margin_usdt"] = 0.0
                if not report["veto_reasons"]:
                    report["veto_reasons"] = [str(parsed.get("summary") or "risk_auditor_llm_veto")]
            else:
                # Clamp LLM margin within broker bounds
                broker = str(state.get("broker") or "binance").lower()
                lo = 3.5 if broker == "okx" else 5.0
                hi = 3.8 if broker == "okx" else 6.0
                req_margin = _f(parsed.get("approved_margin_usdt"), baseline["approved_margin_usdt"])
                report["approved_margin_usdt"] = round(min(hi, max(lo, req_margin)), 2)
            report["leverage"] = min(HARD_MAX_LEVERAGE, max(1, int(_f(parsed.get("leverage"), baseline["leverage"]))))
            report["summary"] = str(parsed.get("summary") or baseline["summary"])[:180]
            report["fallback"] = False
        return {
            "risk_report": report,
            "agent_trace": [{"agent": "risk_auditor", "model": SUBAGENT_MODEL, "verdict": report["clearance"], "fallback": report["fallback"]}],
        }

    # 5. Trading Intelligence Core (deepseek-reasoner / DeepSeek Pro)
    async def trading_intelligence_core_node(state: IntelligenceCoreState) -> dict[str, Any]:
        baseline = _deterministic_core_decision(state)
        market = state.get("market_report") or {}
        strategy = state.get("strategy_report") or {}
        backtest = state.get("backtest_report") or {}
        risk = state.get("risk_report") or {}
        policy = _load_brain_policy_safe(state.get("brain_policy"))

        if _is_zero_token_demo(state):
            summary_log = _format_summary_log(state, baseline)
            return {
                "core_decision": baseline,
                "summary_log": summary_log,
                "agent_trace": [{"agent": "trading_intelligence_core", "model": "deterministic_demo", "verdict": baseline["final_decision"]}],
            }

        prompt = (
            f"{CORE_MANDATE}\n"
            "Synthesize all 4 sub-agent reports and emit the final binding execution JSON. "
            "Respect Risk Auditor VETO unconditionally. Approve valid setups without over-blocking.\n"
            f"Symbol={state.get('symbol')} Broker={state.get('broker', 'binance')}\n"
            f"MarketAgent={json.dumps(market, default=str)[:320]}\n"
            f"StrategyAgent={json.dumps(strategy, default=str)[:320]}\n"
            f"BacktestAgent={json.dumps(backtest, default=str)[:320]}\n"
            f"RiskAuditor={json.dumps(risk, default=str)[:320]}\n"
            f"BrainPolicy={json.dumps({'allowed_sides': policy.get('allowed_sides'), 'sizing': policy.get('sizing')})}\n"
            "JSON only: "
            '{"final_decision":"EXECUTE_LONG"|"EXECUTE_SHORT"|"SKIP",'
            '"strategy_mode":"TREND_FOLLOW"|"PULLBACK_BOUNCE"|"RANGE_SCALP",'
            '"symbol":"BTCUSDT","margin_usdt":5.5,"leverage":5,'
            '"sl_roi":0.085,"tp1_roi":0.12,"confidence":0.86,"core_reasoning":"<25 words>"}'
        )
        parsed = await _invoke_json_with_timeout(
            _get_core_llm(), prompt, timeout_s=core_timeout, role="TradingIntelligenceCore"
        )
        decision = dict(baseline)
        if parsed:
            raw_final = str(parsed.get("final_decision") or baseline["final_decision"]).upper()
            if raw_final in VALID_FINAL_DECISIONS:
                decision["final_decision"] = raw_final
            raw_mode = str(parsed.get("strategy_mode") or baseline["strategy_mode"]).upper()
            if raw_mode in VALID_STRATEGY_MODES:
                decision["strategy_mode"] = raw_mode
            decision["symbol"] = _norm_symbol(parsed.get("symbol") or state.get("symbol"))
            decision["leverage"] = min(
                HARD_MAX_LEVERAGE,
                max(1, int(_f(parsed.get("leverage"), baseline["leverage"]))),
            )
            sl = _f(parsed.get("sl_roi"), baseline["sl_roi"])
            tp1 = _f(parsed.get("tp1_roi"), baseline["tp1_roi"])
            decision["sl_roi"] = round(min(HARD_MAX_SL_ROI, max(0.02, sl)), 4)
            decision["tp1_roi"] = round(max(0.05, tp1), 4)
            decision["confidence"] = round(
                clamp_confidence(parsed.get("confidence", baseline["confidence"])), 3
            )
            decision["core_reasoning"] = str(
                parsed.get("core_reasoning") or baseline["core_reasoning"]
            )[:260]
            broker = str(state.get("broker") or "binance").lower()
            lo = 3.5 if broker == "okx" else 5.0
            hi = 3.8 if broker == "okx" else 6.0
            approved = _f(risk.get("approved_margin_usdt"), baseline["margin_usdt"])
            req_margin = _f(parsed.get("margin_usdt"), approved)
            decision["margin_usdt"] = round(min(hi, max(lo, req_margin)), 2)
            decision["fallback"] = False

        # Hard invariant enforcement: Risk Auditor VETO is supreme.
        if str(risk.get("clearance") or "").upper() == "VETO":
            decision["final_decision"] = "SKIP"
            decision["margin_usdt"] = 0.0
            if "veto" not in str(decision.get("core_reasoning") or "").lower():
                decision["core_reasoning"] = (
                    f"Risk Auditor VETO enforced ({', '.join(risk.get('veto_reasons') or ['risk_veto'])}). "
                    + str(decision.get("core_reasoning") or "")
                )[:260]
        elif decision["final_decision"] == "SKIP":
            decision["margin_usdt"] = 0.0

        summary_log = _format_summary_log(state, decision)
        logger.info(summary_log)
        return {
            "core_decision": decision,
            "summary_log": summary_log,
            "agent_trace": [
                {
                    "agent": "trading_intelligence_core",
                    "model": core_model_name,
                    "verdict": decision["final_decision"],
                    "fallback": decision["fallback"],
                }
            ],
        }

    graph = StateGraph(IntelligenceCoreState)
    graph.add_node("market_agent_node", market_agent_node)
    graph.add_node("strategy_agent_node", strategy_agent_node)
    graph.add_node("backtest_agent_node", backtest_agent_node)
    graph.add_node("risk_auditor_node", risk_auditor_node)
    graph.add_node("trading_intelligence_core_node", trading_intelligence_core_node)

    graph.set_entry_point("market_agent_node")
    graph.add_edge("market_agent_node", "strategy_agent_node")
    # Parallel fan-out to Backtest Agent & Risk Auditor, fan-in to Trading Intelligence Core
    graph.add_edge("strategy_agent_node", "backtest_agent_node")
    graph.add_edge("strategy_agent_node", "risk_auditor_node")
    graph.add_edge("backtest_agent_node", "trading_intelligence_core_node")
    graph.add_edge("risk_auditor_node", "trading_intelligence_core_node")
    graph.add_edge("trading_intelligence_core_node", END)
    return graph


def _format_summary_log(state: IntelligenceCoreState, core: Mapping[str, Any]) -> str:
    m = state.get("market_report") or {}
    s = state.get("strategy_report") or {}
    b = state.get("backtest_report") or {}
    r = state.get("risk_report") or {}
    return (
        f"INTELLIGENCE_CORE | {str(state.get('broker') or 'binance').upper()} | "
        f"{_norm_symbol(state.get('symbol'))} | "
        f"Market={m.get('regime', '?')}({m.get('directional_bias', '?')}) | "
        f"Strategy={s.get('strategy_mode', '?')}:{s.get('recommended_setup', '?')} | "
        f"Backtest=WR:{_f(b.get('historical_win_rate')):.0%} | "
        f"Risk={r.get('clearance', '?')}(${_f(r.get('approved_margin_usdt')):.2f}) | "
        f"CORE={core.get('final_decision', 'SKIP')} "
        f"(conf={_f(core.get('confidence')):.2f}, margin=${_f(core.get('margin_usdt')):.2f}, "
        f"lev={core.get('leverage', 5)}x, SL={_f(core.get('sl_roi'))*100:.1f}%, TP1={_f(core.get('tp1_roi'))*100:.1f}%)"
    )


async def compile_intelligence_core_graph(
    *,
    checkpoint_db: str | None = None,
    exit_stack: AsyncExitStack | None = None,
    use_memory: bool = False,
    settings: Any | None = None,
    subagent_llm_factory: Callable[[], Any] | None = None,
    core_llm_factory: Callable[[], Any] | None = None,
):
    """Compile the 5-agent StateGraph with ``AsyncSqliteSaver`` (or ``MemorySaver``)."""
    cfg = settings or get_settings()
    graph = create_intelligence_core_graph(
        settings=cfg,
        subagent_llm_factory=subagent_llm_factory,
        core_llm_factory=core_llm_factory,
    )
    if use_memory:
        return graph.compile(checkpointer=MemorySaver())

    db_path = checkpoint_db or getattr(
        cfg, "intelligence_core_checkpoint_db", "data/intelligence_core_checkpoints.sqlite"
    )
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    stack = exit_stack if exit_stack is not None else AsyncExitStack()
    checkpointer = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(db_path))
    return graph.compile(checkpointer=checkpointer)


class IntelligenceCoreRunner:
    """Persistent lifecycle wrapper around the compiled 5-agent StateGraph."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        checkpoint_db: str | None = None,
        use_memory: bool = False,
        subagent_llm_factory: Callable[[], Any] | None = None,
        core_llm_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.checkpoint_db = checkpoint_db
        self.use_memory = use_memory
        self._subagent_llm_factory = subagent_llm_factory
        self._core_llm_factory = core_llm_factory
        self._exit_stack: AsyncExitStack | None = None
        self._app: Any | None = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> Any:
        async with self._lock:
            if self._app is not None:
                return self._app
            if not self.use_memory:
                self._exit_stack = AsyncExitStack()
            self._app = await compile_intelligence_core_graph(
                checkpoint_db=self.checkpoint_db,
                exit_stack=self._exit_stack,
                use_memory=self.use_memory,
                settings=self.settings,
                subagent_llm_factory=self._subagent_llm_factory,
                core_llm_factory=self._core_llm_factory,
            )
            return self._app

    async def ainvoke(
        self,
        state: IntelligenceCoreState,
        *,
        thread_id: str | None = None,
    ) -> IntelligenceCoreState:
        from config.blacklist import (
            BLOCKED_BLACKLIST_REASON,
            is_blacklisted,
            log_blacklist_block,
        )

        raw_sym = str(state.get("symbol") or "")
        sym = _norm_symbol(raw_sym)
        broker = str(state.get("broker") or "binance").lower()
        if is_blacklisted(raw_sym) or is_blacklisted(sym):
            log_blacklist_block(
                raw_sym or sym,
                broker=broker,
                side=_norm_side(state.get("candidate_side")),
                source="IntelligenceCoreRunner.ainvoke",
                log=logger,
            )
            return {
                **state,
                "core_decision": {
                    "final_decision": "SKIP",
                    "confidence": 1.0,
                    "core_reasoning": BLOCKED_BLACKLIST_REASON,
                    "reason": BLOCKED_BLACKLIST_REASON,
                },
            }

        app = await self.initialize()
        tid = thread_id or f"intel_core:{broker}:{sym}:{int(time.time() // 60)}"
        cfg = {"configurable": {"thread_id": tid}}
        return await app.ainvoke(state, config=cfg)

    async def close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
        self._app = None


_runner: IntelligenceCoreRunner | None = None


async def get_intelligence_core_runner(
    *,
    settings: Any | None = None,
    use_memory: bool = False,
) -> IntelligenceCoreRunner:
    global _runner
    if _runner is None:
        _runner = IntelligenceCoreRunner(settings=settings, use_memory=use_memory)
    return _runner


async def close_intelligence_core_runner() -> None:
    global _runner
    if _runner is not None:
        await _runner.close()
        _runner = None
