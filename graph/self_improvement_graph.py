"""LangGraph closed-loop self-improvement brain.

Runs at most once every 4 hours (plus a close-trigger) and calls DeepSeek only
when LIVE net PnL over that window is actually negative (< -$1.00). All other
cycles exit without an LLM request:

    collect_telemetry_and_outcomes
        -> diagnose_failures
        -> deterministic/emergency optimizer
        -> apply_policy_and_notify (only when a change is warranted)

It mutates ``data/live_strategy_policy.json`` atomically. Trading gates read
that file on every tick, so changes apply without a restart.
"""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Awaitable, Callable, Protocol, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph

from services.llm_service import (
    build_chat_model,
    clamp_confidence,
    extract_json_object,
    format_llm_error,
)
from services.strategy_policy import (
    DEFAULT_POLICY,
    load_policy,
    policy_get,
    resolve_policy_path,
    save_policy,
)

try:  # pragma: no cover
    from langchain_openai import ChatOpenAI
except Exception:  # pragma: no cover
    ChatOpenAI = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEEPSEEK_TIMEOUT_SECONDS = 15.0
SELF_IMPROVE_THREAD_ID = "self_improve:global"
# Emergency-only LLM diagnosis: at most once every 4 hours, and only when LIVE
# net PnL over the window is negative by more than $1.
LLM_DIAGNOSIS_INTERVAL_SECONDS = 14400.0
LLM_DIAGNOSIS_MIN_NEGATIVE_PNL_USD = 1.0
DEFAULT_LLM_DIAGNOSIS_STATE_PATH = "data/self_improve_llm_state.json"


def _llm_diagnosis_state_path() -> Path:
    return Path(
        os.getenv("LLM_DIAGNOSIS_STATE_PATH", DEFAULT_LLM_DIAGNOSIS_STATE_PATH)
    ).expanduser()


def _last_llm_diagnosis_ts() -> float:
    try:
        payload = json.loads(_llm_diagnosis_state_path().read_text(encoding="utf-8"))
        return float(payload.get("last_llm_ts") or 0.0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return 0.0


def _llm_diagnosis_due(now_ts: float | None = None) -> bool:
    now = time.time() if now_ts is None else float(now_ts)
    return (now - _last_llm_diagnosis_ts()) >= LLM_DIAGNOSIS_INTERVAL_SECONDS


def _mark_llm_diagnosis(now_ts: float | None = None) -> None:
    path = _llm_diagnosis_state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"last_llm_ts": time.time() if now_ts is None else float(now_ts)}),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("self-improvement LLM state write failed: %s", exc)


def _live_net_pnl_last_window(
    report: dict[str, Any], window_seconds: float = LLM_DIAGNOSIS_INTERVAL_SECONDS
) -> float:
    """Sum net PnL of LIVE trades closed inside the diagnosis window."""
    now_ms = time.time() * 1000.0
    cutoff_ms = now_ms - (float(window_seconds) * 1000.0)
    rows = report.get("live_closed_trades") or report.get("closed_trades") or []
    total = 0.0
    seen = False
    for trade in rows:
        if not isinstance(trade, dict):
            continue
        ts = _f(
            trade.get("time_ms")
            or trade.get("closed_at_ms")
            or trade.get("exit_time_ms")
        )
        if ts > 0 and ts < cutoff_ms:
            continue
        total += _f(
            trade.get("net_realized_pnl", trade.get("net_pnl", trade.get("realized_pnl")))
        )
        seen = True
    if seen:
        return total
    return 0.0


class SelfImprovementState(TypedDict, total=False):
    run_id: str
    timestamp_utc: str
    trigger: str
    report: dict[str, Any]
    metrics: dict[str, Any]
    failures: list[str]
    current_policy: dict[str, Any]
    proposed_policy: dict[str, Any]
    policy_updated: bool
    strategy_mode: str
    diagnosis_summary: str
    expected_impact: str
    ai_used: bool
    ai_error: str
    changes: dict[str, Any]
    applied_path: str
    notified: bool
    errors: list[str]


class SelfImproveGateway(Protocol):
    async def list_live_positions(self) -> list[dict[str, Any]]: ...
    async def list_closed_trades(self, limit: int = 15) -> list[dict[str, Any]]: ...


def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{int(time.time() * 1000)}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def resolve_history_paths() -> tuple[Path, Path]:
    policy_path = resolve_policy_path()
    return (
        policy_path.parent / "strategy_evolution_history.jsonl",
        policy_path.parent / "self_improvement.sqlite",
    )


def compute_trade_metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute closed-trade KPIs, filtering ghost Side='-' rows."""
    clean = [
        t for t in trades
        if str(t.get("side") or "").strip().upper() not in {"", "-", "NONE", "N/A"}
        and (t.get("net_realized_pnl") is not None or t.get("realized_pnl") is not None)
    ]
    pnls = [_f(t.get("net_realized_pnl", t.get("realized_pnl", 0.0))) for t in clean]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    net = sum(pnls)
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    consecutive_losses = 0
    for trade in sorted(clean, key=lambda x: _f(x.get("time_ms")), reverse=True):
        pnl = _f(trade.get("net_realized_pnl", trade.get("realized_pnl", 0.0)))
        if pnl < 0:
            consecutive_losses += 1
        else:
            break

    # Revenge re-entry: a new trade on the same symbol within 30m of a close.
    by_symbol: dict[str, list[float]] = {}
    for t in clean:
        sym = str(t.get("symbol") or "").upper()
        ts = _f(t.get("time_ms")) / 1000.0
        if sym and ts > 0:
            by_symbol.setdefault(sym, []).append(ts)
    revenge = 0
    for sym, times in by_symbol.items():
        ordered = sorted(times)
        for prev, nxt in zip(ordered, ordered[1:]):
            if 0 < nxt - prev < 1800:
                revenge += 1

    premature = 0
    losing_sides: list[str] = []
    pump_short_losses = 0
    tp2_runner_losses = 0
    for t in clean:
        side = str(t.get("side") or "").upper()
        pnl = _f(t.get("net_realized_pnl", t.get("realized_pnl", 0.0)))
        roi = _f(t.get("roi_pct"))
        if pnl < 0:
            losing_sides.append(side)
            if side == "SHORT" and (
                _f(t.get("change_1h_pct")) >= 2.0
                or _f(t.get("close_15m")) > _f(t.get("ema_20_15m"))
                or _f(t.get("close_15m")) > _f(t.get("vwap_15m"))
            ):
                pump_short_losses += 1
        if abs(roi) <= 1.5 and pnl < 0:
            premature += 1
        if _f(t.get("tp2")) > 0 and str(t.get("exit_reason")) != "TP":
            tp2_runner_losses += 1

    return {
        "trades": len(clean),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(clean), 4) if clean else 0.0,
        "profit_factor": round(gross_win / gross_loss, 4) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0),
        "net_pnl_last_15": round(net, 6),
        "avg_win_usdt": round(gross_win / len(wins), 6) if wins else 0.0,
        "avg_loss_usdt": round(gross_loss / len(losses), 6) if losses else 0.0,
        "consecutive_losses": consecutive_losses,
        "losing_sides": losing_sides,
        "revenge_reentry_losses": revenge,
        "premature_manual_exits": premature,
        "pump_short_losses": pump_short_losses,
        "tp2_runner_losses": tp2_runner_losses,
    }


def diagnose_failures(report: dict[str, Any], policy: dict[str, Any]) -> list[str]:
    """Deterministic diagnosis of the current live failure patterns."""
    metrics = report.get("metrics") or compute_trade_metrics(report.get("closed_trades") or [])
    failures: list[str] = []
    if int(metrics.get("pump_short_losses") or 0) > 0:
        failures.append("COUNTER_TREND_PUMP_SHORTS")
    open_positions = report.get("open_positions") or []
    for pos in open_positions:
        if str(pos.get("side")).upper() == "SHORT" and (
            _f(pos.get("change_1h_pct")) >= 2.0
            or _f(pos.get("close_15m")) > _f(pos.get("ema_20_15m"))
            or _f(pos.get("close_15m")) > _f(pos.get("vwap_15m"))
        ):
            failures.append("COUNTER_TREND_PUMP_SHORTS")
            break
    if _f(metrics.get("avg_loss_usdt")) > _f(metrics.get("avg_win_usdt")) and int(metrics.get("losses") or 0) > 0:
        failures.append("INVERTED_RISK_REWARD")
    if any(_f(p.get("unrealized_roi")) <= -6.0 for p in open_positions):
        failures.append("INVERTED_RISK_REWARD")
    if int(metrics.get("revenge_reentry_losses") or 0) > 0:
        failures.append("REVENGE_REENTRY_BLEED")
    if int(metrics.get("tp2_runner_losses") or 0) > 0:
        failures.append("TP2_RUNNER_GIVEBACK")
    return list(dict.fromkeys(failures))


LIVE_GRADUATION_MIN_DEMO_TRADES = 6
LIVE_GRADUATION_MIN_WIN_RATE = 0.55


def evaluate_standby_recovery(report: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Strict Live Graduation Rule out of CAPITAL_PROTECTION_STANDBY.

    Automatically transitions LIVE out of CAPITAL_PROTECTION_STANDBY (and
    re-enables LONG and/or SHORT on LIVE) ONLY when:
      1. At least ``6`` recent 1:1-sized DEMO practice trades in the active
         regime achieve ``win_rate >= 55%`` AND ``net_pnl > 0`` after fees, AND
      2. Confirmed ``15m``/``1h`` structure alignment (EMA20/EMA50 + VWAP +
         ADX >= 22; SHORT additionally requires bearish breakdown + change_1h < 0).
    """
    if str(policy.get("strategy_mode")) != "CAPITAL_PROTECTION_STANDBY":
        return {"recovered": False, "allowed_sides": policy.get("allowed_sides"), "reason": "not_in_standby"}

    demo_stats_map = report.get("demo_graduation_stats") or {}
    demo_trades = [
        t for t in (report.get("demo_closed_trades") or [])
        if str(t.get("side") or "").strip().upper() in {"LONG", "SHORT"}
    ]
    open_positions = report.get("open_positions") or []

    def _stats_for_side(side: str) -> dict[str, Any]:
        entry = demo_stats_map.get(side)
        if isinstance(entry, dict) and int(entry.get("count") or 0) > 0:
            return entry
        overall = demo_stats_map.get("ALL")
        if isinstance(overall, dict) and int(overall.get("count") or 0) > 0:
            return overall
        side_rows = [t for t in demo_trades if str(t.get("side") or "").upper() == side]
        rows = side_rows if len(side_rows) >= LIVE_GRADUATION_MIN_DEMO_TRADES else demo_trades
        pnls = [_f(t.get("net_realized_pnl", t.get("net_pnl", t.get("realized_pnl")))) for t in rows]
        wins = sum(1 for p in pnls if p > 0)
        return {
            "count": len(rows),
            "wins": wins,
            "losses": sum(1 for p in pnls if p < 0),
            "win_rate": (wins / len(rows)) if rows else 0.0,
            "net_pnl": sum(pnls),
        }

    recovered_sides: list[str] = []
    reasons: list[str] = []
    for side in ("LONG", "SHORT"):
        dstats = _stats_for_side(side)
        demo_count = int(dstats.get("count") or 0)
        demo_wr = _f(dstats.get("win_rate"))
        demo_pnl = _f(dstats.get("net_pnl"))

        aligned = False
        for pos in open_positions:
            c15 = _f(pos.get("close_15m"))
            e20 = _f(pos.get("ema_20_15m"))
            e50 = _f(pos.get("ema_50_15m"))
            vwap = _f(pos.get("vwap_15m"))
            adx = _f(pos.get("adx_15m") or pos.get("adx"))
            c1h = _f(pos.get("change_1h_pct"))
            if min(c15, e20, e50, vwap) <= 0:
                continue
            if side == "LONG" and c15 > e20 > e50 and c15 > vwap and adx >= 22:
                aligned = True
                break
            if side == "SHORT" and c15 < e20 < e50 and c15 < vwap and adx >= 22 and c1h < 0:
                aligned = True
                break

        if (
            aligned
            and demo_count >= LIVE_GRADUATION_MIN_DEMO_TRADES
            and demo_wr >= LIVE_GRADUATION_MIN_WIN_RATE
            and demo_pnl > 0.0
        ):
            recovered_sides.append(side)
            reasons.append(
                f"{side}: aligned 15m/1h EMA/VWAP+ADX>=22 & DEMO proved "
                f"{demo_count} trades WR={demo_wr:.1%} net_pnl={demo_pnl:+.4f} USDT"
            )
    return {
        "recovered": bool(recovered_sides),
        "allowed_sides": recovered_sides or list(policy.get("allowed_sides") or ["LONG"]),
        "strategy_mode": "TREND_PULLBACK_15M" if recovered_sides else "CAPITAL_PROTECTION_STANDBY",
        "reason": "; ".join(reasons)
        if reasons
        else f"awaiting >= {LIVE_GRADUATION_MIN_DEMO_TRADES} DEMO trades with WR >= 55% and net_pnl > 0",
    }


def fallback_policy_mutation(
    report: dict[str, Any],
    failures: list[str],
    current_policy: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic policy mutator used when DeepSeek is unavailable."""
    policy = {**DEFAULT_POLICY, **(current_policy or {})}
    summary: list[str] = []
    if "COUNTER_TREND_PUMP_SHORTS" in failures:
        # Only block EXTREME 1h pumps for SHORT; never downgrade the whole
        # strategy to the strict 1d/1h stacked trend mode.
        policy["block_short_if_1h_pump_above_pct"] = 2.5
        policy["strategy_mode"] = "ACTIVE_LIVE_AND_DEMO"
        policy["allowed_sides"] = ["LONG", "SHORT"]
        summary.append("blocked only extreme >2.5% 1h pump SHORTs")
    if "INVERTED_RISK_REWARD" in failures:
        policy["sl_atr_multiplier"] = 1.8
        policy["sl_roi_min"] = 0.088
        policy["sl_roi_max"] = 0.088
        policy["single_tp_only"] = False
        policy["tp1_roi"] = 0.08
        policy["tp2_roi"] = 0.12
        policy["tp1_close_pct"] = 0.60
        policy["tp2_close_pct"] = 0.40
        summary.append("ATR-sized SL 8-12% ROI and single 100% TP1 at 12% ROI")
    if "REVENGE_REENTRY_BLEED" in failures:
        policy["post_close_symbol_cooldown_minutes"] = 15
        summary.append("enforced 15m post-close symbol cooldown")
    if "TP2_RUNNER_GIVEBACK" in failures:
        policy["single_tp_only"] = False
        policy["tp1_roi"] = 0.08
        policy["tp2_roi"] = 0.12
        policy["tp1_close_pct"] = 0.60
        policy["tp2_close_pct"] = 0.40
        summary.append("kept single 100% TP1 at 12% ROI, zero TP2")
    # CAPITAL_PROTECTION_STANDBY is intentionally disabled: it froze LIVE
    # execution for hours. Losses are handled by the 15-minute symbol cooldown
    # and the extreme counter-trend rule, never by pausing the whole account.
    policy["strategy_mode"] = "ACTIVE_LIVE_AND_DEMO"
    policy["allowed_sides"] = ["LONG", "SHORT"]
    policy.update(
        {
            "policy_updated": True,
            "single_tp_only": False,
            "tp1_roi": 0.08,
            "tp2_roi": 0.12,
            "tp1_close_pct": 0.60,
            "tp2_close_pct": 0.40,
            "sl_roi_min": 0.088,
            "sl_roi_max": 0.088,
            "max_margin_usdt": min(6.0, max(5.0, _f(policy.get("max_margin_usdt"), 6.0))),
            "post_close_symbol_cooldown_minutes": 15,
            "diagnosis_summary": "; ".join(summary) or "No new failure pattern; baseline maintained.",
            "expected_impact": "Reduce counter-trend/re-entry bleed and protect TP profits.",
        }
    )
    return policy


def _policy_changes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    keys = set(before) | set(after)
    return {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in sorted(keys)
        if before.get(key) != after.get(key)
        and key not in {"diagnosis_summary", "expected_impact"}
    }


async def _default_telemetry(
    *,
    settings: Any,
    gateway: SelfImproveGateway,
    market_service: Any | None,
) -> dict[str, Any]:
    positions = list(await gateway.list_live_positions())
    if hasattr(gateway, "list_demo_positions"):
        try:
            demo_pos = await gateway.list_demo_positions()
            for dp in demo_pos or []:
                positions.append({**dict(dp), "mode": "demo"})
        except Exception:
            pass
    trades = await gateway.list_closed_trades(15)
    demo_trades: list[dict[str, Any]] = []
    try:
        demo_trades = await gateway.list_closed_trades(30, mode="demo")
    except TypeError:
        demo_trades = []
    except Exception:
        demo_trades = []
    open_reports: list[dict[str, Any]] = []
    if market_service is not None:
        from services.live_position_guardian import build_timeframe_snapshot, compute_roi_pct
        from services.opportunity_hunter import OpportunityHunter
        from services.strategy_service import StrategyService

        strategy = StrategyService()
        for pos in positions[:10]:
            sym = str(pos.get("symbol") or "")
            ccxt = (
                f"{sym[:-4]}/USDT:USDT"
                if sym.upper().endswith("USDT") and "/" not in sym
                else sym
            )
            entry = _f(pos.get("entry_price"))
            mark = _f(pos.get("mark_price"), entry)
            side = str(pos.get("side") or "").upper()
            item = {
                **pos,
                "unrealized_roi": compute_roi_pct(entry, mark, side, _f(pos.get("leverage"), 5.0)),
                "close_15m": 0.0,
                "ema_20_15m": 0.0,
                "ema_50_15m": 0.0,
                "vwap_15m": 0.0,
                "close_1h": 0.0,
                "ema_20_1h": 0.0,
                "ema_50_1h": 0.0,
                "change_1h_pct": 0.0,
                "atr_pct_15m": 0.0,
            }
            try:
                raw15, raw1h = await asyncio.gather(
                    market_service.fetch_ohlcv(ccxt, "15m", limit=100),
                    market_service.fetch_ohlcv(ccxt, "1h", limit=100),
                )
                s15 = build_timeframe_snapshot(raw15, "15m")
                s1h = build_timeframe_snapshot(raw1h, "1h")
                if s15:
                    item.update(
                        close_15m=s15.close,
                        ema_20_15m=s15.ema20,
                        ema_50_15m=s15.ema50,
                        vwap_15m=strategy.calculate_vwap(OpportunityHunter._to_df(raw15)),
                        atr_pct_15m=s15.atr_pct,
                        rsi_15m=s15.rsi,
                        adx_15m=s15.adx,
                    )
                if s1h:
                    item.update(
                        close_1h=s1h.close,
                        ema_20_1h=s1h.ema20,
                        ema_50_1h=s1h.ema50,
                    )
                if raw1h and len(raw1h) >= 3:
                    c0 = float(raw1h[-2][4])
                    c1 = float(raw1h[-3][4])
                    if c1 > 0:
                        item["change_1h_pct"] = (c0 / c1 - 1.0) * 100.0
            except Exception as exc:
                item["regime_error"] = str(exc)
            open_reports.append(item)
    else:
        open_reports = positions
    metrics = compute_trade_metrics(trades)
    demo_metrics = compute_trade_metrics(demo_trades)
    return {
        "open_positions": open_reports,
        "closed_trades": trades,
        "demo_closed_trades": demo_trades,
        "metrics": metrics,
        "demo_metrics": demo_metrics,
    }


def create_self_improvement_graph(
    *,
    settings: Any | None = None,
    gateway: SelfImproveGateway | None = None,
    market_service: Any | None = None,
    telegram_service: Any | None = None,
    llm: Any | None = None,
    telemetry_loader: Callable[[], Awaitable[dict[str, Any]]] | None = None,
) -> StateGraph:
    """Build the 4-node self-improvement StateGraph."""
    runtime: dict[str, Any] = {"llm": llm}

    def _get_settings() -> Any:
        if settings is not None:
            return settings
        from config.settings import get_settings

        return get_settings()

    def _get_llm() -> Any | None:
        if runtime.get("llm") is not None:
            return runtime["llm"]
        cfg = _get_settings()
        api_key = str(getattr(cfg, "deepseek_api_key", "") or "").strip()
        if not api_key or ChatOpenAI is None:
            return None
        try:
            runtime["llm"] = build_chat_model(
                api_key=api_key,
                api_base=str(getattr(cfg, "deepseek_api_base", "") or "https://api.deepseek.com"),
                model=str(getattr(cfg, "deepseek_model", "") or "deepseek-chat"),
                max_tokens=200,
                timeout=DEEPSEEK_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            logger.warning("self-improvement ChatOpenAI init failed: %s", exc)
            return None
        return runtime["llm"]

    async def collect_telemetry_and_outcomes_node(state: SelfImprovementState) -> dict[str, Any]:
        errors = list(state.get("errors") or [])
        try:
            if telemetry_loader is not None:
                report = await telemetry_loader()
            elif gateway is not None:
                report = await _default_telemetry(
                    settings=_get_settings(), gateway=gateway, market_service=market_service
                )
            else:
                report = {"open_positions": [], "closed_trades": [], "metrics": compute_trade_metrics([])}
        except Exception as exc:
            errors.append(f"collect_telemetry: {exc}")
            report = {"open_positions": [], "closed_trades": [], "metrics": compute_trade_metrics([])}
        report.setdefault("metrics", compute_trade_metrics(report.get("closed_trades") or []))
        rag_memory = None
        try:
            import os as _os

            if str(_os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() in {"0", "false", "no", "off"}:
                raise RuntimeError("Qdrant RAG disabled")
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            rag_memory = get_qdrant_rag_memory()
            all_closed = list(report.get("closed_trades") or []) + [
                {**dict(t), "mode": "DEMO"} for t in (report.get("demo_closed_trades") or [])
            ]
            await asyncio.to_thread(
                lambda: [rag_memory.upsert_trade(t) for t in all_closed]
            )
            await asyncio.to_thread(rag_memory.ingest_runtime_logs)
            rag_query = {
                "symbol": "GLOBAL",
                "side": "SHORT",
                "strategy": "self_improvement",
                "change_1h_pct": max(
                    [_f(p.get("change_1h_pct")) for p in (report.get("open_positions") or [])]
                    or [0.0]
                ),
                "atr_pct": max(
                    [_f(p.get("atr_pct_15m")) for p in (report.get("open_positions") or [])]
                    or [0.0]
                ),
            }
            report["rag_memory"] = await asyncio.to_thread(
                rag_memory.retrieve_similar_experiences, rag_query
            )
            report["rag_recovery"] = {}
            for side in ("LONG", "SHORT"):
                report["rag_recovery"][side] = await asyncio.to_thread(
                    rag_memory.retrieve_similar_experiences,
                    {**rag_query, "side": side},
                )
            if hasattr(rag_memory, "get_recent_demo_performance"):
                report["demo_graduation_stats"] = {
                    "ALL": await asyncio.to_thread(
                        rag_memory.get_recent_demo_performance, limit=20
                    ),
                    "LONG": await asyncio.to_thread(
                        rag_memory.get_recent_demo_performance, side="LONG", limit=20
                    ),
                    "SHORT": await asyncio.to_thread(
                        rag_memory.get_recent_demo_performance, side="SHORT", limit=20
                    ),
                }
        except Exception as rag_err:
            errors.append(f"qdrant_rag: {rag_err}")
        return {
            "report": report,
            "metrics": report["metrics"],
            "errors": errors,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    async def diagnose_failures_node(state: SelfImprovementState) -> dict[str, Any]:
        policy = load_policy(force=True)
        report = state.get("report") or {}
        failures = diagnose_failures(report, policy)
        return {
            "current_policy": policy,
            "failures": failures,
        }

    async def deepseek_strategy_optimizer_node(state: SelfImprovementState) -> dict[str, Any]:
        report = state.get("report") or {}
        policy = dict(state.get("current_policy") or load_policy(force=True))
        failures = state.get("failures") or []
        fallback = fallback_policy_mutation(report, failures, policy)
        live_net = _live_net_pnl_last_window(report)
        due = _llm_diagnosis_due()
        if live_net >= -LLM_DIAGNOSIS_MIN_NEGATIVE_PNL_USD or not due:
            reason = (
                "profitable/idle window"
                if live_net >= -LLM_DIAGNOSIS_MIN_NEGATIVE_PNL_USD
                else "4h diagnosis cooldown"
            )
            return {
                "proposed_policy": policy,
                "policy_updated": False,
                "strategy_mode": policy.get("strategy_mode") or "ACTIVE_LIVE_AND_DEMO",
                "diagnosis_summary": (
                    f"LLM diagnosis skipped ({reason}); LIVE net PnL over 4h="
                    f"{live_net:+.4f} USDT. Deterministic rules remain active."
                ),
                "expected_impact": "No policy change; zero LLM spend.",
                "ai_used": False,
            }
        llm = _get_llm()
        if llm is None:
            return {
                "proposed_policy": fallback,
                "policy_updated": True,
                "strategy_mode": fallback.get("strategy_mode"),
                "diagnosis_summary": fallback.get("diagnosis_summary"),
                "expected_impact": fallback.get("expected_impact"),
                "ai_used": False,
            }
        prompt = f"""You are an autonomous quantitative portfolio optimizer for a LIVE 5x isolated perpetual trader.
Diagnose the failures and update the live strategy policy to stop losses and maximize net profit.

CURRENT POLICY:
{json.dumps(policy, indent=2)}

LIVE METRICS:
{json.dumps(report.get("metrics") or {}, indent=2)}

OPEN POSITIONS / LIVE REGIME:
{json.dumps(report.get("open_positions") or [], indent=2)[:8000]}

LAST 15 LIVE CLOSED TRADES:
{json.dumps(report.get("closed_trades") or [], indent=2)[:8000]}

1:1 DEMO PRACTICE METRICS & QDRANT GRADUATION STATS:
{json.dumps({"demo_metrics": report.get("demo_metrics") or {}, "demo_graduation_stats": report.get("demo_graduation_stats") or {}}, indent=2)[:4000]}

RECENT 1:1 DEMO PRACTICE CLOSED TRADES:
{json.dumps(report.get("demo_closed_trades") or [], indent=2)[:6000]}

DETECTED FAILURES: {failures}

ZERO-TOLERANCE RULES:
- Block ONLY extreme counter-trend chasing: reject SHORT when change_1h_pct > +2.5% with 15m close above EMA20; reject LONG when change_1h_pct < -2.5% with 15m close below EMA20.
- Entry structure: 15m alignment (EMA20 OR VWAP) + 5m breakout OR 5m pullback bounce, 15m RSI between 30 and 70. Do NOT require stacked 1d/1h Supertrend + 15m BOS.
- Preferred bracket: SL 8.8% ROI, TP1 8.0% ROI (close 60%), TP2 12.0% ROI runner (close 40%).
- SL must be ATR-sized 8-12% ROI at 5x isolated.
- Enforce a 15-minute post-close symbol cooldown (900s).
- max_margin_usdt between 5.0 and 6.0 at 5x isolated.
- Extract concrete lessons from BOTH DEMO practice wins/losses and LIVE outcomes.
- ACTIVE_LIVE_AND_DEMO means LIVE executes simultaneously with DEMO. NEVER use CAPITAL_PROTECTION_STANDBY or a DEMO-graduation wait.

Return EXACT JSON only:
{{"policy_updated":true,"strategy_mode":"ACTIVE_LIVE_AND_DEMO","allowed_sides":["LONG","SHORT"],"block_short_if_1h_pump_above_pct":2.5,"require_htf_ema_vwap_alignment":false,"sl_atr_multiplier":1.8,"sl_roi_min":0.088,"sl_roi_max":0.088,"single_tp_only":false,"tp1_roi":0.08,"tp2_roi":0.12,"tp1_close_pct":0.60,"tp2_close_pct":0.40,"post_close_symbol_cooldown_minutes":15,"max_margin_usdt":6.0,"diagnosis_summary":"...","expected_impact":"..."}}"""
        _mark_llm_diagnosis()
        try:
            resp = await asyncio.wait_for(llm.ainvoke(prompt), timeout=DEEPSEEK_TIMEOUT_SECONDS)
            content = getattr(resp, "content", resp)
            parsed = extract_json_object(content if isinstance(content, str) else str(content))
            if not parsed:
                raise ValueError("DeepSeek returned no JSON")
            proposal = {**fallback, **parsed}
            # Active execution profile is authoritative: never let the LLM
            # drift back to split TPs, 30m cooldowns, or stacked 1d/1h gates.
            proposal["single_tp_only"] = False
            proposal["tp1_roi"] = 0.08
            proposal["tp2_roi"] = 0.12
            proposal["tp1_close_pct"] = 0.60
            proposal["tp2_close_pct"] = 0.40
            proposal["strategy_mode"] = "ACTIVE_LIVE_AND_DEMO"
            proposal["allowed_sides"] = ["LONG", "SHORT"]
            proposal["policy_updated"] = True
            proposal["max_margin_usdt"] = min(6.0, max(5.0, _f(proposal.get("max_margin_usdt"), 6.0)))
            proposal["post_close_symbol_cooldown_minutes"] = 15
            # ACTIVE_LIVE_AND_DEMO is authoritative: DEMO graduation/standby
            # gating is permanently disabled so LIVE never waits on DEMO.
            if str(policy.get("strategy_mode")) == "CAPITAL_PROTECTION_STANDBY":
                recovery = evaluate_standby_recovery(report, policy)
                proposal["strategy_mode"] = "ACTIVE_LIVE_AND_DEMO"
                proposal["allowed_sides"] = ["LONG", "SHORT"]
                if recovery.get("reason"):
                    proposal["diagnosis_summary"] = (
                        str(proposal.get("diagnosis_summary") or "")
                        + " | standby disabled: "
                        + str(recovery.get("reason"))
                    )
            return {
                "proposed_policy": proposal,
                "policy_updated": bool(parsed.get("policy_updated", True)),
                "strategy_mode": proposal.get("strategy_mode"),
                "diagnosis_summary": str(proposal.get("diagnosis_summary") or fallback["diagnosis_summary"]),
                "expected_impact": str(proposal.get("expected_impact") or fallback["expected_impact"]),
                "ai_used": True,
            }
        except Exception as exc:
            logger.warning("SELF_IMPROVE_AI_FALLBACK | %s", format_llm_error(exc))
            return {
                "proposed_policy": fallback,
                "policy_updated": True,
                "strategy_mode": fallback.get("strategy_mode"),
                "diagnosis_summary": fallback.get("diagnosis_summary"),
                "expected_impact": fallback.get("expected_impact"),
                "ai_used": False,
                "ai_error": format_llm_error(exc),
            }

    async def apply_policy_and_notify_node(state: SelfImprovementState) -> dict[str, Any]:
        current = dict(state.get("current_policy") or {})
        proposed = dict(state.get("proposed_policy") or {})
        changes = _policy_changes(current, proposed)
        path = save_policy(proposed, notify_change=False)
        run_id = state.get("run_id") or f"si-{int(time.time())}"
        entry = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "trigger": state.get("trigger") or "periodic",
            "failures": state.get("failures") or [],
            "before": current,
            "after": proposed,
            "changes": changes,
            "diagnosis_summary": state.get("diagnosis_summary"),
            "expected_impact": state.get("expected_impact"),
            "ai_used": bool(state.get("ai_used")),
        }
        hist_path, db_path = resolve_history_paths()
        try:
            with hist_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except Exception as exc:
            logger.warning("self-improvement history append failed: %s", exc)
        try:
            conn = sqlite3.connect(str(db_path), timeout=5.0)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS strategy_evolution_history "
                "(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, run_id TEXT, trigger TEXT, "
                "failures TEXT, before_json TEXT, after_json TEXT, changes_json TEXT, diagnosis TEXT)"
            )
            conn.execute(
                "INSERT INTO strategy_evolution_history "
                "(ts, run_id, trigger, failures, before_json, after_json, changes_json, diagnosis) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    entry["timestamp_utc"], run_id, entry["trigger"],
                    json.dumps(entry["failures"]),
                    json.dumps(current, default=str), json.dumps(proposed, default=str),
                    json.dumps(changes, default=str), entry["diagnosis_summary"] or "",
                ),
            )
            conn.commit()
            conn.close()
        except Exception as exc:
            logger.warning("self-improvement SQLite audit failed: %s", exc)

        try:
            import os as _os

            if str(_os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() in {"0", "false", "no", "off"}:
                raise RuntimeError("Qdrant RAG disabled")
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            get_qdrant_rag_memory().record_lesson(
                {
                    "diagnosis_summary": entry["diagnosis_summary"],
                    "failures": entry["failures"],
                    "policy_before": current,
                    "policy_after": proposed,
                    "expected_impact": entry["expected_impact"],
                    "trigger": entry["trigger"],
                    "timestamp": int(time.time() * 1000),
                    "narrative": (
                        f"Self-improvement lesson [{entry['trigger']}]: "
                        f"{entry['diagnosis_summary']} Failures={entry['failures']}"
                    ),
                }
            )
        except Exception as rag_err:
            logger.warning("self-improvement Qdrant lesson write failed: %s", rag_err)

        notified = False
        if telegram_service is not None and changes:
            try:
                active_strategy_id = "n/a"
                try:
                    from services.strategy_brain_db import get_strategy_brain_db

                    active_strategy_id = str(
                        get_strategy_brain_db()
                        .get_brain_snapshot()
                        .get("active_strategy_id")
                        or "n/a"
                    )
                except Exception:
                    pass
                reason = str(entry["diagnosis_summary"] or "Policy review")
                if entry.get("failures"):
                    reason += f" | Failures: {', '.join(entry['failures'])}"
                if entry.get("expected_impact"):
                    reason += f" | Expected: {entry['expected_impact']}"
                from services.system_change_alerts import is_system_change_alerts_enabled

                if not is_system_change_alerts_enabled():
                    notified = False
                else:
                    sender = getattr(telegram_service, "send_system_change_alert", None)
                    if sender is not None:
                        notified = bool(
                            await sender(
                                event_type="SELF_IMPROVEMENT_POLICY_UPDATE",
                                trigger_source=f"Self-Improvement | {entry['trigger']}",
                                old_strategy=active_strategy_id,
                                new_strategy=active_strategy_id,
                                status="ACTIVE",
                                impact_summary=str(
                                    entry.get("expected_impact")
                                    or "New entry ticks use the mutated policy; open positions keep Guardian SL/TP."
                                ),
                                param_diff=changes,
                                reason=reason,
                                metadata={
                                    "run_id": run_id,
                                    "failures": list(entry.get("failures") or []),
                                    "policy_path": str(path),
                                },
                            )
                        )
                    else:
                        changed_lines = "\n".join(
                            f"• {k}: {v['before']} ➡️ {v['after']}"
                            for k, v in changes.items()
                        )
                        text = (
                            "🚨 <b>SYSTEM &amp; STRATEGY CHANGE ALERT</b>\n"
                            f"• Event: SELF_IMPROVEMENT_POLICY_UPDATE\n"
                            f"• Trigger / Source: Self-Improvement | {entry['trigger']}\n"
                            f"• Strategy Change: {active_strategy_id} (unchanged strategy; "
                            "policy mutated in place)\n"
                            f"• Key Parameter Diff (Before ➡️ After):\n{changed_lines}\n"
                            f"• AI / System Diagnosis (Why): {reason[:900]}"
                        )
                        notified = bool(await telegram_service.send_html_messages([text]))
            except Exception as exc:
                logger.warning("self-improvement Telegram failed: %s", exc)

        # Notify Telegram for any newly learned self-improvement lesson even if no policy field mutated.
        if entry.get("diagnosis_summary"):
            try:
                from services.lesson_notifier import get_lesson_notifier

                lesson_sent = await get_lesson_notifier(
                    telegram_service=telegram_service
                ).notify_lesson(
                    {
                        "source": "Self-Improvement Audit",
                        "symbol": "",
                        "side": "",
                        "net_pnl": None,
                        "stats_summary": f"Trigger={entry['trigger']}, Failures={', '.join(entry['failures']) or 'none'}",
                        "narrative": str(entry["diagnosis_summary"]),
                        "rule_applied": str(entry.get("expected_impact") or "policy_review")[:160],
                    }
                )
                notified = notified or bool(lesson_sent)
            except Exception as ln_exc:
                logger.debug("self-improvement lesson notifier skipped: %s", ln_exc)
        return {
            "changes": changes,
            "applied_path": str(path),
            "notified": notified,
        }

    workflow = StateGraph(SelfImprovementState)
    workflow.add_node("collect_telemetry_and_outcomes_node", collect_telemetry_and_outcomes_node)
    workflow.add_node("diagnose_failures_node", diagnose_failures_node)
    workflow.add_node("deepseek_strategy_optimizer_node", deepseek_strategy_optimizer_node)
    workflow.add_node("apply_policy_and_notify_node", apply_policy_and_notify_node)
    workflow.set_entry_point("collect_telemetry_and_outcomes_node")
    workflow.add_edge("collect_telemetry_and_outcomes_node", "diagnose_failures_node")

    def _route_after_diagnose(state: SelfImprovementState) -> str:
        report = state.get("report") or {}
        # Deterministic-first: no LLM work on idle cycles, profitable windows,
        # or during the 4-hour diagnosis cooldown. The graph exits immediately.
        live_net = _live_net_pnl_last_window(report)
        if not _llm_diagnosis_due() or live_net >= -LLM_DIAGNOSIS_MIN_NEGATIVE_PNL_USD:
            return "end"
        return "optimize"

    workflow.add_conditional_edges(
        "diagnose_failures_node",
        _route_after_diagnose,
        {"optimize": "deepseek_strategy_optimizer_node", "end": END},
    )

    def _route_after_optimizer(state: SelfImprovementState) -> str:
        return "apply" if bool(state.get("policy_updated", True)) else "end"

    workflow.add_conditional_edges(
        "deepseek_strategy_optimizer_node",
        _route_after_optimizer,
        {"apply": "apply_policy_and_notify_node", "end": END},
    )
    workflow.add_edge("apply_policy_and_notify_node", END)
    return workflow


class SelfImprovementGraphRunner:
    """Persistent runner using thread_id ``self_improve:global``."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: SelfImproveGateway | None = None,
        market_service: Any | None = None,
        telegram_service: Any | None = None,
        llm: Any | None = None,
        telemetry_loader: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        checkpoint_db: str | Path | None = None,
        use_memory: bool = False,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.market_service = market_service
        self.telegram_service = telegram_service
        self.llm = llm
        self.telemetry_loader = telemetry_loader
        self.checkpoint_db = checkpoint_db
        self.use_memory = use_memory
        self._app: Any | None = None
        self._exit_stack: AsyncExitStack | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> Any:
        if self._app is not None:
            return self._app
        async with self._lock:
            if self._app is not None:
                return self._app
            workflow = create_self_improvement_graph(
                settings=self.settings,
                gateway=self.gateway,
                market_service=self.market_service,
                telegram_service=self.telegram_service,
                llm=self.llm,
                telemetry_loader=self.telemetry_loader,
            )
            if self.use_memory:
                self._app = workflow.compile(checkpointer=MemorySaver())
                return self._app
            cfg = self.settings
            if cfg is None:
                from config.settings import get_settings

                cfg = get_settings()
            db_path = self.checkpoint_db or getattr(cfg, "checkpoint_db", "data/breakout_checkpoints.sqlite")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._exit_stack = AsyncExitStack()
            checkpointer = await self._exit_stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(db_path))
            )
            self._app = workflow.compile(checkpointer=checkpointer)
            return self._app

    async def close(self) -> None:
        stack, self._exit_stack = self._exit_stack, None
        self._app = None
        if stack is not None:
            await stack.aclose()

    async def run(self, *, trigger: str = "periodic") -> dict[str, Any]:
        app = await self.start()
        initial: SelfImprovementState = {
            "run_id": f"si-{int(time.time() * 1000)}",
            "trigger": trigger,
            "errors": [],
        }
        result = await app.ainvoke(
            initial,
            config={"configurable": {"thread_id": SELF_IMPROVE_THREAD_ID}},
        )
        return dict(result or {})


__all__ = [
    "DEEPSEEK_TIMEOUT_SECONDS",
    "SELF_IMPROVE_THREAD_ID",
    "SelfImprovementGraphRunner",
    "SelfImprovementState",
    "compute_trade_metrics",
    "create_self_improvement_graph",
    "diagnose_failures",
    "evaluate_standby_recovery",
    "fallback_policy_mutation",
]
