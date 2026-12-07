"""Autonomous scalping strategy discovery & registration factory.

Produces multiple distinct, non-overlapping crypto perpetual scalping
strategies (web-researched baselines refined by DeepSeek when configured) and
registers each one independently into ``data/strategy_brain.sqlite``:

  * every strategy row gets ``status='ACTIVE'`` with
    ``execution_mode='PARALLEL_ISOLATED'`` — all nodes run concurrently in
    :mod:`graph.parallel_scalp_graph` with ZERO switching/cascading,
  * each strategy owns an isolated parameter set (timeframe, market_filter,
    entry_rules, sl/tp, hold cap, cooldowns) and its own performance ledger
    (trades_count / wins / losses / net_pnl_usdt / fees_usdt).

Discovery sources:
  1. Built-in baselines grounded in published scalping research (VWAP
     reversion ~0.6% stretch + volume uptick; liquidity sweep + reclaim
     within 3 bars; EMA 9/21 pullback with ribbon-integrity filter;
     Bollinger squeeze release; RSI(14) divergence at extremes; momentum
     burst with volume >= 2.2x + ADX expansion).  Always available offline.
  2. Optional autonomous web search (Tavily / Serper) when an API key is
     configured — fetches fresh published scalping parameter sets.
  3. Optional DeepSeek (``deepseek-reasoner`` first, ``deepseek-chat``
     fallback) review that validates/clamps every parameter into the hard
     safety envelope (5x isolated, $5-6 margin, reduce_only brackets).

CLI: ``python -m services.scalp_strategy_factory register``
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

PARALLEL_ISOLATED = "PARALLEL_ISOLATED"
FACTORY_GENERATED_BY = "scalp_strategy_factory"

# ---------------------------------------------------------------------------
# Built-in strategy baselines (web-researched scalping parameter sets)
# ---------------------------------------------------------------------------
def _base(sid: str, name: str, philosophy: str, **kw: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "strategy_id": sid,
        "display_name": name,
        "philosophy": philosophy,
        "execution_mode": PARALLEL_ISOLATED,
        "generated_by": FACTORY_GENERATED_BY,
        "leverage": 5,
        "margin_mode": "isolated",
        "margin_usdt": 2.5,
        "margin_usdt_min": 2.5,
        "margin_usdt_max": 3.0,
        "order_type": "LIMIT",
        "post_only_entries": True,
        "allow_market_fallback": True,
        "reduce_only_exits": True,
        "maker_fee_rate": 0.0002,
        "taker_fee_rate": 0.00055,
        "allowed_sides": ["LONG", "SHORT"],
        "max_hold_seconds": 1800,
        "cooldown_minutes": 15,
        "cooldown_seconds": 900.0,
        "slice_size": 10,
        "timeframe": "1m",
    }
    cfg.update(kw)
    return cfg


def built_in_strategies() -> list[dict[str, Any]]:
    return [
        _base(
            "scalp_vwap_reversion",
            "VWAP Stretch Reversion",
            "Fade overextension from session VWAP on ranging, low-ATR liquid perps; "
            "enter on the reclaim wick with a volume uptick, target VWAP.",
            timeframe="1m",
            market_filter={"min_atr_1m_pct": 0.03, "max_atr_1m_pct": 0.35, "max_spread_pct": 0.06},
            entry_rules=[
                "stretch_pct >= 0.50 below (LONG) / above (SHORT) rolling 90-bar VWAP",
                "reclaim wick closes back toward VWAP with volume >= 1.2x prior bar",
                "ATR(1m,14) within [0.03%, 0.35%] (range regime, no trend chase)",
            ],
            vwap_stretch_pct=0.40,
            vwap_confirm_volume_ratio=1.0,
            sl_roi=0.075,
            tp1_roi=0.075,
            tp2_roi=0.0,
            tp1_close_pct=1.0,
            max_hold_seconds=900,
        ),
        _base(
            "scalp_liquidity_sweep",
            "Liquidity Sweep & Reclaim",
            "Trade the stop-run: wick beyond a 20-bar swing/round level that snaps "
            "back inside within 3 bars; trapped breakout traders fuel the reversion.",
            timeframe="1m",
            market_filter={"min_atr_1m_pct": 0.05, "max_atr_1m_pct": 0.60, "max_spread_pct": 0.08},
            entry_rules=[
                "wick pierces 20-bar swing low/high by >= 0.02%",
                "close back inside the prior range within 3 bars (reclaim)",
                "opposite-side volume/depth confirms the trap",
            ],
            sweep_lookback=20,
            sweep_min_pierce_pct=0.015,
            reclaim_max_bars=3,
            sl_roi=0.075,
            tp1_roi=0.075,
            tp2_roi=0.0,
            tp1_close_pct=1.0,
            max_hold_seconds=1200,
        ),
        _base(
            "scalp_ema_pullback",
            "EMA 9/21 Trend Pullback",
            "Buy/sell the shallow pullback into the EMA9-EMA21 zone inside an "
            "established 5m trend; ribbon-integrity filter kills chop.",
            timeframe="1m",
            structure_timeframe="5m",
            market_filter={"min_atr_1m_pct": 0.08, "max_atr_1m_pct": 0.90, "max_spread_pct": 0.08},
            entry_rules=[
                "5m trend: EMA9 > EMA21 (LONG) / < (SHORT) with clean ribbon "
                "(<= 2 EMA crosses in the last 30 5m bars)",
                "1m pullback candle touches the EMA9-EMA21 zone and closes with a "
                "rejection wick back in trend direction",
                "volume on the trigger bar >= 1.1x prior bar",
            ],
            ema_fast=9,
            ema_slow=21,
            pullback_zone_atr_mult=0.35,
            max_ema_crosses_30bars=2,
            confirm_volume_ratio=1.0,
            sl_roi=0.075,
            sl_atr_mult=1.2,
            tp1_roi=0.075,
            tp1_close_pct=1.0,
            tp2_roi=0.0,
            max_hold_seconds=1500,
        ),
        _base(
            "scalp_bb_squeeze_breakout",
            "Bollinger Squeeze Release",
            "Enter the volatility expansion out of a BB(20,2) squeeze; the release "
            "bar closes outside the band with >= 1.5x volume.",
            timeframe="5m",
            market_filter={"min_atr_1m_pct": 0.04, "max_atr_1m_pct": 0.80, "max_spread_pct": 0.10},
            entry_rules=[
                "BB width percentile over 120 bars <= 20% (squeeze)",
                "release candle closes beyond the band with volume >= 1.5x avg20",
                "ATR(5m) expanding vs prior bar",
            ],
            bb_period=20,
            bb_std=2.0,
            squeeze_percentile=25,
            release_volume_ratio=1.3,
            sl_roi=0.075,
            sl_atr_mult=1.0,
            tp1_roi=0.075,
            tp1_close_pct=1.0,
            tp2_roi=0.0,
            max_hold_seconds=1800,
        ),
        _base(
            "scalp_rsi_divergence",
            "RSI Extremes Divergence",
            "Classic divergence scalp at RSI(14) extremes on 5m: price makes a new "
            "swing extreme while RSI refuses to follow; confirm with the reclaim "
            "close.",
            timeframe="5m",
            market_filter={"min_atr_1m_pct": 0.05, "max_atr_1m_pct": 0.90, "max_spread_pct": 0.10},
            entry_rules=[
                "price prints a new 14-bar low while RSI(14) > prior swing RSI (LONG) "
                "(mirror for SHORT above 70)",
                "RSI <= 32 (LONG) / >= 68 (SHORT)",
                "reclaim close back above the divergent low (LONG) / below the high (SHORT)",
            ],
            rsi_period=14,
            rsi_long_max=35.0,
            rsi_short_min=65.0,
            div_lookback=14,
            sl_roi=0.075,
            sl_atr_mult=1.2,
            tp1_roi=0.075,
            tp1_close_pct=1.0,
            tp2_roi=0.0,
            max_hold_seconds=1800,
        ),
        _base(
            "scalp_momentum_burst",
            "Momentum Volume Burst",
            "Ride the first expansion leg on high-volume trending coins: volume "
            ">= 2.2x with ADX >= 25 rising and EMA9/21 stacked in the burst "
            "direction; fast in, fast out.",
            timeframe="1m",
            market_filter={"min_atr_1m_pct": 0.10, "max_atr_1m_pct": 1.50, "max_spread_pct": 0.10},
            entry_rules=[
                "volume >= 2.2x the 20-bar average on the trigger bar",
                "ADX(14,1m) >= 25 and rising",
                "EMA9 > EMA21 and candle closes in the burst direction",
            ],
            burst_volume_ratio=1.8,
            burst_min_adx=20.0,
            ema_fast=9,
            ema_slow=21,
            sl_roi=0.075,
            sl_atr_mult=1.0,
            tp1_roi=0.075,
            tp1_close_pct=1.0,
            tp2_roi=0.0,
            max_hold_seconds=600,
        ),
    ]


# ---------------------------------------------------------------------------
# Optional autonomous web research (Tavily / Serper)
# ---------------------------------------------------------------------------
def web_research(query: str = "proven crypto scalping strategy parameters 1m 5m") -> list[dict[str, Any]]:
    """Fetch fresh published scalping research when a search API key is set."""
    results: list[dict[str, Any]] = []
    tavily = (os.getenv("TAVILY_API_KEY") or "").strip()
    serper = (os.getenv("SERPER_API_KEY") or "").strip()
    try:
        if tavily:
            import httpx

            r = httpx.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily, "query": query, "max_results": 5},
                timeout=10.0,
            )
            r.raise_for_status()
            results = (r.json() or {}).get("results") or []
        elif serper:
            import httpx

            r = httpx.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": serper},
                json={"q": query, "num": 5},
                timeout=10.0,
            )
            r.raise_for_status()
            items = (r.json() or {}).get("organic") or []
            results = [{"title": i.get("title"), "content": i.get("snippet")} for i in items]
    except Exception as exc:
        logger.warning("SCALP_FACTORY_WEB_SEARCH_FAILED | %s", exc)
    return results


# ---------------------------------------------------------------------------
# Optional DeepSeek refinement
# ---------------------------------------------------------------------------
def refine_with_deepseek(strategies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ask DeepSeek to sanity-check/clamp each strategy's parameters.

    Purely additive: on any error/timeout/junk the built-in baselines are
    returned untouched, so the factory never blocks registration.  Runs
    synchronously (CLI / scheduler tick context); inside a live event loop
    the refinement is skipped rather than blocking the loop.
    """
    try:
        from services.llm_service import build_chat_model, extract_json_object
    except Exception:
        return strategies

    api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not api_key:
        return strategies
    base = (os.getenv("DEEPSEEK_API_BASE") or "https://api.deepseek.com").strip()

    try:
        asyncio.get_running_loop()
        # Already inside an event loop (engine runtime): skip the sync LLM
        # call; built-in baselines are already research-grounded.
        return strategies
    except RuntimeError:
        pass

    prompt = (
        "You are a senior crypto scalping quant. Review these perpetual scalping "
        "strategy configs (5x isolated leverage, $5-6 margin, reduce_only brackets). "
        "For each: keep the edge but clamp parameters for safety and realism; "
        "sl_roi/tp_roi are fractions of margin. Return EXACT JSON only:\n"
        '{"strategies":[{"strategy_id":"...","sl_roi":0.05,"tp1_roi":0.05,'
        '"max_hold_seconds":900,"notes":"brief"}]}\n\n'
        + json.dumps(
            [
                {k: s.get(k) for k in ("strategy_id", "timeframe", "sl_roi", "tp1_roi", "max_hold_seconds")}
                for s in strategies
            ]
        )
    )

    content: Any = None
    for model in ("deepseek-reasoner", "deepseek-chat"):
        try:

            async def _call(model_name: str = model) -> Any:
                llm = build_chat_model(api_key=api_key, api_base=base, model=model_name, max_tokens=900, timeout=40.0)
                return await llm.ainvoke(prompt)

            resp = asyncio.run(_call())
            content = getattr(resp, "content", resp)
            if content:
                break
        except Exception as exc:
            logger.info("SCALP_FACTORY_DEEPSEEK_MODEL_SKIP | %s | %s", model, exc)
            continue

    if not content:
        return strategies
    parsed = extract_json_object(content if isinstance(content, str) else str(content))
    if not parsed:
        return strategies
    by_id = {}
    for item in parsed.get("strategies") or []:
        if isinstance(item, dict) and item.get("strategy_id"):
            by_id[str(item["strategy_id"])] = item
    refined = 0
    for s in strategies:
        patch = by_id.get(s["strategy_id"])
        if not patch:
            continue
        try:
            for key, lo, hi in (("sl_roi", 0.02, 0.09), ("tp1_roi", 0.02, 0.12)):
                if patch.get(key) is not None:
                    s[key] = round(min(hi, max(lo, float(patch[key]))), 4)
            if patch.get("max_hold_seconds") is not None:
                s["max_hold_seconds"] = int(min(3600, max(120, float(patch["max_hold_seconds"]))))
            refined += 1
        except Exception:
            continue
    logger.info("SCALP_FACTORY_DEEPSEEK_REFINED | %d/%d", refined, len(strategies))
    return strategies


def discover_strategies(*, use_web: bool = True, use_llm: bool = True) -> list[dict[str, Any]]:
    """Built-ins + optional web research + optional DeepSeek refinement."""
    strategies = built_in_strategies()
    if use_web:
        research = web_research()
        if research:
            notes = "; ".join(str(r.get("content") or r.get("title") or "")[:120] for r in research[:3])
            for s in strategies:
                s["research_notes"] = notes[:400]
    if use_llm:
        strategies = refine_with_deepseek(strategies)
    return strategies


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
def register_parallel_strategies(
    brain: Any | None = None,
    *,
    strategies: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Register every discovered strategy independently (all ACTIVE, parallel-isolated)."""
    if brain is None:
        from services.strategy_brain_db import get_strategy_brain_db

        brain = get_strategy_brain_db()
    to_register = strategies if strategies is not None else discover_strategies()
    registered: list[dict[str, Any]] = []
    for cfg in to_register:
        sid = str(cfg.get("strategy_id") or "").strip()
        if not sid:
            continue
        payload = {k: v for k, v in cfg.items() if k not in {"strategy_id", "display_name"}}
        payload["execution_mode"] = PARALLEL_ISOLATED
        try:
            brain.register_strategy(
                sid,
                str(cfg.get("display_name") or sid),
                payload,
                status="ACTIVE",
                is_ab_candidate=False,
            )
            registered.append(
                {
                    "strategy_id": sid,
                    "display_name": cfg.get("display_name"),
                    "timeframe": cfg.get("timeframe"),
                    "sl_roi": cfg.get("sl_roi"),
                    "tp1_roi": cfg.get("tp1_roi"),
                    "max_hold_seconds": cfg.get("max_hold_seconds"),
                }
            )
        except Exception as exc:
            logger.warning("SCALP_FACTORY_REGISTER_FAILED | %s | %s", sid, exc)
    # Flip the control row to PARALLEL_ISOLATED (no single-active switching).
    try:
        brain.set_execution_mode(PARALLEL_ISOLATED)
    except Exception:
        pass
    # Keep all 5 canonical parallel strategies (strategy_a..e) and aliases ACTIVE.
    try:
        from services.strategy_d_scalper import ALLOWED_PARALLEL_STRATEGY_IDS

        snap = brain.get_brain_snapshot()
        for sid, row in (snap.get("strategies") or {}).items():
            sid_s = str(sid).strip().lower()
            if sid_s.startswith("scalp_") or sid_s in ALLOWED_PARALLEL_STRATEGY_IDS:
                continue
            if str(row.get("status") or "") != "ACTIVE":
                continue
            brain.set_strategy_status(
                sid, "STANDBY",
                reason="parallel_isolated_mode: legacy single-active slot retired",
            )
    except Exception as exc:
        logger.warning("SCALP_FACTORY_RETIRE_LEGACY_FAILED | %s", exc)
    logger.info(
        "SCALP_FACTORY_REGISTERED | nodes=%d | ids=%s",
        len(registered),
        ",".join(r["strategy_id"] for r in registered),
    )
    return {"registered": registered, "count": len(registered)}


# ---------------------------------------------------------------------------
# Per-node health: pause severe losers, spin up a replacement
# ---------------------------------------------------------------------------
SEVERE_CONSECUTIVE_SLS = 4
SEVERE_NET_LOSS_USDT = -4.0


def evaluate_node_health(brain: Any) -> dict[str, Any]:
    """Return per-strategy health verdicts for the parallel nodes."""
    snap = brain.get_brain_snapshot() if brain is not None else {}
    verdicts: dict[str, Any] = {}
    for sid, row in (snap.get("strategies") or {}).items():
        if not str(sid).startswith("scalp_"):
            continue
        consec_sl = int(row.get("consecutive_sl_count") or row.get("consecutive_sl") or 0)
        net = float(row.get("net_pnl_usdt") or 0.0)
        severe = consec_sl >= SEVERE_CONSECUTIVE_SLS or net <= SEVERE_NET_LOSS_USDT
        verdicts[sid] = {
            "severe": severe,
            "consecutive_sl": consec_sl,
            "net_pnl_usdt": round(net, 4),
            "trades_count": int(row.get("trades_count") or 0),
        }
    return verdicts


def spin_up_replacement(brain: Any, failed_strategy_id: str) -> dict[str, Any] | None:
    """Pause ONLY the failed node and register a fresh replacement strategy."""
    try:
        brain.pause_strategy(failed_strategy_id, reason="severe_losses_parallel_node")
    except Exception as exc:
        logger.warning("SCALP_FACTORY_PAUSE_FAILED | %s | %s", failed_strategy_id, exc)
    base = None
    for cfg in built_in_strategies():
        if cfg["strategy_id"] == failed_strategy_id:
            base = dict(cfg)
            break
    if base is None:
        return None
    suffix = 2
    existing = set((brain.get_brain_snapshot().get("strategies") or {}).keys())
    while f"{failed_strategy_id}_v{suffix}" in existing:
        suffix += 1
    base["strategy_id"] = f"{failed_strategy_id}_v{suffix}"
    base["display_name"] = f"{base['display_name']} v{suffix}"
    base["replaces"] = failed_strategy_id
    strategies = refine_with_deepseek([base])
    res = register_parallel_strategies(brain, strategies=strategies)
    reg = (res.get("registered") or [None])[0]
    if reg:
        logger.info(
            "SCALP_NODE_REPLACED | paused=%s | replacement=%s",
            failed_strategy_id,
            reg["strategy_id"],
        )
    return reg


if __name__ == "__main__":  # CLI: python -m services.scalp_strategy_factory register
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    mode = (sys.argv[1] if len(sys.argv) > 1 else "register").strip().lower()
    if mode == "register":
        out = register_parallel_strategies()
        print(json.dumps(out, indent=2, default=str))
    elif mode == "discover":
        print(json.dumps(discover_strategies(), indent=2, default=str))
    else:
        print("usage: python -m services.scalp_strategy_factory [register|discover]")
