"""LangGraph workflow builder for the `mtf_regime_momentum_15m` engine.

The graph shape stays explicit and auditable: fetch 5m/15m/1h market data,
evaluate the bidirectional 15m+1h regime detector, gate with DeepSeek, then
execute through the receiver. The strategy name and risk profile are defined
in ``config/settings.py`` and documented in ``docs/STRATEGY_EVOLUTION.md``.
"""
import asyncio
import logging
import os
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph
from loguru import logger as loguru_logger

from config.settings import get_settings
from services.roi_levels import compute_roi_levels
from graph.nodes import (
    fetch_market_data_node,
    evaluate_breakout_node,
    ai_gatekeeper_node,
    execute_trade_node,
    hourly_scanner_node,
    should_run_ai_gatekeeper,
    should_continue_monitoring,
    agy_pretrade_gate_node,
    opencode_anomaly_node,
    hermes_posttrade_evaluator_node,
    position_checker_node,
    order_list_node,
    manage_positions_node,
    strategy_d_session_monitor_node,
    strategy_d_position_session_node,
)
from models.state import CoinMonitorState, create_initial_state
from graph.nodes_micro_scalp import (
    fetch_market_data_node_micro as fetch_market_data_node_micro_scalp,
    evaluate_breakout_node_micro as evaluate_breakout_node_micro_scalp,
    ai_gatekeeper_node_micro as ai_gatekeeper_node_micro_scalp,
    execute_trade_node_micro as execute_trade_node_micro_scalp,
)
from graph.nodes_micro_swing import (
    fetch_market_data_node_micro as fetch_market_data_node_micro_swing,
    evaluate_breakout_node_micro as evaluate_breakout_node_micro_swing,
    ai_gatekeeper_node_micro as ai_gatekeeper_node_micro_swing,
    execute_trade_node_micro as execute_trade_node_micro_swing,
)
from graph.micro_edge_node import micro_edge_filter_node

logger = logging.getLogger(__name__)


def resolve_heartbeat_path(path: Path | str | None = None) -> Path:
    """Resolve the liveness heartbeat file path."""
    if path is not None:
        return Path(path)
    env_path = os.getenv("ENGINE_HEARTBEAT_PATH", "").strip()
    if env_path:
        return Path(env_path)
    container_dir = Path("/app/data")
    if container_dir.exists() and os.access(container_dir, os.W_OK):
        return container_dir / "engine_heartbeat.txt"
    return Path("data/engine_heartbeat.txt")


def write_heartbeat(path: Path | str | None = None) -> Path:
    """Write current UTC epoch timestamp to the liveness heartbeat file."""
    target = resolve_heartbeat_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{time.time():.6f}\n", encoding="utf-8")
    return target


def is_heartbeat_fresh(path: Path | str | None = None, max_age_seconds: float = 120.0) -> bool:
    """Return True iff the heartbeat file exists and was updated within max_age_seconds."""
    target = resolve_heartbeat_path(path)
    try:
        if not target.exists():
            return False
        return (time.time() - os.path.getmtime(target)) < float(max_age_seconds)
    except OSError:
        return False


def build_coin_thread_id(exchange: str, perp_symbol: str, timeframe: str) -> str:
    """Build deterministic persistent LangGraph thread_id per perpetual coin."""
    return f"perp_breakout:{exchange.lower()}:{perp_symbol}:{timeframe}"


def _route_after_position_checker(
    state: CoinMonitorState,
) -> Literal["scan_and_enter", "manage_positions"]:
    """Route after the checker: refill the floor, or monitor when full.

    The graph itself is still a finite cycle; ``BreakoutEngine.run_continuous``
    is the 10–15s outer loop, so a completed entry/monitor cycle immediately
    returns to ``position_checker`` instead of parking the book.
    """
    settings = get_settings()
    minimum = max(1, int(getattr(settings, "min_open_positions", 5) or 5))
    open_count = int(
        state.get("position_checker_open_count")
        or state.get("active_positions")
        or 0
    )
    if open_count < minimum:
        return "scan_and_enter"
    return "manage_positions"


def _route_after_hourly_scanner(state: CoinMonitorState) -> Literal["fetch_market_data", "end"]:
    """Route after hourly scanner based on skip flag and symbols."""
    skip = state.get("skip_hourly_scan", False)
    symbols = state.get("symbols", [])
    
    if skip:
        # Symbols provided externally, go directly to fetch
        return "fetch_market_data"
    elif symbols:
        # Hourly scan ran and found symbols, continue to fetch
        return "fetch_market_data"
    else:
        # No symbols and not skipping, end workflow
        return "end"


def _route_after_execute(state: CoinMonitorState) -> Literal["continue", "end"]:
    """Route after execute_trade - always end single cycle."""
    # Single cycle workflow always ends after execute_trade
    # Continuous looping is handled by the engine
    return "end"


def _route_after_execute_with_anomaly(
    state: CoinMonitorState,
) -> Literal["opencode_anomaly", "hermes_posttrade_evaluator"]:
    """Escalate execution anomalies to opencode, else run the Hermes post-trade review."""
    return (
        "opencode_anomaly"
        if state.get("execution_anomaly", False)
        else "hermes_posttrade_evaluator"
    )


async def trading_intelligence_core_workflow_node(state: CoinMonitorState) -> dict[str, Any]:
    """Run every qualified LIVE trade through the 5-agent Trading Intelligence Core.

    DEMO practice cycles short-circuit with zero LLM tokens (``SKIP_LLM_FOR_DEMO = True``).
    """
    settings = get_settings()
    if not bool(getattr(settings, "intelligence_core_enabled", True)):
        return {}

    mode = str(state.get("mode") or "LIVE").strip().upper()
    origin = str(state.get("origin") or "").strip().lower()
    if (mode == "DEMO" or origin == "lg_demo_trainer") and bool(
        getattr(settings, "skip_llm_for_demo", True)
    ):
        return {}

    ai_decisions = dict(state.get("ai_decisions") or {})
    breakout_signals = dict(state.get("breakout_signals") or {})
    market_data_dict = state.get("market_data") or {}
    approved_syms = [
        sym
        for sym, dec in ai_decisions.items()
        if dec is not None
        and getattr(dec, "action", "") == "approve"
        and breakout_signals.get(sym) is not None
        and getattr(breakout_signals.get(sym), "confirmed", False)
    ]
    if not approved_syms:
        return {}

    from graph.intelligence_core_graph import (
        build_market_snapshot,
        get_intelligence_core_runner,
        run_deterministic_prefilter,
    )

    runner = await get_intelligence_core_runner(settings=settings)
    broker = str(state.get("exchange") or "binance").lower()
    avail_margin = float(state.get("live_available_usdt") or 25.0)
    updated_decisions = dict(ai_decisions)
    updated_signals = dict(breakout_signals)

    for sym in approved_syms:
        sig = updated_signals[sym]
        md = market_data_dict.get(sym)
        snap = build_market_snapshot(md, sig)
        prefilter = run_deterministic_prefilter(
            symbol=sym,
            side=str(sig.direction).upper(),
            market_snapshot=snap,
            settings=settings,
        )
        if not prefilter.get("passed"):
            dec = updated_decisions[sym]
            dec.action = "reject"
            dec.reasoning = f"prefilter_reject: {', '.join(prefilter.get('reasons') or [])}"
            continue

        try:
            intel_res = await runner.ainvoke(
                {
                    "symbol": sym,
                    "broker": broker,
                    "mode": "LIVE",
                    "candidate_side": str(sig.direction).upper(),
                    "entry_price": float(getattr(sig, "entry_price", 0.0) or 0.0),
                    "market_snapshot": snap,
                    "open_positions": [],
                    "available_margin_usdt": avail_margin,
                    "proposed_sl_roi": float(getattr(settings, "sl_roi_pct", 0.088) or 0.088),
                    "proposed_tp1_roi": float(getattr(settings, "tp1_roi_pct", 0.12) or 0.12),
                }
            )
        except Exception as exc:
            logger.warning("Trading Intelligence Core error for %s (non-blocking): %s", sym, exc)
            continue

        core = intel_res.get("core_decision") or {}
        final_dec = str(core.get("final_decision") or "SKIP").upper()
        dec = updated_decisions[sym]
        if final_dec == "SKIP":
            dec.action = "reject"
            dec.confidence = float(core.get("confidence") or dec.confidence)
            dec.reasoning = f"INTELLIGENCE_CORE_SKIP: {core.get('core_reasoning') or 'skipped'}"
        else:
            dec.action = "approve"
            dec.confidence = float(core.get("confidence") or dec.confidence)
            dec.reasoning = f"INTELLIGENCE_CORE_{final_dec}: {core.get('core_reasoning') or 'approved'}"
            sig.setup_type = str(core.get("strategy_mode") or sig.setup_type)
            entry = float(getattr(sig, "entry_price", 0.0) or 0.0)
            lev = max(1, int(core.get("leverage") or 5))
            sl_roi = float(core.get("sl_roi") or 0.0)
            tp1_roi = float(core.get("tp1_roi") or 0.0)
            if entry > 0 and sl_roi > 0 and tp1_roi > 0:
                levels = compute_roi_levels(
                    entry_price=entry,
                    direction=sig.direction,
                    leverage=lev,
                    sl_roi_pct=sl_roi,
                    tp1_roi_pct=tp1_roi,
                    tp2_roi_pct=max(tp1_roi * 1.35, float(getattr(settings, "tp2_roi_pct", 0.12) or 0.12)),
                )
                sig.stop_loss = float(levels["stop_loss"])
                sig.take_profit_1 = float(levels["take_profit_1"])
                sig.take_profit = float(levels["take_profit_1"])

        try:
            from services.telegram_service import get_telegram_service

            tg = await get_telegram_service()
            await tg.send_intelligence_core_verdict(
                broker=broker,
                symbol=sym,
                market_report=intel_res.get("market_report") or {},
                strategy_report=intel_res.get("strategy_report") or {},
                backtest_report=intel_res.get("backtest_report") or {},
                risk_report=intel_res.get("risk_report") or {},
                core_decision=core,
            )
        except Exception as tg_err:
            logger.debug("Intelligence Core Telegram hint skipped: %s", tg_err)

    return {
        "ai_decisions": updated_decisions,
        "breakout_signals": updated_signals,
    }


def create_breakout_workflow() -> StateGraph:
    """Build the LangGraph StateGraph for the active micro strategy profile."""
    settings = get_settings()
    profile = str(getattr(settings, "micro_strategy_profile", "MICRO_SCALP")).upper()

    if profile == "MICRO_SWING":
        fetch_node = fetch_market_data_node_micro_swing
        evaluate_node = evaluate_breakout_node_micro_swing
        ai_node = ai_gatekeeper_node_micro_swing
        execute_node = execute_trade_node_micro_swing
    else:
        fetch_node = fetch_market_data_node_micro_scalp
        evaluate_node = evaluate_breakout_node_micro_scalp
        ai_node = ai_gatekeeper_node_micro_scalp
        execute_node = execute_trade_node_micro_scalp

    workflow = StateGraph(CoinMonitorState)

    # Add nodes. Keep stable graph node names so existing checkpoints and
    # monitoring integrations continue to work across profile switches.
    workflow.add_node("hourly_scanner", hourly_scanner_node)
    workflow.add_node("fetch_market_data", fetch_node)
    workflow.add_node("evaluate_breakout", evaluate_node)
    workflow.add_node("micro_edge_filter", micro_edge_filter_node)
    workflow.add_node("ai_gatekeeper", ai_node)
    workflow.add_node("trading_intelligence_core", trading_intelligence_core_workflow_node)
    workflow.add_node("execute_trade", execute_node)
    workflow.add_node("agy_pretrade_gate", agy_pretrade_gate_node)
    workflow.add_node("opencode_anomaly", opencode_anomaly_node)
    workflow.add_node("hermes_posttrade_evaluator", hermes_posttrade_evaluator_node)
    # Producer–consumer order queue: the checker pops ``vibte:order_list_queue``
    # (and enforces the 60s hard close) while the producer keeps the queue fed.
    workflow.add_node("position_checker", position_checker_node)
    workflow.add_node("order_list", order_list_node)
    workflow.add_node("manage_positions", manage_positions_node)
    workflow.add_node("strategy_d_session_monitor", strategy_d_session_monitor_node)

    # Define edges
    workflow.set_entry_point("position_checker")
    # Always refill toward MIN_OPEN_POSITIONS (5); only route to monitoring
    # once the book is at or above the floor. The outer run_continuous loop
    # re-enters position_checker every position_checker_loop_interval_seconds.
    workflow.add_conditional_edges(
        "position_checker",
        _route_after_position_checker,
        {
            "scan_and_enter": "order_list",
            "manage_positions": "manage_positions",
        },
    )
    workflow.add_edge("order_list", "hourly_scanner")
    workflow.add_edge("manage_positions", "strategy_d_session_monitor")
    workflow.add_edge("strategy_d_session_monitor", END)

    # Route after hourly scanner
    workflow.add_conditional_edges(
        "hourly_scanner",
        _route_after_hourly_scanner,
        {
            "fetch_market_data": "fetch_market_data",
            "end": END,
        },
    )

    # Fetch market data -> evaluate breakout -> deterministic micro edge filter
    workflow.add_edge("fetch_market_data", "evaluate_breakout")
    workflow.add_edge("evaluate_breakout", "micro_edge_filter")

    # Micro edge filter -> conditional: AI gatekeeper or execute
    workflow.add_conditional_edges(
        "micro_edge_filter",
        should_run_ai_gatekeeper,
        {
            True: "ai_gatekeeper",
            False: "execute_trade",
        },
    )

    # AI gatekeeper -> 5-agent Trading Intelligence Core (LIVE only) -> agy pre-trade gate -> execute trade
    workflow.add_edge("ai_gatekeeper", "trading_intelligence_core")
    workflow.add_edge("trading_intelligence_core", "agy_pretrade_gate")
    workflow.add_edge("agy_pretrade_gate", "execute_trade")

    # Execute trade -> anomaly escalation (opencode) or post-trade evaluation (hermes)
    workflow.add_conditional_edges(
        "execute_trade",
        _route_after_execute_with_anomaly,
        {
            "opencode_anomaly": "opencode_anomaly",
            "hermes_posttrade_evaluator": "hermes_posttrade_evaluator",
        },
    )
    workflow.add_edge("opencode_anomaly", "hermes_posttrade_evaluator")
    workflow.add_edge("hermes_posttrade_evaluator", END)

    return workflow


async def compile_workflow(
    checkpoint_db: str | None = None,
    exit_stack: AsyncExitStack | None = None,
):
    """Compile workflow with SQLite async checkpointing."""
    settings = get_settings()
    db_path = checkpoint_db or settings.checkpoint_db
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    workflow = create_breakout_workflow()

    # Enter AsyncSqliteSaver async context manager
    if exit_stack is None:
        exit_stack = AsyncExitStack()
    checkpointer = await exit_stack.enter_async_context(
        AsyncSqliteSaver.from_conn_string(db_path)
    )

    app = workflow.compile(checkpointer=checkpointer)
    logger.info(f"Workflow compiled with checkpointing: {db_path}")

    return app


async def compile_workflow_memory():
    """Compile workflow with in-memory checkpointer (for testing)."""
    from langgraph.checkpoint.memory import MemorySaver
    
    workflow = create_breakout_workflow()
    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)
    logger.info("Workflow compiled with MemorySaver")
    return app


class BreakoutEngine:
    """High-level engine for running the breakout trading workflow."""
    
    def __init__(self, checkpoint_db: str | None = None, use_memory: bool = False):
        self.checkpoint_db = checkpoint_db
        self.use_memory = use_memory
        self.app = None
        self._exit_stack: AsyncExitStack | None = None
        self._config = {"configurable": {"thread_id": "breakout_main"}}
    
    async def initialize(self):
        """Initialize the compiled workflow."""
        if self.use_memory:
            self.app = await compile_workflow_memory()
        else:
            self._exit_stack = AsyncExitStack()
            self.app = await compile_workflow(self.checkpoint_db, exit_stack=self._exit_stack)
    
    async def run_hourly_scan(self, initial_symbols: list[str] | None = None) -> CoinMonitorState:
        """Run the hourly trending scan and initialize monitoring."""
        settings = get_settings()
        symbols = initial_symbols or []
        
        if not symbols:
            from services.market_service import get_market_service
            market_service = await get_market_service()
            symbols = await market_service.fetch_top_trending_usdt_pairs(
                limit=settings.top_trending_limit
            )
            skip_scan = False
        else:
            skip_scan = True
        
        initial_state = create_initial_state(
            symbols=symbols,
            active_positions=0,
            equity_usd=10000.0,  # Should come from account service
            skip_hourly_scan=skip_scan,
            is_monitor_cycle=False,
        )
        
        # Run initial scan through workflow
        result = await self.app.ainvoke(initial_state, config=self._config)
        return result
    
    async def run_monitor_cycle(self) -> CoinMonitorState:
        """Run a single monitoring cycle (fetch -> evaluate -> gatekeep -> execute)."""
        if not self.app:
            raise RuntimeError("Engine not initialized. Call initialize() first.")
        
        # Get current state from checkpoint
        current_state = await self.app.aget_state(self._config)
        state = current_state.values if current_state.values else None
        
        if not state:
            # No state, run fresh scan
            return await self.run_hourly_scan()
        
        # Continue from current state (mark as monitor cycle to skip hourly scan)
        state["iteration"] = state.get("iteration", 0) + 1
        state["skip_hourly_scan"] = False
        state["is_monitor_cycle"] = True
        result = await self.app.ainvoke(state, config=self._config)
        return result
    
    async def run_coin_cycle(
        self,
        candidate: Any,
        iteration: int = 1,
    ) -> CoinMonitorState:
        """
        Run a single isolated LangGraph evaluation cycle for one perpetual coin
        using its deterministic persistent thread_id.
        """
        if not self.app:
            raise RuntimeError("Engine not initialized. Call initialize() first.")

        settings = get_settings()
        thread_id = build_coin_thread_id(
            exchange=candidate.exchange,
            perp_symbol=candidate.perp_ccxt,
            timeframe=settings.primary_timeframe,
        )
        cfg = {"configurable": {"thread_id": thread_id}}

        # Restore per-coin cooldown & position history from AsyncSqliteSaver
        prev_vals: dict[str, Any] = {}
        try:
            prev_snapshot = await self.app.aget_state(cfg)
            prev_vals = prev_snapshot.values if prev_snapshot and prev_snapshot.values else {}
        except Exception as cp_err:
            loguru_logger.warning(
                "AsyncSqliteSaver aget_state failed for {tid}: {err}; continuing with fresh state",
                tid=thread_id,
                err=str(cp_err),
            )

        coin_state = create_initial_state(
            symbols=[candidate.perp_ccxt],
            active_positions=prev_vals.get("active_positions", 0),
            equity_usd=prev_vals.get("equity_usd", 10000.0),
            skip_hourly_scan=True,
            is_monitor_cycle=True,
            thread_id=thread_id,
            exchange=candidate.exchange,
            market_type="PERPETUAL",
            market_cap_usd=candidate.market_cap_usd,
        )
        coin_state["iteration"] = iteration
        coin_state["last_webhook_dispatch_ts"] = dict(prev_vals.get("last_webhook_dispatch_ts", {}))
        coin_state["last_breakout_direction"] = dict(prev_vals.get("last_breakout_direction", {}))

        try:
            return await self.app.ainvoke(coin_state, config=cfg)
        except Exception as invoke_err:
            loguru_logger.opt(exception=True).error(
                "LangGraph coin cycle failed for {tid}: {err}",
                tid=thread_id,
                err=str(invoke_err),
            )
            return coin_state

    async def purge_thread_checkpoint(self, thread_id: str) -> None:
        """Clear any stuck per-coin thread_id execution lock in AsyncSqliteSaver / MemorySaver."""
        if not thread_id or not self.app:
            return
        try:
            checkpointer = getattr(self.app, "checkpointer", None)
            if checkpointer is not None:
                adelete = getattr(checkpointer, "adelete_thread", None)
                if callable(adelete):
                    await adelete(thread_id)
                    loguru_logger.info("Purged checkpoint thread_id={tid}", tid=thread_id)
                    return
                conn = getattr(checkpointer, "conn", None)
                if conn is not None:
                    await conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
                    await conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
                    await conn.commit()
                    loguru_logger.info("Purged SQLite checkpoint rows thread_id={tid}", tid=thread_id)
                    return
                storage = getattr(checkpointer, "storage", None)
                if isinstance(storage, dict):
                    storage.pop(thread_id, None)
                    loguru_logger.info("Purged MemorySaver thread_id={tid}", tid=thread_id)
                    return
        except Exception as exc:
            loguru_logger.warning(
                "Failed to purge checkpoint for thread_id={tid}: {err}",
                tid=thread_id,
                err=str(exc),
            )

    async def run_continuous(
        self,
        monitor_interval: int | None = None,
        max_cycles: int | None = None,
    ) -> None:
        """
        Run continuous monitoring with:
          * a fast ~1s cross-broker profit-floor loop (persistent $0.80 high-water mark),
          * live position reconciliation at the start of every cycle (post-SL slot reset),
          * 60s full-market perpetual discovery beyond the local DB whitelist,
          * per-coin isolated LangGraph thread_ids with $500M+ / PERPETUAL guardrails.
        """
        from services.coin_universe_service import CoinUniverseService
        from services.market_service import get_market_service
        from services.position_monitor_service import get_position_monitor
        from services.live_status_service import reset_cycle, write_live_status
        from services.live_position_guardian import get_live_position_guardian
        from services.opportunity_hunter import get_opportunity_hunter
        from services.self_improvement_loop import get_self_improvement_loop
        from services.strategy_brain import get_strategy_brain
        from services.replenishment import (
            ACTIVE_BROKERS,
            ReplenishTracker,
            fetch_live_broker_counts,
            fetch_live_snapshot,
        )

        settings = get_settings()
        interval = (
            monitor_interval
            or getattr(settings, "tick_trigger_interval_seconds", 20)
            or settings.iteration_seconds
        )
        flat_interval = min(settings.flat_rescan_seconds, interval)
        fast_interval = float(getattr(settings, "profit_floor_check_seconds", 1.0) or 1.0)
        semaphore = asyncio.Semaphore(settings.per_coin_max_concurrency)
        universe_service = CoinUniverseService(settings=settings)
        pos_monitor = get_position_monitor()
        replenish = ReplenishTracker(
            min_positions=int(getattr(settings, "min_positions_per_broker", 1) or 1)
        )
        if hasattr(pos_monitor, "set_thread_purge_callback"):
            pos_monitor.set_thread_purge_callback(self.purge_thread_checkpoint)
        cycles = 0
        candidates: list[Any] = []
        universe_ts = 0.0
        prev_open = 0
        stop_event = asyncio.Event()
        brain = get_strategy_brain()
        last_brain_version: int | None = None

        logger.info(
            f"Starting per-coin perpetual monitoring (interval={interval}s, "
            f"flat_rescan={flat_interval}s, universe_refresh={settings.universe_refresh_seconds}s, "
            f"profit_floor_tick={fast_interval}s, min_market_cap=${settings.min_market_cap_usd:,.0f}, "
            f"concurrency={settings.per_coin_max_concurrency})"
        )

        async def _eval_bounded(cand: Any, cycle_num: int) -> None:
            async with semaphore:
                try:
                    await self.run_coin_cycle(cand, iteration=cycle_num)
                except Exception as exc:
                    logger.error(f"Per-coin cycle error ({cand.perp_ticker} on {cand.exchange}): {exc}")

        async def _fast_profit_floor_loop() -> None:
            """Every ~1s: sync live positions and enforce the persistent $0.80 floor."""
            while not stop_event.is_set():
                try:
                    ms = await get_market_service()
                    sync = await pos_monitor.sync_live_positions(ms)
                    live_counts = await fetch_live_broker_counts(settings)
                    replenish.observe(
                        list(pos_monitor.active_positions.values()),
                        live_counts=live_counts,
                    )
                    await pos_monitor.monitor_profit_floor(
                        ms, live_positions=sync.get("positions")
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(f"Fast profit-floor tick error: {exc}")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=max(0.25, fast_interval))
                except asyncio.TimeoutError:
                    continue

        fast_task = asyncio.create_task(_fast_profit_floor_loop(), name="profit-floor-1s")

        async def _strategy_d_session_loop() -> None:
            """Every 1s: Strategy D adaptive session loop (only when adaptive checker enabled)."""
            if not bool(getattr(settings, "adaptive_position_checker_enabled", False)):
                return
            from services.live_position_guardian import ReceiverGateway
            from services.strategy_d_exit_advisor import StrategyDExitAdvisor
            from services.strategy_d_session_manager import get_strategy_d_session_manager

            mgr = get_strategy_d_session_manager()
            gw = ReceiverGateway(settings=settings)
            advisor = StrategyDExitAdvisor(settings=settings)
            reconciled = False
            try:
                while not stop_event.is_set():
                    try:
                        live_pos: list[dict[str, Any]] | None = None
                        try:
                            live_pos = list(await gw.list_live_positions())
                        except Exception as fetch_exc:
                            if not reconciled:
                                logger.warning(
                                    "STRATEGY_D_STARTUP_RECONCILE_RETRY | %s", fetch_exc
                                )

                        if not reconciled and live_pos is not None:
                            summary = mgr.reconcile_on_startup(live_pos)
                            reconciled = True
                            logger.info(
                                "STRATEGY_D_STARTUP_RECONCILED | active=%d adopted=%d closed=%d",
                                summary["active"],
                                summary["adopted"],
                                summary["closed"],
                            )

                        active = [
                            s for s in mgr.list_active_sessions() if s.get("session_id")
                        ]
                        base_state = create_initial_state([])
                        for sess in active:
                            await strategy_d_position_session_node(
                                base_state,
                                session_id=str(sess["session_id"]),
                                gateway=gw,
                                advisor=advisor,
                                live_positions=live_pos,
                            )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(f"Strategy D 1s session monitor error: {exc}")
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
            finally:
                await gw.close()

        sd_session_task = asyncio.create_task(
            _strategy_d_session_loop(), name="strategy-d-session-monitor"
        )

        # Always-on live position guardian (3s anti-stop-hunt / regime-flip /
        # profit-lock sub-agent). It reads live positions from the receiver and
        # executes native reduce-only SL/TP updates there, so it takes effect
        # without restarting either container.
        guardian = None
        hunter = None
        self_improver = None
        strategy_evolver = None
        micro_runner = None
        demo_lab = None
        master_controller = None
        status_heartbeat = None
        if str(os.getenv("LIVE_GUARDIAN_ENABLED", "true")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            try:
                guardian_market = await get_market_service()
                guardian_tg = None
                try:
                    from services.telegram_service import get_telegram_service

                    guardian_tg = await get_telegram_service()
                except Exception:
                    guardian_tg = None
                guardian = await get_live_position_guardian(
                    settings=settings,
                    market_service=guardian_market,
                    telegram_service=guardian_tg,
                )
                await guardian.start()
            except Exception as guardian_err:
                guardian = None
                logger.warning(f"LIVE_GUARDIAN_START_FAILED: {guardian_err}")

        from services.strategy_d_scalper import (
            is_strict_two_strategy_whitelist_enabled,
            is_strategy_d_exclusive_enabled,
        )
        from services.strategy_brain_db import get_strategy_brain_db

        exclusive_d = is_strategy_d_exclusive_enabled(settings)
        strict_two = is_strict_two_strategy_whitelist_enabled(settings)
        if exclusive_d:
            try:
                lock_summary = get_strategy_brain_db().enforce_strategy_d_exclusive()
                logger.info(
                    f"STRATEGY_D_EXCLUSIVE_LOCKED | control=SINGLE_ACTIVE | "
                    f"active={lock_summary.get('active_strategy_id')} | stopped={lock_summary.get('stopped_count')}"
                )
            except Exception as lock_err:
                logger.warning(f"STRATEGY_D_EXCLUSIVE_LOCK_FAILED: {lock_err}")
        elif strict_two:
            try:
                two_summary = get_strategy_brain_db().enforce_two_core_strategies()
                logger.info(
                    f"TWO_CORE_STRATEGIES_BOOT | mode={two_summary.get('execution_mode')} | "
                    f"active={','.join(two_summary.get('activated') or [])} | "
                    f"stopped={two_summary.get('stopped_count')}"
                )
            except Exception as two_err:
                logger.warning(f"TWO_CORE_STRATEGIES_BOOT_FAILED: {two_err}")
        else:
            try:
                five_summary = get_strategy_brain_db().activate_all_five_parallel_strategies()
                logger.info(
                    f"PARALLEL_FIVE_STRATEGIES_BOOT | mode={five_summary.get('execution_mode')} | "
                    f"active={','.join(five_summary.get('activated') or [])}"
                )
            except Exception as act_err:
                logger.warning(f"PARALLEL_FIVE_STRATEGIES_BOOT_FAILED: {act_err}")

        # Always-on multi-regime opportunity hunter. It owns its own 15s loop
        # and 30s watchdog, so a stalled scan can never freeze entry discovery.
        if exclusive_d:
            logger.info("OPPORTUNITY_HUNTER_DISABLED | strategy_d_exclusive=True")
        elif str(os.getenv("HUNTER_ENABLED", "true")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            try:
                hunter_market = await get_market_service()
                hunter_tg = None
                try:
                    from services.telegram_service import get_telegram_service

                    hunter_tg = await get_telegram_service()
                except Exception:
                    hunter_tg = None
                hunter = await get_opportunity_hunter(
                    settings=settings,
                    market_service=hunter_market,
                    telegram_service=hunter_tg,
                )
                await hunter.start()
            except Exception as hunter_err:
                hunter = None
                logger.warning(f"OPPORTUNITY_HUNTER_START_FAILED: {hunter_err}")

        # Zero-idle position_checker background loop. It runs independently of
        # per-coin graph candidates, every 3s, with a 60s LLM audit pass. This
        # is what prevents the book from sitting at 0 when the scanner rejects
        # every coin with no_qualifying_setup_on_live_candles.
        checker = None
        if bool(getattr(settings, "position_checker_enabled", True)):
            try:
                from services.position_checker import get_position_checker

                checker = get_position_checker(settings=settings, hunter=hunter)
                await checker.start_background(stop_event=stop_event)
                logger.info(
                    "POSITION_CHECKER_BACKGROUND_STARTED | interval=%ss audit=%ss target=%d",
                    getattr(settings, "position_checker_interval_seconds", 3.0),
                    getattr(settings, "position_checker_audit_seconds", 60.0),
                    getattr(settings, "position_checker_target_positions", 6),
                )
            except Exception as checker_err:
                checker = None
                logger.warning(f"POSITION_CHECKER_BACKGROUND_START_FAILED: {checker_err}")

        # Loss-streak triggered DeepSeek strategy evolution: every few minutes it
        # inspects the last 5/10 closed trades and, when a losing window is
        # confirmed, designs and hot-switches a new validated strategy profile.
        # Started before the self-improvement loop because that loop performs a
        # blocking RAG backfill during startup.
        if exclusive_d:
            logger.info("STRATEGY_EVOLUTION_DISABLED | strategy_d_exclusive=True")
        elif bool(getattr(settings, "loss_streak_switcher_enabled", True)):
            try:
                from graph.strategy_evolution_subagent import (
                    get_strategy_evolution_subagent,
                )

                se_market = await get_market_service()
                se_tg = None
                try:
                    from services.telegram_service import get_telegram_service

                    se_tg = await get_telegram_service()
                except Exception:
                    se_tg = None
                strategy_evolver = await get_strategy_evolution_subagent(
                    settings=settings,
                    gateway=getattr(guardian, "gateway", None)
                    or getattr(hunter, "gateway", None),
                    market_service=se_market,
                    telegram_service=se_tg,
                )
                await strategy_evolver.start()
            except Exception as se_err:
                strategy_evolver = None
                logger.warning(f"STRATEGY_EVOLUTION_START_FAILED: {se_err}")

        # 1s/5s micro-scalp feed + deterministic strategy_a/b/c router (no LLM in hot path).
        if exclusive_d:
            logger.info("MICRO_RUNNER_DISABLED | strategy_d_exclusive=True")
        elif bool(getattr(settings, "micro_scalp_enabled", True)):
            try:
                from services.micro_scalp_runner import MicroScalpRunner

                micro_runner = MicroScalpRunner(settings)
                await micro_runner.start()
            except Exception as mr_err:
                micro_runner = None
                logger.warning(f"MICRO_RUNNER_START_FAILED: {mr_err}")

        # Closed-loop self-improvement: immediate startup run, then every 3 min
        # plus an automatic trigger whenever a live position closes.
        if str(os.getenv("SELF_IMPROVEMENT_ENABLED", "true")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            try:
                si_market = await get_market_service()
                si_tg = None
                try:
                    from services.telegram_service import get_telegram_service

                    si_tg = await get_telegram_service()
                except Exception:
                    si_tg = None
                self_improver = await get_self_improvement_loop(
                    settings=settings,
                    market_service=si_market,
                    telegram_service=si_tg,
                )
                await self_improver.start()
            except Exception as si_err:
                self_improver = None
                logger.warning(f"SELF_IMPROVEMENT_START_FAILED: {si_err}")

        # Scheduled & real-time Telegram notifier for newly learned lessons from older trades.
        lesson_notifier = None
        if bool(getattr(settings, "lesson_notifier_enabled", True)):
            try:
                from services.lesson_notifier import get_lesson_notifier
                from services.telegram_service import get_telegram_service

                ln_tg = await get_telegram_service()
                lesson_notifier = get_lesson_notifier(
                    settings=settings,
                    gateway=getattr(guardian, "gateway", None),
                    telegram_service=ln_tg,
                )
                await lesson_notifier.start()
            except Exception as ln_err:
                lesson_notifier = None
                logger.warning(f"LESSON_NOTIFIER_START_FAILED: {ln_err}")

        # 24/7 1:1 Live-Realistic Demo Practice & Qdrant RAG Training Lab.
        if exclusive_d:
            logger.info("DEMO_TRAINING_LAB_DISABLED | strategy_d_exclusive=True")
        elif bool(getattr(settings, "demo_training_lab_enabled", True)):
            try:
                from services.demo_training_lab import get_demo_training_lab

                demo_market = await get_market_service()
                demo_lab = await get_demo_training_lab(
                    settings=settings,
                    market_service=demo_market,
                    universe_service=universe_service,
                )
                await demo_lab.start()
            except Exception as demo_err:
                demo_lab = None
                logger.warning(f"DEMO_TRAINING_LAB_START_FAILED: {demo_err}")

        # Deterministic 15-second Flat-State Master Position Controller:
        # computes dynamic per-broker capacity from free USDT headroom.
        if exclusive_d:
            logger.info("MASTER_CONTROLLER_DISABLED | strategy_d_exclusive=True")
        else:
            try:
                from services.position_controller import MasterPositionController

                master_controller = MasterPositionController(
                    settings=settings,
                    gateway=getattr(guardian, "gateway", None),
                    hunter=hunter,
                    demo_lab=demo_lab,
                    replenish=replenish,
                    tick_seconds=15.0,
                    target_live_slots=10,
                    target_demo_slots=int(getattr(settings, "demo_max_total_open_positions", 6) or 6),
                )
                await master_controller.start()
            except Exception as ctrl_err:
                master_controller = None
                logger.warning(f"MASTER_CONTROLLER_START_FAILED: {ctrl_err}")

        # Periodic non-blocking Telegram Status Heartbeat (15-30m pulse).
        if bool(getattr(settings, "telegram_heartbeat_enabled", True)):
            try:
                from services.status_heartbeat import StatusHeartbeatService
                from services.telegram_service import get_telegram_service

                hb_tg = await get_telegram_service()
                status_heartbeat = StatusHeartbeatService(
                    settings=settings,
                    telegram_service=hb_tg,
                    monitored_coins_provider=lambda: len(candidates),
                )
                await status_heartbeat.start()
            except Exception as hb_err:
                status_heartbeat = None
                logger.warning(f"STATUS_HEARTBEAT_START_FAILED: {hb_err}")

        async def _write_status(
            cycle_num: int,
            market_service: Any,
            demo_counts: dict[str, int],
            live_counts: dict[str, int],
            live_snapshot: dict[str, Any],
            short_brokers: list[str],
        ) -> None:
            """Render logs/live_bot_status.txt with positions, balances and decisions."""
            positions: list[dict[str, Any]] = []
            for pos in list(pos_monitor.active_positions.values()):
                positions.append(
                    {
                        "broker": getattr(pos, "exchange", ""),
                        "symbol": getattr(pos, "perp_ticker", "") or getattr(pos, "symbol", ""),
                        "side": getattr(pos, "direction", ""),
                        "entry": getattr(pos, "entry_price", 0.0),
                        "qty": getattr(pos, "remaining_qty", 0.0),
                        "stop_loss": getattr(pos, "stop_loss", 0.0),
                        "tp1": getattr(pos, "tp1", 0.0),
                        "tp2": getattr(pos, "tp2", 0.0),
                        "unrealized_pnl": getattr(pos, "last_pnl_usdt", None),
                        "leverage": getattr(pos, "leverage", settings.target_leverage),
                        "mode": "DEMO" if (settings.demo_only or settings.exchange_sandbox) else "LIVE",
                    }
                )
            for broker, rows in (live_snapshot.get("positions") or {}).items():
                for row in rows or []:
                    entry = float(row.get("entry_price") or 0.0)
                    side = str(row.get("side") or "").lower()
                    lev = float(row.get("leverage") or settings.target_leverage or 5)
                    tp1 = float(row.get("take_profit") or 0.0)
                    tp2 = 0.0
                    try:
                        levels = compute_roi_levels(
                            entry,
                            side or "short",
                            lev,
                            sl_roi_pct=settings.sl_roi_pct,
                            tp1_roi_pct=settings.tp1_roi_pct,
                            tp2_roi_pct=0.0,
                        )
                        tp2 = levels.tp2
                        if tp1 <= 0:
                            tp1 = levels.tp1
                    except Exception:
                        pass
                    positions.append(
                        {
                            "broker": broker,
                            "symbol": row.get("symbol"),
                            "side": side,
                            "entry": entry,
                            "qty": row.get("qty"),
                            "stop_loss": row.get("stop_loss"),
                            "tp1": tp1,
                            "tp2": tp2,
                            "unrealized_pnl": row.get("unrealized_pnl"),
                            "leverage": lev,
                            "mode": "LIVE",
                        }
                    )

            counts: dict[str, dict[str, int]] = {}
            for broker in ACTIVE_BROKERS:
                demo_n = int(demo_counts.get(broker, 0) or 0)
                live_n = int(live_counts.get(broker, 0) or 0)
                counts[broker] = {"demo": demo_n, "live": live_n, "total": demo_n + live_n}

            balances: dict[str, dict[str, Any]] = {}
            live_balances = live_snapshot.get("balances") or {}
            for broker in ACTIVE_BROKERS:
                live_bal = live_balances.get(broker) or {}
                if live_bal:
                    balances[broker] = {**live_bal, "mode": "LIVE"}
                    continue
                avail = None
                try:
                    if market_service is not None:
                        avail = await asyncio.wait_for(
                            market_service.fetch_account_balance_usdt(broker),
                            timeout=2.0,
                        )
                except Exception:
                    avail = None
                balances[broker] = {
                    "available": avail,
                    "equity": avail,
                    "used_margin": None,
                    "mode": "DEMO" if (settings.demo_only or settings.exchange_sandbox) else "ENGINE",
                }

            write_live_status(
                open_positions=positions,
                balances=balances,
                counts=counts,
                max_positions=int(settings.max_concurrent_positions),
                short_brokers=short_brokers,
                engine_mode=(
                    "DEMO market data + LIVE broker webhooks"
                    if (settings.demo_only or settings.exchange_sandbox)
                    else "LIVE"
                ),
                deepseek_model=settings.deepseek_model,
                note=(
                    f"cycle={cycle_num}; live entry floor is $5 margin / $25 notional at 5x. "
                    "A broker with insufficient live headroom will reject the order."
                ),
            )

        try:
            while cycles < (max_cycles or float('inf')):
                cycles += 1
                if not exclusive_d:
                    reset_cycle()
                cycle_started = time.monotonic()
                # CENTRAL STRATEGY BRAIN: force a hot-reload read every cycle.
                # Routine tuning of data/brain_policy.json applies on the next
                # tick without a restart or code edit.
                try:
                    brain_snapshot = brain.snapshot()
                    brain_version = int(brain_snapshot.get("version") or 1)
                    if last_brain_version != brain_version or cycles == 1 or cycles % 20 == 0:
                        logger.info(
                            "BRAIN_POLICY_ACTIVE | version=%s | path=%s | modes=%s | weak_sessions=%s",
                            brain_version,
                            brain_snapshot.get("policy_path"),
                            brain_snapshot.get("strategy_modes"),
                            (brain_snapshot.get("performance") or {}).get("weak_sessions"),
                        )
                        last_brain_version = brain_version
                except Exception as brain_err:
                    logger.warning(f"StrategyBrain cycle read failed: {brain_err}")
                short_brokers: list[str] = []
                market_service: Any = None
                live_snapshot: dict[str, Any] = {}
                demo_counts: dict[str, int] = {}
                live_counts: dict[str, int] = {}
                try:
                    market_service = await get_market_service()
                    # 1. Reconcile live positions on all brokers at cycle start.
                    #    Vanished positions are purged immediately (post-SL reset).
                    sync_info = await pos_monitor.sync_live_positions(market_service)
                    live_snapshot = await fetch_live_snapshot(settings)
                    live_counts = {
                        broker: int((live_snapshot.get("counts") or {}).get(broker, 0) or 0)
                        for broker in ACTIVE_BROKERS
                    }
                    if not live_snapshot:
                        live_counts = await fetch_live_broker_counts(settings)
                    demo_counts, total_counts = replenish.observe(
                        list(pos_monitor.active_positions.values()),
                        live_counts=live_counts,
                    )
                    open_now = sum(total_counts.values())
                    max_pos = settings.max_concurrent_positions
                    short_brokers = replenish.short_brokers(total_counts)
                    # Live execution target: when the receiver snapshot is
                    # available, replenish the *live* per-broker book (demo
                    # slots must not mask a broker with zero live positions).
                    live_short_brokers = short_brokers
                    if live_snapshot.get("counts"):
                        live_short_brokers = [
                            broker
                            for broker in ACTIVE_BROKERS
                            if int(live_counts.get(broker, 0) or 0)
                            < int(getattr(settings, "min_positions_per_broker", 1) or 1)
                        ]
                        short_brokers = live_short_brokers
                    action = (
                        "REPLENISHING"
                        if short_brokers
                        else ("SCANNING_FOR_ENTRY" if open_now < max_pos else "MANAGING_ACTIVE")
                    )
                    failed_brokers = list(sync_info.get("failed_brokers") or [])
                    loguru_logger.info(
                        "TICK_CHECK | Live Open Positions: {count}/{max_pos} | "
                        "per_broker={counts} | below_min={short} | "
                        "broker_read_errors={failed} | Action: {action}",
                        count=open_now,
                        max_pos=max_pos,
                        counts=total_counts,
                        short=short_brokers or "none",
                        failed=failed_brokers or "none",
                        action=action,
                    )
                    if open_now == 0 and failed_brokers:
                        # Police alert: flat is not the same as healthy. Without
                        # readable broker state no entry can be verified/placed.
                        loguru_logger.warning(
                            "POLICE_ALERT | flat_state_with_broker_read_errors | "
                            "brokers={failed} | positions=0 | entries will fail until "
                            "credentials/connectivity are restored",
                            failed=",".join(failed_brokers),
                        )
                    if sync_info.get("purged") or open_now < prev_open:
                        logger.warning(
                            f"POSITION_CLOSED_REPLENISH | state_reset {prev_open}->{open_now} "
                            f"purged={sync_info.get('purged', 0)}; immediate rescan"
                        )
                        universe_ts = 0.0
                    prev_open = open_now

                    # 1b. Slow 5m reversal/trailing pass (fast loop handles the $0.80 floor).
                    await pos_monitor.check_open_positions(market_service)

                    # 2. Refresh the merged DB + live full-market universe on a short TTL
                    #    and fan out legacy per-coin LangGraph scans (disabled under Strategy D exclusive).
                    if exclusive_d:
                        candidates = []
                    else:
                        now = time.monotonic()
                        if not candidates or now - universe_ts >= settings.universe_refresh_seconds:
                            candidates = await universe_service.get_eligible_perpetual_coins(
                                exchanges=market_service._exchanges,
                                market_service=market_service,
                            )
                            universe_ts = now
                            if candidates:
                                from collections import Counter
                                broker_counts = Counter(
                                    str(getattr(c, "exchange", "?")).lower() for c in candidates
                                )
                                logger.info(
                                    f"Cycle {cycles}: universe refreshed -> {len(candidates)} eligible "
                                    f"PERPETUAL coins brokers={dict(broker_counts)} "
                                    f"(>${settings.min_market_cap_usd:,.0f} cap or live-verified)"
                                )
                            else:
                                logger.warning(
                                    f"Cycle {cycles}: no eligible >${settings.min_market_cap_usd:,.0f} "
                                    f"perpetual coins found"
                                )
                        else:
                            logger.debug(f"Cycle {cycles}: reusing {len(candidates)} cached candidates")

                        # 3. Auto-scan & open whenever any broker/mode is below the
                        #    per-broker minimum (or the global max is not reached).
                        if (open_now < max_pos or short_brokers) and candidates:
                            scan_candidates = candidates
                            if short_brokers:
                                preferred = [
                                    c
                                    for c in candidates
                                    if str(getattr(c, "exchange", "")).lower()
                                    in set(short_brokers)
                                ]
                                if preferred:
                                    scan_candidates = preferred
                            # Stream each candidate through DeepSeek + webhook as
                            # soon as that coin's scan finishes; never wait for the
                            # slowest ticker before dispatching a valid entry.
                            stream_tasks = [
                                asyncio.create_task(_eval_bounded(c, cycles))
                                for c in scan_candidates
                            ]
                            for completed in asyncio.as_completed(stream_tasks):
                                try:
                                    await completed
                                except asyncio.CancelledError:
                                    raise
                                except Exception as exc:
                                    logger.error(f"Streaming candidate error: {exc}")
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    loguru_logger.opt(exception=True).error(
                        "WATCHDOG_TICK_ERROR | cycle={cycle} error={err}",
                        cycle=cycles,
                        err=str(e),
                    )
                    logger.error(f"Monitor cycle {cycles} error: {e}")
                    universe_ts = 0.0  # force universe retry next loop

                elapsed = time.monotonic() - cycle_started
                open_count = sum(int(v) for v in replenish.last_counts.values())
                try:
                    write_heartbeat()
                except Exception as hb_err:
                    loguru_logger.warning("Heartbeat write error: {err}", err=str(hb_err))
                logger.info(
                    f"Cycle {cycles} done in {elapsed:.1f}s "
                    f"({len(candidates)} coins, {open_count} open)"
                )
                try:
                    await _write_status(
                        cycles,
                        market_service,
                        demo_counts,
                        live_counts,
                        live_snapshot,
                        short_brokers,
                    )
                except Exception as status_err:
                    logger.warning(f"live_bot_status write failed: {status_err}")

                if cycles >= (max_cycles or float('inf')):
                    break

                # Fast cadence until all slots are filled; normal cadence
                # once the portfolio is at MAX_CONCURRENT_POSITIONS.
                try:
                    if open_count < settings.max_concurrent_positions or short_brokers:
                        sleep_for = flat_interval
                    else:
                        sleep_for = interval
                    woken = await replenish.wait_for_replenish(
                        max(0.0, sleep_for - elapsed)
                    )
                    if woken:
                        loguru_logger.warning(
                            "POSITION_CLOSED_REPLENISH | immediate tick wake; scanning active tickers"
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as sleep_err:
                    loguru_logger.warning("Tick sleep error: {err}", err=str(sleep_err))
        finally:
            stop_event.set()
            fast_task.cancel()
            await asyncio.gather(fast_task, return_exceptions=True)
            sd_session_task.cancel()
            await asyncio.gather(sd_session_task, return_exceptions=True)
            if guardian is not None:
                try:
                    await guardian.stop()
                except Exception as guardian_stop_err:
                    logger.warning(f"LIVE_GUARDIAN_STOP_FAILED: {guardian_stop_err}")
            if hunter is not None:
                try:
                    await hunter.stop()
                except Exception as hunter_stop_err:
                    logger.warning(f"OPPORTUNITY_HUNTER_STOP_FAILED: {hunter_stop_err}")
            if checker is not None:
                try:
                    await checker.stop_background()
                except Exception as checker_stop_err:
                    logger.warning(f"POSITION_CHECKER_STOP_FAILED: {checker_stop_err}")
            if self_improver is not None:
                try:
                    await self_improver.stop()
                except Exception as si_stop_err:
                    logger.warning(f"SELF_IMPROVEMENT_STOP_FAILED: {si_stop_err}")
            if micro_runner is not None:
                try:
                    await micro_runner.stop()
                except Exception as mr_stop_err:
                    logger.warning(f"MICRO_RUNNER_STOP_FAILED: {mr_stop_err}")
            if strategy_evolver is not None:
                try:
                    await strategy_evolver.stop()
                except Exception as se_stop_err:
                    logger.warning(f"STRATEGY_EVOLUTION_STOP_FAILED: {se_stop_err}")
            if lesson_notifier is not None:
                try:
                    await lesson_notifier.stop()
                except Exception as ln_stop_err:
                    logger.warning(f"LESSON_NOTIFIER_STOP_FAILED: {ln_stop_err}")
            if demo_lab is not None:
                try:
                    await demo_lab.stop()
                except Exception as demo_stop_err:
                    logger.warning(f"DEMO_TRAINING_LAB_STOP_FAILED: {demo_stop_err}")
            if master_controller is not None:
                try:
                    await master_controller.stop()
                except Exception as ctrl_stop_err:
                    logger.warning(f"MASTER_CONTROLLER_STOP_FAILED: {ctrl_stop_err}")
            if status_heartbeat is not None:
                try:
                    await status_heartbeat.stop()
                except Exception as hb_stop_err:
                    logger.warning(f"STATUS_HEARTBEAT_STOP_FAILED: {hb_stop_err}")

        logger.info(f"Continuous monitoring stopped after {cycles} cycles")
    
    async def get_current_state(self) -> CoinMonitorState | None:
        """Get current workflow state."""
        if not self.app:
            return None
        state = await self.app.aget_state(self._config)
        return state.values if state else None
    
    async def update_position_count(self, count: int):
        """Update active position count in state."""
        state = await self.get_current_state()
        if state:
            state["active_positions"] = count
            await self.app.aupdate_state(self._config, state)
    
    async def update_equity(self, equity_usd: float):
        """Update account equity in state."""
        state = await self.get_current_state()
        if state:
            state["equity_usd"] = equity_usd
            await self.app.aupdate_state(self._config, state)
    
    async def stop(self):
        """Stop monitoring and close checkpointer, market, webhook, and Telegram resources."""
        logger.info("Engine stop requested")
        try:
            from services.market_service import close_market_service
            await close_market_service()
        except Exception as e:
            logger.warning(f"Error closing market service: {e}")
        try:
            from services.webhook_service import close_webhook_service
            await close_webhook_service()
        except Exception as e:
            logger.warning(f"Error closing webhook service: {e}")
        try:
            from services.telegram_service import close_telegram_service
            await close_telegram_service()
        except Exception as e:
            logger.warning(f"Error closing telegram service: {e}")
        try:
            from graph.intelligence_core_graph import close_intelligence_core_runner
            await close_intelligence_core_runner()
        except Exception as e:
            logger.warning(f"Error closing intelligence core runner: {e}")
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None


# Factory function
async def create_engine(
    checkpoint_db: str | None = None,
    use_memory: bool = False,
) -> BreakoutEngine:
    """Create and initialize BreakoutEngine."""
    engine = BreakoutEngine(checkpoint_db=checkpoint_db, use_memory=use_memory)
    await engine.initialize()
    return engine