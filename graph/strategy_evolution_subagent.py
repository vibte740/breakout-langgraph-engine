"""LangGraph loss-streak & DeepSeek strategy-evolution sub-agent.

The graph is intentionally small and deterministic-first:

    inspect_trade_history_node
        -> loss_window_trigger_node
        -> deepseek_strategy_designer_node   (only when triggered & guardrails pass)
        -> validate_and_persist_node         (register + atomic switch + audit)

``StrategyEvolutionSubAgent`` owns the always-on cadence and delegates each run
to :class:`services.loss_triggered_strategy_switcher.LossTriggeredStrategySwitcher`.
The switcher is also callable directly (tests/CLI) without LangGraph.
"""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import logging
import os
from pathlib import Path
import time
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from config.settings import get_settings
from services.loss_triggered_strategy_switcher import (
    LossTriggerConfig,
    LossTriggeredStrategySwitcher,
    compute_loss_window_metrics,
    evaluate_loss_trigger,
)

logger = logging.getLogger(__name__)

STRATEGY_EVOLUTION_THREAD_ID = "strategy_evolution:global"
DEFAULT_EVOLUTION_INTERVAL_SECONDS = 300.0


class StrategyEvolutionState(TypedDict, total=False):
    run_id: str
    trigger: str
    trades: list[dict[str, Any]]
    metrics: dict[str, Any]
    trigger_result: dict[str, Any]
    regime: dict[str, Any]
    current_strategy: dict[str, Any]
    design: dict[str, Any]
    applied: dict[str, Any]
    result: dict[str, Any]
    errors: list[str]


def create_strategy_evolution_graph(*, switcher: LossTriggeredStrategySwitcher):
    """Build the 4-node strategy-evolution StateGraph."""

    async def inspect_trade_history_node(state: StrategyEvolutionState) -> dict[str, Any]:
        errors = list(state.get("errors") or [])
        try:
            trades = await switcher.read_closed_trades()
        except Exception as exc:
            errors.append(f"read_closed_trades: {exc}")
            trades = []
        metrics = compute_loss_window_metrics(trades)
        switcher.last_metrics = metrics
        return {"trades": trades, "metrics": metrics, "errors": errors}

    async def loss_window_trigger_node(state: StrategyEvolutionState) -> dict[str, Any]:
        metrics = state.get("metrics") or compute_loss_window_metrics(
            state.get("trades") or []
        )
        trigger = evaluate_loss_trigger(metrics, switcher.config)
        state_store = switcher.store.load_state()
        guard = switcher.evaluate_guardrails(
            state_store,
            metrics,
            state.get("trades") or [],
        )
        try:
            switcher.store.save_trigger_reasons(trigger.get("reasons") or [])
        except Exception:
            pass
        return {
            "trigger_result": {
                **trigger,
                "guard": guard,
                "allowed": bool(trigger.get("triggered")) and bool(guard.get("allowed")),
            }
        }

    async def deepseek_strategy_designer_node(
        state: StrategyEvolutionState,
    ) -> dict[str, Any]:
        errors = list(state.get("errors") or [])
        trigger_result = state.get("trigger_result") or {}
        design: dict[str, Any] = {}
        regime: dict[str, Any] = {}
        current_strategy: dict[str, Any] = {}
        try:
            regime = await switcher.collect_market_regime()
            current_strategy = await asyncio.to_thread(
                switcher.brain.get_brain_snapshot
            )
            design = await switcher.design_strategy(
                metrics=state.get("metrics") or {},
                trades=state.get("trades") or [],
                regime=regime,
                current_strategy=current_strategy,
                trigger_reasons=trigger_result.get("reasons") or [],
            )
        except Exception as exc:
            errors.append(f"design_strategy: {exc}")
            logger.exception("STRATEGY_EVOLUTION_DESIGN_FAILED | %s", exc)
        return {
            "regime": regime,
            "current_strategy": current_strategy,
            "design": design,
            "errors": errors,
        }

    async def validate_and_persist_node(state: StrategyEvolutionState) -> dict[str, Any]:
        errors = list(state.get("errors") or [])
        design = state.get("design") or {}
        config = design.get("config") if isinstance(design, dict) else None
        trigger_result = state.get("trigger_result") or {}
        if not isinstance(config, dict) or not config.get("strategy_id"):
            errors.append("validate_and_persist: no generated config")
            return {"errors": errors}
        try:
            applied = await switcher.apply_proposal(
                config=config,
                metrics=state.get("metrics") or {},
                trades=state.get("trades") or [],
                trigger_reasons=trigger_result.get("reasons") or [],
                ai_used=bool(design.get("ai_used")),
                model_used=str(design.get("model_used") or ""),
                errors=list(design.get("errors") or []),
            )
        except Exception as exc:
            errors.append(f"apply_proposal: {exc}")
            logger.exception("STRATEGY_EVOLUTION_PERSIST_FAILED | %s", exc)
            try:
                switcher.store.record_failure(
                    now=switcher.clock(),
                    error=str(exc),
                    cooldown_seconds=switcher.config.cooldown_seconds,
                )
            except Exception:
                pass
            return {"errors": errors}
        return {
            "applied": applied,
            "result": {
                "status": "switched",
                "trigger_result": trigger_result,
                "metrics": state.get("metrics") or {},
                "applied": applied,
                "errors": errors,
            },
            "errors": errors,
        }

    workflow = StateGraph(StrategyEvolutionState)
    workflow.add_node("inspect_trade_history_node", inspect_trade_history_node)
    workflow.add_node("loss_window_trigger_node", loss_window_trigger_node)
    workflow.add_node("deepseek_strategy_designer_node", deepseek_strategy_designer_node)
    workflow.add_node("validate_and_persist_node", validate_and_persist_node)
    workflow.set_entry_point("inspect_trade_history_node")
    workflow.add_edge("inspect_trade_history_node", "loss_window_trigger_node")

    def _route_after_trigger(state: StrategyEvolutionState) -> str:
        trigger_result = state.get("trigger_result") or {}
        return "design" if trigger_result.get("allowed") else "end"

    workflow.add_conditional_edges(
        "loss_window_trigger_node",
        _route_after_trigger,
        {"design": "deepseek_strategy_designer_node", "end": END},
    )

    def _route_after_design(state: StrategyEvolutionState) -> str:
        design = state.get("design") or {}
        config = design.get("config") if isinstance(design, dict) else None
        return "persist" if isinstance(config, dict) and config.get("strategy_id") else "end"

    workflow.add_conditional_edges(
        "deepseek_strategy_designer_node",
        _route_after_design,
        {"persist": "validate_and_persist_node", "end": END},
    )
    workflow.add_edge("validate_and_persist_node", END)
    return workflow


class StrategyEvolutionGraphRunner:
    """Compile/invoke the strategy-evolution graph with a persistent thread id."""

    def __init__(
        self,
        *,
        switcher: LossTriggeredStrategySwitcher,
        use_memory: bool = True,
        checkpoint_db: str | Path | None = None,
    ) -> None:
        self.switcher = switcher
        self.use_memory = use_memory
        self.checkpoint_db = checkpoint_db
        self._app: Any | None = None
        self._exit_stack: AsyncExitStack | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> Any:
        if self._app is not None:
            return self._app
        async with self._lock:
            if self._app is not None:
                return self._app
            workflow = create_strategy_evolution_graph(switcher=self.switcher)
            if self.use_memory:
                self._app = workflow.compile(checkpointer=MemorySaver())
                return self._app
            cfg = self.switcher.settings or get_settings()
            db_path = self.checkpoint_db or getattr(
                cfg,
                "strategy_evolution_checkpoint_db",
                "data/strategy_evolution_checkpoints.sqlite",
            )
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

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
        initial: StrategyEvolutionState = {
            "run_id": f"se-{int(time.time() * 1000)}",
            "trigger": trigger,
            "errors": [],
        }
        result = await app.ainvoke(
            initial,
            config={"configurable": {"thread_id": STRATEGY_EVOLUTION_THREAD_ID}},
        )
        return dict(result or {})


class StrategyEvolutionSubAgent:
    """Always-on sub-agent: inspect the loss window every few minutes."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        switcher: LossTriggeredStrategySwitcher | None = None,
        runner: StrategyEvolutionGraphRunner | None = None,
        interval_seconds: float | None = None,
        use_memory: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.switcher = switcher
        self.runner = runner
        configured = getattr(
            self.settings,
            "loss_streak_switcher_interval_seconds",
            DEFAULT_EVOLUTION_INTERVAL_SECONDS,
        )
        self.interval_seconds = max(
            30.0,
            float(
                interval_seconds
                if interval_seconds is not None
                else (configured or DEFAULT_EVOLUTION_INTERVAL_SECONDS)
            ),
        )
        self.use_memory = use_memory
        self._task: asyncio.Task[Any] | None = None
        self._stop = asyncio.Event()
        self._run_lock = asyncio.Lock()
        self.last_result: dict[str, Any] = {}
        self.last_run_ts = 0.0
        self.run_count = 0

    def _ensure_components(self) -> None:
        if self.switcher is None:
            self.switcher = LossTriggeredStrategySwitcher(settings=self.settings)
        if self.runner is None:
            self.runner = StrategyEvolutionGraphRunner(
                switcher=self.switcher,
                use_memory=self.use_memory,
            )

    async def start(self) -> None:
        from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            logger.info("STRATEGY_EVOLUTION_DISABLED | strategy_d_exclusive=True")
            return
        if self._task is not None and not self._task.done():
            return
        self._ensure_components()
        if self.runner is not None:
            await self.runner.start()
        self._stop.clear()
        self._task = asyncio.create_task(
            self._loop(), name="strategy-evolution-subagent"
        )
        logger.info(
            "STRATEGY_EVOLUTION_START | interval=%.0fs | cooldown=%.0fs | "
            "last5_losses>=%s | last10_losses>=%s | max_switches_24h=%s",
            self.interval_seconds,
            self.switcher.config.cooldown_seconds if self.switcher else 0,
            self.switcher.config.last5_min_losses if self.switcher else 0,
            self.switcher.config.last10_min_losses if self.switcher else 0,
            self.switcher.config.max_switches_24h if self.switcher else 0,
        )

    async def stop(self) -> None:
        self._stop.set()
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self.runner is not None:
            try:
                await self.runner.close()
            except Exception:
                pass
        logger.info("STRATEGY_EVOLUTION_STOP")

    async def run_once(self, trigger: str = "periodic") -> dict[str, Any]:
        from services.strategy_d_scalper import BLOCKED_NON_STRATEGY_D, is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            return {
                "trigger": trigger,
                "skipped": True,
                "reason": BLOCKED_NON_STRATEGY_D,
                "applied": {"applied": False},
                "trigger_result": {"triggered": False},
            }
        async with self._run_lock:
            self._ensure_components()
            try:
                result = await self.runner.run(trigger=trigger)  # type: ignore[union-attr]
                self.last_result = result
                self.last_run_ts = time.time()
                self.run_count += 1
                logger.info(
                    "STRATEGY_EVOLUTION_RUN | trigger=%s | applied=%s | "
                    "triggered=%s | status=%s",
                    trigger,
                    bool((result.get("applied") or {}).get("applied")),
                    bool((result.get("trigger_result") or {}).get("triggered")),
                    (result.get("result") or {}).get("status", "n/a"),
                )
                return result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("STRATEGY_EVOLUTION_RUN_ERROR | %s", exc)
                return {"errors": [str(exc)]}

    async def _loop(self) -> None:
        first = True
        while not self._stop.is_set():
            if first:
                # Give the receiver/gateway a moment to come up after a restart.
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=5.0)
                    break
                except asyncio.TimeoutError:
                    pass
                first = False
            await self.run_once("startup" if self.run_count == 0 else "periodic")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
                break
            except asyncio.TimeoutError:
                continue


_SUBAGENT: StrategyEvolutionSubAgent | None = None


async def get_strategy_evolution_subagent(
    *,
    settings: Any | None = None,
    gateway: Any | None = None,
    market_service: Any | None = None,
    telegram_service: Any | None = None,
    switcher: LossTriggeredStrategySwitcher | None = None,
    interval_seconds: float | None = None,
    use_memory: bool = True,
) -> StrategyEvolutionSubAgent:
    global _SUBAGENT
    if _SUBAGENT is None:
        cfg = settings or get_settings()
        if switcher is None:
            brain_db = None
            try:
                from services.strategy_brain_db import get_strategy_brain_db

                brain_db = get_strategy_brain_db()
            except Exception:
                brain_db = None
            switcher = LossTriggeredStrategySwitcher(
                settings=cfg,
                gateway=gateway,
                market_service=market_service,
                telegram_service=telegram_service,
                brain_db=brain_db,
            )
        _SUBAGENT = StrategyEvolutionSubAgent(
            settings=cfg,
            switcher=switcher,
            interval_seconds=interval_seconds,
            use_memory=use_memory,
        )
    return _SUBAGENT


async def close_strategy_evolution_subagent() -> None:
    global _SUBAGENT
    if _SUBAGENT is not None:
        await _SUBAGENT.stop()
        _SUBAGENT = None


__all__ = [
    "DEFAULT_EVOLUTION_INTERVAL_SECONDS",
    "STRATEGY_EVOLUTION_THREAD_ID",
    "StrategyEvolutionGraphRunner",
    "StrategyEvolutionState",
    "StrategyEvolutionSubAgent",
    "close_strategy_evolution_subagent",
    "create_strategy_evolution_graph",
    "get_strategy_evolution_subagent",
]
