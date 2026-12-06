"""Queue-consuming ``position_checker`` node service (60s lifecycle enforcer).

Pipeline role
-------------
The receiver-side reaper owns the exchange adapters, but this engine node is
the fast **consumer** of ``vibte:order_list_queue`` and the belt-and-suspenders
60-second enforcer:

1. **60s hard close first** — every open position on Binance / Bybit / OKX with
   ``now - opened_at >= MAX_POSITION_HOLD_SECONDS`` is closed at market
   (``reduceOnly`` via the receiver guardian ``EXIT_ON_BOUNCE`` action)
   regardless of PnL, in lockstep with the receiver's 1s reaper.
2. **Instant pop & re-price** — whenever a broker has free slot/headroom, pop
   the top fresh ready order from ``vibte:order_list_queue``, fetch the exact
   live market price at that millisecond, re-anchor ``entry``/``sl``/``tp``
   around the live price using the queued ROI distances, and dispatch the
   Market order immediately (zero price-drift rejections).
3. **Deterministic rotation (Tier 1)** — if an order fails
   (``below_min_notional``, ``insufficient_balance``, ``duplicate_signal_id``,
   ``regime_volume``, symbol-rule rejection), immediately rotate to the next
   eligible liquid symbol / broker with headroom. No LLM wait.
4. **Non-blocking LLM assist (Tier 2)** — only after the deterministic rotation
   fails, DeepSeek receives the exact errors + queue state + balances with a
   hard 4s timeout. Any failure logs ``[LLM_BYPASSED_FALLBACK_CODE]`` and the
   node continues on Tier 1 logic (WAIT / escalate).
5. **A2A escalation (Tier 3)** — after ``N >= 3`` consecutive dispatch failures
   or ``>= 5`` zero-position cycles with available balance, a structured A2A
   task is sent to configured local coding agents so they can patch the root
   cause while the engine keeps trading.

Every cycle writes ``data/position_checker_state.json`` and logs::

    [POSITION_CHECKER] open_count=... llm_recovery=... action=...
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping

from loguru import logger

from config.settings import get_settings
from services.order_list_queue import OrderListQueue
from services.order_utils import f, reprice_signal_to_market

CHECKER_LOG_TAG = "[POSITION_CHECKER]"
BROKERS = ("binance", "bybit", "okx")
HARD_CLOSE_ACTION = "EXIT_ON_BOUNCE"

_LLM_SYSTEM_PROMPT = """You are the position_checker recovery brain for a
low-latency perpetual-futures scalping engine. Deterministic rotation already
failed to open a position from the ready-order queue. You receive the exact
errors, the remaining queue, broker balances and the 60-second hard timeout
context.

Pick ONE safe recovery and answer with STRICT JSON only:
{"action":"OPEN"|"WAIT","symbol":"<TICKER>","root_cause":"<short>",
 "reason":"<short>"}

Rules:
- Only choose a symbol that is present in the remaining queue.
- Prefer liquid symbols that satisfy broker minNotional when the failure was
  below_min_notional (e.g. ETHUSDT, SOLUSDT, XRPUSDT, DOGEUSDT).
- If every failure is a hard safety block (halted, zero balance everywhere,
  empty queue), answer WAIT with the root cause.
- Never propose more than one position."""


def _data_dir() -> Path:
    raw = os.getenv("ENGINE_DATA_DIR", "").strip()
    if raw:
        return Path(raw)
    if Path("/app/data").exists():
        return Path("/app/data")
    return Path(__file__).resolve().parent.parent / "data"


def resolve_position_checker_state_path() -> Path:
    raw = os.getenv("POSITION_CHECKER_STATE_PATH", "").strip()
    if raw:
        return Path(raw)
    return _data_dir() / "position_checker_state.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _parse_llm_json(raw: Any) -> dict[str, Any]:
    text = raw if isinstance(raw, str) else str(getattr(raw, "content", raw) or "")
    text = text.strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _held_seconds(position: Mapping[str, Any], now: float) -> float:
    opened = f(position.get("opened_at"))
    if opened <= 0:
        for key in ("opened_at_ms", "entry_time_ms", "cTime", "createdTime", "updateTime"):
            ms = f(position.get(key))
            if ms > 1_000_000_000:
                opened = ms / 1000.0
                break
    if opened <= 0:
        return 0.0
    return max(0.0, now - opened)


def _open_symbol_set(positions: Iterable[Mapping[str, Any]]) -> set[str]:
    out: set[str] = set()
    for pos in positions:
        sym = str(pos.get("symbol") or pos.get("perp_ticker") or "").upper()
        sym = sym.replace("/USDT:USDT", "USDT").replace("/", "")
        if sym:
            out.add(sym)
    return out


@dataclass
class CheckerResult:
    open_count: int = 0
    closed_60s: int = 0
    status: str = "IDLE"
    action: str = "NONE"
    llm_recovery: str = "not_needed"
    llm_reason: str = ""
    a2a_escalated: bool = False
    opened: list[dict[str, Any]] = field(default_factory=list)
    closed: list[dict[str, Any]] = field(default_factory=list)
    rejections: list[str] = field(default_factory=list)
    queue_depth: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "open_count": self.open_count,
            "closed_60s": self.closed_60s,
            "status": self.status,
            "action": self.action,
            "llm_recovery": self.llm_recovery,
            "llm_reason": self.llm_reason,
            "a2a_escalated": self.a2a_escalated,
            "opened": list(self.opened),
            "closed": list(self.closed[-8:]),
            "rejections": list(self.rejections[-12:]),
            "queue_depth": self.queue_depth,
        }


class PositionChecker:
    """Fast queue consumer + 60s lifecycle enforcer for the trading loop."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: Any | None = None,
        hunter: Any | None = None,
        market_service: Any | None = None,
        queue: OrderListQueue | None = None,
        llm: Any | None = None,
        a2a: Any | None = None,
        state_path: Path | str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway
        self.hunter = hunter
        self._market_service = market_service
        self.queue = queue or OrderListQueue(settings=self.settings)
        self._llm = llm
        self._llm_failed = False
        self.a2a = a2a
        self.state_path = (
            Path(state_path) if state_path else resolve_position_checker_state_path()
        )
        self.clock = clock
        self._lock = asyncio.Lock()
        self._last_entry_ts = 0.0
        self._symbol_ts: dict[str, float] = {}
        self._consecutive_failures = 0
        self._zero_cycles = 0
        self.tick_count = 0
        self.last_result: dict[str, Any] = {}

    # -- dependencies ---------------------------------------------------
    async def _ensure_hunter(self) -> Any | None:
        if self.hunter is not None:
            return self.hunter
        try:
            from services.opportunity_hunter import get_opportunity_hunter

            self.hunter = await get_opportunity_hunter(settings=self.settings)
        except Exception as exc:
            logger.warning("%s hunter unavailable: %s", CHECKER_LOG_TAG, exc)
        return self.hunter

    async def _ensure_market_service(self) -> Any | None:
        if self._market_service is not None:
            return self._market_service
        hunter = await self._ensure_hunter()
        try:
            if hunter is not None:
                self._market_service = await hunter.get_market_service()
            else:
                from services.market_service import get_market_service

                self._market_service = await get_market_service()
        except Exception as exc:
            logger.warning("%s market service unavailable: %s", CHECKER_LOG_TAG, exc)
        return self._market_service

    async def _ensure_gateway(self) -> Any | None:
        if self.gateway is not None:
            return self.gateway
        hunter = await self._ensure_hunter()
        if hunter is not None and getattr(hunter, "gateway", None) is not None:
            self.gateway = hunter.gateway
            return self.gateway
        try:
            from services.live_position_guardian import ReceiverGateway

            self.gateway = ReceiverGateway(self.settings)
        except Exception as exc:
            logger.warning("%s gateway unavailable: %s", CHECKER_LOG_TAG, exc)
        return self.gateway

    async def _ensure_a2a(self) -> Any | None:
        if self.a2a is not None:
            return self.a2a
        try:
            from services.a2a_escalator import get_a2a_escalator

            self.a2a = get_a2a_escalator(settings=self.settings)
        except Exception as exc:
            logger.warning("%s A2A escalator unavailable: %s", CHECKER_LOG_TAG, exc)
        return self.a2a

    def _get_llm(self) -> Any | None:
        if self._llm is not None:
            return self._llm
        if self._llm_failed:
            return None
        api_key = str(getattr(self.settings, "deepseek_api_key", "") or "").strip()
        if not api_key:
            self._llm_failed = True
            return None
        try:
            from services.llm_service import build_chat_model

            self._llm = build_chat_model(
                api_key=api_key,
                api_base=str(getattr(self.settings, "deepseek_api_base", "") or "").strip(),
                model=str(getattr(self.settings, "deepseek_model", "") or "deepseek-chat"),
                max_tokens=600,
                timeout=float(
                    getattr(self.settings, "position_checker_llm_timeout_seconds", 4.0)
                    or 4.0
                ),
            )
        except Exception as exc:
            self._llm_failed = True
            logger.warning("%s DeepSeek init failed: %s", CHECKER_LOG_TAG, exc)
        return self._llm

    # -- live snapshot --------------------------------------------------
    async def _open_positions(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        gateway = await self._ensure_gateway()
        if gateway is None:
            return [], {}
        try:
            rows = await gateway.list_live_positions() or []
        except Exception as exc:
            logger.warning("%s list_live_positions failed: %s", CHECKER_LOG_TAG, exc)
            return [], {}
        positions = [dict(row) for row in rows if f(row.get("qty")) > 0]
        balances = getattr(gateway, "last_balances", None) or {}
        snapshot = getattr(gateway, "last_snapshot", None)
        if not balances and isinstance(snapshot, dict):
            balances = snapshot.get("balances") or {}
        return positions, dict(balances or {})

    @staticmethod
    def _balance_rows(balances: Mapping[str, Any]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for broker in BROKERS:
            bal = balances.get(broker) if isinstance(balances, Mapping) else None
            if not isinstance(bal, Mapping):
                continue
            rows.append(
                {
                    "broker": broker,
                    "available_usdt": round(
                        f(bal.get("available") or bal.get("free") or bal.get("available_usdt")),
                        4,
                    ),
                    "equity_usdt": round(f(bal.get("equity") or bal.get("total")), 4),
                    "used_margin_usdt": round(f(bal.get("used_margin")), 4),
                }
            )
        return rows

    def _broker_counts(self, positions: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        counts = {broker: 0 for broker in BROKERS}
        for pos in positions:
            broker = str(pos.get("broker") or "").strip().lower()
            if broker in counts:
                counts[broker] += 1
        return counts

    # -- Tier 1a: 60-second hard close ----------------------------------
    async def _enforce_60s(
        self, positions: list[dict[str, Any]], result: CheckerResult
    ) -> list[dict[str, Any]]:
        max_hold = max(
            1.0,
            f(getattr(self.settings, "guardian_max_hold_seconds", 60.0), 60.0),
        )
        now = self.clock()
        survivors: list[dict[str, Any]] = []
        gateway = await self._ensure_gateway()
        for pos in positions:
            held = _held_seconds(pos, now)
            sym = str(pos.get("symbol") or "").upper()
            broker = str(pos.get("broker") or "").strip().lower()
            if held < max_hold:
                survivors.append(pos)
                continue
            if gateway is None:
                result.rejections.append(f"close_unavailable_no_gateway:{sym}")
                survivors.append(pos)
                continue
            try:
                from services.live_position_guardian import LivePosition

                live = LivePosition.from_raw(pos)
            except Exception as exc:
                result.rejections.append(f"close_parse_error:{sym}:{exc}")
                survivors.append(pos)
                continue
            close_result: dict[str, Any]
            try:
                close_result = await gateway.apply_action(
                    live,
                    HARD_CLOSE_ACTION,
                    sl_roi_pct=None,
                    reason="position_checker_60s_hard_close",
                )
            except Exception as exc:
                close_result = {"ok": False, "error": str(exc)}
            if close_result.get("ok"):
                result.closed_60s += 1
                result.closed.append(
                    {
                        "symbol": sym,
                        "broker": broker,
                        "side": str(pos.get("side") or ""),
                        "held_sec": round(held, 1),
                    }
                )
                logger.warning(
                    "%s HARD_60S_CLOSE | broker=%s symbol=%s side=%s held=%.1fs",
                    CHECKER_LOG_TAG,
                    broker,
                    sym,
                    pos.get("side"),
                    held,
                )
            else:
                survivors.append(pos)
                result.rejections.append(
                    f"close_failed:{sym}:{close_result.get('error') or 'unknown'}"
                )
                logger.warning(
                    "%s HARD_60S_CLOSE_RETRY_LATER | broker=%s symbol=%s err=%s "
                    "(receiver 1s reaper remains primary closer)",
                    CHECKER_LOG_TAG,
                    broker,
                    sym,
                    close_result.get("error"),
                )
        return survivors

    # -- Tier 1b: queue consumption -------------------------------------
    def _slot_deficit(
        self,
        positions: Iterable[Mapping[str, Any]],
        balances: Mapping[str, Any],
    ) -> dict[str, int]:
        counts = self._broker_counts(positions)
        deficit: dict[str, int] = {}
        hunter = self.hunter
        for broker in BROKERS:
            bal = balances.get(broker) if isinstance(balances, Mapping) else None
            if hunter is not None and hasattr(hunter, "_target_per_broker"):
                try:
                    target = int(hunter._target_per_broker(broker))
                except Exception:
                    target = 1
            else:
                target = 1
            if bal is None and not positions:
                # First cycle without a balance snapshot: keep the first slot
                # open so the engine can always start trading.
                deficit[broker] = 1
                continue
            from services.capacity import BROKER_MARGIN_PROFILE

            minimum = BROKER_MARGIN_PROFILE.get(broker, (3.50, 4.00))[0]
            available = f(
                (bal or {}).get("available")
                or (bal or {}).get("free")
                or (bal or {}).get("equity")
                or (bal or {}).get("total")
            ) if isinstance(bal, Mapping) else 0.0
            if isinstance(bal, Mapping) and available <= 0:
                continue  # broker funded out / unreachable: skip
            deficit[broker] = max(0, target - counts[broker])
        return {k: v for k, v in deficit.items() if v > 0}

    async def _dispatch_order(self, order: Mapping[str, Any]) -> dict[str, Any]:
        hunter = await self._ensure_hunter()
        if hunter is None:
            return {"ok": False, "error": "hunter_unavailable"}
        market_service = await self._ensure_market_service()
        ticker = str(order.get("symbol") or "").strip().upper()
        broker = str(order.get("broker") or "").strip().lower()
        side = str(order.get("side") or "").strip().upper()
        if not ticker or side not in {"LONG", "SHORT"}:
            return {"ok": False, "error": "invalid_queue_order"}

        # Exact live market price at this millisecond.
        live_price = 0.0
        try:
            if market_service is not None:
                live_price = await market_service.fetch_last_price(ticker, broker)
        except Exception as exc:
            logger.warning(
                "%s live_price fetch failed %s: %s", CHECKER_LOG_TAG, ticker, exc
            )
        if live_price <= 0:
            return {"ok": False, "error": "live_price_unavailable"}

        # Rebuild the deterministic signal + market context from the queue.
        try:
            from models.state import BreakoutSignal, MarketData

            signal = BreakoutSignal(**dict(order.get("signal") or {}))
            market_data = MarketData(**dict(order.get("market_data") or {}))
        except Exception as exc:
            return {"ok": False, "error": f"queue_payload_invalid:{exc}"}

        sig_side = "LONG" if str(signal.direction).lower() == "long" else "SHORT"
        if sig_side != side:
            return {"ok": False, "error": "queue_side_mismatch"}

        leverage = max(1.0, f(order.get("leverage"), 5.0) or 5.0)
        try:
            reprice_signal_to_market(
                signal,
                side=sig_side,
                live_price=live_price,
                leverage=leverage,
                sl_roi_pct=f(order.get("sl_roi_pct"), 7.5),
                tp1_roi_pct=f(order.get("tp1_roi_pct"), 8.0),
                tp2_roi_pct=f(order.get("tp2_roi_pct"), 12.0),
            )
        except Exception as exc:
            return {"ok": False, "error": f"reprice_failed:{exc}"}

        candidate = SimpleNamespace(
            perp_ticker=ticker,
            perp_ccxt=str(order.get("perp_ccxt") or ticker),
            exchange=broker,
            market_cap_usd=f(order.get("market_cap_usd")),
        )
        try:
            raw = await hunter._execute_with_retry(
                candidate, signal, market_data, is_flat=True
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if isinstance(raw, dict):
            return raw
        return {"ok": bool(raw)}

    # -- Tier 2: non-blocking LLM assist --------------------------------
    async def _llm_diagnose(
        self,
        *,
        rejections: list[str],
        balances: Mapping[str, Any],
        queue_snapshot: list[dict[str, Any]],
    ) -> dict[str, Any]:
        llm = self._get_llm()
        if llm is None:
            return {"action": "WAIT", "root_cause": "llm_unavailable", "reason": ""}
        payload = {
            "open_positions_count": 0,
            "hard_timeout_seconds": f(
                getattr(self.settings, "guardian_max_hold_seconds", 60.0), 60.0
            ),
            "rejections": rejections[-15:],
            "broker_balances": self._balance_rows(balances),
            "queue": [
                {
                    "symbol": row.get("symbol"),
                    "broker": row.get("broker"),
                    "side": row.get("side"),
                    "strategy": row.get("strategy"),
                    "conviction": row.get("conviction"),
                    "age_sec": row.get("age_sec"),
                }
                for row in queue_snapshot[:12]
            ],
        }
        timeout = max(
            0.25,
            f(
                getattr(self.settings, "position_checker_llm_timeout_seconds", 4.0),
                4.0,
            ),
        )
        try:
            response = await asyncio.wait_for(
                llm.ainvoke(
                    [
                        {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": "RECOVERY_CONTEXT\n"
                            + json.dumps(payload, indent=2, default=str),
                        },
                    ]
                ),
                timeout=timeout,
            )
        except Exception as exc:
            logger.warning(
                "%s [LLM_BYPASSED_FALLBACK_CODE] reason=%s timeout=%.1fs "
                "action=deterministic_wait_continues",
                CHECKER_LOG_TAG,
                type(exc).__name__,
                timeout,
            )
            return {"action": "WAIT", "root_cause": "llm_timeout", "reason": str(exc)}
        parsed = _parse_llm_json(response)
        if not parsed:
            logger.warning(
                "%s [LLM_BYPASSED_FALLBACK_CODE] reason=invalid_json "
                "action=deterministic_wait_continues",
                CHECKER_LOG_TAG,
            )
            return {"action": "WAIT", "root_cause": "llm_unparseable", "reason": ""}
        parsed["action"] = str(parsed.get("action") or "WAIT").strip().upper()
        return parsed

    # -- Tier 3: A2A escalation -----------------------------------------
    async def _maybe_escalate(
        self,
        result: CheckerResult,
        *,
        balances: Mapping[str, Any],
        rejections: list[str],
        queue_depth: int,
        trigger: str,
    ) -> bool:
        fail_threshold = max(
            1,
            int(getattr(self.settings, "position_checker_a2a_failure_threshold", 3) or 3),
        )
        zero_threshold = max(
            1,
            int(getattr(self.settings, "position_checker_a2a_zero_cycle_threshold", 5) or 5),
        )
        funded = any(
            f((bal or {}).get("available") or (bal or {}).get("equity")) > 0
            for bal in (balances.values() if isinstance(balances, Mapping) else [])
            if isinstance(bal, Mapping)
        )
        should = self._consecutive_failures >= fail_threshold or (
            trigger != "flat_ok"
            and self._zero_cycles >= zero_threshold
            and funded
        )
        if not should:
            return False
        a2a = await self._ensure_a2a()
        if a2a is None:
            return False
        context = {
            "error_code": trigger,
            "consecutive_dispatch_failures": self._consecutive_failures,
            "zero_position_cycles": self._zero_cycles,
            "queue_depth": queue_depth,
            "open_positions": result.open_count,
            "broker_balances": self._balance_rows(balances),
            "recent_rejections": rejections[-15:],
            "repo_paths": [
                "/root/breakout_langgraph_engine/services/position_checker.py",
                "/root/breakout_langgraph_engine/services/order_list_producer.py",
                "/root/breakout_langgraph_engine/services/order_list_queue.py",
                "/root/tv-webhook-receiver/core/queue_worker.py",
            ],
            "recent_logs": [f"{CHECKER_LOG_TAG} {row}" for row in rejections[-8:]],
            "action_requested": "diagnose_and_patch_root_cause_engine_keeps_tier1",
        }
        try:
            escalation = await a2a.escalate(context)
        except Exception as exc:
            logger.warning("%s A2A escalate failed: %s", CHECKER_LOG_TAG, exc)
            return False
        sent = int(escalation.get("sent") or 0)
        result.a2a_escalated = sent > 0
        # Reset the counters so a single escalation is not repeated every tick.
        self._consecutive_failures = 0
        self._zero_cycles = 0
        return result.a2a_escalated

    # -- public cycle ---------------------------------------------------
    async def check(self, *, trigger: str = "cycle") -> dict[str, Any]:
        async with self._lock:
            self.tick_count += 1
            result = CheckerResult()
            now = self.clock()
            state_trigger = "flat_ok"
            try:
                positions, balances = await self._open_positions()
                result.open_count = len(positions)

                # 1) 60-second hard close first, regardless of PnL.
                positions = await self._enforce_60s(positions, result)
                result.open_count = len(positions)

                if positions:
                    result.status = "MANAGING_POSITIONS"
                    result.action = "MONITORING"
                    result.llm_recovery = "not_needed"
                    self._zero_cycles = 0
                    state_trigger = "positions_open"
                else:
                    self._zero_cycles += 1
                    await self._consume_queue(result, balances)

                queue_depth = await self.queue.depth(now_ts=now)
                result.queue_depth = queue_depth
                if (
                    result.action in {"WAIT", "ERROR", "NONE"}
                    and self._zero_cycles > 0
                ):
                    await self._maybe_escalate(
                        result,
                        balances=balances,
                        rejections=result.rejections,
                        queue_depth=queue_depth,
                        trigger=state_trigger,
                    )
            except Exception as exc:
                result.status = "ERROR"
                result.action = "ERROR"
                result.llm_recovery = "error"
                result.llm_reason = str(exc)
                self._consecutive_failures += 1
                logger.warning("%s cycle error: %s", CHECKER_LOG_TAG, exc)
                try:
                    await self._maybe_escalate(
                        result,
                        balances={},
                        rejections=[f"pipeline_exception:{exc}"],
                        queue_depth=await self.queue.depth(now_ts=self.clock()),
                        trigger="pipeline_exception",
                    )
                except Exception:
                    pass

            payload = {
                "schema": 1,
                "updated_at_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now)
                ),
                "tick": self.tick_count,
                "trigger": trigger,
                **result.to_dict(),
            }
            self.last_result = payload
            try:
                _atomic_write_json(self.state_path, payload)
            except Exception as exc:
                logger.debug("%s state write failed: %s", CHECKER_LOG_TAG, exc)
            logger.info(
                "%s open_count=%d llm_recovery=%s action=%s status=%s "
                "closed60s=%d queue_depth=%d",
                CHECKER_LOG_TAG,
                result.open_count,
                result.llm_recovery,
                result.action,
                result.status,
                result.closed_60s,
                result.queue_depth,
            )
            return payload

    async def _consume_queue(
        self, result: CheckerResult, balances: Mapping[str, Any]
    ) -> None:
        now = self.clock()
        if not bool(getattr(self.settings, "position_checker_enabled", True)):
            result.status = "DISABLED"
            result.action = "WAIT"
            result.llm_recovery = "disabled"
            return

        cooldown = max(
            0.0,
            f(
                getattr(self.settings, "position_checker_entry_cooldown_seconds", 15.0)
                or 15.0,
            ),
        )
        if now - self._last_entry_ts < cooldown:
            result.status = "COOLDOWN"
            result.action = "WAIT"
            result.llm_recovery = "cooldown"
            return

        if bool(getattr(self.settings, "dry_run", False)):
            result.status = "DRY_RUN"
            result.action = "WOULD_SCAN"
            result.llm_recovery = "dry_run"
            return

        deficit = self._slot_deficit([], balances)
        open_symbols = _open_symbol_set([])
        max_attempts = max(
            1,
            int(
                getattr(self.settings, "position_checker_max_dispatch_attempts", 3) or 3
            ),
        )
        dispatched = 0
        rotations = 0
        for attempt in range(max_attempts):
            popped = await self.queue.pop_top(
                exclude_symbols=open_symbols, now_ts=now
            )
            if popped is None:
                break
            open_symbols.add(str(popped.get("symbol") or "").upper())
            broker = str(popped.get("broker") or "").strip().lower()
            if broker and broker not in deficit:
                result.rejections.append(f"broker_no_headroom:{popped['symbol']}:{broker}")
                rotations += 1
                continue
            dispatch = await self._dispatch_order(popped)
            if dispatch.get("ok"):
                dispatched += 1
                self._last_entry_ts = self.clock()
                self._symbol_ts[str(popped.get("symbol") or "").upper()] = (
                    self._last_entry_ts
                )
                result.opened.append(
                    {
                        "symbol": popped.get("symbol"),
                        "broker": popped.get("broker"),
                        "side": popped.get("side"),
                        "strategy": popped.get("strategy"),
                        "strategy_detail": popped.get("strategy_detail"),
                        "conviction": popped.get("conviction"),
                        "entry": popped.get("entry"),
                        "live_entry": f(dispatch.get("entry_price"), 0.0) or None,
                        "trigger": "queue_market_pop",
                    }
                )
                self._consecutive_failures = 0
                self._zero_cycles = 0
                result.status = "OPENED"
                result.action = "QUEUE_MARKET_ENTRY"
                result.llm_recovery = "not_needed"
                logger.info(
                    "%s QUEUE_MARKET_ENTRY | broker=%s symbol=%s side=%s strategy=%s "
                    "live_entry=%.8f",
                    CHECKER_LOG_TAG,
                    popped.get("broker"),
                    popped.get("symbol"),
                    popped.get("side"),
                    popped.get("strategy"),
                    live_price_hint(dispatch),
                )
                if dispatched >= 1:
                    break
                continue
            err = str(
                dispatch.get("error") or dispatch.get("status") or "unknown"
            )
            result.rejections.append(
                f"dispatch_failed:{broker}:{popped.get('symbol')}:{err}"
            )
            self._consecutive_failures += 1
            rotations += 1
            # Deterministic rotation: continue immediately to the next eligible
            # liquid symbol/broker; no LLM wait inside the rotation loop.

        result.queue_depth = await self.queue.depth(now_ts=now)
        if result.action == "OPENED" or result.opened:
            return

        queue_snapshot = await self.queue.snapshot(now_ts=now)
        if not queue_snapshot and rotations == 0 and not result.rejections:
            result.rejections.append("queue_empty_no_confirmed_setup")
            result.status = "NO_TRADE"
            result.action = "WAIT"
            result.llm_recovery = "queue_empty"
            return

        # Tier 2: non-blocking LLM recovery over the remaining queue.
        decision = await self._llm_diagnose(
            rejections=result.rejections,
            balances=balances,
            queue_snapshot=queue_snapshot,
        )
        result.llm_reason = str(
            decision.get("reason") or decision.get("root_cause") or ""
        )[:400]
        action = str(decision.get("action") or "WAIT").strip().upper()
        if action == "OPEN":
            chosen = str(decision.get("symbol") or "").strip().upper()
            item = next(
                (row for row in queue_snapshot if str(row.get("symbol") or "").upper() == chosen),
                None,
            )
            if item is not None:
                dispatch = await self._dispatch_order(item)
                if dispatch.get("ok"):
                    self._last_entry_ts = self.clock()
                    self._symbol_ts[chosen] = self._last_entry_ts
                    result.opened.append(
                        {
                            "symbol": item.get("symbol"),
                            "broker": item.get("broker"),
                            "side": item.get("side"),
                            "strategy": item.get("strategy"),
                            "trigger": "llm_recovery",
                            "root_cause": decision.get("root_cause"),
                        }
                    )
                    self._consecutive_failures = 0
                    result.status = "OPENED"
                    result.action = "LLM_RECOVERY_ENTRY"
                    result.llm_recovery = str(
                        decision.get("root_cause") or "llm_recovery"
                    )[:120]
                    return
                result.rejections.append(
                    f"llm_dispatch_failed:{chosen}:"
                    f"{dispatch.get('error') or dispatch.get('status') or 'unknown'}"
                )
            else:
                result.rejections.append(
                    f"llm_symbol_not_in_queue:{chosen or 'none'}"
                )

        result.status = "NO_TRADE"
        result.action = "WAIT"
        result.llm_recovery = str(
            decision.get("root_cause") or "deterministic_wait"
        )[:120]


def live_price_hint(dispatch: Mapping[str, Any]) -> float:
    for key in ("entry_price", "live_price", "price"):
        value = f(dispatch.get(key))
        if value > 0:
            return value
    return 0.0


_CHECKER: PositionChecker | None = None


def get_position_checker(
    *,
    settings: Any | None = None,
    gateway: Any | None = None,
    hunter: Any | None = None,
    market_service: Any | None = None,
    queue: OrderListQueue | None = None,
    llm: Any | None = None,
    a2a: Any | None = None,
    state_path: Path | str | None = None,
) -> PositionChecker:
    """Return the process-wide ``position_checker`` singleton."""
    global _CHECKER
    if _CHECKER is None or queue is not None or llm is not None or state_path is not None:
        _CHECKER = PositionChecker(
            settings=settings,
            gateway=gateway,
            hunter=hunter,
            market_service=market_service,
            queue=queue,
            llm=llm,
            a2a=a2a,
            state_path=state_path,
        )
    else:
        if gateway is not None and _CHECKER.gateway is None:
            _CHECKER.gateway = gateway
        if hunter is not None and _CHECKER.hunter is None:
            _CHECKER.hunter = hunter
        if market_service is not None and _CHECKER._market_service is None:
            _CHECKER._market_service = market_service
        if a2a is not None and _CHECKER.a2a is None:
            _CHECKER.a2a = a2a
    return _CHECKER


def reset_position_checker() -> None:
    global _CHECKER
    _CHECKER = None
