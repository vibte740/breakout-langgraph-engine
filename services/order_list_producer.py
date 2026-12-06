"""Deterministic-first ready-order queue producer (``order_list``).

Tier 1 (default, zero LLM dependency)
-------------------------------------
Every refresh scans the liquid perpetual universe, evaluates candidates through
the existing deterministic OpportunityHunter pipeline (1m/5m/15m EMA, RSI,
momentum, ATR, relative volume ``RVOL >= 1.0`` and spread), pre-sizes a
5x-isolated margin inside the available broker balance, computes ROI-based
SL/TP distances and publishes a ready-to-fire order into
``vibte:order_list_queue``.

Tier 2 (non-blocking LLM assist)
--------------------------------
DeepSeek is asked to re-rank / veto the deterministic shortlist with a strict
4-second timeout.  Any timeout, HTTP error, credit exhaustion or invalid JSON
is logged as ``[LLM_BYPASSED_FALLBACK_CODE]`` and the deterministic order list
continues untouched.  The LLM can never empty the queue.

The producer writes ``data/order_list_state.json`` for telemetry and the
receiver ``/panel/status`` widget.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

from loguru import logger

from config.settings import get_settings
from services.order_list_queue import OrderListQueue, resolve_order_list_state_path
from services.order_utils import confirmed_direction, f

PRODUCER_LOG_TAG = "[ORDER_LIST]"
BROKERS = ("binance", "bybit", "okx")
DEFAULT_PRIORITY_SYMBOLS = (
    "SOLUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "WLDUSDT",
    "STRKUSDT",
    "ZECUSDT",
    "HYPEUSDT",
)
# Conservative venue minimums; the receiver still validates the real exchange
# rule, this only keeps obviously un-fundable orders out of the queue.
BROKER_MIN_NOTIONAL: dict[str, float] = {
    "binance": 5.0,
    "bybit": 5.0,
    "okx": 5.0,
}

_LLM_SYSTEM_PROMPT = """You are the order_list ranking brain for a low-latency
perpetual-futures scalping engine. You receive a shortlist of deterministic
setups that already passed EMA alignment, momentum, RVOL >= 1.0 and spread
checks. Your only job is to re-rank them and optionally veto obvious chop/trap
setups. Never invent symbols.

Answer with STRICT JSON only:
{"rank":["SYMBOL1","SYMBOL2"],"drop":["SYMBOL3"],"reason":"<short>"}

Rules:
- Keep every symbol you do not explicitly drop.
- Prefer clean trend/momentum alignment and strong relative volume.
- Positions are force-closed at 60 seconds: favour immediate, liquid moves.
- If unsure, return an empty drop list and the deterministic order."""


def _data_dir() -> Path:
    raw = os.getenv("ENGINE_DATA_DIR", "").strip()
    if raw:
        return Path(raw)
    if Path("/app/data").exists():
        return Path("/app/data")
    return Path(__file__).resolve().parent.parent / "data"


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


def _model_dump(value: Any) -> dict[str, Any]:
    for attr in ("model_dump", "dict"):
        fn = getattr(value, attr, None)
        if callable(fn):
            try:
                return fn(mode="json")
            except TypeError:
                try:
                    return fn()
                except Exception:
                    continue
            except Exception:
                continue
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _available_usdt(balances: Mapping[str, Any], broker: str) -> float | None:
    bal = balances.get(broker) if isinstance(balances, Mapping) else None
    if not isinstance(bal, Mapping):
        return None
    return f(bal.get("available") or bal.get("free") or bal.get("equity") or bal.get("total"))


def _conviction(ev_score: float, volume_ratio: float) -> float:
    score = 45.0 + f(ev_score) * 8.0 + min(6.0, max(0.0, f(volume_ratio) - 1.0) * 3.0)
    return round(max(1.0, min(99.0, score)), 2)


@dataclass
class ProducerResult:
    status: str = "IDLE"
    llm_status: str = "not_called"
    refreshed: bool = False
    queued: int = 0
    skipped: int = 0
    depth: int = 0
    orders: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "llm_status": self.llm_status,
            "refreshed": self.refreshed,
            "queued": self.queued,
            "skipped": self.skipped,
            "depth": self.depth,
            "orders": list(self.orders[:12]),
            "notes": list(self.notes[-12:]),
        }


class OrderListProducer:
    """Continuously refreshed, deterministic-first ready-order queue."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        hunter: Any | None = None,
        market_service: Any | None = None,
        queue: OrderListQueue | None = None,
        llm: Any | None = None,
        state_path: Path | str | None = None,
        clock=time.time,
    ) -> None:
        self.settings = settings or get_settings()
        self.hunter = hunter
        self._market_service = market_service
        self.queue = queue or OrderListQueue(settings=self.settings)
        self._llm = llm
        self._llm_failed = False
        self.state_path = (
            Path(state_path) if state_path else resolve_order_list_state_path()
        )
        self.clock = clock
        self._lock = asyncio.Lock()
        self._last_refresh_ts = 0.0
        self.refresh_count = 0
        self.last_result: dict[str, Any] = {}

    # -- dependencies ---------------------------------------------------
    async def _ensure_hunter(self) -> Any | None:
        if self.hunter is not None:
            return self.hunter
        try:
            from services.opportunity_hunter import get_opportunity_hunter

            self.hunter = await get_opportunity_hunter(settings=self.settings)
        except Exception as exc:
            logger.warning("%s hunter unavailable: %s", PRODUCER_LOG_TAG, exc)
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
            logger.warning("%s market service unavailable: %s", PRODUCER_LOG_TAG, exc)
        return self._market_service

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
                max_tokens=500,
                timeout=float(getattr(self.settings, "order_list_llm_timeout_seconds", 4.0) or 4.0),
            )
        except Exception as exc:
            self._llm_failed = True
            logger.warning("%s DeepSeek init failed: %s", PRODUCER_LOG_TAG, exc)
        return self._llm

    # -- universe / sizing ---------------------------------------------
    def _priority_symbols(self) -> list[str]:
        raw = str(getattr(self.settings, "order_list_priority_symbols", "") or "")
        items = [part.strip().upper() for part in raw.split(",") if part.strip()]
        return items or list(DEFAULT_PRIORITY_SYMBOLS)

    def _ordered_candidates(self, candidates: Iterable[Any]) -> list[Any]:
        priority = {sym: idx for idx, sym in enumerate(self._priority_symbols())}
        rows = list(candidates)
        rows.sort(
            key=lambda cand: (
                priority.get(str(getattr(cand, "perp_ticker", "") or "").upper(), 999),
                str(getattr(cand, "perp_ticker", "") or ""),
            )
        )
        limit = max(1, int(getattr(self.settings, "order_list_max_candidates", 30) or 30))
        return rows[:limit]

    def _margin_for(self, broker: str, balances: Mapping[str, Any]) -> tuple[float, float]:
        leverage = max(1.0, f(getattr(self.settings, "order_list_leverage", 5) or 5, 5.0))
        minimum = max(0.0, f(getattr(self.settings, "order_list_min_margin_usdt", 2.5) or 2.5))
        maximum = max(minimum, f(getattr(self.settings, "order_list_max_margin_usdt", 10.0) or 10.0))
        min_notional = max(
            BROKER_MIN_NOTIONAL.get(broker, 5.0),
            f(getattr(self.settings, "order_list_min_notional_usdt", 10.0) or 10.0),
        )
        margin = minimum
        available = _available_usdt(balances, broker)
        if available is not None and available > 0:
            from services.capacity import broker_max_slots

            slots = max(
                1,
                broker_max_slots(
                    broker,
                    available,
                    max_total_margin_pct=f(
                        getattr(self.settings, "max_total_margin_pct", 0.85) or 0.85,
                        0.85,
                    ),
                ),
            )
            margin = max(minimum, min(maximum, available * 0.85 / slots))
        margin = max(margin, min_notional / leverage)
        return round(min(maximum, margin), 4), leverage

    # -- LLM assist -----------------------------------------------------
    async def _llm_rerank(
        self, orders: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], str]:
        llm = self._get_llm()
        if llm is None or not orders:
            return orders, "bypassed"
        payload = {
            "setups": [
                {
                    "symbol": o["symbol"],
                    "broker": o["broker"],
                    "side": o["side"],
                    "conviction": o["conviction"],
                    "volume_ratio": o.get("volume_ratio"),
                    "ev_score": o.get("ev_score"),
                    "spread_pct": o.get("spread_pct"),
                }
                for o in orders
            ],
            "hard_timeout_seconds": f(
                getattr(self.settings, "guardian_max_hold_seconds", 60.0), 60.0
            ),
        }
        timeout = max(
            0.25, f(getattr(self.settings, "order_list_llm_timeout_seconds", 4.0) or 4.0, 4.0)
        )
        try:
            response = await asyncio.wait_for(
                llm.ainvoke(
                    [
                        {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": "SHORTLIST\n"
                            + json.dumps(payload, indent=2, default=str),
                        },
                    ]
                ),
                timeout=timeout,
            )
        except Exception as exc:
            logger.warning(
                "%s [LLM_BYPASSED_FALLBACK_CODE] reason=%s timeout=%.1fs "
                "action=deterministic_queue_continues",
                PRODUCER_LOG_TAG,
                type(exc).__name__,
                timeout,
            )
            return orders, "bypassed"

        parsed = _parse_llm_json(response)
        if not parsed:
            logger.warning(
                "%s [LLM_BYPASSED_FALLBACK_CODE] reason=invalid_json "
                "action=deterministic_queue_continues",
                PRODUCER_LOG_TAG,
            )
            return orders, "bypassed"

        by_symbol = {o["symbol"].upper(): o for o in orders}
        drop = {
            str(sym).strip().upper()
            for sym in (parsed.get("drop") or [])
            if str(sym).strip()
        }
        rank = [
            str(sym).strip().upper()
            for sym in (parsed.get("rank") or [])
            if str(sym).strip().upper() in by_symbol
        ]
        kept = [o for o in orders if o["symbol"].upper() not in drop]
        if not kept:
            logger.warning(
                "%s [LLM_BYPASSED_FALLBACK_CODE] reason=llm_dropped_everything "
                "action=deterministic_queue_continues",
                PRODUCER_LOG_TAG,
            )
            return orders, "bypassed"
        rank_index = {sym: idx for idx, sym in enumerate(rank)}
        kept.sort(
            key=lambda o: (
                rank_index.get(o["symbol"].upper(), len(rank)),
                -f(o.get("conviction"), 0.0),
            )
        )
        return kept, "applied"

    # -- publish --------------------------------------------------------
    async def refresh(self, *, force: bool = False) -> dict[str, Any]:
        async with self._lock:
            from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

            now = self.clock()
            result = ProducerResult()
            if is_strategy_d_exclusive_enabled(self.settings) or not bool(getattr(self.settings, "order_list_enabled", True)):
                result.status = "DISABLED"
                result.llm_status = "disabled"
                await self._publish(result, now, trigger="disabled")
                return self.last_result

            min_interval = max(
                0.0, f(getattr(self.settings, "order_list_refresh_seconds", 2.0) or 2.0)
            )
            if not force and (now - self._last_refresh_ts) < min_interval:
                result.status = "THROTTLED"
                result.llm_status = "not_called"
                await self._publish(result, now, trigger="throttled", write=False)
                return self.last_result

            self._last_refresh_ts = now
            self.refresh_count += 1
            try:
                await self._build_and_publish(result, now)
            except Exception as exc:
                result.status = "ERROR"
                result.llm_status = "error"
                result.notes.append(f"producer_error:{exc}")
                logger.warning("%s refresh error: %s", PRODUCER_LOG_TAG, exc)
            await self._publish(result, now, trigger="refresh")
            return self.last_result

    async def _build_and_publish(self, result: ProducerResult, now: float) -> None:
        hunter = await self._ensure_hunter()
        market_service = await self._ensure_market_service()
        if hunter is None:
            result.status = "NO_HUNTER"
            result.notes.append("hunter_unavailable")
            return
        try:
            candidates = list(await hunter._eligible_candidates() or [])
        except Exception as exc:
            result.status = "NO_UNIVERSE"
            result.notes.append(f"universe_unavailable:{exc}")
            return

        scan = self._ordered_candidates(candidates)
        eval_limit = max(
            1, int(getattr(self.settings, "order_list_eval_limit", 16) or 16)
        )
        scan = scan[:eval_limit]
        concurrency = max(
            1, int(getattr(self.settings, "order_list_scan_concurrency", 8) or 8)
        )
        semaphore = asyncio.Semaphore(concurrency)
        balances = getattr(getattr(hunter, "gateway", None), "last_balances", None) or {}
        min_rvol = f(getattr(self.settings, "order_list_min_rvol", 1.0) or 1.0)
        max_spread = f(getattr(self.settings, "order_list_max_spread_pct", 0.003) or 0.003)

        async def _eval(cand: Any) -> Any:
            async with semaphore:
                try:
                    return await hunter.evaluate_candidate(cand, aggressive_flat=True)
                except Exception as exc:
                    result.notes.append(
                        f"evaluate_error:{getattr(cand, 'perp_ticker', '?')}:{exc}"
                    )
                    return None

        evaluated = await asyncio.gather(
            *[_eval(cand) for cand in scan], return_exceptions=True
        )
        orders: list[dict[str, Any]] = []
        for cand, setup in zip(scan, evaluated):
            if isinstance(setup, Exception) or not setup:
                result.skipped += 1
                continue
            try:
                regime, signal, market_data, ev_score = setup
            except Exception:
                result.skipped += 1
                continue
            ticker = str(getattr(cand, "perp_ticker", "") or "").upper()
            broker = str(getattr(cand, "exchange", "") or "").strip().lower()
            if broker not in BROKERS:
                result.skipped += 1
                continue
            side = confirmed_direction(market_data, signal)
            if side is None:
                result.skipped += 1
                result.notes.append(f"direction_not_confirmed:{ticker}")
                continue
            volume_ratio = f(
                getattr(signal, "volume_ratio", 0.0)
                or getattr(market_data, "volume_ratio_15m", 0.0)
            )
            if volume_ratio > 0 and volume_ratio < min_rvol:
                result.skipped += 1
                result.notes.append(f"rvol_below_gate:{ticker}:{volume_ratio:.2f}x")
                continue
            # Prefer the exchange's own ticker feed for the reference price.
            live_price = 0.0
            try:
                if market_service is not None:
                    live_price = await market_service.fetch_last_price(ticker, broker)
            except Exception:
                live_price = 0.0
            reference = live_price or f(getattr(signal, "entry_price", 0.0))
            if reference <= 0:
                result.skipped += 1
                continue
            spread_pct = 0.0
            try:
                if market_service is not None:
                    spread_pct = (
                        await market_service.fetch_spread_pct(ticker, "futures")
                    ) or 0.0
            except Exception:
                spread_pct = 0.0
            if spread_pct > max_spread:
                result.skipped += 1
                result.notes.append(f"spread_gate:{ticker}:{spread_pct:.4f}")
                continue

            margin, leverage = self._margin_for(broker, balances)
            notional = margin * leverage
            min_notional = max(
                BROKER_MIN_NOTIONAL.get(broker, 5.0),
                f(getattr(self.settings, "order_list_min_notional_usdt", 10.0) or 10.0),
            )
            if notional < min_notional:
                result.skipped += 1
                result.notes.append(f"below_min_notional:{ticker}:{notional:.2f}")
                continue

            orders.append(
                {
                    "symbol": ticker,
                    "broker": broker,
                    "side": side,
                    "strategy": str(regime or getattr(signal, "setup_type", "breakout")).upper(),
                    "strategy_detail": (
                        f"{regime}|{getattr(signal, 'setup_type', 'breakout')}|"
                        f"ema15={getattr(market_data, 'bias_15m_trend', 'neutral')}"
                    ),
                    "conviction": _conviction(ev_score, volume_ratio),
                    "ev_score": round(f(ev_score), 4),
                    "volume_ratio": round(f(volume_ratio), 3),
                    "spread_pct": round(f(spread_pct), 5),
                    "entry": round(reference, 8),
                    "margin_usdt": margin,
                    "leverage": leverage,
                    "notional_usdt": round(notional, 4),
                    "sl_roi_pct": f(getattr(self.settings, "order_list_sl_roi_pct", 7.5), 7.5),
                    "tp1_roi_pct": f(getattr(self.settings, "order_list_tp1_roi_pct", 8.0), 8.0),
                    "tp2_roi_pct": f(getattr(self.settings, "order_list_tp2_roi_pct", 12.0), 12.0),
                    "created_at": now,
                    "expires_at": now
                    + max(
                        1.0,
                        f(getattr(self.settings, "order_list_ttl_seconds", 45.0) or 45.0),
                    ),
                    "perp_ccxt": str(
                        getattr(cand, "perp_ccxt", "")
                        or getattr(cand, "perp_ticker", "")
                        or ticker
                    ),
                    "market_cap_usd": f(getattr(cand, "market_cap_usd", 0.0)),
                    "signal": _model_dump(signal),
                    "market_data": _model_dump(market_data),
                }
            )

        # Highest conviction first; the queue itself also sorts.
        orders.sort(key=lambda row: -f(row.get("conviction")))
        orders, llm_status = await self._llm_rerank(orders)
        result.llm_status = llm_status

        await self.queue.clear()
        for order in orders:
            await self.queue.put(order, now_ts=now)
        result.queued = len(orders)
        result.depth = await self.queue.depth(now_ts=now)
        result.orders = await self.queue.snapshot(now_ts=now)
        result.status = "READY" if orders else "EMPTY"
        logger.info(
            "%s refresh=%d queued=%d skipped=%d depth=%d llm=%s "
            "symbols=%s",
            PRODUCER_LOG_TAG,
            self.refresh_count,
            result.queued,
            result.skipped,
            result.depth,
            llm_status,
            ",".join(o["symbol"] for o in orders[:6]) or "-",
        )

    async def _publish(
        self,
        result: ProducerResult,
        now: float,
        *,
        trigger: str,
        write: bool = True,
    ) -> None:
        if not write:
            return
        payload = {
            "schema": 1,
            "updated_at_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now)
            ),
            "queue_key": self.queue.key,
            "refresh": self.refresh_count,
            "trigger": trigger,
            **result.to_dict(),
        }
        self.last_result = payload
        try:
            _atomic_write_json(self.state_path, payload)
        except Exception as exc:
            logger.debug("%s state write failed: %s", PRODUCER_LOG_TAG, exc)


_PRODUCER: OrderListProducer | None = None


def get_order_list_producer(
    *,
    settings: Any | None = None,
    hunter: Any | None = None,
    market_service: Any | None = None,
    queue: OrderListQueue | None = None,
    llm: Any | None = None,
    state_path: Path | str | None = None,
) -> OrderListProducer:
    """Return the process-wide ``order_list`` producer singleton."""
    global _PRODUCER
    if _PRODUCER is None or queue is not None or llm is not None or state_path is not None:
        _PRODUCER = OrderListProducer(
            settings=settings,
            hunter=hunter,
            market_service=market_service,
            queue=queue,
            llm=llm,
            state_path=state_path,
        )
    else:
        if hunter is not None and _PRODUCER.hunter is None:
            _PRODUCER.hunter = hunter
        if market_service is not None and _PRODUCER._market_service is None:
            _PRODUCER._market_service = market_service
    return _PRODUCER


def reset_order_list_producer() -> None:
    global _PRODUCER
    _PRODUCER = None
