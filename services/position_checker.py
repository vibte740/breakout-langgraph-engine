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
import math
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

from loguru import logger

from config.settings import get_settings
from services.lifetime_exit import (
    DEFAULT_TAKER_FEE_PCT,
    PROFIT_LOCK_MIN_NET_PNL_USDT,
    REASON_FAST_PROFIT,
    REASON_MAX_HOLD,
    evaluate_lifetime_exit,
    position_net_pnl_usdt,
)
from services.order_list_queue import OrderListQueue
from services.strategy_d_scalper import is_strategy_d_exclusive_enabled
from services.order_utils import f, reprice_signal_to_market

CHECKER_LOG_TAG = "[POSITION_CHECKER]"
BROKERS = ("binance", "bybit", "okx")
HARD_CLOSE_ACTION = "EXIT_ON_BOUNCE"

# Exchange instrument floors that are materially higher than the global $5
# floor. The receiver validates the real spec; this keeps the direct scanner
# from selecting a symbol whose minNotional cannot fit the available headroom.
HIGH_MIN_NOTIONAL_USDT = {
    "BTCUSDT": 45.0,
    "BTC-USDT-SWAP": 45.0,
    "ETHUSDT": 20.0,
    "ETH-USDT-SWAP": 20.0,
}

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


_LLM_LIVE_SELECT_SYSTEM_PROMPT = """You are the zero-idle live selection brain
for a low-latency perpetual-futures scalping engine. The ready-order queue is
empty, so you receive a live 1m/5m candidate list that already passed:
close vs EMA9/EMA21 alignment, RSI, spread <= 0.15% and RVOL >= 0.70.

Choose the best 3-5 directional setups (LONG or SHORT) that fit the funded
broker headroom and tag each one with its exit lane. Answer with STRICT JSON
only:
{"setups":[{"symbol":"<TICKER>","side":"LONG"|"SHORT",
  "broker":"binance"|"bybit"|"okx","lane":"grab"|"extend",
  "confidence":0.0-1.0,"reason":"<short>"}],"reason":"<short>"}

Lane rules (this decides how the position is managed after entry):
- "grab": choppy/low-ATR/weak setup. Take the first small positive PnL
  (+$0.01 net or +0.01%) and cut immediately if still negative at 5s.
- "extend": clean momentum/ATR expansion. Let it run: TP1 partial at the
  adaptive target (fees + slippage + ATR based), then trail the remainder.

Other rules:
- Only use symbols from the provided candidate list; never invent a symbol.
- Only use a broker whose available balance is >= 2.50 USDT.
- Return at most the requested max_new_setups and never duplicate a symbol.
- Prefer clean EMA alignment, strong RVOL and tight spread.
- If unsure, use "grab" with lower confidence; never return an empty list if
  candidates exist."""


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


def _closed_closes(rows: Iterable[Iterable[Any]], *, skip_last: bool = True) -> list[float]:
    """Return close prices, dropping the still-forming final candle by default."""
    out: list[float] = []
    data = list(rows or [])
    if skip_last:
        data = data[:-1]
    for row in data:
        try:
            close = float(row[4])
        except (IndexError, TypeError, ValueError):
            continue
        if close > 0:
            out.append(close)
    return out


def _closed_volumes(rows: Iterable[Iterable[Any]], *, skip_last: bool = True) -> list[float]:
    out: list[float] = []
    data = list(rows or [])
    if skip_last:
        data = data[:-1]
    for row in data:
        try:
            vol = float(row[5])
        except (IndexError, TypeError, ValueError):
            continue
        if math.isfinite(vol) and vol >= 0:
            out.append(vol)
    return out


def _ema(values: Iterable[float], period: int) -> float:
    seq = [float(v) for v in values if math.isfinite(float(v))]
    if not seq:
        return 0.0
    period = max(1, int(period))
    alpha = 2.0 / (period + 1.0)
    out = seq[0]
    for value in seq[1:]:
        out = alpha * value + (1.0 - alpha) * out
    return out


def _rsi(values: Iterable[float], period: int = 14) -> float:
    seq = [float(v) for v in values if math.isfinite(float(v))]
    period = max(2, int(period))
    if len(seq) <= period:
        return 50.0
    gains = 0.0
    losses = 0.0
    for idx in range(1, period + 1):
        delta = seq[idx] - seq[idx - 1]
        if delta >= 0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period
    for idx in range(period + 1, len(seq)):
        delta = seq[idx] - seq[idx - 1]
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    if avg_loss <= 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _rvol(volumes: Iterable[float], lookback: int = 20) -> float:
    seq = [float(v) for v in volumes if math.isfinite(float(v)) and float(v) >= 0]
    lookback = max(2, int(lookback))
    if len(seq) < 2:
        return 0.0
    current = seq[-1]
    baseline = seq[-(lookback + 1) : -1] or seq[:-1]
    if not baseline:
        return 0.0
    average = sum(baseline) / len(baseline)
    if average <= 0:
        return 0.0
    return current / average


def _position_net_pnl_usdt(pos: Mapping[str, Any], fee_pct: float) -> float | None:
    """Net PnL after round-trip taker fees (+ funding when exposed)."""
    return position_net_pnl_usdt(pos, fee_pct=fee_pct)


def _ticker_from_position(pos: Mapping[str, Any]) -> str:
    sym = str(pos.get("symbol") or pos.get("perp_ticker") or "").upper()
    return sym.replace("/USDT:USDT", "USDT").replace("/", "")


def _base_asset(symbol: Any) -> str:
    raw = str(symbol or "").strip().upper()
    raw = raw.replace("/USDT:USDT", "USDT").replace("-USDT-SWAP", "USDT")
    raw = raw.replace("-USDT", "USDT").replace("/", "")
    if raw.endswith("USDT") and len(raw) > 4:
        return raw[:-4]
    return raw


def _load_market_cap_cache() -> dict[str, float]:
    try:
        cache_path = _data_dir() / "market_cap_cache.json"
        cached = json.loads(cache_path.read_text())
        raw = cached.get("cache") if isinstance(cached, dict) else {}
        return {
            str(k).strip().upper(): float(v)
            for k, v in (raw or {}).items()
            if str(k).strip()
        }
    except Exception:
        return {}


def _market_cap_for(symbol: Any, caps: Mapping[str, float]) -> float:
    base = _base_asset(symbol)
    if not base:
        return 0.0
    return f(caps.get(base))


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
    target_positions: int = 0
    direct_candidates: list[dict[str, Any]] = field(default_factory=list)
    llm_selection: str = "not_called"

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
            "target_positions": self.target_positions,
            "direct_candidates": list(self.direct_candidates[-12:]),
            "llm_selection": self.llm_selection,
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
        webhook_service: Any | None = None,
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
        self._webhook_service = webhook_service
        self.state_path = (
            Path(state_path) if state_path else resolve_position_checker_state_path()
        )
        self.clock = clock
        self._lock = asyncio.Lock()
        self._last_entry_ts = 0.0
        self._symbol_ts: dict[str, float] = {}
        self._consecutive_failures = 0
        self._zero_cycles = 0
        self._last_llm_select_ts = 0.0
        self._last_audit_ts = 0.0
        self._market_warmed = False
        self._live_scan_cache: list[dict[str, Any]] = []
        self._live_scan_cache_ts = 0.0
        self._scan_cursor = 0
        self._hold_log_ts: dict[str, float] = {}
        # Symbols whose direct dispatch was rejected/could not fill. Keeping
        # them out of the next selection lets the scanner rotate to the next
        # candidates instead of retrying the same blocked top-5 every 3s.
        self._direct_reject_ts: dict[str, float] = {}
        self._direct_scan_ts = 0.0
        self._direct_scan_rows: list[dict[str, Any]] = []
        self._peak_net_pnl: dict[str, float] = {}
        self._strategy_d_seen_candles: dict[tuple[str, str], int] = {}
        self._strategy_d_sl_cooldown_ts: dict[str, float] = {}
        self._strategy_d_logged_candles: dict[tuple[str, int], float] = {}
        self._strategy_d_peak_prices: dict[str, float] = {}
        self._strategy_d_shadow_ts: float = 0.0
        self._strategy_d_protect_ts: float = 0.0
        self._exit_locks: dict[str, asyncio.Lock] = {}
        self._adaptive_states: dict[str, Any] = {}
        self._adaptive_shadow_logged: set[tuple[str, str]] = set()
        self.tick_count = 0
        self.last_result: dict[str, Any] = {}
        self._task: asyncio.Task[Any] | None = None
        self._stop_event: asyncio.Event | None = None

    # -- dependencies ---------------------------------------------------
    async def _ensure_hunter(self) -> Any | None:
        if self.hunter is not None:
            return self.hunter
        try:
            from services.opportunity_hunter import get_opportunity_hunter

            self.hunter = await get_opportunity_hunter(settings=self.settings)
        except Exception as exc:
            logger.warning(f"{CHECKER_LOG_TAG} hunter unavailable: {exc}")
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
            logger.warning(f"{CHECKER_LOG_TAG} market service unavailable: {exc}")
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
            logger.warning(f"{CHECKER_LOG_TAG} gateway unavailable: {exc}")
        return self.gateway

    async def _ensure_a2a(self) -> Any | None:
        if self.a2a is not None:
            return self.a2a
        try:
            from services.a2a_escalator import get_a2a_escalator

            self.a2a = get_a2a_escalator(settings=self.settings)
        except Exception as exc:
            logger.warning(f"{CHECKER_LOG_TAG} A2A escalator unavailable: {exc}")
        return self.a2a

    async def _ensure_webhook(self) -> Any | None:
        cached = self._webhook_service
        if cached is not None and (
            not hasattr(cached, "_client")
            or getattr(cached, "_client", None) is not None
        ):
            return cached
        try:
            from services.webhook_service import WebhookService

            # Own client per checker: the process-wide singleton may be bound
            # to another event loop or closed by a prior cycle, which previously
            # surfaced as "WebhookService not initialized" and stalled entries.
            self._webhook_service = WebhookService(settings=self.settings)
            await self._webhook_service.__aenter__()
        except Exception as exc:
            logger.warning(f"{CHECKER_LOG_TAG} webhook service unavailable: {exc}")
        return self._webhook_service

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
            logger.warning(f"{CHECKER_LOG_TAG} DeepSeek init failed: {exc}")
        return self._llm

    # -- live snapshot --------------------------------------------------
    async def _open_positions(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        gateway = await self._ensure_gateway()
        if gateway is None:
            return [], {}
        try:
            rows = await gateway.list_live_positions() or []
        except Exception as exc:
            logger.warning(f"{CHECKER_LOG_TAG} list_live_positions failed: {exc}")
            return [], {}
        positions = [dict(row) for row in rows if f(row.get("qty")) > 0]
        balances = getattr(gateway, "last_balances", None) or {}
        snapshot = getattr(gateway, "last_snapshot", None)
        if not balances and isinstance(snapshot, dict):
            balances = snapshot.get("balances") or {}
        balances = dict(balances or {})
        if not balances:
            market_service = await self._ensure_market_service()
            for broker in BROKERS:
                if market_service is None:
                    break
                try:
                    available = await asyncio.wait_for(
                        market_service.fetch_account_balance_usdt(broker), timeout=2.0
                    )
                except Exception:
                    continue
                if available and available > 0:
                    balances[broker] = {
                        "available": float(available),
                        "equity": float(available),
                    }
        return positions, balances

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

    async def _ensure_strategy_d_exchange_brackets(
        self,
        positions: Sequence[Mapping[str, Any]],
        gateway: Any,
        now: float,
        result: CheckerResult,
    ) -> None:
        """Ensure every Strategy D position has native reduce-only SL + TP.

        Runs on the same 1s-3s checker tick as the session manager. The receiver
        endpoint retries SL/TP three times and emergency-closes on SL failure.
        """
        if gateway is None or now - self._strategy_d_protect_ts < 3.0:
            return
        method = getattr(gateway, "attach_strategy_d_protection", None)
        if not callable(method):
            return
        self._strategy_d_protect_ts = now
        for pos in positions:
            blob = " ".join(
                str(pos.get(k) or "").lower()
                for k in ("strategy", "strategy_id", "strategy_detail", "source", "session_id")
            )
            broker = str(pos.get("broker") or "").strip().lower()
            sym = str(pos.get("symbol") or "").strip().upper()
            side = str(pos.get("side") or "").strip().upper()
            if not broker or not sym or side not in {"LONG", "SHORT"}:
                continue
            is_sd = "strategy_d" in blob
            if not is_sd:
                try:
                    from services.strategy_d_session_manager import (
                        get_strategy_d_session_manager,
                    )

                    is_sd = get_strategy_d_session_manager().has_active_session(
                        broker, sym
                    )
                except Exception:
                    is_sd = False
            if not is_sd:
                continue
            sl = float(pos.get("stop_loss") or pos.get("current_sl") or 0.0)
            tp_count = int(pos.get("tp_count") or 0)
            tp = float(pos.get("take_profit") or 0.0)
            if sl > 0 and (tp_count > 0 or tp > 0):
                continue
            try:
                res = await method(
                    broker=broker,
                    symbol=sym,
                    side=side,
                    mode=str(pos.get("mode") or "live"),
                    reason="position_checker_self_heal",
                )
            except Exception as exc:
                logger.warning(
                    "POSITION_CHECKER_HEAL_FAILED | %s | %s | error=%s",
                    broker, sym, exc,
                )
                continue
            if res.get("closed"):
                result.rejections.append(
                    f"strategy_d_emergency_closed:{sym}:{res.get('reason')}"
                )
                logger.critical(
                    "POSITION_CHECKER_HEALED | %s | %s | EMERGENCY_CLOSE reason=%s",
                    broker, sym, res.get("reason"),
                )
            elif res.get("sl_verified") and res.get("tp_verified"):
                logger.critical(
                    "POSITION_CHECKER_HEALED | %s | %s | Attached Missing SL=%s & TP=%s",
                    broker, sym, res.get("new_sl"), res.get("tp"),
                )
            elif res.get("sl_verified"):
                logger.warning(
                    "POSITION_CHECKER_HEAL_PARTIAL | %s | %s | SL active, TP retry pending",
                    broker, sym,
                )

    # -- Tier 1a: unconditional lifetime + net-PnL exit rule -------------
    async def _enforce_exits(
        self, positions: list[dict[str, Any]], result: CheckerResult
    ) -> list[dict[str, Any]]:
        profit_lock_sec = max(
            1.0,
            f(
                getattr(
                    self.settings,
                    "position_checker_profit_lock_seconds",
                    getattr(self.settings, "guardian_max_hold_seconds", 60.0),
                ),
                60.0,
            ),
        )
        safety_max_sec = max(
            profit_lock_sec,
            f(
                getattr(self.settings, "position_checker_safety_max_seconds", 300.0),
                300.0,
            ),
        )
        fee_pct = max(
            0.0,
            f(
                getattr(
                    self.settings,
                    "position_checker_fee_pct",
                    DEFAULT_TAKER_FEE_PCT,
                ),
                DEFAULT_TAKER_FEE_PCT,
            ),
        )
        min_net_pnl = max(
            0.0,
            f(
                getattr(
                    self.settings,
                    "position_checker_profit_lock_min_net_pnl_usdt",
                    PROFIT_LOCK_MIN_NET_PNL_USDT,
                ),
                PROFIT_LOCK_MIN_NET_PNL_USDT,
            ),
        )
        now = self.clock()
        survivors: list[dict[str, Any]] = []
        gateway = await self._ensure_gateway()
        await self._ensure_strategy_d_exchange_brackets(positions, gateway, now, result)
        for pos in positions:
            held = _held_seconds(pos, now)
            sym = str(pos.get("symbol") or "").upper()
            broker = str(pos.get("broker") or "").strip().lower()
            peak_key = f"{broker}:{sym}:{str(pos.get('side') or '').upper()}"
            strat_blob = " ".join(
                str(pos.get(k) or "").lower()
                for k in ("strategy", "strategy_id", "strategy_detail", "source", "session_id")
            )
            try:
                from services.strategy_d_session_manager import get_strategy_d_session_manager

                _sd_mgr = get_strategy_d_session_manager()
                _sd_owned = _sd_mgr.has_active_session(broker, sym)
            except Exception:
                _sd_owned = False
            if _sd_owned or "strategy_d" in strat_blob:
                # StrategyDSessionManager + tiny_profit own all Strategy D exits.
                survivors.append(pos)
                continue
            elif bool(getattr(self.settings, "adaptive_position_checker_enabled", False)):
                ad_decision, ad_state = await self._evaluate_adaptive_for_position(pos, now)
                if not ad_decision.get("should_close"):
                    survivors.append(pos)
                    continue
                reason = str(ad_decision.get("exit_reason") or "ADAPTIVE_EXIT")
                net_pnl = ad_decision.get("npnl")
                pos_id = ad_state.position_id
                lock = self._exit_locks.setdefault(pos_id, asyncio.Lock())
                async with lock:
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
                    try:
                        close_res = await gateway.apply_action(
                            live, HARD_CLOSE_ACTION, sl_roi_pct=None, reason=reason
                        )
                    except Exception as exc:
                        close_res = {"ok": False, "error": str(exc)}
                    if close_res.get("ok"):
                        # Reconcile actual exchange remaining exposure before marking CLOSED
                        reconciled_rem = await self._reconcile_remaining_qty(broker, sym, str(pos.get("side") or ""))
                        from services.scalping_db import mark_adaptive_position_closed, record_adaptive_exit_audit

                        mark_adaptive_position_closed(pos_id, remaining_qty=reconciled_rem)
                        record_adaptive_exit_audit(
                            ad_decision,
                            broker=broker,
                            symbol=sym,
                            side=str(pos.get("side") or ""),
                            shadow_only=False,
                            reconciled_flat=(reconciled_rem <= 0.0),
                        )
                        if reconciled_rem > 0.0:
                            survivors.append({**pos, "qty": reconciled_rem})
                            continue
                        result.closed_60s += 1
                        result.closed.append(
                            {
                                "symbol": sym,
                                "broker": broker,
                                "side": str(pos.get("side") or ""),
                                "held_sec": round(held, 1),
                                "reason": reason,
                                "net_pnl_usdt": None if net_pnl is None else round(float(net_pnl), 4),
                            }
                        )
                        self._adaptive_states.pop(pos_id, None)
                    else:
                        survivors.append(pos)
                        result.rejections.append(f"adaptive_close_failed:{sym}:{close_res.get('error')}")
                    continue
            else:
                try:
                    ad_decision, _ = await self._evaluate_adaptive_for_position(pos, now)
                    if ad_decision.get("should_close"):
                        s_key = (
                            str(ad_decision.get("position_id") or ""),
                            str(ad_decision.get("exit_reason") or ""),
                        )
                        if s_key not in self._adaptive_shadow_logged:
                            self._adaptive_shadow_logged.add(s_key)
                            from services.scalping_db import record_adaptive_exit_audit

                            record_adaptive_exit_audit(
                                ad_decision,
                                broker=broker,
                                symbol=sym,
                                side=str(pos.get("side") or ""),
                                shadow_only=True,
                                reconciled_flat=False,
                            )
                except Exception:
                    pass
                peak = self._peak_net_pnl.get(peak_key)
                decision = evaluate_lifetime_exit(
                    pos,
                    now=now,
                    fee_pct=fee_pct,
                    profit_lock_seconds=profit_lock_sec,
                    max_hold_seconds=safety_max_sec,
                    min_net_pnl_usdt=min_net_pnl,
                    peak_net_pnl_usdt=peak,
                )
                lifetime = decision.get("lifetime_seconds")
                if lifetime is not None:
                    held = float(lifetime)
                net_pnl = decision.get("net_pnl_usdt")
                new_peak = decision.get("peak_net_pnl_usdt")
                if new_peak is not None:
                    self._peak_net_pnl[peak_key] = float(new_peak)
                if not decision.get("should_close"):
                    if held < profit_lock_sec:
                        survivors.append(pos)
                        continue
                    # Still inside the recovery window: hold until the 300s cap.
                    # Never log this every tick.
                    last_log = self._hold_log_ts.get(f"{broker}:{sym}", 0.0)
                    if now - last_log >= 30.0:
                        self._hold_log_ts[f"{broker}:{sym}"] = now
                        net_txt = "unknown" if net_pnl is None else f"{net_pnl:.4f}"
                        logger.info(
                            f"{CHECKER_LOG_TAG} HOLD_FOR_RECOVERY | broker={broker} "
                            f"symbol={sym} side={pos.get('side')} held={held:.1f}s "
                            f"net_pnl_usdt={net_txt} safety_max={safety_max_sec:.0f}s"
                        )
                    survivors.append(pos)
                    continue
                reason = str(decision.get("reason") or "")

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
                    reason=reason,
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
                        "reason": reason,
                        "net_pnl_usdt": None
                        if net_pnl is None
                        else round(net_pnl, 4),
                    }
                )
                self._hold_log_ts.pop(f"{broker}:{sym}", None)
                self._peak_net_pnl.pop(peak_key, None)
                try:
                    from services.position_locks import clear_position_thread_locks

                    clear_position_thread_locks(broker, sym)
                except Exception as lock_exc:
                    logger.debug(
                        "%s lifetime lock cleanup skipped: %s",
                        CHECKER_LOG_TAG,
                        lock_exc,
                    )
                log_fn = (
                    logger.warning
                    if reason == REASON_FAST_PROFIT
                    else logger.critical
                )
                net_txt = "unknown" if net_pnl is None else f"{net_pnl:+.4f}"
                log_fn(
                    f"LIFETIME_EXIT | {broker} | {sym} | Lifetime={held:.1f}s | "
                    f"NetPnL={net_txt} USDT | Reason={reason}"
                )
            else:
                survivors.append(pos)
                result.rejections.append(
                    f"close_failed:{sym}:{close_result.get('error') or 'unknown'}"
                )
                logger.warning(
                    f"{CHECKER_LOG_TAG} LIFETIME_CLOSE_RETRY_LATER | broker={broker} "
                    f"symbol={sym} reason={reason} err={close_result.get('error')} "
                    f"(receiver 1s reaper remains primary closer)"
                )
        return survivors

    async def _reconcile_remaining_qty(self, broker: str, symbol: str, side: str) -> float:
        """Query live open positions after close to confirm zero remaining exposure."""
        try:
            positions, _ = await self._open_positions()
            for row in positions:
                if (
                    str(row.get("broker") or "").strip().lower() == broker
                    and str(row.get("symbol") or "").strip().upper() == symbol
                    and str(row.get("side") or "").strip().upper() == side.strip().upper()
                ):
                    return abs(f(row.get("qty") or row.get("size") or row.get("contracts")))
        except Exception:
            return 0.0
        return 0.0

    async def _evaluate_adaptive_for_position(
        self, pos: Mapping[str, Any], now: float
    ) -> tuple[dict[str, Any], Any]:
        """Evaluate one open position with the Adaptive Net-Profit engine and persist state."""
        from services.adaptive_position_checker import (
            PositionRuntimeState,
            adaptive_config_from_settings,
            build_position_id,
            evaluate_adaptive_exit,
        )
        from services.scalping_db import (
            load_adaptive_position_state,
            upsert_adaptive_position_state,
        )

        cfg = adaptive_config_from_settings(self.settings)
        held = _held_seconds(pos, now)
        opened_at = now - held if held > 0 else now
        sym = str(pos.get("symbol") or "").strip().upper()
        broker = str(pos.get("broker") or "").strip().lower()
        mode = str(pos.get("mode") or pos.get("account_mode") or "live").strip().lower()
        side = "LONG" if str(pos.get("side") or "").strip().upper() in {"LONG", "BUY"} else "SHORT"
        entry_px = f(pos.get("entry_price") or pos.get("avg_price"))
        qty_val = abs(f(pos.get("qty") or pos.get("size") or pos.get("contracts")))
        pos_id = build_position_id(pos, opened_at=opened_at)

        st = self._adaptive_states.get(pos_id)
        if st is None:
            saved = load_adaptive_position_state(pos_id)
            if saved is not None:
                st = PositionRuntimeState(
                    position_id=pos_id,
                    broker=str(saved.get("broker") or broker),
                    mode=str(saved.get("mode") or mode),
                    symbol=str(saved.get("symbol") or sym),
                    side=str(saved.get("side") or side),
                    opened_at=float(saved.get("opened_at") or opened_at),
                    entry_price=float(saved.get("entry_price") or entry_px),
                    initial_qty=float(saved.get("initial_qty") or qty_val),
                    remaining_qty=qty_val,
                    peak_npnl=float(saved.get("peak_npnl") or 0.0),
                    profit_floor=saved.get("profit_floor"),
                    mfe_usdt=float(saved.get("mfe_usdt") or 0.0),
                    mae_usdt=float(saved.get("mae_usdt") or 0.0),
                    state=str(saved.get("state") or "OPEN"),
                    exit_request_id=str(saved.get("exit_request_id") or ""),
                    last_npnl=saved.get("last_npnl"),
                    last_updated_ts=float(saved.get("last_updated_ts") or now),
                )
            else:
                st = PositionRuntimeState(
                    position_id=pos_id,
                    broker=broker,
                    mode=mode,
                    symbol=sym,
                    side=side,
                    opened_at=opened_at,
                    entry_price=entry_px,
                    initial_qty=qty_val,
                    remaining_qty=qty_val,
                )

        bid: float | None = None
        ask: float | None = None
        q_ts: float | None = None
        rows_1m: list[Any] | None = None
        try:
            ms = await self._ensure_market_service()
            if ms is not None:
                tob, rows_1m = await asyncio.gather(
                    asyncio.wait_for(ms.fetch_top_of_book(sym, broker), timeout=2.5),
                    asyncio.wait_for(ms.fetch_ohlcv(sym, "1m", 40), timeout=2.5),
                    return_exceptions=True,
                )
                if isinstance(tob, dict):
                    bid = tob.get("bid")
                    ask = tob.get("ask")
                    q_ts = tob.get("ts")
                if isinstance(rows_1m, BaseException):
                    rows_1m = None
        except Exception:
            pass

        decision, updated = evaluate_adaptive_exit(
            pos=pos,
            state=st,
            bid_price=bid,
            ask_price=ask,
            quote_ts=q_ts,
            ohlcv_1m=rows_1m,
            already_closed=False,
            now_ts=now,
            config=cfg,
        )
        self._adaptive_states[pos_id] = updated
        try:
            upsert_adaptive_position_state(updated.to_dict())
        except Exception:
            pass
        return decision, updated

    # Backwards-compatible alias for older callers/tests.
    async def _enforce_60s(
        self, positions: list[dict[str, Any]], result: CheckerResult
    ) -> list[dict[str, Any]]:
        return await self._enforce_exits(positions, result)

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
        from services.strategy_d_scalper import is_strategy_d_allowed, is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            ok, reason = is_strategy_d_allowed(
                order.get("strategy_id"),
                strategy=order.get("strategy"),
                source=order.get("source"),
            )
            if not ok:
                return {"ok": False, "error": reason}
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

    # -- Tier 1c: zero-idle direct live-market scan ---------------------
    def _target_positions(self) -> int:
        target = int(
            getattr(self.settings, "position_checker_target_positions", 6) or 6
        )
        minimum = int(getattr(self.settings, "min_open_positions", 5) or 5)
        target = max(minimum, target)
        cap = int(getattr(self.settings, "max_concurrent_positions", 10) or 10)
        return max(1, min(target, cap))

    def _priority_symbols(self) -> list[str]:
        raw = str(
            getattr(self.settings, "position_checker_live_universe", "") or ""
        ).strip()
        if not raw:
            raw = str(
                getattr(self.settings, "order_list_priority_symbols", "") or ""
            )
        symbols: list[str] = []
        seen: set[str] = set()
        for item in raw.split(","):
            sym = item.strip().upper()
            sym = sym.replace("/USDT:USDT", "USDT").replace("/", "")
            if sym and sym not in seen:
                seen.add(sym)
                symbols.append(sym)
        return symbols

    def _scan_universe_db(self, now: float) -> list[dict[str, Any]]:
        """Fallback candidate source: the scanner's own qualified universe DB.

        The OHLCV fan-out is rate-limited heavily when the hunter/micro loops are
        busy. The CCXT universe subagent already writes a fresh, ranked,
        qualified ticker table every few minutes, so use it first and keep the
        live OHLCV scan only as a fallback.
        """
        raw_path = (
            os.getenv("CANONICAL_STRATEGY_UNIVERSE_DB", "").strip()
            or os.getenv("CANONICAL_UNIVERSE_DB", "").strip()
            or str(_data_dir() / "canonical_strategy_universe.sqlite")
        )
        path = Path(raw_path)
        if not path.exists():
            return []
        min_rvol = max(
            0.0,
            f(getattr(self.settings, "position_checker_min_rvol", 0.70), 0.70),
        )
        max_spread_fraction = max(
            0.0,
            f(
                getattr(self.settings, "position_checker_max_spread_pct", 0.0015),
                0.0015,
            ),
        )
        max_age = max(
            60.0,
            f(
                getattr(self.settings, "position_checker_db_max_age_seconds", 900.0),
                900.0,
            ),
        )
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    """
                    SELECT exchange, symbol, perp_ccxt, matched_strategy, side,
                           score, last_price, atr_1m_pct, volume_ratio_15m,
                           spread_pct, updated_at_utc3
                    FROM active_strategy_tickers
                    WHERE side IN ('LONG','SHORT')
                      AND last_price > 0
                    ORDER BY score DESC
                    LIMIT 80
                    """
                ).fetchall()
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("%s UNIVERSE_DB_SCAN_SKIP | %s", CHECKER_LOG_TAG, exc)
            return []

        market_caps = _load_market_cap_cache()
        min_market_cap = max(
            500_000_000.0,
            f(getattr(self.settings, "min_market_cap_usd", 500_000_000.0), 0.0),
        )

        priority = set(self._priority_symbols())
        only_priority = bool(
            getattr(self.settings, "position_checker_only_priority_universe", True)
        )
        by_symbol: dict[str, dict[str, Any]] = {}
        for row in rows:
            symbol = str(row["symbol"] or "").strip().upper()
            if not symbol:
                continue
            if only_priority and priority and symbol not in priority:
                continue
            if symbol in by_symbol:
                continue
            timestamp = 0.0
            try:
                dt = datetime.fromisoformat(
                    str(row["updated_at_utc3"] or "").replace("Z", "+00:00")
                )
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                timestamp = dt.timestamp()
            except (TypeError, ValueError):
                timestamp = 0.0
            if timestamp <= 0 or now - timestamp > max_age:
                continue
            spread_pct_raw = f(row["spread_pct"], 0.0)
            # DB stores percent (0.075 = 0.075%); gate is a fraction (0.0015).
            spread_fraction = spread_pct_raw / 100.0 if spread_pct_raw > 0 else 0.0
            if spread_fraction > max_spread_fraction + 1e-12:
                continue
            rvol = f(row["volume_ratio_15m"], 0.0)
            if rvol < min_rvol:
                continue
            side = str(row["side"] or "").strip().upper()
            if side not in {"LONG", "SHORT"}:
                continue
            base = symbol[:-4] if symbol.endswith("USDT") else symbol
            market_cap = market_caps.get(base, 0.0)
            if market_cap <= 0 or market_cap <= min_market_cap:
                continue
            try:
                from services.risk_guards import evaluate_symbol_prefilter

                verdict = evaluate_symbol_prefilter(symbol, side=side)
                if not bool(verdict.get("approved")):
                    continue
            except Exception:
                pass
            price = f(row["last_price"])
            if price <= 0:
                continue
            score = f(row["score"]) * 10.0 + min(rvol, 10.0) * 5.0
            market_cap = _market_cap_for(symbol, market_caps)
            if bool(getattr(self.settings, "position_checker_require_market_cap", True)) and market_cap <= min_market_cap:
                continue
            by_symbol[symbol] = {
                "symbol": symbol,
                "side": side,
                "broker": str(row["exchange"] or "").strip().lower(),
                "price": round(price, 10),
                "breakout_candle_close_ts": int(now * 1000),
                "breakout_candle_close": round(price, 10),
                "breakout_close": round(price, 10),
                "ema9": 0.0,
                "ema21": 0.0,
                "ema9_5m": 0.0,
                "rsi": 50.0,
                "rvol": round(rvol, 3),
                "spread_pct": round(spread_fraction, 6),
                "trend_pct": f(row["atr_1m_pct"]),
                "score": round(score, 3),
                "market_cap_usd": round(market_cap, 2),
                "source": "universe_db",
                "broker": str(row["exchange"] or "").strip().lower(),
                "scanned_at": now,
            }
        out = list(by_symbol.values())
        out.sort(key=lambda item: -f(item.get("score")))
        return out[:24]

    def _strategy_d_universe_items(self) -> list[dict[str, Any]]:
        """Load the broad dynamically-discovered USDT perpetual universe for Strategy D.

        Reads both ``scalping_system.sqlite`` (``scalp_universe_tickers``) and
        ``canonical_strategy_universe.sqlite`` (``active_strategy_tickers``)
        where rows are tagged under ``strategy_d`` / ``STRATEGY_D``, filtered by
        blacklist, and sorted by liquidity/score descending. Falls back to
        ``_priority_symbols()`` only when both tables are empty on cold start.
        """
        from config.blacklist import is_hard_blacklisted
        from services import scalping_db as _sdb

        by_sym: dict[str, dict[str, Any]] = {}
        scalp_path = Path(getattr(_sdb, "SCALPING_DB_PATH", _data_dir() / "scalping_system.sqlite"))
        if scalp_path.is_file():
            try:
                conn = sqlite3.connect(f"file:{scalp_path}?mode=ro", uri=True, timeout=3.0)
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute(
                        """
                        SELECT exchange, symbol, base_asset, volume_24h_usd, spread_pct, scalp_score, last_price
                        FROM scalp_universe_tickers
                        WHERE LOWER(active_strategy_id) = 'strategy_d'
                          AND last_price > 0
                        ORDER BY scalp_score DESC, volume_24h_usd DESC
                        LIMIT 500
                        """
                    ).fetchall()
                    for r in rows:
                        sym = str(r["symbol"] or "").strip().upper()
                        base = str(r["base_asset"] or sym[:-4]).strip().upper()
                        blocked, _ = is_hard_blacklisted(base or sym)
                        if not sym or blocked:
                            continue
                        prev = by_sym.get(sym)
                        score = f(r["scalp_score"])
                        if prev is None or score > f(prev.get("scalp_score")):
                            by_sym[sym] = {
                                "symbol": sym,
                                "broker": str(r["exchange"] or "").strip().lower(),
                                "spread_pct": f(r["spread_pct"]),
                                "quote_volume_24h": f(r["volume_24h_usd"]),
                                "scalp_score": score,
                            }
                finally:
                    conn.close()
            except Exception:
                pass

        canon_raw = (
            os.getenv("CANONICAL_STRATEGY_UNIVERSE_DB", "").strip()
            or os.getenv("CANONICAL_UNIVERSE_DB", "").strip()
            or str(_data_dir() / "canonical_strategy_universe.sqlite")
        )
        canon_path = Path(canon_raw)
        if canon_path.is_file():
            try:
                conn = sqlite3.connect(f"file:{canon_path}?mode=ro", uri=True, timeout=3.0)
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute(
                        """
                        SELECT exchange, symbol, base_asset, quote_volume_24h, spread_pct, score, last_price
                        FROM active_strategy_tickers
                        WHERE UPPER(matched_strategy) = 'STRATEGY_D'
                          AND last_price > 0
                        ORDER BY score DESC, quote_volume_24h DESC
                        LIMIT 500
                        """
                    ).fetchall()
                    for r in rows:
                        sym = str(r["symbol"] or "").strip().upper()
                        base = str(r["base_asset"] or sym[:-4]).strip().upper()
                        blocked, _ = is_hard_blacklisted(base or sym)
                        if not sym or blocked:
                            continue
                        prev = by_sym.get(sym)
                        score = f(r["score"])
                        if prev is None or score > f(prev.get("scalp_score")):
                            by_sym[sym] = {
                                "symbol": sym,
                                "broker": str(r["exchange"] or "").strip().lower(),
                                "spread_pct": f(r["spread_pct"]),
                                "quote_volume_24h": f(r["quote_volume_24h"]),
                                "scalp_score": score,
                            }
                finally:
                    conn.close()
            except Exception:
                pass

        if by_sym:
            out = list(by_sym.values())
            out.sort(key=lambda it: (-f(it.get("scalp_score")), -f(it.get("quote_volume_24h"))))
            return out

        return [
            {"symbol": sym, "broker": "", "spread_pct": 0.0, "quote_volume_24h": 0.0, "scalp_score": 0.0}
            for sym in self._priority_symbols()
        ]

    async def _scan_strategy_d_candidates(
        self,
        now: float,
        *,
        open_positions: Sequence[Mapping[str, Any]] = (),
        persist_signals: bool = True,
    ) -> list[dict[str, Any]]:
        """Evaluate the broad dynamic USDT perpetual universe with Strategy D (1m)."""
        from services.live_status_service import record_candidate
        from services.scalping_db import record_strategy_d_signal
        from services.strategy_d_scalper import (
            STRATEGY_D_ID,
            config_from_settings as _sd_cfg_fn,
            evaluate_strategy_d_signal,
        )

        market_service = await self._ensure_market_service()
        if market_service is None:
            return []
        cfg = _sd_cfg_fn(self.settings)
        universe_items = self._strategy_d_universe_items()
        if not universe_items:
            return []
        batch_size = max(1, int(getattr(self.settings, "position_checker_scan_batch_size", 25) or 25))
        if batch_size < len(universe_items):
            start = self._scan_cursor % len(universe_items)
            batch_items = [universe_items[(start + idx) % len(universe_items)] for idx in range(batch_size)]
            self._scan_cursor = (start + batch_size) % len(universe_items)
        else:
            batch_items = universe_items

        open_syms = _open_symbol_set(open_positions)
        market_caps = _load_market_cap_cache()
        concurrency = max(1, int(getattr(self.settings, "position_checker_scan_concurrency", 10) or 10))
        sem = asyncio.Semaphore(concurrency)
        enabled_exchanges = list(self.settings.get_enabled_exchanges() or ["binance", "bybit", "okx"])

        def _record_eval(
            *,
            symbol: str,
            broker_hint: str,
            direction: str,
            reason: str,
            approved: bool,
            score: float = 0.0,
            detail: str = "",
        ) -> None:
            try:
                record_candidate(
                    symbol=symbol,
                    exchange=broker_hint or "all",
                    stage="strategy_d",
                    reason=reason,
                    direction=direction,
                    action="approve" if approved else "reject",
                    detail=detail,
                    confidence=round(min(1.0, max(0.0, score / 100.0)), 3),
                    strategy=STRATEGY_D_ID,
                )
            except Exception:
                pass

        async def _eval_one(item: Mapping[str, Any]) -> dict[str, Any] | None:
            symbol = str(item.get("symbol") or "").strip().upper()
            preferred_broker = str(item.get("broker") or "").strip().lower()
            ordered_exchanges = (
                [preferred_broker] + [e for e in enabled_exchanges if e != preferred_broker]
                if preferred_broker in enabled_exchanges
                else list(enabled_exchanges)
            )
            async with sem:
                try:
                    rows_1m, rows_5m, tob = await asyncio.gather(
                        market_service.fetch_ohlcv(symbol, "1m", 120, exchange_id=preferred_broker or None),
                        market_service.fetch_ohlcv(symbol, "5m", 80, exchange_id=preferred_broker or None),
                        market_service.fetch_top_of_book(symbol, exchange_id=preferred_broker or None),
                        return_exceptions=True,
                    )
                except Exception:
                    _record_eval(
                        symbol=symbol,
                        broker_hint=preferred_broker,
                        direction="",
                        reason="market_fetch_error",
                        approved=False,
                    )
                    return None
                if isinstance(rows_1m, BaseException) or not rows_1m:
                    _record_eval(
                        symbol=symbol,
                        broker_hint=preferred_broker,
                        direction="",
                        reason="no_1m_ohlcv_data",
                        approved=False,
                    )
                    return None
                spread_val: float | None = None
                resolved_ex = preferred_broker
                if not isinstance(tob, BaseException) and isinstance(tob, dict):
                    if tob.get("spread_pct") is not None:
                        spread_val = float(tob["spread_pct"])
                    resolved_ex = str(tob.get("exchange") or preferred_broker).lower()
                quote_vol_24h = f(item.get("quote_volume_24h"), 0.0)
                if spread_val is None:
                    db_spread_pct = f(item.get("spread_pct"), 0.0)
                    if db_spread_pct > 0:
                        spread_val = db_spread_pct / 100.0
                if spread_val is None and hasattr(market_service, "fetch_order_book"):
                    try:
                        ob = await asyncio.wait_for(
                            market_service.fetch_order_book(
                                symbol, exchange_id=preferred_broker or None, limit=5
                            ),
                            timeout=2.0,
                        )
                        if isinstance(ob, dict):
                            bids = ob.get("bids") or []
                            asks = ob.get("asks") or []
                            if bids and asks and float(bids[0][0]) > 0 and float(asks[0][0]) > 0:
                                mid_px = (float(bids[0][0]) + float(asks[0][0])) / 2.0
                                spread_val = (float(asks[0][0]) - float(bids[0][0])) / mid_px
                    except Exception:
                        pass
                if spread_val is None and quote_vol_24h >= 5_000_000.0:
                    spread_val = 0.0002

                depth_usd: float | None = None
                try:
                    for ex_id in ordered_exchanges:
                        d = await asyncio.wait_for(
                            market_service.fetch_orderbook_depth_usd(ex_id, symbol, limit=5),
                            timeout=2.5,
                        )
                        if d and d > 0:
                            depth_usd = float(d)
                            if not resolved_ex:
                                resolved_ex = ex_id
                            break
                except Exception:
                    depth_usd = None

                last_closed_ts_ms = (
                    int(rows_1m[-2][0]) + 60_000
                    if len(rows_1m) >= 2 and isinstance(rows_1m[-2], (list, tuple))
                    else 0
                )
                dup = any(
                    self._strategy_d_seen_candles.get((b, symbol), 0) == last_closed_ts_ms and last_closed_ts_ms > 0
                    for b in BROKERS
                )
                in_cd = (
                    now - self._strategy_d_sl_cooldown_ts.get(symbol, 0.0)
                ) < cfg.loss_cooldown_seconds
                try:
                    from services.strategy_d_session_manager import (
                        get_strategy_d_session_manager,
                    )

                    in_cd = in_cd or get_strategy_d_session_manager().is_symbol_cooling_down(
                        symbol, now
                    )
                except Exception:
                    pass
                sig = evaluate_strategy_d_signal(
                    symbol,
                    rows_1m,
                    ohlcv_5m=rows_5m if not isinstance(rows_5m, BaseException) else None,
                    spread_pct=spread_val,
                    spread_confirmed=(spread_val is not None),
                    spread_is_fraction=True,
                    orderbook_depth_usd=depth_usd,
                    quote_volume_24h_usd=quote_vol_24h or None,
                    has_open_position=(symbol in open_syms),
                    is_duplicate_candle=dup,
                    in_loss_cooldown=in_cd,
                    now_ts=now,
                    already_closed=False,
                    config=cfg,
                )

                if persist_signals and sig.candle_close_ts_ms > 0:
                    log_key = (symbol, sig.candle_close_ts_ms)
                    if log_key not in self._strategy_d_logged_candles:
                        self._strategy_d_logged_candles[log_key] = now
                        try:
                            record_strategy_d_signal(sig.to_dict(), broker=resolved_ex or "", dispatched=False)
                        except Exception:
                            pass

                detail_str = (
                    f"score={sig.signal_score:.1f} rsi7={sig.rsi7:.1f} "
                    f"rvol={sig.rvol20:.2f} adx7={sig.adx7:.1f}"
                )
                if not sig.is_executable:
                    _record_eval(
                        symbol=symbol,
                        broker_hint=resolved_ex,
                        direction=sig.direction or "",
                        reason=str(sig.rejection_reason or sig.signal_status or "below_threshold"),
                        approved=False,
                        score=sig.signal_score,
                        detail=detail_str,
                    )
                    return None
                try:
                    from services.risk_guards import evaluate_symbol_prefilter

                    verdict = evaluate_symbol_prefilter(symbol, side=sig.direction)
                    if not bool(verdict.get("approved")):
                        _record_eval(
                            symbol=symbol,
                            broker_hint=resolved_ex,
                            direction=sig.direction or "",
                            reason=str(verdict.get("reason") or "prefilter_rejected"),
                            approved=False,
                            score=sig.signal_score,
                            detail=detail_str,
                        )
                        return None
                except Exception:
                    pass

                market_cap = _market_cap_for(symbol, market_caps)
                _record_eval(
                    symbol=symbol,
                    broker_hint=resolved_ex,
                    direction=sig.direction or "",
                    reason=f"{sig.signal_status} (score={sig.signal_score:.1f}, net=${sig.expected_net_profit:+.4f})",
                    approved=True,
                    score=sig.signal_score,
                    detail=detail_str,
                )

                return {
                    "symbol": symbol,
                    "side": sig.direction,
                    "broker": resolved_ex,
                    "price": sig.entry_price,
                    "breakout_candle_close_ts": sig.candle_close_ts_ms,
                    "breakout_candle_close": sig.entry_price,
                    "breakout_close": sig.entry_price,
                    "ema9": sig.ema9,
                    "ema21": sig.ema21,
                    "rsi": sig.rsi7,
                    "rvol": sig.rvol20,
                    "adx7": sig.adx7,
                    "atr_percentage": sig.atr_percentage,
                    "candle_strength": sig.candle_strength,
                    "spread_pct": round((sig.spread_percentage or 0.0) / 100.0, 6),
                    "quote_volume_24h": quote_vol_24h,
                    "score": sig.signal_score,
                    "signal_status": sig.signal_status,
                    "stop_loss": sig.stop_loss,
                    "take_profit_1": sig.take_profit_1,
                    "take_profit_2": sig.take_profit_2,
                    "sl_roi_pct": sig.sl_roi_pct,
                    "tp1_roi_pct": sig.tp1_roi_pct,
                    "tp2_roi_pct": sig.tp2_roi_pct,
                    "expected_net_profit": sig.expected_net_profit,
                    "estimated_fees": sig.estimated_fees,
                    "strategy": "STRATEGY_D",
                    "strategy_id": STRATEGY_D_ID,
                    "market_cap_usd": market_cap,
                    "source": "strategy_d_1m",
                    "scanned_at": now,
                }

        tasks = [asyncio.create_task(_eval_one(it)) for it in batch_items]
        done, pending = await asyncio.wait(tasks, timeout=20.0)
        for task in pending:
            task.cancel()
        out: list[dict[str, Any]] = []
        for task in done:
            try:
                res = task.result()
                if res is not None:
                    out.append(res)
            except Exception:
                continue
        out.sort(key=lambda row: -f(row.get("score")))
        return out

    async def _scan_live_candidates(
        self, now: float, *, open_positions: Sequence[Mapping[str, Any]] = ()
    ) -> list[dict[str, Any]]:
        """Scan the broad liquid universe directly from live 1m candles."""
        if is_strategy_d_exclusive_enabled(self.settings) or bool(
            getattr(self.settings, "strategy_d_live_execution_enabled", False)
        ):
            return await self._scan_strategy_d_candidates(
                now, open_positions=open_positions, persist_signals=True
            )

        if now - self._strategy_d_shadow_ts >= 15.0:
            self._strategy_d_shadow_ts = now
            try:
                await self._scan_strategy_d_candidates(now, persist_signals=True)
            except Exception:
                pass

        # Fast path: the scanner's fresh qualified universe DB already carries
        # exchange, side, price, RVOL, spread and score. Use it first so a flat
        # book fills immediately; the live OHLCV fan-out below is the fallback.
        db_rows = self._scan_universe_db(now)
        if len(db_rows) >= 5:
            return db_rows
        market_service = await self._ensure_market_service()
        if market_service is None:
            return []
        # Warm the exchange market maps before the concurrent fan-out. A cold
        # MarketService can race on concurrent load_markets() and silently
        # resolve most raw tickers to nothing (0/0 candles), which would cap
        # the idle book at the first one or two symbols.
        if not getattr(self, "_market_warmed", False):
            try:
                for exchange_id in (self.settings.get_enabled_exchanges() or []):
                    await asyncio.wait_for(
                        market_service.fetch_tickers(exchange_id), timeout=3.0
                    )
            except Exception:
                pass
            self._market_warmed = True
        symbols = self._priority_symbols()
        if not symbols:
            return []
        batch_size = max(
            1,
            int(getattr(self.settings, "position_checker_scan_batch_size", 8) or 8),
        )
        if batch_size < len(symbols):
            start = self._scan_cursor % len(symbols)
            symbols = [
                symbols[(start + idx) % len(symbols)]
                for idx in range(batch_size)
            ]
            self._scan_cursor = (start + batch_size) % len(symbols)
        min_rvol = max(
            0.0,
            f(getattr(self.settings, "position_checker_min_rvol", 0.70), 0.70),
        )
        max_spread = max(
            0.0,
            f(getattr(self.settings, "position_checker_max_spread_pct", 0.0015), 0.0015),
        )
        concurrency = max(
            1,
            int(getattr(self.settings, "position_checker_scan_concurrency", 6) or 6),
        )
        sem = asyncio.Semaphore(concurrency)
        market_caps = _load_market_cap_cache()

        async def _one(symbol: str) -> dict[str, Any] | None:
            async with sem:
                try:
                    rows_1m, rows_5m, spread = await asyncio.gather(
                        market_service.fetch_ohlcv(symbol, "1m", 80),
                        market_service.fetch_ohlcv(symbol, "5m", 80),
                        market_service.fetch_spread_pct(symbol, "futures"),
                        return_exceptions=True,
                    )
                except Exception:
                    return None
            if isinstance(rows_1m, BaseException) or isinstance(rows_5m, BaseException):
                return None
            closes_1m = _closed_closes(rows_1m or [])
            volumes_1m = _closed_volumes(rows_1m or [])
            closes_5m = _closed_closes(rows_5m or [])
            if len(closes_1m) < 25 or len(volumes_1m) < 22:
                return None
            if isinstance(spread, BaseException) or spread is None:
                return None
            spread_pct = float(spread)
            if spread_pct <= 0 or spread_pct > max_spread + 1e-12:
                return None
            price = closes_1m[-1]
            close_ts_ms = int(rows_1m[-2][0]) + 60_000
            ema9 = _ema(closes_1m, 9)
            ema21 = _ema(closes_1m, 21)
            ema9_5m = _ema(closes_5m, 9) if len(closes_5m) >= 9 else 0.0
            rsi = _rsi(closes_1m, 14)
            rvol = _rvol(volumes_1m, 20)
            if price <= 0 or ema9 <= 0 or ema21 <= 0 or rvol < min_rvol:
                return None
            long_ok = price > ema9 > ema21 and 35.0 <= rsi <= 85.0
            short_ok = price < ema9 < ema21 and 15.0 <= rsi <= 65.0
            if ema9_5m > 0:
                long_ok = long_ok and price >= ema9_5m
                short_ok = short_ok and price <= ema9_5m
            if long_ok == short_ok:
                return None
            side = "LONG" if long_ok else "SHORT"
            try:
                from services.risk_guards import evaluate_symbol_prefilter

                verdict = evaluate_symbol_prefilter(symbol, side=side)
                if not bool(verdict.get("approved")):
                    return None
            except Exception:
                pass
            market_cap = _market_cap_for(symbol, market_caps)
            if bool(getattr(self.settings, "position_checker_require_market_cap", True)) and market_cap <= 500_000_000.0:
                return None
            trend_pct = abs(price / ema21 - 1.0) * 100.0
            rsi_bonus = rsi if side == "LONG" else (100.0 - rsi)
            score = rvol * 100.0 + trend_pct * 50.0 + max(0.0, rsi_bonus - 40.0) * 0.2
            return {
                "symbol": symbol,
                "side": side,
                "price": round(price, 10),
                "breakout_candle_close_ts": close_ts_ms,
                "breakout_candle_close": round(price, 10),
                "breakout_close": round(price, 10),
                "ema9": round(ema9, 10),
                "ema21": round(ema21, 10),
                "ema9_5m": round(ema9_5m, 10),
                "rsi": round(rsi, 2),
                "rvol": round(rvol, 3),
                "spread_pct": round(spread_pct, 6),
                "trend_pct": round(trend_pct, 4),
                "score": round(score, 3),
                "market_cap_usd": market_cap,
                "source": "live_scan",
                "scanned_at": now,
            }

        scan_timeout = max(
            2.0,
            f(
                getattr(self.settings, "position_checker_scan_timeout_seconds", 20.0),
                20.0,
            ),
        )
        try:
            tasks = [asyncio.create_task(_one(sym)) for sym in symbols]
            done, pending = await asyncio.wait(tasks, timeout=scan_timeout)
            for task in pending:
                task.cancel()
            results = []
            for task in done:
                try:
                    results.append(task.result())
                except Exception as exc:
                    results.append(exc)
            if pending:
                logger.warning(
                    f"{CHECKER_LOG_TAG} LIVE_SCAN_PARTIAL | timeout={scan_timeout:.1f}s "
                    f"done={len(done)} pending={len(pending)}"
                )
        except asyncio.TimeoutError:
            logger.warning(
                f"{CHECKER_LOG_TAG} LIVE_SCAN_TIMEOUT | timeout={scan_timeout:.1f}s "
                f"symbols={len(symbols)}"
            )
            results = []
        candidates: list[dict[str, Any]] = []
        for item in results:
            if isinstance(item, BaseException) or item is None:
                continue
            candidates.append(item)
        if db_rows:
            seen = {str(row.get("symbol") or "").upper() for row in candidates}
            for row in db_rows:
                sym = str(row.get("symbol") or "").upper()
                if sym and sym not in seen:
                    candidates.append(row)
                    seen.add(sym)
        if not candidates and self._live_scan_cache and now - self._live_scan_cache_ts <= 30.0:
            return list(self._live_scan_cache)
        if candidates:
            self._live_scan_cache = list(candidates)
            self._live_scan_cache_ts = now
        candidates.sort(key=lambda row: -f(row.get("score")))
        return candidates

    async def _llm_select_setups(
        self,
        candidates: list[dict[str, Any]],
        balances: Mapping[str, Any],
        *,
        open_count: int,
        target: int,
        max_entries: int,
    ) -> tuple[list[dict[str, Any]], str]:
        from services.strategy_d_adaptive_exit import normalize_lane, resolve_lane

        def _atr_frac(row: Mapping[str, Any]) -> float:
            raw = row.get("atr_percentage")
            if raw is None:
                raw = row.get("atr_pct")
            try:
                val = float(raw or 0.0)
            except (TypeError, ValueError):
                return 0.0
            return max(0.0, val / 100.0)

        def _lane_for(row: Mapping[str, Any]) -> str:
            return resolve_lane(_atr_frac(row), float(row.get("score") or 0.0))

        llm = self._get_llm()
        deterministic = [
            {
                "symbol": str(row.get("symbol") or "").upper(),
                "side": str(row.get("side") or "").upper(),
                "broker": "",
                "lane": _lane_for(row),
                "atr_frac": _atr_frac(row),
                "confidence": 0.5,
                "reason": (
                    f"deterministic ema9/21+rsi={row.get('rsi')} "
                    f"rvol={row.get('rvol')} spread={row.get('spread_pct')}"
                ),
                "source": "deterministic",
            }
            for row in candidates[:max_entries]
        ]
        if llm is None or not candidates:
            return deterministic, "deterministic"

        prompt_candidates = [
            {
                "symbol": row.get("symbol"),
                "side": row.get("side"),
                "price": row.get("price"),
                "ema9": row.get("ema9"),
                "ema21": row.get("ema21"),
                "rsi": row.get("rsi"),
                "rvol": row.get("rvol"),
                "spread_pct": row.get("spread_pct"),
                "atr_pct": row.get("atr_percentage") or row.get("atr_pct"),
                "score": row.get("score"),
            }
            for row in candidates[: max(1, int(getattr(self.settings, "position_checker_llm_max_candidates", 8) or 8))]
        ]
        context = {
            "open_positions": open_count,
            "target_positions": target,
            "max_new_setups": max_entries,
            "broker_balances": self._balance_rows(balances),
            "candidates": prompt_candidates,
        }
        timeout = max(
            0.25,
            f(getattr(self.settings, "position_checker_llm_timeout_seconds", 4.0), 4.0),
        )
        try:
            response = await asyncio.wait_for(
                llm.ainvoke(
                    [
                        {"role": "system", "content": _LLM_LIVE_SELECT_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": "LIVE_SELECTION_CONTEXT\n"
                            + json.dumps(context, indent=2, default=str),
                        },
                    ]
                ),
                timeout=timeout,
            )
        except Exception as exc:
            logger.warning(
                f"{CHECKER_LOG_TAG} [LLM_FALLBACK_DETERMINISTIC] "
                f"reason={type(exc).__name__} timeout={timeout:.1f}s "
                f"action=deterministic_live_scan_continues"
            )
            return deterministic, "deterministic"
        parsed = _parse_llm_json(response)
        setups = parsed.get("setups") if isinstance(parsed, dict) else None
        if not isinstance(setups, list):
            logger.warning(
                f"{CHECKER_LOG_TAG} [LLM_FALLBACK_DETERMINISTIC] "
                f"reason=invalid_json action=deterministic_live_scan_continues"
            )
            return deterministic, "deterministic"
        by_symbol = {row["symbol"]: row for row in candidates}
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in setups:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "").strip().upper()
            if sym not in by_symbol or sym in seen:
                continue
            side = str(row.get("side") or by_symbol[sym]["side"]).strip().upper()
            if side not in {"LONG", "SHORT"}:
                continue
            seen.add(sym)
            src_row = by_symbol[sym]
            lane = normalize_lane(row.get("lane"))
            try:
                confidence = float(row.get("confidence") or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            selected.append(
                {
                    "symbol": sym,
                    "side": side,
                    "broker": str(row.get("broker") or "").strip().lower(),
                    "lane": lane,
                    "atr_frac": _atr_frac(src_row),
                    "confidence": max(0.0, min(1.0, confidence)),
                    "reason": str(row.get("reason") or "llm_selected")[:240],
                    "source": "llm",
                }
            )
            if len(selected) >= max_entries:
                break
        if not selected:
            logger.warning(
                f"{CHECKER_LOG_TAG} [LLM_FALLBACK_DETERMINISTIC] "
                f"reason=empty_selection action=deterministic_live_scan_continues"
            )
            return deterministic, "deterministic"
        return selected, "llm"

    def _broker_allocation_pct(self, broker: str) -> float:
        if broker == "binance":
            return max(0.0, f(getattr(self.settings, "binance_balance_pct", 0.28), 0.28))
        if broker == "okx":
            return max(0.0, f(getattr(self.settings, "okx_balance_allocation_pct", 0.72), 0.72))
        return max(0.0, f(getattr(self.settings, "position_balance_pct", 0.25), 0.25))

    def _assign_broker(
        self,
        setup: Mapping[str, Any],
        *,
        balances: Mapping[str, Any],
        counts: Mapping[str, int],
        target: int,
    ) -> str | None:
        min_margin = max(
            0.0,
            f(getattr(self.settings, "position_checker_min_margin_usdt", 2.5), 2.5),
        )
        preferred = str(setup.get("broker") or "").strip().lower()

        def _available(broker: str) -> float:
            bal = balances.get(broker) if isinstance(balances, Mapping) else None
            if not isinstance(bal, Mapping):
                return 0.0
            return f(
                bal.get("available")
                or bal.get("free")
                or bal.get("equity")
                or bal.get("total")
            )

        # Keep a small buffer above the exchange minimum so the receiver's
        # 90%-headroom check does not reject an order the engine thought fit.
        min_headroom = min_margin + 1.5

        def _eligible(broker: str) -> bool:
            return (
                broker in BROKERS
                and int(counts.get(broker, 0) or 0) < target
                and _available(broker) >= min_headroom
            )

        if preferred:
            # Respect the candidate's own exchange listing: a symbol that is
            # only listed on Binance must never be rerouted to Bybit/OKX just
            # because that broker has more headroom.
            return preferred if _eligible(preferred) else None
        ranked = sorted(
            BROKERS,
            key=lambda b: (int(counts.get(b, 0) or 0), -_available(b)),
        )
        for broker in ranked:
            if _eligible(broker):
                return broker
        return None

    async def _dispatch_direct_setup(
        self,
        setup: Mapping[str, Any],
        *,
        entry_price: float,
        now: float,
    ) -> dict[str, Any]:
        symbol = str(setup.get("symbol") or "").strip().upper()
        side = str(setup.get("side") or "").strip().upper()
        broker = str(setup.get("broker") or "").strip().lower()
        if not symbol or side not in {"LONG", "SHORT"} or broker not in BROKERS:
            return {"ok": False, "error": "invalid_direct_setup"}
        from services.strategy_d_scalper import is_strategy_d_allowed, is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            sd_ok, sd_reason = is_strategy_d_allowed(
                setup.get("strategy_id"),
                strategy=setup.get("strategy"),
                source=setup.get("source"),
            )
            if not sd_ok:
                logger.warning(
                    "%s %s | broker=%s symbol=%s strategy_id=%s source=%s",
                    CHECKER_LOG_TAG,
                    sd_reason,
                    broker,
                    symbol,
                    setup.get("strategy_id"),
                    setup.get("source"),
                )
                return {"ok": False, "error": sd_reason}
        is_strategy_d = (
            str(setup.get("source") or "") == "strategy_d_1m"
            or str(setup.get("strategy_id") or "").lower() == "strategy_d"
        )
        from services.strategy_d_adaptive_exit import normalize_lane, resolve_lane

        try:
            atr_frac = float(setup.get("atr_frac") or 0.0)
        except (TypeError, ValueError):
            atr_frac = 0.0
        if atr_frac <= 0:
            try:
                atr_frac = max(0.0, float(setup.get("atr_percentage") or 0.0) / 100.0)
            except (TypeError, ValueError):
                atr_frac = 0.0
        exit_lane = (
            normalize_lane(setup.get("lane"))
            if setup.get("lane")
            else resolve_lane(atr_frac, float(setup.get("score") or 0.0))
        )
        market_cap = f(setup.get("market_cap_usd"), 0.0)
        if not is_strategy_d and bool(getattr(self.settings, "position_checker_require_market_cap", True)) and market_cap <= 500_000_000.0:
            return {"ok": False, "error": "market_cap_unverified"}
        # The DB/scan price can be minutes old. Re-anchor to the exact live
        # mark so the receiver's anti-chase drift guard does not reject a valid
        # setup with `mark_drift_exceeds_*pct`.
        try:
            market_service = await self._ensure_market_service()
            if market_service is not None:
                live_price = await asyncio.wait_for(
                    market_service.fetch_last_price(symbol, broker), timeout=3.0
                )
                if live_price > 0:
                    entry_price = float(live_price)
        except Exception as exc:
            logger.debug("%s direct live price failed %s: %s", CHECKER_LOG_TAG, symbol, exc)
        if entry_price <= 0:
            return {"ok": False, "error": "live_price_unavailable"}
        leverage = max(
            1,
            int(getattr(self.settings, "order_list_leverage", 5) or 5),
        )
        if is_strategy_d:
            from services.tiny_profit import protective_stop_price, take_profit_price

            # Zero naked positions: every Strategy D entry carries BOTH a wide
            # catastrophe reduce-only SL and a native reduce-only TP.
            sl_price = protective_stop_price(entry_price, side)
            tp1_price = take_profit_price(entry_price, side)
            sl_roi = round(
                abs(entry_price - sl_price) / entry_price * leverage * 100.0,
                4,
            )
            tp1_roi = round(
                abs(tp1_price - entry_price) / entry_price * leverage * 100.0,
                4,
            )
            tp2_roi = 0.0
            tp2_price = 0.0
        else:
            sl_roi = max(1.0, f(getattr(self.settings, "order_list_sl_roi_pct", 7.5), 7.5))
            tp1_roi = max(1.0, f(getattr(self.settings, "order_list_tp1_roi_pct", 8.0), 8.0))
            tp2_roi = 0.0
            move_sl = (sl_roi / 100.0) / leverage
            move_tp = (tp1_roi / 100.0) / leverage
            if side == "LONG":
                sl_price = entry_price * (1.0 - move_sl)
                tp1_price = entry_price * (1.0 + move_tp)
                tp2_price = 0.0
            else:
                sl_price = entry_price * (1.0 + move_sl)
                tp1_price = entry_price * (1.0 - move_tp)
                tp2_price = 0.0
        bucket = int(now // 60)
        candle_ts_ms = int(setup.get("breakout_candle_close_ts") or int(now * 1000))
        payload: dict[str, Any] = {
            "session_id": f"{'strategy_d' if is_strategy_d else 'position_checker'}:{broker}:{symbol}:{bucket}",
            "thread_id": f"{'strategy_d' if is_strategy_d else 'position_checker'}:{broker}:{symbol}",
            "market_type": "PERPETUAL",
            "exchange": broker,
            "symbol": symbol,
            "side": side,
            "action": "buy" if side == "LONG" else "sell",
            "entry": round(entry_price, 10),
            "entry_price": round(entry_price, 10),
            "stop_loss": round(sl_price, 10),
            "tp1": round(tp1_price, 10),
            "tp2": round(tp2_price, 10) if tp2_price > 0 else 0.0,
            "breakout_candle_close_ts": candle_ts_ms,
            "breakout_candle_close": round(entry_price, 10),
            "breakout_close": round(entry_price, 10),
            "sl_roi_pct": sl_roi,
            "tp1_roi_pct": tp1_roi,
            "tp2_roi_pct": tp2_roi,
            "single_tp": True,
            "backstop_only": False,
            "tp1_close_pct": 1.0,
            "tp2_close_pct": 0.0,
            "leverage": leverage,
            "margin_mode": "isolated",
            "strategy": "STRATEGY_D" if is_strategy_d else "POSITION_CHECKER",
            "strategy_id": "strategy_d" if is_strategy_d else "POSITION_CHECKER",
            "market_cap_usd": f(setup.get("market_cap_usd"), 0.0),
            "strategy_detail": (
                f"zero_idle_live|{setup.get('source', 'deterministic')}|"
                f"lane={exit_lane}|atr={atr_frac * 100.0:.3f}%|"
                f"score={setup.get('score', '-')}|rsi={setup.get('rsi', '-')}|"
                f"rvol={setup.get('rvol', '-')}|spread={setup.get('spread_pct', '-')}|"
                f"{str(setup.get('reason') or '')[:120]}"
            ),
            "exit_lane": exit_lane,
            "atr_pct": round(atr_frac * 100.0, 6),
            "spread_pct": f(setup.get("spread_pct"), 0.0),
            "volume_24h_usd": f(setup.get("quote_volume_24h"), 0.0),
            "setup_type": "zero_idle_live" if is_strategy_d else "position_checker_live",
            "origin": "lg",
            "mode": "LIVE",
            "size_mode": "balance_pct",
            "balance_pct": 0.25,
            "timeframe": "1m",
            "trigger_timeframe": "1m",
            "regime_timeframe": "1m" if is_strategy_d else "5m",
            "min_margin_usdt": f(getattr(self.settings, "position_checker_min_margin_usdt", 2.5), 2.5),
            "max_margin_usdt": 2.5 if is_strategy_d else 6.0,
            "immediate_sync": True,
            "sync": True,
            "signal_id": f"{'sd' if is_strategy_d else 'pc'}-{broker}-{symbol}-{side}-{bucket}",
            "confidence": round(min(0.99, max(0.5, f(setup.get("score"), 72.0) / 100.0)), 3) if is_strategy_d else 0.72,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now)),
        }
        sd_mgr = None
        pending_session = None
        if is_strategy_d:
            self._strategy_d_seen_candles[(broker, symbol)] = candle_ts_ms
            try:
                from services.strategy_d_session_manager import get_strategy_d_session_manager

                sd_mgr = get_strategy_d_session_manager()
                pending_session = sd_mgr.begin_pending_entry(
                    broker=broker,
                    symbol=symbol,
                    side=side,
                    entry_price=entry_price,
                    margin_usdt=f(payload.get("max_margin_usdt"), 2.5),
                    leverage=leverage,
                    backstop_price=sl_price,
                    temp_id=str(payload.get("signal_id") or bucket),
                    lane=exit_lane,
                    atr_frac=atr_frac,
                    now=now,
                )
            except Exception as _sd_exc:
                logger.warning("STRATEGY_D_PENDING_SESSION_FAILED: %s", _sd_exc)
                sd_mgr = None
                pending_session = None
        webhook = await self._ensure_webhook()
        if webhook is None:
            if sd_mgr is not None and pending_session is not None:
                sd_mgr.fail_pending_entry(pending_session["session_id"], "webhook_unavailable")
            return {"ok": False, "error": "webhook_unavailable"}

        from services.in_memory_queue import get_in_memory_execution_queue

        async def _send_direct(_queued: dict[str, Any]) -> dict[str, Any]:
            try:
                return await asyncio.wait_for(webhook.send_signal(payload), timeout=8.0)
            except asyncio.TimeoutError:
                return {"success": False, "error": "webhook_timeout"}
            except Exception as exc:
                return {"success": False, "error": f"webhook_error:{exc}"}

        mem_queue = get_in_memory_execution_queue()
        result = await mem_queue.execute_now(payload, _send_direct)
        if result.get("skipped") and not result.get("response"):
            if sd_mgr is not None and pending_session is not None:
                sd_mgr.fail_pending_entry(
                    pending_session["session_id"], str(result.get("error") or "in_flight")
                )
            return {"ok": False, "skipped": True, "error": str(result.get("error") or "in_flight")}
        body = result.get("response") if isinstance(result.get("response"), dict) else {}
        status = str(body.get("status") or "").lower()
        accepted = {"ok", "executed", "partial_brackets", "accepted", "dry_run"}
        if not result.get("success"):
            err_msg = str(result.get("error") or "webhook_rejected")
            if sd_mgr is not None and pending_session is not None:
                sd_mgr.fail_pending_entry(pending_session["session_id"], err_msg)
            return {
                "ok": False,
                "error": err_msg,
                "status": status,
                "body": body,
            }
        if status and status not in accepted:
            err_msg = str(body.get("error") or body.get("detail") or status)
            if sd_mgr is not None and pending_session is not None:
                sd_mgr.fail_pending_entry(pending_session["session_id"], err_msg)
            return {
                "ok": False,
                "error": err_msg,
                "status": status,
                "body": body,
            }
        filled_entry = f(body.get("entry"), entry_price)
        order_id = str(body.get("entry_order_id") or body.get("order_id") or body.get("orderId") or "")
        if sd_mgr is not None and pending_session is not None:
            try:
                margin_used = f(body.get("margin_usdt"), f(payload.get("max_margin_usdt"), 2.5))
                notional_used = f(body.get("notional"), round(margin_used * leverage, 4))
                qty_filled = f(body.get("filled_qty") or body.get("qty"), 0.0)
                if qty_filled <= 0 and filled_entry > 0:
                    qty_filled = notional_used / filled_entry
                backstop_oid = str(body.get("sl_algo_id") or body.get("sl_order_id") or "")
                sd_mgr.activate_session(
                    pending_session_id=pending_session["session_id"],
                    entry_order_id=order_id,
                    entry_price=filled_entry,
                    qty=qty_filled,
                    margin_usdt=margin_used,
                    notional_usdt=notional_used,
                    leverage=leverage,
                    exchange_backstop_order_id=backstop_oid,
                    backstop_price=f(body.get("sl"), sl_price),
                    lane=exit_lane,
                    atr_frac=atr_frac,
                    now=time.time(),
                )
            except Exception as _sd_act_exc:
                logger.warning("STRATEGY_D_ACTIVATE_SESSION_FAILED: %s", _sd_act_exc)
        return {
            "ok": True,
            "status": status or "accepted",
            "entry_price": filled_entry,
            "order_id": order_id or None,
            "body": body,
        }

    async def _fill_from_live(
        self,
        result: CheckerResult,
        positions: list[dict[str, Any]],
        balances: Mapping[str, Any],
        *,
        force_llm: bool,
    ) -> None:
        # Refresh the live book immediately before sizing/dispatch. The
        # hunter/master-controller may have opened positions since the cycle
        # started; stale headroom is the main cause of receiver min-margin
        # rejections.
        try:
            fresh_positions, fresh_balances = await self._open_positions()
            if fresh_positions or fresh_balances:
                positions = fresh_positions
                balances = fresh_balances
        except Exception:
            pass
        target = self._target_positions()
        result.target_positions = target
        result.open_count = len(positions)
        if not bool(getattr(self.settings, "position_checker_enabled", True)):
            result.status = "DISABLED"
            result.action = "WAIT"
            result.llm_recovery = "disabled"
            return
        if bool(getattr(self.settings, "dry_run", False)):
            result.status = "DRY_RUN"
            result.action = "WOULD_SCAN"
            result.llm_recovery = "dry_run"
            return
        open_count = len(positions)
        if open_count >= target:
            return
        had_open = bool(result.opened)
        now = self.clock()
        cooldown = max(
            0.0,
            f(
                getattr(self.settings, "position_checker_entry_cooldown_seconds", 15.0),
                15.0,
            ),
        )
        if self._last_entry_ts and now - self._last_entry_ts < cooldown:
            result.status = "COOLDOWN"
            result.action = "WAIT"
            result.llm_recovery = "cooldown"
            return
        scan_interval = max(
            1.0,
            f(
                getattr(self.settings, "position_checker_scan_interval_seconds", 12.0),
                12.0,
            ),
        )
        use_cache = (
            self._direct_scan_rows
            and (now - self._direct_scan_ts) < scan_interval
        )
        if use_cache:
            candidates = list(self._direct_scan_rows)
        else:
            candidates = await self._scan_live_candidates(now, open_positions=positions)
            if candidates:
                self._direct_scan_ts = now
                self._direct_scan_rows = list(candidates)
            elif self._direct_scan_rows and (now - self._direct_scan_ts) < 60.0:
                # A timed-out/rate-limited scan must not blank the book when a
                # recent valid candidate set is still available.
                candidates = list(self._direct_scan_rows)
        result.direct_candidates = [
            {
                "symbol": row.get("symbol"),
                "side": row.get("side"),
                "price": row.get("price"),
                "rsi": row.get("rsi"),
                "rvol": row.get("rvol"),
                "spread_pct": row.get("spread_pct"),
                "score": row.get("score"),
            }
            for row in candidates[:12]
        ]
        if not candidates:
            result.rejections.append("live_scan_no_candidates")
            if had_open:
                return
            result.status = "NO_TRADE"
            result.action = "WAIT"
            result.llm_recovery = "live_scan_no_candidates"
            return

        reject_cooldown = max(
            0.0,
            f(
                getattr(
                    self.settings,
                    "position_checker_direct_reject_cooldown_seconds",
                    90.0,
                ),
                90.0,
            ),
        )
        ranked = [
            row
            for row in candidates
            if now - self._direct_reject_ts.get(str(row.get("symbol")), 0.0)
            >= reject_cooldown
        ]
        if not ranked:
            result.rejections.append("all_live_candidates_in_reject_cooldown")
            if had_open:
                return
            result.status = "NO_TRADE"
            result.action = "WAIT"
            result.llm_recovery = "live_scan_reject_cooldown"
            return

        max_entries = max(
            1,
            min(
                target - open_count,
                int(
                    getattr(
                        self.settings, "position_checker_max_entries_per_cycle", 5
                    )
                    or 5
                ),
            ),
        )
        audit_sec = max(
            1.0,
            f(getattr(self.settings, "position_checker_audit_seconds", 60.0), 60.0),
        )
        use_llm = force_llm or (now - self._last_llm_select_ts >= audit_sec)
        if use_llm:
            selected, source = await self._llm_select_setups(
                ranked,
                balances,
                open_count=open_count,
                target=target,
                max_entries=max_entries,
            )
            self._last_llm_select_ts = now
            self._last_audit_ts = now
            result.llm_selection = source
        else:
            from services.strategy_d_adaptive_exit import resolve_lane

            def _fast_lane(row: Mapping[str, Any]) -> tuple[str, float]:
                raw = row.get("atr_percentage") or row.get("atr_pct") or 0.0
                try:
                    atr_frac = max(0.0, float(raw or 0.0) / 100.0)
                except (TypeError, ValueError):
                    atr_frac = 0.0
                return resolve_lane(atr_frac, float(row.get("score") or 0.0)), atr_frac

            selected = []
            for row in ranked[: max(max_entries, min(len(ranked), max_entries * 3))]:
                lane, atr_frac = _fast_lane(row)
                selected.append(
                    {
                        "symbol": row["symbol"],
                        "side": row["side"],
                        "broker": "",
                        "lane": lane,
                        "atr_frac": atr_frac,
                        "confidence": 0.5,
                        "reason": (
                            f"deterministic ema9/21+rsi={row.get('rsi')} "
                            f"rvol={row.get('rvol')}"
                        ),
                        "source": "deterministic",
                    }
                )
            result.llm_selection = "deterministic_fast_tick"

        counts = self._broker_counts(positions)
        # Global per-direction exposure cap (default 1 LONG + 1 SHORT = max 2
        # concurrent) on top of the ``1 symbol = 1 open position`` dedupe below.
        # A single market-wide bounce must never stop out several same-side
        # positions at once.
        try:
            from services.tiny_profit import TinyProfitConfig

            max_per_side = max(1, int(TinyProfitConfig().max_per_side))
        except Exception:
            max_per_side = 1
        side_counts: dict[str, int] = {}
        for pos in positions:
            sd = str(pos.get("side") or "").strip().upper()
            if sd in {"LONG", "SHORT"}:
                side_counts[sd] = side_counts.get(sd, 0) + 1
        existing = _open_symbol_set(positions)
        # Snapshot lag can hide a just-opened symbol for a cycle; keep a short
        # local lock so the same symbol is never opened on a second broker.
        for locked_sym, opened_ts in self._symbol_ts.items():
            if now - opened_ts < 120.0:
                existing.add(locked_sym)
        min_notional = max(
            0.0,
            f(
                getattr(self.settings, "position_checker_min_notional_usdt", 5.0),
                5.0,
            ),
        )
        price_by_symbol = {row["symbol"]: row for row in ranked}
        planned: list[dict[str, Any]] = []

        def _plan(setup: Mapping[str, Any], *, annotate: bool = True) -> bool:
            sym = str(setup.get("symbol") or "").strip().upper()
            if not sym or sym in existing:
                return False
            row = price_by_symbol.get(sym)
            if row is None:
                return False
            broker = self._assign_broker(
                setup, balances=balances, counts=counts, target=target
            )
            if broker is None:
                if annotate:
                    result.rejections.append(f"no_funded_broker:{sym}")
                return False
            setup_side = str(setup.get("side") or "").strip().upper()
            if side_counts.get(setup_side, 0) >= max_per_side:
                if annotate:
                    result.rejections.append(
                        f"max_per_side_reached:{sym}:{setup_side}:"
                        f"{side_counts[setup_side]}>={max_per_side}"
                    )
                return False
            available = 0.0
            bal = balances.get(broker) if isinstance(balances, Mapping) else None
            if isinstance(bal, Mapping):
                available = f(
                    bal.get("available")
                    or bal.get("free")
                    or bal.get("equity")
                    or bal.get("total")
                )
            leverage = max(
                1, int(getattr(self.settings, "order_list_leverage", 5) or 5)
            )
            if available * leverage < min_notional:
                if annotate:
                    result.rejections.append(
                        f"min_notional_exceeds_headroom:{sym}:{broker}:"
                        f"{available * leverage:.2f}<{min_notional:.2f}"
                    )
                return False
            existing.add(sym)
            counts[broker] = int(counts.get(broker, 0) or 0) + 1
            side_counts[setup_side] = side_counts.get(setup_side, 0) + 1
            planned.append(
                {
                    **setup,
                    "broker": broker,
                    "strategy": row.get("strategy") or setup.get("strategy"),
                    "strategy_id": row.get("strategy_id") or setup.get("strategy_id"),
                    "source": row.get("source") or setup.get("source"),
                    "score": row.get("score"),
                    "sl_roi_pct": row.get("sl_roi_pct"),
                    "tp1_roi_pct": row.get("tp1_roi_pct"),
                    "tp2_roi_pct": row.get("tp2_roi_pct"),
                    "atr_frac": setup.get("atr_frac") or (
                        float(row.get("atr_percentage") or row.get("atr_pct") or 0.0) / 100.0
                    ),
                    "lane": setup.get("lane"),
                    "confidence": setup.get("confidence"),
                    "rsi": row.get("rsi"),
                    "rvol": row.get("rvol"),
                    "spread_pct": row.get("spread_pct"),
                    "breakout_candle_close_ts": row.get("breakout_candle_close_ts"),
                    "breakout_candle_close": row.get("breakout_candle_close"),
                    "breakout_close": row.get("breakout_close"),
                    "market_cap_usd": row.get("market_cap_usd"),
                }
            )
            return True

        for setup in selected:
            if len(planned) >= max_entries:
                break
            _plan(setup)

        # If the LLM selection (or broker/preflight checks) produced no
        # fills, fall back to the next deterministic candidates so a single
        # veto never leaves the book empty.
        if not planned:
            for row in ranked:
                if len(planned) >= max_entries:
                    break
                sym = str(row.get("symbol") or "").upper()
                if sym in existing:
                    continue
                _plan(
                    {
                        "symbol": sym,
                        "side": row.get("side"),
                        "broker": "",
                        "reason": (
                            f"deterministic_fallback ema9/21+rsi={row.get('rsi')} "
                            f"rvol={row.get('rvol')}"
                        ),
                        "source": "deterministic",
                    }
                )

        if not planned:
            logger.warning(
                "%s LIVE_SCAN_NO_FILL_DEBUG | ranked=%d selected=%d existing=%d "
                "open=%d target=%d max_entries=%d balances=%s",
                CHECKER_LOG_TAG,
                len(ranked),
                len(selected),
                len(existing),
                open_count,
                target,
                max_entries,
                list(balances.keys()) if isinstance(balances, Mapping) else "?",
            )
            if had_open:
                return
            result.status = "NO_TRADE"
            result.action = "WAIT"
            result.llm_recovery = "live_scan_no_fill"
            return

        sem = asyncio.Semaphore(1)

        async def _run(setup: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            async with sem:
                row = price_by_symbol.get(str(setup.get("symbol") or "").upper()) or {}
                dispatch = await self._dispatch_direct_setup(
                    setup,
                    entry_price=f(row.get("price")),
                    now=self.clock(),
                )
                return dict(setup), dispatch

        outcomes = await asyncio.gather(*[_run(item) for item in planned])
        opened = 0
        for setup, dispatch in outcomes:
            sym = str(setup.get("symbol") or "").upper()
            broker = str(setup.get("broker") or "").lower()
            if dispatch.get("ok"):
                opened += 1
                self._direct_reject_ts.pop(sym, None)
                self._symbol_ts[sym] = self.clock()
                result.opened.append(
                    {
                        "symbol": sym,
                        "broker": broker,
                        "side": setup.get("side"),
                        "strategy": "POSITION_CHECKER",
                        "strategy_detail": "zero_idle_live",
                        "entry": price_by_symbol.get(sym, {}).get("price"),
                        "live_entry": dispatch.get("entry_price"),
                        "rsi": setup.get("rsi"),
                        "rvol": setup.get("rvol"),
                        "source": setup.get("source"),
                        "trigger": "direct_live_scan",
                    }
                )
                logger.info(
                    f"{CHECKER_LOG_TAG} DIRECT_LIVE_ENTRY | broker={broker} "
                    f"symbol={sym} side={setup.get('side')} "
                    f"source={setup.get('source')} rvol={setup.get('rvol')} "
                    f"rsi={setup.get('rsi')} "
                    f"live_entry={f(dispatch.get('entry_price')):.8f}"
                )
            else:
                self._direct_reject_ts[sym] = self.clock()
                result.rejections.append(
                    f"direct_dispatch_failed:{broker}:{sym}:"
                    f"{dispatch.get('error') or dispatch.get('status') or 'unknown'}"
                )
        result.open_count = len(positions) + opened
        if opened:
            self._last_entry_ts = self.clock()
            self._consecutive_failures = 0
            self._zero_cycles = 0
            result.status = "OPENED"
            result.action = "DIRECT_LIVE_SCAN_ENTRY"
            result.llm_recovery = (
                "llm_selected" if result.llm_selection == "llm" else "deterministic"
            )
        else:
            self._consecutive_failures += 1
            result.status = "NO_TRADE"
            result.action = "WAIT"
            result.llm_recovery = "direct_dispatch_failed"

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
            logger.warning(f"{CHECKER_LOG_TAG} A2A escalate failed: {exc}")
            return False
        sent = int(escalation.get("sent") or 0)
        result.a2a_escalated = sent > 0
        # Reset the counters so a single escalation is not repeated every tick.
        self._consecutive_failures = 0
        self._zero_cycles = 0
        return result.a2a_escalated

    # -- public cycle ---------------------------------------------------
    async def check(self, *, trigger: str = "cycle", force_llm: bool = False) -> dict[str, Any]:
        async with self._lock:
            self.tick_count += 1
            if trigger == "wake_scan":
                self._direct_scan_ts = 0.0
                self._last_entry_ts = 0.0
                self._direct_reject_ts.clear()
            result = CheckerResult()
            now = self.clock()
            state_trigger = "flat_ok"
            try:
                positions, balances = await self._open_positions()
                result.open_count = len(positions)
                result.target_positions = self._target_positions()

                # 1) Fee-aware 60s profit lock first, then 300s safety cap.
                positions = await self._enforce_exits(positions, result)
                result.open_count = len(positions)

                from services.trading_control import is_trading_halted as _is_engine_halted

                if _is_engine_halted():
                    result.status = "HALTED"
                    result.action = "TRADING_HALTED"
                    result.llm_recovery = "halted"
                    result.llm_reason = "Manual trading halt active"
                    result.queue_depth = await self.queue.depth(now_ts=now)
                else:
                    # 2) Ready-order queue fills the first slot(s) from flat.
                    if not positions:
                        self._zero_cycles += 1
                        await self._consume_queue(result, balances)
                    else:
                        self._zero_cycles = 0
                        state_trigger = "positions_open"
                        result.status = "MANAGING_POSITIONS"
                        result.action = "MONITORING"
                        result.llm_recovery = "not_needed"

                    # 3) Zero-idle: if the book is still below target, scan live
                    #    1m/5m candles directly instead of waiting for the queue
                    #    or the scanner's no_qualifying_setup gate.
                    effective_positions = list(positions)
                    for opened in result.opened:
                        effective_positions.append(
                            {
                                "broker": opened.get("broker"),
                                "symbol": opened.get("symbol"),
                                "side": opened.get("side"),
                                "qty": 1.0,
                            }
                        )
                    if len(effective_positions) < result.target_positions:
                        await self._fill_from_live(
                            result,
                            effective_positions,
                            balances,
                            force_llm=force_llm,
                        )
                        # _fill_from_live refreshes and reports the live count.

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
                logger.warning(f"{CHECKER_LOG_TAG} cycle error: {exc}")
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
                logger.debug(f"{CHECKER_LOG_TAG} state write failed: {exc}")
            logger.info(
                f"{CHECKER_LOG_TAG} open_count={result.open_count} "
                f"target={result.target_positions} llm_recovery={result.llm_recovery} "
                f"action={result.action} status={result.status} "
                f"closed60s={result.closed_60s} queue_depth={result.queue_depth} "
                f"direct_candidates={len(result.direct_candidates)} "
                f"llm_selection={result.llm_selection}"
            )
            return payload

    async def _consume_queue(
        self, result: CheckerResult, balances: Mapping[str, Any]
    ) -> None:
        now = self.clock()
        from services.strategy_d_scalper import BLOCKED_NON_STRATEGY_D, is_strategy_d_exclusive_enabled

        if is_strategy_d_exclusive_enabled(self.settings):
            result.rejections.append(f"{BLOCKED_NON_STRATEGY_D}:queue_disabled")
            result.queue_depth = await self.queue.depth(now_ts=now)
            return
        if not bool(getattr(self.settings, "position_checker_enabled", True)):
            result.status = "DISABLED"
            result.action = "WAIT"
            result.llm_recovery = "disabled"
            return

        cooldown = max(
            0.0,
            f(
                getattr(self.settings, "position_checker_entry_cooldown_seconds", 15.0),
                15.0,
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
                    f"{CHECKER_LOG_TAG} QUEUE_MARKET_ENTRY | "
                    f"broker={popped.get('broker')} symbol={popped.get('symbol')} "
                    f"side={popped.get('side')} strategy={popped.get('strategy')} "
                    f"live_entry={live_price_hint(dispatch):.8f}"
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

    # -- background loop ------------------------------------------------
    async def run_forever(
        self,
        *,
        interval_seconds: float | None = None,
        audit_seconds: float | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Run the checker independently of the per-coin LangGraph cycles.

        Every ``interval_seconds`` (default 3s) it enforces exits and fills the
        book. A full LLM audit/recovery pass runs every ``audit_seconds``
        (default 60s); fast ticks keep the deterministic path warm.
        """
        interval = max(
            0.5,
            float(
                interval_seconds
                if interval_seconds is not None
                else getattr(self.settings, "position_checker_interval_seconds", 3.0)
                or 3.0
            ),
        )
        audit = max(
            interval,
            float(
                audit_seconds
                if audit_seconds is not None
                else getattr(self.settings, "position_checker_audit_seconds", 60.0)
                or 60.0
            ),
        )
        self._stop_event = stop_event or asyncio.Event()
        logger.info(
            f"{CHECKER_LOG_TAG} BACKGROUND_START | interval={interval:.1f}s "
            f"audit={audit:.1f}s target={self._target_positions()}"
        )
        while not self._stop_event.is_set():
            started = self.clock()
            force_llm = (started - self._last_audit_ts) >= audit
            cycle_timeout = max(
                1.0,
                f(
                    getattr(
                        self.settings, "position_checker_cycle_timeout_seconds", 28.0
                    ),
                    28.0,
                ),
            )
            try:
                await asyncio.wait_for(
                    self.check(
                        trigger="audit" if force_llm else "background",
                        force_llm=force_llm,
                    ),
                    timeout=cycle_timeout,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    f"{CHECKER_LOG_TAG} BACKGROUND_TICK_TIMEOUT | "
                    f"timeout={cycle_timeout:.1f}s action=next_tick"
                )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"{CHECKER_LOG_TAG} BACKGROUND_TICK_ERROR | {exc}")
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=max(0.1, interval - (self.clock() - started)),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
        logger.info(f"{CHECKER_LOG_TAG} BACKGROUND_STOP")

    async def start_background(
        self,
        *,
        interval_seconds: float | None = None,
        audit_seconds: float | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(
            self.run_forever(
                interval_seconds=interval_seconds,
                audit_seconds=audit_seconds,
                stop_event=stop_event,
            ),
            name="position-checker-background",
        )

    async def stop_background(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None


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
    webhook_service: Any | None = None,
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
            webhook_service=webhook_service,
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
        if webhook_service is not None and _CHECKER._webhook_service is None:
            _CHECKER._webhook_service = webhook_service
    return _CHECKER


def reset_position_checker() -> None:
    global _CHECKER
    _CHECKER = None
