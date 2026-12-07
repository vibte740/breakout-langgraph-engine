"""Async webhook service for sending trade signals to external trading bot."""
import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import os
import threading
import time
from typing import Any
import urllib.parse
import uuid

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
)

from config.settings import get_settings
from services.roi_levels import validate_roi_levels
from services.strategy_policy import policy_get
from services.risk_guards import (
    HARD_MAX_LEVERAGE,
    MAX_MARGIN_USDT,
    MAX_NOTIONAL_USDT,
    MIN_MARGIN_USDT,
    MIN_NOTIONAL_USDT,
)

logger = logging.getLogger(__name__)

UTC3_TZ = timezone(timedelta(hours=3))
DEFAULT_REDIS_QUEUE_TTL_SEC = 240.0
DEFAULT_MAX_PRICE_DRIFT_PCT = 0.60
DEFAULT_MAX_ATR_CHASE = 1.2


def _resolve_queue_ttl_sec(payload: dict[str, Any]) -> float:
    """Resolve queue TTL from strategy profile, volatility, spread and latency."""
    explicit = payload.get("queue_ttl_sec")
    if explicit:
        try:
            return float(explicit)
        except (TypeError, ValueError):
            pass

    settings = get_settings()
    profile = str(
        payload.get("strategy_profile")
        or payload.get("strategy")
        or getattr(settings, "micro_strategy_profile", "")
        or ""
    ).strip().upper()
    if profile in {"MICRO_SCALP", "MICRO_SWING"}:
        base = (
            float(getattr(settings, "micro_scalp_queue_ttl_sec", 45.0))
            if profile == "MICRO_SCALP"
            else float(getattr(settings, "micro_swing_queue_ttl_sec", 120.0))
        )
        try:
            atr_pct = float(payload.get("atr_pct") or payload.get("atr_pct_15m") or 0.0)
        except (TypeError, ValueError):
            atr_pct = 0.0
        try:
            spread_pct = float(payload.get("spread_pct") or 0.0)
        except (TypeError, ValueError):
            spread_pct = 0.0
        try:
            latency_ms = float(payload.get("expected_latency_ms") or 0.0)
        except (TypeError, ValueError):
            latency_ms = 0.0

        volatility_mult = max(0.5, min(2.5, atr_pct / 0.50)) if atr_pct > 0 else 1.0
        spread_mult = max(1.0, min(4.0, 1.0 + max(0.0, spread_pct) / 0.0005))
        latency_sec = max(0.0, latency_ms) / 1000.0 + float(
            getattr(settings, "redis_queue_latency_buffer_sec", 2.0)
        )
        ttl = base / volatility_mult / spread_mult - latency_sec
        return max(5.0, min(600.0, ttl))

    return float(
        os.getenv("REDIS_QUEUE_SIGNAL_TTL_SEC", str(DEFAULT_REDIS_QUEUE_TTL_SEC))
        or DEFAULT_REDIS_QUEUE_TTL_SEC
    )


_PRODUCER_DEDUP_LOCK = threading.Lock()
_PRODUCER_IDEMP_SEEN: dict[str, float] = {}


def clear_producer_idempotency_cache() -> None:
    """Clear local producer-side idempotency cache (used in tests)."""
    with _PRODUCER_DEDUP_LOCK:
        _PRODUCER_IDEMP_SEEN.clear()


def build_in_memory_queue_envelope(
    payload: dict[str, Any],
    *,
    broker: str = "",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build deterministic in-memory execution metadata for an approved LangGraph setup."""
    from services.risk_guards import normalize_base_asset

    dt_now = now_utc or datetime.now(timezone.utc)
    if dt_now.tzinfo is None:
        dt_now = dt_now.replace(tzinfo=timezone.utc)
    now_ts = dt_now.timestamp()

    ttl_sec = _resolve_queue_ttl_sec(payload)
    ttl_sec = max(5.0, min(600.0, ttl_sec))
    exp_dt = dt_now + timedelta(seconds=ttl_sec)

    b_norm = str(broker or payload.get("broker") or payload.get("exchange") or "all").strip().lower() or "all"
    sym_base = normalize_base_asset(str(payload.get("symbol") or payload.get("perp_ticker") or ""))
    side_raw = str(payload.get("side") or payload.get("direction") or "").strip().upper()
    side_norm = "LONG" if side_raw in {"LONG", "BUY"} else "SHORT" if side_raw in {"SHORT", "SELL"} else side_raw or "UNK"

    raw_candle_ts = payload.get("close_ts") or payload.get("candle_ts")
    try:
        candle_sec = float(raw_candle_ts)
        if candle_sec > 1e12:
            candle_sec /= 1000.0
    except (TypeError, ValueError):
        candle_sec = now_ts
    # Bucket to 5-minute candle window for deterministic idempotency
    candle_bucket = int(candle_sec // 300) * 300

    idempotency_key = str(
        payload.get("idempotency_key")
        or f"lg:{b_norm}:{sym_base}:{side_norm}:{candle_bucket}"
    ).strip()
    signal_id = str(payload.get("signal_id") or f"sig-{uuid.uuid4().hex[:12]}").strip()

    ref_price_raw = (
        payload.get("setup_reference_price")
        or payload.get("entry_price")
        or payload.get("breakout_close")
        or payload.get("price")
        or 0.0
    )
    try:
        ref_price = float(ref_price_raw or 0.0)
    except (TypeError, ValueError):
        ref_price = 0.0

    max_drift = float(
        payload.get("max_price_drift_pct")
        or os.getenv("REDIS_QUEUE_MAX_PRICE_DRIFT_PCT", str(DEFAULT_MAX_PRICE_DRIFT_PCT))
        or DEFAULT_MAX_PRICE_DRIFT_PCT
    )
    max_atr_chase = float(
        payload.get("max_atr_chase")
        or os.getenv("REDIS_QUEUE_MAX_ATR_CHASE", str(DEFAULT_MAX_ATR_CHASE))
        or DEFAULT_MAX_ATR_CHASE
    )

    return {
        "queue_mode": "in-memory",
        "idempotency_key": idempotency_key,
        "signal_id": signal_id,
        "enqueued_at_ts": round(now_ts, 3),
        "expires_at_ts": round(exp_dt.timestamp(), 3),
        "queue_ttl_sec": round(ttl_sec, 1),
        "enqueued_at_utc3": dt_now.astimezone(UTC3_TZ).isoformat(timespec="seconds"),
        "expires_at_utc3": exp_dt.astimezone(UTC3_TZ).isoformat(timespec="seconds"),
        "setup_reference_price": ref_price,
        "max_price_drift_pct": round(max_drift, 4),
        "max_atr_chase": round(max_atr_chase, 4),
    }


build_redis_queue_envelope = build_in_memory_queue_envelope


class WebhookService:
    """Async HTTP client with retry logic for webhook delivery."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.webhook_timeout),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    def _generate_signature(self, payload: dict[str, Any]) -> str:
        """Generate HMAC signature for webhook authentication."""
        if not self.settings.webhook_secret:
            return ""
        message = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        signature = hmac.new(
            self.settings.webhook_secret.encode(),
            message.encode(),
            hashlib.sha256,
        ).hexdigest()
        return signature

    def _resolve_target_url(self, payload: dict[str, Any]) -> str:
        """Resolve the primary dual-mode URL or a broker-specific LIVE endpoint."""
        base = str(self.settings.webhook_url or "").strip()
        mode = str(getattr(self.settings, "live_webhook_mode", "all") or "all").lower()
        broker = str(payload.get("exchange") or "").strip().lower()
        if mode == "broker" and broker in {"binance", "bybit", "okx"} and base:
            try:
                parts = urllib.parse.urlsplit(base)
                if parts.scheme and parts.netloc:
                    return urllib.parse.urlunsplit(
                        (parts.scheme, parts.netloc, f"/webhook/{broker}", "", "")
                    )
            except Exception:
                pass
        return self._ensure_dispatch_path(base)

    @staticmethod
    def _ensure_dispatch_path(url: str) -> str:
        """Guarantee the dispatch URL targets a POST-able receiver endpoint.

        A bare host (``http://tv-webhook-receiver:8000``) resolves to path
        ``/`` which only allows GET on the receiver — every dispatch would
        fail with ``405 Method Not Allowed``. Default such URLs to the
        dual-mode ``/webhook/all`` endpoint instead of silently 405-ing.
        """
        raw = str(url or "").strip()
        if not raw:
            return raw
        try:
            parts = urllib.parse.urlsplit(raw)
        except Exception:
            return raw
        if parts.scheme and parts.netloc and parts.path.strip("/") == "":
            return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/webhook/all", "", ""))
        return raw

    def _validate_roi_bracket(self, payload: dict[str, Any]) -> tuple[bool, str]:
        """Reject a payload whose SL/TP1/TP2 deviate from the configured ROI profile."""
        entry = float(payload.get("entry_price") or payload.get("entry") or 0.0)
        sl = float(payload.get("stop_loss") or payload.get("sl") or 0.0)
        tp1 = float(payload.get("tp1") or payload.get("take_profit") or 0.0)
        tp2 = float(payload.get("tp2") or 0.0)
        if entry <= 0 or sl <= 0 or tp1 <= 0:
            # Auto-fallback payloads are completed by the receiver.
            return True, "roi_levels_not_in_payload"
        side = str(payload.get("side") or "").strip().lower()
        try:
            leverage = float(payload.get("leverage") or 5)
        except (TypeError, ValueError):
            leverage = 5.0
        # ATR-calibrated brackets legitimately span 8%-12% ROI.  Validate an
        # explicit LangGraph bracket against its own ROI, not a fixed default,
        # otherwise every 11-12% SL is rejected as "sl_mismatch".
        try:
            sl_roi = payload.get("sl_roi_pct")
            tp1_roi = payload.get("tp1_roi_pct")
            sl_frac = float(sl_roi) / 100.0 if sl_roi is not None else float(
                getattr(self.settings, "sl_roi_pct", 0.08)
            )
            tp1_frac = float(tp1_roi) / 100.0 if tp1_roi is not None else float(
                getattr(self.settings, "tp1_roi_pct", 0.12)
            )
        except (TypeError, ValueError):
            sl_frac = float(getattr(self.settings, "sl_roi_pct", 0.08))
            tp1_frac = float(getattr(self.settings, "tp1_roi_pct", 0.12))
        return validate_roi_levels(
            entry,
            side,
            leverage,
            sl,
            tp1,
            tp2,
            sl_roi_pct=sl_frac,
            tp1_roi_pct=tp1_frac,
            tp2_roi_pct=float(getattr(self.settings, "tp2_roi_pct", 0.0)),
        )

    @retry(
        wait=wait_exponential_jitter(initial=0.5, max=3.0),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
        reraise=True,
    )
    async def _post_with_retry(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        """POST with automatic retry on network errors."""
        if not self._client:
            raise RuntimeError("WebhookService not initialized (use async context manager)")
        response = await self._client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response

    async def send_signal(self, payload: dict[str, Any], url: str | None = None) -> dict[str, Any]:
        """
        Send trade signal to external trading bot webhook.
        Returns response dict with success status and response data.

        ``url`` overrides the configured ``WEBHOOK_URL`` for a single dispatch
        (used to target one broker endpoint and avoid cross-broker duplicates).
        """
        if not self.settings.webhook_url:
            return {"success": False, "error": "Webhook URL not configured"}

        # Purely in-memory symbol normalization + trade execution pre-filter (allows reduce_only closes).
        from services.risk_guards import evaluate_symbol_prefilter, normalize_ticker

        if isinstance(payload, dict) and payload.get("symbol"):
            raw_sym = str(payload.get("symbol") or "").strip()
            norm_sym = normalize_ticker(raw_sym)
            if norm_sym and norm_sym != raw_sym.upper():
                payload = {**payload, "ccxt_symbol": payload.get("ccxt_symbol") or raw_sym, "symbol": norm_sym}

        is_reduce_only = bool(payload.get("reduce_only")) or str(
            payload.get("action") or payload.get("side") or ""
        ).strip().lower() in {"close", "exit", "flatten"}
        if not is_reduce_only:
            pf_res = evaluate_symbol_prefilter(
                str(payload.get("symbol") or payload.get("perp_ticker") or ""),
                side=str(payload.get("side") or payload.get("direction") or ""),
                allow_secondary_override=bool(payload.get("override_secondary_blacklist")),
            )
            if not pf_res["approved"]:
                return {"success": False, "error": str(pf_res["reason"])}

            # Optional: block legacy HTF entries while the micro-scalp engine owns entries.
            if bool(getattr(self.settings, "micro_scalp_block_htf_entries", False)) and str(
                payload.get("source_detail") or ""
            ).strip().lower() != "micro_scalp":
                logger.warning("MICRO_SCALP_HTF_ENTRY_BLOCKED | symbol={}", payload.get("symbol"))
                return {"success": False, "error": "htf_entries_blocked_by_micro_scalp"}

            # Hard whitelist: enforce strict 2-strategy whitelist or Strategy D exclusive mode
            # on NEW automated entries (reduce_only closes bypass above).
            from services.strategy_d_scalper import (
                is_core_two_strategy_allowed,
                is_strict_two_strategy_whitelist_enabled,
                is_strategy_d_allowed,
                is_strategy_d_exclusive_enabled,
            )

            _exclusive_d = is_strategy_d_exclusive_enabled(self.settings)
            _strict_two = is_strict_two_strategy_whitelist_enabled(self.settings)
            if _strict_two:
                _core_ok, _core_err = is_core_two_strategy_allowed(
                    payload.get("strategy_id"),
                    strategy=payload.get("strategy"),
                    source=payload.get("source"),
                )
                if not _core_ok:
                    logger.warning(
                        f"WEBHOOK_STRATEGY_BLOCKED | reason={_core_err} | strategy_id={payload.get('strategy_id')} | "
                        f"strategy={payload.get('strategy')} | source={payload.get('source')}"
                    )
                    return {"success": False, "error": _core_err}
            elif _exclusive_d:
                _sd_ok, _sd_err = is_strategy_d_allowed(
                    payload.get("strategy_id"),
                    strategy=payload.get("strategy"),
                    source=payload.get("source"),
                )
                if not _sd_ok:
                    logger.warning(
                        f"WEBHOOK_STRATEGY_BLOCKED | reason={_sd_err} | strategy_id={payload.get('strategy_id')} | "
                        f"strategy={payload.get('strategy')} | source={payload.get('source')}"
                    )
                    return {"success": False, "error": _sd_err}

            # Enforce SQLite Strategy Brain stopped-strategy & allowed_sides guard on NEW entries only.
            side_req_raw = str(payload.get("side") or payload.get("direction") or "").strip().upper()
            side_req = "LONG" if side_req_raw in {"LONG", "BUY"} else "SHORT" if side_req_raw in {"SHORT", "SELL"} else ""
            try:
                from services.strategy_brain_db import get_strategy_brain_db

                brain = get_strategy_brain_db()
                req_sid = str(payload.get("strategy_id") or "").strip()
                req_sid_l = req_sid.lower()
                allowed, reason = brain.is_strategy_allowed_for_entry(req_sid or None, side=side_req or None)
                # In legacy parallel mode (when strict 2-strategy whitelist and Strategy D
                # exclusive mode are BOTH disabled), allow POSITION_CHECKER and A-E aliases.
                if not allowed and not _exclusive_d and not _strict_two and req_sid_l in {
                    "position_checker",
                    "strategy_baseline",
                    "pulse15_scalp_guard",
                    "strategy_a",
                    "strategy_b",
                    "strategy_c",
                    "strategy_d",
                    "strategy_e",
                }:
                    # Still respect explicit active loss-pause if set, otherwise bypass stale stop.
                    if not str(reason or "").startswith("strategy_self_paused_audit"):
                        allowed = True
                        reason = "parallel_strategy_whitelist_bypass"
                if not allowed:
                    logger.warning(f"BRAIN_ENTRY_BLOCKED | strategy_id={req_sid or 'ACTIVE'} | side={side_req} | reason={reason}")
                    return {"success": False, "error": reason}
                if not req_sid:
                    snap = brain.get_brain_snapshot()
                    exec_mode = str((snap.get("control") or {}).get("execution_mode") or "").upper()
                    if exec_mode != "PARALLEL_ISOLATED":
                        active_id = str(snap.get("active_strategy_id") or "").strip()
                        if active_id:
                            payload["strategy_id"] = active_id
            except Exception:
                pass

        # Final policy + Qdrant veto guard for every direct webhook dispatch.
        origin = str(payload.get("origin") or "lg").strip().lower()
        requested_mode = str(payload.get("mode") or "LIVE").strip().upper()
        is_demo_trainer = bool(
            getattr(self.settings, "demo_training_lab_enabled", False)
            and requested_mode == "DEMO"
            and origin == "lg_demo_trainer"
        )

        # Block unauthorized Demo webhook dispatch; only the 1:1 Demo Practice Lab
        # (origin="lg_demo_trainer", mode="DEMO") is authorized when enabled.
        if (origin == "demo" or requested_mode == "DEMO") and not is_demo_trainer:
            broker_log = str(payload.get("exchange") or "").strip().lower()
            logger.warning(f"Blocked unauthorized Demo webhook dispatch to {broker_log}")
            return {"success": False, "error": "demo_webhook_dispatch_disabled"}

        side_raw = str(payload.get("side") or "").strip().upper()
        side_policy = "LONG" if side_raw in {"LONG", "BUY"} else "SHORT" if side_raw in {"SHORT", "SELL"} else ""
        if not is_demo_trainer:
            from services.strategy_policy import effective_allowed_sides

            if side_policy and side_policy not in set(effective_allowed_sides()):
                err_code = "long_entries_disabled_downtrend" if side_policy == "LONG" else "policy_side_blocked"
                return {"success": False, "error": err_code}
            if side_policy and str(os.getenv("QDRANT_RAG_ENABLED", "true")).strip().lower() not in {"0","false","no","off"}:
                try:
                    from services.qdrant_rag_memory import get_qdrant_rag_memory

                    rag = await asyncio.to_thread(
                        get_qdrant_rag_memory().retrieve_similar_experiences,
                        {
                            "symbol": payload.get("symbol") or payload.get("perp_ticker") or "",
                            "side": side_policy,
                            "strategy": payload.get("strategy") or payload.get("source") or "LANGGRAPH",
                            "change_1h_pct": float(payload.get("change_1h_pct") or 0.0),
                            "atr_pct": float(payload.get("atr_pct_15m") or payload.get("atr_pct") or 0.0),
                            "market_regime_15m": payload.get("market_regime_15m") or payload.get("bias_15m") or "neutral",
                        },
                    )
                    if rag.get("rag_risk_veto"):
                        return {
                            "success": False,
                            "error": f"RAG_HISTORICAL_VETO: {rag.get('veto_reasons')}",
                            "historical_loss_ids": rag.get("matching_historical_loss_ids"),
                        }
                except Exception as rag_err:
                    logger.debug("webhook RAG veto check skipped: %s", rag_err)

        # Determine broker-specific sizing
        broker = str(payload.get("exchange") or "").strip().lower()
        _sid_lower = str(payload.get("strategy_id") or payload.get("strategy") or "").strip().lower()
        is_position_checker = _sid_lower == "position_checker"
        is_strategy_d = _sid_lower == "strategy_d"
        is_parallel_scalp = _sid_lower in {
            "strategy_a",
            "strategy_b",
            "strategy_c",
            "strategy_d",
            "strategy_e",
            "pulse15_scalp_guard",
        } or _sid_lower.startswith("scalp_")

        if broker == "binance":
            balance_pct = float(getattr(self.settings, "binance_balance_pct", 0.20) or 0.20)
        elif broker == "okx":
            balance_pct = float(
                getattr(self.settings, "okx_balance_allocation_pct", 0.72) or 0.72
            )
        else:
            balance_pct = float(getattr(self.settings, "position_balance_pct", 0.50) or 0.50)

        # Hard 1:1 execution policy: BOTH LIVE and DEMO automated signals are
        # strictly 5x isolated with a uniform $5.00-$6.00 margin ($25-$30 notional)
        # on every broker. Never allow oversized $25+ demo margins or % of $50k balance.
        leverage = HARD_MAX_LEVERAGE
        policy_margin = float(policy_get("max_margin_usdt", MAX_MARGIN_USDT) or MAX_MARGIN_USDT)
        if is_demo_trainer:
            broker_min_margin = max(
                1.0, float(getattr(self.settings, "min_position_margin_usdt", 2.2) or 2.2)
            )
            broker_max_margin = max(
                broker_min_margin,
                float(getattr(self.settings, "max_position_margin_usdt", 2.5) or 2.5),
            )
        elif is_strategy_d:
            # Strategy D fixed micro profile: $2.20-$2.50 margin at 5x isolated.
            broker_min_margin = 2.2
            broker_max_margin = 2.5
        elif is_position_checker or is_parallel_scalp:
            broker_min_margin = 2.2
            broker_max_margin = 2.5
        else:
            # Aligned live small-balance rails: $2.20-$2.50 margin ($11-$12.50 notional at 5x).
            broker_min_margin = max(
                1.0, float(getattr(self.settings, "min_position_margin_usdt", 2.2) or 2.2)
            )
            broker_max_margin = max(
                broker_min_margin,
                float(getattr(self.settings, "max_position_margin_usdt", 2.5) or 2.5),
            )
        margin_usdt = float(
            payload.get("margin_usdt")
            if (is_demo_trainer or is_parallel_scalp) and payload.get("margin_usdt") is not None
            else getattr(self.settings, "max_position_margin_usdt", policy_margin) or policy_margin
        )
        margin_cap = min(broker_max_margin, max(broker_min_margin, policy_margin))
        margin_usdt = max(broker_min_margin, min(margin_cap, margin_usdt))
        max_notional = max(
            broker_min_margin * leverage,
            min(MAX_NOTIONAL_USDT, margin_usdt * leverage),
        )

        # ATR-calibrated SL ROI (8%-12%) and fixed 12% TP1.  For LangGraph
        # payloads preserve the ROI that matches the actual bracket prices;
        # overwriting them with a fixed 8%/12% caused the receiver's strict
        # guard to reject every 9-12% ATR stop as a mismatch.
        raw_sl_roi_pct = payload.get("sl_roi_pct")
        raw_tp1_roi_pct = payload.get("tp1_roi_pct")
        _is_lg = str(payload.get("origin") or "").strip().lower().startswith("lg")
        if is_demo_trainer and raw_sl_roi_pct is not None:
            sl_roi_pct_out = round(max(8.0, min(12.0, float(raw_sl_roi_pct))), 4)
        elif _is_lg and raw_sl_roi_pct is not None:
            sl_roi_pct_out = round(max(1.0, min(12.0, float(raw_sl_roi_pct))), 4)
        else:
            sl_roi_pct_out = round(float(getattr(self.settings, "sl_roi_pct", 0.08)) * 100.0, 4)

        if is_demo_trainer:
            # DEMO practice keeps the 1:1 single-TP training bracket.
            tp1_roi_pct_out = 12.0
            tp2_roi_pct_out = 0.0
            single_tp_out = True
            tp1_close_out = 1.0
            tp2_close_out = 0.0
            tp2_price_out = 0.0
        else:
            if _is_lg and raw_tp1_roi_pct is not None:
                tp1_roi_pct_out = round(max(1.0, min(15.0, float(raw_tp1_roi_pct))), 4)
            else:
                tp1_roi_pct_out = round(float(policy_get("tp1_roi", 0.08)) * 100.0, 4)
            raw_tp2 = payload.get("tp2") or payload.get("take_profit_2")
            try:
                tp2_price_out = float(raw_tp2) if raw_tp2 else 0.0
            except (TypeError, ValueError):
                tp2_price_out = 0.0
            tp2_roi_pct_out = round(
                float(payload.get("tp2_roi_pct") or policy_get("tp2_roi", 0.10) * 100.0),
                4,
            )
            single_tp_out = False if (tp2_price_out > 0 or is_strategy_d or payload.get("single_tp") is False) else bool(policy_get("single_tp_only", False))
            tp1_close_out = float(payload.get("tp1_close_pct") or policy_get("tp1_close_pct", 0.5))
            tp2_close_out = float(payload.get("tp2_close_pct") or policy_get("tp2_close_pct", 0.5))
            if single_tp_out:
                # Single 100% TP1, zero TP2: never let a stale payload TP2 or
                # a 60/40 split leak back into the execution bracket.
                tp1_close_out = 1.0
                tp2_close_out = 0.0
                tp2_price_out = 0.0
                tp2_roi_pct_out = 0.0

        # Inject the shared webhook secret into the JSON body — the execution
        # receiver validates payload["secret"] (not just the HMAC header).
        if isinstance(payload, dict):
            payload = {
                **payload,
                "origin": "lg_demo_trainer" if is_demo_trainer else (str(payload.get("origin") or "lg").strip() or "lg"),
                "mode": "DEMO" if is_demo_trainer else "LIVE",
                "size_mode": "fixed_margin" if is_demo_trainer else "balance_pct",
                "balance_pct": balance_pct,
                "leverage": leverage,
                "margin_usdt": margin_usdt,
                "min_margin_usdt": broker_min_margin,
                "max_margin_usdt": broker_max_margin,
                "max_notional_usdt": max_notional,
                "margin_mode": "isolated",
                "market_type": "PERPETUAL",
                "sl_roi_pct": sl_roi_pct_out,
                "tp1_roi_pct": tp1_roi_pct_out,
                "single_tp": single_tp_out,
                "tp2": tp2_price_out,
                "tp2_roi_pct": tp2_roi_pct_out,
                "tp1_close_pct": tp1_close_out,
                "tp2_close_pct": tp2_close_out,
            }
            if self.settings.webhook_secret:
                payload = {**payload, "secret": self.settings.webhook_secret}

            # Canonical strategy badge for end-to-end panel attribution.
            try:
                from services.strategy_labels import strategy_display_label

                _sid = str(payload.get("strategy_id") or payload.get("strategy") or "").strip()
                if _sid:
                    payload["strategy_id"] = _sid
                    payload["strategy_label"] = strategy_display_label(_sid)
                    payload["strategy"] = payload["strategy_label"]
                    payload["strategy_detail"] = str(payload.get("strategy_detail") or _sid)
                payload.setdefault("source", "LANGGRAPH")
            except Exception:
                pass

            # Enrich non-reduce-only LangGraph entries with unified Redis queue metadata & idempotency.
            if not is_reduce_only:
                q_env = build_redis_queue_envelope(payload, broker=broker)
                idemp_key = q_env["idempotency_key"]
                now_ts = float(q_env["enqueued_at_ts"])
                with _PRODUCER_DEDUP_LOCK:
                    prev_exp = _PRODUCER_IDEMP_SEEN.get(idemp_key, 0.0)
                    if prev_exp > now_ts:
                        logger.info("REDIS_QUEUE_PRODUCER_DUP_SKIP | key=%s", idemp_key)
                        return {"success": False, "skipped": True, "error": "duplicate_signal_id", "idempotency_key": idemp_key}
                    _PRODUCER_IDEMP_SEEN[idemp_key] = float(q_env["expires_at_ts"])
                payload = {**payload, **q_env}

        # LangGraph LIVE brackets are ATR-calibrated and tick-rounded by the
        # receiver's authoritative validator; the local pre-check compares
        # against unrounded prices and falsely rejects valid 8-12% ROI stops.
        if not is_demo_trainer and not origin.startswith("lg"):
            roi_ok, roi_reason = self._validate_roi_bracket(payload)
            if not roi_ok:
                logger.error(f"Webhook blocked: {roi_reason} | payload={payload.get('symbol')}")
                return {"success": False, "error": roi_reason}

        # When native exchange TP orders are disabled, strip TP1/TP2 after local
        # bracket validation so exchanges attach protective SL only and manual
        # market exits control taking profit without TP limit interference.
        _disable_native_tp = (
            str(
                getattr(
                    self.settings,
                    "disable_native_tp_orders",
                    os.getenv("DISABLE_NATIVE_TP_ORDERS", "false"),
                )
            )
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        if not is_demo_trainer and not is_reduce_only and _disable_native_tp and isinstance(payload, dict):
            payload = {
                **payload,
                "backstop_only": True,
                "single_tp": False,
                "tp1": 0.0,
                "tp2": 0.0,
                "take_profit": 0.0,
                "take_profit_2": 0.0,
                "tp": 0.0,
                "tp1_roi_pct": 0.0,
                "tp2_roi_pct": 0.0,
                "tp1_close_pct": 0.0,
                "tp2_close_pct": 0.0,
            }

        if is_demo_trainer:
            # Always route DEMO practice dispatches to /webhook/all (strictly DEMO, never LIVE).
            base = str(self.settings.webhook_url or "").strip()
            parts = urllib.parse.urlsplit(base)
            target_url = (
                urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/webhook/all", "", ""))
                if parts.scheme and parts.netloc
                else (url or base)
            )
        else:
            target_url = url or self._resolve_target_url(payload)

        # Direct position_checker orders must execute synchronously so the
        # engine sees the real fill (and can rotate on failure) instead of a
        # 202 async ack. Preserve any existing query string.
        if payload.get("immediate_sync") or payload.get("sync"):
            parts = urllib.parse.urlsplit(target_url)
            query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
            if not any(k == "sync" for k, _ in query):
                query.append(("sync", "true"))
            target_url = urllib.parse.urlunsplit(
                (
                    parts.scheme,
                    parts.netloc,
                    parts.path,
                    urllib.parse.urlencode(query),
                    parts.fragment,
                )
            )

        # Add signature if secret configured
        headers = {"Content-Type": "application/json"}
        signature = self._generate_signature(payload)
        if signature:
            headers["X-Signature"] = signature
            headers["X-Timestamp"] = str(int(time.time()))

        try:
            response = await self._post_with_retry(
                target_url,
                payload,
                headers,
            )
            logger.info(f"Webhook delivered successfully: {response.status_code}")
            return {
                "success": True,
                "status_code": response.status_code,
                "response": response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text,
            }
        except httpx.HTTPStatusError as e:
            detail = (e.response.text or "")[:300]
            logger.error(f"Webhook HTTP error: {e.response.status_code} - {detail}")
            return {
                "success": False,
                "error": f"HTTP {e.response.status_code}: {detail}",
                "status_code": e.response.status_code,
                "response": detail,
            }
        except httpx.RequestError as e:
            logger.error(f"Webhook network error after retries: {e}")
            return {
                "success": False,
                "error": f"Network error: {str(e)}",
            }
        except Exception as e:
            logger.error(f"Webhook unexpected error: {e}")
            return {
                "success": False,
                "error": f"Unexpected error: {str(e)}",
            }

    async def send_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Send multiple signals concurrently."""
        tasks = [self.send_signal(p) for p in payloads]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        processed = []
        for payload, result in zip(payloads, results):
            if isinstance(result, Exception):
                processed.append({"success": False, "error": str(result)})
            else:
                processed.append(result)
        return processed


import asyncio  # noqa: E402


# Singleton instance getter
_webhook_service: WebhookService | None = None


async def get_webhook_service() -> WebhookService:
    """Get or create singleton WebhookService."""
    global _webhook_service
    if _webhook_service is None:
        _webhook_service = WebhookService()
        await _webhook_service.__aenter__()
    return _webhook_service


async def close_webhook_service() -> None:
    """Close singleton WebhookService."""
    global _webhook_service
    if _webhook_service:
        await _webhook_service.close()
        _webhook_service = None