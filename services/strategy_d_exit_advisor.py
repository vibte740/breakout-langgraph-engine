"""DeepSeek exit advisor for the Strategy D per-position session loop.

The deterministic adaptive engine remains the source of truth and always owns
hard stops and the 300s cap. This advisor is only consulted on *soft* exits
(TP1, trailing give-back, stagnation, weak momentum) and may:

* ``HOLD``   - keep the position open for a short grace window (30s),
* ``PARTIAL``- close half now and let the rest trail,
* ``CLOSE``  - take the deterministic exit immediately.

Every call is timeout-bounded, budget-guarded by ``services.llm_service`` and
fails open to the deterministic decision, so a DeepSeek outage can never block
a position exit.
"""
from __future__ import annotations

import logging
from typing import Any

from config.settings import get_settings
from services.llm_service import build_chat_model, extract_json_object, extract_response_text

logger = logging.getLogger(__name__)

_EXIT_ADVISOR_PROMPT = """You are the per-position profit manager for a
fee-aware crypto perpetual-futures scalper. A deterministic engine has flagged
a SOFT exit and asks you one question: should this position HOLD a little
longer, PARTIAL close half, or CLOSE now?

Answer with STRICT JSON only:
{"action":"HOLD"|"PARTIAL"|"CLOSE","confidence":0.0-1.0,"reason":"<short>"}

Guidance:
- HOLD only when momentum is still clearly in the trade's favour and the
  current net PnL is still positive; never HOLD a losing position.
- PARTIAL when the trade is green but momentum is fading.
- CLOSE when the edge is gone, the peak has already given back, or the reason
  is stagnation/weak momentum.
- Prefer taking profit over hoping. This system pays round-trip taker fees on
  every trade, so an unrealised gain can become a loss quickly."""


class StrategyDExitAdvisor:
    """Thin, cached DeepSeek client for soft-exit decisions."""

    def __init__(self, settings: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._llm: Any | None = None
        self._failed = False

    def _get_llm(self) -> Any | None:
        if self._llm is not None:
            return self._llm
        if self._failed:
            return None
        api_key = str(getattr(self.settings, "deepseek_api_key", "") or "").strip()
        if not api_key:
            self._failed = True
            return None
        try:
            self._llm = build_chat_model(
                api_key=api_key,
                api_base=str(getattr(self.settings, "deepseek_api_base", "") or "").strip(),
                model=str(getattr(self.settings, "deepseek_model", "") or "deepseek-chat"),
                max_tokens=120,
                timeout=3.0,
            )
        except Exception as exc:  # pragma: no cover - depends on runtime deps
            self._failed = True
            logger.warning("STRATEGY_D_EXIT_ADVISOR_INIT_FAILED: %s", exc)
        return self._llm

    async def advise(self, sess: Any, *, reason: str, now: float) -> dict[str, Any] | None:
        llm = self._get_llm()
        if llm is None:
            return None
        try:
            notional = max(float(getattr(sess, "notional_usdt", 0.0) or 0.0), 1e-9)
            net = float(getattr(sess, "net_pnl_usdt", 0.0) or 0.0)
            payload = {
                "session": str(getattr(sess, "session_id", "")),
                "symbol": str(getattr(sess, "symbol", "")),
                "side": str(getattr(sess, "side", "")),
                "lane": str(getattr(sess, "exit_lane", "extend")),
                "soft_exit_reason": reason,
                "hold_seconds": round(float(getattr(sess, "hold_seconds", 0.0) or 0.0), 1),
                "entry_price": float(getattr(sess, "entry_price", 0.0) or 0.0),
                "current_price": float(getattr(sess, "current_price", 0.0) or 0.0),
                "notional_usdt": round(notional, 4),
                "net_pnl_usdt": round(net, 4),
                "net_pnl_pct": round(net / notional * 100.0, 4),
                "peak_net_pnl_pct": round(float(getattr(sess, "peak_net_pnl_pct", 0.0) or 0.0), 4),
                "trough_net_pnl_pct": round(float(getattr(sess, "trough_net_pnl_pct", 0.0) or 0.0), 4),
                "atr_pct": round(float(getattr(sess, "atr_frac", 0.0) or 0.0) * 100.0, 4),
                "tp1_done": bool(getattr(sess, "tp1_done", False)),
            }
            import asyncio
            import json

            response = await asyncio.wait_for(
                llm.ainvoke(
                    [
                        {"role": "system", "content": _EXIT_ADVISOR_PROMPT},
                        {
                            "role": "user",
                            "content": "SOFT_EXIT_CONTEXT\n"
                            + json.dumps(payload, indent=2, default=str),
                        },
                    ]
                ),
                timeout=3.0,
            )
        except Exception as exc:
            logger.warning(
                "STRATEGY_D_EXIT_ADVISOR_FALLBACK | session=%s reason=%s error=%s",
                getattr(sess, "session_id", ""),
                reason,
                type(exc).__name__,
            )
            return None

        parsed = extract_json_object(extract_response_text(response))
        if not isinstance(parsed, dict):
            return None
        action = str(parsed.get("action") or "").strip().upper()
        if action not in {"HOLD", "PARTIAL", "CLOSE"}:
            return None
        try:
            confidence = float(parsed.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return {
            "action": action,
            "confidence": max(0.0, min(1.0, confidence)),
            "reason": str(parsed.get("reason") or "")[:160],
        }
