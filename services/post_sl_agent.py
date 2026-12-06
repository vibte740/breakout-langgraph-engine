"""Real-time post-SL forensic learning + entry enforcement.

Tracks every open LIVE position's entry market regime, and the moment a LIVE
position closes on Stop-Loss (or negative PnL) it:

  1. matches the close to its entry snapshot,
  2. runs a DeepSeek post-mortem (deterministic fallback) to extract a
     concrete condition->action rule,
  3. stores the lesson in Qdrant ``strategy_lessons_memory`` and appends it to
     ``data/live_strategy_policy.json`` under ``post_sl_rules``,
  4. applies a 15-minute ``(symbol, side)`` lockout.

The ``should_block`` gate is then consulted by the entry pipeline (nodes +
hunter) before any new LONG/SHORT dispatch. It only blocks (a) the 15-minute
same-symbol/side cooldown and (b) EXTREME counter-trend chasing (>+2.5% 1h pump
for SHORT / <-2.5% 1h dump for LONG with the 15m close on the wrong side of
EMA20). Same-direction loss counters are kept for analytics but never pause a
whole side, which previously froze LIVE entries for hours.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

POST_SL_LOCKOUT_SECONDS = 900.0
POST_SL_DIRECTION_PAUSE_COUNT = 2
# Extreme counter-trend chasing threshold (%). Only a >+2.5% 1h pump (SHORT) or
# <-2.5% 1h dump (LONG) with the 15m close on the wrong side of EMA20 blocks.
COUNTER_TREND_CHANGE_1H_PCT = 2.5

# Deterministic rule flags the post-mortem can emit.  Each flag is a predicate
# that the ``should_block`` gate can evaluate against a candidate's structure.
# Calibrated: only block EXTREME counter-trend chasing (active pump/dump), not
# every minor EMA20 touch.  Pullback bounces near EMA20/VWAP (within 0.25%)
# with trend structure intact are ALLOWED.
SIDE_RULE_FLAGS = {
    "SHORT": ["15m_close_above_ema20_and_1h_pump_gt_2p2"],
    "LONG": ["15m_close_below_ema20_and_1h_dump_lt_2p2"],
}


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _norm_symbol(symbol: str) -> str:
    s = str(symbol or "").upper()
    for suffix in ("-USDT-SWAP", "-SWAP", "USDT"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s


def resolve_post_sl_state_path() -> Path:
    env = os.getenv("POST_SL_STATE_PATH", "").strip()
    if env:
        return Path(env)
    for candidate in (Path("/app/data"), Path("data")):
        if candidate.exists() and os.access(candidate, os.W_OK):
            return candidate / "post_sl_state.json"
    return Path("data/post_sl_state.json")


class PostSLAgent:
    """Post-SL forensic learning + enforcement singleton."""

    def __init__(self, settings: Any | None = None) -> None:
        from config.settings import get_settings

        self.settings = settings or get_settings()
        self.state_path = resolve_post_sl_state_path()
        self._entry_snapshots: dict[str, dict[str, Any]] = {}
        self._symbol_side_lockout: dict[str, float] = {}
        self._direction_lockout: dict[str, float] = {}
        self._same_side_sl: dict[str, int] = {}
        self._rules: list[dict[str, Any]] = []
        self._load()

    # -- persistence -------------------------------------------------
    def _load(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            self._symbol_side_lockout = {k: float(v) for k, v in (raw.get("symbol_side_lockout") or {}).items()}
            self._direction_lockout = {k: float(v) for k, v in (raw.get("direction_lockout") or {}).items()}
            self._same_side_sl = {k: int(v) for k, v in (raw.get("same_side_sl") or {}).items()}
            self._rules = list(raw.get("rules") or [])
        except Exception:
            self._symbol_side_lockout = {}
            self._direction_lockout = {}
            self._same_side_sl = {}
            self._rules = []

    def _save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "symbol_side_lockout": self._symbol_side_lockout,
                        "direction_lockout": self._direction_lockout,
                        "same_side_sl": self._same_side_sl,
                        "rules": self._rules,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp, self.state_path)
        except Exception as exc:
            logger.warning("post_sl state write failed: %s", exc)

    # -- entry snapshot tracking ------------------------------------
    @staticmethod
    def snapshot_key(broker: str, symbol: str, side: str) -> str:
        return f"{str(broker).lower()}:{_norm_symbol(symbol)}:{str(side).upper()}"

    def record_entry(self, position: dict[str, Any], regime: dict[str, Any]) -> None:
        key = self.snapshot_key(
            position.get("broker"), position.get("symbol"), position.get("side")
        )
        self._entry_snapshots[key] = {
            "symbol": position.get("symbol"),
            "side": str(position.get("side") or "").upper(),
            "broker": position.get("broker"),
            "entry_price": position.get("entry_price"),
            "leverage": position.get("leverage"),
            "ts": time.time(),
            "regime": dict(regime or {}),
        }

    def forget(self, broker: str, symbol: str, side: str) -> None:
        self._entry_snapshots.pop(self.snapshot_key(broker, symbol, side), None)

    # -- post-mortem -------------------------------------------------
    async def learn_from_closed(self, closed_trades: list[dict[str, Any]]) -> int:
        learned = 0
        for trade in closed_trades:
            if not isinstance(trade, dict):
                continue
            exit_reason = str(trade.get("exit_reason") or "").upper()
            net_pnl = _f(trade.get("net_realized_pnl") or trade.get("net_pnl"))
            if exit_reason == "SL" or net_pnl < 0:
                try:
                    from services.risk_guards import record_symbol_trade_outcome

                    record_symbol_trade_outcome(trade.get("symbol"), net_pnl, exit_reason)
                except Exception:
                    pass
            if exit_reason != "SL" and net_pnl >= 0:
                continue
            if await self._post_mortem(trade):
                learned += 1
        self._save()
        return learned

    async def _post_mortem(self, trade: dict[str, Any]) -> bool:
        symbol = _norm_symbol(trade.get("symbol"))
        side = str(trade.get("side") or "").upper()
        key = self.snapshot_key(
            trade.get("broker") or "", trade.get("symbol") or symbol, side
        )
        snapshot = self._entry_snapshots.get(key) or {}
        regime = snapshot.get("regime") or {}

        # Deterministic structural flags (always available; DeepSeek only
        # enriches the narrative when reachable).
        flags: list[str] = []
        if side == "SHORT":
            # Only flag extreme counter-trend: close above EMA20 AND 1h pump > 2.2%
            if (_f(regime.get("15m_close_above_ema20")) > 0 or _f(regime.get("15m_close_vs_ema20")) > 0) and _f(regime.get("1h_change_pct")) > COUNTER_TREND_CHANGE_1H_PCT:
                flags.append("15m_close_above_ema20_and_1h_pump_gt_2p2")
        else:
            # Only flag extreme counter-trend: close below EMA20 AND 1h dump < -2.2%
            if (_f(regime.get("15m_close_below_ema20")) > 0 or _f(regime.get("15m_close_vs_ema20")) < 0) and _f(regime.get("1h_change_pct")) < -COUNTER_TREND_CHANGE_1H_PCT:
                flags.append("15m_close_below_ema20_and_1h_dump_lt_2p2")
        if not flags:
            flags = SIDE_RULE_FLAGS.get(side, [])[:1]

        reason = (
            f"LIVE {side} {trade.get('symbol')} stopped out "
            f"({_f(trade.get('net_realized_pnl') or trade.get('net_pnl')):+.2f} USDT). "
            f"Block the same mistake: {', '.join(flags)}."
        )

        # Best-effort DeepSeek narrative (never blocks the deterministic rule).
        narrative = reason
        try:
            narrative = await self._deepseek_narrative(trade, regime, flags, reason)
        except Exception as exc:
            logger.debug("post_sl DeepSeek narrative skipped: %s", exc)

        rule = {
            "side": side,
            "symbol": trade.get("symbol"),
            "exit_reason": trade.get("exit_reason") or "SL",
            "net_pnl": round(_f(trade.get("net_realized_pnl") or trade.get("net_pnl")), 6),
            "block_if": flags,
            "reason": reason,
            "narrative": narrative,
            "ts": time.time(),
        }

        # 1. Qdrant lesson.
        try:
            from services.qdrant_rag_memory import get_qdrant_rag_memory

            rag = get_qdrant_rag_memory()
            rag.record_lesson(
                {
                    "narrative": narrative,
                    "kind": "post_sl_rule",
                    "side": side,
                    "symbol": trade.get("symbol"),
                    "block_if": flags,
                    "net_pnl": rule["net_pnl"],
                    "mode": "LIVE",
                }
            )
        except Exception as exc:
            logger.warning("post_sl Qdrant lesson failed: %s", exc)

        # 2. Policy rules.
        self._rules.append(rule)
        self._rules = self._rules[-200:]
        self._append_policy_rule(rule)

        # 3. (symbol, side) 15-minute lockout.
        self._symbol_side_lockout[f"{symbol}:{side}"] = time.time() + POST_SL_LOCKOUT_SECONDS

        # 4. Same-direction loss counter (analytics only; never pauses a side).
        self._same_side_sl[side] = self._same_side_sl.get(side, 0) + 1

        logger.info(
            "POST_SL_LEARNED | symbol=%s side=%s flags=%s same_side=%d",
            trade.get("symbol"), side, flags, self._same_side_sl[side],
        )
        # 5. Immediate Telegram notification for newly learned lesson (deduplicated).
        try:
            from services.lesson_notifier import get_lesson_notifier

            await get_lesson_notifier(settings=self.settings).notify_lesson(
                {
                    "source": "Post-SL Forensic",
                    "symbol": str(trade.get("symbol") or symbol),
                    "side": side,
                    "net_pnl": rule["net_pnl"],
                    "narrative": narrative,
                    "rule_applied": ", ".join(flags) if flags else "post_sl_rule",
                }
            )
        except Exception as notify_exc:
            logger.debug("post_sl lesson Telegram notification skipped: %s", notify_exc)
        return True

    async def _deepseek_narrative(
        self,
        trade: dict[str, Any],
        regime: dict[str, Any],
        flags: list[str],
        fallback: str,
    ) -> str:
        key = str(getattr(self.settings, "deepseek_api_key", "") or "").strip()
        if not key:
            return fallback
        try:
            from services.llm_service import build_chat_model, extract_json_object

            llm = build_chat_model(
                api_key=self.settings.deepseek_api_key,
                api_base=self.settings.deepseek_api_base,
                model=self.settings.deepseek_model,
                max_tokens=80,
                timeout=12.0,
            )
            prompt = (
                "You are a post-Stop-Loss forensic agent. A LIVE position just hit SL. "
                "Output one concise JSON rule: "
                f"trade={trade.get('symbol')} {trade.get('side')} "
                f"regime={json.dumps(regime, default=str)[:400]} "
                f"flags={flags}. "
                '{"reason":"<20 words>"}'
            )
            resp = await asyncio.wait_for(llm.ainvoke(prompt), timeout=12.0)
            content = getattr(resp, "content", resp)
            parsed = extract_json_object(content if isinstance(content, str) else str(content))
            if isinstance(parsed, dict) and parsed.get("reason"):
                return f"{fallback} {parsed['reason']}"
        except Exception:
            pass
        return fallback

    def _append_policy_rule(self, rule: dict[str, Any]) -> None:
        try:
            from services.strategy_policy import load_policy, save_policy
            from services.system_change_alerts import notify_system_change

            policy = load_policy(force=True)
            rules = list(policy.get("post_sl_rules") or [])
            before_count = len(rules)
            rules.append(rule)
            policy["post_sl_rules"] = rules[-200:]
            # The specific post-SL alert below carries the rule context, so the
            # generic policy writer must not emit a duplicate message.
            save_policy(policy, notify_change=False)
            notify_system_change(
                event_type="POST_SL_POLICY_RULE",
                trigger_source="Post-SL Forensic Agent",
                old_strategy="POLICY",
                new_strategy="POLICY",
                status="ACTIVE",
                impact_summary=(
                    "Added a post-SL guard rule for "
                    f"{rule.get('symbol') or 'symbol'} {rule.get('side') or ''}; "
                    "future entries matching the rule are filtered."
                ),
                param_diff={
                    "post_sl_rules": {
                        "before": f"{before_count} rules",
                        "after": f"{len(rules)} rules",
                    },
                    "new_rule": {
                        "before": None,
                        "after": rule.get("block_if") or rule.get("reason"),
                    },
                },
                reason=str(
                    rule.get("reason")
                    or rule.get("narrative")
                    or "Post-SL forensic rule"
                ),
                metadata={
                    "symbol": rule.get("symbol"),
                    "side": rule.get("side"),
                    "exit_reason": rule.get("exit_reason"),
                    "net_pnl": rule.get("net_pnl"),
                },
            )
        except Exception as exc:
            logger.warning("post_sl policy append failed: %s", exc)

    # -- enforcement -------------------------------------------------
    def should_block(
        self,
        side: str,
        symbol: str,
        market_data: Any | None = None,
    ) -> tuple[bool, str]:
        side = str(side or "").upper()
        sym = _norm_symbol(symbol)
        now = time.time()

        if self._symbol_side_lockout.get(f"{sym}:{side}", 0.0) > now:
            return True, f"post_sl_symbol_side_lockout:{sym}:{side}"

        # Structured rule flags from the learned policy. Only the extreme
        # pump/dump condition can block; legacy RSI/bare-EMA flags are inert.

        # Direction-wide pauses are intentionally NOT enforced. A losing streak
        # used to freeze one entire side for hours while the engine stayed flat;
        # the 15-minute symbol cooldown + extreme counter-trend rule are enough.
        if market_data is not None:
            for rule in self._rules:
                if str(rule.get("side") or "").upper() != side:
                    continue
                for flag in rule.get("block_if") or []:
                    if self._flag_matches(flag, side, market_data):
                        return True, f"post_sl_rule:{flag}"
        return False, ""

    @staticmethod
    def _flag_matches(flag: str, side: str, md: Any) -> bool:
        try:
            close = _f(getattr(md, "closed_candle_close_15m", getattr(md, "close", 0)))
            ema20 = _f(getattr(md, "ema_20_15m", 0))
            vwap = _f(getattr(md, "vwap_15m", 0))
            rsi = _f(getattr(md, "rsi_15m", 50), 50)
            change_1h = _f(getattr(md, "change_1h_pct", 0))
        except Exception:
            return False
        if flag in {"15m_close_above_ema20_and_1h_pump_gt_2p2", "15m_close_above_ema20_and_1h_pump_gt_1p8"}:
            return close > ema20 > 0 and change_1h > COUNTER_TREND_CHANGE_1H_PCT
        if flag in {"15m_close_below_ema20_and_1h_dump_lt_2p2", "15m_close_below_ema20_and_1h_dump_lt_1p8"}:
            return close < ema20 and ema20 > 0 and change_1h < -COUNTER_TREND_CHANGE_1H_PCT
        # Legacy advisory flags: only the extreme counter-trend condition blocks.
        # RSI-only and bare EMA20 flags are inert (no longer block a trade).
        if flag in {"15m_rsi_gt_68", "15m_rsi_lt_32", "15m_close_above_ema20", "15m_close_below_ema20"}:
            return False
        return False


_agent: PostSLAgent | None = None


def get_post_sl_agent(settings: Any | None = None) -> PostSLAgent:
    global _agent
    if _agent is None:
        _agent = PostSLAgent(settings=settings)
    return _agent


__all__ = [
    "POST_SL_DIRECTION_PAUSE_COUNT",
    "POST_SL_LOCKOUT_SECONDS",
    "PostSLAgent",
    "get_post_sl_agent",
    "resolve_post_sl_state_path",
]
