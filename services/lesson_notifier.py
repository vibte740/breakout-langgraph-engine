"""Scheduled & real-time Telegram notifier for newly learned lessons from older trades.

Responsibilities:
  1. Persist SHA-256 fingerprints of every notified lesson in
     ``data/sent_lessons_state.json`` so each newly learned lesson is sent to
     Telegram **once** and never spammed across ticks or container restarts.
  2. Real-time hook (``notify_lesson``) called by ``PostSLAgent`` and
     ``SelfImprovementGraph`` whenever a brand-new lesson is created.
  3. Recurring background schedule (default every 1 hour, configurable via
     ``LESSON_NOTIFY_INTERVAL_SECONDS``) that scans older closed trades from
     the live gateway, ``data/post_sl_state.json``, and
     ``data/strategy_evolution_history.jsonl``, extracts deterministic
     statistical pattern lessons, and dispatches every newly learned lesson
     via Telegram Bot (individual messages for 1-3 new lessons, or a clean
     grouped digest when >3 new lessons arrive in one tick).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from config.settings import get_settings

logger = logging.getLogger(__name__)

DEFAULT_LESSON_INTERVAL_SECONDS = 3600.0
STARTUP_SCAN_DELAY_SECONDS = 30.0
MAX_SENT_FINGERPRINTS = 2000
MAX_RECENT_LESSONS = 50


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def resolve_sent_lessons_path() -> Path:
    env = str(os.getenv("SENT_LESSONS_STATE_PATH") or "").strip()
    if env:
        return Path(env)
    return Path(os.getenv("DATA_DIR", "data")) / "sent_lessons_state.json"


def lesson_fingerprint(lesson: dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint for deduplicating lessons across restarts."""
    canonical = "|".join(
        [
            str(lesson.get("source") or "").strip().lower(),
            str(lesson.get("symbol") or "").strip().upper(),
            str(lesson.get("side") or "").strip().upper(),
            str(lesson.get("rule_applied") or "").strip().lower(),
            str(lesson.get("narrative") or lesson.get("reason") or "").strip().lower()[:240],
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def extract_lessons_from_older_trades(
    trades: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically mine high-signal lessons from older closed trades (zero LLM cost)."""
    if not trades:
        return []

    lessons: list[dict[str, Any]] = []
    by_sym_side: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_side: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for t in trades:
        if not isinstance(t, dict):
            continue
        sym = str(t.get("symbol") or "").strip().upper()
        side = str(t.get("side") or "").strip().upper()
        if not sym or side not in {"LONG", "SHORT"}:
            continue
        by_sym_side[(sym, side)].append(t)
        by_side[side].append(t)

    # 1. Recurring losing (symbol, side) clusters (>= 3 trades, net negative, win rate <= 35%)
    for (sym, side), rows in sorted(by_sym_side.items()):
        if len(rows) < 3:
            continue
        pnls = [_f(r.get("net_realized_pnl", r.get("net_pnl", 0.0))) for r in rows]
        total_pnl = sum(pnls)
        losses = sum(1 for p in pnls if p < 0)
        sl_hits = sum(1 for r in rows if str(r.get("exit_reason") or "").upper() == "SL")
        win_rate = (len(rows) - losses) / len(rows)
        if total_pnl < 0 and losses >= 3 and win_rate <= 0.35:
            lessons.append(
                {
                    "source": "Older Trades Audit",
                    "symbol": sym,
                    "side": side,
                    "net_pnl": round(total_pnl, 4),
                    "stats_summary": f"{losses}/{len(rows)} losses ({sl_hits} SL hits), WR={win_rate*100:.0f}%",
                    "narrative": (
                        f"Repeated losses on {sym} {side} across {len(rows)} older trades "
                        f"(net {total_pnl:+.2f} USDT, {sl_hits} SL hits). Tighten structure/volume confirmation "
                        f"or avoid chasing {side} setups on {sym}."
                    ),
                    "rule_applied": f"older_trades_loss_cluster:{sym}:{side}:n{len(rows)}",
                }
            )

    # 2. Side-level SL concentration (>= 4 trades on a side, SL rate >= 65%, net negative)
    for side, rows in sorted(by_side.items()):
        if len(rows) < 4:
            continue
        pnls = [_f(r.get("net_realized_pnl", r.get("net_pnl", 0.0))) for r in rows]
        total_pnl = sum(pnls)
        sl_hits = sum(1 for r in rows if str(r.get("exit_reason") or "").upper() == "SL")
        sl_rate = sl_hits / len(rows)
        if total_pnl < 0 and sl_rate >= 0.65:
            lessons.append(
                {
                    "source": "Older Trades Audit",
                    "symbol": "",
                    "side": side,
                    "net_pnl": round(total_pnl, 4),
                    "stats_summary": f"{sl_hits}/{len(rows)} SL hits ({sl_rate*100:.0f}%) on {side}",
                    "narrative": (
                        f"High SL concentration on older {side} trades ({sl_hits}/{len(rows)} = "
                        f"{sl_rate*100:.0f}%, net {total_pnl:+.2f} USDT). Require stronger 15m/1h HTF "
                        f"alignment and tighter spread/regime confirmation before {side} entries."
                    ),
                    "rule_applied": f"older_trades_side_sl_rate:{side}:n{len(rows)}",
                }
            )
        elif total_pnl > 0:
            wins = sum(1 for p in pnls if p > 0)
            win_rate = wins / len(rows)
            if wins >= 3 and win_rate >= 0.65:
                lessons.append(
                    {
                        "source": "Older Trades Audit",
                        "symbol": "",
                        "side": side,
                        "net_pnl": round(total_pnl, 4),
                        "stats_summary": f"{wins}/{len(rows)} wins ({win_rate*100:.0f}%) on {side}",
                        "narrative": (
                            f"Positive expectancy on older {side} trades ({wins}/{len(rows)} wins = "
                            f"{win_rate*100:.0f}%, net {total_pnl:+.2f} USDT). Favor {side} continuation "
                            f"setups when regime aligns."
                        ),
                        "rule_applied": f"older_trades_side_edge:{side}:n{len(rows)}",
                    }
                )

    return lessons


class LessonNotifierService:
    """Manages persistent lesson deduplication, real-time alerts, and scheduled older-trade audits."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: Any | None = None,
        telegram_service: Any | None = None,
        state_path: Path | None = None,
        interval_seconds: float | None = None,
        startup_delay_seconds: float = STARTUP_SCAN_DELAY_SECONDS,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway
        self.telegram_service = telegram_service
        self.state_path = state_path or resolve_sent_lessons_path()
        configured = float(
            getattr(self.settings, "lesson_notify_interval_seconds", DEFAULT_LESSON_INTERVAL_SECONDS)
            or DEFAULT_LESSON_INTERVAL_SECONDS
        )
        self.interval_seconds = max(
            60.0,
            float(interval_seconds if interval_seconds is not None else configured),
        )
        self.startup_delay_seconds = max(0.0, float(startup_delay_seconds))
        self.lookback_trades = max(
            10,
            int(getattr(self.settings, "lesson_notify_lookback_trades", 100) or 100),
        )
        self.max_individual_per_tick = max(
            1,
            int(getattr(self.settings, "lesson_notify_max_per_tick", 5) or 5),
        )
        self._sent_fingerprints: list[str] = []
        self._sent_set: set[str] = set()
        self._recent_lessons: list[dict[str, Any]] = []
        self._stop = asyncio.Event()
        self._task: asyncio.Task[Any] | None = None
        self._scan_lock = asyncio.Lock()
        self.last_scan_ts: float = 0.0
        self.next_scan_ts: float = 0.0
        self.total_sent: int = 0
        self._load_state()

    def _load_state(self) -> None:
        try:
            if not self.state_path.exists():
                return
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                fps = [str(x) for x in (data.get("sent_fingerprints") or []) if x]
                self._sent_fingerprints = fps[-MAX_SENT_FINGERPRINTS:]
                self._sent_set = set(self._sent_fingerprints)
                rec = data.get("recent_lessons") or []
                if isinstance(rec, list):
                    self._recent_lessons = rec[-MAX_RECENT_LESSONS:]
                self.total_sent = int(data.get("total_sent") or 0)
        except Exception as exc:
            logger.debug("lesson_notifier state load skipped: %s", exc)

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "sent_fingerprints": self._sent_fingerprints[-MAX_SENT_FINGERPRINTS:],
                "recent_lessons": self._recent_lessons[-MAX_RECENT_LESSONS:],
                "total_sent": self.total_sent,
                "updated_ts": time.time(),
            }
            tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception as exc:
            logger.debug("lesson_notifier state save skipped: %s", exc)

    def _mark_notified(self, fp: str, lesson: dict[str, Any]) -> None:
        if fp not in self._sent_set:
            self._sent_fingerprints.append(fp)
            self._sent_set.add(fp)
            if len(self._sent_fingerprints) > MAX_SENT_FINGERPRINTS:
                dropped = self._sent_fingerprints[:-MAX_SENT_FINGERPRINTS]
                self._sent_fingerprints = self._sent_fingerprints[-MAX_SENT_FINGERPRINTS:]
                self._sent_set.difference_update(dropped)
        record = {
            "source": str(lesson.get("source") or "Older Trades Audit"),
            "symbol": str(lesson.get("symbol") or "").upper(),
            "side": str(lesson.get("side") or "").upper(),
            "net_pnl": lesson.get("net_pnl"),
            "narrative": str(lesson.get("narrative") or lesson.get("reason") or "")[:300],
            "rule_applied": str(lesson.get("rule_applied") or "")[:160],
            "ts": time.time(),
        }
        self._recent_lessons.append(record)
        self._recent_lessons = self._recent_lessons[-MAX_RECENT_LESSONS:]
        self.total_sent += 1

    async def _get_telegram(self) -> Any | None:
        if self.telegram_service is not None:
            return self.telegram_service
        try:
            from services.telegram_service import get_telegram_service

            self.telegram_service = await get_telegram_service()
            return self.telegram_service
        except Exception as exc:
            logger.debug("lesson_notifier telegram unavailable: %s", exc)
            return None

    async def notify_lesson(self, lesson: dict[str, Any]) -> bool:
        """Immediately send a Telegram Bot message if this lesson has never been sent."""
        if not bool(getattr(self.settings, "lesson_notifier_enabled", True)):
            return False
        if not isinstance(lesson, dict):
            return False
        narrative = str(lesson.get("narrative") or lesson.get("reason") or "").strip()
        if not narrative:
            return False

        fp = lesson_fingerprint(lesson)
        if fp in self._sent_set:
            return False

        tg = await self._get_telegram()
        if tg is None or not hasattr(tg, "send_learned_lesson"):
            return False

        sent = bool(
            await tg.send_learned_lesson(
                source=str(lesson.get("source") or "Trade Forensic"),
                narrative=narrative,
                symbol=str(lesson.get("symbol") or ""),
                side=str(lesson.get("side") or ""),
                net_pnl=lesson.get("net_pnl"),
                stats_summary=str(lesson.get("stats_summary") or ""),
                rule_applied=str(lesson.get("rule_applied") or ""),
                dedup_id=fp,
            )
        )
        if sent:
            self._mark_notified(fp, lesson)
            self._save_state()
            logger.info(
                "LESSON_NOTIFIER_SENT | source=%s | symbol=%s | fp=%s",
                lesson.get("source"),
                lesson.get("symbol") or "-",
                fp,
            )
        return sent

    def _collect_local_persisted_lessons(self) -> list[dict[str, Any]]:
        """Read un-notified lessons from local post_sl_state.json and strategy_evolution_history.jsonl."""
        collected: list[dict[str, Any]] = []
        data_dir = Path(os.getenv("DATA_DIR", "data"))

        # 1. Post-SL forensic rules
        post_sl_path = data_dir / "post_sl_state.json"
        if post_sl_path.exists():
            try:
                raw = json.loads(post_sl_path.read_text(encoding="utf-8"))
                for r in (raw.get("rules") or [])[-30:]:
                    if not isinstance(r, dict):
                        continue
                    flags = r.get("block_if") or []
                    collected.append(
                        {
                            "source": "Post-SL Forensic",
                            "symbol": str(r.get("symbol") or ""),
                            "side": str(r.get("side") or ""),
                            "net_pnl": r.get("net_pnl"),
                            "narrative": str(r.get("narrative") or r.get("reason") or ""),
                            "rule_applied": ", ".join(str(x) for x in flags) if flags else "post_sl_rule",
                        }
                    )
            except Exception as exc:
                logger.debug("lesson_notifier post_sl_state read skipped: %s", exc)

        # 2. Self-improvement evolution history
        evo_path = data_dir / "strategy_evolution_history.jsonl"
        if evo_path.exists():
            try:
                lines = evo_path.read_text(encoding="utf-8").splitlines()[-20:]
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    summary = str(entry.get("diagnosis_summary") or "").strip()
                    if not summary:
                        continue
                    failures = entry.get("failures") or []
                    collected.append(
                        {
                            "source": "Self-Improvement Audit",
                            "symbol": "",
                            "side": "",
                            "net_pnl": None,
                            "stats_summary": f"Trigger={entry.get('trigger', 'periodic')}, Failures={', '.join(str(x) for x in failures) or 'none'}",
                            "narrative": summary,
                            "rule_applied": str(entry.get("expected_impact") or "policy_review")[:160],
                        }
                    )
            except Exception as exc:
                logger.debug("lesson_notifier evolution history read skipped: %s", exc)

        return collected

    async def scan_older_trades_and_notify(
        self,
        *,
        trigger: str = "scheduled",
        trades_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Scan older closed trades + local lesson stores and notify Telegram of every new lesson."""
        async with self._scan_lock:
            self.last_scan_ts = time.time()
            trades: list[dict[str, Any]] = []
            if trades_override is not None:
                trades = list(trades_override)
            elif self.gateway is not None and hasattr(self.gateway, "list_closed_trades"):
                try:
                    try:
                        trades = await self.gateway.list_closed_trades(
                            self.lookback_trades, mode="all", sync=True
                        )
                    except TypeError:
                        trades = await self.gateway.list_closed_trades(self.lookback_trades)
                except Exception as exc:
                    logger.debug("lesson_notifier gateway closed trades fetch skipped: %s", exc)

            # Extract pattern lessons from older trades + local persisted lessons
            candidate_lessons: list[dict[str, Any]] = []
            candidate_lessons.extend(extract_lessons_from_older_trades(trades))
            candidate_lessons.extend(self._collect_local_persisted_lessons())

            # Filter to strictly brand-new (un-notified) lessons
            new_lessons: list[tuple[str, dict[str, Any]]] = []
            batch_seen: set[str] = set()
            for lesson in candidate_lessons:
                narrative = str(lesson.get("narrative") or lesson.get("reason") or "").strip()
                if not narrative:
                    continue
                fp = lesson_fingerprint(lesson)
                if fp in self._sent_set or fp in batch_seen:
                    continue
                batch_seen.add(fp)
                new_lessons.append((fp, lesson))

            sent_count = 0
            tg = await self._get_telegram()
            if new_lessons and tg is not None:
                if len(new_lessons) > 3 and hasattr(tg, "send_learned_lessons_digest"):
                    digest_id = hashlib.sha256(
                        ",".join(fp for fp, _ in new_lessons).encode("utf-8")
                    ).hexdigest()[:16]
                    ok = bool(
                        await tg.send_learned_lessons_digest(
                            lessons=[l for _, l in new_lessons],
                            trigger=trigger,
                            scanned_trades=len(trades),
                            dedup_id=digest_id,
                        )
                    )
                    if ok:
                        for fp, l in new_lessons:
                            self._mark_notified(fp, l)
                        sent_count = len(new_lessons)
                        self._save_state()
                else:
                    for fp, l in new_lessons[: self.max_individual_per_tick]:
                        if await self.notify_lesson(l):
                            sent_count += 1

            logger.info(
                "LESSON_NOTIFIER_TICK | trigger=%s | scanned_trades=%d | new_lessons=%d | sent=%d",
                trigger,
                len(trades),
                len(new_lessons),
                sent_count,
            )
            return {
                "trigger": trigger,
                "scanned_trades": len(trades),
                "new_lessons": len(new_lessons),
                "sent": sent_count,
            }

    async def start(self) -> None:
        if not bool(getattr(self.settings, "lesson_notifier_enabled", True)):
            logger.info("LESSON_NOTIFIER_DISABLED")
            return
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self.next_scan_ts = time.time() + self.startup_delay_seconds
        self._task = asyncio.create_task(self._loop(), name="lesson-notifier-scheduler")
        logger.info(
            "LESSON_NOTIFIER_START | interval=%.0fs | lookback=%d",
            self.interval_seconds,
            self.lookback_trades,
        )

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        logger.info("LESSON_NOTIFIER_STOP")

    async def _loop(self) -> None:
        # Initial startup pass after short delay so gateway/services are ready
        if self.startup_delay_seconds > 0:
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.startup_delay_seconds)
                return
            except asyncio.TimeoutError:
                pass
        if not self._stop.is_set():
            try:
                await self.scan_older_trades_and_notify(trigger="startup_schedule")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("LESSON_NOTIFIER_STARTUP_ERROR | %s", exc)

        while not self._stop.is_set():
            self.next_scan_ts = time.time() + self.interval_seconds
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
                break
            except asyncio.TimeoutError:
                try:
                    await self.scan_older_trades_and_notify(trigger="scheduled")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("LESSON_NOTIFIER_LOOP_ERROR | %s", exc)

    def recent_lessons(self, limit: int = 5) -> list[dict[str, Any]]:
        return list(self._recent_lessons[-max(1, int(limit)) :])

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(getattr(self.settings, "lesson_notifier_enabled", True)),
            "running": self._task is not None and not self._task.done(),
            "interval_seconds": self.interval_seconds,
            "lookback_trades": self.lookback_trades,
            "last_scan_ts": self.last_scan_ts,
            "next_scan_ts": self.next_scan_ts,
            "total_sent": self.total_sent,
            "tracked_fingerprints": len(self._sent_set),
        }


_lesson_notifier: LessonNotifierService | None = None


def get_lesson_notifier(
    *,
    settings: Any | None = None,
    gateway: Any | None = None,
    telegram_service: Any | None = None,
) -> LessonNotifierService:
    global _lesson_notifier
    if _lesson_notifier is None:
        _lesson_notifier = LessonNotifierService(
            settings=settings,
            gateway=gateway,
            telegram_service=telegram_service,
        )
    else:
        if gateway is not None:
            _lesson_notifier.gateway = gateway
        if telegram_service is not None:
            _lesson_notifier.telegram_service = telegram_service
    return _lesson_notifier


async def close_lesson_notifier() -> None:
    global _lesson_notifier
    if _lesson_notifier is not None:
        await _lesson_notifier.stop()
        _lesson_notifier = None
