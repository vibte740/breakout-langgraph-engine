"""Persistent global trading halt/resume switch.

The engine and the Telegram control bot share one tiny JSON file so an
operator ``/stop`` survives container restarts: the engine stays flat until an
explicit ``/resume``.  Every entry-producing loop calls :meth:`is_halted`
before it evaluates or dispatches a trade.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)


def resolve_control_path() -> Path:
    """Return the halt-state path (env override, else ``data/trading_control.json``)."""
    env = str(os.getenv("TRADING_CONTROL_FILE") or "").strip()
    if env:
        return Path(env)
    return Path(os.getenv("DATA_DIR", "data")) / "trading_control.json"


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class TradingControl:
    """Thread-safe, mtime-cached view of the halt/resume state file."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else resolve_control_path()
        self._lock = threading.Lock()
        self._cached: dict[str, Any] | None = None
        self._cached_mtime: float = -1.0

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def _read(self) -> dict[str, Any]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return {"halted": False, "reason": "", "source": "", "updated_at": ""}
        with self._lock:
            if self._cached is not None and mtime == self._cached_mtime:
                return dict(self._cached)
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Trading control state unreadable (%s): %s", self.path, exc)
                return {"halted": False, "reason": "", "source": "", "updated_at": ""}
            if not isinstance(data, dict):
                return {"halted": False, "reason": "", "source": "", "updated_at": ""}
            data["halted"] = bool(data.get("halted"))
            self._cached = dict(data)
            self._cached_mtime = mtime
            return dict(self._cached)

    def is_halted(self) -> bool:
        return bool(self._read().get("halted"))

    def status(self) -> dict[str, Any]:
        data = self._read()
        return {
            "halted": bool(data.get("halted")),
            "reason": str(data.get("reason") or ""),
            "source": str(data.get("source") or ""),
            "updated_at": str(data.get("updated_at") or ""),
            "path": str(self.path),
        }

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def halt(self, reason: str = "telegram /stop", source: str = "telegram") -> dict[str, Any]:
        was_halted = bool(self._read().get("halted"))
        payload = {
            "halted": True,
            "reason": str(reason or "manual stop"),
            "source": str(source or "telegram"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "updated_ts": time.time(),
        }
        with self._lock:
            _atomic_write(self.path, payload)
            self._cached = dict(payload)
            try:
                self._cached_mtime = self.path.stat().st_mtime
            except OSError:
                self._cached_mtime = -1.0
        logger.warning("TRADING_HALTED | reason=%s source=%s", payload["reason"], payload["source"])
        if not was_halted:
            self._notify_change(
                was_halted=was_halted,
                halted=True,
                reason=payload["reason"],
                source=payload["source"],
            )
        return self.status()

    def resume(self, source: str = "telegram") -> dict[str, Any]:
        was_halted = bool(self._read().get("halted"))
        payload = {
            "halted": False,
            "reason": "",
            "source": str(source or "telegram"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "updated_ts": time.time(),
        }
        with self._lock:
            _atomic_write(self.path, payload)
            self._cached = dict(payload)
            try:
                self._cached_mtime = self.path.stat().st_mtime
            except OSError:
                self._cached_mtime = -1.0
        logger.warning("TRADING_RESUMED | source=%s", payload["source"])
        if was_halted:
            self._notify_change(
                was_halted=was_halted,
                halted=False,
                reason="Operator resume",
                source=payload["source"],
            )
        return self.status()

    def _notify_change(
        self,
        *,
        was_halted: bool,
        halted: bool,
        reason: str,
        source: str,
    ) -> None:
        """Emit the mandatory unified Telegram alert for halt/resume changes."""
        try:
            from services.system_change_alerts import notify_system_change

            notify_system_change(
                event_type="TRADING_CONTROL_HALT" if halted else "TRADING_CONTROL_RESUME",
                trigger_source=f"Trading Control | {source or 'manual'}",
                old_strategy="TRADING_HALTED" if was_halted else "TRADING_ACTIVE",
                new_strategy="TRADING_HALTED" if halted else "TRADING_ACTIVE",
                status="HALTED" if halted else "ACTIVE",
                impact_summary=(
                    "All new entries are blocked; existing open positions remain "
                    "protected by Guardian SL/TP."
                    if halted
                    else "New entries are allowed again under the active strategy."
                ),
                param_diff={
                    "halted": {"before": was_halted, "after": halted},
                    "reason": {"before": "", "after": reason},
                },
                reason=str(reason or ("Operator halt" if halted else "Operator resume")),
                metadata={"source": source, "path": str(self.path)},
            )
        except Exception as exc:  # pragma: no cover - never block halt/resume
            logger.debug("trading-control change alert skipped: %s", exc)


_control: TradingControl | None = None


def get_trading_control() -> TradingControl:
    global _control
    if _control is None:
        _control = TradingControl()
    return _control


def is_trading_halted() -> bool:
    """Cheap module-level helper for hot loops."""
    return get_trading_control().is_halted()
