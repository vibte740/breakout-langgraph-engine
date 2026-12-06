"""Best-effort cleanup of stale LangGraph position threads after a close.

The trading state itself is exchange-authoritative; these checkpoint rows only
keep the guardian / position_checker graphs from reusing a thread after its
position has been market-closed. The delete is deliberately narrow: exact
``broker`` + ``symbol`` fragments, never a blanket table wipe.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_DBS = (
    Path("data/breakout_checkpoints.sqlite"),
    Path("data/guardian_checkpoints.sqlite"),
)


def clear_position_thread_locks(
    broker: str,
    symbol: str,
    *,
    db_paths: Iterable[Path | str] | None = None,
    timeout: float = 5.0,
) -> dict[str, int]:
    """Delete checkpoint rows whose thread_id references this broker+symbol.

    Returns a per-database count of deleted ``checkpoints`` rows. Any failure is
    logged and ignored so a lock-cleanup problem can never block a real close.
    """
    if str(os.getenv("CLEAR_POSITION_THREAD_LOCKS_ENABLED", "false")).strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        # Checkpoint cleanup is a synchronous SQLite DELETE over potentially
        # huge DBs. It is opt-in so a close can never stall the trading loop.
        return {}
    broker_l = str(broker or "").strip().lower()
    symbol_u = str(symbol or "").strip().upper()
    if not broker_l or not symbol_u:
        return {}
    paths = list(db_paths or DEFAULT_CHECKPOINT_DBS)
    removed: dict[str, int] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        try:
            conn = sqlite3.connect(f"file:{path}?mode=rw", uri=True, timeout=timeout)
            try:
                patterns = [
                    f"guardian:live:{broker_l}:{symbol_u}:%",
                    f"guardian:demo:{broker_l}:{symbol_u}:%",
                    f"guardian:{broker_l}:{symbol_u}:%",
                    f"position_checker:{broker_l}:{symbol_u}:%",
                    f"position_checker:{broker_l}:{symbol_u}",
                ]
                total = 0
                for pattern in patterns:
                    for table in ("checkpoints", "writes"):
                        try:
                            cur = conn.execute(
                                f"DELETE FROM {table} WHERE thread_id LIKE ?",
                                (pattern,),
                            )
                            total += max(0, int(cur.rowcount or 0))
                        except sqlite3.Error:
                            continue
                conn.commit()
                if total:
                    removed[str(path)] = total
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("clear_position_thread_locks skipped %s: %s", path, exc)
    return removed
