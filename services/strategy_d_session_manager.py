"""Stateful SQLite-backed 5-state Session State Manager for Strategy D positions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Mapping, Protocol, Sequence

import httpx

from services.tiny_profit import (
    Engine as TinyProfitEngine,
    TinyProfitConfig,
    breakeven_maker_price,
    compute_pnl_breakdown,
    compute_trail_floor_pct,
    protective_stop_price,
)
from services.strategy_d_adaptive_exit import EXTEND_LANE, normalize_lane

logger = logging.getLogger(__name__)


class SessionStatus(str, Enum):
    ARMED_OPEN = "ARMED_OPEN"
    TRAILING_PROFIT = "TRAILING_PROFIT"
    SCRATCH_MAKER = "SCRATCH_MAKER"
    CLOSING_MARKET = "CLOSING_MARKET"
    CLOSED = "CLOSED"


ACTIVE_STATUSES = {
    SessionStatus.ARMED_OPEN,
    SessionStatus.TRAILING_PROFIT,
    SessionStatus.SCRATCH_MAKER,
    SessionStatus.CLOSING_MARKET,
}

_LEGACY_STATUS_MAP: dict[str, SessionStatus] = {
    "OPEN_ACTIVE": SessionStatus.ARMED_OPEN,
    "MAKER_EXIT_PENDING": SessionStatus.SCRATCH_MAKER,
    "ARMED_OPEN": SessionStatus.ARMED_OPEN,
    "TRAILING_PROFIT": SessionStatus.TRAILING_PROFIT,
    "SCRATCH_MAKER": SessionStatus.SCRATCH_MAKER,
    "CLOSING_MARKET": SessionStatus.CLOSING_MARKET,
    "CLOSED": SessionStatus.CLOSED,
}


def _coerce_status(raw: Any) -> SessionStatus:
    val = str(raw or "").strip().upper()
    if "." in val:
        val = val.split(".")[-1]
    return _LEGACY_STATUS_MAP.get(val, SessionStatus.ARMED_OPEN)


def normalize_symbol(symbol: Any) -> str:
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    for suffix in ("/USDT:USDT", "-USDT-SWAP", ":USDT", "-SWAP", "_SWAP"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            if not raw.endswith("USDT"):
                raw += "USDT"
            break
    return raw.replace("/", "").replace("-", "").replace("_", "").replace(":", "")


def _default_db_path() -> Path:
    env_path = os.getenv("STRATEGY_D_SESSIONS_DB", "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "strategy_d_sessions.sqlite"


@dataclass
class PositionSession:
    session_id: str
    strategy: str
    broker: str
    symbol: str
    side: str
    entry_price: float
    qty: float
    notional_usdt: float
    margin_usdt: float
    leverage: int
    opened_at: float
    last_tick_at: float
    hold_seconds: float
    current_price: float
    net_pnl_usdt: float
    net_pnl_pct: float
    peak_net_pnl_pct: float
    trough_net_pnl_pct: float
    exchange_backstop_order_id: str = ""
    maker_exit_order_id: str = ""
    maker_since: float = 0.0
    backstop_price: float = 0.0
    trail_floor_pct: float = 0.0
    gross_pnl_usdt: float = 0.0
    fees_usdt: float = 0.0
    status: SessionStatus = SessionStatus.ARMED_OPEN
    exit_reason: str = ""
    # -- adaptive exit lane --------------------------------------------
    exit_lane: str = EXTEND_LANE
    atr_frac: float = 0.0
    initial_qty: float = 0.0
    tp1_done: bool = False
    realized_net_usdt: float = 0.0
    llm_hold_until: float = 0.0
    last_llm_advice_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        st_val = self.status.value if isinstance(self.status, SessionStatus) else str(self.status)
        d["status"] = st_val
        d["hold_s"] = round(float(self.hold_seconds), 2)
        d["npnl"] = round(float(self.net_pnl_pct) / 100.0, 6)
        d["npnl_pct"] = round(float(self.net_pnl_pct), 4)
        d["peak_npnl"] = round(float(self.peak_net_pnl_pct) / 100.0, 6)
        d["peak_npnl_pct"] = round(float(self.peak_net_pnl_pct), 4)
        d["trough_npnl_pct"] = round(float(self.trough_net_pnl_pct), 4)
        d["lane"] = self.exit_lane
        d["tp1_done"] = bool(self.tp1_done)
        d["initial_qty"] = round(float(self.initial_qty or self.qty), 8)
        return d


class StrategyDExitExecutor(Protocol):
    async def place_maker_exit(
        self, session: PositionSession, *, limit_price: float, reason: str
    ) -> dict[str, Any]: ...

    async def get_order_status(
        self, session: PositionSession, order_id: str
    ) -> dict[str, Any]: ...

    async def cancel_orders(
        self, session: PositionSession, order_ids: list[str]
    ) -> dict[str, Any]: ...

    async def close_market(
        self, session: PositionSession, *, reason: str
    ) -> dict[str, Any]: ...

    async def close_partial(
        self, session: PositionSession, *, fraction: float, reason: str
    ) -> dict[str, Any]: ...


def _receiver_base_url() -> str:
    for env_key in ("RECEIVER_INTERNAL_URL", "POSITION_CHECKER_BASE_URL", "WEBHOOK_BASE_URL"):
        val = os.getenv(env_key, "").strip().rstrip("/")
        if val:
            return val
    webhook_url = os.getenv("WEBHOOK_URL", "").strip()
    if webhook_url:
        for marker in ("/webhooks/", "/webhook/"):
            if marker in webhook_url:
                return webhook_url.split(marker, 1)[0].rstrip("/")
    return "http://tv-webhook-receiver:8000"


class ReceiverStrategyDExitExecutor:
    """HTTP executor calling receiver ``POST /internal/strategy-d/exit``."""

    def __init__(self, base_url: str | None = None, secret: str | None = None) -> None:
        self.base_url = (base_url or _receiver_base_url()).rstrip("/")
        self.secret = secret if secret is not None else os.getenv("WEBHOOK_SECRET", "").strip()

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = dict(body)
        if self.secret:
            payload["secret"] = self.secret
        url = f"{self.base_url}/internal/strategy-d/exit"
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
            data = resp.json() if resp.content else {}
            if not isinstance(data, dict):
                return {"ok": False, "error": f"bad_response:{resp.status_code}"}
            if resp.status_code >= 400 and "ok" not in data:
                data["ok"] = False
            return data

    async def place_maker_exit(
        self, session: PositionSession, *, limit_price: float, reason: str
    ) -> dict[str, Any]:
        return await self._post(
            {
                "action": "PLACE_MAKER_EXIT",
                "broker": session.broker,
                "symbol": session.symbol,
                "side": session.side,
                "qty": session.qty,
                "limit_price": limit_price,
                "reason": reason,
                "session_id": session.session_id,
                "mode": "live",
            }
        )

    async def get_order_status(
        self, session: PositionSession, order_id: str
    ) -> dict[str, Any]:
        if not order_id:
            return {"ok": True, "order_status": "UNKNOWN", "filled": False}
        return await self._post(
            {
                "action": "CHECK_ORDER_STATUS",
                "broker": session.broker,
                "symbol": session.symbol,
                "order_id": order_id,
                "session_id": session.session_id,
                "mode": "live",
            }
        )

    async def cancel_orders(
        self, session: PositionSession, order_ids: list[str]
    ) -> dict[str, Any]:
        return await self._post(
            {
                "action": "CANCEL_ORDERS",
                "broker": session.broker,
                "symbol": session.symbol,
                "side": session.side,
                "order_ids": [oid for oid in order_ids if oid],
                "session_id": session.session_id,
                "mode": "live",
            }
        )

    async def close_market(
        self, session: PositionSession, *, reason: str
    ) -> dict[str, Any]:
        return await self._post(
            {
                "action": "CLOSE_MARKET",
                "broker": session.broker,
                "symbol": session.symbol,
                "side": session.side,
                "qty": session.qty,
                "order_ids": [
                    oid
                    for oid in (session.exchange_backstop_order_id, session.maker_exit_order_id)
                    if oid
                ],
                "reason": reason,
                "session_id": session.session_id,
                "mode": "live",
            }
        )

    async def close_partial(
        self, session: PositionSession, *, fraction: float, reason: str
    ) -> dict[str, Any]:
        return await self._post(
            {
                "action": "CLOSE_PARTIAL",
                "broker": session.broker,
                "symbol": session.symbol,
                "side": session.side,
                "qty": session.qty,
                "fraction": max(0.0, min(1.0, float(fraction or 0.0))),
                "reason": reason,
                "session_id": session.session_id,
                "mode": "live",
            }
        )


def _row_to_session(row: sqlite3.Row) -> PositionSession:
    keys = set(row.keys())
    return PositionSession(
        session_id=str(row["session_id"]),
        strategy=str(row["strategy"] or "strategy_d"),
        broker=str(row["broker"]).lower(),
        symbol=str(row["symbol"]).upper(),
        side=str(row["side"]).upper(),
        entry_price=float(row["entry_price"] or 0.0),
        qty=float(row["qty"] or 0.0),
        notional_usdt=float(row["notional_usdt"] or 0.0),
        margin_usdt=float(row["margin_usdt"] or 0.0),
        leverage=int(row["leverage"] or 5),
        opened_at=float(row["opened_at"] or 0.0),
        last_tick_at=float(row["last_tick_at"] or 0.0),
        hold_seconds=float(row["hold_seconds"] or 0.0),
        current_price=float(row["current_price"] or 0.0),
        net_pnl_usdt=float(row["net_pnl_usdt"] or 0.0),
        net_pnl_pct=float(row["net_pnl_pct"] or 0.0),
        peak_net_pnl_pct=float(row["peak_net_pnl_pct"] or 0.0),
        trough_net_pnl_pct=float(row["trough_net_pnl_pct"] or 0.0),
        exchange_backstop_order_id=str(row["exchange_backstop_order_id"] or ""),
        maker_exit_order_id=str(row["maker_exit_order_id"] or ""),
        maker_since=float(row["maker_since"] or 0.0) if "maker_since" in keys else 0.0,
        backstop_price=float(row["backstop_price"] or 0.0),
        trail_floor_pct=float(row["trail_floor_pct"] or 0.0) if "trail_floor_pct" in keys else 0.0,
        gross_pnl_usdt=float(row["gross_pnl_usdt"] or 0.0) if "gross_pnl_usdt" in keys else 0.0,
        fees_usdt=float(row["fees_usdt"] or 0.0) if "fees_usdt" in keys else 0.0,
        status=_coerce_status(row["status"]),
        exit_reason=str(row["exit_reason"] or ""),
        exit_lane=normalize_lane(row["exit_lane"] if "exit_lane" in keys else EXTEND_LANE),
        atr_frac=float(row["atr_frac"] or 0.0) if "atr_frac" in keys else 0.0,
        initial_qty=float(row["initial_qty"] or 0.0) if "initial_qty" in keys else 0.0,
        tp1_done=bool(row["tp1_done"]) if "tp1_done" in keys else False,
        realized_net_usdt=float(row["realized_net_usdt"] or 0.0) if "realized_net_usdt" in keys else 0.0,
        llm_hold_until=float(row["llm_hold_until"] or 0.0) if "llm_hold_until" in keys else 0.0,
        last_llm_advice_ts=float(row["last_llm_advice_ts"] or 0.0) if "last_llm_advice_ts" in keys else 0.0,
    )


def _is_strategy_d_tag(raw: Mapping[str, Any]) -> bool:
    blob = " ".join(
        str(raw.get(k) or "")
        for k in ("strategy", "strategy_id", "strategy_detail", "source", "session_id")
    ).lower()
    return "strategy_d" in blob


class StrategyDSessionManager:
    """Owns the 5-state lifecycle of every open ``strategy_d`` position."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        config: TinyProfitConfig | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config or TinyProfitConfig()
        self.engine = TinyProfitEngine(self.config)
        self.sessions: dict[str, PositionSession] = {}
        self._pending_entries: dict[str, dict[str, Any]] = {}
        self._init_schema()
        self.engine.symbol_cooldowns.update(self._load_symbol_cooldowns())
        self._load_open_sessions_from_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS strategy_d_sessions (
                    session_id TEXT PRIMARY KEY,
                    strategy TEXT NOT NULL,
                    broker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    qty REAL NOT NULL,
                    notional_usdt REAL NOT NULL,
                    margin_usdt REAL NOT NULL,
                    leverage INTEGER NOT NULL,
                    opened_at REAL NOT NULL,
                    last_tick_at REAL NOT NULL,
                    hold_seconds REAL NOT NULL,
                    current_price REAL NOT NULL,
                    net_pnl_usdt REAL NOT NULL,
                    net_pnl_pct REAL NOT NULL,
                    peak_net_pnl_pct REAL NOT NULL,
                    trough_net_pnl_pct REAL NOT NULL,
                    exchange_backstop_order_id TEXT DEFAULT '',
                    maker_exit_order_id TEXT DEFAULT '',
                    maker_since REAL DEFAULT 0.0,
                    backstop_price REAL DEFAULT 0.0,
                    trail_floor_pct REAL DEFAULT 0.0,
                    gross_pnl_usdt REAL DEFAULT 0.0,
                    fees_usdt REAL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    exit_reason TEXT DEFAULT '',
                    exit_lane TEXT DEFAULT 'extend',
                    atr_frac REAL DEFAULT 0.0,
                    initial_qty REAL DEFAULT 0.0,
                    tp1_done INTEGER DEFAULT 0,
                    realized_net_usdt REAL DEFAULT 0.0,
                    llm_hold_until REAL DEFAULT 0.0,
                    last_llm_advice_ts REAL DEFAULT 0.0
                )
                """
            )
            existing_cols = {
                r[1] for r in conn.execute("PRAGMA table_info(strategy_d_sessions)").fetchall()
            }
            for col_name, col_def in (
                ("maker_since", "REAL DEFAULT 0.0"),
                ("trail_floor_pct", "REAL DEFAULT 0.0"),
                ("gross_pnl_usdt", "REAL DEFAULT 0.0"),
                ("fees_usdt", "REAL DEFAULT 0.0"),
                ("exit_lane", "TEXT DEFAULT 'extend'"),
                ("atr_frac", "REAL DEFAULT 0.0"),
                ("initial_qty", "REAL DEFAULT 0.0"),
                ("tp1_done", "INTEGER DEFAULT 0"),
                ("realized_net_usdt", "REAL DEFAULT 0.0"),
                ("llm_hold_until", "REAL DEFAULT 0.0"),
                ("last_llm_advice_ts", "REAL DEFAULT 0.0"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE strategy_d_sessions ADD COLUMN {col_name} {col_def}")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS strategy_d_symbol_cooldowns (
                    symbol TEXT PRIMARY KEY,
                    until_ts REAL NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _load_symbol_cooldowns(self) -> dict[str, float]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT symbol, until_ts FROM strategy_d_symbol_cooldowns"
            ).fetchall()
            return {
                str(r["symbol"]): float(r["until_ts"])
                for r in rows
                if float(r["until_ts"] or 0.0) > 0
            }
        except Exception:
            return {}
        finally:
            conn.close()

    def _persist_symbol_cooldowns(self) -> None:
        cooldowns = getattr(self.engine, "symbol_cooldowns", {}) or {}
        if not cooldowns:
            return
        conn = self._connect()
        try:
            for symbol, until_ts in cooldowns.items():
                if not symbol:
                    continue
                conn.execute(
                    """
                    INSERT INTO strategy_d_symbol_cooldowns (symbol, until_ts)
                    VALUES (?, ?)
                    ON CONFLICT(symbol) DO UPDATE SET
                        until_ts = max(until_ts, excluded.until_ts)
                    """,
                    (str(symbol), float(until_ts or 0.0)),
                )
            conn.commit()
        except Exception:
            pass
        finally:
            conn.close()

    def is_symbol_cooling_down(self, symbol: str, now: float | None = None) -> bool:
        sym = normalize_symbol(symbol)
        ts = float(now if now is not None else time.time())
        until = float(self.engine.symbol_cooldowns.get(sym, 0.0) or 0.0)
        return until > ts

    def _persist(self, sess: PositionSession) -> None:
        st_val = sess.status.value if isinstance(sess.status, SessionStatus) else str(sess.status)
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO strategy_d_sessions (
                    session_id, strategy, broker, symbol, side,
                    entry_price, qty, notional_usdt, margin_usdt, leverage,
                    opened_at, last_tick_at, hold_seconds, current_price,
                    net_pnl_usdt, net_pnl_pct, peak_net_pnl_pct, trough_net_pnl_pct,
                    exchange_backstop_order_id, maker_exit_order_id, maker_since,
                    backstop_price, trail_floor_pct, gross_pnl_usdt, fees_usdt,
                    status, exit_reason, exit_lane, atr_frac, initial_qty,
                    tp1_done, realized_net_usdt, llm_hold_until, last_llm_advice_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    entry_price = excluded.entry_price,
                    qty = excluded.qty,
                    notional_usdt = excluded.notional_usdt,
                    margin_usdt = excluded.margin_usdt,
                    leverage = excluded.leverage,
                    opened_at = excluded.opened_at,
                    last_tick_at = excluded.last_tick_at,
                    hold_seconds = excluded.hold_seconds,
                    current_price = excluded.current_price,
                    net_pnl_usdt = excluded.net_pnl_usdt,
                    net_pnl_pct = excluded.net_pnl_pct,
                    peak_net_pnl_pct = excluded.peak_net_pnl_pct,
                    trough_net_pnl_pct = excluded.trough_net_pnl_pct,
                    exchange_backstop_order_id = excluded.exchange_backstop_order_id,
                    maker_exit_order_id = excluded.maker_exit_order_id,
                    maker_since = excluded.maker_since,
                    backstop_price = excluded.backstop_price,
                    trail_floor_pct = excluded.trail_floor_pct,
                    gross_pnl_usdt = excluded.gross_pnl_usdt,
                    fees_usdt = excluded.fees_usdt,
                    status = excluded.status,
                    exit_reason = excluded.exit_reason,
                    exit_lane = excluded.exit_lane,
                    atr_frac = excluded.atr_frac,
                    initial_qty = excluded.initial_qty,
                    tp1_done = excluded.tp1_done,
                    realized_net_usdt = excluded.realized_net_usdt,
                    llm_hold_until = excluded.llm_hold_until,
                    last_llm_advice_ts = excluded.last_llm_advice_ts
                """,
                (
                    sess.session_id,
                    sess.strategy,
                    sess.broker,
                    sess.symbol,
                    sess.side,
                    sess.entry_price,
                    sess.qty,
                    sess.notional_usdt,
                    sess.margin_usdt,
                    sess.leverage,
                    sess.opened_at,
                    sess.last_tick_at,
                    sess.hold_seconds,
                    sess.current_price,
                    sess.net_pnl_usdt,
                    sess.net_pnl_pct,
                    sess.peak_net_pnl_pct,
                    sess.trough_net_pnl_pct,
                    sess.exchange_backstop_order_id,
                    sess.maker_exit_order_id,
                    sess.maker_since,
                    sess.backstop_price,
                    sess.trail_floor_pct,
                    sess.gross_pnl_usdt,
                    sess.fees_usdt,
                    st_val,
                    sess.exit_reason,
                    normalize_lane(sess.exit_lane),
                    float(sess.atr_frac or 0.0),
                    float(sess.initial_qty or sess.qty or 0.0),
                    1 if sess.tp1_done else 0,
                    float(sess.realized_net_usdt or 0.0),
                    float(sess.llm_hold_until or 0.0),
                    float(sess.last_llm_advice_ts or 0.0),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _log_transition(
        self,
        sess: PositionSession,
        prev_status: SessionStatus,
        new_status: SessionStatus,
        reason: str = "",
        net_override: float | None = None,
    ) -> None:
        net_val = sess.net_pnl_usdt if net_override is None else float(net_override)
        logger.info(
            "SESSION_TRANSITION | %s | %s -> %s | Reason=%s | Hold=%.1fs | Peak=%.2f%% | Net=%+.4f",
            sess.session_id,
            prev_status.value,
            new_status.value,
            reason or "-",
            sess.hold_seconds,
            sess.peak_net_pnl_pct,
            net_val,
        )

    def _register_in_engine(self, sess: PositionSession) -> None:
        if (
            sess.status in {SessionStatus.ARMED_OPEN, SessionStatus.TRAILING_PROFIT, SessionStatus.SCRATCH_MAKER}
            and sess.entry_price > 0
        ):
            self.engine.open_trade(
                sess.session_id,
                side=sess.side,
                entry_price=sess.entry_price,
                qty=sess.qty,
                opened_at=sess.opened_at,
                broker=sess.broker,
                symbol=sess.symbol,
                peak_npnl=sess.peak_net_pnl_pct / 100.0,
                trough_npnl=sess.trough_net_pnl_pct / 100.0,
                trailing_active=(sess.status == SessionStatus.TRAILING_PROFIT),
                maker_pending=(sess.status == SessionStatus.SCRATCH_MAKER),
                maker_since=sess.maker_since,
                lane=sess.exit_lane,
                atr_frac=sess.atr_frac,
                initial_qty=sess.initial_qty or sess.qty,
                tp1_done=sess.tp1_done,
                realized_net_usdt=sess.realized_net_usdt,
            )

    def _load_open_sessions_from_db(self) -> None:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM strategy_d_sessions WHERE status NOT IN (?, ?)",
                (SessionStatus.CLOSED.value, "PENDING_ENTRY"),
            ).fetchall()
            for row in rows:
                sess = _row_to_session(row)
                self.sessions[sess.session_id] = sess
                self._register_in_engine(sess)
        finally:
            conn.close()

    def begin_pending_entry(
        self,
        *,
        broker: str,
        symbol: str,
        side: str,
        entry_price: float,
        margin_usdt: float = 2.5,
        leverage: int = 5,
        backstop_price: float = 0.0,
        temp_id: str = "",
        lane: str = EXTEND_LANE,
        atr_frac: float = 0.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = float(now if now is not None else time.time())
        b = str(broker or "").strip().lower()
        norm_sym = normalize_symbol(symbol)
        tag = temp_id or f"pending-{int(ts * 1000)}"
        sid = f"{b}:{norm_sym}:{tag}"
        entry = {
            "session_id": sid,
            "broker": b,
            "symbol": norm_sym,
            "side": "SHORT" if str(side).strip().upper() in {"SHORT", "SELL"} else "LONG",
            "entry_price": float(entry_price),
            "margin_usdt": float(margin_usdt),
            "leverage": int(leverage or 5),
            "backstop_price": float(backstop_price or 0.0) or protective_stop_price(entry_price, side, self.config),
            "opened_at": ts,
            "lane": normalize_lane(lane),
            "atr_frac": max(0.0, float(atr_frac or 0.0)),
        }
        self._pending_entries[sid] = entry
        return entry

    def fail_pending_entry(self, session_id: str, reason: str) -> None:
        self._pending_entries.pop(session_id, None)

    def activate_session(
        self,
        *,
        pending_session_id: str = "",
        broker: str = "",
        symbol: str = "",
        side: str = "",
        entry_order_id: str,
        entry_price: float,
        qty: float,
        margin_usdt: float,
        notional_usdt: float,
        leverage: int = 5,
        exchange_backstop_order_id: str = "",
        backstop_price: float = 0.0,
        lane: str = "",
        atr_frac: float | None = None,
        now: float | None = None,
    ) -> PositionSession:
        ts = float(now if now is not None else time.time())
        prev = self._pending_entries.pop(pending_session_id, {}) if pending_session_id else {}
        eff_broker = (broker or str(prev.get("broker") or pending_session_id.split(":")[0])).strip().lower()
        eff_symbol = normalize_symbol(symbol or prev.get("symbol") or (pending_session_id.split(":")[1] if ":" in pending_session_id else ""))
        eff_side = "SHORT" if str(side or prev.get("side") or "LONG").strip().upper() in {"SHORT", "SELL"} else "LONG"
        oid = str(entry_order_id or "").strip() or f"live-{int(ts * 1000)}"
        final_sid = f"{eff_broker}:{eff_symbol}:{oid}"
        entry = float(entry_price or prev.get("entry_price") or 0.0)
        eff_qty = float(qty or 0.0) or (float(notional_usdt) / entry if entry > 0 else 0.0)
        eff_notional = float(notional_usdt or (entry * eff_qty))
        eff_margin = float(margin_usdt or (eff_notional / max(1, leverage)))
        bs = float(backstop_price or prev.get("backstop_price") or 0.0) or protective_stop_price(
            entry, eff_side, self.config
        )
        bd = compute_pnl_breakdown(
            eff_side, entry, entry, eff_qty, taker_fee_pct=self.config.taker_fee_pct
        )
        eff_lane = normalize_lane(lane or prev.get("lane") or EXTEND_LANE)
        eff_atr = float(atr_frac if atr_frac is not None else prev.get("atr_frac") or 0.0)
        sess = PositionSession(
            session_id=final_sid,
            strategy="strategy_d",
            broker=eff_broker,
            symbol=eff_symbol,
            side=eff_side,
            entry_price=entry,
            qty=eff_qty,
            notional_usdt=eff_notional,
            margin_usdt=eff_margin,
            leverage=int(leverage or 5),
            opened_at=ts,
            last_tick_at=ts,
            hold_seconds=0.0,
            current_price=entry,
            net_pnl_usdt=bd["net_pnl_usdt"],
            net_pnl_pct=bd["net_pnl_pct"],
            peak_net_pnl_pct=bd["net_pnl_pct"],
            trough_net_pnl_pct=bd["net_pnl_pct"],
            exchange_backstop_order_id=str(exchange_backstop_order_id or ""),
            backstop_price=bs,
            gross_pnl_usdt=bd["gross_pnl_usdt"],
            fees_usdt=bd["fees_usdt"],
            status=SessionStatus.ARMED_OPEN,
            exit_lane=eff_lane,
            atr_frac=max(0.0, eff_atr),
            initial_qty=eff_qty,
        )
        self.sessions[final_sid] = sess
        self._persist(sess)
        self._register_in_engine(sess)
        logger.info(
            "SESSION_TRANSITION | %s | ENTRY_FILLED -> ARMED_OPEN | Reason=BACKSTOP_ARMED | Hold=0.0s | Peak=%.2f%% | Net=%+.4f",
            sess.session_id,
            sess.peak_net_pnl_pct,
            sess.net_pnl_usdt,
        )
        return sess

    def has_active_session(self, broker: str, symbol: str) -> bool:
        return self.get_active_session(broker, symbol) is not None

    def get_active_session(self, broker: str, symbol: str) -> PositionSession | None:
        b = str(broker or "").strip().lower()
        norm_sym = normalize_symbol(symbol)
        for sess in self.sessions.values():
            if sess.status != SessionStatus.CLOSED and sess.broker == b and sess.symbol == norm_sym:
                return sess
        return None

    def list_active_sessions(self) -> list[dict[str, Any]]:
        out = [
            sess.to_dict()
            for sess in self.sessions.values()
            if sess.status != SessionStatus.CLOSED
        ]
        out.sort(key=lambda s: float(s.get("opened_at") or 0.0), reverse=True)
        return out

    def reconcile_on_startup(
        self,
        live_positions: Sequence[Mapping[str, Any]],
        *,
        now: float | None = None,
    ) -> dict[str, int]:
        ts = float(now if now is not None else time.time())
        self.sessions.clear()
        self.engine = TinyProfitEngine(self.config)
        self.engine.symbol_cooldowns.update(self._load_symbol_cooldowns())
        self._load_open_sessions_from_db()

        live_map: dict[tuple[str, str], Mapping[str, Any]] = {}
        for pos in live_positions or ():
            qty = float(pos.get("qty") or pos.get("size") or 0.0)
            if qty <= 0:
                continue
            b = str(pos.get("broker") or "").strip().lower()
            s = normalize_symbol(pos.get("symbol"))
            if b and s:
                live_map[(b, s)] = pos

        closed_orphans = 0
        adopted = 0
        exclusive_on = os.getenv("STRATEGY_D_EXCLUSIVE_ENABLED", "").strip().lower() in {
            "1", "true", "yes", "on", "enabled"
        }

        for sid, sess in list(self.sessions.items()):
            if sess.status == SessionStatus.CLOSED:
                continue
            key = (sess.broker, sess.symbol)
            if key not in live_map:
                prev_status = sess.status
                sess.hold_seconds = max(0.0, ts - sess.opened_at)
                realized = self.engine.close_trade(
                    sid,
                    sess.current_price or sess.entry_price,
                    "EXCHANGE_FLAT_RECONCILED",
                    closed_at=ts,
                    broker=sess.broker,
                    symbol=sess.symbol,
                )
                self._persist_symbol_cooldowns()
                sess.status = SessionStatus.CLOSED
                sess.exit_reason = "EXCHANGE_FLAT_RECONCILED"
                sess.last_tick_at = ts
                sess.gross_pnl_usdt = float(realized.get("gross_pnl") or 0.0)
                sess.fees_usdt = float(realized.get("fees") or 0.0)
                sess.net_pnl_usdt = float(realized.get("net_pnl") or 0.0)
                self._persist(sess)
                self.sessions.pop(sid, None)
                self._log_transition(sess, prev_status, SessionStatus.CLOSED, sess.exit_reason)
                closed_orphans += 1

        for (b, norm_sym), pos in live_map.items():
            if self.has_active_session(b, norm_sym):
                continue
            if not _is_strategy_d_tag(pos) and not exclusive_on:
                continue
            entry = float(pos.get("entry_price") or 0.0)
            mark = float(pos.get("mark_price") or entry or 0.0)
            qty = float(pos.get("qty") or pos.get("size") or 0.0)
            lev = int(float(pos.get("leverage") or 5) or 5)
            side = "SHORT" if str(pos.get("side") or "").upper() in {"SHORT", "SELL"} else "LONG"
            opened_at = float(pos.get("opened_at") or ts)
            oid = str(pos.get("order_id") or f"reconciled-{int(opened_at)}")
            sid = f"{b}:{norm_sym}:{oid}"
            notional = entry * qty
            margin = notional / max(1, lev)
            bd = compute_pnl_breakdown(
                side, entry, mark, qty, taker_fee_pct=self.config.taker_fee_pct
            )
            bs = float(pos.get("current_sl") or pos.get("stop_loss") or 0.0) or protective_stop_price(
                entry, side, self.config
            )
            sess = PositionSession(
                session_id=sid,
                strategy="strategy_d",
                broker=b,
                symbol=norm_sym,
                side=side,
                entry_price=entry,
                qty=qty,
                notional_usdt=notional,
                margin_usdt=margin,
                leverage=lev,
                opened_at=opened_at,
                last_tick_at=ts,
                hold_seconds=max(0.0, ts - opened_at),
                current_price=mark,
                net_pnl_usdt=bd["net_pnl_usdt"],
                net_pnl_pct=bd["net_pnl_pct"],
                peak_net_pnl_pct=bd["net_pnl_pct"],
                trough_net_pnl_pct=bd["net_pnl_pct"],
                backstop_price=bs,
                gross_pnl_usdt=bd["gross_pnl_usdt"],
                fees_usdt=bd["fees_usdt"],
                status=SessionStatus.ARMED_OPEN,
                exit_lane=EXTEND_LANE,
                atr_frac=0.0,
                initial_qty=qty,
            )
            self.sessions[sid] = sess
            self._persist(sess)
            self._register_in_engine(sess)
            adopted += 1

        return {"active": len(self.list_active_sessions()), "closed": closed_orphans, "adopted": adopted}

    async def _finalize_closed(
        self,
        sess: PositionSession,
        *,
        prev_status: SessionStatus,
        exit_price: float,
        reason: str,
        now: float,
        exit_is_maker: bool = False,
    ) -> dict[str, Any]:
        sess.hold_seconds = max(0.0, now - sess.opened_at)
        realized = self.engine.close_trade(
            sess.session_id,
            exit_price,
            reason,
            closed_at=now,
            broker=sess.broker,
            symbol=sess.symbol,
            exit_is_maker=exit_is_maker,
        )
        self._persist_symbol_cooldowns()
        sess.status = SessionStatus.CLOSED
        sess.exit_reason = reason
        sess.last_tick_at = now
        sess.current_price = float(exit_price or sess.current_price or sess.entry_price)
        sess.gross_pnl_usdt = float(realized.get("gross_pnl") or 0.0)
        sess.fees_usdt = float(realized.get("fees") or 0.0)
        sess.net_pnl_usdt = float(realized.get("net_pnl") or 0.0)
        sess.net_pnl_pct = float(realized.get("net_pnl_pct") or sess.net_pnl_pct)
        sess.peak_net_pnl_pct = float(realized.get("peak_net_pnl_pct") or sess.peak_net_pnl_pct)
        self._persist(sess)
        self.sessions.pop(sess.session_id, None)
        self._log_transition(sess, prev_status, SessionStatus.CLOSED, reason)
        return realized

    async def _attempt_market_close(
        self,
        sess: PositionSession,
        *,
        executor: StrategyDExitExecutor,
        reason: str,
        now: float,
        current_price: float,
        actions: list[dict[str, Any]],
    ) -> None:
        """Cancel resting legs, market-close reduce-only, verify flat, finalize.

        On failure the session intentionally stays in ``CLOSING_MARKET`` so the
        next 1s tick retries instead of silently abandoning a naked position.
        """
        try:
            res = await executor.close_market(sess, reason=reason)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        if res.get("ok") and res.get("verified_flat", True):
            realized = await self._finalize_closed(
                sess,
                prev_status=SessionStatus.CLOSING_MARKET,
                exit_price=float(res.get("avg_price") or current_price or sess.current_price),
                reason=reason,
                now=now,
                exit_is_maker=False,
            )
            actions.append(
                {
                    "session_id": sess.session_id,
                    "action": "CLOSE_MARKET",
                    "status": SessionStatus.CLOSED.value,
                    "reason": reason,
                    "exit_reason": "Manual",
                    "gross_pnl": round(float(realized.get("gross_pnl") or 0.0), 4),
                    "fees": round(float(realized.get("fees") or 0.0), 4),
                    "net_pnl_usdt": round(float(realized.get("net_pnl") or 0.0), 4),
                    "net_pnl_pct": round(float(realized.get("net_pnl_pct") or 0.0), 4),
                }
            )
            return

        sess.last_tick_at = now
        self._persist(sess)
        actions.append(
            {
                "session_id": sess.session_id,
                "action": "CLOSE_MARKET_RETRY",
                "status": SessionStatus.CLOSING_MARKET.value,
                "reason": reason,
                "error": str(res.get("error") or "close_not_verified_flat"),
            }
        )

    async def tick_all(
        self,
        now: float,
        *,
        market_service: Any | None = None,
        exit_executor: StrategyDExitExecutor | None = None,
        live_positions: Sequence[Mapping[str, Any]] | None = None,
        advisor: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Tick every active session (orchestrator fallback)."""
        executor = exit_executor or ReceiverStrategyDExitExecutor()
        live_by_key = self._index_live_positions(live_positions)
        actions: list[dict[str, Any]] = []
        for sid, sess in list(self.sessions.items()):
            await self._tick_session(
                sess,
                sid,
                now,
                live_by_key=live_by_key,
                executor=executor,
                market_service=market_service,
                actions=actions,
                advisor=advisor,
            )
        return actions

    async def tick_one(
        self,
        session_id: str,
        now: float,
        *,
        market_service: Any | None = None,
        exit_executor: StrategyDExitExecutor | None = None,
        live_positions: Sequence[Mapping[str, Any]] | None = None,
        advisor: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Tick exactly one per-position session (the 1s LangGraph session node).

        Each open position owns a dedicated ``session_id`` and its own tick
        invocation, so a slow exchange call for one symbol can never delay the
        exit of another.
        """
        sid = str(session_id)
        sess = self.sessions.get(sid)
        if sess is None:
            return []
        executor = exit_executor or ReceiverStrategyDExitExecutor()
        live_by_key = self._index_live_positions(live_positions)
        actions: list[dict[str, Any]] = []
        await self._tick_session(
            sess,
            sid,
            now,
            live_by_key=live_by_key,
            executor=executor,
            market_service=market_service,
            actions=actions,
            advisor=advisor,
        )
        return actions

    @staticmethod
    def _index_live_positions(
        live_positions: Sequence[Mapping[str, Any]] | None,
    ) -> dict[tuple[str, str], Mapping[str, Any]] | None:
        if live_positions is None:
            return None
        out: dict[tuple[str, str], Mapping[str, Any]] = {}
        for pos in live_positions:
            qty = float(pos.get("qty") or pos.get("size") or 0.0)
            if qty <= 0:
                continue
            b = str(pos.get("broker") or "").strip().lower()
            s = normalize_symbol(pos.get("symbol"))
            if b and s:
                out[(b, s)] = pos
        return out

    async def _tick_session(
        self,
        sess: PositionSession,
        sid: str,
        now: float,
        *,
        live_by_key: dict[tuple[str, str], Mapping[str, Any]] | None,
        executor: StrategyDExitExecutor,
        market_service: Any | None,
        actions: list[dict[str, Any]],
        advisor: Any | None = None,
    ) -> None:
        if sess.status not in {
            SessionStatus.ARMED_OPEN,
            SessionStatus.TRAILING_PROFIT,
            SessionStatus.SCRATCH_MAKER,
            SessionStatus.CLOSING_MARKET,
        }:
            return

        # SCRATCH_MAKER: poll maker_exit_order_id fill status on the broker
        if sess.status == SessionStatus.SCRATCH_MAKER and sess.maker_exit_order_id:
            try:
                ord_info = await executor.get_order_status(sess, sess.maker_exit_order_id)
            except Exception:
                ord_info = {}
            ord_status = str(ord_info.get("order_status") or "").upper()
            is_flat = (
                live_by_key is not None
                and live_by_key.get((sess.broker, sess.symbol)) is None
                and (now - sess.opened_at) > 5.0
            )
            if ord_status == "FILLED" or bool(ord_info.get("filled")) or is_flat:
                if sess.exchange_backstop_order_id:
                    try:
                        await executor.cancel_orders(sess, [sess.exchange_backstop_order_id])
                    except Exception:
                        pass
                fill_px = float(
                    ord_info.get("avg_price")
                    or breakeven_maker_price(sess.entry_price, sess.side, self.config)
                )
                fill_reason = (
                    "STAGNATION_MAKER"
                    if str(sess.exit_reason) == "STAGNATION_90S"
                    else "TIME_45_MAKER"
                )
                realized = await self._finalize_closed(
                    sess,
                    prev_status=SessionStatus.SCRATCH_MAKER,
                    exit_price=fill_px,
                    reason=fill_reason,
                    now=now,
                    exit_is_maker=True,
                )
                actions.append(
                    {
                        "session_id": sid,
                        "action": "MAKER_FILLED",
                        "status": SessionStatus.CLOSED.value,
                        "reason": fill_reason,
                        "net_pnl": round(float(realized.get("net_pnl") or 0.0), 4),
                    }
                )
                return

        live_row = live_by_key.get((sess.broker, sess.symbol)) if live_by_key is not None else None
        if live_by_key is not None and live_row is None and (now - sess.opened_at) > 5.0:
            prev_status = sess.status
            reason = (
                "STAGNATION_MAKER"
                if prev_status == SessionStatus.SCRATCH_MAKER and str(sess.exit_reason) == "STAGNATION_90S"
                else ("TIME_45_MAKER" if prev_status == SessionStatus.SCRATCH_MAKER else "EXCHANGE_CLOSED")
            )
            if sess.exchange_backstop_order_id or sess.maker_exit_order_id:
                try:
                    await executor.cancel_orders(
                        sess, [sess.exchange_backstop_order_id, sess.maker_exit_order_id]
                    )
                except Exception:
                    pass
            await self._finalize_closed(
                sess,
                prev_status=prev_status,
                exit_price=sess.current_price or sess.entry_price,
                reason=reason,
                now=now,
                exit_is_maker=(prev_status == SessionStatus.SCRATCH_MAKER),
            )
            actions.append(
                {
                    "session_id": sid,
                    "action": "CLOSED_ON_EXCHANGE",
                    "status": SessionStatus.CLOSED.value,
                    "reason": reason,
                }
            )
            return

        # CLOSING_MARKET retry: a failed close must never abandon a naked
        # position, so retry cancel + reduce-only market close every tick.
        if sess.status == SessionStatus.CLOSING_MARKET:
            retry_price = 0.0
            if live_row is not None:
                retry_price = float(live_row.get("mark_price") or 0.0)
            retry_reason = str(sess.exit_reason or "CLOSE_RETRY")
            await self._attempt_market_close(
                sess,
                executor=executor,
                reason=retry_reason,
                now=now,
                current_price=retry_price or sess.current_price or sess.entry_price,
                actions=actions,
            )
            return

        current_price = 0.0
        if live_row is not None:
            current_price = float(live_row.get("mark_price") or 0.0)
        if current_price <= 0 and market_service is not None:
            try:
                tob = await market_service.fetch_top_of_book(sess.symbol, exchange_id=sess.broker)
                if isinstance(tob, dict) and float(tob.get("mid") or 0.0) > 0:
                    current_price = float(tob["mid"])
            except Exception:
                current_price = 0.0
        if current_price <= 0 and market_service is not None and hasattr(market_service, "fetch_last_price"):
            try:
                current_price = float(
                    await market_service.fetch_last_price(sess.symbol, exchange_id=sess.broker) or 0.0
                )
            except Exception:
                current_price = 0.0
        if current_price <= 0:
            current_price = sess.current_price or sess.entry_price
        if current_price <= 0:
            return

        decision, reason = self.engine.on_tick(now, sid, current_price)
        metrics = self.engine.get_metrics(sid)
        if metrics:
            sess.last_tick_at = now
            sess.hold_seconds = float(metrics["hold_seconds"])
            sess.current_price = float(metrics["current_price"])
            sess.gross_pnl_usdt = float(metrics["gross_pnl_usdt"])
            sess.fees_usdt = float(metrics["fees_usdt"])
            sess.net_pnl_usdt = float(metrics["net_pnl_usdt"])
            sess.net_pnl_pct = float(metrics["net_pnl_pct"])
            sess.peak_net_pnl_pct = float(metrics["peak_net_pnl_pct"])
            sess.trough_net_pnl_pct = float(metrics["trough_net_pnl_pct"])
            sess.trail_floor_pct = float(metrics["trail_floor_pct"])
            sess.exit_lane = normalize_lane(metrics.get("lane") or sess.exit_lane)
            sess.atr_frac = float(metrics.get("atr_frac") or sess.atr_frac or 0.0)
            sess.initial_qty = float(metrics.get("initial_qty") or sess.initial_qty or sess.qty)
            sess.tp1_done = bool(metrics.get("tp1_done", sess.tp1_done))
            sess.realized_net_usdt = float(
                metrics.get("realized_net_usdt") or sess.realized_net_usdt or 0.0
            )

        # Two-stage 1s manual-exit timer:
        # 1) hold_seconds <= 20s and net_pnl_usdt > 0 -> FIRST_20S_POSITIVE_MANUAL_EXIT
        # 2) 20s < hold_seconds < 60s -> HOLD (never close early)
        # 3) hold_seconds >= 60s -> MAX_60S_MANUAL_EXIT (unconditional close)
        from services.lifetime_exit import (
            FIRST_STAGE_POSITIVE_SECONDS,
            REASON_FIRST_20S_POSITIVE,
            REASON_MAX_60S_MANUAL,
            UNCONDITIONAL_CLOSE_SECONDS,
        )

        hold_sec = max(0.0, float(sess.hold_seconds or 0.0))
        if hold_sec <= FIRST_STAGE_POSITIVE_SECONDS:
            if float(sess.net_pnl_usdt or 0.0) > 0.0:
                decision = "CLOSE_MARKET"
                reason = REASON_FIRST_20S_POSITIVE
            else:
                decision = "HOLD"
                reason = ""
        elif hold_sec < UNCONDITIONAL_CLOSE_SECONDS:
            decision = "HOLD"
            reason = ""
        else:
            decision = "CLOSE_MARKET"
            reason = REASON_MAX_60S_MANUAL

        # The DeepSeek advisor may only soften a *soft* exit; hard stops and the
        # 300s cap always execute. It is throttled per session and bounded by a
        # short grace window so it can never hold a losing position forever.
        if advisor is not None and reason:
            decision, reason = await self._apply_llm_advice(
                sess, decision, reason, now, advisor
            )

        if decision == "TRAILING_PROFIT" and sess.status == SessionStatus.ARMED_OPEN:
            prev_status = sess.status
            sess.status = SessionStatus.TRAILING_PROFIT
            sess.trail_floor_pct = (
                compute_trail_floor_pct(sess.peak_net_pnl_pct / 100.0, self.config) * 100.0
            )
            self._persist(sess)
            self._log_transition(
                sess, prev_status, SessionStatus.TRAILING_PROFIT, reason or "TRAIL_ARMED"
            )
            actions.append(
                {
                    "session_id": sid,
                    "action": "STATE_TRANSITION",
                    "status": SessionStatus.TRAILING_PROFIT.value,
                    "reason": reason or "TRAIL_ARMED",
                    "peak_net_pnl_pct": round(sess.peak_net_pnl_pct, 4),
                    "trail_floor_pct": round(sess.trail_floor_pct, 4),
                }
            )
            return

        if decision == "PARTIAL_CLOSE" and reason:
            fraction = float(
                (metrics or {}).get("pending_close_fraction")
                or self.config.adaptive.tp1_close_fraction
            )
            await self._attempt_partial_close(
                sess,
                executor=executor,
                fraction=fraction,
                reason=reason,
                now=now,
                current_price=current_price,
                actions=actions,
            )
            return

        if decision == "CLOSE_MAKER" and sess.status in {
            SessionStatus.ARMED_OPEN,
            SessionStatus.TRAILING_PROFIT,
        } and reason:
            maker_px = breakeven_maker_price(sess.entry_price, sess.side, self.config)
            try:
                res = await executor.place_maker_exit(sess, limit_price=maker_px, reason=reason)
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            if res.get("ok"):
                prev_status = sess.status
                sess.maker_exit_order_id = str(res.get("order_id") or "")
                sess.maker_since = float(now)
                sess.exit_reason = reason
                sess.status = SessionStatus.SCRATCH_MAKER
                self.engine.mark_maker_pending(sid, now)
                self._persist(sess)
                self._log_transition(sess, prev_status, SessionStatus.SCRATCH_MAKER, reason)
                actions.append(
                    {
                        "session_id": sid,
                        "action": "CLOSE_MAKER",
                        "status": SessionStatus.SCRATCH_MAKER.value,
                        "reason": reason,
                        "limit_price": maker_px,
                        "order_id": sess.maker_exit_order_id,
                    }
                )
            else:
                self._persist(sess)
            return

        if decision == "CLOSE_MARKET" and reason:
            prev_status = sess.status
            # SCRATCH_MAKER -> CLOSING_MARKET must cancel the resting maker
            # leg before the reduce-only market order is sent.
            if prev_status == SessionStatus.SCRATCH_MAKER and sess.maker_exit_order_id:
                try:
                    await executor.cancel_orders(sess, [sess.maker_exit_order_id])
                except Exception:
                    pass
            sess.status = SessionStatus.CLOSING_MARKET
            sess.exit_reason = reason
            self._persist(sess)
            self._log_transition(sess, prev_status, SessionStatus.CLOSING_MARKET, reason)
            await self._attempt_market_close(
                sess,
                executor=executor,
                reason=reason,
                now=now,
                current_price=current_price,
                actions=actions,
            )
            return

        self._persist(sess)

    async def _apply_llm_advice(
        self,
        sess: PositionSession,
        decision: str,
        reason: str,
        now: float,
        advisor: Any,
    ) -> tuple[str, str]:
        from services.strategy_d_adaptive_exit import HARD_EXIT_REASONS, SOFT_EXIT_REASONS

        if reason not in SOFT_EXIT_REASONS:
            return decision, reason
        if now < float(sess.llm_hold_until or 0.0):
            return "HOLD", reason
        if now - float(sess.last_llm_advice_ts or 0.0) < 15.0:
            return decision, reason
        sess.last_llm_advice_ts = now
        try:
            advice = await advisor.advise(sess, reason=reason, now=now)
        except Exception:
            advice = None
        if not isinstance(advice, dict):
            return decision, reason
        action = str(advice.get("action") or "").strip().upper()
        confidence = float(advice.get("confidence") or 0.0)
        if action == "HOLD" and confidence >= 0.6:
            sess.llm_hold_until = now + 30.0
            self._persist(sess)
            logger.info(
                "STRATEGY_D_LLM_HOLD | %s | reason=%s confidence=%.2f hold_until=+30s",
                sess.session_id,
                reason,
                confidence,
            )
            return "HOLD", reason
        if action == "PARTIAL":
            return "PARTIAL_CLOSE", f"{reason}_LLM_PARTIAL"
        if action == "CLOSE":
            return "CLOSE_MARKET", f"{reason}_LLM_CLOSE"
        return decision, reason

    async def _attempt_partial_close(
        self,
        sess: PositionSession,
        *,
        executor: StrategyDExitExecutor,
        fraction: float,
        reason: str,
        now: float,
        current_price: float,
        actions: list[dict[str, Any]],
    ) -> None:
        frac = max(0.05, min(0.95, float(fraction or 0.0)))
        try:
            res = await executor.close_partial(sess, fraction=frac, reason=reason)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        closed_qty = float(res.get("closed_qty") or 0.0)
        if res.get("ok") and closed_qty > 0:
            actual_fraction = closed_qty / max(float(sess.qty or 0.0), 1e-9)
            exit_px = float(res.get("avg_price") or current_price or sess.current_price)
            realized = self.engine.partial_close(
                sess.session_id, actual_fraction, exit_px, now
            )
            metrics = self.engine.get_metrics(sess.session_id) or {}
            sess.qty = float(metrics.get("qty") or max(0.0, sess.qty - closed_qty))
            sess.notional_usdt = max(0.0, sess.entry_price * sess.qty)
            sess.tp1_done = True
            sess.realized_net_usdt = float(
                (realized or {}).get("realized_net_usdt") or sess.realized_net_usdt
            )
            sess.net_pnl_usdt = float(metrics.get("net_pnl_usdt") or sess.net_pnl_usdt)
            sess.net_pnl_pct = float(metrics.get("net_pnl_pct") or sess.net_pnl_pct)
            sess.last_tick_at = now
            self._persist(sess)
            actions.append(
                {
                    "session_id": sess.session_id,
                    "action": "PARTIAL_CLOSE",
                    "status": sess.status.value,
                    "reason": reason,
                    "closed_qty": round(closed_qty, 10),
                    "remaining_qty": round(sess.qty, 10),
                    "realized_net_usdt": round(sess.realized_net_usdt, 4),
                }
            )
            logger.info(
                "STRATEGY_D_PARTIAL_CLOSE | %s | reason=%s closed_qty=%.8f remaining=%.8f realized_net=%+.4f",
                sess.session_id,
                reason,
                closed_qty,
                sess.qty,
                sess.realized_net_usdt,
            )
            return

        sess.last_tick_at = now
        self._persist(sess)
        actions.append(
            {
                "session_id": sess.session_id,
                "action": "PARTIAL_CLOSE_RETRY",
                "status": sess.status.value,
                "reason": reason,
                "error": str(res.get("error") or "partial_not_filled"),
            }
        )


_DEFAULT_MANAGER: StrategyDSessionManager | None = None


def get_strategy_d_session_manager(
    *,
    db_path: Path | str | None = None,
) -> StrategyDSessionManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None or (db_path is not None and Path(db_path) != _DEFAULT_MANAGER.db_path):
        _DEFAULT_MANAGER = StrategyDSessionManager(db_path=db_path)
    return _DEFAULT_MANAGER


def reset_strategy_d_session_manager() -> None:
    global _DEFAULT_MANAGER
    _DEFAULT_MANAGER = None
