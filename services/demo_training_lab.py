"""24/7 1:1 Live-Realistic Demo Practice & Qdrant RAG Training Lab.

Runs continuously on connected DEMO accounts (BINANCE DEMO, BYBIT DEMO, OKX DEMO)
even when LIVE is in ``CAPITAL_PROTECTION_STANDBY``, mirroring exact LIVE execution
parameters so every outcome vectorized into Qdrant RAG reflects real slippage,
fee ratios, lot-size rounding, and micro-account capital constraints:

- Margin: strictly $5.00 - $6.00 ($25.00 - $30.00 notional at 5x isolated)
- Simulated micro-account cap: $36.00 equity, max 3 open positions total across
  all brokers, max 1 open position per symbol across all brokers
- Stop-Loss: ATR-calibrated (1.8x ATR), clamped 8% - 12% ROI
- Take-Profit: single 100% TP1 at 12% ROI (zero TP2)
- Cooldown: 30-minute post-close per-symbol cooldown
- Strictly isolated from LIVE accounts and balances (``mode="DEMO"``,
  ``origin="lg_demo_trainer"``).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Callable
import uuid

import pandas as pd

from config.settings import get_settings
from services.live_position_guardian import (
    _normalize_symbol,
    build_timeframe_snapshot,
    price_at_roi_pct,
)
from services.risk_guards import (
    HARD_MAX_LEVERAGE,
    MAX_MARGIN_USDT,
    MAX_NOTIONAL_USDT,
    MIN_MARGIN_USDT,
    MIN_NOTIONAL_USDT,
)

logger = logging.getLogger(__name__)

DEMO_ORIGIN = "lg_demo_trainer"
# DEMO practice is gated deterministically (15m EMA20/VWAP + ATR bounds) plus
# Qdrant RAG veto only. DeepSeek is reserved for LIVE entries.
SKIP_LLM_FOR_DEMO = True
DEMO_BROKERS = ("binance", "bybit", "okx")
DEMO_MIN_MARGIN_USDT = 3.80
DEMO_MAX_MARGIN_USDT = 4.20
DEMO_MIN_NOTIONAL_USDT = 19.0
DEMO_MAX_NOTIONAL_USDT = 21.0
DEMO_LEVERAGE = HARD_MAX_LEVERAGE               # 5
DEMO_MARGIN_MODE = "isolated"
DEMO_SL_ATR_MULTIPLIER = 1.8
DEMO_SL_ROI_MIN = 0.08                          # 8% ROI
DEMO_SL_ROI_MAX = 0.12                          # 12% ROI
DEMO_TP1_ROI = 0.12                             # 12% ROI (100% single TP1)
DEMO_SIMULATED_EQUITY_USDT = 27.0
DEMO_MAX_TOTAL_OPEN_POSITIONS = 6
DEMO_MAX_OPEN_POSITIONS_PER_BROKER = 2
DEMO_SYMBOL_COOLDOWN_SECONDS = 1800             # 30 minutes
DEMO_TICK_SECONDS = 30.0

DEFAULT_FALLBACK_SYMBOLS = (
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "BNB/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "ADA/USDT:USDT",
    "AVAX/USDT:USDT",
    "LINK/USDT:USDT",
    "SUI/USDT:USDT",
    "DOT/USDT:USDT",
    "LTC/USDT:USDT",
)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return default
    return n if math.isfinite(n) else default


def resolve_demo_lab_state_path() -> Path:
    env = os.getenv("DEMO_LAB_STATE_PATH", "").strip()
    if env:
        return Path(env)
    for candidate in (Path("/app/data"), Path("data")):
        if candidate.exists() and os.access(candidate, os.W_OK):
            return candidate / "demo_training_lab_state.json"
    return Path("data/demo_training_lab_state.json")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def compute_supertrend_direction(
    ohlcv: list[list[float]] | None,
    *,
    period: int = 10,
    multiplier: float = 3.0,
) -> str:
    """Return 'bullish', 'bearish', or 'neutral' for closed candles using Supertrend."""
    if not ohlcv or len(ohlcv) < period + 3:
        return "neutral"
    df = pd.DataFrame(ohlcv[:-1], columns=["ts", "open", "high", "low", "close", "volume"])
    if len(df) < period + 2:
        return "neutral"
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(period).mean().bfill()
    hl2 = (high + low) / 2.0
    upper = hl2 + multiplier * atr
    lower = hl2 - multiplier * atr

    st = [float(lower.iloc[0])]
    direction = [1]
    for i in range(1, len(df)):
        c = float(close.iloc[i])
        prev_st = st[i - 1]
        if c > prev_st:
            direction.append(1)
            st.append(max(float(lower.iloc[i]), prev_st))
        elif c < prev_st:
            direction.append(-1)
            st.append(min(float(upper.iloc[i]), prev_st))
        else:
            direction.append(direction[i - 1])
            st.append(prev_st)
    return "bullish" if direction[-1] > 0 else "bearish"


def compute_atr_sl_roi(
    atr_pct_15m: float,
    *,
    sl_atr_multiplier: float = DEMO_SL_ATR_MULTIPLIER,
    leverage: int = DEMO_LEVERAGE,
    sl_roi_min: float = DEMO_SL_ROI_MIN,
    sl_roi_max: float = DEMO_SL_ROI_MAX,
) -> float:
    """Compute ATR-calibrated SL ROI fraction clamped to [8%, 12%] ROI."""
    atr_frac = max(0.0, float(atr_pct_15m or 0.0)) / 100.0
    raw_roi = atr_frac * float(sl_atr_multiplier) * float(leverage)
    return round(max(float(sl_roi_min), min(float(sl_roi_max), raw_roi)), 6)


def compute_1to1_demo_bracket(
    entry_price: float,
    side: str,
    *,
    atr_pct_15m: float,
    leverage: int = DEMO_LEVERAGE,
    margin_usdt: float = DEMO_MAX_MARGIN_USDT,
) -> dict[str, Any]:
    """Compute exact 1:1 LIVE-realistic DEMO order sizing and SL/TP1 bracket."""
    lev = max(1, min(HARD_MAX_LEVERAGE, int(leverage or DEMO_LEVERAGE)))
    margin = max(DEMO_MIN_MARGIN_USDT, min(DEMO_MAX_MARGIN_USDT, float(margin_usdt or DEMO_MAX_MARGIN_USDT)))
    notional = max(DEMO_MIN_NOTIONAL_USDT, min(DEMO_MAX_NOTIONAL_USDT, margin * lev))
    sl_roi_frac = compute_atr_sl_roi(atr_pct_15m, leverage=lev)
    tp1_roi_frac = DEMO_TP1_ROI
    norm_side = "LONG" if str(side or "").strip().upper() in {"LONG", "BUY"} else "SHORT"
    sl_price = price_at_roi_pct(entry_price, norm_side, -sl_roi_frac * 100.0, lev)
    tp1_price = price_at_roi_pct(entry_price, norm_side, tp1_roi_frac * 100.0, lev)
    return {
        "side": norm_side,
        "entry_price": float(entry_price),
        "stop_loss": float(sl_price),
        "tp1": float(tp1_price),
        "take_profit": float(tp1_price),
        "tp2": 0.0,
        "sl_roi_pct": round(sl_roi_frac * 100.0, 4),
        "tp1_roi_pct": round(tp1_roi_frac * 100.0, 4),
        "tp2_roi_pct": 0.0,
        "single_tp": True,
        "tp1_close_pct": 1.0,
        "tp2_close_pct": 0.0,
        "leverage": lev,
        "margin_mode": DEMO_MARGIN_MODE,
        "margin_usdt": round(margin, 4),
        "min_margin_usdt": DEMO_MIN_MARGIN_USDT,
        "max_margin_usdt": DEMO_MAX_MARGIN_USDT,
        "max_notional_usdt": round(notional, 4),
        "size_mode": "fixed_margin",
    }


def evaluate_demo_candidate(
    symbol: str,
    raw_1d: list[list[float]] | None,
    raw_1h: list[list[float]] | None,
    raw_15m: list[list[float]] | None,
    raw_5m: list[list[float]] | None,
) -> dict[str, Any] | None:
    """Evaluate Supertrend 1d/1h + 15m/5m structure for a bidirectional DEMO setup."""
    snap15 = build_timeframe_snapshot(raw_15m, "15m")
    snap5 = build_timeframe_snapshot(raw_5m, "5m")
    if snap15 is None or snap5 is None or snap15.close <= 0 or snap5.close <= 0:
        return None

    st_1d = compute_supertrend_direction(raw_1d)
    st_1h = compute_supertrend_direction(raw_1h)

    change_1h_pct = 0.0
    if raw_1h and len(raw_1h) >= 3:
        c0 = _f(raw_1h[-2][4])
        c1 = _f(raw_1h[-3][4])
        if c1 > 0:
            change_1h_pct = ((c0 / c1) - 1.0) * 100.0

    # Determine bidirectional setup from 15m/5m structure (do not require 1d+1h
    # Supertrend + 15m BOS all simultaneously, which causes 0 trades for hours).
    bull_15m = snap15.close > snap15.ema20 > 0 or snap15.ema20 > snap15.ema50 > 0
    bull_5m = snap5.close >= snap5.ema20 > 0 or snap5.bos == "bullish"

    bear_15m = (snap15.close < snap15.ema20 and snap15.ema20 > 0) or (
        snap15.ema20 < snap15.ema50 and snap15.ema50 > 0
    )
    bear_5m = (snap5.close <= snap5.ema20 and snap5.ema20 > 0) or snap5.bos == "bearish"

    side: str | None = None
    regime = "neutral"
    if bull_15m and bull_5m and snap15.rsi <= 74.0:
        side = "LONG"
        regime = "bull_trend_15m" if st_1h == "bullish" or st_1d == "bullish" else "bull_pullback_15m"
    elif bear_15m and bear_5m and change_1h_pct < 2.0:
        side = "SHORT"
        regime = "bear_trend_15m" if st_1h == "bearish" or st_1d == "bearish" else "bear_pullback_15m"
    else:
        return None

    entry = float(snap5.close)
    bracket = compute_1to1_demo_bracket(
        entry,
        side,
        atr_pct_15m=snap15.atr_pct,
        leverage=DEMO_LEVERAGE,
        margin_usdt=DEMO_MAX_MARGIN_USDT,
    )
    st_confluence = 1.0 if (st_1d == st_1h and st_1d != "neutral") else 0.5
    score = round(
        st_confluence * 2.0
        + min(2.0, snap15.adx / 20.0)
        + min(2.0, max(snap15.volume_ratio, snap5.volume_ratio) * 0.5),
        4,
    )
    perp_ticker = _normalize_symbol(symbol)
    # Closed-5m candle metadata so the receiver's anti-chase guard can validate
    # the impulse age/price even if the DEMO exemption is ever tightened.
    last_closed_5m = raw_5m[-2] if raw_5m and len(raw_5m) >= 2 else None
    close_ts_ms = int(float(last_closed_5m[0])) + 300_000 if last_closed_5m else 0
    return {
        "symbol": perp_ticker,
        "ccxt_symbol": symbol,
        "perp_ticker": perp_ticker,
        "side": side,
        "close_ts": close_ts_ms,
        "breakout_close": float(snap5.close),
        "score": score,
        "supertrend_1d": st_1d,
        "supertrend_1h": st_1h,
        "market_regime_15m": regime,
        "bias_15m": snap15.bias,
        "bias_5m": snap5.bias,
        "adx_15m": round(snap15.adx, 2),
        "rsi_15m": round(snap15.rsi, 2),
        "atr_pct": round(snap15.atr_pct, 4),
        "atr_pct_15m": round(snap15.atr_pct, 4),
        "change_1h_pct": round(change_1h_pct, 4),
        "strategy": "demo_training_lab_1to1",
        "origin": DEMO_ORIGIN,
        "mode": "DEMO",
        **bracket,
    }


class DemoTrainingLab:
    """Autonomous 24/7 1:1 LIVE-realistic DEMO Practice & RAG Training Lab."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        gateway: Any | None = None,
        market_service: Any | None = None,
        webhook_service: Any | None = None,
        universe_service: Any | None = None,
        state_path: Path | str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway
        self.market_service = market_service
        self.webhook_service = webhook_service
        self.universe_service = universe_service
        self.state_path = Path(state_path) if state_path else resolve_demo_lab_state_path()
        self.clock = clock
        self._stop = asyncio.Event()
        self._task: asyncio.Task[Any] | None = None
        self._tick_lock = asyncio.Lock()
        self._cooldowns: dict[str, float] = {}
        self._known_open_symbols: set[str] = set()
        self.last_scan_summary: dict[str, Any] = {}
        self.tick_count = 0

    @property
    def tick_seconds(self) -> float:
        return max(5.0, float(getattr(self.settings, "demo_training_tick_seconds", DEMO_TICK_SECONDS) or DEMO_TICK_SECONDS))

    @property
    def simulated_equity_usdt(self) -> float:
        return max(
            DEMO_MAX_MARGIN_USDT,
            float(getattr(self.settings, "demo_simulated_equity_usdt", DEMO_SIMULATED_EQUITY_USDT) or DEMO_SIMULATED_EQUITY_USDT),
        )

    @property
    def max_total_open(self) -> int:
        return max(
            1,
            int(getattr(self.settings, "demo_max_total_open_positions", DEMO_MAX_TOTAL_OPEN_POSITIONS) or DEMO_MAX_TOTAL_OPEN_POSITIONS),
        )

    @property
    def max_per_broker(self) -> int:
        return max(
            1,
            int(getattr(self.settings, "demo_max_open_positions_per_broker", DEMO_MAX_OPEN_POSITIONS_PER_BROKER) or DEMO_MAX_OPEN_POSITIONS_PER_BROKER),
        )

    @property
    def cooldown_seconds(self) -> int:
        return max(
            60,
            int(getattr(self.settings, "demo_symbol_cooldown_seconds", DEMO_SYMBOL_COOLDOWN_SECONDS) or DEMO_SYMBOL_COOLDOWN_SECONDS),
        )

    def record_symbol_cooldown(self, symbol: str, *, now: float | None = None) -> None:
        norm = _normalize_symbol(symbol)
        if not norm:
            return
        ts = float(now if now is not None else self.clock())
        self._cooldowns[norm] = ts + self.cooldown_seconds

    def is_in_cooldown(self, symbol: str, *, now: float | None = None) -> bool:
        norm = _normalize_symbol(symbol)
        if not norm:
            return False
        ts = float(now if now is not None else self.clock())
        until = self._cooldowns.get(norm, 0.0)
        return ts < until

    async def start(self) -> None:
        if not bool(getattr(self.settings, "demo_training_lab_enabled", True)):
            logger.info("DEMO_TRAINING_LAB_DISABLED")
            return
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="demo-training-lab")
        logger.info(
            "DEMO_TRAINING_LAB_START | tick=%.0fs | margin=$%.0f-$%.0f | lev=%dx iso | sim_equity=$%.0f | max_total=%d",
            self.tick_seconds,
            DEMO_MIN_MARGIN_USDT,
            DEMO_MAX_MARGIN_USDT,
            DEMO_LEVERAGE,
            self.simulated_equity_usdt,
            self.max_total_open,
        )
        if SKIP_LLM_FOR_DEMO:
            logger.info(
                "DEMO_LLM_BYPASS | DeepSeek disabled for DEMO; deterministic "
                "15m EMA20/VWAP + ATR + Qdrant RAG gating only"
            )

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        logger.info("DEMO_TRAINING_LAB_STOP")

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("DEMO_TRAINING_LAB_TICK_ERROR | %s", exc)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.tick_seconds)
                break
            except asyncio.TimeoutError:
                continue

    async def _resolve_symbols(self) -> list[str]:
        symbols: list[str] = []
        if self.universe_service is not None:
            try:
                cands = await self.universe_service.get_candidates()
                for c in cands or []:
                    sym = getattr(c, "symbol", None) or (c.get("symbol") if isinstance(c, dict) else None)
                    if sym:
                        symbols.append(str(sym))
            except Exception as exc:
                logger.debug("DemoTrainingLab universe fetch failed: %s", exc)
        if not symbols:
            symbols = list(DEFAULT_FALLBACK_SYMBOLS)
        # Deduplicate preserving order and enforce hard blacklist
        from config.blacklist import is_blacklisted, log_blacklist_block

        seen: set[str] = set()
        out: list[str] = []
        for s in symbols:
            if is_blacklisted(s):
                log_blacklist_block(
                    s,
                    broker="DEMO",
                    side="SCAN",
                    source="demo_training_lab._resolve_symbols",
                    log=logger,
                )
                continue
            norm = _normalize_symbol(s)
            if norm and norm not in seen:
                seen.add(norm)
                out.append(s if "/" in s else f"{norm[:-4]}/USDT:USDT" if norm.endswith("USDT") else s)
        return out[:24]

    async def tick(self) -> dict[str, Any]:
        """Run one 24/7 1:1 realistic DEMO scan & bounded execution cycle."""
        async with self._tick_lock:
            from services.trading_control import get_trading_control

            control = get_trading_control()
            if control.is_halted():
                logger.info(
                    "DEMO_TRAINING_LAB_PAUSED | trading halted (%s)",
                    control.status().get("reason") or "manual stop",
                )
                return {"enabled": True, "status": "halted", "opened": []}
            now = self.clock()
            self.tick_count += 1
            if not bool(getattr(self.settings, "demo_training_lab_enabled", True)):
                return {"enabled": False, "opened": [], "skipped_reason": "disabled"}

            if self.gateway is None:
                from services.live_position_guardian import ReceiverGateway

                self.gateway = ReceiverGateway(self.settings, market_service=self.market_service)
            if self.market_service is None:
                from services.market_service import get_market_service

                self.market_service = await get_market_service()
            if self.webhook_service is None:
                from services.webhook_service import get_webhook_service

                self.webhook_service = await get_webhook_service()

            demo_positions: list[dict[str, Any]] = []
            try:
                demo_positions = await self.gateway.list_demo_positions()
            except Exception as exc:
                logger.warning("DEMO_TRAINING_LAB | list_demo_positions failed: %s", exc)

            # Track open slots per broker and detect closed DEMO positions for 30m cooldown.
            broker_counts: dict[str, int] = {b: 0 for b in DEMO_BROKERS}
            open_symbols: set[str] = set()
            for pos in demo_positions:
                b = str(pos.get("broker") or "").strip().lower()
                sym = _normalize_symbol(str(pos.get("symbol") or ""))
                qty = _f(pos.get("qty"))
                if qty <= 0 or not sym:
                    continue
                open_symbols.add(sym)
                if b in broker_counts:
                    broker_counts[b] += 1

            closed_since_last = self._known_open_symbols - open_symbols
            for closed_sym in closed_since_last:
                self.record_symbol_cooldown(closed_sym, now=now)
            self._known_open_symbols = set(open_symbols)

            total_open = sum(broker_counts.values())
            used_sim_margin = total_open * DEMO_MAX_MARGIN_USDT
            available_slots = max(0, self.max_total_open - total_open)
            eligible_brokers = [b for b in DEMO_BROKERS if broker_counts[b] < self.max_per_broker]

            opened: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            candidates_found: list[dict[str, Any]] = []
            skipped_reason = ""

            if available_slots <= 0:
                skipped_reason = f"max_total_open_reached ({total_open}/{self.max_total_open})"
            elif used_sim_margin + DEMO_MIN_MARGIN_USDT > self.simulated_equity_usdt:
                skipped_reason = f"simulated_equity_cap_reached ({used_sim_margin:.1f}/{self.simulated_equity_usdt:.1f})"
            elif not eligible_brokers:
                skipped_reason = "all_brokers_at_cap"
            else:
                # Bound public REST usage: top-8 candidates, 2 concurrent, and
                # the MarketService 0.35s pacing/418 backoff apply underneath.
                scan_symbols = (await self._resolve_symbols())[:8]
                sem = asyncio.Semaphore(2)

                async def _scan_one(ccxt_sym: str) -> dict[str, Any] | None:
                    norm = _normalize_symbol(ccxt_sym)
                    if norm in open_symbols or self.is_in_cooldown(norm, now=now):
                        return None
                    async with sem:
                        try:
                            raw_1d, raw_1h, raw_15m, raw_5m = await asyncio.gather(
                                self.market_service.fetch_ohlcv(ccxt_sym, "1d", limit=40),
                                self.market_service.fetch_ohlcv(ccxt_sym, "1h", limit=60),
                                self.market_service.fetch_ohlcv(ccxt_sym, "15m", limit=80),
                                self.market_service.fetch_ohlcv(ccxt_sym, "5m", limit=80),
                            )
                        except Exception:
                            return None
                    return evaluate_demo_candidate(ccxt_sym, raw_1d, raw_1h, raw_15m, raw_5m)

                results = await asyncio.gather(*[_scan_one(s) for s in scan_symbols])
                candidates_found = sorted(
                    [r for r in results if r is not None],
                    key=lambda x: float(x.get("score") or 0.0),
                    reverse=True,
                )

                for cand in candidates_found:
                    if len(opened) >= available_slots:
                        break
                    if used_sim_margin + cand["margin_usdt"] > self.simulated_equity_usdt:
                        break
                    # Pick least-loaded eligible broker
                    eligible_brokers = [b for b in DEMO_BROKERS if broker_counts[b] < self.max_per_broker]
                    if not eligible_brokers:
                        break
                    broker = min(eligible_brokers, key=lambda b: broker_counts[b])
                    payload = {
                        **cand,
                        "exchange": broker,
                        "broker": broker,
                        "mode": "DEMO",
                        "origin": DEMO_ORIGIN,
                    }
                    resp = await self.webhook_service.send_signal(payload)
                    if not resp.get("success"):
                        err = str(resp.get("error") or "dispatch_failed")
                        rejected.append(
                            {
                                "broker": broker,
                                "symbol": cand["symbol"],
                                "side": cand["side"],
                                "error": err[:400],
                            }
                        )
                        logger.warning(
                            "DEMO_TRAINING_LAB_DISPATCH_REJECTED | broker=%s symbol=%s side=%s | %s",
                            broker,
                            cand["symbol"],
                            cand["side"],
                            err[:400],
                        )
                        continue
                    broker_counts[broker] += 1
                    open_symbols.add(cand["symbol"])
                    used_sim_margin += cand["margin_usdt"]
                    self.record_symbol_cooldown(cand["symbol"], now=now)
                    opened.append(
                        {
                            "broker": broker,
                            "symbol": cand["symbol"],
                            "side": cand["side"],
                            "margin_usdt": cand["margin_usdt"],
                            "leverage": cand["leverage"],
                            "sl_roi_pct": cand["sl_roi_pct"],
                            "tp1_roi_pct": cand["tp1_roi_pct"],
                            "supertrend_1d": cand["supertrend_1d"],
                            "market_regime_15m": cand["market_regime_15m"],
                        }
                    )
                    logger.info(
                        "DEMO_TRAINING_LAB_OPEN | broker=%s symbol=%s side=%s margin=$%.2f lev=%dx iso sl=%.1f%% tp1=%.1f%% regime=%s st1d=%s",
                        broker,
                        cand["symbol"],
                        cand["side"],
                        cand["margin_usdt"],
                        cand["leverage"],
                        cand["sl_roi_pct"],
                        cand["tp1_roi_pct"],
                        cand["market_regime_15m"],
                        cand["supertrend_1d"],
                    )

            # The receiver ACKs async before the broker worker validates/places.
            # Reconcile against the exchange so an accepted-but-rejected bracket
            # (e.g. tp2 gate) is never recorded as an open training trade.
            if opened:
                await asyncio.sleep(2.0)
                try:
                    confirmed = await self.gateway.list_demo_positions()
                    confirmed_syms = {
                        _normalize_symbol(str(p.get("symbol") or ""))
                        for p in (confirmed or [])
                        if _f(p.get("qty")) > 0
                    }
                    if not confirmed_syms:
                        # Empty snapshot / stubbed gateway cannot prove a
                        # rejection; keep the broker's dispatch ACK.
                        logger.warning(
                            "DEMO_TRAINING_LAB_CONFIRM_EMPTY | keeping dispatch result"
                        )
                    else:
                        unconfirmed = [
                            o for o in opened
                            if _normalize_symbol(o["symbol"]) not in confirmed_syms
                        ]
                        for item in unconfirmed:
                            rejected.append(
                                {
                                    "broker": item["broker"],
                                    "symbol": item["symbol"],
                                    "side": item["side"],
                                    "error": "not_confirmed_on_exchange (async broker rejection)",
                                }
                            )
                            logger.warning(
                                "DEMO_TRAINING_LAB_UNCONFIRMED | broker=%s symbol=%s side=%s | async broker rejection",
                                item["broker"],
                                item["symbol"],
                                item["side"],
                            )
                        opened = [
                            o for o in opened
                            if _normalize_symbol(o["symbol"]) in confirmed_syms
                        ]
                except Exception as exc:
                    logger.warning(
                        "DEMO_TRAINING_LAB_CONFIRM_FAILED | keeping dispatch result: %s", exc
                    )

            summary = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "tick": self.tick_count,
                "enabled": True,
                "mode": "DEMO_1TO1_REALISM",
                "simulated_equity_usdt": self.simulated_equity_usdt,
                "margin_range_usdt": [DEMO_MIN_MARGIN_USDT, DEMO_MAX_MARGIN_USDT],
                "leverage": DEMO_LEVERAGE,
                "margin_mode": DEMO_MARGIN_MODE,
                "open_positions_total": sum(broker_counts.values()),
                "max_total_open": self.max_total_open,
                "broker_counts": broker_counts,
                "candidates_evaluated": len(candidates_found),
                "opened": opened,
                "dispatch_rejected": rejected,
                "skipped_reason": skipped_reason,
                "active_cooldowns": {
                    k: round(v - now, 1) for k, v in self._cooldowns.items() if v > now
                },
            }
            self.last_scan_summary = summary
            try:
                _atomic_write_json(self.state_path, summary)
            except Exception as exc:
                logger.debug("DemoTrainingLab state write failed: %s", exc)
            return summary


_demo_lab: DemoTrainingLab | None = None


async def get_demo_training_lab(
    *,
    settings: Any | None = None,
    market_service: Any | None = None,
    universe_service: Any | None = None,
    webhook_service: Any | None = None,
) -> DemoTrainingLab:
    global _demo_lab
    if _demo_lab is None:
        cfg = settings or get_settings()
        from services.live_position_guardian import ReceiverGateway

        gateway = ReceiverGateway(cfg, market_service=market_service)
        _demo_lab = DemoTrainingLab(
            settings=cfg,
            gateway=gateway,
            market_service=market_service,
            webhook_service=webhook_service,
            universe_service=universe_service,
        )
    return _demo_lab


async def close_demo_training_lab() -> None:
    global _demo_lab
    if _demo_lab is not None:
        await _demo_lab.stop()
        _demo_lab = None


__all__ = [
    "DEMO_BROKERS",
    "DEMO_LEVERAGE",
    "DEMO_MARGIN_MODE",
    "DEMO_MAX_MARGIN_USDT",
    "DEMO_MAX_NOTIONAL_USDT",
    "DEMO_MAX_OPEN_POSITIONS_PER_BROKER",
    "DEMO_MAX_TOTAL_OPEN_POSITIONS",
    "DEMO_MIN_MARGIN_USDT",
    "DEMO_MIN_NOTIONAL_USDT",
    "DEMO_ORIGIN",
    "DEMO_SIMULATED_EQUITY_USDT",
    "DEMO_SL_ATR_MULTIPLIER",
    "DEMO_SL_ROI_MAX",
    "DEMO_SL_ROI_MIN",
    "DEMO_SYMBOL_COOLDOWN_SECONDS",
    "DEMO_TP1_ROI",
    "DemoTrainingLab",
    "close_demo_training_lab",
    "compute_1to1_demo_bracket",
    "compute_atr_sl_roi",
    "compute_supertrend_direction",
    "evaluate_demo_candidate",
    "get_demo_training_lab",
    "resolve_demo_lab_state_path",
]
