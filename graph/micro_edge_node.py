"""Deterministic micro edge filter and adaptive MICRO_SL / MICRO_TP node."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from langgraph.types import Command

from config.settings import get_settings
from models.state import CoinMonitorState, update_bulk_state
from services.live_status_service import record_candidate
from services.market_service import get_market_service
from services.micro_strategy import compute_micro_edge, compute_micro_levels

logger = logging.getLogger(__name__)


def _tick_size_from_market(client: Any, symbol: str, entry: float) -> float:
    markets = getattr(client, "markets", None) or {}
    market = markets.get(symbol) or markets.get(f"{symbol}:USDT") or {}
    raw = market.get("tickSize") or market.get("tick_size")
    try:
        tick = float(raw or 0.0)
    except (TypeError, ValueError):
        tick = 0.0
    if tick > 0:
        return tick
    precision = (market.get("precision") or {}).get("price")
    try:
        decimals = int(precision)
        if 0 <= decimals <= 18:
            return 10.0 ** (-decimals)
    except (TypeError, ValueError):
        pass
    return max(entry * 1e-6, 1e-9)


def _momentum_pct(market_data: Any) -> float:
    closes = [float(getattr(c, "close", 0.0) or 0.0) for c in getattr(market_data, "ohlcv", [])[-6:]]
    closes = [c for c in closes if c > 0]
    if len(closes) < 2:
        return float(getattr(market_data, "change_1h_pct", 0.0) or 0.0)
    return (closes[-1] / closes[0] - 1.0) * 100.0


async def _orderbook_metrics(market_service: Any, exchange: str, symbol: str) -> tuple[float, float]:
    client = market_service.get_exchange_client(exchange)
    if client is None:
        return 0.0, 0.0
    try:
        async with market_service._rate_limited():
            book = await client.fetch_order_book(symbol, limit=5)
    except Exception as exc:
        logger.debug("micro orderbook fetch failed for %s: %s", symbol, exc)
        return 0.0, 0.0

    bid_notional = 0.0
    ask_notional = 0.0
    for side, target in (("bids", "bid"), ("asks", "ask")):
        notional = 0.0
        for level in (book.get(side) or [])[:5]:
            try:
                price = float(level[0])
                amount = float(level[1])
            except (TypeError, ValueError, IndexError):
                continue
            notional += price * amount
        if target == "bid":
            bid_notional = notional
        else:
            ask_notional = notional
    total = bid_notional + ask_notional
    imbalance = (bid_notional - ask_notional) / total if total > 0 else 0.0
    return total, imbalance


async def micro_edge_filter_node(state: CoinMonitorState) -> Command:
    settings = get_settings()
    market_service = await get_market_service()
    signals = dict(state.get("breakout_signals") or {})
    market_data_dict = state.get("market_data") or {}
    exchange = str(state.get("exchange") or settings.exchange_id)

    for symbol, signal in signals.items():
        if signal is None or not getattr(signal, "confirmed", False):
            continue
        market_data = market_data_dict.get(symbol)
        if market_data is None:
            signal.confirmed = False
            record_candidate(
                symbol=symbol,
                exchange=exchange,
                stage="evaluate",
                direction=getattr(signal, "direction", ""),
                reason="micro_no_market_data",
                action="reject",
            )
            continue

        entry = float(getattr(signal, "entry_price", 0.0) or 0.0)
        client = market_service.get_exchange_client(exchange)
        tick_size = _tick_size_from_market(client, symbol, entry)
        spread_pct = float(getattr(signal, "spread_pct", 0.0) or 0.0)
        depth_usdt, imbalance = await _orderbook_metrics(market_service, exchange, symbol)

        edge = compute_micro_edge(
            symbol=symbol,
            direction=str(signal.direction),
            entry_price=entry,
            tick_size=tick_size,
            atr=float(getattr(signal, "atr", 0.0) or 0.0),
            spread_pct=spread_pct,
            depth_usdt=depth_usdt,
            imbalance=imbalance,
            momentum_pct=_momentum_pct(market_data),
            taker_fee_rate=float(settings.taker_fee_rate),
            slippage_buffer_pct=float(settings.slippage_buffer_pct),
            min_edge_ratio=float(settings.micro_min_edge_ratio),
            min_imbalance=float(settings.micro_min_imbalance),
            max_spread_pct=float(settings.max_spread_pct),
            min_depth_usdt=float(settings.min_orderbook_depth_usd),
        )

        if not edge.approved:
            signal.confirmed = False
            record_candidate(
                symbol=symbol,
                exchange=exchange,
                stage="evaluate",
                direction=str(signal.direction),
                reason=f"micro_edge_reject: {edge.reason}",
                action="reject",
            )
            continue

        levels = compute_micro_levels(
            edge,
            sl_atr_mult=float(settings.micro_sl_atr_mult),
            tp_atr_mult=float(settings.micro_tp_atr_mult),
            min_risk_reward=float(settings.micro_min_rr),
            min_ticks=float(settings.micro_min_ticks),
        )
        signal.stop_loss = levels.stop_loss
        signal.take_profit = levels.take_profit
        signal.take_profit_1 = levels.take_profit
        signal.take_profit_2 = 0.0
        signal.take_profit_3 = 0.0
        signal.breakeven_price = signal.entry_price
        signal.risk_reward = levels.risk_reward
        record_candidate(
            symbol=symbol,
            exchange=exchange,
            stage="evaluate",
            direction=str(signal.direction),
            reason=(
                f"micro_edge_pass: edge={edge.edge_ratio:.3f} "
                f"rr={levels.risk_reward:.2f} depth={depth_usdt:.0f}"
            ),
            action="approve",
        )

    return update_bulk_state(state, breakout_signals=signals)
