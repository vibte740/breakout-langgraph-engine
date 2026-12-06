"""Micro Scalping workflow nodes (1m primary, 5m confirmation).

The audited legacy nodes remain the execution/risk implementation. This
adapter applies MICRO_SCALP-specific timeframes and limits for the duration
of each node call, then restores the shared settings object.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any

from langgraph.types import Command

from config.settings import get_settings
from graph import nodes as legacy_nodes
from models.state import CoinMonitorState

_MICRO_SCALP_OVERRIDE_LOCK = asyncio.Lock()


@contextmanager
def _micro_scalp_settings():
    settings = get_settings()
    overrides = {
        "primary_timeframe": settings.micro_scalp_timeframe,
        "confirmation_timeframe": settings.micro_swing_timeframe,
        "structure_timeframe": settings.micro_swing_timeframe,
        "regime_timeframe": settings.regime_timeframe,
        "entry_window_seconds": float(settings.micro_scalp_max_age_seconds),
        "impulse_window_seconds": float(settings.micro_scalp_max_age_seconds),
        "short_impulse_window_seconds": float(settings.micro_scalp_max_age_seconds),
        "max_entry_chase_atr_mult": float(settings.micro_scalp_chase_atr_mult),
        "short_max_entry_chase_atr_mult": float(settings.micro_scalp_chase_atr_mult),
        "max_concurrent_positions": int(settings.micro_scalp_max_concurrent),
    }
    previous = {key: getattr(settings, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(settings, key, value)
        yield settings
    finally:
        for key, value in previous.items():
            setattr(settings, key, value)


async def fetch_market_data_node_micro(state: CoinMonitorState) -> Command:
    async with _MICRO_SCALP_OVERRIDE_LOCK:
        with _micro_scalp_settings():
            return await legacy_nodes.fetch_market_data_node(state)


async def evaluate_breakout_node_micro(state: CoinMonitorState) -> Command:
    async with _MICRO_SCALP_OVERRIDE_LOCK:
        with _micro_scalp_settings():
            return await legacy_nodes.evaluate_breakout_node(state)


async def ai_gatekeeper_node_micro(state: CoinMonitorState) -> Command:
    async with _MICRO_SCALP_OVERRIDE_LOCK:
        with _micro_scalp_settings():
            return await legacy_nodes.ai_gatekeeper_node(state)


async def execute_trade_node_micro(state: CoinMonitorState) -> Command:
    async with _MICRO_SCALP_OVERRIDE_LOCK:
        with _micro_scalp_settings():
            return await legacy_nodes.execute_trade_node(state)
