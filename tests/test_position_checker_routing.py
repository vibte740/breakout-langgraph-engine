"""position_checker conditional routing: refill below 5, monitor at/above 5."""

from __future__ import annotations

import pytest

from graph.workflow import _route_after_position_checker
from models.state import create_initial_state



@pytest.mark.parametrize("open_positions", [0, 1, 2, 3, 4])
def test_below_min_open_routes_to_entry_scan(open_positions):
    state = create_initial_state(symbols=["BTC/USDT:USDT"])
    state["position_checker_open_count"] = open_positions
    assert _route_after_position_checker(state) == "scan_and_enter"


@pytest.mark.parametrize("open_positions", [5, 6, 10])
def test_at_or_above_min_open_routes_to_monitoring(open_positions):
    state = create_initial_state(symbols=["BTC/USDT:USDT"])
    state["position_checker_open_count"] = open_positions
    assert _route_after_position_checker(state) == "manage_positions"


def test_router_falls_back_to_active_positions_when_checker_state_missing():
    state = create_initial_state(symbols=["BTC/USDT:USDT"])
    state.pop("position_checker_open_count", None)
    state["active_positions"] = 4
    assert _route_after_position_checker(state) == "scan_and_enter"
    state["active_positions"] = 5
    assert _route_after_position_checker(state) == "manage_positions"
