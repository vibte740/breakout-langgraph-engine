"""Compatibility import for the Tier-3 A2A escalator.

The implementation lives in :mod:`services.a2a_escalator` to match the
engine's service layout; this module keeps the documented
``core.a2a_escalator`` path stable for operators and external agents.
"""
from services.a2a_escalator import (  # noqa: F401
    A2A_LOG_TAG,
    A2AEscalator,
    get_a2a_escalator,
    reset_a2a_escalator,
)

__all__ = [
    "A2A_LOG_TAG",
    "A2AEscalator",
    "get_a2a_escalator",
    "reset_a2a_escalator",
]
