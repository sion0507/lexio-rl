"""Public policy API: Smart is the approved, frozen SmartD-v1 policy."""

from ._legacy_agents import (
    Agent as Agent,
    GreedyAgent as GreedyAgent,
    RandomAgent as RandomAgent,
    SmartAgent as _D44SmartAgent,
)
from .smart_candidates import ExperimentalSmartAgent


class LegacySmartAgent(_D44SmartAgent):
    """Original D-44 policy; retain its configurable thresholds for reproduction."""

    name = "SmartLegacy-D44"


class SmartAgent(ExperimentalSmartAgent):
    """Production SmartD-v1. Fixed configuration; no redesign or retuning."""

    def __init__(self) -> None:
        super().__init__("D")

    @property
    def name(self) -> str:
        return "Smart"


__all__ = ["Agent", "RandomAgent", "GreedyAgent", "SmartAgent", "LegacySmartAgent"]
