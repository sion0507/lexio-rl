"""Torch RNG state shared by every stage-1 trainer checkpoint (MC Q, TD, PPO).

The snapshot keys (``torch_rng``, ``cuda_rng``, ``mps_rng``) are part of the
saved checkpoint format, so they stay exactly as the trainers wrote them before.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def torch_rng_snapshot(device: torch.device) -> dict[str, Any]:
    """CPU torch RNG plus the RNG of the accelerator this trainer runs on."""
    snapshot: dict[str, Any] = {"torch_rng": torch.get_rng_state()}
    if device.type == "cuda":
        snapshot["cuda_rng"] = torch.cuda.get_rng_state_all()
    if device.type == "mps" and hasattr(torch, "mps"):
        snapshot["mps_rng"] = torch.mps.get_rng_state()
    return snapshot


def restore_torch_rng(device: torch.device, snapshot: Mapping[str, Any]) -> None:
    """Restore what ``torch_rng_snapshot`` saved; accelerator states only on that device."""
    torch.set_rng_state(snapshot["torch_rng"])
    if device.type == "cuda" and "cuda_rng" in snapshot:
        torch.cuda.set_rng_state_all(snapshot["cuda_rng"])
    if device.type == "mps" and "mps_rng" in snapshot:
        torch.mps.set_rng_state(snapshot["mps_rng"])
