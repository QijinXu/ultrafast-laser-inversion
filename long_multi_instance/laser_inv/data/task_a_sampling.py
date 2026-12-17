"""Deterministic Task A proposals derived only from legacy compositions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .contracts import TASK_A_TOTAL_M, validate_task_a


def load_task_a_proposals(groups_path: str | Path) -> list[np.ndarray]:
    """Read only ``single_label`` compositions and scale them to four metres."""
    groups = json.loads(Path(groups_path).read_text(encoding="utf-8"))
    if not isinstance(groups, list):
        raise ValueError("groups_tol005.json must contain a list of groups")

    unique: dict[tuple[float, float, float, float], np.ndarray] = {}
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ValueError(f"group {index} must be an object")
        try:
            composition = np.asarray(group["single_label"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"group {index} must contain one numeric single_label") from exc
        if composition.shape != (4,) or not np.all(np.isfinite(composition)) or not np.all(composition > 0):
            raise ValueError(f"group {index} single_label must be four finite positive values")
        if not np.isclose(composition.sum(), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError(f"group {index} single_label must sum to 1 without normalization")
        lengths = validate_task_a(composition * TASK_A_TOTAL_M)
        unique[tuple(float(value) for value in lengths)] = lengths
    return [unique[key] for key in sorted(unique)]


def select_proposals(
    proposals: Sequence[np.ndarray],
    *,
    smoke: bool = False,
    chunk_size: int | None = None,
    chunk_index: int = 0,
    limit: int | None = None,
) -> list[np.ndarray]:
    """Select an evenly spaced smoke subset or one deterministic formal chunk."""
    rows = list(proposals)
    if smoke:
        if rows:
            rows = [rows[index] for index in np.linspace(0, len(rows) - 1, min(16, len(rows)), dtype=int)]
    else:
        if chunk_size is None or chunk_size < 1 or chunk_index < 0:
            raise ValueError("chunk_size must be positive and chunk_index must be nonnegative")
        start = chunk_index * chunk_size
        rows = rows[start:start + chunk_size]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    return rows
