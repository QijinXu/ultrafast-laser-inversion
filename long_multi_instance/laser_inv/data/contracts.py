"""Immutable metre-unit contracts for the four-segment inversion tasks."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


SEGMENT_ORDER = ("EDF", "DCF", "PMF", "SMF")
SMF_DELTAS_M = (0.00, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24)

TASK_A_TOTAL_M = 4.0
SUM_ABS_TOL_M = 1e-8
MAX_SMF_DELTA_M = 0.24


def _real_array(values: Any, *, name: str) -> NDArray[np.float64]:
    """Copy a real numeric input into the contract's canonical dtype."""
    try:
        source = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must have a regular numeric shape") from exc
    if source.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric values")
    return np.array(source, dtype=np.float64, copy=True, order="C")


def _immutable(array: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an array whose immutable bytes backing forbids write re-enabling."""
    return np.frombuffer(array.tobytes(order="C"), dtype=np.float64).reshape(array.shape)


def validate_task_a(lengths_m: Any) -> NDArray[np.float64]:
    """Validate one or a batch of positive four-part, four-metre cavities.

    The returned float64 array is an independent, read-only copy. Values are
    never renormalized or rescaled.
    """
    lengths = _real_array(lengths_m, name="lengths_m")
    is_single = lengths.ndim == 1 and lengths.shape == (4,)
    is_batch = lengths.ndim == 2 and lengths.shape[0] > 0 and lengths.shape[1] == 4
    if not (is_single or is_batch):
        raise ValueError("lengths_m must have shape (4,) or (batch, 4)")
    if not np.all(np.isfinite(lengths)):
        raise ValueError("lengths_m must contain only finite metre values")
    if not np.all(lengths > 0.0):
        raise ValueError("lengths_m must contain strictly positive metre values")

    with np.errstate(over="ignore"):
        totals = lengths.sum(axis=-1)
    if not np.all(
        np.isclose(totals, TASK_A_TOTAL_M, rtol=0.0, atol=SUM_ABS_TOL_M)
    ):
        raise ValueError(
            "Task A lengths must total 4.00 m within absolute tolerance 1e-8"
        )

    return _immutable(lengths)


def validate_smf_sweep(
    base_lengths_m: Any,
    deltas_m: Any = SMF_DELTAS_M,
    *,
    canonical: bool = True,
) -> NDArray[np.float64]:
    """Build an immutable SMF-only intervention sweep around a Task A cavity.

    ``canonical=True`` freezes the preregistered seven-point protocol. Set it
    to false only for separately manifested interpolation protocols.
    """
    baseline = validate_task_a(base_lengths_m)
    if baseline.ndim != 1:
        raise ValueError("base_lengths_m must have shape (4,), not a batch")

    deltas = _real_array(deltas_m, name="deltas_m")
    if deltas.ndim != 1 or deltas.size == 0:
        raise ValueError("deltas_m must have shape (points,) with at least one point")
    if not np.all(np.isfinite(deltas)):
        raise ValueError("deltas_m must contain only finite metre values")
    if np.any(deltas < 0.0) or np.any(deltas > MAX_SMF_DELTA_M):
        raise ValueError("deltas_m must lie within [0.00, 0.24] m")
    if deltas.size > 1 and np.any(np.diff(deltas) <= 0.0):
        raise ValueError("deltas_m must be strictly increasing with no duplicates")

    canonical_deltas = np.asarray(SMF_DELTAS_M, dtype=np.float64)
    if canonical and not np.array_equal(deltas, canonical_deltas):
        raise ValueError(
            "canonical mode requires deltas (0.00, 0.04, ..., 0.24) m"
        )

    sweep = np.repeat(baseline[np.newaxis, :], deltas.size, axis=0)
    sweep[:, 3] = baseline[3] + deltas
    expected_totals = TASK_A_TOTAL_M + deltas
    if not np.all(
        np.isclose(
            sweep.sum(axis=1),
            expected_totals,
            rtol=0.0,
            atol=SUM_ABS_TOL_M,
        )
    ):
        raise ValueError("SMF sweep totals must equal 4.00 m plus each delta")

    return _immutable(sweep)
