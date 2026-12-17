"""Paired spatial/round-trip checks; passing does not authorize formal data.

The configurable 1% relative-L2 default is an engineering gate, not a universal
physical constant. Compare raw curves on exactly equal axes: no normalization,
interpolation, or pulse alignment. Zero reference energy is uninformative and
fails instead of hiding it behind a denominator floor.
"""

from dataclasses import asdict, replace

import numpy as np

from .four_length import (
    RawObservation, SimulatorConfig, _discretize, _validate_lengths,
    simulate_four_lengths,
)


DEFAULT_CASES = (
    (1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.24),
    (0.5, 0.75, 1.25, 1.5), (0.5, 0.75, 1.25, 1.74),
)


def _observe(runner, lengths, config):
    observation = runner(lengths, config)
    if not isinstance(observation, RawObservation):
        raise TypeError("runner must return RawObservation")
    if observation.config_hash != config.fingerprint():
        raise ValueError("observation config hash does not match requested simulator")
    if not np.array_equal(observation.lengths_m, lengths):
        raise ValueError("observation lengths do not match requested case")
    return observation


def _compare(reference, candidate, tolerance, result):
    result["axes"] = {
        "criterion": "exact",
        **{name: bool(np.array_equal(getattr(reference, name), getattr(candidate, name)))
           for name in ("time_axis_s", "wavelength_axis_m")},
    }
    if not all(result["axes"][name] for name in ("time_axis_s", "wavelength_axis_m")):
        raise ValueError("physical axes differ; interpolation is not allowed")
    result["domains"] = {}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for name in ("time_intensity", "spectrum_power"):
            baseline, refined = getattr(reference, name), getattr(candidate, name)
            if not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(refined)):
                raise FloatingPointError("raw curves must be finite")
            denominator = float(np.linalg.norm(baseline))
            if denominator <= 0 or not np.isfinite(denominator):
                raise ValueError(f"{name} reference L2 denominator must be finite and positive")
            relative_l2 = float(np.linalg.norm(refined - baseline) / denominator)
            if not np.isfinite(relative_l2):
                raise FloatingPointError("relative L2 must be finite")
            result["domains"][name] = {
                "relative_l2": relative_l2, "denominator_l2": denominator,
                "epsilon": 0.0, "threshold": tolerance,
                "passed": relative_l2 <= tolerance,
            }
    result["relative_l2"] = {name: metric["relative_l2"] for name, metric in result["domains"].items()}
    result["passed"] = all(metric["passed"] for metric in result["domains"].values())


def check_convergence(config=SimulatorConfig(), *, relative_l2_tolerance=0.01,
                      cases=DEFAULT_CASES, runner=None):
    """Return a JSON-ready report keyed by baseline simulator/config fingerprint.

    Each case runs once at baseline, once at twice the spatial density, and once
    at twice the round trips. Runner injection supports micro fixtures. Exceptions
    become failed comparison records; invalid gate settings fail before any run.
    """
    if not isinstance(config, SimulatorConfig):
        raise TypeError("config must be SimulatorConfig")
    tolerance = float(relative_l2_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("relative L2 tolerance must be finite and nonnegative")
    lengths_cases = [_validate_lengths(case) for case in cases]
    if not lengths_cases:
        raise ValueError("case matrix must not be empty")
    for lengths in lengths_cases:
        if not np.any(np.isclose(lengths.sum(), (4.0, 4.24), rtol=0, atol=1e-8)):
            raise ValueError("convergence cases must total 4.00 or 4.24 metres")
    variants = {
        "spatial": replace(config, steps_per_metre=tuple(2 * x for x in config.steps_per_metre)),
        "round_trips": replace(config, round_trips=2 * config.round_trips),
    }
    runner = simulate_four_lengths if runner is None else runner
    simulator_hash = config.fingerprint()
    entry = {
        "scope": "spatial_and_round_trips_only", "passed": False,
        "formal_data_ready": False,
        "formal_data_ready_reason": "pilot_not_formally_frozen",
        "baseline_config": asdict(config), "relative_l2_tolerance": tolerance,
        "cases": [],
    }
    for lengths in lengths_cases:
        case = {"lengths_m": lengths.tolist(), "total_length_m": float(lengths.sum()), "comparisons": {}}
        try:
            reference = _observe(runner, lengths, config)
            reference_error = None
        except Exception as exc:
            reference_error = f"{type(exc).__name__}: {exc}"
        for name, settings in variants.items():
            result = {
                "passed": False, "reference_config_hash": simulator_hash,
                "candidate_config_hash": settings.fingerprint(),
                "candidate_config": asdict(settings),
            }
            case["comparisons"][name] = result
            try:
                if reference_error is not None:
                    raise ValueError(f"baseline failed: {reference_error}")
                original_grids = _discretize(lengths, config)
                candidate_grids = _discretize(lengths, settings)
                result["reference_dz_m"] = [2 * grid.half_step_m for grid in original_grids]
                result["candidate_dz_m"] = [2 * grid.half_step_m for grid in candidate_grids]
                if name == "spatial" and any(new.points <= old.points for old, new in zip(original_grids, candidate_grids)):
                    raise ValueError("spatial density did not refine every segment")
                candidate = _observe(runner, lengths, settings)
                _compare(reference, candidate, tolerance, result)
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
        entry["cases"].append(case)
    entry["passed"] = all(
        set(case["comparisons"]) == set(variants) and
        all(comparison["passed"] for comparison in case["comparisons"].values())
        for case in entry["cases"]
    )
    return {"schema_version": 1, "by_simulator_hash": {simulator_hash: entry}}
