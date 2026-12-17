"""Candidate-set metrics for the long-cavity inverse task."""

import numpy as np


def summarize_candidate_set(parameters, oc_class, *, target_parameters,
                            target_oc_class, valid, physical_score,
                            ranking_score, errors, parameter_ranges,
                            separation=0.025):
    parameters = np.asarray(parameters, dtype=float)
    oc_class = np.asarray(oc_class, dtype=int)
    valid = np.asarray(valid, dtype=bool)
    physical_score = np.asarray(physical_score, dtype=float)
    ranking_score = np.asarray(ranking_score, dtype=float)
    ranges = np.asarray(parameter_ranges, dtype=float)
    count = len(parameters)
    if (parameters.ndim != 2 or parameters.shape[1:] != (3,) or count < 1
            or any(len(value) != count for value in
                   (oc_class, valid, physical_score, ranking_score))
            or ranges.shape != (3,) or not np.isfinite(ranges).all()
            or (ranges <= 0).any() or set(errors) !=
            {"autocorrelation", "osa", "i0_time", "i0_spectrum",
             "width_time", "width_spectrum"}):
        raise ValueError("invalid candidate metrics input")
    normalized = np.abs(parameters - np.asarray(target_parameters)) / ranges
    class_match = oc_class == int(target_oc_class)

    retained = []
    for index in np.argsort(physical_score):
        if not valid[index]:
            continue
        if all(oc_class[index] != oc_class[other] or
               np.linalg.norm((parameters[index] - parameters[other]) / ranges) >= separation
               for other in retained):
            retained.append(int(index))

    error_arrays = {name: np.asarray(value, dtype=float) for name, value in errors.items()}
    if any(len(value) != count for value in error_arrays.values()):
        raise ValueError("candidate error counts differ")

    def result(index):
        return {"index": int(index), "valid": bool(valid[index]),
                "physical_score": float(physical_score[index]),
                "errors": {name: float(value[index]) for name, value in error_arrays.items()}}

    best = int(np.argmin(np.where(valid, physical_score, np.inf))) if valid.any() else None
    selected = int(np.argmin(ranking_score))
    return {
        "candidate_count": count,
        "supervised_configuration_coverage_5pct": bool(
            np.any(class_match & np.all(normalized <= .05, axis=1))),
        "supervised_configuration_coverage_10pct": bool(
            np.any(class_match & np.all(normalized <= .10, axis=1))),
        "physical_valid_candidate_count": int(valid.sum()),
        "physical_valid_candidate_rate": float(valid.mean()),
        "observation_success_at_least_1": bool(valid.sum() >= 1),
        "observation_success_at_least_3": bool(len(retained) >= 3),
        "separated_valid_configuration_count": len(retained),
        "best_of_n": result(best) if best is not None else None,
        "ranked_first": result(selected),
    }
