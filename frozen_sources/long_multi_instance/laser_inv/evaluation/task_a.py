"""Raw dual-domain and distinct-mode metrics for Task A candidates."""

import numpy as np


def relative_l2(reference, candidate):
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.shape != candidate.shape or not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("curves must have equal shapes and finite values")
    denominator = np.linalg.norm(reference)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("reference curve must have positive finite L2 norm")
    return float(np.linalg.norm(candidate - reference) / denominator)


def _component_count(lengths, separation):
    parents = list(range(len(lengths)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left in range(len(lengths)):
        for right in range(left):
            if np.linalg.norm(lengths[left] - lengths[right]) < separation:
                parents[root(left)] = root(right)
    return len({root(index) for index in range(len(lengths))})


def summarize_candidates(lengths_m, time_errors, spectrum_errors, *, valid_relative_l2,
                         mode_separation_m, top_k=5):
    lengths = np.asarray(lengths_m, dtype=float)
    time_errors = np.asarray(time_errors, dtype=float)
    spectrum_errors = np.asarray(spectrum_errors, dtype=float)
    if (lengths.ndim != 2 or lengths.shape[1] != 4 or len(lengths) == 0
            or time_errors.shape != (len(lengths),) or spectrum_errors.shape != (len(lengths),)
            or not np.isfinite(lengths).all() or not np.isfinite(time_errors).all()
            or not np.isfinite(spectrum_errors).all() or np.any(lengths <= 0)
            or np.any(time_errors < 0) or np.any(spectrum_errors < 0)
            or not np.allclose(lengths.sum(1), 4, rtol=0, atol=1e-6)):
        raise ValueError("candidate lengths and errors are invalid")
    if valid_relative_l2 <= 0 or mode_separation_m <= 0 or top_k < 1:
        raise ValueError("thresholds and top_k must be positive")
    dual = np.maximum(time_errors, spectrum_errors)
    valid = (time_errors <= valid_relative_l2) & (spectrum_errors <= valid_relative_l2)
    return {
        "candidate_count": len(lengths),
        "best_of_n_dual_error": float(dual.min()),
        "median_dual_error": float(np.median(dual)),
        "top_k_mean_dual_error": float(np.sort(dual)[:min(top_k, len(dual))].mean()),
        "valid_candidate_count": int(valid.sum()),
        "distinct_valid_mode_count": _component_count(lengths[valid], mode_separation_m),
        "valid_relative_l2": float(valid_relative_l2),
        "mode_separation_m": float(mode_separation_m),
        "threshold_status": "provisional_pilot_not_for_paper_claims",
    }
