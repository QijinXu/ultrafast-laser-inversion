"""Pure data contracts for the 1017 CNT short-cavity dataset."""
import hashlib
import json
from collections.abc import Mapping

import numpy as np


PROTOCOL = "second-dataset-cnt-v1"
PARAMETER_KEYS = ("edf_length_m", "smf_length_m", "pump_mW", "output_fraction")


def classify_candidate(diagnostics):
    required = ("pump_budget_ok", "time_edge_fraction", "spectral_edge_fraction",
                "converged", "pulse_peaks", "net_beta2_ps2", "preview")
    if not isinstance(diagnostics, Mapping) or any(key not in diagnostics for key in required):
        raise ValueError("incomplete candidate diagnostics")
    numeric = np.asarray([diagnostics["time_edge_fraction"],
                          diagnostics["spectral_edge_fraction"],
                          diagnostics["net_beta2_ps2"]], dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("candidate diagnostics must be finite")
    reasons = []
    if not bool(diagnostics["pump_budget_ok"]):
        reasons.append("pump_budget")
    if numeric[0] >= .01:
        reasons.append("time_edge")
    if numeric[1] >= .001:
        reasons.append("spectral_edge")
    if not bool(diagnostics["converged"]):
        reasons.append("not_converged")
    if diagnostics["pulse_peaks"] != 1:
        reasons.append("not_single_pulse")
    if numeric[2] >= 0:
        reasons.append("net_dispersion_non_anomalous")
    if bool(diagnostics["preview"]):
        reasons.append("preview")
    return {"label": int(not reasons), "failure_reasons": reasons}


def _arrays(values, bounds):
    values = np.asarray(values, dtype=np.float64)
    bounds = np.asarray(bounds, dtype=np.float64)
    if (values.ndim != 1 or bounds.shape != (values.size, 2)
            or not np.isfinite(values).all() or not np.isfinite(bounds).all()
            or np.any(bounds[:, 1] <= bounds[:, 0])):
        raise ValueError("invalid continuous values or frozen bounds")
    return values, bounds


def normalize_continuous(values, bounds):
    values, bounds = _arrays(values, bounds)
    if np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1]):
        raise ValueError("continuous values are outside frozen bounds")
    return 2 * (values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1


def denormalize_continuous(values, bounds):
    values, bounds = _arrays(values, bounds)
    if np.any(values < -1) or np.any(values > 1):
        raise ValueError("normalized values are outside [-1, 1]")
    return bounds[:, 0] + (values + 1) * (bounds[:, 1] - bounds[:, 0]) / 2


def configuration_identity(parameters):
    if not isinstance(parameters, Mapping) or set(parameters) != set(PARAMETER_KEYS):
        raise ValueError("configuration must contain the four frozen parameters")
    values = {key: float(parameters[key]) for key in PARAMETER_KEYS}
    if (not np.isfinite(list(values.values())).all()
            or min(values["edf_length_m"], values["smf_length_m"],
                   values["pump_mW"]) <= 0
            or not 0 < values["output_fraction"] < 1):
        raise ValueError("configuration parameters are invalid")
    payload = {"protocol": PROTOCOL,
               **{key: value.hex() for key, value in values.items()}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def split_for_configuration(configuration_id):
    if (not isinstance(configuration_id, str) or len(configuration_id) != 64
            or any(character not in "0123456789abcdef" for character in configuration_id)):
        raise ValueError("configuration_id must be a lowercase SHA-256")
    value = int(hashlib.sha256(
        f"second-dataset-split-v1:{configuration_id}".encode()).hexdigest()[:8], 16)
    fraction = value / 2**32
    return "train" if fraction < .7 else "validation" if fraction < .85 else "test"
