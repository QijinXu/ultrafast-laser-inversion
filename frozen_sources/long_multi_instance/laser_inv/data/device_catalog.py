"""Source-grounded device inventory with fail-closed simulator admission."""

import json
import math
from itertools import product
from pathlib import Path


_CATALOG = Path(__file__).parents[2] / "configs" / "devices" / "laser_s_v1.json"
_EVIDENCE = {"manufacturer", "literature", "calibrated", "assumed", "derived"}
_REQUIRED = {
    "edf": (
        "beta2_ps2_m", "beta3_ps3_m", "gamma_W_inv_m_inv", "attenuation_db_m",
        "group_index", "gain_db_m", "gain_saturation_energy_pJ", "gain_center_nm",
        "gain_wavelength_bounds_nm", "design_length_bounds_m",
    ),
    "smf": ("beta2_ps2_m", "beta3_ps3_m", "gamma_W_inv_m_inv", "attenuation_db_m", "group_index"),
    "cnt": ("depth", "nonsaturable_loss", "saturation_power_W"),
    "coupler": ("output_fraction", "excess_loss_db", "pigtail_accounting"),
}
_UNITS = {
    "beta2_ps2_m": "ps^2/m", "beta3_ps3_m": "ps^3/m",
    "gamma_W_inv_m_inv": "W^-1 m^-1", "attenuation_db_m": "dB/m",
    "group_index": "dimensionless", "gain_db_m": "dB/m",
    "gain_saturation_energy_pJ": "pJ", "gain_center_nm": "nm",
    "gain_wavelength_bounds_nm": "nm", "depth": "fraction",
    "nonsaturable_loss": "fraction", "saturation_power_W": "W",
    "output_fraction": "fraction", "excess_loss_db": "dB",
    "pigtail_accounting": "accounting",
    "design_length_bounds_m": "m",
}


def load_catalog(path=None):
    with open(Path(path) if path else _CATALOG, encoding="utf-8") as stream:
        return json.load(stream)


def _records(catalog, combo):
    records = {}
    for kind, collection in (("edf", "edf"), ("smf", "smf"), ("cnt", "cnt"), ("coupler", "couplers")):
        wanted = combo.get(f"{kind}_id")
        record = next((item for item in catalog.get(collection, ()) if item.get("id") == wanted), None)
        if record is None:
            raise ValueError(f"invalid {kind}_id: {wanted!r}")
        records[kind] = record
    return records


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _complete(kind, name, record):
    field = record.get(name)
    if not (
        isinstance(field, dict)
        and field.get("value") is not None
        and field.get("unit") == _UNITS[name]
        and field.get("evidence") in _EVIDENCE
        and bool(field.get("source"))
    ):
        return False
    value = field["value"]
    if name in {"beta2_ps2_m", "beta3_ps3_m"}:
        return _finite(value)
    if name in {"gamma_W_inv_m_inv", "group_index", "gain_saturation_energy_pJ"}:
        return _finite(value) and value > 0
    if name == "gain_center_nm":
        bounds = record.get('gain_wavelength_bounds_nm', {}).get('value')
        return (_finite(value) and isinstance(bounds, list) and len(bounds) == 2
                and all(_finite(x) for x in bounds) and 0 < bounds[0] < value < bounds[1])
    if name in {"attenuation_db_m", "gain_db_m", "excess_loss_db"}:
        return _finite(value) and value >= 0
    if name in {"gain_wavelength_bounds_nm", "design_length_bounds_m"}:
        return isinstance(value, list) and len(value) == 2 and all(_finite(x) and x > 0 for x in value) and value[0] < value[1]
    if name in {"depth", "nonsaturable_loss"}:
        other = record.get("nonsaturable_loss" if name == "depth" else "depth", {}).get("value")
        return _finite(value) and _finite(other) and value >= 0 and other >= 0 and value + other < 1
    if name == "saturation_power_W":
        basis = field.get("calibration_basis")
        return (
            _finite(value) and value > 0
            and field["evidence"] in {"calibrated", "derived"}
            and isinstance(basis, dict)
            and all(bool(basis.get(key)) for key in ("area", "intensity", "pulse", "geometry"))
        )
    if name == "output_fraction":
        return _finite(value) and 0 < value < 1
    if name == "pigtail_accounting":
        if not isinstance(value, dict):
            return False
        if value == {"mode": "included_in_smf"}:
            return True
        return value.get("mode") == "fixed_delay" and _finite(value.get("delay_ps")) and value["delay_ps"] >= 0
    return False


def missing_parameters(catalog, combo):
    records = _records(catalog, combo)
    return [
        f"{kind}.{field}"
        for kind, required in _REQUIRED.items()
        for field in required
        if not _complete(kind, field, records[kind])
    ]


def candidate_combinations(catalog, ready_only=False):
    groups = [[item for item in catalog[name] if item.get("core") is True] for name in ("edf", "smf", "cnt", "couplers")]
    combinations = [
        {
            "id": "__".join(item["id"] for item in records),
            "edf_id": records[0]["id"], "smf_id": records[1]["id"],
            "cnt_id": records[2]["id"], "coupler_id": records[3]["id"],
        }
        for records in product(*groups)
    ]
    return [combo for combo in combinations if not missing_parameters(catalog, combo)] if ready_only else combinations


def resolve_combo(catalog, combo):
    records = _records(catalog, combo)
    missing = missing_parameters(catalog, combo)
    if missing:
        raise ValueError("combination is not simulation-ready; missing: " + ", ".join(missing))
    return records


def pilot_inventory(catalog):
    candidates = candidate_combinations(catalog)
    admitted = candidate_combinations(catalog, ready_only=True)
    blockers = sorted({field for combo in candidates for field in missing_parameters(catalog, combo)})
    return {
        "candidate_combinations": len(candidates),
        "admitted_combinations": len(admitted),
        "points_per_combination": 8,
        "seeds_per_point": 2,
        "planned_jobs": len(admitted) * 16,
        "blockers": blockers,
    }
