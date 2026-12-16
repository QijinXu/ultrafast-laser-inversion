"""Replay three ledger-selected physical candidates into one trace JSON."""

import json
import sys
from pathlib import Path

import torch

from laser_inv.data.dispersion_design import OUTPUT_FRACTIONS
from laser_inv.data.dispersion_inverse import DispersionInverseDataset
from laser_inv.physics.measurement_operators import (
    gaussian_intensity_autocorrelation,
    osa_observation,
)
from laser_inv.simulator.dispersion_laser import simulate_dispersion_laser


dataset_root, ledger_path, output_path = map(Path, sys.argv[1:4])
ledger = json.loads(ledger_path.read_text())
observation = DispersionInverseDataset(dataset_root, "test", include_physics=True)[
    ledger["observation_index"]
]
assert observation["run_id"] == ledger["run_id"]


def arr(value):
    return value.detach().cpu().numpy().astype(float).tolist()


output = {
    "model": "M1",
    "run_id": ledger["run_id"],
    "observation_index": ledger["observation_index"],
    "target": {
        "ac_axis_ps": arr(observation["time"][0] * 1e12),
        "ac": arr(observation["time"][1]),
        "osa_axis_nm": arr(observation["spectrum"][0] * 1e9),
        "osa": arr(observation["spectrum"][1]),
        "time_axis_ps": arr(observation["physics"]["time_ps"]),
        "time_power_W": arr(observation["physics"]["time_power_W"]),
        "wavelength_nm": arr(observation["physics"]["wavelength_nm"]),
        "spectrum_W_per_nm": arr(observation["physics"]["spectrum_W_per_nm"]),
    },
    "candidates": [],
}
for index in (2, 6, 0):
    candidate = ledger["candidates"][index]
    seed = 20261001
    seed_record = next(row for row in candidate["seeds"] if row["seed"] == seed)
    parameters = ledger["parameters"][index]
    oc_class = ledger["oc_class"][index]
    print(f"Replaying candidate {index}", file=sys.stderr, flush=True)
    result = simulate_dispersion_laser(
        torch.as_tensor(parameters, dtype=torch.float64, device="cuda:0"),
        output_fraction=OUTPUT_FRACTIONS[oc_class],
        seed=seed,
        device="cuda:0",
    )
    assert result.get("curves_available", True)
    ac_axis, ac = gaussian_intensity_autocorrelation(
        result["time_ps"], result["time_power_W"]
    )
    osa_axis, osa, _ = osa_observation(
        result["wavelength_nm"], result["spectrum_W_per_nm"]
    )
    output["candidates"].append({
        "index": index,
        "parameters": parameters,
        "oc_class": oc_class,
        "seed": seed,
        "seed_passed": seed_record["passed"],
        "valid": candidate["valid"],
        "successful_seeds": candidate["successful_seeds"],
        "seed_errors": seed_record["errors"],
        "ac_axis_ps": arr(ac_axis),
        "ac": arr(ac),
        "osa_axis_nm": arr(osa_axis),
        "osa": arr(osa),
        "time_axis_ps": arr(result["time_ps"]),
        "time_power_W": arr(result["time_power_W"]),
        "wavelength_nm": arr(result["wavelength_nm"]),
        "spectrum_W_per_nm": arr(result["spectrum_W_per_nm"]),
    })
output_path.write_text(json.dumps(output), encoding="utf-8")
print(f"Saved {output_path}", file=sys.stderr)
