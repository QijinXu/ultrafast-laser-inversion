"""Check frozen cavity training gradients with deterministic CPU finite differences."""
import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
import platform
from pathlib import Path
import sys
import time

import torch

DTYPE = torch.float64
SEED = 20261206
EPS = 1e-12
ROUNDS = 2
SAMPLES = 4096
NAMES = ("edf_length_m", "smf_length_m", "pump_mW")
BASE = {"long": (14.87, 11.18, 63.0), "short": (0.413, 4.783, 98.1)}
TARGET = {"long": (15.19, 11.44, 67.5), "short": (0.437, 4.848, 102.4)}
OC = {"long": 0.20, "short": 0.10}
STEPS = {"length": (1e-3, 1e-4, 1e-5, 1e-6), "pump": (1e-1, 1e-2, 1e-3, 1e-4)}
HASHES = {
    "long": {
        "laser_inv/simulator/laser_s_torch.py": "adc3cb3e25cb9d9ab4c99d49ed85d9577f5be43dcc6ba6890d943394ae97539c",
        "laser_inv/simulator/dispersion_laser.py": "e95b589722766e9af2a1082ef831e671005bc9ed9aca66373755a1fb2f8a4320",
        "laser_inv/training/dispersion_physics.py": "4378276b5b9f4d751d3df4ff602a27232749cf0ad6cb9bb2cf5e5106c1c7cb7d",
    },
    "short": {
        "laser_inv/simulator/cnt_laser_torch.py": "3b6e78230f28edc7f1d2c32891e8da734595794a7512d4a91e7aa70be43f8bf0",
        "scripts/train_second_dataset_physics.py": "dc98f43d67268ef66594f1940b178db592c192b3b6b8073e6edb0177c5078e0a",
    },
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor(values):
    return torch.tensor(values, dtype=DTYPE)


def branches(parameters, dz):
    return tuple(max(1, math.ceil(float(v) / dz)) for v in parameters[:2].detach())


def bump(parameters, j, h):
    out = parameters.detach().clone()
    out[j] += h
    return out


def initial_pulse(window, width, energy, polarizations):
    t = (torch.arange(SAMPLES, dtype=DTYPE) - SAMPLES / 2) * window / SAMPLES
    envelope = (t / width).cosh().reciprocal()
    field = torch.exp(0.18j * (t / width).square()) * envelope
    if polarizations == 2:
        field = torch.stack((field, (0.40 + 0.22j) * field))
    return field * (energy / (field.abs().square().sum() * window / SAMPLES)).sqrt()


def build_loss(case, ase_enabled, field, rng_state):
    from laser_inv.physics.measurement_operators import gaussian_intensity_autocorrelation, osa_observation
    from laser_inv.physics.observables import laser_observable_losses

    if case == "long":
        from laser_inv.simulator.dispersion_laser import differentiable_dispersion_physics
        from laser_inv.simulator.laser_s_torch import LaserSConfig, simulate_laser_s
        from laser_inv.training.dispersion_physics import fixed_tail_physics_terms
        config = LaserSConfig(samples=SAMPLES, time_window_ps=256, dz_m=.25,
            round_trips=ROUNDS, average_round_trips=ROUNDS, seed=SEED,
            ase_enabled=ase_enabled, recenter=True, checkpoint_round_trips=1)
        with torch.no_grad():
            target_parameters = tensor(TARGET[case])
            physics = differentiable_dispersion_physics(target_parameters, output_fraction=OC[case])
            target = simulate_laser_s(target_parameters[:2], config, physics,
                                      initial_field=field, initial_rng_state=rng_state)
            time, acf = gaussian_intensity_autocorrelation(target["time_ps"], target["time_power_W"])
            wavelength, osa, _ = osa_observation(target["wavelength_nm"], target["spectrum_W_per_nm"])
            batch = {
                "time": (time[None]*1e-12, acf[None], torch.ones_like(time[None], dtype=torch.bool)),
                "spectrum": (wavelength[None]*1e-9, osa[None], torch.ones_like(wavelength[None], dtype=torch.bool)),
                "physics": {key: target[key][None] for key in (
                    "time_ps", "time_power_W", "wavelength_nm", "spectrum_W_per_nm")},
            }

        def objective(parameters):
            terms, curves = fixed_tail_physics_terms(parameters, OC[case], batch, 0, config,
                                                       initial_field=field, initial_rng_state=rng_state)
            return terms["curve"] + 4 * terms["i0"] + terms["width"], curves
    else:
        from laser_inv.simulator.cnt_laser_torch import CNTLaserConfig, CNTLaserPhysics
        from scripts.evaluate_second_dataset_candidates import _candidate_item
        from scripts.train_second_dataset_physics import steady_tail
        config = replace(CNTLaserConfig(), seed=SEED, ase_enabled=ase_enabled)
        physics = CNTLaserPhysics()

        def propagate(parameters):
            return steady_tail(parameters, field, config, physics, OC[case], ROUNDS)

        with torch.no_grad():
            target = propagate(tensor(TARGET[case]))
            item = _candidate_item(target, physics.reference_wavelength_nm)
        center = physics.reference_wavelength_nm * 1e-9

        def objective(parameters):
            curves = propagate(parameters)
            measured = _candidate_item(curves, physics.reference_wavelength_nm)
            time, acf, time_mask = item["time"]
            wavelength, osa, osa_mask = item["spectrum"]
            assert torch.equal(time, measured["time"][0]) and torch.equal(wavelength, measured["spectrum"][0])
            measurement = laser_observable_losses(
                time, measured["time"][1], acf, wavelength, measured["spectrum"][1], osa,
                time_mask=time_mask, spectrum_mask=osa_mask, spectrum_center=center)
            absolute = laser_observable_losses(
                curves["time_ps"] * 1e-12, curves["time_power_W"], target["time_power_W"],
                curves["wavelength_nm"] * 1e-9, curves["spectrum_W_per_nm"], target["spectrum_W_per_nm"],
                spectrum_center=center)
            return (measurement["time_curve"] + measurement["spectrum_curve"] + measurement["width"]
                    + 4 * (absolute["i0_time"] + absolute["i0_spectrum"])), curves
    return objective, config


def fixed_probe(rows, objective, case, dz, base, j, hs, label, ase):
    center = base.detach().clone().requires_grad_()
    loss, _ = objective(center)
    g_ad = float(torch.autograd.grad(loss, center)[0][j])
    for h in hs:
        left, right = bump(center, j, -h), bump(center, j, h)
        n = branches(center, dz)
        assert n == branches(left, dz) == branches(right, dz), (base, j, h, n)
        with torch.no_grad():
            loss_minus = float(objective(left)[0])
            loss_plus = float(objective(right)[0])
        g_fd = (loss_plus - loss_minus) / (2 * h)
        rel = abs(g_ad - g_fd) / max(abs(g_ad), abs(g_fd), EPS)
        assert all(math.isfinite(v) for v in (g_ad, g_fd, rel, loss_minus, loss_plus))
        row = dict(cavity=case, test=label, ase_enabled=ase, parameter=NAMES[j], h=h,
            edf_length_m=float(center[0]), smf_length_m=float(center[1]), pump_mW=float(center[2]),
            N_minus=str(n), N_center=str(n), N_plus=str(n), loss_minus=loss_minus,
            loss_center=float(loss.detach()), loss_plus=loss_plus, g_ad=g_ad, g_fd=g_fd,
            relative_error=rel)
        rows.append(row)
        print(json.dumps(row), flush=True)


def boundary_probe(rows, objective, dz, base, j, ase):
    center = base.detach().clone().requires_grad_()
    loss, _ = objective(center)
    g_ad = float(torch.autograd.grad(loss, center)[0][j])
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        left, right = bump(center, j, -h), bump(center, j, h)
        minus, at, plus = branches(left, dz), branches(center, dz), branches(right, dz)
        assert plus[j] - minus[j] == 1
        with torch.no_grad():
            loss_minus, cur_minus = objective(left)
            loss_plus, cur_plus = objective(right)
        delta = float(loss_plus - loss_minus)
        g_fd = delta / (2 * h)
        row = dict(cavity="short", test="cross_step_boundary", ase_enabled=ase, parameter=NAMES[j], h=h,
            edf_length_m=float(center[0]), smf_length_m=float(center[1]), pump_mW=float(center[2]),
            N_minus=str(minus), N_center=str(at), N_plus=str(plus), loss_minus=float(loss_minus),
            loss_center=float(loss.detach()), loss_plus=float(loss_plus), g_ad=g_ad,
            g_fd=g_fd, relative_error=abs(g_ad - g_fd) / max(abs(g_ad), abs(g_fd), EPS),
            loss_jump=delta)
        for key, label in (("time_power_W", "time_power_relative_l2"),
                           ("acf_average", "acf_relative_l2"), ("spectrum_W_per_nm", "spectral_relative_l2")):
            row[label] = float((cur_plus[key] - cur_minus[key]).norm() / cur_minus[key].norm())
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
        rows.append(row)
        print(json.dumps(row), flush=True)


def run(case, root, outfile):
    start = time.perf_counter()
    torch.set_num_threads(1)
    hashes = {name: sha((root / name).read_bytes()) for name in HASHES[case]}
    assert hashes == HASHES[case], hashes
    sys.path.insert(0, str(root))
    windows = {"long": (256, 11.0, 60.0, 1), "short": (32, 0.29, 10.0, 2)}
    field = initial_pulse(*windows[case])
    rng_state = torch.Generator(device="cpu").manual_seed(SEED).get_state()
    objective, config = build_loss(case, True, field, rng_state)
    cpu_info = Path("/proc/cpuinfo")
    cpu = next((line.split(":", 1)[1].strip() for line in cpu_info.read_text().splitlines()
                if line.startswith("model name")), platform.machine()) if cpu_info.exists() else platform.processor()
    settings = dict(cavity=case, command=sys.argv, git_source_root=str(root),
        solver_sha256=hashes, source_archives={
            "first_task_code_snapshot.zip": "2ce710afaae4fda6f416e41b2ab880d8682a4aeff0b98fe282c0a3f372de450b",
            "second_task_code_snapshot.zip": "f7711f40f2c942dac4b16f95333aef6c03e0222cfa95e7fff0f633f79f55ca6f"},
        script_sha256=sha(Path(__file__).read_bytes()), cpu=cpu, device="CPU", os=platform.platform(),
        python=platform.python_version(), torch=str(torch.__version__), torch_threads=torch.get_num_threads(),
        dtype="float64/complex128", seed=SEED, round_trips=ROUNDS, nominal_config=asdict(config),
        case_parameters=BASE[case], target_parameters=TARGET[case], oc_fraction=OC[case],
        field_window_ps_width_ps_energy_pJ_polarizations=windows[case],
        field_sha256=sha(field.numpy().tobytes()), seed_state_sha256=sha(rng_state.numpy().tobytes()),
        loss="production L_curve + 4 L_I0 + L_width on synthetic simulated reference from same fixed field",
        eps_relative_error=EPS, perturbation_steps=STEPS)
    print(json.dumps(settings, ensure_ascii=False), flush=True)
    rows = []
    for j in range(3):
        fixed_probe(rows, objective, case, config.dz_m, tensor(BASE[case]), j,
                    STEPS["pump" if j == 2 else "length"], "interior_fixed_N", True)
    if case == "short":
        no_ase_loss, _ = build_loss(case, False, field, rng_state)
        for j, multiple in enumerate((17, 192)):
            boundary = tensor(BASE[case])
            boundary[j] = multiple * config.dz_m
            boundary_probe(rows, no_ase_loss, config.dz_m, boundary, j, False)
            boundary_probe(rows, objective, config.dz_m, boundary, j, True)
            for side, offset in (("left", -2e-4), ("right", 2e-4)):
                point = bump(boundary, j, offset)
                fixed_probe(rows, objective, case, config.dz_m, point, j,
                    (1e-4, 1e-5, 1e-6), f"near_boundary_{side}_fixed_N", True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with outfile.open("w", encoding="utf-8", newline="") as stream:
        csv_writer = csv.DictWriter(stream, keys)
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    settings.update(output_sha256=sha(outfile.read_bytes()), output_rows=len(rows),
                    wall_seconds=time.perf_counter() - start)
    outfile.with_suffix(".json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"state":"finished", "rows": len(rows), "seconds":settings["wall_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cavity", choices=("long", "short"))
    parser.add_argument("source_root", type=Path)
    parser.add_argument("outfile", type=Path)
    args = parser.parse_args()
    run(args.cavity, args.source_root.resolve(), args.outfile)

