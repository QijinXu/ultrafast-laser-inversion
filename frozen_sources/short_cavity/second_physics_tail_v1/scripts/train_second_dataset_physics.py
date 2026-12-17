"""Matched CNT single/compatible training with identity-checked steady tails."""

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data._utils.collate import default_collate

from laser_inv.data.raw_store import _file_sha256
from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset
from laser_inv.model.second_dataset_posterior import SecondDatasetPosterior
from laser_inv.physics.observables import laser_observable_losses
from laser_inv.simulator.cnt_laser_torch import simulate_cnt_laser
from scripts.evaluate_second_dataset_candidates import _candidate_item, _config, _physics
from scripts.train_dispersion_inverse import (
    _to_device, load_checkpoint, load_checkpoint_payload, save_progress)
from scripts.train_second_dataset_multisupervision import (
    batched_supervision_terms, load_supervision_dataset)


def verify_simulator_extension(source, training, expected_sha):
    if _file_sha256(source) != expected_sha:
        raise ValueError("frozen source simulator identity mismatch")
    original = source.read_text(encoding="utf-8")
    before = "amplitude = (samples / (dt * 1e-12) * step_psd.clamp_min(0)).sqrt()"
    after = ("amplitude = (samples / (dt * 1e-12)\n"
             "                             * step_psd.clamp_min(torch.finfo(dtype).tiny)).sqrt()")
    if original.count(before) != 1 or original.replace(before, after) != training.read_text(encoding="utf-8"):
        raise ValueError("training simulator has changes beyond the declared ASE gradient guard")


def verify_guard_forward(source, parameters, field, record, seed):
    spec = importlib.util.spec_from_file_location("frozen_cnt_physics_probe", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = replace(_config(record, seed), round_trips=1, min_round_trips=1,
                     average_round_trips=1, stable_checks=1)
    with torch.no_grad():
        values = {"output_fraction": float(record["output_fraction"]),
                  "config": config, "physics": _physics(record),
                  "mode": "fixed", "initial_field": field}
        original = module.simulate_cnt_laser(parameters, **values)
        guarded = simulate_cnt_laser(parameters, **values)
    for name in ("final_field", "time_power_W", "acf_average", "spectrum_W_per_nm"):
        torch.testing.assert_close(original[name], guarded[name], rtol=1e-10, atol=1e-12)
    print(json.dumps({"state": "ase_guard_forward_equal", "case_id": record["case_id"]}),
          flush=True)


def steady_tail(parameters, initial_field, config, physics, output_fraction, rounds):
    """Checkpoint each round; retain the mean of all tail observables."""
    field = initial_field.detach()
    curves = []
    for trip in range(rounds):
        trip_config = replace(config, round_trips=1, min_round_trips=1,
                              average_round_trips=1, stable_checks=1,
                              seed=config.seed + trip)

        def advance(values, state, frozen_config=trip_config):
            result = simulate_cnt_laser(
                values, output_fraction=output_fraction, config=frozen_config,
                physics=physics, mode="fixed", initial_field=state)
            return tuple(result[key] for key in (
                "final_field", "time_power_W", "acf_average", "spectrum_W_per_nm",
                "time_ps", "wavelength_nm"))

        field, power, acf, spectrum, axis, wavelength = checkpoint(
            advance, parameters, field, use_reentrant=False, preserve_rng_state=False)
        curves.append((power, acf, spectrum))
    return {"final_field": field, "time_ps": axis, "wavelength_nm": wavelength,
            **{name: torch.stack([row[index] for row in curves]).mean(0)
               for index, name in enumerate(
                   ("time_power_W", "acf_average", "spectrum_W_per_nm"))}}


def physical_terms(model, item, warm_field, reference, record, rounds, seed, device):
    batch = _to_device(default_collate([item]), device)
    _, clean = model.training_loss(batch)
    physics = _physics(record)
    result = steady_tail(clean[0].double(), warm_field.to(device),
                         _config(record, seed), physics,
                         float(record["output_fraction"]), rounds)
    measured = _candidate_item(result, physics.reference_wavelength_nm)
    time_x, time_y, time_mask = (value[0] for value in batch["time"])
    spectrum_x, spectrum_y, spectrum_mask = (value[0] for value in batch["spectrum"])
    if (not torch.allclose(time_x.double(), measured["time"][0], rtol=1e-5, atol=1e-12)
            or not torch.allclose(spectrum_x.double(), measured["spectrum"][0],
                                  rtol=1e-5, atol=1e-12)):
        raise ValueError("frozen measurement axes differ from CNT tail")
    losses = laser_observable_losses(
        time_x, measured["time"][1], time_y,
        spectrum_x, measured["spectrum"][1], spectrum_y,
        time_mask=time_mask, spectrum_mask=spectrum_mask,
        spectrum_center=physics.reference_wavelength_nm * 1e-9)
    absolute = laser_observable_losses(
        result["time_ps"] * 1e-12, result["time_power_W"], reference["time_power_W"],
        result["wavelength_nm"] * 1e-9, result["spectrum_W_per_nm"],
        reference["spectrum_W_per_nm"],
        spectrum_center=physics.reference_wavelength_nm * 1e-9)
    return {"curve": losses["time_curve"] + losses["spectrum_curve"],
            "i0": absolute["i0_time"] + absolute["i0_spectrum"],
            "width": losses["width"]}


def load_warm_cache(base, index, cache_dir, manifest_sha, simulator_sha, wait):
    record, _ = base.rows[index]
    path = cache_dir / f"{record['case_id']}.pt"
    while not path.is_file():
        if not wait:
            raise FileNotFoundError(f"steady cache pending: {path}")
        print(json.dumps({"state": "waiting_for_cache", "case_id": record["case_id"]}),
              flush=True)
        time.sleep(30)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"case_id": record["case_id"], "index": index,
                "record_payload_sha256": record["record_payload_sha256"],
                "curves_sha256": record["curves_sha256"],
                "manifest_sha256": manifest_sha, "simulator_sha256": simulator_sha}
    if saved["identity"] != expected:
        raise ValueError(f"steady cache identity mismatch: {path}")
    field = saved["final_field"]
    if field.dtype != torch.complex128 or not torch.isfinite(field).all():
        raise ValueError("invalid steady cache field")
    return field


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--frozen-simulator", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compatible-labels", type=Path)
    parser.add_argument("--strategy", choices=tuple("ABCD"))
    parser.add_argument("--physics-every", type=int, required=True)
    parser.add_argument("--tail-round-trips", type=int, required=True)
    parser.add_argument("--updates", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--snapshot-every", type=int, default=10000)
    parser.add_argument("--wait-for-cache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if (bool(args.compatible_labels) != bool(args.strategy)
            or min(args.physics_every, args.tail_round_trips, args.updates,
                   args.batch_size, args.snapshot_every) < 1
            or args.physics_every != args.tail_round_trips):
        parser.error("matched positive schedules and paired labels/strategy required")
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
    payload = load_checkpoint_payload(args.base_checkpoint)
    base_metadata = payload["metadata"]
    manifest_sha = _file_sha256(args.dataset_dir / "manifest.json")
    training_simulator = ROOT / "laser_inv/simulator/cnt_laser_torch.py"
    simulator_sha = _file_sha256(args.frozen_simulator)
    if (int(payload["step"]) != 200000 or base_metadata.get("model_type") != "edm"
            or base_metadata.get("seed") != args.seed
            or base_metadata.get("positive_only") is not True
            or base_metadata.get("manifest_sha256") != manifest_sha):
        raise ValueError("requires identity-matched positive-only M0 EDM step200000")
    if args.strategy:
        dataset, labels_sha = load_supervision_dataset(
            args.dataset_dir, args.compatible_labels, args.strategy, args.seed)
        base = dataset.base
    else:
        base = dataset = SecondDatasetInverseDataset(args.dataset_dir, "train")
        labels_sha = None
    verify_simulator_extension(args.frozen_simulator, training_simulator,
                               base.manifest["simulator_sha256"])
    indices = {record["case_id"]: index for index, (record, _) in enumerate(base.rows)}
    model = SecondDatasetPosterior(sigma_data=base_metadata["sigma_data"]).to(args.device)
    model.load_state_dict(payload["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.load_state_dict(payload["optimizer"])
    metadata = {**base_metadata,
                "base_checkpoint_sha256": _file_sha256(args.base_checkpoint),
                "base_checkpoint_step": 200000, "additional_updates": args.updates,
                "batch_size": args.batch_size,
                "supervision": "compatible" if args.strategy else "single",
                "compatible_strategy": args.strategy,
                "compatible_labels_sha256": labels_sha,
                "compatible_weighting": "exp(-max_six_error/0.05)" if args.strategy == "D" else None,
                "physics_mode": "identity_checked_steady_field_plus_checkpointed_cnt_tail",
                "physics_every": args.physics_every, "tail_round_trips": args.tail_round_trips,
                "physical_rounds_per_100_updates": 100,
                "physics_clean_estimate": "independent_denoise_first_batch_selected_target",
                "physics_noise": "explicit_seed_plus_round_offset",
                "frozen_simulator_sha256": simulator_sha,
                "training_simulator_sha256": _file_sha256(training_simulator),
                "ase_gradient_guard": "sqrt_psd_floor_at_dtype_tiny",
                "physics_weights": {"curve": 1., "i0": 4., "width": 1.},
                "trainer_sha256": _file_sha256(Path(__file__)), "smoke": args.smoke}
    output = args.output_dir / "edm.pt"
    setter = dataset.set_supervision_rng_state if args.strategy else None
    step = load_checkpoint(output, model, optimizer, metadata,
                           supervision_rng_setter=setter) if output.exists() else 200000
    if not 200000 <= step <= 200000 + args.updates:
        raise ValueError("checkpoint step outside matched training budget")
    rng = dataset.get_supervision_rng_state() if args.strategy else None
    save_progress(output, model, optimizer, metadata, step=step,
                  snapshot_every=args.snapshot_every, supervision_rng_state=rng)
    print(json.dumps({"state": "started", "step": step, "metadata": metadata}), flush=True)
    model.train()
    while step < 200000 + args.updates:
        local_step = step - 200000 + 1
        physical = args.smoke or local_step % args.physics_every == 0
        items = [dataset[index] for index in
                 torch.randint(len(dataset), (args.batch_size,)).tolist()]
        if args.smoke:
            items.sort(key=lambda row: not (args.cache_dir /
                       f"{row.get('target_case_id', row['case_id'])}.pt").is_file())
        item = items[0]
        if physical:
            target_id = item.get("target_case_id", item["case_id"])
            field = load_warm_cache(base, indices[target_id], args.cache_dir,
                                    manifest_sha, simulator_sha, args.wait_for_cache)
            _, raw_path = base.rows[indices[item["case_id"]]]
            with np.load(raw_path, allow_pickle=False) as arrays:
                reference = {name: torch.as_tensor(arrays[name], device=args.device)
                             for name in ("time_power_W", "spectrum_W_per_nm")}
            selected_record, _ = base.rows[indices[target_id]]
            if args.smoke:
                verify_guard_forward(args.frozen_simulator,
                    item["parameters"].to(args.device).double(), field.to(args.device),
                    selected_record, args.seed + local_step * 1000)
        optimizer.zero_grad(set_to_none=True)
        if args.strategy in ("C", "D"):
            losses = batched_supervision_terms(model, items, args.device)
        else:
            losses, _ = model.training_loss(_to_device(default_collate(items), args.device))
        total = losses["classification"] + losses["generation"]
        if physical:
            # Compatible warm state follows the selected label; curves follow the observation.
            losses.update(physical_terms(
                model, item, field, reference, selected_record, args.tail_round_trips,
                args.seed + local_step * 1000, args.device))
            total = total + losses["curve"] + 4 * losses["i0"] + losses["width"]
        if not torch.isfinite(total):
            raise FloatingPointError("nonfinite CNT training loss")
        total.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        if any(value is None or not torch.isfinite(value).all() for value in gradients):
            raise FloatingPointError("missing or nonfinite CNT training gradient")
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("nonfinite CNT updated parameter")
        step += 1
        if physical or step % 200 == 0:
            print(json.dumps({"step": step, "physical": physical,
                              **{name: float(value.detach()) for name, value in losses.items()}}),
                  flush=True)
        if step % 200 == 0 or step == 200000 + args.updates:
            rng = dataset.get_supervision_rng_state() if args.strategy else None
            save_progress(output, model, optimizer, metadata, step=step,
                          snapshot_every=args.snapshot_every, supervision_rng_state=rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
