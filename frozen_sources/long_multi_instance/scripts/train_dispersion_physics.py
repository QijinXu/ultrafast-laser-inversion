"""Small-budget warm-start physical supervision for the long-cavity posterior."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data._utils.collate import default_collate

from laser_inv.data.dispersion_inverse import DispersionInverseDataset
from laser_inv.data.dispersion_multisupervision import CompatibleDispersionDataset
from laser_inv.model.dispersion_posterior import DispersionPosterior
from laser_inv.simulator.laser_s_torch import LaserSConfig
from laser_inv.training.dispersion_physics import (joint_physics_terms,
                                                   posterior_supervision_terms)
from scripts.train_dispersion_inverse import (_to_device, load_checkpoint,
                                              load_checkpoint_payload, save_progress)


def uses_physics(local_step, physics_every):
    if type(local_step) is not int or local_step < 1:
        raise ValueError("local_step must be a positive integer")
    if type(physics_every) is not int or physics_every < 0:
        raise ValueError("physics_every must be a nonnegative integer")
    if physics_every == 0:
        return False
    return local_step % physics_every == 0


def tail_config(round_trips, seed=7):
    if type(round_trips) is not int or round_trips < 1:
        raise ValueError("round_trips must be a positive integer")
    return LaserSConfig(samples=4096, time_window_ps=256.0, dz_m=.25,
                        round_trips=round_trips, average_round_trips=round_trips,
                        seed=seed, ase_enabled=True, recenter=True)


def physics_update(model, optimizer, batch, config):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if config is None:
        terms, _ = posterior_supervision_terms(model, batch)
        total = terms["classification"] + terms["generation"]
    else:
        terms, _ = joint_physics_terms(model, batch, config)
        total = (terms["classification"] + terms["generation"] + terms["curve"]
                 + 4 * terms["i0"] + terms["width"])
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite physical training loss")
    total.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    if any(gradient is None or not torch.isfinite(gradient).all() for gradient in gradients):
        raise FloatingPointError("missing or nonfinite physical training gradient")
    optimizer.step()
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise FloatingPointError("nonfinite physical training parameter")
    return {name: float(value.detach()) for name, value in {**terms, "total": total}.items()}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--physics-every", type=int, default=1)
    parser.add_argument("--tail-round-trips", type=int, default=1)
    parser.add_argument("--snapshot-every", type=int, default=20000)
    parser.add_argument("--supervision", choices=("single", "compatible"),
                        default="single")
    parser.add_argument("--compatible-labels", type=Path)
    parser.add_argument("--compatible-strategy", choices=tuple("ABCD"))
    args = parser.parse_args(argv)
    if args.updates < 1 or args.snapshot_every < 1:
        parser.error("updates and snapshot-every must be positive")
    compatible = args.supervision == "compatible"
    if compatible != (args.compatible_labels is not None) or compatible != (
            args.compatible_strategy is not None):
        parser.error("compatible supervision requires labels and strategy; single rejects them")
    return args


def load_supervision_dataset(dataset_dir, supervision, compatible_labels,
                             compatible_strategy, seed):
    base = DispersionInverseDataset(dataset_dir, "train", include_physics=True)
    if supervision == "single":
        if compatible_labels is not None:
            raise ValueError("single supervision rejects compatible labels")
        return base, None
    if supervision != "compatible" or compatible_labels is None:
        raise ValueError("compatible supervision requires compatible labels")
    artifact_bytes = Path(compatible_labels).read_bytes()
    artifact = json.loads(artifact_bytes)
    return (CompatibleDispersionDataset(
                base, artifact, seed=seed, strategy=compatible_strategy),
            hashlib.sha256(artifact_bytes).hexdigest())


def physical_updates(model, optimizer, dataset, *, base_step, step, target_step,
                     physics_every, config, device):
    while step < target_step:
        local_step = step - base_step + 1
        index = int(torch.randint(len(dataset), (1,)))
        batch = _to_device(default_collate([dataset[index]]), device)
        physical = uses_physics(local_step, physics_every)
        report = physics_update(model, optimizer, batch, config if physical else None)
        step += 1
        target_id = batch.get("target_run_id") if isinstance(batch, dict) else None
        yield step, physical, report, target_id


def main(argv=None):
    args = parse_args(argv)
    config = None if args.physics_every == 0 else tail_config(args.tail_round_trips)
    uses_physics(1, args.physics_every)
    torch.manual_seed(args.seed)
    payload = load_checkpoint_payload(args.checkpoint)
    metadata = payload["metadata"]
    model = DispersionPosterior(metadata["model_type"], metadata["sigma_data"]).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    dataset, artifact_hash = load_supervision_dataset(
        args.dataset_dir, args.supervision, args.compatible_labels,
        args.compatible_strategy, args.seed)
    base_step = int(payload["step"])
    physical_metadata = {
        **metadata, "base_checkpoint_step": base_step,
        "physics_mode": ("none" if args.physics_every == 0
                         else "saved_steady_field_plus_truncated_tail"),
        "physics_every": args.physics_every,
        "tail_round_trips": args.tail_round_trips,
        "supervision": args.supervision,
        "compatible_strategy": args.compatible_strategy,
        "compatible_labels_sha256": artifact_hash,
        "compatible_weighting": ("exp(-max_six_error/0.05)"
                                 if args.compatible_strategy == "D" else None),
        "physical_rounds_per_100_updates":
            (0 if args.physics_every == 0 else
             100 // args.physics_every * args.tail_round_trips),
    }
    output = args.output_dir / f"{metadata['model_type']}.pt"
    if output.exists():
        setter = (dataset.set_supervision_rng_state
                  if args.supervision == "compatible" else None)
        step = load_checkpoint(output, model, optimizer, physical_metadata,
                               supervision_rng_setter=setter)
        if step < base_step or step > base_step + args.updates:
            raise ValueError("physical checkpoint step outside requested range")
    else:
        model.load_state_dict(payload["model"])
        step = base_step
    target_step = base_step + args.updates
    for step, physical, report, target_id in physical_updates(
            model, optimizer, dataset, base_step=base_step, step=step,
            target_step=target_step, physics_every=args.physics_every,
            config=config, device=args.device):
        if step % 200 == 0 or physical or step == target_step:
            print(json.dumps({"step": step, "physical": physical,
                              "target_run_id": target_id, **report},
                             sort_keys=True), flush=True)
        if step % 200 == 0 or step == target_step:
            supervision_rng = (dataset.get_supervision_rng_state()
                               if args.supervision == "compatible" else None)
            save_progress(output, model, optimizer, physical_metadata, step=step,
                          snapshot_every=args.snapshot_every,
                          supervision_rng_state=supervision_rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
