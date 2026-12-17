"""Continue frozen M0 EDM with compatible A/B/C/D supervision."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data._utils.collate import default_collate

from laser_inv.data.raw_store import _file_sha256
from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset
from laser_inv.data.second_dataset_multisupervision import CompatibleSecondDataset
from laser_inv.model.second_dataset_posterior import SecondDatasetPosterior
from scripts.train_dispersion_inverse import (
    _to_device,
    evaluate_validation,
    load_checkpoint,
    load_checkpoint_payload,
    save_progress,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--compatible-labels", type=Path, required=True)
    parser.add_argument("--strategy", choices=tuple("ABCD"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--snapshot-every", type=int, default=10000)
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args(argv)
    if args.updates < 1 or args.batch_size < 1 or args.snapshot_every < 1:
        parser.error("updates, batch-size and snapshot-every must be positive")
    return args


def load_supervision_dataset(dataset_dir, labels_path, strategy, seed):
    payload = Path(labels_path).read_bytes()
    artifact = json.loads(payload)
    base = SecondDatasetInverseDataset(dataset_dir, "train")
    return (CompatibleSecondDataset(base, artifact, seed=seed, strategy=strategy),
            hashlib.sha256(payload).hexdigest())


def supervision_terms(model, item, device):
    parameters = item.get("compatible_parameters")
    if parameters is None:
        return model.training_loss(_to_device(default_collate([item]), device))[0]
    classes = item["compatible_oc_class"]
    weights = item["compatible_weights"]
    if (parameters.ndim != 2 or parameters.shape[1] != 3
            or classes.shape != parameters.shape[:1]
            or weights.shape != parameters.shape[:1]
            or not torch.isfinite(weights).all() or (weights < 0).any()
            or not torch.allclose(weights.sum(), weights.new_tensor(1.0))):
        raise ValueError("invalid compatible target set")
    combined = None
    for index in range(len(parameters)):
        target = dict(item)
        target["parameters"] = parameters[index]
        target["oc_class"] = classes[index]
        terms = model.training_loss(
            _to_device(default_collate([target]), device))[0]
        weighted = {name: value * weights[index].to(value) for name, value in terms.items()}
        combined = weighted if combined is None else {
            name: combined[name] + weighted[name] for name in combined}
    return combined


def batched_supervision_terms(model, items, device):
    observations = [{key: value for key, value in item.items()
                     if not key.startswith("compatible_")} for item in items]
    counts = [len(item["compatible_weights"]) for item in items]
    owner = torch.repeat_interleave(torch.arange(len(items)), torch.tensor(counts))
    return model.weighted_training_loss(
        _to_device(default_collate(observations), device), owner,
        torch.cat([item["compatible_oc_class"] for item in items]),
        torch.cat([item["compatible_parameters"] for item in items]),
        torch.cat([item["compatible_weights"] for item in items]))


def train_updates(model, dataset, optimizer, *, updates, batch_size, device):
    if not len(dataset):
        raise ValueError("no compatible positive training records")
    model.train()
    history = []
    for _ in range(updates):
        indices = torch.randint(len(dataset), (batch_size,)).tolist()
        items = [dataset[index] for index in indices]
        optimizer.zero_grad(set_to_none=True)
        if dataset.strategy in "AB":
            losses, _ = model.training_loss(_to_device(default_collate(items), device))
        elif hasattr(model, "weighted_training_loss"):
            losses = batched_supervision_terms(model, items, device)
        else:
            rows = [supervision_terms(model, item, device) for item in items]
            losses = {name: torch.stack([row[name] for row in rows]).mean()
                      for name in rows[0]}
        total = losses["classification"] + losses["generation"]
        if not torch.isfinite(total):
            raise FloatingPointError("nonfinite compatible supervision loss")
        total.backward()
        gradients = [parameter.grad for parameter in model.parameters()
                     if parameter.requires_grad]
        if any(gradient is None or not torch.isfinite(gradient).all()
               for gradient in gradients):
            raise FloatingPointError("missing or nonfinite model gradient")
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("nonfinite updated model parameter")
        history.append(float(total.detach()))
    return history


def build_metadata(base, *, base_checkpoint_sha256, base_step, labels_sha256,
                   strategy, updates, batch_size, seed):
    if base.get("model_type") != "edm":
        raise ValueError("M6a requires a frozen EDM checkpoint")
    if base.get("seed") != seed:
        raise ValueError("M6a seed must match the frozen M0 seed")
    return {
        **base,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "base_checkpoint_step": base_step,
        "supervision": "compatible",
        "compatible_strategy": strategy,
        "compatible_labels_sha256": labels_sha256,
        "compatible_weighting": ("exp(-max_six_error/0.05)"
                                 if strategy == "D" else None),
        "additional_updates": updates,
        "batch_size": batch_size,
        **({"compatible_loss_implementation": "vectorized_exact_v1"}
           if strategy in "CD" else {}),
    }


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
    payload = load_checkpoint_payload(args.base_checkpoint)
    base_metadata = payload["metadata"]
    manifest_path = args.dataset_dir / "manifest.json"
    if base_metadata.get("manifest_sha256") != _file_sha256(manifest_path):
        raise ValueError("base checkpoint and dataset manifest identity mismatch")
    dataset, labels_sha = load_supervision_dataset(
        args.dataset_dir, args.compatible_labels, args.strategy, args.seed)
    model = SecondDatasetPosterior(
        sigma_data=base_metadata["sigma_data"], model_type="edm").to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    base_step = int(payload["step"])
    if base_step != 200000 or base_metadata.get("positive_only") is not True:
        raise ValueError("M6a requires the frozen positive-only M0 step-200000 checkpoint")
    metadata = build_metadata(
        base_metadata, base_checkpoint_sha256=_file_sha256(args.base_checkpoint),
        base_step=base_step, labels_sha256=labels_sha, strategy=args.strategy,
        updates=args.updates, batch_size=args.batch_size, seed=args.seed)
    output = args.output_dir / "edm.pt"
    if output.exists():
        step = load_checkpoint(
            output, model, optimizer, metadata,
            supervision_rng_setter=dataset.set_supervision_rng_state)
        if step < base_step or step > base_step + args.updates:
            raise ValueError("M6a checkpoint step outside requested range")
    else:
        step = base_step
    target_step = base_step + args.updates
    while step < target_step:
        history = train_updates(
            model, dataset, optimizer, updates=min(200, target_step - step),
            batch_size=args.batch_size, device=args.device)
        step += len(history)
        save_progress(
            output, model, optimizer, metadata, step=step,
            snapshot_every=args.snapshot_every,
            supervision_rng_state=dataset.get_supervision_rng_state())
        print(json.dumps({"step": step, "last_loss": history[-1],
                          "strategy": args.strategy,
                          "positive_train_observations": len(dataset)}), flush=True)
    if args.skip_validation:
        return 0
    validation = SecondDatasetInverseDataset(args.dataset_dir, "validation")
    metrics = evaluate_validation(model, validation, batch_size=args.batch_size,
                                  device=args.device, num_samples=50,
                                  seed=args.seed + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "edm.validation.json").write_text(
        json.dumps(metrics, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"validation": metrics}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
