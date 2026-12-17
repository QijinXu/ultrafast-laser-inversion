"""Generation-loss pretraining for the frozen long-cavity inverse dataset."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data._utils.collate import default_collate

from laser_inv.data.dispersion_design import OUTPUT_FRACTIONS
from laser_inv.data.dispersion_inverse import DispersionInverseDataset
from laser_inv.data.raw_store import _file_sha256
from laser_inv.model.dispersion_posterior import DispersionPosterior


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    return value


def train_updates(model, dataset, optimizer, *, updates, batch_size, device):
    if not len(dataset):
        raise ValueError("no stable-positive training records")
    model.train()
    history = []
    for _ in range(updates):
        indices = torch.randint(len(dataset), (batch_size,)).tolist()
        batch = _to_device(default_collate([dataset[index] for index in indices]), device)
        optimizer.zero_grad(set_to_none=True)
        losses, _ = model.training_loss(batch)
        total = losses["classification"] + losses["generation"]
        if not torch.isfinite(total):
            raise FloatingPointError("nonfinite generation loss")
        total.backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
               for parameter in model.parameters() if parameter.requires_grad):
            raise FloatingPointError("missing or nonfinite model gradient")
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("nonfinite updated model parameter")
        history.append(float(total.detach()))
    return history


@torch.no_grad()
def evaluate_validation(model, dataset, *, batch_size, device, num_samples=50, seed=0):
    if not len(dataset):
        raise ValueError("no stable-positive validation records")
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model.eval()
    records = top1_correct = has_correct_class = 0
    configuration_score = 0.0
    bounds = model.bounds.to(device)
    scale = bounds[:, 1] - bounds[:, 0]
    for start in range(0, len(dataset), batch_size):
        batch = _to_device(default_collate(
            [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))])
            , device)
        target_class = batch["oc_class"].long()
        condition = model.condition(batch)
        top1_correct += int((model.classifier(condition).argmax(-1) == target_class).sum())
        candidates = model.sample(batch, num_samples=num_samples)
        class_match = candidates["oc_class"] == target_class[:, None]
        has_correct_class += int(class_match.any(1).sum())
        parameter_error = ((candidates["parameters"] - batch["parameters"][:, None]).abs()
                           / scale).mean(-1)
        configuration_score += float((parameter_error + (~class_match).float()).min(1).values.sum())
        records += len(target_class)
    return {
        "records": records,
        "num_samples": num_samples,
        "oc_top1_accuracy": top1_correct / records,
        "correct_oc_candidate_rate": has_correct_class / records,
        "configuration_best_of_n_score": configuration_score / records,
    }


def save_checkpoint(path, model, optimizer, metadata, *, step,
                    supervision_rng_state=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "step": step, "model": model.state_dict(),
               "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
               "supervision_rng": supervision_rng_state}
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_progress(path, model, optimizer, metadata, *, step, snapshot_every=10000,
                  supervision_rng_state=None):
    save_checkpoint(path, model, optimizer, metadata, step=step,
                    supervision_rng_state=supervision_rng_state)
    if snapshot_every and step % snapshot_every == 0:
        path = Path(path)
        snapshot = path.with_name(f"{path.stem}.step_{step:06d}{path.suffix}")
        save_checkpoint(snapshot, model, optimizer, metadata, step=step,
                        supervision_rng_state=supervision_rng_state)


def load_checkpoint_payload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_checkpoint(path, model, optimizer, metadata, *, supervision_rng_setter=None):
    payload = load_checkpoint_payload(path)
    if payload["metadata"] != metadata:
        raise ValueError("checkpoint metadata mismatch")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    if payload["cuda_rng"] is not None:
        torch.cuda.set_rng_state(payload["cuda_rng"])
    if supervision_rng_setter is not None:
        if payload.get("supervision_rng") is None:
            raise ValueError("checkpoint lacks compatible supervision RNG state")
        supervision_rng_setter(payload["supervision_rng"])
    return int(payload["step"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-type", choices=("edm", "rf"), required=True)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--snapshot-every", type=int, default=10000)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    dataset = DispersionInverseDataset(args.dataset_dir, "train")
    design_path = args.dataset_dir / "design.json"
    design = json.loads(design_path.read_text(encoding="utf-8"))
    targets = torch.tensor([[row[0][key] for key in ("edf_length_m", "smf_length_m", "pump_mW")]
                            for row in dataset.rows], dtype=torch.float32)
    bounds = torch.tensor([[14., 16.], [10.5, 12.5], [25., 95.]])
    unit = (targets - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    sigma_data = float(torch.logit(unit.clamp(1e-6, 1 - 1e-6)).var(0, unbiased=False).mean().sqrt().clamp_min(1e-3))
    model = DispersionPosterior(args.model_type, sigma_data=sigma_data).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metadata = {"source_commit": design["metadata"]["source_commit"],
                "simulator_sha256": design["metadata"]["simulator_sha256"],
                "matlab_source_sha256": design["metadata"]["matlab_source_sha256"],
                "data_protocol_version": design["metadata"]["data_protocol_version"],
                "measurement_version": design["metadata"]["measurement_version"],
                "design_sha256": _file_sha256(design_path),
                "oc_fractions": list(OUTPUT_FRACTIONS), "model_type": args.model_type,
                "sigma_data": sigma_data}
    checkpoint = args.output_dir / f"{args.model_type}.pt"
    step = load_checkpoint(checkpoint, model, optimizer, metadata) if checkpoint.exists() else 0
    if step and args.snapshot_every and step % args.snapshot_every == 0:
        save_progress(checkpoint, model, optimizer, metadata, step=step,
                      snapshot_every=args.snapshot_every)
    while step < args.updates:
        history = train_updates(model, dataset, optimizer,
                                updates=min(200, args.updates - step),
                                batch_size=args.batch_size, device=args.device)
        step += len(history)
        save_progress(checkpoint, model, optimizer, metadata, step=step,
                      snapshot_every=args.snapshot_every)
        print(json.dumps({"step": step, "last_loss": history[-1],
                          "positive_train_records": len(dataset)}), flush=True)
    validation = DispersionInverseDataset(args.dataset_dir, "validation")
    metrics = evaluate_validation(model, validation, batch_size=args.batch_size,
                                  device=args.device, num_samples=50, seed=args.seed + 1)
    validation_path = args.output_dir / f"{args.model_type}.validation.json"
    validation_path.write_text(json.dumps(metrics, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"validation": metrics}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
