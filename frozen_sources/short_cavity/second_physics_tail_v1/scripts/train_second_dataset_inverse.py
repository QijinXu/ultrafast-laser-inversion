"""Train a frozen positive-only 1017 conditional EDM or RF baseline."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from laser_inv.data.raw_store import _file_sha256
from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset
from laser_inv.model.second_dataset_posterior import SecondDatasetPosterior
from scripts.train_dispersion_inverse import (
    evaluate_validation,
    load_checkpoint,
    save_progress,
    train_updates,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-type", choices=("edm", "rf"), default="edm")
    parser.add_argument("--updates", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--snapshot-every", type=int, default=10000)
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    dataset = SecondDatasetInverseDataset(args.dataset_dir, "train")
    targets = torch.stack([dataset[index]["parameters"] for index in range(len(dataset))])
    bounds = torch.tensor([[.4, .45], [4.7, 4.9], [90., 110.]])
    unit = (targets - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    sigma_data = float(torch.logit(unit.clamp(1e-6, 1 - 1e-6)).var(
        0, unbiased=False).mean().sqrt().clamp_min(1e-3))
    model = SecondDatasetPosterior(sigma_data=sigma_data, model_type=args.model_type).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    manifest_path = args.dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = {
        "protocol": manifest["protocol"],
        "manifest_sha256": _file_sha256(manifest_path),
        "config_pool_sha256": manifest["config_pool_sha256"],
        "runner_sha256": manifest["runner_sha256"],
        "simulator_sha256": manifest["simulator_sha256"],
        "oc_categories": manifest["oc_categories"],
        "bounds": manifest["bounds"],
        "positive_only": True,
        "model_type": args.model_type,
        "sigma_data": sigma_data,
        "seed": args.seed,
    }
    checkpoint = args.output_dir / f"{args.model_type}.pt"
    step = load_checkpoint(checkpoint, model, optimizer, metadata) if checkpoint.exists() else 0
    while step < args.updates:
        history = train_updates(
            model, dataset, optimizer, updates=min(200, args.updates - step),
            batch_size=args.batch_size, device=args.device)
        step += len(history)
        save_progress(checkpoint, model, optimizer, metadata, step=step,
                      snapshot_every=args.snapshot_every)
        print(json.dumps({"step": step, "last_loss": history[-1],
                          "positive_train_records": len(dataset)}), flush=True)
    if args.skip_validation:
        return 0
    validation = SecondDatasetInverseDataset(args.dataset_dir, "validation")
    metrics = evaluate_validation(model, validation, batch_size=args.batch_size,
                                  device=args.device, num_samples=50, seed=args.seed + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"{args.model_type}.validation.json").write_text(
        json.dumps(metrics, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"validation": metrics}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
