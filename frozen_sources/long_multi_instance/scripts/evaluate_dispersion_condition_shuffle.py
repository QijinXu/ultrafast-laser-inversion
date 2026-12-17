"""Compare correctly paired and shuffled conditions for a frozen inverse model."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate

from laser_inv.data.dispersion_inverse import DispersionInverseDataset
from laser_inv.model.dispersion_posterior import DispersionPosterior
from scripts.train_dispersion_inverse import _to_device


def condition_derangement(size, seed):
    if size < 2:
        raise ValueError("condition shuffle requires at least two records")
    generator = torch.Generator().manual_seed(seed)
    identity = torch.arange(size)
    while True:
        order = torch.randperm(size, generator=generator).tolist()
        if all(index != order[index] for index in range(size)):
            return order


def pair_targets_with_observations(dataset, target_indices, observation_indices):
    if len(target_indices) != len(observation_indices):
        raise ValueError("target and observation counts differ")
    targets = default_collate([dataset[index] for index in target_indices])
    observations = default_collate([dataset[index] for index in observation_indices])
    targets["time"] = observations["time"]
    targets["spectrum"] = observations["spectrum"]
    return targets


@torch.no_grad()
def evaluate_pairing(model, dataset, observation_order, *, batch_size, device,
                     num_samples=50, seed=0):
    if len(observation_order) != len(dataset):
        raise ValueError("observation order does not cover the dataset")
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model.eval()
    totals = {"classification_loss": 0., "generation_loss": 0.,
              "oc_top1_correct": 0, "correct_oc_candidate": 0,
              "configuration_score": 0., "paired_5pct": 0, "paired_10pct": 0}
    absolute_error = torch.zeros(3, dtype=torch.float64)
    matched_records = 0
    scale = (model.bounds[:, 1] - model.bounds[:, 0]).to(device)
    for start in range(0, len(dataset), batch_size):
        target_indices = list(range(start, min(start + batch_size, len(dataset))))
        batch = _to_device(pair_targets_with_observations(
            dataset, target_indices, [observation_order[index] for index in target_indices]), device)
        condition = model.condition(batch)
        target_class = batch["oc_class"].long()
        target_latent = model._encode(batch["parameters"].to(condition))
        classification = F.cross_entropy(model.classifier(condition), target_class)
        generation, _ = model.generator.training_loss_latent(
            target_latent, condition + model.oc_embedding(target_class))
        count = len(target_indices)
        totals["classification_loss"] += float(classification) * count
        totals["generation_loss"] += float(generation) * count
        totals["oc_top1_correct"] += int((model.classifier(condition).argmax(-1) == target_class).sum())
        candidates = model.sample(batch, num_samples=num_samples)
        class_match = candidates["oc_class"] == target_class[:, None]
        totals["correct_oc_candidate"] += int(class_match.any(1).sum())
        normalized = (candidates["parameters"] - batch["parameters"][:, None]).abs() / scale
        score = normalized.mean(-1)
        totals["configuration_score"] += float((score + (~class_match).float()).min(1).values.sum())
        masked = score.masked_fill(~class_match, float("inf"))
        best = masked.argmin(1)
        selected = normalized[torch.arange(count, device=normalized.device), best]
        covered = class_match.any(1)
        totals["paired_5pct"] += int((covered & (selected <= .05).all(1)).sum())
        totals["paired_10pct"] += int((covered & (selected <= .10).all(1)).sum())
        if covered.any():
            absolute_error += ((selected[covered] * scale).sum(0).double().cpu())
            matched_records += int(covered.sum())
    records = len(dataset)
    names = ("edf_length_m", "smf_length_m", "pump_mW")
    return {
        "records": records,
        "num_samples": num_samples,
        "classification_loss": totals["classification_loss"] / records,
        "generation_loss": totals["generation_loss"] / records,
        "oc_top1_accuracy": totals["oc_top1_correct"] / records,
        "correct_oc_candidate_rate": totals["correct_oc_candidate"] / records,
        "configuration_best_of_n_score": totals["configuration_score"] / records,
        "paired_parameter_coverage_5pct": totals["paired_5pct"] / records,
        "paired_parameter_coverage_10pct": totals["paired_10pct"] / records,
        "correct_oc_best_records": matched_records,
        "correct_oc_best_mae": {name: float(value / matched_records) for name, value in
                                zip(names, absolute_error)} if matched_records else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    model = DispersionPosterior(metadata["model_type"], metadata["sigma_data"]).to(args.device)
    model.load_state_dict(payload["model"])
    dataset = DispersionInverseDataset(args.dataset_dir, "validation")
    correct = evaluate_pairing(model, dataset, list(range(len(dataset))),
                               batch_size=args.batch_size, device=args.device,
                               num_samples=args.num_samples, seed=args.seed)
    shuffled = evaluate_pairing(model, dataset, condition_derangement(len(dataset), args.seed),
                                batch_size=args.batch_size, device=args.device,
                                num_samples=args.num_samples, seed=args.seed)
    report = {"checkpoint_step": int(payload["step"]), "shuffle_seed": args.seed,
              "correct": correct, "shuffled": shuffled}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
