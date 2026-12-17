"""Run one full-grid posterior update through a warm-start physical tail."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data._utils.collate import default_collate

from laser_inv.data.dispersion_inverse import DispersionInverseDataset
from laser_inv.model.dispersion_posterior import DispersionPosterior
from laser_inv.simulator.laser_s_torch import LaserSConfig
from laser_inv.training.dispersion_physics import joint_physics_terms
from scripts.train_dispersion_inverse import _to_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-index", type=int, default=0)
    parser.add_argument("--tail-round-trips", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    model = DispersionPosterior(metadata["model_type"], metadata["sigma_data"]).to(args.device)
    model.load_state_dict(payload["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    dataset = DispersionInverseDataset(args.dataset_dir, "train", include_physics=True)
    batch = _to_device(default_collate([dataset[args.record_index]]), args.device)
    config = LaserSConfig(
        samples=4096, time_window_ps=256.0, dz_m=.25,
        round_trips=args.tail_round_trips,
        average_round_trips=args.tail_round_trips,
        seed=7, ase_enabled=True, recenter=True)
    optimizer.zero_grad(set_to_none=True)
    if str(args.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    terms, _ = joint_physics_terms(model, batch, config)
    total = (terms["classification"] + terms["generation"] + terms["curve"]
             + 4 * terms["i0"] + terms["width"])
    total.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    finite = all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    if not finite:
        raise FloatingPointError("missing or nonfinite full-grid model gradient")
    optimizer.step()
    if str(args.device).startswith("cuda"):
        torch.cuda.synchronize()
    report = {
        "checkpoint_step": int(payload["step"]),
        "tail_round_trips": args.tail_round_trips,
        "losses": {name: float(value.detach()) for name, value in terms.items()},
        "total": float(total.detach()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                    if parameter.requires_grad),
        "gradient_parameters": sum(parameter.numel() for parameter in model.parameters()
                               if parameter.requires_grad and parameter.grad is not None),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_allocated_bytes": (torch.cuda.max_memory_allocated()
                                 if str(args.device).startswith("cuda") else None),
        "peak_reserved_bytes": (torch.cuda.max_memory_reserved()
                                if str(args.device).startswith("cuda") else None),
        "finite_update": all(torch.isfinite(parameter).all() for parameter in model.parameters()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
