"""Benchmark scalar-equivalent output-coupling batches without writing data records."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from laser_inv.simulator.dispersion_laser import (
    DispersionLaserConfig,
    OUTPUT_FRACTIONS,
    simulate_dispersion_laser_oc_batch,
)


def validate_batch_sizes(values):
    values = tuple(int(value) for value in values)
    if (not values or tuple(sorted(set(values))) != values
            or any(value < 1 or value > len(OUTPUT_FRACTIONS)
                   or len(OUTPUT_FRACTIONS) % value for value in values)):
        raise ValueError("batch sizes must be unique ordered divisors of eight")
    return values


def _run(parameters, fractions, config, seed, device, batch_size):
    results = []
    for start in range(0, len(fractions), batch_size):
        results.extend(simulate_dispersion_laser_oc_batch(
            parameters, output_fractions=fractions[start:start + batch_size],
            config=config, seed=seed, device=device))
    return results


def _difference(reference, candidate):
    report = {"same_round_trips": True, "same_labels": True,
              "max_abs_time_power_W": 0.0, "max_abs_spectrum_fft_raw": 0.0,
              "max_abs_final_field": 0.0}
    for expected, actual in zip(reference, candidate):
        report["same_round_trips"] &= expected["round_trips"] == actual["round_trips"]
        report["same_labels"] &= expected["stable_single_pulse"] == actual["stable_single_pulse"]
        if expected.get("curves_available", True) and actual.get("curves_available", True):
            for key, name in (("time_power_W", "max_abs_time_power_W"),
                              ("spectrum_fft_raw", "max_abs_spectrum_fft_raw"),
                              ("final_field", "max_abs_final_field")):
                value = float((expected[key] - actual[key]).abs().max().detach().cpu())
                report[name] = max(report[name], value)
    return report


def benchmark(config, *, seed, device, batch_sizes):
    batch_sizes = validate_batch_sizes(batch_sizes)
    fractions = tuple(OUTPUT_FRACTIONS)
    parameters = torch.tensor([15.0, 11.5, 35.0], dtype=torch.float64, device=device)
    warmup = DispersionLaserConfig(
        samples=128, dz_m=2.0, max_round_trips=2, min_round_trips=2,
        check_every=1, stable_checks=1, shape_tolerance=1.0,
        energy_cv_tolerance=1.0, average_round_trips=2)
    _run(parameters, fractions[:1], warmup, seed, device, 1)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    timings, outputs = {}, {}
    for batch_size in batch_sizes:
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        outputs[batch_size] = _run(
            parameters, fractions, config, seed, device, batch_size)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        timings[batch_size] = {
            "wall_seconds": elapsed,
            "seconds_per_run": elapsed / len(fractions),
            "peak_allocated_bytes": (torch.cuda.max_memory_allocated()
                                     if device.startswith("cuda") else 0),
            "peak_reserved_bytes": (torch.cuda.max_memory_reserved()
                                    if device.startswith("cuda") else 0),
        }
    baseline = outputs[batch_sizes[0]]
    equivalence = {str(size): _difference(baseline, outputs[size])
                   for size in batch_sizes[1:]}
    baseline_per_run = timings[batch_sizes[0]]["seconds_per_run"]
    for size in batch_sizes:
        timings[size]["speedup_per_run"] = (
            baseline_per_run / timings[size]["seconds_per_run"])
    return {"config": config.__dict__, "seed": seed, "device": device,
            "batch_sizes": batch_sizes, "timings": timings,
            "equivalence_to_batch_1": equivalence}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=23001)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(1, 4, 8))
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--round-trips", type=int, default=4000)
    parser.add_argument("--min-round-trips", type=int, default=1200)
    parser.add_argument("--average-round-trips", type=int, default=400)
    args = parser.parse_args(argv)
    config = DispersionLaserConfig(
        samples=args.samples, max_round_trips=args.round_trips,
        min_round_trips=args.min_round_trips,
        average_round_trips=args.average_round_trips)
    report = benchmark(
        config, seed=args.seed, device=args.device,
        batch_sizes=args.batch_sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
