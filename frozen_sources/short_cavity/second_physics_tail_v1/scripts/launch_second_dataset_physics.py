"""Launch the approved CNT single and compatible physical-supervision matrix."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report_status(run_dir):
    plan = json.loads((run_dir / "launch_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for job in plan["jobs"]:
        process_path = Path(f"/proc/{job['pid']}/cmdline")
        alive = process_path.is_file() and job["output"].encode() in process_path.read_bytes()
        saved = Path(job["output"]) / "edm.pt"
        step, identity = None, True
        if saved.exists():
            value = torch.load(saved, map_location="cpu", weights_only=True)
            step, metadata = value["step"], value["metadata"]
            command = job["command"]
            strategy = command[command.index("--strategy") + 1] if "--strategy" in command else None
            every = int(command[command.index("--physics-every") + 1])
            identity = (metadata.get("base_checkpoint_sha256") == plan["base_checkpoint_sha256"]
                        and metadata.get("manifest_sha256") == plan["manifest_sha256"]
                        and metadata.get("trainer_sha256") == plan["trainer_sha256"]
                        and metadata.get("compatible_labels_sha256") == (
                            plan["compatible_labels_sha256"] if strategy else None)
                        and metadata.get("compatible_strategy") == strategy
                        and metadata.get("physics_every") == every
                        and metadata.get("tail_round_trips") == every
                        and metadata.get("seed") == plan["seed"]
                        and metadata.get("batch_size") == plan["batch_size"]
                        and metadata.get("additional_updates") == 200000
                        and metadata.get("smoke") is False)
        log = Path(job["log"])
        latest = {}
        if log.exists():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 8192))
                tail = stream.read().decode("utf-8", errors="replace")
            for line in reversed(tail.splitlines()):
                if line.startswith("{"):
                    latest = json.loads(line)
                    break
        else:
            tail = ""
        state = ("failed" if not identity or "Traceback" in tail or (not alive and step != 400000)
                 else "completed" if step == 400000
                 else "waiting_for_cache" if latest.get("state") == "waiting_for_cache"
                 else "initializing" if step is None else "training")
        rows.append({"name": job["name"], "pid": job["pid"], "gpu": job["gpu"],
                     "alive": alive, "checkpoint_step": step, "state": state,
                     "identity_ok": identity, "latest_step": latest.get("step")})
    print(json.dumps(rows, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    code = Path(__file__).resolve().parents[1]
    trainer = code / "scripts/train_second_dataset_physics.py"
    base = root / "03_模型/m0_edm_formal_20261019/edm.pt"
    dataset = root / "04_结果/formal_main_20261017T1225Z"
    labels = root / "02_处理数据/compatible_labels_direct_modes_cap50_20261019.json"
    cache = root / "02_处理数据/steady_state_cache_pilot_20261019"
    run_dir = root / "04_结果/physics_matched_20261020"
    model_root = root / "03_模型/physics_matched_20261020"
    if args.status:
        report_status(run_dir)
        return
    if run_dir.exists() or model_root.exists():
        raise FileExistsError("parallel matrix already has outputs; inspect instead of relaunching")
    base_sha, manifest_sha, labels_sha = sha256(base), sha256(dataset / "manifest.json"), sha256(labels)
    source = torch.load(base, map_location="cpu", weights_only=True)
    if (source["step"] != 200000 or source["metadata"]["manifest_sha256"] != manifest_sha
            or source["metadata"]["seed"] != 20261019):
        raise ValueError("frozen M0 identity mismatch")
    for strategy, rounds in (("C", 1), ("D", 10), ("B", 100)):
        smoke_path = root / f"03_模型/physics_smoke_20261020_{strategy}_{rounds}/edm.pt"
        smoke = torch.load(smoke_path, map_location="cpu", weights_only=True)
        meta = smoke["metadata"]
        if (smoke["step"] != 200001 or meta.get("smoke") is not True
                or meta["base_checkpoint_sha256"] != base_sha
                or meta["compatible_labels_sha256"] != labels_sha
                or meta["trainer_sha256"] != sha256(trainer)
                or meta["tail_round_trips"] != rounds
                or not all(torch.isfinite(value).all() for value in smoke["model"].values())):
            raise ValueError(f"physical smoke identity/finite check failed: {strategy}/{rounds}")
    groups = [("M1", None, 1), ("M2", None, 100), ("M3", None, 10)]
    groups += [(f"M6{branch}-{strategy}", strategy, rounds)
               for branch, rounds in (("b", 100), ("c", 1), ("d", 10))
               for strategy in "ABCD"]
    jobs = []
    for index, (name, strategy, rounds) in enumerate(groups):
        command = [sys.executable, str(trainer), "--dataset-dir", str(dataset),
                   "--base-checkpoint", str(base), "--cache-dir", str(cache),
                   "--frozen-simulator", str(root /
                       "01_代码/four-meter-task-a-working/laser_inv/simulator/cnt_laser_torch.py"),
                   "--output-dir", str(model_root / name),
                   "--physics-every", str(rounds), "--tail-round-trips", str(rounds),
                   "--updates", "200000", "--batch-size", "32", "--seed", "20261019",
                   "--snapshot-every", "10000", "--wait-for-cache", "--device", "cuda"]
        if strategy:
            command += ["--compatible-labels", str(labels), "--strategy", strategy]
        jobs.append({"name": name, "gpu": index % 8, "command": command,
                     "log": str(run_dir / f"{name}.log"), "output": str(model_root / name)})
    plan = {"created_utc": datetime.now(timezone.utc).isoformat(),
            "base_checkpoint_sha256": base_sha, "manifest_sha256": manifest_sha,
            "compatible_labels_sha256": labels_sha, "trainer_sha256": sha256(trainer),
            "updates": 200000, "batch_size": 32, "seed": 20261019,
            "cache_policy": "wait_for_exact_sample_without_resampling",
            "jobs": jobs}
    if args.dry_run:
        print(json.dumps({"preflight": "passed", "jobs": [
            {"name": row["name"], "gpu": row["gpu"]} for row in jobs],
            "base_checkpoint_sha256": base_sha, "manifest_sha256": manifest_sha,
            "compatible_labels_sha256": labels_sha}, ensure_ascii=False))
        return
    run_dir.mkdir()
    model_root.mkdir()
    for job in jobs:
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(job["gpu"]),
                       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(code)}
        with Path(job["log"]).open("x", encoding="utf-8") as stream:
            process = subprocess.Popen(job["command"], cwd=code, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        job["pid"] = process.pid
        (run_dir / "launch_manifest.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"launched": [{"name": row["name"], "gpu": row["gpu"],
                                     "pid": row["pid"]} for row in jobs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
