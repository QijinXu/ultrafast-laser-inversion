"""Atomic content-addressed storage for Task A raw simulator observations."""

from __future__ import annotations

from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contracts import validate_task_a
from laser_inv.simulator import RawObservation, SimulatorConfig, simulate_four_lengths


PROTOCOL = "task_a_4m_raw_v2"
RAW_UNITS = {
    "time_axis_s": "s",
    "wavelength_axis_m": "m",
    "time_intensity": "W",
    "spectrum_power": "W",
}


class ResumeMismatchError(ValueError):
    """An existing record cannot safely be reused."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def raw_observation_hash(
    arrays: Mapping[str, np.ndarray], *, units: Mapping[str, str] = RAW_UNITS
) -> str:
    """Hash raw payload names, shapes, dtypes, units, and C-order bytes."""
    digest = hashlib.sha256()
    for name, unit in RAW_UNITS.items():
        if name not in arrays or name not in units:
            raise ValueError(f"raw observation is missing {name}")
        array = np.ascontiguousarray(np.asarray(arrays[name]))
        digest.update(_canonical_json({
            "name": name, "shape": array.shape, "dtype": array.dtype.str, "unit": units[name],
        }).encode("utf-8"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def task_a_sample_id(
    lengths_m: Any, simulator_hash: str, *, protocol: str = PROTOCOL
) -> str:
    """Stable identity for a protocol, explicit lengths, and simulator build."""
    lengths = validate_task_a(lengths_m)
    return hashlib.sha256(_canonical_json({
        "protocol": protocol,
        "lengths_m": [float(value).hex() for value in lengths],
        "simulator_hash": simulator_hash,
    }).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(_canonical_json(value))
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_npz(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", suffix=".npz", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _text(raw: np.lib.npyio.NpzFile, name: str) -> str:
    if name not in raw.files:
        raise ResumeMismatchError(f"existing raw record is missing {name}")
    return str(raw[name].item())


def _verify_existing(path: Path, *, lengths_m: np.ndarray, sample_id: str,
                     simulator_hash: str, config_json: str) -> None:
    try:
        with np.load(path, allow_pickle=False) as raw:
            arrays = {name: raw[name] for name in RAW_UNITS}
            units = json.loads(_text(raw, "units_json"))
            if units != RAW_UNITS or raw_observation_hash(arrays, units=units) != _text(raw, "raw_hash"):
                raise ResumeMismatchError("existing raw record hash mismatch")
            if (_text(raw, "sample_id") != sample_id or
                    _text(raw, "simulator_hash") != simulator_hash or
                    _text(raw, "config_json") != config_json or
                    _text(raw, "protocol") != PROTOCOL or
                    _text(raw, "status") != "completed" or
                    not np.array_equal(raw["lengths_m"], lengths_m)):
                raise ResumeMismatchError("existing raw record identity mismatch")
    except ResumeMismatchError:
        raise
    except Exception as exc:
        raise ResumeMismatchError("existing raw record cannot be verified") from exc


def write_task_a_sample(
    output_dir: str | Path,
    lengths_m: Any,
    config: SimulatorConfig,
    *,
    runner: Callable[[Any, SimulatorConfig], RawObservation] = simulate_four_lengths,
) -> dict[str, Any]:
    """Forward one validated Task A proposal and atomically persist its raw record."""
    if not isinstance(config, SimulatorConfig):
        raise TypeError("config must be SimulatorConfig")
    lengths = validate_task_a(lengths_m)
    simulator_hash = config.fingerprint()
    sample_id = task_a_sample_id(lengths, simulator_hash)
    config_json = _canonical_json(asdict(config))
    relative_path = Path("raw") / f"{sample_id}.npz"
    path = Path(output_dir) / relative_path
    if path.exists():
        _verify_existing(path, lengths_m=lengths, sample_id=sample_id,
                         simulator_hash=simulator_hash, config_json=config_json)
        return {"sample_id": sample_id, "relative_path": str(relative_path),
                "file_sha256": _file_sha256(path), "status": "verified_skip"}

    observation = runner(lengths, config)
    if not isinstance(observation, RawObservation):
        raise TypeError("forward runner must return RawObservation")
    if observation.config_hash != simulator_hash or not np.array_equal(observation.lengths_m, lengths):
        raise ValueError("forward observation identity does not match requested Task A sample")
    arrays = {name: getattr(observation, name) for name in RAW_UNITS}
    raw_hash = raw_observation_hash(arrays)
    _atomic_npz(path, {
        **arrays,
        "lengths_m": lengths,
        "units_json": np.array(_canonical_json(RAW_UNITS)),
        "sample_id": np.array(sample_id),
        "raw_hash": np.array(raw_hash),
        "simulator_hash": np.array(simulator_hash),
        "config_json": np.array(config_json),
        "metadata_json": np.array(_canonical_json(dict(observation.metadata))),
        "protocol": np.array(PROTOCOL),
        "status": np.array("completed"),
    })
    return {"sample_id": sample_id, "relative_path": str(relative_path),
            "raw_hash": raw_hash, "file_sha256": _file_sha256(path), "status": "written"}


def _attempt(output_dir: str | Path, lengths_m: Any, config: SimulatorConfig,
             runner: Callable[[Any, SimulatorConfig], RawObservation]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        record = write_task_a_sample(output_dir, lengths_m, config, runner=runner)
    except ResumeMismatchError:
        raise
    except Exception as exc:
        record = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    record["duration_s"] = time.perf_counter() - started
    return record


def _attempt_worker(arguments: tuple[str, np.ndarray, SimulatorConfig]) -> dict[str, Any]:
    return _attempt(*arguments, simulate_four_lengths)


def _check_manifest(path: Path, identity: Mapping[str, Any], root: Path) -> None:
    if not path.exists():
        return
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ResumeMismatchError("existing chunk manifest cannot be verified") from exc
    if any(existing.get(key) != value for key, value in identity.items()):
        raise ResumeMismatchError("existing chunk manifest identity mismatch")
    records = existing.get("records")
    if not isinstance(records, list):
        raise ResumeMismatchError("existing chunk manifest records are invalid")
    by_sample_id = {}
    for record in records:
        if not isinstance(record, dict):
            raise ResumeMismatchError("existing chunk manifest records are invalid")
        sample_id = record.get("sample_id")
        if sample_id in by_sample_id or sample_id not in identity["requested_sample_ids"]:
            raise ResumeMismatchError("existing chunk manifest records are invalid")
        file_sha256 = record.get("file_sha256")
        if not isinstance(file_sha256, str):
            raise ResumeMismatchError("existing chunk manifest records are invalid")
        by_sample_id[sample_id] = file_sha256
    if set(by_sample_id) != set(identity["requested_sample_ids"]):
        raise ResumeMismatchError("existing chunk manifest records are invalid")
    for sample_id, file_sha256 in by_sample_id.items():
        try:
            actual_file_sha256 = _file_sha256(root / "raw" / f"{sample_id}.npz")
        except OSError as exc:
            raise ResumeMismatchError("existing chunk manifest file is missing") from exc
        if actual_file_sha256 != file_sha256:
            raise ResumeMismatchError("existing chunk manifest file hash mismatch")


def generate_chunk(
    proposals: Sequence[Any], output_dir: str | Path, config: SimulatorConfig,
    *, chunk_index: int, workers: int = 1,
    runner: Callable[[Any, SimulatorConfig], RawObservation] = simulate_four_lengths,
) -> dict[str, Any]:
    """Generate one independent chunk; ordinary sample failures are recorded."""
    if workers < 1 or chunk_index < 0:
        raise ValueError("workers must be positive and chunk_index must be nonnegative")
    rows = [validate_task_a(row) for row in proposals]
    simulator_hash = config.fingerprint()
    sample_ids = [task_a_sample_id(row, simulator_hash) for row in rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("chunk proposals must be unique")
    root = Path(output_dir)
    identity = {"schema_version": 1, "protocol": PROTOCOL, "chunk_index": chunk_index,
                "simulator_hash": simulator_hash, "requested_sample_ids": sample_ids}
    manifest_path = root / f"chunk_{chunk_index:06d}.json"
    _check_manifest(manifest_path, identity, root)

    started = time.perf_counter()
    if workers == 1:
        records = [_attempt(root, row, config, runner) for row in rows]
    else:
        if runner is not simulate_four_lengths:
            raise ValueError("custom runners require workers=1")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            records = list(executor.map(_attempt_worker, [(str(root), row, config) for row in rows]))
    counts = {"requested": len(rows), "written": 0, "verified_skip": 0, "failed": 0}
    for record in records:
        counts[record["status"]] += 1
    manifest = {**identity, "config": asdict(config), "status": "completed" if not counts["failed"] else "completed_with_failures",
                "counts": counts, "duration_s": time.perf_counter() - started, "records": records}
    _atomic_json(manifest_path, manifest)
    return manifest
