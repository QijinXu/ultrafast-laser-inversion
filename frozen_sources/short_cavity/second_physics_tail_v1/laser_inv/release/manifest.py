"""Safe deterministic exports for the authority, experiment, and public trees."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


class SyncError(RuntimeError):
    """Raised when a release synchronization cannot be verified safely."""


_GENERATED_FILES = {
    "SHA256SUMS.json",
    "artifacts/provenance/REMOTE_BASELINE.json",
    "artifacts/provenance/LOCAL_BASELINE.json",
    "artifacts/provenance/LOCAL_BASELINE_RECONCILIATION.json",
    ".release-sync.lock",
}
_PROTECTED_FILES = {relative.casefold() for relative in _GENERATED_FILES}
_BLOCKED_PARTS = {
    ".git",
    ".pytest_cache",
    "open_source",
    "private",
    "data",
    "datasets",
    "raw",
    "output",
    "outputs",
    "result",
    "results",
    "checkpoint",
    "checkpoints",
    "cache",
    "__pycache__",
}
_BLOCKED_SUFFIXES = {
    ".ckpt",
    ".pth",
    ".pt",
    ".onnx",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".parquet",
    ".pickle",
    ".pkl",
    ".bin",
    ".key",
    ".pem",
    ".p12",
    ".pfx",
    ".jks",
}
_RAW_DATA_SUFFIXES = {
    ".csv",
    ".tsv",
    ".xls",
    ".xlsx",
    ".mat",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".parquet",
    ".pickle",
    ".pkl",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
    ".webp",
    ".wav",
}
PUBLIC_MAX_FILE_BYTES = 1_000_000
_MAX_CONFIG_BYTES = 1_000_000
_MAX_DEMO_DATA_BYTES = 250_000
_SMALL_DEMO_PREFIXES = ("examples/demo/", "examples/tiny_dual_task/")
_AUTH_FILENAMES = {".netrc", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
_CONFIG_SUFFIXES = {".toml", ".yaml", ".yml", ".json", ".ini", ".cfg", ".conf"}
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?im)(?:^|[,{])[ \t]*[\"']?"
    r"(?:api[_-]?key|access[_-]?key|secret|token|password|credential|private[_-]?key)"
    r"[\"']?\s*[:=]"
)


def sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a regular file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _normalise_pattern(pattern: str) -> str:
    value = pattern.strip().replace("\\", "/")
    if not value or value.startswith("#"):
        return ""
    candidate = PurePosixPath(value)
    if candidate.is_absolute() or ".." in candidate.parts or ":" in candidate.parts[0]:
        raise SyncError(f"pattern escapes source: {pattern!r}")
    return value[2:] if value.startswith("./") else value


def read_patterns(path: str | Path) -> list[str]:
    """Read newline-delimited glob patterns, ignoring blank lines and comments."""
    return [
        pattern
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if (pattern := _normalise_pattern(line))
    ]


def _matches(path: str, pattern: str) -> bool:
    if pattern in {"**", "**/*"}:
        return True
    if pattern.endswith("/**") and (path == pattern[:-3] or path.startswith(pattern[:-2])):
        return True
    if "/" not in pattern:
        return "/" not in path and fnmatch.fnmatchcase(path, pattern)
    return PurePosixPath(path).match(pattern) or fnmatch.fnmatchcase(path, pattern)


def _is_safe_laser_inv_data_source(path: PurePosixPath) -> bool:
    return (
        len(path.parts) > 2
        and tuple(part.casefold() for part in path.parts[:2]) == ("laser_inv", "data")
        and path.suffix.casefold() == ".py"
    )


def _is_safety_excluded(relative_path: str, candidate: Path) -> bool:
    relative = PurePosixPath(relative_path)
    parts = {part.casefold() for part in relative.parts}
    name = relative.name.casefold()
    blocked_parts = parts & _BLOCKED_PARTS
    if blocked_parts and not (
        blocked_parts == {"data"} and _is_safe_laser_inv_data_source(relative)
    ):
        return True
    suffix = relative.suffix.casefold()
    size = candidate.stat().st_size
    if suffix in _RAW_DATA_SUFFIXES:
        is_small_demo = relative_path.casefold().startswith(_SMALL_DEMO_PREFIXES)
        return not (is_small_demo and size <= _MAX_DEMO_DATA_BYTES)
    if suffix in _BLOCKED_SUFFIXES:
        return True
    if name in _AUTH_FILENAMES:
        return True
    if suffix in _CONFIG_SUFFIXES:
        if size > _MAX_CONFIG_BYTES:
            return True
        try:
            if _CREDENTIAL_ASSIGNMENT.search(candidate.read_text(encoding="utf-8")):
                return True
        except UnicodeDecodeError:
            return True
    return (
        name == ".env"
        or name.endswith(".env")
        or any(token in name for token in ("secret", "token", "credential", "auth"))
    )


def select_files(
    source: str | Path,
    *,
    includes: Iterable[str],
    excludes: Iterable[str],
    max_file_bytes: int | None = None,
) -> list[str]:
    """Select safe regular files below *source* using normalized POSIX paths."""
    _reject_link_components(Path(source).absolute())
    root = Path(source).resolve()
    if not root.is_dir():
        raise SyncError(f"source is not a directory: {root}")
    include_patterns = [_normalise_pattern(pattern) for pattern in includes]
    exclude_patterns = [_normalise_pattern(pattern) for pattern in excludes]
    include_patterns = [pattern for pattern in include_patterns if pattern]
    exclude_patterns = [pattern for pattern in exclude_patterns if pattern]
    if not include_patterns:
        raise SyncError("at least one include pattern is required")

    selected: list[str] = []
    for candidate in sorted(root.rglob("*")):
        _reject_link_components(candidate)
        if not candidate.is_file():
            continue
        try:
            resolved = candidate.resolve(strict=True)
            relative = candidate.relative_to(root).as_posix()
        except (OSError, ValueError) as exc:
            raise SyncError(f"path escapes source: {candidate}") from exc
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise SyncError(f"path escapes source: {relative}") from exc
        if not any(_matches(relative, pattern) for pattern in include_patterns):
            continue
        if max_file_bytes is not None and candidate.stat().st_size > max_file_bytes:
            continue
        is_safe_laser_inv_data_source = _is_safe_laser_inv_data_source(
            PurePosixPath(relative)
        )
        if _is_safety_excluded(relative, candidate) or any(
            _matches(relative, pattern)
            and not (is_safe_laser_inv_data_source and pattern.casefold() == "data/**")
            for pattern in exclude_patterns
        ):
            continue
        selected.append(relative)
    return selected


def write_manifest(
    root: str | Path, relative_paths: Iterable[str], metadata: dict[str, Any]
) -> dict[str, Any]:
    """Write a stable manifest for the supplied destination-relative files."""
    destination = Path(root)
    files = {path: sha256(destination / path) for path in sorted(relative_paths)}
    _validate_files(files)
    payload = {"schema_version": 2, "metadata": metadata, "files": files}
    (destination / "SHA256SUMS.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return payload


def verify_tree(
    source: str | Path, destination: str | Path, manifest: dict[str, Any]
) -> dict[str, list[str]]:
    """Verify managed files only; destination-owned files are outside this report."""
    source_root = Path(source)
    root = Path(destination)
    expected = manifest["files"]
    _validate_files(expected)
    for relative in expected:
        _reject_link_components(root / relative)
        _reject_link_components(source_root / relative)
    actual = {
        relative for relative in expected if (root / relative).is_file()
    }
    expected_paths = set(expected)
    missing = sorted(expected_paths - actual)
    extra = sorted(actual - expected_paths)
    mismatched = sorted(
        path
        for path in expected_paths & actual
        if sha256(root / path) != expected[path]
        or not (source_root / path).is_file()
        or sha256(source_root / path) != expected[path]
    )
    return {"missing": missing, "extra": extra, "mismatched": mismatched}


def _reject_link_components(path: Path) -> None:
    """Reject file/directory symlinks and Windows junctions before resolving paths."""
    for part in (path, *path.parents):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise SyncError("symlink/junction path rejected: path may escape source or destination")


def public_destination_extras(destination: str | Path, manifest: dict[str, Any]) -> list[str]:
    """Audit public-mirror contents, exempting only named administrative paths.

    Remote experiment verification intentionally does not call this: its datasets
    and results are destination-owned. Never follow links or silently suppress a
    directory read failure during a public audit.
    """
    root = Path(destination)
    _reject_link_components(root.absolute())
    expected = manifest["files"]
    _validate_files(expected)
    if not root.exists():
        return []
    expected_paths = {path.casefold() if os.name == "nt" else path for path in expected}
    extras = []
    pending = [root]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            relative = path.relative_to(root).as_posix()
            folded = relative.casefold()
            if folded == ".git":
                continue
            is_link = path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
            if path.is_dir() and not is_link:
                pending.append(path)
            elif folded not in _PROTECTED_FILES and (
                is_link or (folded if os.name == "nt" else relative) not in expected_paths
            ):
                extras.append(relative)
    return sorted(extras)


def _validate_files(files: dict[str, str]) -> None:
    """Validate manifest ownership before allowing any reads or mutations."""
    if not isinstance(files, dict):
        raise SyncError("invalid manifest files")
    folded = set()
    for relative, digest in files.items():
        if not isinstance(relative, str) or not relative:
            raise SyncError("invalid manifest path")
        path = PurePosixPath(relative)
        blocked_parts = {part.casefold() for part in path.parts} & _BLOCKED_PARTS
        if (path.is_absolute() or path.as_posix() != relative or ".." in path.parts
                or any(char in relative for char in '\\:*?"<>|')
                or any(ord(char) < 32 for char in relative)
                or any(part.endswith((".", " ")) for part in path.parts)
                or (blocked_parts and not (
                    blocked_parts == {"data"} and _is_safe_laser_inv_data_source(path)
                ))
                or relative.casefold() in _PROTECTED_FILES):
            raise SyncError("unsafe manifest path")
        if relative.casefold() in folded:
            raise SyncError("case-colliding manifest paths")
        folded.add(relative.casefold())
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise SyncError("invalid manifest digest")
    for relative in folded:
        if any(parent.as_posix() in folded for parent in PurePosixPath(relative).parents):
            raise SyncError("overlapping manifest paths")


def apply_verified_stage(stage: Path, destination: Path, manifest: dict[str, Any]) -> None:
    """Apply a verified managed file set, preserving every unowned path in place.

    Refuse unowned collisions and locally modified managed files. A caught failure
    restores moved managed files; interruption leaves a lock and recovery backup
    for inspection, so subsequent syncs fail closed instead of deleting evidence.
    """
    _reject_link_components(destination)
    _validate_files(manifest["files"])
    report = verify_tree(stage, stage, manifest)
    if any(report.values()):
        raise SyncError("staging verification failed")
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / ".release-sync.lock"
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise SyncError("destination sync lock exists; inspect interrupted/concurrent sync") from exc
    os.close(descriptor)
    backup = None
    recovery_required = False
    try:
        manifest_path = destination / "SHA256SUMS.json"
        _reject_link_components(manifest_path)
        previous = {}
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old.get("schema_version") not in (1, 2) or not isinstance(old.get("metadata"), dict):
                raise SyncError("invalid existing manifest")
            previous = old.get("files")
            _validate_files(previous)
        current = manifest["files"]
        # Preflight the entire transaction before moving even one managed file.
        for relative in sorted(set(previous) | set(current)):
            target = destination / relative
            _reject_link_components(target)
            for parent in target.parents:
                if parent == destination:
                    break
                if parent.exists() and not parent.is_dir():
                    raise SyncError("unmanaged destination parent collision")
            if target.exists():
                if relative not in previous:
                    raise SyncError(f"unmanaged destination collision: {relative}")
                if not target.is_file() or sha256(target) != previous[relative]:
                    raise SyncError(f"destination managed file was modified: {relative}")
        backup = Path(tempfile.mkdtemp(prefix=f".{destination.name}.recovery-", dir=destination.parent))
        saved, installed = [], []
        try:
            changed = sorted(relative for relative in set(previous) | set(current)
                             if previous.get(relative) != current.get(relative)
                             or not (destination / relative).exists())
            for relative in [*changed, "SHA256SUMS.json"]:
                target = destination / relative
                if target.exists():
                    saved_path = backup / "saved" / relative
                    saved_path.parent.mkdir(parents=True, exist_ok=True)
                    target.replace(saved_path)
                    saved.append(relative)
                if relative in current or relative == "SHA256SUMS.json":
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Keep the original stage for post-install verification and rollback.
                    pending = backup / "pending"
                    shutil.copy2(stage / relative, pending)
                    pending.replace(target)
                    installed.append(relative)
            if any(verify_tree(stage, destination, manifest).values()):
                raise SyncError("destination verification failed")
        except BaseException:
            try:
                for relative in reversed(installed):
                    (destination / relative).unlink()
                for relative in reversed(saved):
                    (backup / "saved" / relative).replace(destination / relative)
            except OSError as exc:
                recovery_required = True
                raise SyncError(f"rollback requires inspection: {backup}") from exc
            raise
    finally:
        if not recovery_required:
            if backup is not None:
                shutil.rmtree(backup)
            lock.unlink()


def sync_tree(
    source: str | Path,
    destination: str | Path,
    *,
    includes: Iterable[str],
    excludes: Iterable[str] = (),
    metadata: dict[str, Any] | None = None,
    preserve_destination_paths: Iterable[str] = (),
    max_file_bytes: int | None = None,
) -> dict[str, Any]:
    """Stage and verify a filtered export, then update only manifest-owned files."""
    _reject_link_components(Path(source).absolute())
    _reject_link_components(Path(destination).absolute())
    source_root = Path(source).resolve()
    destination_root = Path(destination).resolve()
    if destination_root == source_root:
        raise SyncError("destination must not be the source authority")
    try:
        source_root.relative_to(destination_root)
    except ValueError:
        pass
    else:
        raise SyncError("destination must not contain the source authority")
    try:
        inside_source = destination_root.relative_to(source_root)
    except ValueError:
        inside_source = None
    if inside_source is not None and (not inside_source.parts or inside_source.parts[0] != "open_source"):
        raise SyncError("destination inside source must be under open_source")
    relative_paths = select_files(
        source_root,
        includes=includes,
        excludes=excludes,
        max_file_bytes=max_file_bytes,
    )
    destination_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(prefix=f".{destination_root.name}.staging-", dir=destination_root.parent)
    )
    try:
        for relative in relative_paths:
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_root / relative, target)
        # All unowned destination files now remain in place automatically.
        if set(preserve_destination_paths) & set(relative_paths):
            raise SyncError("preserved path conflicts with selected source file")
        manifest = write_manifest(stage, relative_paths, metadata or {})
        report = verify_tree(source_root, stage, manifest)
        if any(report.values()):
            raise SyncError(f"verification failed: {json.dumps(report, sort_keys=True)}")
        apply_verified_stage(stage, destination_root, manifest)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    return manifest


def _git(source: Path, *args: str) -> str | None:
    completed = subprocess.run(
        ["git", *args], cwd=source, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def source_git_metadata(source: str | Path) -> dict[str, Any]:
    """Get non-sensitive source Git identity without printing Git command output."""
    root = Path(source).resolve()
    commit = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    status = _git(root, "status", "--porcelain", "--untracked-files=normal")
    dirty_paths = [] if not status else [line[3:] for line in status.splitlines()]
    return {
        "source_commit": commit,
        "source_tree": tree,
        "dirty": bool(status),
        "dirty_paths": dirty_paths,
    }


def _write_json_once(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    _reject_link_components(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def _reconcile_local_baseline(path: Path, existing: dict[str, Any]) -> dict[str, Any]:
    """Interpret legacy dirty provenance through an immutable hash-bound addendum."""
    if not (existing.get("dirty_bootstrap") and existing.get("source_commit")):
        return existing
    corrected = {
        **existing,
        "source_commit": None,
        "source_tree": None,
        "base_commit": existing["source_commit"],
        "base_tree": existing.get("source_tree"),
    }
    record = {
        "schema_version": 1,
        "original_file": "LOCAL_BASELINE.json",
        "original_sha256": sha256(path),
        "reason": "A dirty bootstrap records a base Git revision, not the identity of exported uncommitted bytes. Historical baseline bytes are retained unchanged.",
        "corrected_baseline": corrected,
    }
    stored = _write_json_once(path.with_name("LOCAL_BASELINE_RECONCILIATION.json"), record)
    if stored != record:
        raise SyncError("local baseline reconciliation does not match historical bytes")
    return corrected


def ensure_local_baseline(
    source: str | Path,
    metadata: dict[str, Any],
    *,
    allow_dirty_bootstrap: bool = False,
) -> dict[str, Any]:
    """Write the immutable local baseline, allowing exactly one dirty bootstrap."""
    root = Path(source).resolve()
    if not metadata.get("source_commit") or not metadata.get("source_tree"):
        raise SyncError("local source must be a Git authority with a commit")
    path = root / "artifacts" / "provenance" / "LOCAL_BASELINE.json"
    _reject_link_components(path)
    existing = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    )
    if allow_dirty_bootstrap and existing is not None:
        raise SyncError("--allow-dirty-bootstrap may be used exactly once")
    if metadata["dirty"]:
        provenance_root = path.parent.parent
        provenance_files = (
            {entry.resolve() for entry in provenance_root.rglob("*") if entry.is_file()}
            if provenance_root.exists()
            else set()
        )
        only_uncommitted_baseline = provenance_files == {path.resolve()} and set(
            metadata.get("dirty_paths", [])
        ) <= {"artifacts/", "artifacts/provenance/", "artifacts/provenance/LOCAL_BASELINE.json"}
        permitted_baseline_record = bool(
            existing
            and existing.get("source_commit") == metadata.get("source_commit")
            and not existing.get("dirty_bootstrap")
            and only_uncommitted_baseline
        )
        if not allow_dirty_bootstrap and not permitted_baseline_record:
            raise SyncError("local authority is dirty; commit it or use --allow-dirty-bootstrap")
    if existing is not None:
        return _reconcile_local_baseline(path, existing)
    if metadata["dirty"]:
        payload = {
            "schema_version": 1,
            "source_commit": None,
            "source_tree": None,
            "base_commit": metadata["source_commit"],
            "base_tree": metadata["source_tree"],
            "dirty_bootstrap": True,
        }
    else:
        payload = {
            "schema_version": 1,
            "source_commit": metadata["source_commit"],
            "source_tree": metadata["source_tree"],
            "dirty_bootstrap": False,
        }
    return _write_json_once(path, payload)


def write_remote_baseline(
    remote: str | Path, metadata: dict[str, Any], files: dict[str, str]
) -> dict[str, Any]:
    """Write the immutable copied-file record for a non-Git experiment tree."""
    path = Path(remote) / "artifacts" / "provenance" / "REMOTE_BASELINE.json"
    payload = {
        "schema_version": 1,
        "source_commit": metadata.get("source_commit"),
        "files": dict(sorted(files.items())),
    }
    return _write_json_once(path, payload)


def release_source_metadata(
    metadata: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Describe exported bytes without attributing a dirty tree to HEAD."""
    if metadata["dirty"] and baseline.get("dirty_bootstrap"):
        return {
            "source_commit": None,
            "source_tree": None,
            "base_commit": metadata["source_commit"],
            "base_tree": metadata["source_tree"],
            "dirty_bootstrap": True,
        }
    return {
        "source_commit": metadata["source_commit"],
        "source_tree": metadata["source_tree"],
    }


def patterns_digest(patterns: Iterable[str]) -> str:
    """Hash allowlist semantics independently from file contents."""
    normalized = sorted(_normalise_pattern(pattern) for pattern in patterns)
    return hashlib.sha256(("\n".join(normalized) + "\n").encode("utf-8")).hexdigest()
