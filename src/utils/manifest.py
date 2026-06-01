"""Run manifest helpers for reproducible VCC experiments."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Iterable, Optional


def _run(cmd, cwd: Optional[Path] = None) -> str:
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}"
    if result.returncode != 0:
        return (result.stderr or result.stdout).strip()[:500]
    return result.stdout.strip()


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def _partial_sha256(path: Path, bytes_to_hash: int = 1024 * 1024) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        hasher.update(f.read(bytes_to_hash))
    return f"sha256_first_{bytes_to_hash}_bytes:{hasher.hexdigest()}"


def data_file_summary(paths: Iterable[str], *, include_partial_hash: bool = False) -> list[dict]:
    summaries = []
    for raw in paths:
        path = Path(raw)
        item = {
            "path": str(path),
            "exists": path.exists(),
        }
        if path.exists() and path.is_file():
            stat = path.stat()
            item.update(
                {
                    "size_bytes": stat.st_size,
                    "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                }
            )
            if include_partial_hash:
                item["partial_hash"] = _partial_sha256(path)
        summaries.append(item)
    return summaries


def build_run_manifest(
    *,
    project_root: str | Path = ".",
    data_paths: Iterable[str] = (),
    config: Optional[dict] = None,
    include_partial_hash: bool = False,
) -> dict:
    root = Path(project_root).resolve()
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "cwd": str(Path.cwd()),
        "project_root": str(root),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
        },
        "git": {
            "sha": _run(["git", "rev-parse", "HEAD"], cwd=root),
            "status_short": _run(["git", "status", "--short"], cwd=root),
        },
        "executables": {
            "rocm-smi": shutil.which("rocm-smi"),
            "nvidia-smi": shutil.which("nvidia-smi"),
        },
        "packages": {
            "anndata": _package_version("anndata"),
            "cell-eval": _package_version("cell-eval"),
            "h5py": _package_version("h5py"),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scikit-learn": _package_version("scikit-learn"),
            "scipy": _package_version("scipy"),
            "torch": _package_version("torch"),
            "torch-geometric": _package_version("torch-geometric"),
        },
        "data_files": data_file_summary(data_paths, include_partial_hash=include_partial_hash),
        "config": config or {},
    }
    try:
        import torch

        manifest["torch_runtime"] = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_build": getattr(torch.version, "cuda", None),
            "hip_build": getattr(torch.version, "hip", None),
        }
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            manifest["torch_runtime"].update(
                {
                    "device_name": props.name,
                    "device_total_memory_bytes": props.total_memory,
                }
            )
    except Exception as exc:
        manifest["torch_runtime"] = {"error": f"{type(exc).__name__}: {exc}"}
    return manifest


def write_run_manifest(path: str | Path, manifest: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
