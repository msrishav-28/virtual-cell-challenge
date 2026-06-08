"""
Read-only local readiness check for the VCC project.

This script does not train, preprocess full data, generate submissions, or write
artifacts. It reports local dependency/GPU status and obvious cloud migration
risks for an RTX 3050 laptop / later ROCm cloud workflow.
"""

import argparse
import importlib
from importlib import metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


CRITICAL_IMPORTS = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "anndata",
    "scanpy",
    "h5py",
    "torch",
    "cell_eval",
    "torch_geometric",
]


DISTRIBUTION_NAMES = {
    "sklearn": "scikit-learn",
    "cell_eval": "cell-eval",
    "torch_geometric": "torch-geometric",
}


CLI_HELP_TARGETS = [
    ["-m", "src.training.train", "--help"],
    ["-m", "src.training.finetune", "--help"],
    ["-m", "src.training.hyperparam_search", "--help"],
    ["scripts/run_baselines_test.py", "--help"],
    ["scripts/generate_submission.py", "--help"],
    ["scripts/run_full_pipeline.py", "--help"],
    ["scripts/inspect_competition_pack.py", "--help"],
    ["scripts/write_run_manifest.py", "--help"],
    ["scripts/evaluate_vcc_predictions.py", "--help"],
    ["scripts/run_official_baseline.py", "--help"],
    ["scripts/smoke_gpu.py", "--help"],
    ["scripts/train_pseudobulk_mlp.py", "--help"],
]


def check_import(name: str) -> str:
    if name == "torch":
        info = torch_probe()
        if "error" in info:
            return f"missing/error: {info['error']}"
        suffix = "; import warning: NumPy ABI" if info.get("numpy_abi_warning") else ""
        return f"ok ({info.get('torch_version', 'unknown')}{suffix})"
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return f"missing/error: {type(exc).__name__}: {exc}"
    try:
        version = metadata.version(DISTRIBUTION_NAMES.get(name, name))
    except metadata.PackageNotFoundError:
        version = getattr(module, "__version__", "unknown")
    return f"ok ({version})"


def torch_probe() -> dict:
    code = r"""
import json
try:
    import torch
    info = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
    }
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["vram_gb"] = props.total_memory / (1024 ** 3)
    print(json.dumps(info))
except Exception as exc:
    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    stdout = result.stdout.strip()
    try:
        info = json.loads(stdout.splitlines()[-1]) if stdout else {}
    except (IndexError, json.JSONDecodeError):
        info = {"error": "torch probe did not return parseable JSON"}
    stderr = result.stderr or ""
    if "A module that was compiled using NumPy 1.x" in stderr or "_ARRAY_API not found" in stderr:
        info["numpy_abi_warning"] = True
    if result.returncode != 0 and "error" not in info:
        info["error"] = stderr.strip()[:300] or f"exit {result.returncode}"
    return info


def torch_status() -> list[str]:
    info = torch_probe()
    if "error" in info:
        return [f"torch unavailable: {info['error']}"]

    lines = [
        f"torch: {info.get('torch_version', 'unknown')}",
        f"cuda available: {info.get('cuda_available', False)}",
    ]
    if info.get("hip_version"):
        lines.append(f"torch hip: {info.get('hip_version')}")
    if info.get("cuda_version"):
        lines.append(f"torch cuda build: {info.get('cuda_version')}")
    if info.get("numpy_abi_warning"):
        lines.append("risk: torch emitted a NumPy ABI warning on import")
    if info.get("cuda_available"):
        lines.append(f"gpu: {info.get('gpu_name', 'unknown')}")
        total_gb = float(info.get("vram_gb", 0))
        lines.append(f"vram: {total_gb:.2f} GB")
        if total_gb <= 4.5:
            lines.append("risk: local GPU VRAM is smoke-test only; use batch size 1-4")
    return lines


def run_cli_help(target: list[str]) -> str:
    cmd = [sys.executable, *target]
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}"
    return "ok" if result.returncode == 0 else f"exit {result.returncode}: {result.stderr.strip()[:300]}"


def main():
    parser = argparse.ArgumentParser(description="Read-only local readiness check")
    parser.add_argument("--skip_cli_help", action="store_true")
    args = parser.parse_args()

    print("LOCAL MACHINE COMPATIBILITY")
    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")
    print(f"py launcher: {shutil.which('py') or 'not found'}")
    print(f"python exe: {sys.executable}")

    print("\nIMPORT AND DEPENDENCY STATUS")
    for name in CRITICAL_IMPORTS:
        print(f"{name}: {check_import(name)}")

    print("\nGPU FINDINGS")
    for line in torch_status():
        print(line)
    print(f"rocm-smi: {shutil.which('rocm-smi') or 'not found'}")
    print(f"nvidia-smi: {shutil.which('nvidia-smi') or 'not found'}")

    print("\nCLI HELP CHECKS")
    if args.skip_cli_help:
        print("skipped by flag")
    else:
        for target in CLI_HELP_TARGETS:
            print(f"{' '.join(target)}: {run_cli_help(target)}")

    print("\nMEMORY RISKS")
    print("avoid full AnnData dense conversion on 16GB RAM")
    print("avoid GNN attention on full gene set with 4GB VRAM")
    print("avoid HPO/full training locally")

    support_dir = PROJECT_ROOT / "competition_support_set"
    print("\nCOMPETITION PACK")
    if support_dir.exists():
        for name in ["competition_train.h5", "competition_val_template.h5ad", "gene_names.csv", "starter.toml"]:
            path = support_dir / name
            status = "present" if path.exists() else "missing"
            size = f", {path.stat().st_size / (1024 ** 3):.2f} GiB" if path.exists() and path.is_file() else ""
            print(f"{name}: {status}{size}")
    else:
        print("competition_support_set: not found")

    print("\nCLOUD MIGRATION RISKS")
    print("torch.cuda usage must be checked under ROCm")
    print("torch-geometric wheels may need ROCm-compatible install")
    print("AMP code is CUDA-oriented; validate on AMD before cloud training")
    print("do not assume nvidia-smi on AMD Developer Cloud")


if __name__ == "__main__":
    main()
