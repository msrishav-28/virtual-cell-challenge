"""
Metadata-only inspector for the VCC competition_support_set bundle.

This script is deliberately read-only and avoids loading expression matrices.
It inspects HDF5/AnnData metadata, official obs schema, gene order, starter.toml
split semantics, and the ESM2 perturbation-feature archive envelope.
"""

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np


CONTROL_LABEL = "non-targeting"
PERT_COL = "target_gene"
REQUIRED_OBS = ("target_gene", "cell_type", "batch_var")
EXPECTED_FILES = (
    "competition_train.h5",
    "competition_val_template.h5ad",
    "k562_gwps.h5",
    "k562.h5",
    "rpe1.h5",
    "jurkat.h5",
    "hepg2.h5",
)


try:
    import tomllib
except ImportError:  # pragma: no cover - Python <3.11 fallback
    import tomli as tomllib  # type: ignore


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_decode(v) for v in value.tolist()]
    return value


def _read_csv_names(path: Path) -> List[str]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [row for row in csv.reader(f) if row and any(cell.strip() for cell in row)]
    if not rows:
        return []
    if all(len(row) == 1 for row in rows):
        first = rows[0][0].strip().lower()
        start = 1 if first in {"gene", "gene_name", "name", "target_gene"} else 0
        return [row[0].strip() for row in rows[start:] if row[0].strip()]
    header = [cell.strip() for cell in rows[0]]
    for col in ("gene_name", "gene", "target_gene", "name"):
        if col in header:
            idx = header.index(col)
            return [row[idx].strip() for row in rows[1:] if len(row) > idx and row[idx].strip()]
    return []


def _dataset_preview(dataset, limit: int = 5) -> List[Any]:
    n = int(dataset.shape[0]) if dataset.shape else 0
    if n == 0:
        return []
    return [_decode(v) for v in dataset[: min(limit, n)]]


def _read_obs_column(group) -> Optional[Dict[str, Any]]:
    if isinstance(group, h5py.Group) and {"categories", "codes"} <= set(group.keys()):
        categories = [_decode(v) for v in group["categories"][:]]
        codes = group["codes"][:]
        valid_codes = codes[codes >= 0]
        counts = np.bincount(valid_codes, minlength=len(categories)) if valid_codes.size else []
        count_map = {str(cat): int(counts[i]) for i, cat in enumerate(categories)}
        return {
            "encoding": "categorical",
            "n_categories": len(categories),
            "categories_preview": categories[:10],
            "contains_control": CONTROL_LABEL in set(map(str, categories)),
            "control_count": int(count_map.get(CONTROL_LABEL, 0)),
            "top_counts": sorted(count_map.items(), key=lambda kv: kv[1], reverse=True)[:10],
        }
    if isinstance(group, h5py.Dataset):
        values = [_decode(v) for v in group[:]]
        unique, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
        count_map = {str(k): int(v) for k, v in zip(unique, counts)}
        return {
            "encoding": "array",
            "n_categories": len(unique),
            "categories_preview": [str(v) for v in unique[:10]],
            "contains_control": CONTROL_LABEL in count_map,
            "control_count": int(count_map.get(CONTROL_LABEL, 0)),
            "top_counts": sorted(count_map.items(), key=lambda kv: kv[1], reverse=True)[:10],
        }
    return None


def inspect_h5ad_like(
    path: Path,
    expected_genes: Optional[List[str]],
    *,
    include_all_obs: bool = False,
) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
        "errors": [],
        "warnings": [],
    }
    if not path.exists():
        info["errors"].append("missing file")
        return info

    with h5py.File(path, "r") as f:
        x = f.get("X")
        if isinstance(x, h5py.Dataset):
            info["x"] = {
                "storage": "dense",
                "shape": [int(v) for v in x.shape],
                "dtype": str(x.dtype),
                "encoding_type": _decode(x.attrs.get("encoding-type")),
            }
        elif isinstance(x, h5py.Group):
            shape = _decode(x.attrs.get("shape", []))
            info["x"] = {
                "storage": _decode(x.attrs.get("encoding-type", "group")),
                "shape": [int(v) for v in shape],
                "nnz": int(x["data"].shape[0]) if "data" in x else None,
                "data_dtype": str(x["data"].dtype) if "data" in x else None,
            }
        else:
            info["errors"].append("missing X")

        obs = f.get("obs")
        if not isinstance(obs, h5py.Group):
            info["errors"].append("missing obs group")
            info["obs_columns"] = []
        else:
            obs_cols = sorted(obs.keys())
            info["obs_columns"] = obs_cols
            missing_obs = [col for col in REQUIRED_OBS if col not in obs_cols]
            if missing_obs:
                info["errors"].append(f"missing required obs columns: {missing_obs}")
            detail_cols = [col for col in REQUIRED_OBS if col in obs_cols]
            if include_all_obs:
                detail_cols = [col for col in obs_cols if col != "_index"]
            info["extra_obs_columns"] = [
                col for col in obs_cols if col not in set(REQUIRED_OBS) | {"_index"}
            ]
            info["obs"] = {col: _read_obs_column(obs[col]) for col in detail_cols}

        var = f.get("var")
        if not isinstance(var, h5py.Group) or "_index" not in var:
            info["errors"].append("missing var/_index")
        else:
            genes = [_decode(v) for v in var["_index"][:]]
            info["n_genes"] = len(genes)
            info["gene_preview"] = {
                "first": genes[:5],
                "last": genes[-5:],
            }
            info["genes_unique"] = len(set(genes)) == len(genes)
            if expected_genes is not None:
                info["gene_order_matches_gene_names_csv"] = genes == expected_genes
                if genes != expected_genes:
                    first_bad = next(
                        (i for i, (a, b) in enumerate(zip(genes, expected_genes)) if a != b),
                        None,
                    )
                    info["errors"].append(
                        f"gene order differs from gene_names.csv at index {first_bad}"
                    )
    return info


def inspect_esm2(path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
        "errors": [],
    }
    if not path.exists():
        info["errors"].append("missing file")
        return info
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            tensor_entries = [
                name for name in names
                if name.startswith("archive/data/") and name.rsplit("/", 1)[-1].isdigit()
            ]
            info.update(
                {
                    "archive_entries": len(names),
                    "tensor_entry_count": len(tensor_entries),
                    "entry_preview": names[:10],
                }
            )
    except zipfile.BadZipFile:
        info["errors"].append("not a torch zip archive")
    return info


def inspect_starter(path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "errors": [],
        "warnings": [],
    }
    if not path.exists():
        info["errors"].append("missing file")
        return info
    with path.open("rb") as f:
        data = tomllib.load(f)
    info["data"] = data
    zeroshot = data.get("zeroshot", {})
    hepg2_role = zeroshot.get("replogle_h1.hepg2")
    info["hepg2_role"] = hepg2_role
    if hepg2_role != "test":
        info["errors"].append("starter.toml does not mark replogle_h1.hepg2 as test")
    return info


def build_report(support_dir: Path, *, include_all_obs: bool = False) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "support_dir": str(support_dir),
        "errors": [],
        "warnings": [],
        "official_defaults": {
            "pert_col": PERT_COL,
            "control_label": CONTROL_LABEL,
            "required_obs": list(REQUIRED_OBS),
        },
    }

    gene_path = support_dir / "gene_names.csv"
    expected_genes = _read_csv_names(gene_path) if gene_path.exists() else None
    report["gene_names_csv"] = {
        "path": str(gene_path),
        "exists": gene_path.exists(),
        "n_genes": len(expected_genes or []),
        "unique": len(set(expected_genes or [])) == len(expected_genes or []),
        "preview": {
            "first": (expected_genes or [])[:5],
            "last": (expected_genes or [])[-5:],
        },
    }
    if expected_genes is None:
        report["errors"].append("gene_names.csv is missing")
    elif len(expected_genes) != 18080:
        report["errors"].append(f"gene_names.csv has {len(expected_genes)} genes, expected 18080")

    files = {
        name: inspect_h5ad_like(
            support_dir / name,
            expected_genes,
            include_all_obs=include_all_obs,
        )
        for name in EXPECTED_FILES
    }
    report["files"] = files
    for name, info in files.items():
        for err in info.get("errors", []):
            report["errors"].append(f"{name}: {err}")

    starter = inspect_starter(support_dir / "starter.toml")
    report["starter_toml"] = starter
    for err in starter.get("errors", []):
        report["errors"].append(f"starter.toml: {err}")

    report["esm2_pert_features"] = inspect_esm2(support_dir / "ESM2_pert_features.pt")
    for err in report["esm2_pert_features"].get("errors", []):
        report["warnings"].append(f"ESM2_pert_features.pt: {err}")

    train_target_col = files.get("competition_train.h5", {}).get("obs", {}).get(PERT_COL, {})
    val_target_col = files.get("competition_val_template.h5ad", {}).get("obs", {}).get(PERT_COL, {})
    if train_target_col and val_target_col:
        train_cats = _target_categories_from_file(support_dir / "competition_train.h5")
        val_cats = _target_categories_from_file(support_dir / "competition_val_template.h5ad")
        overlap = sorted(train_cats & val_cats)
        report["train_val_target_overlap"] = overlap
        if overlap != [CONTROL_LABEL]:
            report["errors"].append(
                "competition_train and validation template target overlap is not control-only"
            )

    return report


def _target_categories_from_file(path: Path) -> set:
    with h5py.File(path, "r") as f:
        target = f["obs"][PERT_COL]
        if isinstance(target, h5py.Group) and "categories" in target:
            return {str(_decode(v)) for v in target["categories"][:]}
        if isinstance(target, h5py.Dataset):
            return {str(_decode(v)) for v in target[:]}
    return set()


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect VCC competition support pack metadata")
    parser.add_argument("--support_dir", type=Path, default=Path("competition_support_set"))
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional JSON output path. Stdout is always printed.")
    parser.add_argument("--allow_errors", action="store_true",
                        help="Exit zero even if metadata contract errors are found")
    parser.add_argument("--include_all_obs", action="store_true",
                        help="Include summaries for every obs column, not just official fields")
    args = parser.parse_args()

    report = build_report(args.support_dir, include_all_obs=args.include_all_obs)
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if report["errors"] and not args.allow_errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
