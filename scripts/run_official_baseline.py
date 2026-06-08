"""Run official-pack baseline smoke evaluation with Cell-Eval."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import anndata as ad
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.contracts import (  # noqa: E402
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
    validate_anndata_contract,
)
from src.data.pseudobulk import (  # noqa: E402
    close_backed,
    mean_rows,
    matrix_rows_to_dense_float32,
    read_gene_names,
)
from src.evaluation.metrics import evaluate_perturbations  # noqa: E402
from src.utils.manifest import build_run_manifest, write_run_manifest  # noqa: E402


def _sample_label_rows(
    labels: np.ndarray,
    label: str,
    *,
    max_rows: Optional[int],
    rng: np.random.Generator,
) -> np.ndarray:
    rows = np.where(labels == label)[0]
    if max_rows is not None and max_rows > 0 and rows.size > max_rows:
        rows = rng.choice(rows, size=int(max_rows), replace=False)
    return np.sort(rows)


def compute_train_means(
    train: ad.AnnData,
    *,
    pert_col: str,
    control_col: Optional[str],
    control_label: str,
    chunk_size: int,
    max_train_rows_per_mean: Optional[int],
    seed: int,
) -> dict[str, np.ndarray]:
    """Compute train-only mean baselines without loading the full matrix."""
    rng = np.random.default_rng(seed)
    control_mask = control_mask_for_anndata(
        train,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    control_rows = np.where(control_mask)[0]
    perturbed_rows = np.where(~control_mask)[0]
    all_rows = np.arange(train.n_obs)
    if control_rows.size == 0 or perturbed_rows.size == 0:
        raise ValueError("Training data must contain control and perturbed rows")

    control_mean = mean_rows(
        train.X,
        control_rows,
        train.n_vars,
        chunk_size=chunk_size,
        max_rows=max_train_rows_per_mean,
        rng=rng,
    )
    perturbed_mean = mean_rows(
        train.X,
        perturbed_rows,
        train.n_vars,
        chunk_size=chunk_size,
        max_rows=max_train_rows_per_mean,
        rng=rng,
    )
    train_mean = mean_rows(
        train.X,
        all_rows,
        train.n_vars,
        chunk_size=chunk_size,
        max_rows=max_train_rows_per_mean,
        rng=rng,
    )
    return {
        "control_mean": control_mean,
        "global_perturbed_mean": perturbed_mean,
        "train_cell_mean": train_mean,
        "global_delta_mean": np.maximum(control_mean + (perturbed_mean - control_mean), 0),
    }


def build_validation_slice(
    val: ad.AnnData,
    *,
    pert_col: str,
    control_col: Optional[str],
    control_label: str,
    max_val_targets: int,
    max_cells_per_target: int,
    max_control_cells: int,
    seed: int,
) -> tuple[list[str], Dict[str, np.ndarray], np.ndarray]:
    """Read a tiny official validation slice as ground truth."""
    rng = np.random.default_rng(seed)
    labels = val.obs[pert_col].astype(str).to_numpy()
    targets = sorted(set(labels) - {control_label})[: int(max_val_targets)]
    if not targets:
        raise ValueError("No non-control validation targets found")

    gt_dict: Dict[str, np.ndarray] = {}
    for target in targets:
        rows = _sample_label_rows(
            labels,
            target,
            max_rows=max_cells_per_target,
            rng=rng,
        )
        if rows.size == 0:
            raise ValueError(f"No validation rows for {target!r}")
        gt_dict[target] = matrix_rows_to_dense_float32(val.X, rows)

    control_mask = control_mask_for_anndata(
        val,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    control_rows = np.where(control_mask)[0]
    if control_rows.size == 0:
        raise ValueError("No validation controls found")
    if max_control_cells and control_rows.size > max_control_cells:
        control_rows = rng.choice(control_rows, size=int(max_control_cells), replace=False)
    control_expr = matrix_rows_to_dense_float32(val.X, np.sort(control_rows))
    return targets, gt_dict, control_expr


def predictions_from_means(
    means: dict[str, np.ndarray],
    targets: list[str],
    ground_truth: Dict[str, np.ndarray],
) -> dict[str, Dict[str, np.ndarray]]:
    """Create prediction dictionaries for each simple train-only baseline."""
    baselines = {
        "ControlMean": means["control_mean"],
        "TrainCellMean": means["train_cell_mean"],
        "GlobalDeltaMean": means["global_delta_mean"],
    }
    output: dict[str, Dict[str, np.ndarray]] = {}
    for name, profile in baselines.items():
        pred_dict = {}
        for target in targets:
            n = int(ground_truth[target].shape[0])
            pred_dict[target] = np.tile(profile.reshape(1, -1), (n, 1)).astype(np.float32)
        output[name] = pred_dict
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Official VCC baseline smoke evaluation")
    parser.add_argument("--support_dir", type=Path, default=Path("competition_support_set"))
    parser.add_argument("--output", type=Path, default=Path("results/official_baseline_smoke.json"))
    parser.add_argument("--manifest_output", type=Path, default=Path("results/official_baseline_manifest.json"))
    parser.add_argument("--pert_col", default=DEFAULT_PERT_COL)
    parser.add_argument("--control_col", default=DEFAULT_CONTROL_COL)
    parser.add_argument("--control_label", default=DEFAULT_CONTROL_LABEL)
    parser.add_argument("--max_val_targets", type=int, default=2)
    parser.add_argument("--max_cells_per_target", type=int, default=8)
    parser.add_argument("--max_control_cells", type=int, default=128)
    parser.add_argument("--max_train_rows_per_mean", type=int, default=None,
                        help="Optional row cap for local speed; omit for full train means")
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path = args.support_dir / "competition_train.h5"
    val_path = args.support_dir / "competition_val_template.h5ad"
    gene_path = args.support_dir / "gene_names.csv"
    gene_names = read_gene_names(gene_path)

    train = ad.read_h5ad(train_path, backed="r")
    val = ad.read_h5ad(val_path, backed="r")
    try:
        validate_anndata_contract(
            train,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            expected_gene_names=gene_names,
        )
        validate_anndata_contract(
            val,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            expected_gene_names=gene_names,
        )

        print("[baseline] computing train-only means")
        means = compute_train_means(
            train,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            chunk_size=args.chunk_size,
            max_train_rows_per_mean=args.max_train_rows_per_mean,
            seed=args.seed,
        )
        targets, gt_dict, control_expr = build_validation_slice(
            val,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            max_val_targets=args.max_val_targets,
            max_cells_per_target=args.max_cells_per_target,
            max_control_cells=args.max_control_cells,
            seed=args.seed,
        )

        results = {}
        predictions = predictions_from_means(means, targets, gt_dict)
        for name, pred_dict in predictions.items():
            print(f"[baseline] evaluating {name} with Cell-Eval")
            results[name] = evaluate_perturbations(
                pred_dict,
                gt_dict,
                control_expr,
                gene_names=gene_names,
                evaluator="cell_eval",
                allow_approximate=False,
                pert_col=args.pert_col,
                control_label=args.control_label,
            )

        payload = {
            "targets": targets,
            "n_genes": len(gene_names),
            "max_cells_per_target": args.max_cells_per_target,
            "max_train_rows_per_mean": args.max_train_rows_per_mean,
            "results": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")

        manifest = build_run_manifest(
            project_root=Path(__file__).resolve().parents[1],
            data_paths=[str(train_path), str(val_path), str(gene_path)],
            config={
                "script": "run_official_baseline.py",
                "targets": targets,
                "max_val_targets": args.max_val_targets,
                "max_cells_per_target": args.max_cells_per_target,
                "max_train_rows_per_mean": args.max_train_rows_per_mean,
            },
        )
        write_run_manifest(args.manifest_output, manifest)
        print(json.dumps(payload, indent=2, default=float))
    finally:
        close_backed(train)
        close_backed(val)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
