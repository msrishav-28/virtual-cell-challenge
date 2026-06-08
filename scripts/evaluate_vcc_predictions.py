"""Evaluate VCC prediction AnnData files or dictionaries with Cell-Eval."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import anndata as ad
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.contracts import (  # noqa: E402
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
    read_name_list,
    validate_anndata_contract,
)
from src.data.pseudobulk import close_backed, matrix_rows_to_dense_float32  # noqa: E402
from src.evaluation.metrics import evaluate_perturbations  # noqa: E402


def _select_rows(
    labels: np.ndarray,
    target: str,
    *,
    max_cells_per_target: Optional[int],
    rng: np.random.Generator,
) -> np.ndarray:
    rows = np.where(labels == target)[0]
    if max_cells_per_target is not None and max_cells_per_target > 0 and rows.size > max_cells_per_target:
        rows = rng.choice(rows, size=int(max_cells_per_target), replace=False)
    return np.sort(rows)


def prediction_truth_dicts_from_anndata(
    prediction: ad.AnnData,
    truth: ad.AnnData,
    *,
    pert_col: str = DEFAULT_PERT_COL,
    control_col: Optional[str] = DEFAULT_CONTROL_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
    targets: Optional[Sequence[str]] = None,
    max_targets: Optional[int] = None,
    max_cells_per_target: Optional[int] = None,
    max_control_cells: int = 256,
    seed: int = 42,
) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Build matched prediction/ground-truth dictionaries for Cell-Eval."""
    rng = np.random.default_rng(seed)
    pred_labels = prediction.obs[pert_col].astype(str).to_numpy()
    truth_labels = truth.obs[pert_col].astype(str).to_numpy()

    if targets is None:
        targets = sorted(set(truth_labels) - {control_label})
    else:
        targets = sorted(map(str, targets))
    if max_targets is not None and max_targets > 0:
        targets = list(targets)[: int(max_targets)]

    pred_dict: Dict[str, np.ndarray] = {}
    truth_dict: Dict[str, np.ndarray] = {}
    for target in targets:
        pred_rows = _select_rows(
            pred_labels,
            target,
            max_cells_per_target=max_cells_per_target,
            rng=rng,
        )
        truth_rows = _select_rows(
            truth_labels,
            target,
            max_cells_per_target=max_cells_per_target,
            rng=rng,
        )
        n = min(pred_rows.size, truth_rows.size)
        if n == 0:
            raise ValueError(f"No matched rows for target {target!r}")
        pred_dict[target] = matrix_rows_to_dense_float32(prediction.X, pred_rows[:n])
        truth_dict[target] = matrix_rows_to_dense_float32(truth.X, truth_rows[:n])

    control_mask = control_mask_for_anndata(
        truth,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    control_rows = np.where(control_mask)[0]
    if control_rows.size == 0:
        raise ValueError("No control rows found in truth AnnData")
    if max_control_cells and control_rows.size > max_control_cells:
        control_rows = rng.choice(control_rows, size=int(max_control_cells), replace=False)
    control_expr = matrix_rows_to_dense_float32(truth.X, np.sort(control_rows))
    return pred_dict, truth_dict, control_expr


def evaluate_anndata_pair(
    prediction: ad.AnnData,
    truth: ad.AnnData,
    *,
    gene_names: Optional[Sequence[str]] = None,
    output: Optional[str | Path] = None,
    **kwargs,
) -> dict:
    """Evaluate two AnnData objects with official Cell-Eval."""
    pred_dict, truth_dict, control_expr = prediction_truth_dicts_from_anndata(
        prediction,
        truth,
        **kwargs,
    )
    results = evaluate_perturbations(
        pred_dict,
        truth_dict,
        control_expr,
        gene_names=gene_names or list(map(str, truth.var_names)),
        evaluator="cell_eval",
        allow_approximate=False,
        pert_col=kwargs.get("pert_col", DEFAULT_PERT_COL),
        control_label=kwargs.get("control_label", DEFAULT_CONTROL_LABEL),
    )
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8")
    return results


def run_cell_eval_self_test(output: Optional[str | Path] = None) -> dict:
    """Run a deterministic tiny Cell-Eval check without generated biology claims."""
    gene_names = ["gene_a", "gene_b", "gene_c", "gene_d"]
    control = np.asarray([[0.0, 1.0, 2.0, 3.0], [0.1, 1.1, 2.1, 3.1]], dtype=np.float32)
    truth = {
        "target_a": np.asarray([[0.2, 1.0, 2.5, 3.0], [0.3, 1.1, 2.4, 3.2]], dtype=np.float32)
    }
    pred = {
        "target_a": np.asarray([[0.2, 1.0, 2.4, 3.0], [0.2, 1.2, 2.3, 3.2]], dtype=np.float32)
    }
    results = evaluate_perturbations(
        pred,
        truth,
        control,
        gene_names=gene_names,
        evaluator="cell_eval",
        allow_approximate=False,
        pert_col=DEFAULT_PERT_COL,
        control_label=DEFAULT_CONTROL_LABEL,
    )
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate VCC predictions with Cell-Eval")
    parser.add_argument("--prediction", type=Path, default=None,
                        help="Prediction .h5ad/.h5 file")
    parser.add_argument("--truth", type=Path, default=None,
                        help="Ground-truth .h5ad/.h5 file")
    parser.add_argument("--expected_genes_path", type=Path, default=None)
    parser.add_argument("--targets_path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/cell_eval_results.json"))
    parser.add_argument("--pert_col", default=DEFAULT_PERT_COL)
    parser.add_argument("--control_col", default=DEFAULT_CONTROL_COL)
    parser.add_argument("--control_label", default=DEFAULT_CONTROL_LABEL)
    parser.add_argument("--max_targets", type=int, default=None)
    parser.add_argument("--max_cells_per_target", type=int, default=None)
    parser.add_argument("--max_control_cells", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true",
                        help="Run a deterministic tiny-array Cell-Eval check")
    args = parser.parse_args()

    if args.self_test:
        results = run_cell_eval_self_test(args.output)
        print(json.dumps(results, indent=2, default=float))
        return 0

    if args.prediction is None or args.truth is None:
        raise ValueError("Provide --prediction and --truth, or pass --self_test")

    expected_genes = read_name_list(str(args.expected_genes_path)) if args.expected_genes_path else None
    targets = read_name_list(str(args.targets_path)) if args.targets_path else None
    prediction = ad.read_h5ad(args.prediction, backed="r")
    truth = ad.read_h5ad(args.truth, backed="r")
    try:
        validate_anndata_contract(
            prediction,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            expected_gene_names=expected_genes,
            require_controls=False,
        )
        validate_anndata_contract(
            truth,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            expected_gene_names=expected_genes,
        )
        results = evaluate_anndata_pair(
            prediction,
            truth,
            gene_names=expected_genes or list(map(str, truth.var_names)),
            output=args.output,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            targets=targets,
            max_targets=args.max_targets,
            max_cells_per_target=args.max_cells_per_target,
            max_control_cells=args.max_control_cells,
            seed=args.seed,
        )
        print(json.dumps(results, indent=2, default=float))
    finally:
        close_backed(prediction)
        close_backed(truth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
