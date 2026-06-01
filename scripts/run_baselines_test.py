"""
Baseline evaluation script for the Virtual Cell Challenge.

Tests all statistical baselines on mock (or real) data and reports
metrics in a formatted table. Establishes the performance floor
that deep learning models must exceed.

Usage:
    python -m scripts.run_baselines_test
    python scripts/run_baselines_test.py --data_path data/raw/train.h5ad
"""

import sys
import os
import json
import argparse
import numpy as np

# Add project root to path for direct script execution
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.baseline import (
    CellMeanBaseline,
    PerturbationSpecificBaseline,
    KNNPerturbationPredictor,
    LinearRegressionBaseline,
)
from src.evaluation.metrics import (
    compute_mae, compute_des, compute_pds, compute_overall_score, evaluate_perturbations
)
from src.data.mock_data import generate_mock_anndata
from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
    make_perturbation_split,
    mask_for_perturbations,
    validate_anndata_contract,
)


def _table_metrics(res):
    """Return printable metrics for approximate results; keep Cell-Eval raw output intact."""
    if "global" in res:
        metrics = dict(res["global"])
        metrics["overall_score"] = res.get("overall_score")
        return metrics
    return {
        "mae": float("nan"),
        "des": float("nan"),
        "pds": float("nan"),
        "overall_score": float("nan"),
        "source": res.get("source", "cell_eval"),
        "agg_results": res.get("agg_results"),
    }


def run_baseline_evaluation(adata, n_cells_pred=50, allow_approx_metrics=False,
                            include_random_knn=False,
                            pert_col=DEFAULT_PERT_COL,
                            control_col=DEFAULT_CONTROL_COL,
                            control_label=DEFAULT_CONTROL_LABEL):
    """
    Evaluate all baselines on the given AnnData.
    
    Returns dict of {model_name: {metric: value}}
    """
    results = {}
    
    # Separate control and perturbation info
    control_mask = control_mask_for_anndata(
        adata,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    control_X = adata[control_mask].X
    if hasattr(control_X, 'toarray'):
        control_X = control_X.toarray()
    control_expr = np.array(control_X)
    
    split = make_perturbation_split(
        adata,
        val_split=0.2,
        seed=42,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    test_perts = sorted(split.val_perturbations)
    
    if len(test_perts) == 0:
        print("[Error] No perturbations found in data")
        return results
    
    # Build ground truth dict
    gt_dict = {}
    for pert in test_perts:
        pert_cells = adata[adata.obs[pert_col].astype(str) == pert]
        X = pert_cells.X
        if hasattr(X, 'toarray'):
            X = X.toarray()
        gt_dict[pert] = np.array(X)
    
    train_mask = mask_for_perturbations(
        adata,
        split.train_perturbations,
        include_control=True,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    train_adata = adata[train_mask].copy()

    # ==========================================
    # 1. CellMean Baseline
    # ==========================================
    print("\n--- CellMean Baseline ---")
    model = CellMeanBaseline()
    model.fit(train_adata)
    
    pred_dict = {}
    for pert in test_perts:
        n = min(n_cells_pred, gt_dict[pert].shape[0])
        pred = model.predict([pert], n_cells_per_perturbation=n)
        pred_dict[pert] = pred
    
    res = evaluate_perturbations(
        pred_dict,
        gt_dict,
        control_expr,
        gene_names=list(adata.var_names),
        evaluator="cell_eval",
        allow_approximate=allow_approx_metrics,
        pert_col=pert_col,
        control_label=control_label,
    )
    results['CellMean'] = _table_metrics(res)
    
    # ==========================================
    # 2. Perturbation-Specific Baseline
    # ==========================================
    print("\n--- PerturbationSpecific Baseline ---")
    model = PerturbationSpecificBaseline()
    model.fit(train_adata, pert_col=pert_col, control_col=control_col, control_label=control_label)
    
    pred_dict = {}
    for pert in test_perts:
        n = min(n_cells_pred, gt_dict[pert].shape[0])
        pred = model.predict([pert], n_cells_per_perturbation=n)
        pred_dict[pert] = pred
    
    res = evaluate_perturbations(
        pred_dict,
        gt_dict,
        control_expr,
        gene_names=list(adata.var_names),
        evaluator="cell_eval",
        allow_approximate=allow_approx_metrics,
        pert_col=pert_col,
        control_label=control_label,
    )
    results['PertSpecific'] = _table_metrics(res)
    
    # ==========================================
    # 3. KNN Baseline
    # ==========================================
    if include_random_knn:
        print("\n--- KNN Baseline (random diagnostic features) ---")
        model = KNNPerturbationPredictor(k=3)

        rng = np.random.RandomState(42)
        feature_perts = sorted(set(split.train_perturbations) | set(split.val_perturbations))
        external_feats = {p: rng.rand(32) for p in feature_perts}
        train_external_feats = {p: external_feats[p] for p in split.train_perturbations}
        model.fit(
            train_adata,
            train_external_feats,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )

        pred_dict = {}
        for pert in test_perts:
            n = min(n_cells_pred, gt_dict[pert].shape[0])
            query = external_feats[pert].reshape(1, -1)
            pred = model.predict(query, n_cells_per_perturbation=n)
            pred_dict[pert] = pred

        res = evaluate_perturbations(
            pred_dict,
            gt_dict,
            control_expr,
            gene_names=list(adata.var_names),
            evaluator="cell_eval",
            allow_approximate=allow_approx_metrics,
            pert_col=pert_col,
            control_label=control_label,
        )
        results['KNN'] = _table_metrics(res)
    else:
        print("\n--- KNN Baseline skipped: no real external feature file provided ---")
    
    # ==========================================
    # 4. Linear Regression Baseline
    # ==========================================
    print("\n--- LinearRegression Baseline ---")
    model = LinearRegressionBaseline(alpha=1.0)
    model.fit(train_adata, pert_col=pert_col, control_col=control_col, control_label=control_label)
    
    pred_dict = {}
    for pert in test_perts:
        n = min(n_cells_pred, gt_dict[pert].shape[0])
        pred = model.predict([pert], n_cells_per_perturbation=n)
        pred_dict[pert] = pred
    
    res = evaluate_perturbations(
        pred_dict,
        gt_dict,
        control_expr,
        gene_names=list(adata.var_names),
        evaluator="cell_eval",
        allow_approximate=allow_approx_metrics,
        pert_col=pert_col,
        control_label=control_label,
    )
    results['LinearReg'] = _table_metrics(res)
    
    return results


def print_results_table(results):
    """Print a formatted comparison table."""
    print(f"\n{'='*70}")
    print(f"  BASELINE COMPARISON TABLE")
    print(f"{'='*70}")
    print(f"  {'Model':<20} {'MAE':>8} {'DES':>8} {'PDS':>8} {'Overall':>10}")
    print(f"  {'-'*54}")
    
    for name, metrics in results.items():
        print(f"  {name:<20} {metrics['mae']:>8.4f} {metrics['des']:>8.4f} "
              f"{metrics['pds']:>8.4f} {metrics['overall_score']:>10.4f}")
    
    print(f"  {'-'*54}")
    print(f"  {'Baseline (ref)':<20} {'0.2640':>8} {'0.1050':>8} "
          f"{'0.5140':>8} {'0.0000':>10}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="VCC Baseline Evaluation")
    parser.add_argument('--data_path', type=str, default=None,
                        help="Path to .h5ad file")
    parser.add_argument('--use_mock_data', action='store_true',
                        help="Explicitly opt into generated mock data for smoke tests")
    parser.add_argument('--pert_col', type=str, default=DEFAULT_PERT_COL,
                        help="obs column containing perturbation/target labels")
    parser.add_argument('--control_col', type=str, default=DEFAULT_CONTROL_COL,
                        help="Optional obs boolean control column for legacy data")
    parser.add_argument('--control_label', type=str, default=DEFAULT_CONTROL_LABEL,
                        help="Control perturbation label")
    parser.add_argument('--allow_approx_metrics', action='store_true',
                        help="Use non-official local metrics when Cell-Eval is unavailable")
    parser.add_argument('--include_random_knn', action='store_true',
                        help="Diagnostic only: run KNN with random placeholder features")
    parser.add_argument('--n_cells', type=int, default=800, help="Mock data cells")
    parser.add_argument('--n_genes', type=int, default=500, help="Mock data genes")
    parser.add_argument('--n_perts', type=int, default=15, help="Mock data perturbations")
    parser.add_argument('--save_results', type=str, default='results/baseline_results.json')
    args = parser.parse_args()
    
    # Load or generate data
    if args.data_path and os.path.exists(args.data_path):
        import anndata as ad
        print(f"Loading data from {args.data_path}...")
        adata = ad.read_h5ad(args.data_path)
    elif args.use_mock_data:
        print("Generating mock data for baseline testing...")
        adata = generate_mock_anndata(
            n_cells=args.n_cells,
            n_genes=args.n_genes,
            n_perturbations=args.n_perts,
        )
    else:
        raise ValueError("Provide --data_path or explicitly pass --use_mock_data for a smoke test")
    validate_anndata_contract(
        adata,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    
    print(f"Data: {adata.shape[0]} cells x {adata.shape[1]} genes")
    print(f"Perturbations: {adata.obs[args.pert_col].nunique()}")
    
    # Run evaluation
    results = run_baseline_evaluation(
        adata,
        allow_approx_metrics=args.allow_approx_metrics,
        include_random_knn=args.include_random_knn,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    
    # Print table
    print_results_table(results)
    
    # Save results
    if args.save_results:
        os.makedirs(os.path.dirname(args.save_results), exist_ok=True)
        with open(args.save_results, 'w') as f:
            json.dump(results, f, indent=2, default=float)
        print(f"Results saved to {args.save_results}")
    
    print("[SUCCESS] All baselines evaluated successfully.")


if __name__ == '__main__':
    main()
