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


def run_baseline_evaluation(adata, n_cells_pred=50):
    """
    Evaluate all baselines on the given AnnData.
    
    Returns dict of {model_name: {metric: value}}
    """
    results = {}
    
    # Separate control and perturbation info
    control_mask = adata.obs['is_control'].values.astype(bool)
    control_X = adata[control_mask].X
    if hasattr(control_X, 'toarray'):
        control_X = control_X.toarray()
    control_expr = np.array(control_X)
    
    test_perts = sorted([p for p in adata.obs['perturbation'].unique() if p != 'CONTROL'])
    
    if len(test_perts) == 0:
        print("[Error] No perturbations found in data")
        return results
    
    # Build ground truth dict
    gt_dict = {}
    for pert in test_perts:
        pert_cells = adata[adata.obs['perturbation'] == pert]
        X = pert_cells.X
        if hasattr(X, 'toarray'):
            X = X.toarray()
        gt_dict[pert] = np.array(X)
    
    # ==========================================
    # 1. CellMean Baseline
    # ==========================================
    print("\n--- CellMean Baseline ---")
    model = CellMeanBaseline()
    model.fit(adata)
    
    pred_dict = {}
    for pert in test_perts:
        n = min(n_cells_pred, gt_dict[pert].shape[0])
        pred = model.predict([pert], n_cells_per_perturbation=n)
        pred_dict[pert] = pred
    
    res = evaluate_perturbations(pred_dict, gt_dict, control_expr)
    results['CellMean'] = res['global']
    results['CellMean']['overall_score'] = res['overall_score']
    
    # ==========================================
    # 2. Perturbation-Specific Baseline
    # ==========================================
    print("\n--- PerturbationSpecific Baseline ---")
    model = PerturbationSpecificBaseline()
    model.fit(adata)
    
    pred_dict = {}
    for pert in test_perts:
        n = min(n_cells_pred, gt_dict[pert].shape[0])
        pred = model.predict([pert], n_cells_per_perturbation=n)
        pred_dict[pert] = pred
    
    res = evaluate_perturbations(pred_dict, gt_dict, control_expr)
    results['PertSpecific'] = res['global']
    results['PertSpecific']['overall_score'] = res['overall_score']
    
    # ==========================================
    # 3. KNN Baseline
    # ==========================================
    print("\n--- KNN Baseline ---")
    model = KNNPerturbationPredictor(k=3)
    
    # Mock external features (random — in production: GO terms, gene2vec, etc.)
    rng = np.random.RandomState(42)
    external_feats = {p: rng.rand(32) for p in test_perts}
    model.fit(adata, external_feats)
    
    pred_dict = {}
    for pert in test_perts:
        n = min(n_cells_pred, gt_dict[pert].shape[0])
        query = external_feats[pert].reshape(1, -1)
        pred = model.predict(query, n_cells_per_perturbation=n)
        pred_dict[pert] = pred
    
    res = evaluate_perturbations(pred_dict, gt_dict, control_expr)
    results['KNN'] = res['global']
    results['KNN']['overall_score'] = res['overall_score']
    
    # ==========================================
    # 4. Linear Regression Baseline
    # ==========================================
    print("\n--- LinearRegression Baseline ---")
    model = LinearRegressionBaseline(alpha=1.0)
    model.fit(adata)
    
    pred_dict = {}
    for pert in test_perts:
        n = min(n_cells_pred, gt_dict[pert].shape[0])
        pred = model.predict([pert], n_cells_per_perturbation=n)
        pred_dict[pert] = pred
    
    res = evaluate_perturbations(pred_dict, gt_dict, control_expr)
    results['LinearReg'] = res['global']
    results['LinearReg']['overall_score'] = res['overall_score']
    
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
                        help="Path to .h5ad file (uses mock data if not provided)")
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
    else:
        print("Generating mock data for baseline testing...")
        adata = generate_mock_anndata(
            n_cells=args.n_cells,
            n_genes=args.n_genes,
            n_perturbations=args.n_perts,
        )
    
    print(f"Data: {adata.shape[0]} cells × {adata.shape[1]} genes")
    print(f"Perturbations: {adata.obs['perturbation'].nunique()}")
    
    # Run evaluation
    results = run_baseline_evaluation(adata)
    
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
