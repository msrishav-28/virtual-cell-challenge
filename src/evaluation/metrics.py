"""
Evaluation metrics for the Virtual Cell Challenge.

Official metrics:
    1. DES (Differential Expression Score): Overlap of top-K DEGs
    2. PDS (Perturbation Discrimination Score): Are perturbations distinguishable?
    3. MAE (Mean Absolute Error): Raw prediction accuracy

Overall Score = mean of relative improvements over baseline for each metric.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Dict, Tuple, Optional
import json
import os


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Absolute Error.
    
    Args:
        y_true: (n_cells, n_genes) ground truth
        y_pred: (n_cells, n_genes) predictions
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_des(y_true: np.ndarray, y_pred: np.ndarray,
                control_true: np.ndarray, top_n: int = 50) -> float:
    """
    Compute Differential Expression Score.
    
    Measures overlap of Top-K most differentially expressed genes between
    true and predicted perturbation effects (vs control).
    
    Uses Jaccard index of the top-N gene sets.
    
    Args:
        y_true: (n_perturbed_cells, n_genes) — true perturbed expression
        y_pred: (n_perturbed_cells, n_genes) — predicted perturbed expression
        control_true: (n_control_cells, n_genes) — true control expression
        top_n: Number of top DEGs to compare
        
    Returns:
        Jaccard index [0, 1] — higher is better
    """
    # Mean expression profiles
    ctrl_mean = control_true.mean(axis=0)
    true_pert_mean = y_true.mean(axis=0)
    pred_pert_mean = y_pred.mean(axis=0)
    
    # Log fold change (or simple difference for log-transformed data)
    lfc_true = true_pert_mean - ctrl_mean
    lfc_pred = pred_pert_mean - ctrl_mean
    
    # Top-N genes by absolute change
    top_true_idx = set(np.argsort(np.abs(lfc_true))[-top_n:])
    top_pred_idx = set(np.argsort(np.abs(lfc_pred))[-top_n:])
    
    # Jaccard index
    intersection = len(top_true_idx & top_pred_idx)
    union = len(top_true_idx | top_pred_idx)
    
    return intersection / union if union > 0 else 0.0


def compute_pds(predictions_dict: Dict[str, np.ndarray],
                ground_truth_dict: Dict[str, np.ndarray],
                k: int = 5) -> float:
    """
    Compute Perturbation Discrimination Score.
    
    Tests whether predicted expression profiles can correctly identify
    which perturbation produced them by checking KNN alignment between
    predicted and true centroid spaces.
    
    Args:
        predictions_dict: {pert_id: pred_matrix (n_cells, n_genes)}
        ground_truth_dict: {pert_id: true_matrix (n_cells, n_genes)}
        k: Number of neighbors
        
    Returns:
        Fraction of perturbations correctly identified [0, 1]
    """
    pert_ids = sorted(set(predictions_dict.keys()) & set(ground_truth_dict.keys()))
    
    if len(pert_ids) < k + 1:
        return 0.0
    
    # Compute centroids
    pred_centroids = np.array([predictions_dict[p].mean(axis=0) for p in pert_ids])
    true_centroids = np.array([ground_truth_dict[p].mean(axis=0) for p in pert_ids])
    
    # KNN: find nearest true centroids for each predicted centroid
    nbrs = NearestNeighbors(n_neighbors=k, metric='cosine').fit(true_centroids)
    _, indices = nbrs.kneighbors(pred_centroids)
    
    # Check if the correct perturbation is among the K nearest neighbors
    match_count = sum(1 for i in range(len(pert_ids)) if i in indices[i])
    
    return match_count / len(pert_ids)


def compute_overall_score(des: float, pds: float, mae: float,
                          des_base: float = 0.105,
                          pds_base: float = 0.514,
                          mae_base: float = 0.264) -> float:
    """
    Official competition scoring function.
    
    Overall Score = mean of relative improvements:
        DES improvement = (des - des_base) / des_base
        PDS improvement = (pds - pds_base) / pds_base
        MAE improvement = (mae_base - mae) / mae_base  (inverted: lower MAE = better)
    """
    d_imp = (des - des_base) / des_base
    p_imp = (pds - pds_base) / pds_base
    m_imp = (mae_base - mae) / mae_base
    
    return (d_imp + p_imp + m_imp) / 3.0


def evaluate_perturbations(predictions_dict: Dict[str, np.ndarray],
                           ground_truth_dict: Dict[str, np.ndarray],
                           control_expr: np.ndarray,
                           top_n_des: int = 50,
                           k_pds: int = 5,
                           des_base: float = 0.105,
                           pds_base: float = 0.514,
                           mae_base: float = 0.264,
                           save_path: Optional[str] = None) -> Dict:
    """
    Comprehensive evaluation function computing all metrics.
    
    Args:
        predictions_dict: {pert_name: (n_cells, n_genes) predictions}
        ground_truth_dict: {pert_name: (n_cells, n_genes) ground truth}
        control_expr: (n_control_cells, n_genes) control expression
        top_n_des: Top-N genes for DES
        k_pds: K neighbors for PDS
        save_path: Optional path to save results JSON
        
    Returns:
        Dictionary with all metrics and per-perturbation breakdowns
    """
    common_perts = sorted(set(predictions_dict.keys()) & set(ground_truth_dict.keys()))
    
    if not common_perts:
        return {'error': 'No common perturbations found'}
    
    # --- Per-perturbation metrics ---
    per_pert_mae = {}
    per_pert_des = {}
    
    all_pred = []
    all_true = []
    
    for pert in common_perts:
        pred = predictions_dict[pert]
        true = ground_truth_dict[pert]
        
        # Truncate to same number of cells
        n_cells = min(pred.shape[0], true.shape[0])
        pred = pred[:n_cells]
        true = true[:n_cells]
        
        per_pert_mae[pert] = compute_mae(true, pred)
        per_pert_des[pert] = compute_des(true, pred, control_expr, top_n=top_n_des)
        
        all_pred.append(pred)
        all_true.append(true)
    
    # --- Global metrics ---
    all_pred_arr = np.vstack(all_pred)
    all_true_arr = np.vstack(all_true)
    
    global_mae = compute_mae(all_true_arr, all_pred_arr)
    global_des = np.mean(list(per_pert_des.values()))
    global_pds = compute_pds(predictions_dict, ground_truth_dict, k=k_pds)
    overall_score = compute_overall_score(global_des, global_pds, global_mae,
                                          des_base, pds_base, mae_base)
    
    results = {
        'overall_score': overall_score,
        'global': {
            'mae': global_mae,
            'des': global_des,
            'pds': global_pds,
        },
        'per_perturbation': {
            'mae': per_pert_mae,
            'des': per_pert_des,
        },
        'n_perturbations': len(common_perts),
        'baselines': {
            'des_base': des_base,
            'pds_base': pds_base,
            'mae_base': mae_base,
        }
    }
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  EVALUATION RESULTS ({len(common_perts)} perturbations)")
    print(f"{'='*60}")
    print(f"  MAE:  {global_mae:.4f}  (baseline: {mae_base:.3f})")
    print(f"  DES:  {global_des:.4f}  (baseline: {des_base:.3f})")
    print(f"  PDS:  {global_pds:.4f}  (baseline: {pds_base:.3f})")
    print(f"  Overall Score: {overall_score:.4f}")
    print(f"{'='*60}\n")
    
    # Save results
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        # Convert numpy values for JSON serialization
        serializable = json.loads(json.dumps(results, default=lambda x: float(x) if isinstance(x, (np.floating,)) else x))
        with open(save_path, 'w') as f:
            json.dump(serializable, f, indent=2)
        print(f"Results saved to {save_path}")
    
    return results
