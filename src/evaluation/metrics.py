"""
Evaluation metrics for the Virtual Cell Challenge.

Official metrics:
    1. DES (Differential Expression Score): Overlap of top-K DEGs
    2. PDS (Perturbation Discrimination Score): Are perturbations distinguishable?
    3. MAE (Mean Absolute Error): Raw prediction accuracy

Overall Score = mean of relative improvements over baseline for each metric.
"""

import numpy as np
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from typing import Dict, Tuple, Optional, Sequence
import json
import os
import warnings

import anndata as ad
import pandas as pd

from src.data.contracts import DEFAULT_CONTROL_LABEL, DEFAULT_PERT_COL


class CellEvalUnavailableError(RuntimeError):
    """Raised when official Cell-Eval metrics are requested but unavailable."""


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Absolute Error.
    
    Args:
        y_true: (n_cells, n_genes) ground truth
        y_pred: (n_cells, n_genes) predictions
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_wmse(y_true: np.ndarray, y_pred: np.ndarray,
                 control: np.ndarray, eps: float = 1e-8) -> float:
    """
    Weighted MSE (ICML 2025). Weights genes by perturbation-induced variance
    so that mode-collapse (predicting zero delta) is heavily penalized.

    w_g = Var(delta_true_g) / mean(Var(delta_true_g))
    WMSE = mean_g [ w_g * mean_cells (pred_delta_g - true_delta_g)^2 ]

    Args:
        y_true: (n_cells, n_genes) true perturbed expression
        y_pred: (n_cells, n_genes) predicted perturbed expression
        control: (n_control_cells, n_genes) control expression
    """
    ctrl_mean = control.mean(axis=0)  # (G,)
    delta_true = y_true - ctrl_mean   # (N, G)
    delta_pred = y_pred - ctrl_mean   # (N, G)

    gene_var = delta_true.var(axis=0)             # (G,)
    mean_var = gene_var.mean()
    weights = gene_var / max(mean_var, eps)        # (G,)

    sq_err = (delta_pred - delta_true) ** 2        # (N, G)
    weighted_sq_err = weights[np.newaxis, :] * sq_err
    return float(weighted_sq_err.mean())


def compute_r2w_delta(y_true: np.ndarray, y_pred: np.ndarray,
                      control: np.ndarray, eps: float = 1e-8) -> float:
    """
    Weighted R² on deltas — R²_w(Δ) from ICML 2025.

    Measures how much perturbation-induced variance the model explains,
    weighted so that highly affected genes dominate.

    R²_w(Δ) = 1 - Σ_g w_g * Σ_i (Δ_pred - Δ_true)² /
                  Σ_g w_g * Σ_i (Δ_true - mean(Δ_true))²

    Returns a value in (-inf, 1]. Positive = better than mean prediction.
    A model predicting zero delta scores near 0 (or negative).

    Args:
        y_true: (n_cells, n_genes)
        y_pred: (n_cells, n_genes)
        control: (n_control_cells, n_genes)
    """
    ctrl_mean = control.mean(axis=0)
    delta_true = y_true - ctrl_mean
    delta_pred = y_pred - ctrl_mean

    gene_var = delta_true.var(axis=0)
    mean_var = gene_var.mean()
    weights = gene_var / max(mean_var, eps)       # (G,)

    delta_true_mean = delta_true.mean(axis=0)     # (G,)

    ss_res = (weights * ((delta_pred - delta_true) ** 2).sum(axis=0))  # (G,)
    ss_tot = (weights * ((delta_true - delta_true_mean) ** 2).sum(axis=0))  # (G,)

    total_ss_res = ss_res.sum()
    total_ss_tot = ss_tot.sum()

    if total_ss_tot < eps:
        return 0.0
    return float(1.0 - total_ss_res / total_ss_tot)


def compute_des(y_true: np.ndarray, y_pred: np.ndarray,
                control_true: np.ndarray, top_n: int = 50) -> float:
    """
    Compute Differential Expression Score using Wilcoxon rank-sum test.
    
    DEGs are identified by: p-value < 0.05 AND |log2FC| > 0.5
    DES = Jaccard index of DEG sets from true vs predicted.
    
    Args:
        y_true: (n_perturbed_cells, n_genes) — true perturbed expression
        y_pred: (n_perturbed_cells, n_genes) — predicted perturbed expression
        control_true: (n_control_cells, n_genes) — true control expression
        top_n: Unused, kept for API compatibility
        
    Returns:
        Jaccard index [0, 1] — higher is better
    """
    n_genes = y_true.shape[1]
    ctrl_mean = control_true.mean(axis=0)
    
    degs_true = []
    degs_pred = []
    
    for g in range(n_genes):
        ctrl_g = control_true[:, g]
        
        # True DEGs
        pert_g = y_true[:, g]
        lfc_true_ln = y_true.mean(axis=0)[g] - ctrl_mean[g]
        lfc_true_log2 = lfc_true_ln / np.log(2)
        if len(np.unique(pert_g)) > 1 and len(np.unique(ctrl_g)) > 1:
            _, p_true = stats.ranksums(pert_g, ctrl_g)
            if p_true < 0.05 and abs(lfc_true_log2) > 0.5:
                degs_true.append(g)
        
        # Predicted DEGs
        pred_g = y_pred[:, g]
        lfc_pred_ln = y_pred.mean(axis=0)[g] - ctrl_mean[g]
        lfc_pred_log2 = lfc_pred_ln / np.log(2)
        if len(np.unique(pred_g)) > 1 and len(np.unique(ctrl_g)) > 1:
            _, p_pred = stats.ranksums(pred_g, ctrl_g)
            if p_pred < 0.05 and abs(lfc_pred_log2) > 0.5:
                degs_pred.append(g)
    
    intersection = len(set(degs_true) & set(degs_pred))
    union = len(set(degs_true) | set(degs_pred))
    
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
                          des_base: float = None,
                          pds_base: float = None,
                          mae_base: float = None) -> float:
    """
    Official competition scoring function.
    
    Overall Score = mean of relative improvements:
        DES improvement = (des - des_base) / des_base
        PDS improvement = (pds - pds_base) / pds_base
        MAE improvement = (mae_base - mae) / mae_base  (inverted: lower MAE = better)
    """
    if any(b is None for b in [des_base, pds_base, mae_base]):
        warnings.warn(
            "compute_overall_score called without baseline values. "
            "Returning None. Pass des_base=0.105, pds_base=0.514, mae_base=0.264 "
            "only when evaluating against competition data."
        )
        return None
    
    d_imp = (des - des_base) / des_base
    p_imp = (pds - pds_base) / pds_base
    m_imp = (mae_base - mae) / mae_base
    
    return (d_imp + p_imp + m_imp) / 3.0


def _to_plain_result(value):
    """Convert common Cell-Eval result containers to JSON-friendly objects."""
    if hasattr(value, "to_dict"):
        try:
            return value.to_dict(orient="records") if hasattr(value, "columns") else value.to_dict()
        except TypeError:
            if hasattr(value, "to_dicts"):
                return value.to_dicts()
            return value.to_dict()
    if isinstance(value, dict):
        return {k: _to_plain_result(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_result(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _anndata_from_prediction_dict(
    data_by_perturbation: Dict[str, np.ndarray],
    control_expr: np.ndarray,
    *,
    gene_names: Optional[Sequence[str]] = None,
    pert_col: str = DEFAULT_PERT_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
) -> ad.AnnData:
    """Build a minimal AnnData object for Cell-Eval from per-perturbation arrays."""
    arrays = []
    obs_rows = []
    ctrl = np.asarray(control_expr)
    if ctrl.ndim == 1:
        ctrl = ctrl.reshape(1, -1)
    arrays.append(ctrl.astype(np.float32, copy=False))
    obs_rows.extend({pert_col: control_label, "is_control": True} for _ in range(ctrl.shape[0]))

    for pert in sorted(data_by_perturbation):
        arr = np.asarray(data_by_perturbation[pert])
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arrays.append(arr.astype(np.float32, copy=False))
        obs_rows.extend({pert_col: pert, "is_control": False} for _ in range(arr.shape[0]))

    X = np.vstack(arrays)
    if gene_names is None:
        gene_names = [f"gene_{i}" for i in range(X.shape[1])]
    var = pd.DataFrame(index=list(gene_names))
    obs = pd.DataFrame(obs_rows)
    return ad.AnnData(X=X, obs=obs, var=var)


def evaluate_perturbations_cell_eval(
    predictions_dict: Dict[str, np.ndarray],
    ground_truth_dict: Dict[str, np.ndarray],
    control_expr: np.ndarray,
    *,
    gene_names: Optional[Sequence[str]] = None,
    pert_col: str = DEFAULT_PERT_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
    num_threads: int = 1,
    profile: str = "vcc",
    outdir: str = "results/cell_eval_outdir",
) -> Dict:
    """
    Evaluate with Arc's Cell-Eval package.

    This is the authoritative path for VCC-compatible DES/PDS/MAE. The custom
    metric functions in this file are retained only for local diagnostics.
    """
    try:
        from cell_eval import MetricsEvaluator
    except ImportError as exc:
        raise CellEvalUnavailableError(
            "Cell-Eval is required for official-compatible VCC evaluation. "
            "Install `cell-eval` and rerun, or explicitly pass "
            "allow_approximate=True for local diagnostics only."
        ) from exc

    adata_pred = _anndata_from_prediction_dict(
        predictions_dict,
        control_expr,
        gene_names=gene_names,
        pert_col=pert_col,
        control_label=control_label,
    )
    adata_real = _anndata_from_prediction_dict(
        ground_truth_dict,
        control_expr,
        gene_names=gene_names,
        pert_col=pert_col,
        control_label=control_label,
    )

    evaluator_kwargs = {
        "adata_pred": adata_pred,
        "adata_real": adata_real,
        "control_pert": control_label,
        "pert_col": pert_col,
        "num_threads": num_threads,
        "outdir": outdir,
    }
    if profile:
        evaluator_kwargs["profile"] = profile

    try:
        evaluator = MetricsEvaluator(**evaluator_kwargs)
    except TypeError:
        evaluator_kwargs.pop("profile", None)
        evaluator = MetricsEvaluator(**evaluator_kwargs)

    results, agg_results = evaluator.compute()
    return {
        "source": "cell_eval",
        "results": _to_plain_result(results),
        "agg_results": _to_plain_result(agg_results),
    }


def _evaluate_perturbations_approx(predictions_dict: Dict[str, np.ndarray],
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
    global_wmse = compute_wmse(all_true_arr, all_pred_arr, control_expr)
    global_r2w = compute_r2w_delta(all_true_arr, all_pred_arr, control_expr)
    global_des = np.mean(list(per_pert_des.values()))
    global_pds = compute_pds(predictions_dict, ground_truth_dict, k=k_pds)
    overall_score = compute_overall_score(global_des, global_pds, global_mae,
                                          des_base, pds_base, mae_base)
    
    results = {
        'overall_score': overall_score,
        'global': {
            'mae': global_mae,
            'wmse': global_wmse,
            'r2w_delta': global_r2w,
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
    print(f"  MAE:       {global_mae:.4f}  (baseline: {mae_base:.3f})")
    print(f"  WMSE:      {global_wmse:.4f}")
    print(f"  R2_w(delta): {global_r2w:.4f}")
    print(f"  DES:       {global_des:.4f}  (baseline: {des_base:.3f})")
    print(f"  PDS:       {global_pds:.4f}  (baseline: {pds_base:.3f})")
    print(f"  Overall Score: {overall_score:.4f}")
    print(f"{'='*60}\n")
    
    # Save results
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        # Convert numpy values for JSON serialization
        serializable = json.loads(json.dumps(results, default=lambda x: float(x) if isinstance(x, (np.floating,)) else x))
        with open(save_path, 'w') as f:
            json.dump(serializable, f, indent=2)
        print(f"Results saved to {save_path}")
    
    return results


def evaluate_perturbations(predictions_dict: Dict[str, np.ndarray],
                           ground_truth_dict: Dict[str, np.ndarray],
                           control_expr: np.ndarray,
                           top_n_des: int = 50,
                           k_pds: int = 5,
                           des_base: float = 0.105,
                           pds_base: float = 0.514,
                           mae_base: float = 0.264,
                           save_path: Optional[str] = None,
                           *,
                           gene_names: Optional[Sequence[str]] = None,
                           evaluator: str = "cell_eval",
                           allow_approximate: bool = False,
                           pert_col: str = DEFAULT_PERT_COL,
                           control_label: str = DEFAULT_CONTROL_LABEL,
                           num_threads: int = 1,
                           profile: str = "vcc",
                           outdir: str = "results/cell_eval_outdir") -> Dict:
    """
    Evaluate perturbation predictions.

    By default this requires Cell-Eval, which is the authoritative VCC-compatible
    evaluator. Set allow_approximate=True only for local smoke tests or research
    diagnostics when official metrics are not available.
    """
    if evaluator not in {"cell_eval", "approx"}:
        raise ValueError("evaluator must be 'cell_eval' or 'approx'")

    if evaluator == "cell_eval":
        try:
            results = evaluate_perturbations_cell_eval(
                predictions_dict,
                ground_truth_dict,
                control_expr,
                gene_names=gene_names,
                pert_col=pert_col,
                control_label=control_label,
                num_threads=num_threads,
                profile=profile,
                outdir=outdir,
            )
            if save_path:
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, default=float)
            return results
        except CellEvalUnavailableError:
            if not allow_approximate:
                raise
            warnings.warn(
                "Falling back to approximate local metrics. These are not "
                "official-compatible VCC scores.",
                RuntimeWarning,
            )

    return _evaluate_perturbations_approx(
        predictions_dict,
        ground_truth_dict,
        control_expr,
        top_n_des=top_n_des,
        k_pds=k_pds,
        des_base=des_base,
        pds_base=pds_base,
        mae_base=mae_base,
        save_path=save_path,
    )
