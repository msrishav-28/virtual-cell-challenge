"""
Submission file generator for the Virtual Cell Challenge.

Supports all model types:
    - transformer: PerturbationTransformer
    - gnn: BiologicalGNN
    - foundation: FoundationModelAdapter
    - hybrid: HybridPredictionModel
    - ensemble: NumpyEnsemble (combines multiple model predictions)

Usage:
    py scripts/generate_submission.py --model foundation --checkpoint checkpoints/best_foundation.pt --data_path data/train.h5ad
    py scripts/generate_submission.py --model ensemble --checkpoint checkpoints/best_foundation.pt --data_path data/train.h5ad
"""

import sys
import os
import torch
import anndata as ad
import pandas as pd
import numpy as np
import argparse
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.transformer import PerturbationTransformer
from src.models.gnn import BiologicalGNN
from src.models.foundation_adapter import FoundationModelAdapter
from src.models.hybrid import HybridPredictionModel, HybridModelBuilder
from src.models.ensemble import NumpyEnsemble
from src.models.baseline import PerturbationSpecificBaseline, LinearRegressionBaseline
from src.models.pseudobulk_mlp import build_pseudobulk_mlp_from_checkpoint_config
from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
    read_name_count_map,
    read_name_list,
    validate_anndata_contract,
)


class SubmissionContractError(RuntimeError):
    """Raised when checkpoint/data/test contracts are unsafe for submission."""


def load_required_checkpoint(checkpoint_path, device):
    """Load a checkpoint and validate required metadata for reproducible inference."""
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        raise SubmissionContractError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    required = [
        "model_state_dict",
        "config",
        "pert_to_id",
        "gene_names",
        "feature_gene_names",
        "output_gene_names",
    ]
    missing = [key for key in required if key not in ckpt]
    if missing:
        raise SubmissionContractError(
            f"Checkpoint missing required metadata: {missing}. Retrain with the fixed training pipeline."
        )
    if not isinstance(ckpt["pert_to_id"], dict):
        raise SubmissionContractError("Checkpoint pert_to_id must be a dictionary")
    config = ckpt["config"]
    for key in ["model_type", "n_genes"]:
        if key not in config:
            raise SubmissionContractError(f"Checkpoint config missing {key!r}")
    if len(ckpt["gene_names"]) != int(config["n_genes"]):
        raise SubmissionContractError("Checkpoint gene_names length does not match config n_genes")
    if len(ckpt["feature_gene_names"]) != int(config["n_genes"]):
        raise SubmissionContractError(
            "Checkpoint feature_gene_names length does not match config n_genes"
        )
    if list(map(str, ckpt["gene_names"])) != list(map(str, ckpt["output_gene_names"])):
        raise SubmissionContractError(
            "This submission path requires checkpoint gene_names and output_gene_names to match"
        )
    if config.get("model_type") == "pseudobulk_mlp":
        for key in ["cell_type_to_id", "batch_to_id", "held_out_targets", "pseudobulk_manifest"]:
            if key not in ckpt:
                raise SubmissionContractError(f"Pseudobulk checkpoint missing required metadata: {key}")
    return ckpt


def model_n_perturbations_from_checkpoint(ckpt):
    """Return the embedding vocabulary size used by the saved model."""
    config = ckpt["config"]
    if "model_n_perturbations" in config:
        return int(config["model_n_perturbations"])
    # Legacy checkpoints used n_perturbations for known perts and +1 in the model.
    return len(ckpt["pert_to_id"]) + 1


def cells_for_perturbation(n_cells_per_pert, pert_name):
    """Return the requested number of cells for one perturbation."""
    if isinstance(n_cells_per_pert, dict):
        return int(n_cells_per_pert[pert_name])
    return int(n_cells_per_pert)


def _matrix_rows_to_dense_float32(matrix, rows) -> np.ndarray:
    chunk = matrix[rows]
    if hasattr(chunk, "toarray"):
        chunk = chunk.toarray()
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _mean_rows(matrix, rows, n_vars, chunk_size=512) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        raise SubmissionContractError("No control rows available for control mean")
    total = np.zeros(n_vars, dtype=np.float64)
    for start in range(0, rows.size, chunk_size):
        chunk = _matrix_rows_to_dense_float32(matrix, rows[start:start + chunk_size])
        total += chunk.sum(axis=0, dtype=np.float64)
    return (total / rows.size).astype(np.float32)


def load_model(model_type, checkpoint, n_genes, n_perts,
               edge_index=None, gene_names=None, pert_to_id=None, device='cpu'):
    """Rebuild a trained model strictly from checkpoint-compatible metadata."""
    config = checkpoint.get('config', {})
    if model_type == 'transformer':
        model = PerturbationTransformer(
            n_genes=n_genes, n_perturbations=n_perts,
            return_embeddings=False,
        )
    elif model_type == 'gnn':
        if edge_index is None:
            raise RuntimeError(
                "GNN model requires edge_index. Save edge_index in the checkpoint "
                "during training (see train.py) or provide a GRN file."
            )
        model = BiologicalGNN(
            n_genes=n_genes, n_perturbations=n_perts,
            edge_index=edge_index, return_embeddings=False,
            gene_names=gene_names,
            pert_to_id=pert_to_id,
        )
    elif model_type == 'foundation':
        model = FoundationModelAdapter.from_pretrained(
            backbone_type=config.get('backbone', 'scratch'),
            n_genes=n_genes,
            n_perturbations=n_perts,
            d_model=config.get('d_model', 256),
            return_embeddings=False,
        )
    elif model_type == 'hybrid':
        if edge_index is None:
            raise SubmissionContractError("Hybrid model requires checkpoint edge_index metadata")
        model = HybridModelBuilder.build(
            n_genes=n_genes, n_perturbations=n_perts,
            edge_index=edge_index,
            device=device,
        )
    elif model_type == 'pseudobulk_mlp':
        model = build_pseudobulk_mlp_from_checkpoint_config(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Load weights
    state_dict = checkpoint['model_state_dict']
    model.load_state_dict(state_dict)
    epoch = checkpoint.get('epoch', '?')
    val_loss = checkpoint.get('val_loss', '?')
    print(f"  Epoch {epoch}, val_loss={val_loss}")
    
    return model.to(device).eval()


def predict_with_model(model, control_mean, test_perts, pert_to_id,
                        n_cells_per_pert, device, noise_std=0.05, rng=None,
                        n_model_perturbations=None,
                        cell_type_to_id=None,
                        batch_to_id=None,
                        default_cell_type_id=None,
                        default_batch_id=None):
    """Generate predictions from a neural model with population noise."""
    if rng is None:
        rng = np.random.default_rng(0)
    control_tensor = torch.tensor(control_mean, dtype=torch.float32).to(device)
    predictions = {}
    unknown_id = len(pert_to_id)
    if n_model_perturbations is not None and unknown_id >= n_model_perturbations:
        raise SubmissionContractError(
            "Model has no reserved unknown perturbation embedding for held-out test perturbations"
        )
    unknown_perts = []
    
    with torch.no_grad():
        for pert_name in test_perts:
            n_cells = cells_for_perturbation(n_cells_per_pert, pert_name)
            if pert_name not in pert_to_id:
                unknown_perts.append(pert_name)
            pert_id = pert_to_id.get(pert_name, unknown_id)
            
            control_batch = control_tensor.unsqueeze(0).repeat(n_cells, 1)
            pert_batch = torch.tensor([pert_id] * n_cells,
                                       dtype=torch.long).to(device)
            
            is_pseudobulk_mlp = (
                getattr(model, "config", None) is not None
                and getattr(model.config, "n_cell_types", None)
            )
            if is_pseudobulk_mlp:
                cell_unknown = len(cell_type_to_id or {})
                batch_unknown = len(batch_to_id or {})
                cell_id = cell_unknown if default_cell_type_id is None else int(default_cell_type_id)
                batch_context_id = batch_unknown if default_batch_id is None else int(default_batch_id)
                cell_batch = torch.tensor([cell_id] * n_cells, dtype=torch.long).to(device)
                batch_batch = torch.tensor([batch_context_id] * n_cells, dtype=torch.long).to(device)
                output = model(control_batch, pert_batch, cell_batch, batch_batch)
            else:
                output = model(control_batch, pert_batch)
            pred = output[0] if isinstance(output, tuple) else output
            if is_pseudobulk_mlp:
                pred = control_batch + pred
            pred = pred.cpu().numpy()
            
            # Add noise for cell population diversity
            # (real perturbations produce heterogeneous responses)
            if noise_std > 0 and n_cells > 1:
                noise = rng.standard_normal(pred.shape).astype(np.float32) * noise_std
                pred = pred + noise
            
            predictions[pert_name] = np.clip(pred, 0, None)
    
    if unknown_perts:
        print(f"[Submission] {len(unknown_perts)} perturbations used the reserved unknown embedding")
    return predictions


def predict_with_ensemble(model_preds, ensemble_config_path=None):
    """Combine predictions using ensemble weights."""
    if ensemble_config_path and os.path.exists(ensemble_config_path):
        ensemble = NumpyEnsemble.load(ensemble_config_path)
    else:
        model_names = list(model_preds.keys())
        ensemble = NumpyEnsemble(model_names)
    
    return ensemble.predict_perturbations(model_preds)


def build_submission_adata(predictions, gene_names, n_cells_per_pert,
                          control_expr=None, n_control_cells=500, rng=None,
                          pert_col=DEFAULT_PERT_COL,
                          control_col=DEFAULT_CONTROL_COL,
                          control_label=DEFAULT_CONTROL_LABEL,
                          template_adata=None):
    """
    Build AnnData submission file from predictions dict.
    
    Includes control cells in submission (required by some evaluation pipelines).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    ctrl_mean = None
    if control_expr is not None:
        control_expr = np.asarray(control_expr, dtype=np.float32)
        ctrl_mean = control_expr.mean(axis=0) if control_expr.ndim == 2 else control_expr

    if template_adata is not None:
        if list(map(str, template_adata.var_names)) != list(map(str, gene_names)):
            raise SubmissionContractError("Template var_names do not match expected gene order")
        if pert_col not in template_adata.obs.columns:
            raise SubmissionContractError(f"Template is missing obs[{pert_col!r}]")

        obs = template_adata.obs.copy()
        labels = obs[pert_col].astype(str).to_numpy()
        per_pert_offsets = {pert: 0 for pert in predictions}
        rows = []
        for label in labels:
            if label == control_label:
                if ctrl_mean is None:
                    raise SubmissionContractError("Template contains controls but no control expression was provided")
                cell = ctrl_mean + rng.standard_normal(len(ctrl_mean)).astype(np.float32) * 0.05
                rows.append(np.clip(cell, 0, None))
                continue

            if label not in predictions:
                raise SubmissionContractError(f"Missing prediction for template perturbation {label!r}")
            pred = predictions[label]
            if pred.ndim == 1:
                pred = pred.reshape(1, -1)
            offset = per_pert_offsets[label]
            rows.append(pred[offset % pred.shape[0]])
            per_pert_offsets[label] = offset + 1

        X = np.asarray(rows, dtype=np.float32)
        return ad.AnnData(X=X, obs=obs, var=template_adata.var.copy())

    all_X = []
    obs_list = []
    
    # 1. Add control cells first
    if ctrl_mean is not None:
        # Generate diverse control cells with noise
        for c in range(n_control_cells):
            cell = ctrl_mean + rng.standard_normal(len(ctrl_mean)).astype(np.float32) * 0.05
            all_X.append(np.clip(cell, 0, None).reshape(1, -1))
            row = {
                pert_col: control_label,
                'cell_id': f'ctrl_{c}',
            }
            if control_col:
                row[control_col] = True
            obs_list.append(row)
    
    # 2. Add perturbation predictions
    for pert_name in sorted(predictions.keys()):
        pred = predictions[pert_name]
        expected_n = cells_for_perturbation(n_cells_per_pert, pert_name)
        if pred.ndim == 1:
            pred = pred.reshape(1, -1)
        
        if pred.shape[0] < expected_n:
            repeats = (expected_n + pred.shape[0] - 1) // pred.shape[0]
            pred = np.tile(pred, (repeats, 1))[:expected_n]
        else:
            pred = pred[:expected_n]
        
        all_X.append(pred)
        for c in range(pred.shape[0]):
            row = {
                pert_col: pert_name,
                'cell_id': f'pred_{pert_name}_{c}',
            }
            if control_col:
                row[control_col] = False
            obs_list.append(row)
    
    X = np.vstack(all_X).astype(np.float32)
    obs = pd.DataFrame(obs_list)
    var = pd.DataFrame(index=gene_names)
    
    return ad.AnnData(X=X, obs=obs, var=var)


def validate_submission(adata_sub, expected_gene_names=None, expected_cell_counts=None,
                        pert_col=DEFAULT_PERT_COL,
                        control_col=DEFAULT_CONTROL_COL,
                        control_label=DEFAULT_CONTROL_LABEL):
    """Validate submission file format."""
    issues = []
    X = adata_sub.X
    if hasattr(X, 'toarray'):
        X = X.toarray()
    
    # Check for NaN/Inf
    if np.isnan(X).any():
        n_nan = np.isnan(X).sum()
        issues.append(f"Contains {n_nan} NaN values")
    
    if np.isinf(X).any():
        n_inf = np.isinf(X).sum()
        issues.append(f"Contains {n_inf} Inf values")
    
    # Check for negative values
    if (X < 0).any():
        n_neg = (X < 0).sum()
        issues.append(f"Contains {n_neg} negative values")
    
    # Check required columns
    if pert_col not in adata_sub.obs.columns:
        issues.append(f"Missing obs column: {pert_col}")
    if control_col and control_col not in adata_sub.obs.columns:
        issues.append(f"Missing obs column: {control_col}")

    if expected_gene_names is not None and list(adata_sub.var_names) != list(expected_gene_names):
        issues.append("Submission gene list/order does not match expected gene list")

    if expected_cell_counts:
        control_mask = control_mask_for_anndata(
            adata_sub,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )
        observed = adata_sub.obs.loc[~control_mask, pert_col].astype(str).value_counts().to_dict()
        for pert, expected in expected_cell_counts.items():
            actual = int(observed.get(pert, 0))
            if actual != int(expected):
                issues.append(f"Perturbation {pert!r} has {actual} cells, expected {expected}")
    
    if issues:
        print("[Validation] Issues found:")
        for issue in issues:
            print(f"  WARNING: {issue}")
        return False
    
    print("[Validation] OK: Submission file passes all checks")
    return True


def main():
    parser = argparse.ArgumentParser(description="VCC Submission Generator")
    parser.add_argument('--model', type=str, default=None,
                        choices=['transformer', 'gnn', 'foundation', 'hybrid', 'ensemble', 'pseudobulk_mlp'])
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True,
                        help="Training/control data .h5ad for control mean and schema validation")
    parser.add_argument('--expected_genes_path', type=str, required=True,
                        help="Text file with the expected output gene list, one gene per line")
    parser.add_argument('--template_path', type=str, default=None,
                        help="Optional validation/test template .h5ad whose obs rows and var order must be preserved")
    parser.add_argument('--pert_col', type=str, default=DEFAULT_PERT_COL,
                        help="obs column containing perturbation/target labels")
    parser.add_argument('--control_col', type=str, default=DEFAULT_CONTROL_COL,
                        help="Optional obs boolean control column for legacy data")
    parser.add_argument('--control_label', type=str, default=DEFAULT_CONTROL_LABEL,
                        help="Control perturbation label")
    parser.add_argument('--ensemble_config', type=str, 
                        default='results/ensemble_config.json')
    parser.add_argument('--output', type=str, default='submission.h5ad')
    parser.add_argument('--n_cells', type=int, default=100)
    parser.add_argument('--n_control', type=int, default=500,
                        help="Number of control cells to include")
    parser.add_argument('--noise_std', type=float, default=0.0,
                        help="Noise std for prediction diversity")
    parser.add_argument('--test_perts_path', type=str, required=True,
                        help='Path to text file with one test perturbation name per line')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--allow_h5ad_fallback', action='store_true',
                        help='Allow .h5ad output if Cell-Eval submission prep is unavailable')
    parser.add_argument('--mean_chunk_size', type=int, default=512,
                        help='Rows per chunk when computing control means')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Seeded RNG for reproducible noise
    rng = np.random.default_rng(seed=args.seed)
    
    ckpt = load_required_checkpoint(args.checkpoint, device)
    expected_gene_names = read_name_list(args.expected_genes_path)
    gene_names = list(map(str, ckpt['gene_names']))
    if gene_names != list(map(str, expected_gene_names)):
        raise SubmissionContractError(
            "Checkpoint gene_names do not exactly match --expected_genes_path. "
            "Do not generate a submission with an unverified gene order."
        )

    if not os.path.exists(args.data_path):
        raise SubmissionContractError(f"Data file not found: {args.data_path}")
    print(f"Loading training/control data: {args.data_path}")
    adata = ad.read_h5ad(args.data_path, backed='r')
    feature_gene_names = list(map(str, ckpt['feature_gene_names']))
    if feature_gene_names != list(map(str, adata.var_names)):
        raise SubmissionContractError(
            "Checkpoint feature_gene_names do not exactly match the provided data var_names"
        )
    validate_anndata_contract(
        adata,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
        expected_gene_names=feature_gene_names,
    )

    control_mask = control_mask_for_anndata(
        adata,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    control_mean = _mean_rows(
        adata.X,
        np.where(control_mask)[0],
        adata.n_vars,
        chunk_size=args.mean_chunk_size,
    )

    test_perts = read_name_list(args.test_perts_path)
    test_cell_counts = read_name_count_map(args.test_perts_path)
    template_adata = None
    template_cell_counts = {}
    if args.template_path:
        if not os.path.exists(args.template_path):
            raise SubmissionContractError(f"Template file not found: {args.template_path}")
        print(f"Loading template metadata: {args.template_path}")
        template_adata = ad.read_h5ad(args.template_path, backed='r')
        validate_anndata_contract(
            template_adata,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
            expected_gene_names=expected_gene_names,
            require_perturbations=False,
        )
        template_control_mask = control_mask_for_anndata(
            template_adata,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
        )
        template_cell_counts = (
            template_adata.obs.loc[~template_control_mask, args.pert_col]
            .astype(str)
            .value_counts()
            .to_dict()
        )
        template_perts = sorted(template_cell_counts)
        if sorted(test_perts) != template_perts:
            raise SubmissionContractError(
                "--test_perts_path must exactly match non-control template perturbations"
            )
    if test_cell_counts:
        missing_counts = sorted(set(test_perts) - set(test_cell_counts))
        if missing_counts:
            raise SubmissionContractError(
                f"Missing n_cells counts for test perturbations: {missing_counts[:10]}"
            )
        if template_cell_counts:
            mismatched = [
                pert for pert in test_perts
                if int(test_cell_counts[pert]) != int(template_cell_counts[pert])
            ]
            if mismatched:
                raise SubmissionContractError(
                    f"n_cells in --test_perts_path does not match template for {mismatched[:10]}"
                )
        n_cells_per_pert = {pert: test_cell_counts[pert] for pert in test_perts}
        print(f"Using per-target n_cells counts from {args.test_perts_path}")
    elif template_cell_counts:
        n_cells_per_pert = {pert: int(template_cell_counts[pert]) for pert in test_perts}
        print(f"Using per-target n_cells counts from template {args.template_path}")
    else:
        n_cells_per_pert = args.n_cells
    print(f"Predicting {len(test_perts)} test perturbations from {args.test_perts_path}")

    pert_to_id = ckpt['pert_to_id']
    cell_type_to_id = ckpt.get('cell_type_to_id', {})
    batch_to_id = ckpt.get('batch_to_id', {})
    n_perts = model_n_perturbations_from_checkpoint(ckpt)
    n_genes = len(gene_names)
    model_type = args.model or ckpt['config']['model_type']
    if args.model and args.model != ckpt['config']['model_type'] and args.model != 'ensemble':
        raise SubmissionContractError(
            f"Requested model {args.model!r} does not match checkpoint model "
            f"{ckpt['config']['model_type']!r}"
        )
    ckpt_edge_index = ckpt.get('edge_index', None)

    print(f"Genes: {n_genes}, model perturbation slots: {n_perts}, model: {model_type}")
    
    # Generate predictions
    if model_type == 'ensemble':
        print("\nGenerating ensemble predictions...")
        model_preds = {}
        
        base_type = ckpt['config']['model_type']
        model = load_model(
            base_type,
            ckpt,
            n_genes,
            n_perts,
            edge_index=ckpt_edge_index,
            gene_names=gene_names,
            pert_to_id=pert_to_id,
            device=device,
        )
        neural_preds = predict_with_model(
            model, control_mean, test_perts, pert_to_id, 
            n_cells_per_pert, device, noise_std=args.noise_std, rng=rng,
            n_model_perturbations=n_perts,
            cell_type_to_id=cell_type_to_id,
            batch_to_id=batch_to_id,
        )
        model_preds[base_type] = neural_preds
        
        ps = PerturbationSpecificBaseline()
        ps.fit(
            adata,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
        )
        ps_preds = {}
        for pert in test_perts:
            ps_preds[pert] = ps.predict(
                [pert],
                n_cells_per_perturbation=cells_for_perturbation(n_cells_per_pert, pert),
            )
        model_preds['PertSpecific'] = ps_preds
        
        predictions = predict_with_ensemble(model_preds, args.ensemble_config)
    else:
        model = load_model(
            model_type,
            ckpt,
            n_genes,
            n_perts,
            edge_index=ckpt_edge_index,
            gene_names=gene_names,
            pert_to_id=pert_to_id,
            device=device,
        )
        predictions = predict_with_model(
            model, control_mean, test_perts, pert_to_id,
            n_cells_per_pert, device, noise_std=args.noise_std, rng=rng,
            n_model_perturbations=n_perts,
            cell_type_to_id=cell_type_to_id,
            batch_to_id=batch_to_id,
        )
    
    # Build submission (now includes control cells)
    adata_sub = build_submission_adata(
        predictions, gene_names, n_cells_per_pert,
        control_expr=control_mean,
        n_control_cells=args.n_control,
        rng=rng,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
        template_adata=template_adata,
    )
    
    # Validate
    is_valid = validate_submission(
        adata_sub,
        expected_gene_names=expected_gene_names,
        expected_cell_counts=test_cell_counts or template_cell_counts,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    if not is_valid:
        raise SubmissionContractError("Submission validation failed")
    
    # Save: try cell_eval .vcc format first, fall back to .h5ad
    output_path = args.output
    try:
        import cell_eval

        prep = getattr(cell_eval, "prep")
        vcc_path = output_path.replace('.h5ad', '.vcc')
        prep.generate_submission(adata_sub, vcc_path)
        print(f"\n[cell_eval] Generated .vcc submission: {vcc_path}")
        output_path = vcc_path
    except (ImportError, AttributeError):
        if not args.allow_h5ad_fallback:
            raise SubmissionContractError(
                "cell_eval submission prep is required to prepare .vcc submissions. "
                "Pass --allow_h5ad_fallback only for local debugging."
            )
        adata_sub.write_h5ad(output_path)
        print(f"\n[Fallback] cell_eval submission prep unavailable, saved as .h5ad")
    except Exception as e:
        if not args.allow_h5ad_fallback:
            raise SubmissionContractError(f"cell_eval submission prep failed: {e}") from e
        adata_sub.write_h5ad(output_path)
        print(f"\n[Fallback] cell_eval failed ({e}), saved as .h5ad")
    
    sub_control_mask = control_mask_for_anndata(
        adata_sub,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    n_ctrl = int(sub_control_mask.sum())
    n_pert = int((~sub_control_mask).sum())
    print(f"\n{'='*60}")
    print(f"  SUBMISSION GENERATED")
    print(f"  File: {output_path}")
    print(f"  Shape: {adata_sub.shape}")
    print(f"  Control cells: {n_ctrl}")
    print(f"  Perturbed cells: {n_pert}")
    print(f"  Perturbations: {adata_sub.obs.loc[~sub_control_mask, args.pert_col].nunique()}")
    print(f"  Valid: {'yes' if is_valid else 'no'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
