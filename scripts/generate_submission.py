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


def load_model(model_type, checkpoint_path, n_genes, n_perts, 
               edge_index=None, device='cpu'):
    """Load trained model from checkpoint."""
    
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
        )
    elif model_type == 'foundation':
        config = {}
        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            config = ckpt.get('config', {})
        
        model = FoundationModelAdapter.from_pretrained(
            backbone_type=config.get('backbone', 'scratch'),
            n_genes=n_genes,
            n_perturbations=n_perts,
            d_model=config.get('d_model', 256),
            return_embeddings=False,
        )
    elif model_type == 'hybrid':
        if edge_index is None:
            from src.data.biological_knowledge import build_grn_edges
            edge_index, _ = build_grn_edges(
                [f"gene_{i}" for i in range(n_genes)],
                sources=["random_regulatory"]
            )
        model = HybridModelBuilder.build(
            n_genes=n_genes, n_perturbations=n_perts,
            edge_index=edge_index,
            foundation_checkpoint=checkpoint_path,
            device=device,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Load weights
    if model_type != 'hybrid' and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(state_dict)
        epoch = ckpt.get('epoch', '?')
        val_loss = ckpt.get('val_loss', '?')
        print(f"  Epoch {epoch}, val_loss={val_loss}")
    elif not os.path.exists(checkpoint_path):
        print(f"[Warning] Checkpoint not found: {checkpoint_path}")
    
    return model.to(device).eval()


def predict_with_model(model, control_mean, test_perts, pert_to_id,
                        n_cells_per_pert, device, noise_std=0.05, rng=None):
    """Generate predictions from a neural model with population noise."""
    if rng is None:
        rng = np.random.default_rng(0)
    control_tensor = torch.tensor(control_mean, dtype=torch.float32).to(device)
    predictions = {}
    
    with torch.no_grad():
        for pert_name in test_perts:
            if pert_name not in pert_to_id:
                continue
            pert_id = pert_to_id[pert_name]
            
            control_batch = control_tensor.unsqueeze(0).repeat(n_cells_per_pert, 1)
            pert_batch = torch.tensor([pert_id] * n_cells_per_pert, 
                                       dtype=torch.long).to(device)
            
            output = model(control_batch, pert_batch)
            pred = output[0] if isinstance(output, tuple) else output
            pred = pred.cpu().numpy()
            
            # Add noise for cell population diversity
            # (real perturbations produce heterogeneous responses)
            if noise_std > 0 and n_cells_per_pert > 1:
                noise = rng.standard_normal(pred.shape).astype(np.float32) * noise_std
                pred = pred + noise
            
            predictions[pert_name] = np.clip(pred, 0, None)
    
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
                          control_expr=None, n_control_cells=500):
    """
    Build AnnData submission file from predictions dict.
    
    Includes control cells in submission (required by some evaluation pipelines).
    """
    all_X = []
    obs_list = []
    
    # 1. Add control cells first
    if control_expr is not None:
        ctrl_mean = control_expr.mean(axis=0) if control_expr.ndim == 2 else control_expr
        # Generate diverse control cells with noise
        for c in range(n_control_cells):
            cell = ctrl_mean + np.random.randn(len(ctrl_mean)).astype(np.float32) * 0.05
            all_X.append(np.clip(cell, 0, None).reshape(1, -1))
            obs_list.append({
                'perturbation': 'CONTROL',
                'is_control': True,
                'cell_id': f'ctrl_{c}',
            })
    
    # 2. Add perturbation predictions
    for pert_name in sorted(predictions.keys()):
        pred = predictions[pert_name]
        if pred.ndim == 1:
            pred = pred.reshape(1, -1)
        
        if pred.shape[0] < n_cells_per_pert:
            repeats = (n_cells_per_pert + pred.shape[0] - 1) // pred.shape[0]
            pred = np.tile(pred, (repeats, 1))[:n_cells_per_pert]
        else:
            pred = pred[:n_cells_per_pert]
        
        all_X.append(pred)
        for c in range(pred.shape[0]):
            obs_list.append({
                'perturbation': pert_name,
                'is_control': False,
                'cell_id': f'pred_{pert_name}_{c}',
            })
    
    X = np.vstack(all_X).astype(np.float32)
    obs = pd.DataFrame(obs_list)
    var = pd.DataFrame(index=gene_names)
    
    return ad.AnnData(X=X, obs=obs, var=var)


def validate_submission(adata_sub):
    """Validate submission file format."""
    issues = []
    
    # Check for NaN/Inf
    if np.isnan(adata_sub.X).any():
        n_nan = np.isnan(adata_sub.X).sum()
        issues.append(f"Contains {n_nan} NaN values")
    
    if np.isinf(adata_sub.X).any():
        n_inf = np.isinf(adata_sub.X).sum()
        issues.append(f"Contains {n_inf} Inf values")
    
    # Check for negative values
    if (adata_sub.X < 0).any():
        n_neg = (adata_sub.X < 0).sum()
        issues.append(f"Contains {n_neg} negative values")
    
    # Check required columns
    for col in ['perturbation', 'is_control']:
        if col not in adata_sub.obs.columns:
            issues.append(f"Missing obs column: {col}")
    
    if issues:
        print("[Validation] Issues found:")
        for issue in issues:
            print(f"  ⚠️ {issue}")
        return False
    
    print("[Validation] ✓ Submission file passes all checks")
    return True


def main():
    parser = argparse.ArgumentParser(description="VCC Submission Generator")
    parser.add_argument('--model', type=str, default='foundation',
                        choices=['transformer', 'gnn', 'foundation', 'hybrid', 'ensemble'])
    parser.add_argument('--checkpoint', type=str, 
                        default='checkpoints/best_foundation.pt')
    parser.add_argument('--data_path', type=str, default=None,
                        help="Training data .h5ad (for control mean and gene names)")
    parser.add_argument('--ensemble_config', type=str, 
                        default='results/ensemble_config.json')
    parser.add_argument('--output', type=str, default='submission.h5ad')
    parser.add_argument('--n_cells', type=int, default=100)
    parser.add_argument('--n_control', type=int, default=500,
                        help="Number of control cells to include")
    parser.add_argument('--noise_std', type=float, default=0.05,
                        help="Noise std for prediction diversity")
    parser.add_argument('--test_perts_path', type=str, default=None,
                        help='Path to text file with one test perturbation name per line')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Seeded RNG for reproducible noise
    rng = np.random.default_rng(seed=args.seed)
    
    # Try to load pert_to_id and edge_index from checkpoint
    ckpt_pert_to_id = None
    ckpt_edge_index = None
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        ckpt_pert_to_id = ckpt.get('pert_to_id', None)
        ckpt_edge_index = ckpt.get('edge_index', None)
    
    # Load training data
    control_X_raw = None
    if args.data_path and os.path.exists(args.data_path):
        print(f"Loading training data: {args.data_path}")
        adata = ad.read_h5ad(args.data_path)
        gene_names = list(adata.var_names)
        n_genes = len(gene_names)
        
        control_mask = adata.obs['is_control'].values.astype(bool)
        control_X = adata[control_mask].X
        if hasattr(control_X, 'toarray'):
            control_X = control_X.toarray()
        control_X_raw = np.array(control_X, dtype=np.float32)
        control_mean = control_X_raw.mean(axis=0).flatten()
        
        # Use pert_to_id from checkpoint (global mapping) if available
        if ckpt_pert_to_id is not None:
            pert_to_id = ckpt_pert_to_id
            n_perts = len(pert_to_id)
        else:
            all_non_ctrl = sorted([p for p in adata.obs['perturbation'].unique() if p != 'CONTROL'])
            pert_to_id = {p: i for i, p in enumerate(all_non_ctrl)}
            n_perts = len(pert_to_id)
        
        # Determine test perturbations
        if args.test_perts_path and os.path.exists(args.test_perts_path):
            with open(args.test_perts_path) as f:
                test_perts = [line.strip() for line in f if line.strip()]
            print(f"Predicting {len(test_perts)} test perturbations from {args.test_perts_path}")
        else:
            print("[Warning] No test_perts_path provided. Predicting training perturbations only.")
            test_perts = sorted([p for p in adata.obs['perturbation'].unique() 
                                if p != 'CONTROL'])
    else:
        n_genes = 1000
        n_perts = 50
        if os.path.exists(args.checkpoint):
            ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
            config = ckpt.get('config', {})
            n_genes = config.get('n_genes', n_genes)
            n_perts = config.get('n_perturbations', n_perts)
        
        gene_names = [f"gene_{i}" for i in range(n_genes)]
        test_perts = [f"GENE_{i}" for i in range(1, n_perts + 1)]
        pert_to_id = {p: i for i, p in enumerate(test_perts)}
        control_mean = np.zeros(n_genes, dtype=np.float32)
    
    print(f"Genes: {n_genes}, Perturbations: {n_perts}")
    
    # Generate predictions
    if args.model == 'ensemble':
        print("\nGenerating ensemble predictions...")
        model_preds = {}
        
        model = load_model('foundation', args.checkpoint, n_genes, n_perts, 
                          edge_index=ckpt_edge_index, device=device)
        neural_preds = predict_with_model(
            model, control_mean, test_perts, pert_to_id, 
            args.n_cells, device, noise_std=args.noise_std, rng=rng
        )
        model_preds['Foundation'] = neural_preds
        
        if args.data_path and os.path.exists(args.data_path):
            ps = PerturbationSpecificBaseline()
            ps.fit(adata)
            ps_preds = {}
            for pert in test_perts:
                ps_preds[pert] = ps.predict([pert], n_cells_per_perturbation=args.n_cells)
            model_preds['PertSpecific'] = ps_preds
        
        predictions = predict_with_ensemble(model_preds, args.ensemble_config)
    else:
        model = load_model(args.model, args.checkpoint, n_genes, n_perts,
                          edge_index=ckpt_edge_index, device=device)
        predictions = predict_with_model(
            model, control_mean, test_perts, pert_to_id,
            args.n_cells, device, noise_std=args.noise_std, rng=rng
        )
    
    # Build submission (now includes control cells)
    adata_sub = build_submission_adata(
        predictions, gene_names, args.n_cells,
        control_expr=control_X_raw if control_X_raw is not None else control_mean,
        n_control_cells=args.n_control
    )
    
    # Validate
    is_valid = validate_submission(adata_sub)
    
    # Save — try cell_eval .vcc format first, fall back to .h5ad
    output_path = args.output
    try:
        from cell_eval import prep
        vcc_path = output_path.replace('.h5ad', '.vcc')
        prep.generate_submission(adata_sub, vcc_path)
        print(f"\n[cell_eval] Generated .vcc submission: {vcc_path}")
        output_path = vcc_path
    except ImportError:
        adata_sub.write_h5ad(output_path)
        print(f"\n[Fallback] cell_eval not installed, saved as .h5ad")
    except Exception as e:
        adata_sub.write_h5ad(output_path)
        print(f"\n[Fallback] cell_eval failed ({e}), saved as .h5ad")
    
    n_ctrl = int((adata_sub.obs['is_control'] == True).sum())
    n_pert = int((adata_sub.obs['is_control'] == False).sum())
    print(f"\n{'='*60}")
    print(f"  SUBMISSION GENERATED")
    print(f"  File: {output_path}")
    print(f"  Shape: {adata_sub.shape}")
    print(f"  Control cells: {n_ctrl}")
    print(f"  Perturbed cells: {n_pert}")
    print(f"  Perturbations: {adata_sub.obs['perturbation'].nunique() - (1 if n_ctrl > 0 else 0)}")
    print(f"  Valid: {'✅' if is_valid else '❌'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
