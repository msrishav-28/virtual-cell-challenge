"""
End-to-end pipeline: train all models, evaluate, ensemble, and generate submission.

This is the master script that ties the entire VCC pipeline together.

Usage:
    py scripts/run_full_pipeline.py
    py scripts/run_full_pipeline.py --data_path data/raw/train.h5ad --epochs 50
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.baseline import (
    CellMeanBaseline, PerturbationSpecificBaseline,
    KNNPerturbationPredictor, LinearRegressionBaseline,
)
from src.models.foundation_adapter import FoundationModelAdapter
from src.models.ensemble import NumpyEnsemble, optimize_ensemble_weights
from src.models.pretrained_embeddings import generate_random_embeddings, save_embeddings
from src.training.loss import CompositeLoss
from src.data.mock_data import generate_mock_anndata
from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
    mask_for_perturbations,
    validate_anndata_contract,
)
from src.data.dataset import create_dataloaders
from src.evaluation.metrics import evaluate_perturbations
from src.utils.seed import set_seed


def train_foundation_model(train_loader, val_loader, n_genes, n_perts,
                           device, args, pert_to_id, gene_names, split):
    """Train the foundation model adapter."""
    print("\n" + "="*60)
    print("  TRAINING FOUNDATION MODEL")
    print("="*60)
    
    model = FoundationModelAdapter.from_pretrained(
        backbone_type=args.backbone,
        n_genes=n_genes,
        n_perturbations=n_perts + 1,  # +1 for unknown padding slot (C3)
        d_model=args.d_model,
        return_embeddings=True,
        embeddings_path=args.embeddings_path,
    ).to(device)
    
    criterion = CompositeLoss(alpha=1.0, beta=0.1, gamma=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_loss = 0
        n_batch = 0
        for batch in train_loader:
            expr, pert_idx, target = [b.to(device) for b in batch]
            optimizer.zero_grad()
            
            output = model(expr, pert_idx)
            pred, emb = output if isinstance(output, tuple) else (output, None)
            
            loss, _ = criterion(
                pred_expr=pred, true_expr=expr + target,
                embeddings=emb, perturbation_ids=pert_idx,
                pred_delta=pred - expr, true_delta=target,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            n_batch += 1
        
        scheduler.step()
        
        # Validate
        model.eval()
        val_loss = 0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                expr, pert_idx, target = [b.to(device) for b in batch]
                output = model(expr, pert_idx)
                pred, emb = output if isinstance(output, tuple) else (output, None)
                loss, _ = criterion(
                    pred_expr=pred, true_expr=expr + target,
                    embeddings=emb, perturbation_ids=pert_idx,
                    pred_delta=pred - expr, true_delta=target,
                )
                val_loss += loss.item()
                n_val += 1
        
        avg_train = train_loss / max(n_batch, 1)
        avg_val = val_loss / max(n_val, 1)
        
        if epoch % max(1, args.epochs // 5) == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{args.epochs} | "
                  f"Train: {avg_train:.4f} | Val: {avg_val:.4f}")
        
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_loss': best_val_loss,
                'epoch': epoch,
                'pert_to_id': dict(pert_to_id),
                'gene_names': list(gene_names),
                'feature_gene_names': list(gene_names),
                'output_gene_names': list(gene_names),
                'split': split.to_dict(),
                'config': {
                    'model_type': 'foundation',
                    'backbone': args.backbone,
                    'n_genes': n_genes,
                    'n_perturbations': n_perts,
                    'model_n_perturbations': n_perts + 1,
                    'd_model': args.d_model,
                    'control_label': args.control_label,
                    'pert_col': args.pert_col,
                    'control_col': args.control_col,
                },
            }, os.path.join(args.checkpoint_dir, 'best_foundation.pt'))
    
    print(f"  Best val loss: {best_val_loss:.4f}")
    return model


def generate_neural_predictions(model, adata, device, pert_to_id,
                                 n_cells_per_pert=50, test_perts=None,
                                 n_model_perturbations=None,
                                 pert_col=DEFAULT_PERT_COL,
                                 control_col=DEFAULT_CONTROL_COL,
                                 control_label=DEFAULT_CONTROL_LABEL):
    """Generate per-perturbation predictions from trained neural model."""
    model.eval()
    
    control_mask = control_mask_for_anndata(
        adata,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    control_X = adata[control_mask].X
    if hasattr(control_X, 'toarray'):
        control_X = control_X.toarray()
    control_mean = np.array(control_X.mean(axis=0)).flatten()
    
    control_tensor = torch.tensor(control_mean, dtype=torch.float32).to(device)
    
    if test_perts is None:
        perts = sorted([p for p in adata.obs[pert_col].astype(str).unique() if p != control_label])
    else:
        perts = sorted(test_perts)
    unknown_id = len(pert_to_id)
    if n_model_perturbations is not None and unknown_id >= n_model_perturbations:
        raise RuntimeError("Model has no reserved unknown perturbation embedding")
    
    predictions = {}
    with torch.no_grad():
        for pert in perts:
            pert_id = pert_to_id.get(pert, unknown_id)
            control_batch = control_tensor.unsqueeze(0).repeat(n_cells_per_pert, 1)
            pert_batch = torch.tensor([pert_id] * n_cells_per_pert, dtype=torch.long).to(device)
            
            output = model(control_batch, pert_batch)
            pred = output[0] if isinstance(output, tuple) else output
            predictions[pert] = torch.clamp(pred, min=0).cpu().numpy()
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description="VCC Full Pipeline")
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--use_mock_data', action='store_true',
                        help='Explicitly opt into generated mock data for smoke tests')
    parser.add_argument('--allow_approx_metrics', action='store_true',
                        help='Use non-official local metrics when Cell-Eval is unavailable')
    parser.add_argument('--pert_col', type=str, default=DEFAULT_PERT_COL,
                        help='obs column containing perturbation/target labels')
    parser.add_argument('--control_col', type=str, default=DEFAULT_CONTROL_COL,
                        help='Optional obs boolean control column for legacy data')
    parser.add_argument('--control_label', type=str, default=DEFAULT_CONTROL_LABEL,
                        help='Control perturbation label')
    parser.add_argument('--preload_data', action='store_true',
                        help='Load perturbed rows into memory; use only for tiny smoke data')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--backbone', type=str, default='scratch')
    parser.add_argument('--embeddings_path', type=str, default=None)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_cells', type=int, default=800)
    parser.add_argument('--n_genes', type=int, default=500)
    parser.add_argument('--n_perts', type=int, default=15)
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    print("="*60)
    print("  VIRTUAL CELL CHALLENGE - FULL PIPELINE")
    print(f"  Device: {device}")
    print("="*60)
    
    # ========== 1. DATA ==========
    if args.data_path and os.path.exists(args.data_path):
        import anndata as ad
        adata = ad.read_h5ad(args.data_path)
    elif args.use_mock_data:
        print("\n[1/5] Generating mock data...")
        adata = generate_mock_anndata(
            n_cells=args.n_cells, n_genes=args.n_genes,
            n_perturbations=args.n_perts, seed=args.seed
        )
    else:
        raise ValueError("Provide --data_path or explicitly pass --use_mock_data for a smoke test")
    validate_anndata_contract(
        adata,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    
    print(f"  Data: {adata.shape[0]} cells x {adata.shape[1]} genes")
    
    train_loader, val_loader, train_ds, split = create_dataloaders(
        adata, batch_size=args.batch_size, delta=True, val_split=0.2,
        seed=args.seed, return_split=True,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
        preload=args.preload_data,
    )
    n_genes = train_ds.n_genes
    n_perts = train_ds.n_perturbations
    
    # Ground truth for evaluation - val perts only
    control_mask = control_mask_for_anndata(
        adata,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    control_X = adata[control_mask].X
    if hasattr(control_X, 'toarray'):
        control_X = control_X.toarray()
    control_expr = np.array(control_X)
    
    gt_dict = {}
    test_perts = sorted(split.val_perturbations)
    for pert in test_perts:
        X = adata[adata.obs[args.pert_col].astype(str) == pert].X
        if hasattr(X, 'toarray'):
            X = X.toarray()
        gt_dict[pert] = np.array(X)
    
    # Build train-only adata for baseline fitting (no leakage)
    train_mask = mask_for_perturbations(
        adata,
        split.train_perturbations,
        include_control=True,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    train_adata = adata[train_mask].copy()
    
    # ========== 2. BASELINES ==========
    print("\n[2/5] Evaluating baselines...")
    
    baseline_predictions = {}
    
    # CellMean
    cm = CellMeanBaseline()
    cm.fit(train_adata)
    cm_preds = {}
    for pert in test_perts:
        n = min(50, gt_dict[pert].shape[0])
        cm_preds[pert] = cm.predict([pert], n_cells_per_perturbation=n)
    baseline_predictions['CellMean'] = cm_preds
    
    # PertSpecific - fit on train only
    ps = PerturbationSpecificBaseline()
    ps.fit(train_adata, pert_col=args.pert_col, control_col=args.control_col, control_label=args.control_label)
    ps_preds = {}
    for pert in test_perts:
        n = min(50, gt_dict[pert].shape[0])
        ps_preds[pert] = ps.predict([pert], n_cells_per_perturbation=n)
    baseline_predictions['PertSpecific'] = ps_preds
    
    # LinearReg - fit on train only
    lr_model = LinearRegressionBaseline()
    lr_model.fit(train_adata, pert_col=args.pert_col, control_col=args.control_col, control_label=args.control_label)
    lr_preds = {}
    for pert in test_perts:
        n = min(50, gt_dict[pert].shape[0])
        lr_preds[pert] = lr_model.predict([pert], n_cells_per_perturbation=n)
    baseline_predictions['LinearReg'] = lr_preds
    
    # Evaluate baselines
    for name, preds in baseline_predictions.items():
        print(f"\n  --- {name} ---")
        evaluate_perturbations(
            preds,
            gt_dict,
            control_expr,
            gene_names=list(adata.var_names),
            evaluator="cell_eval",
            allow_approximate=args.allow_approx_metrics,
            pert_col=args.pert_col,
            control_label=args.control_label,
        )
    
    # ========== 3. FOUNDATION MODEL ==========
    print("\n[3/5] Training foundation model...")
    
    # Generate random embeddings for testing if needed
    if args.backbone == 'embeddings' and args.embeddings_path is None:
        emb_path = os.path.join(args.checkpoint_dir, 'test_embeddings.npz')
        embs = generate_random_embeddings(n_genes, dim=args.d_model)
        gene_names = [f"gene_{i}" for i in range(n_genes)]
        save_embeddings(embs, gene_names, emb_path)
        args.embeddings_path = emb_path
    
    model = train_foundation_model(
        train_loader, val_loader, n_genes, n_perts, device, args,
        pert_to_id=train_ds.pert_to_id,
        gene_names=list(adata.var_names),
        split=split,
    )
    
    # Generate neural predictions
    neural_preds = generate_neural_predictions(model, adata, device,
                                                pert_to_id=train_ds.pert_to_id,
                                                n_cells_per_pert=50,
                                                test_perts=test_perts,
                                                n_model_perturbations=n_perts + 1,
                                                pert_col=args.pert_col,
                                                control_col=args.control_col,
                                                control_label=args.control_label)
    baseline_predictions['Foundation'] = neural_preds
    
    print("\n  --- Foundation Model ---")
    evaluate_perturbations(
        neural_preds,
        gt_dict,
        control_expr,
        gene_names=list(adata.var_names),
        evaluator="cell_eval",
        allow_approximate=args.allow_approx_metrics,
        pert_col=args.pert_col,
        control_label=args.control_label,
    )
    
    # ========== 4. ENSEMBLE ==========
    print("\n[4/5] Optimizing ensemble...")
    
    optimal_weights = optimize_ensemble_weights(
        baseline_predictions, gt_dict, metric="mae", n_trials=50
    )
    
    ensemble = NumpyEnsemble(list(baseline_predictions.keys()), optimal_weights)
    ensemble_preds = ensemble.predict_perturbations(baseline_predictions)
    
    print("\n  --- Ensemble ---")
    ensemble_results = evaluate_perturbations(
        ensemble_preds,
        gt_dict,
        control_expr,
        gene_names=list(adata.var_names),
        evaluator="cell_eval",
        allow_approximate=args.allow_approx_metrics,
        save_path='results/ensemble_results.json',
        pert_col=args.pert_col,
        control_label=args.control_label,
    )
    
    ensemble.save('results/ensemble_config.json')
    
    # ========== 5. SUMMARY ==========
    print("\n[5/5] Pipeline complete!")
    print("="*60)
    print("  FINAL RESULTS")
    print("="*60)
    if "global" in ensemble_results:
        print(f"  Ensemble MAE:  {ensemble_results['global']['mae']:.4f}")
        print(f"  Ensemble DES:  {ensemble_results['global']['des']:.4f}")
        print(f"  Ensemble PDS:  {ensemble_results['global']['pds']:.4f}")
        print(f"  Overall Score: {ensemble_results['overall_score']:.4f}")
    else:
        print("  Ensemble metrics written from Cell-Eval aggregate results.")
    print("="*60)
    
    # Save final summary
    summary = {
        'ensemble_results': ensemble_results,
        'ensemble_weights': optimal_weights,
        'n_models': len(baseline_predictions),
        'model_names': list(baseline_predictions.keys()),
    }
    with open('results/pipeline_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=float)


if __name__ == '__main__':
    main()
