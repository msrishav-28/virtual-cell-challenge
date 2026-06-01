"""
Progressive fine-tuning pipeline for foundation models.

Implements the 3-phase training protocol:
    Phase 1: Frozen backbone, train head only (fast convergence)
    Phase 2: Unfreeze top N layers, reduce LR (careful adaptation)
    Phase 3: Full fine-tune with very low LR (squeeze last performance)

Usage:
    py -m src.training.finetune --backbone scratch --epochs 10
    py -m src.training.finetune --backbone embeddings --embeddings_path data/gene_embs.npz --epochs 20
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import argparse

from src.models.foundation_adapter import FoundationModelAdapter
from src.training.loss import CompositeLoss
from src.data.mock_data import generate_mock_anndata
from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    validate_anndata_contract,
)
from src.data.dataset import create_dataloaders
from src.utils.seed import set_seed


def train_one_epoch(model, loader, optimizer, criterion, device, epoch,
                    use_embeddings=False):
    """Train for one epoch. Returns avg losses dict."""
    model.train()
    running_losses = {}
    n_batches = 0
    
    pbar = tqdm(loader, desc=f"  Epoch {epoch} [Train]", leave=False)
    for batch in pbar:
        expr, pert_idx, target = batch
        expr = expr.to(device)
        pert_idx = pert_idx.to(device)
        target = target.to(device)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Forward
        output = model(expr, pert_idx)
        if isinstance(output, tuple):
            pred, embeddings = output
        else:
            pred, embeddings = output, None
        
        # Delta computation
        pred_delta = pred - expr
        true_delta = target
        
        # Loss
        loss, loss_dict = criterion(
            pred_expr=pred,
            true_expr=expr + target,
            embeddings=embeddings,
            perturbation_ids=pert_idx,
            pred_delta=pred_delta,
            true_delta=true_delta,
        )
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        for k, v in loss_dict.items():
            running_losses[k] = running_losses.get(k, 0) + v
        n_batches += 1
        pbar.set_postfix({'loss': f"{loss_dict['total']:.4f}"})
    
    return {k: v / max(n_batches, 1) for k, v in running_losses.items()}


def validate(model, loader, criterion, device):
    """Validate. Returns avg losses dict."""
    model.eval()
    running_losses = {}
    n_batches = 0
    
    with torch.no_grad():
        for batch in loader:
            expr, pert_idx, target = batch
            expr = expr.to(device)
            pert_idx = pert_idx.to(device)
            target = target.to(device)
            
            output = model(expr, pert_idx)
            if isinstance(output, tuple):
                pred, embeddings = output
            else:
                pred, embeddings = output, None
            
            pred_delta = pred - expr
            true_delta = target
            
            loss, loss_dict = criterion(
                pred_expr=pred,
                true_expr=expr + target,
                embeddings=embeddings,
                perturbation_ids=pert_idx,
                pred_delta=pred_delta,
                true_delta=true_delta,
            )
            
            for k, v in loss_dict.items():
                running_losses[k] = running_losses.get(k, 0) + v
            n_batches += 1
    
    return {k: v / max(n_batches, 1) for k, v in running_losses.items()}


def run_phase(model, train_loader, val_loader, criterion, device,
              lr, epochs, phase_name, checkpoint_dir,
              use_differential_lr=False, backbone_lr=None,
              checkpoint_metadata=None):
    """Run one training phase with given LR and epochs."""
    print(f"\n{'='*60}")
    print(f"  {phase_name}")
    print(f"  LR: {lr:.1e}, Epochs: {epochs}")
    
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_trainable:,}")
    print(f"{'='*60}")
    
    # Optimizer with optional differential LR
    if use_differential_lr and backbone_lr is not None:
        param_groups = model.get_parameter_groups(
            backbone_lr=backbone_lr, head_lr=lr
        )
        optimizer = optim.AdamW(param_groups, weight_decay=1e-5)
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=1e-5)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )
    
    best_val_loss = float('inf')
    history = []
    
    for epoch in range(1, epochs + 1):
        train_losses = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        val_losses = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch:3d}/{epochs} | "
              f"Train: {train_losses['total']:.4f} | "
              f"Val: {val_losses['total']:.4f} | "
              f"LR: {current_lr:.2e}")
        
        history.append({
            'epoch': epoch,
            'phase': phase_name,
            'train_loss': train_losses['total'],
            'val_loss': val_losses['total'],
        })
        
        # Save best
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            ckpt_path = os.path.join(checkpoint_dir, f'best_foundation.pt')
            payload = {
                'epoch': epoch,
                'phase': phase_name,
                'model_state_dict': model.state_dict(),
                'val_loss': best_val_loss,
                'backbone': model.backbone_name,
            }
            if checkpoint_metadata:
                payload.update(checkpoint_metadata)
            torch.save(payload, ckpt_path)
            print(f"    OK: Best model saved (val_loss={best_val_loss:.4f})")
    
    return best_val_loss, history


def main():
    parser = argparse.ArgumentParser(description="VCC Foundation Model Fine-tuning")
    parser.add_argument('--backbone', type=str, default='scratch',
                        choices=['scratch', 'embeddings'])
    parser.add_argument('--embeddings_path', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=10,
                        help="Total epochs (split across phases)")
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--use_mock_data', action='store_true',
                        help="Explicitly opt into generated mock data for smoke tests")
    parser.add_argument('--pert_col', type=str, default=DEFAULT_PERT_COL,
                        help="obs column containing perturbation/target labels")
    parser.add_argument('--control_col', type=str, default=DEFAULT_CONTROL_COL,
                        help="Optional obs boolean control column for legacy data")
    parser.add_argument('--control_label', type=str, default=DEFAULT_CONTROL_LABEL,
                        help="Control perturbation label")
    parser.add_argument('--preload_data', action='store_true',
                        help="Load perturbed rows into memory; use only for tiny smoke data")
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.05)
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    print(f"Device: {device}")
    
    # Data
    if args.data_path and os.path.exists(args.data_path):
        import anndata as ad
        adata = ad.read_h5ad(args.data_path)
    elif args.use_mock_data:
        print("Generating mock data...")
        adata = generate_mock_anndata(n_cells=800, n_genes=500, n_perturbations=15)
    else:
        raise ValueError("Provide --data_path or explicitly pass --use_mock_data for a smoke test")
    validate_anndata_contract(
        adata,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    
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
    
    # Model
    use_embeddings = args.backbone != 'scratch'
    model = FoundationModelAdapter.from_pretrained(
        backbone_type=args.backbone,
        n_genes=n_genes,
        n_perturbations=n_perts + 1,
        d_model=args.d_model,
        embeddings_path=args.embeddings_path,
        return_embeddings=True,
    )
    model = model.to(device)
    checkpoint_metadata = {
        'pert_to_id': train_ds.pert_to_id,
        'gene_names': list(adata.var_names),
        'feature_gene_names': list(adata.var_names),
        'output_gene_names': list(adata.var_names),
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
    }
    
    # Loss
    criterion = CompositeLoss(alpha=args.alpha, beta=args.beta, gamma=args.gamma)
    
    # === Progressive Fine-tuning ===
    total_epochs = args.epochs
    all_history = []
    
    # Allocate epochs to phases
    if args.backbone in ['scgpt', 'geneformer', 'embeddings']:
        # Phase 1: frozen backbone (40% of epochs)
        # Phase 2: partial unfreeze (40% of epochs)
        # Phase 3: full fine-tune (20% of epochs)
        p1_epochs = max(1, int(total_epochs * 0.4))
        p2_epochs = max(1, int(total_epochs * 0.4))
        p3_epochs = max(1, total_epochs - p1_epochs - p2_epochs)
        
        # Phase 1: Frozen backbone
        model.freeze_backbone()
        best, hist = run_phase(
            model, train_loader, val_loader, criterion, device,
            lr=args.lr, epochs=p1_epochs,
            phase_name="Phase 1: Head Only (Backbone Frozen)",
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_metadata=checkpoint_metadata,
        )
        all_history.extend(hist)
        
        # Phase 2: Unfreeze top 2 layers
        model.unfreeze_backbone(n_layers=2)
        best, hist = run_phase(
            model, train_loader, val_loader, criterion, device,
            lr=args.lr * 0.1, epochs=p2_epochs,
            phase_name="Phase 2: Partial Unfreeze (Top 2 Layers)",
            checkpoint_dir=args.checkpoint_dir,
            use_differential_lr=True,
            backbone_lr=args.lr * 0.01,
            checkpoint_metadata=checkpoint_metadata,
        )
        all_history.extend(hist)
        
        # Phase 3: Full fine-tune
        model.unfreeze_backbone(-1)
        best, hist = run_phase(
            model, train_loader, val_loader, criterion, device,
            lr=args.lr * 0.01, epochs=p3_epochs,
            phase_name="Phase 3: Full Fine-tune",
            checkpoint_dir=args.checkpoint_dir,
            use_differential_lr=True,
            backbone_lr=args.lr * 0.001,
            checkpoint_metadata=checkpoint_metadata,
        )
        all_history.extend(hist)
    else:
        # Scratch: single phase, all unfrozen
        best, hist = run_phase(
            model, train_loader, val_loader, criterion, device,
            lr=args.lr, epochs=total_epochs,
            phase_name="Training from Scratch",
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_metadata=checkpoint_metadata,
        )
        all_history.extend(hist)
    
    # Save history
    history_path = os.path.join(args.checkpoint_dir, 'finetune_history.json')
    with open(history_path, 'w') as f:
        json.dump(all_history, f, indent=2, default=float)
    
    print(f"\n{'='*60}")
    print(f"  FINE-TUNING COMPLETE")
    print(f"  Best val loss: {best:.4f}")
    print(f"  Checkpoint: {args.checkpoint_dir}/best_foundation.pt")
    print(f"  History: {history_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
