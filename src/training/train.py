"""
Universal training loop for the Virtual Cell Challenge.

Supports:
    - PerturbationTransformer and BiologicalGNN models
    - Delta learning with DeltaLearningDataset
    - CompositeLoss (MSE/MAE + Contrastive/Triplet + DE)
    - Mixed precision training (AMP) for GPU efficiency
    - Data augmentation (Gaussian noise, Mixup, interpolation)
    - Checkpoint saving (best model by validation loss)
    - Learning rate scheduling (cosine annealing with warmup)
    - Optional W&B logging
    - Reproducible via seed setting
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
import argparse

# Proper package imports
from src.models.transformer import PerturbationTransformer
from src.models.gnn import BiologicalGNN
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
from src.data.augmentation import augment_perturbation_data
from src.utils.seed import set_seed
from src.utils.config import VCCConfig


def train_one_epoch(model, loader, optimizer, criterion, device, epoch,
                    return_embeddings=False, scaler=None, use_amp=False):
    """
    Train for one epoch with optional mixed precision.
    
    Args:
        scaler: GradScaler for AMP (None = no AMP)
        use_amp: Whether to use autocast
    
    Returns:
        dict with average losses for the epoch
    """
    model.train()
    running_losses = {}
    n_batches = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)
    for batch in pbar:
        expr, pert_idx, target = batch
        expr = expr.to(device)
        pert_idx = pert_idx.to(device)
        target = target.to(device)
        
        optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
        
        # Forward pass with optional AMP
        with autocast(enabled=use_amp):
            if return_embeddings:
                pred, embeddings = model(expr, pert_idx)
            else:
                pred = model(expr, pert_idx)
                embeddings = None
            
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
        
        # Backward with AMP scaler
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        for k, v in loss_dict.items():
            running_losses[k] = running_losses.get(k, 0) + v
        n_batches += 1
        
        pbar.set_postfix({'loss': f"{loss_dict['total']:.4f}"})
    
    avg_losses = {k: v / max(n_batches, 1) for k, v in running_losses.items()}
    return avg_losses


def validate(model, loader, criterion, device, return_embeddings=False):
    """
    Validate on held-out data.
    
    Returns:
        dict with average losses
    """
    model.eval()
    running_losses = {}
    n_batches = 0
    
    with torch.no_grad():
        for batch in loader:
            expr, pert_idx, target = batch
            expr = expr.to(device)
            pert_idx = pert_idx.to(device)
            target = target.to(device)
            
            if return_embeddings:
                pred, embeddings = model(expr, pert_idx)
            else:
                pred = model(expr, pert_idx)
                embeddings = None
            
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
    
    avg_losses = {k: v / max(n_batches, 1) for k, v in running_losses.items()}
    return avg_losses


def build_scheduler(optimizer, scheduler_type, epochs, warmup_epochs, steps_per_epoch):
    """Build learning rate scheduler."""
    if scheduler_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
        )
    elif scheduler_type == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
    elif scheduler_type == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, epochs // 3), gamma=0.5
        )
    else:
        scheduler = None
    
    return scheduler


def main():
    parser = argparse.ArgumentParser(description="VCC Training Pipeline")
    parser.add_argument('--model', type=str, default='transformer',
                        choices=['transformer', 'gnn'])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--alpha', type=float, default=1.0,
                        help="Reconstruction loss weight")
    parser.add_argument('--beta', type=float, default=0.1,
                        help="Discrimination loss weight")
    parser.add_argument('--gamma', type=float, default=0.05,
                        help="DE loss weight")
    parser.add_argument('--discrimination', type=str, default='contrastive',
                        choices=['contrastive', 'triplet'],
                        help="PDS loss type")
    parser.add_argument('--reconstruction', type=str, default='mae',
                        choices=['mae', 'wmse'],
                        help="Reconstruction loss type: 'mae' (0.5*MAE+0.5*MSE) or 'wmse' (variance-weighted MSE)")
    parser.add_argument('--edge_source', type=str, default='coexpression',
                        choices=['coexpression', 'causal'],
                        help="GRN edge source for GNN: 'coexpression' or 'causal' (RENGE-style)")
    parser.add_argument('--seed', type=int, default=42)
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
    parser.add_argument('--preload_data', action='store_true',
                        help="Load perturbed rows into memory; use only for tiny smoke data")
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--use_embeddings', action='store_true',
                        help="Enable discrimination loss with model embeddings")
    parser.add_argument('--amp', action='store_true',
                        help="Enable mixed precision training (AMP)")
    parser.add_argument('--augment', type=int, default=1,
                        help="Augmentation factor (1=none, 3=3x data)")
    parser.add_argument('--wandb', action='store_true',
                        help="Enable W&B logging")
    args = parser.parse_args()
    
    # --- Setup ---
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Optional W&B
    if args.wandb:
        try:
            import wandb
            wandb.init(project="virtual-cell-challenge",
                      config=vars(args))
        except ImportError:
            print("[Warning] wandb not installed, skipping logging")
            args.wandb = False
    
    # --- Data ---
    if args.data_path and os.path.exists(args.data_path):
        import anndata as ad
        print(f"Loading data from {args.data_path}...")
        adata = ad.read_h5ad(args.data_path)
    elif args.use_mock_data:
        print("No data path provided; generating mock data because --use_mock_data was set...")
        adata = generate_mock_anndata(
            n_cells=800, n_genes=500, n_perturbations=15, seed=args.seed
        )
    else:
        raise ValueError("Provide --data_path or explicitly pass --use_mock_data for a smoke test")
    validate_anndata_contract(
        adata,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
    )
    
    # Optional augmentation
    if args.augment > 1:
        print(f"Augmenting data with factor={args.augment}...")
        adata = augment_perturbation_data(
            adata,
            augmentation_factor=args.augment,
            seed=args.seed,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
        )
    
    # Create dataloaders with delta learning
    train_loader, val_loader, train_ds, split = create_dataloaders(
        adata, batch_size=args.batch_size, delta=True,
        val_split=0.2, seed=args.seed, return_split=True,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
        preload=args.preload_data,
    )
    
    n_genes = train_ds.n_genes
    n_perts = train_ds.n_perturbations
    
    # --- Model ---
    return_embeddings = args.use_embeddings
    edge_index = None  # Only set for GNN
    
    if args.model == 'transformer':
        model = PerturbationTransformer(
            n_genes=n_genes,
            n_perturbations=n_perts + 1,  # +1 for unknown padding slot (C3)
            d_model=256,
            nhead=4,
            num_layers=4,
            dropout=0.1,
            return_embeddings=return_embeddings,
        )
    elif args.model == 'gnn':
        # Build real GRN edges from training data
        from src.data.biological_knowledge import build_grn_edges
        edge_train_mask = mask_for_perturbations(
            adata,
            split.train_perturbations,
            include_control=True,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
        )
        edge_adata = adata[edge_train_mask].copy()
        control_mask = control_mask_for_anndata(
            edge_adata,
            pert_col=args.pert_col,
            control_col=args.control_col,
            control_label=args.control_label,
        )
        control_X = edge_adata[control_mask].X
        if hasattr(control_X, 'toarray'):
            control_X = control_X.toarray()
        control_X = np.array(control_X, dtype=np.float32)
        
        if args.edge_source == 'causal':
            # RENGE-style: use perturbation knockdowns to infer directed edges
            full_X = edge_adata.X
            if hasattr(full_X, 'toarray'):
                full_X = full_X.toarray()
            full_X = np.array(full_X, dtype=np.float32)
            pert_labels = edge_adata.obs[args.pert_col].astype(str).values
            edge_index, edge_weights = build_grn_edges(
                gene_names=list(edge_adata.var_names),
                sources=["causal"],
                expression_matrix=full_X,
                perturbation_labels=pert_labels,
                control_label=args.control_label,
                max_edges=100000,
            )
        else:
            edge_index, edge_weights = build_grn_edges(
                gene_names=list(edge_adata.var_names),
                sources=["coexpression"],
                expression_matrix=control_X,
                control_label=args.control_label,
                coexpression_top_k=15,
                max_edges=100000,
            )
        model = BiologicalGNN(
            n_genes=n_genes,
            n_perturbations=n_perts + 1,  # +1 for unknown padding slot (C3)
            edge_index=edge_index,
            hidden_dim=128,
            n_layers=3,
            dropout=0.1,
            return_embeddings=return_embeddings,
            gene_names=list(adata.var_names),
            pert_to_id=train_ds.pert_to_id,
        )
    
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model}, Parameters: {n_params:,}")
    
    # --- Optimizer & Loss ---
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion = CompositeLoss(
        alpha=args.alpha,
        beta=args.beta if return_embeddings else 0.0,
        gamma=args.gamma,
        discrimination_type=args.discrimination,
        reconstruction_type=args.reconstruction,
    )
    
    scheduler = build_scheduler(
        optimizer, "cosine", args.epochs, warmup_epochs=5,
        steps_per_epoch=len(train_loader)
    )
    
    # Mixed precision
    use_amp = args.amp and device.type == 'cuda'
    scaler = GradScaler() if use_amp else None
    if use_amp:
        print("[AMP] Mixed precision training enabled")
    
    # --- Training Loop ---
    best_val_loss = float('inf')
    patience_counter = 0
    history = []
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Loss weights: alpha={args.alpha}, beta={args.beta}, gamma={args.gamma}")
    print(f"{'='*60}")
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_losses = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            epoch, return_embeddings, scaler=scaler, use_amp=use_amp
        )
        
        # Validate
        val_losses = validate(
            model, val_loader, criterion, device, return_embeddings
        )
        
        # Scheduler step
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_losses['total'])
            else:
                scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {train_losses['total']:.4f} | "
              f"Val: {val_losses['total']:.4f} | "
              f"LR: {current_lr:.2e}")
        
        epoch_record = {
            'epoch': epoch,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'lr': current_lr,
        }
        history.append(epoch_record)
        
        # W&B logging
        if args.wandb:
            import wandb
            wandb.log({
                'epoch': epoch,
                'train_loss': train_losses['total'],
                'val_loss': val_losses['total'],
                'lr': current_lr,
                **{f'train_{k}': v for k, v in train_losses.items()},
                **{f'val_{k}': v for k, v in val_losses.items()},
            })
        
        # Checkpoint (save best)
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            patience_counter = 0
            
            checkpoint_path = os.path.join(
                args.checkpoint_dir, f'best_{args.model}.pt'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'pert_to_id': train_ds.pert_to_id,
                'gene_names': list(adata.var_names),
                'edge_index': edge_index.cpu() if args.model == 'gnn' else None,
                'feature_gene_names': list(adata.var_names),
                'output_gene_names': list(adata.var_names),
                'split': split.to_dict(),
                'config': {
                    'model_type': args.model,
                    'n_genes': n_genes,
                    'n_perturbations': n_perts,
                    'model_n_perturbations': n_perts + 1,
                    'control_label': args.control_label,
                    'pert_col': args.pert_col,
                    'control_col': args.control_col,
                    'edge_source': args.edge_source if args.model == 'gnn' else None,
                },
            }, checkpoint_path)
            print(f"  OK: Saved best model (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"Early stopping at epoch {epoch} (patience=10)")
                break
    
    # Save training history
    history_path = os.path.join(args.checkpoint_dir, f'{args.model}_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2, default=float)
    
    print(f"\n{'='*60}")
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {args.checkpoint_dir}/best_{args.model}.pt")
    print(f"History: {history_path}")
    
    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == '__main__':
    main()
