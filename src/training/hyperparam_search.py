"""
Hyperparameter optimization for VCC models.

Implements grid search and random search over key hyperparameters.
Logs all trials to JSON for later analysis.

Key hyperparameters to tune:
    - Learning rate
    - Loss weights (alpha, beta, gamma)
    - Model architecture (d_model, nhead, num_layers)
    - Training schedule (epochs per phase, warmup)
"""

import os
import sys
import json
import itertools
import numpy as np
import torch
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

from src.models.foundation_adapter import FoundationModelAdapter
from src.training.loss import CompositeLoss
from src.data.mock_data import generate_mock_anndata
from src.data.contracts import DEFAULT_CONTROL_COL, DEFAULT_CONTROL_LABEL, DEFAULT_PERT_COL
from src.data.dataset import create_dataloaders
from src.utils.seed import set_seed


@dataclass
class HyperparamConfig:
    """Single hyperparameter configuration."""
    lr: float = 1e-4
    alpha: float = 1.0
    beta: float = 0.1
    gamma: float = 0.05
    d_model: int = 256
    nhead: int = 4
    num_layers: int = 4
    dropout: float = 0.1
    batch_size: int = 32
    epochs: int = 10
    weight_decay: float = 1e-5
    backbone: str = "scratch"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_search_space(mode: str = "random",
                          n_trials: int = 20,
                          seed: int = 42) -> List[HyperparamConfig]:
    """
    Generate hyperparameter configurations to search.
    
    Args:
        mode: "grid" | "random"
        n_trials: Number of random configs (for random mode)
        seed: Random seed
        
    Returns:
        List of HyperparamConfig objects
    """
    if mode == "grid":
        # Small grid for systematic search
        grid = {
            'lr': [1e-3, 5e-4, 1e-4],
            'alpha': [1.0],
            'beta': [0.05, 0.1, 0.2],
            'gamma': [0.01, 0.05, 0.1],
            'd_model': [128, 256],
            'num_layers': [3, 4],
        }
        
        keys = list(grid.keys())
        values = list(grid.values())
        configs = []
        
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            # Ensure nhead divides d_model
            params['nhead'] = min(4, params['d_model'] // 64)
            if params['nhead'] < 1:
                params['nhead'] = 1
            configs.append(HyperparamConfig(**params))
        
        return configs
    
    elif mode == "random":
        rng = np.random.RandomState(seed)
        configs = []
        
        for _ in range(n_trials):
            lr = float(10 ** rng.uniform(-4, -2.5))
            d_model = int(rng.choice([128, 192, 256, 384]))
            nhead = min(8, max(1, d_model // 64))
            
            config = HyperparamConfig(
                lr=lr,
                alpha=1.0,
                beta=float(10 ** rng.uniform(-2, -0.5)),
                gamma=float(10 ** rng.uniform(-2.5, -0.5)),
                d_model=d_model,
                nhead=nhead,
                num_layers=int(rng.choice([2, 3, 4, 5, 6])),
                dropout=float(rng.choice([0.05, 0.1, 0.15, 0.2])),
                batch_size=int(rng.choice([16, 32, 64])),
                epochs=10,
                weight_decay=float(10 ** rng.uniform(-6, -3)),
            )
            configs.append(config)
        
        return configs
    
    else:
        raise ValueError(f"Unknown search mode: {mode}")


def evaluate_config(config: HyperparamConfig, train_loader, val_loader,
                    n_genes: int, n_perts: int,
                    device: torch.device,
                    max_epochs: int = None) -> Dict[str, Any]:
    """
    Train and evaluate a single hyperparameter configuration.
    
    Returns:
        Dict with config, best_val_loss, training_time, etc.
    """
    epochs = max_epochs or config.epochs
    
    # Build model
    model = FoundationModelAdapter.from_pretrained(
        backbone_type=config.backbone,
        n_genes=n_genes,
        n_perturbations=n_perts + 1,
        d_model=config.d_model,
        nhead=config.nhead,
        num_backbone_layers=config.num_layers,
        dropout=config.dropout,
        return_embeddings=True,
    ).to(device)
    
    criterion = CompositeLoss(
        alpha=config.alpha,
        beta=config.beta,
        gamma=config.gamma,
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=config.lr * 0.01
    )
    
    best_val_loss = float('inf')
    
    import time
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        for batch in train_loader:
            expr, pert_idx, target = [b.to(device) for b in batch]
            optimizer.zero_grad()
            
            output = model(expr, pert_idx)
            if isinstance(output, tuple):
                pred, emb = output
            else:
                pred, emb = output, None
            
            loss, _ = criterion(
                pred_expr=pred,
                true_expr=expr + target,
                embeddings=emb,
                perturbation_ids=pert_idx,
                pred_delta=pred - expr,
                true_delta=target,
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        scheduler.step()
        
        # Validate
        model.eval()
        val_loss_total = 0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                expr, pert_idx, target = [b.to(device) for b in batch]
                output = model(expr, pert_idx)
                if isinstance(output, tuple):
                    pred, emb = output
                else:
                    pred, emb = output, None
                
                loss, _ = criterion(
                    pred_expr=pred,
                    true_expr=expr + target,
                    embeddings=emb,
                    perturbation_ids=pert_idx,
                    pred_delta=pred - expr,
                    true_delta=target,
                )
                val_loss_total += loss.item()
                n_val += 1
        
        val_loss = val_loss_total / max(n_val, 1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
    
    elapsed = time.time() - start_time
    n_params = sum(p.numel() for p in model.parameters())
    
    # Cleanup
    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return {
        'config': config.to_dict(),
        'best_val_loss': best_val_loss,
        'training_time_seconds': elapsed,
        'n_params': n_params,
    }


def run_hyperparameter_search(search_mode: str = "random",
                               n_trials: int = 10,
                               max_epochs_per_trial: int = 5,
                               data_path: str = None,
                               use_mock_data: bool = False,
                               n_cells: int = 400,
                               n_genes: int = 300,
                               n_perts: int = 10,
                               pert_col: str = DEFAULT_PERT_COL,
                               control_col: str = DEFAULT_CONTROL_COL,
                               control_label: str = DEFAULT_CONTROL_LABEL,
                               seed: int = 42,
                               results_path: str = "results/hp_search.json"):
    """
    Run hyperparameter search and save results.
    """
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Generate data once
    if data_path and os.path.exists(data_path):
        import anndata as ad
        adata = ad.read_h5ad(data_path)
        print(f"[HP Search] Real data: {adata.n_obs} x {adata.n_vars}")
    elif use_mock_data:
        print("[HP Search] WARNING: Using mock data - results NOT transferable to real data")
        adata = generate_mock_anndata(n_cells=n_cells, n_genes=n_genes, n_perturbations=n_perts)
    else:
        raise ValueError("Provide data_path or explicitly set use_mock_data=True for a smoke test")
    train_loader, val_loader, train_ds = create_dataloaders(
        adata,
        batch_size=32,
        delta=True,
        val_split=0.2,
        seed=seed,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    
    n_genes_actual = train_ds.n_genes
    n_perts_actual = train_ds.n_perturbations
    
    # Generate search space
    configs = generate_search_space(search_mode, n_trials, seed)
    print(f"\nSearching {len(configs)} configurations ({search_mode} mode)...")
    print(f"{'='*60}")
    
    results = []
    
    for i, config in enumerate(configs):
        print(f"\n[Trial {i+1}/{len(configs)}] "
              f"lr={config.lr:.1e}, d={config.d_model}, "
              f"L={config.num_layers}, beta={config.beta:.3f}, gamma={config.gamma:.3f}")
        
        try:
            result = evaluate_config(
                config, train_loader, val_loader,
                n_genes_actual, n_perts_actual, device,
                max_epochs=max_epochs_per_trial,
            )
            results.append(result)
            print(f"  -> val_loss={result['best_val_loss']:.4f} "
                  f"({result['training_time_seconds']:.1f}s, "
                  f"{result['n_params']:,} params)")
        except Exception as e:
            print(f"  -> FAILED: {e}")
            results.append({
                'config': config.to_dict(),
                'best_val_loss': float('inf'),
                'error': str(e),
            })
    
    # Sort by val loss
    results.sort(key=lambda x: x.get('best_val_loss', float('inf')))
    
    # Print top 5
    print(f"\n{'='*60}")
    print(f"  TOP 5 CONFIGURATIONS")
    print(f"{'='*60}")
    for i, r in enumerate(results[:5]):
        c = r['config']
        print(f"  #{i+1}: val_loss={r['best_val_loss']:.4f} | "
              f"lr={c['lr']:.1e}, d={c['d_model']}, "
              f"L={c['num_layers']}, beta={c['beta']:.3f}, gamma={c['gamma']:.3f}")
    
    # Save
    os.makedirs(os.path.dirname(results_path) if os.path.dirname(results_path) else '.', exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump({
            'search_mode': search_mode,
            'n_trials': len(results),
            'timestamp': datetime.now().isoformat(),
            'results': results,
        }, f, indent=2, default=float)
    print(f"\nResults saved to {results_path}")
    
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="VCC Hyperparameter Search")
    parser.add_argument('--mode', default='random', choices=['random', 'grid'])
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to .h5ad file')
    parser.add_argument('--use_mock_data', action='store_true',
                        help='Explicitly opt into generated mock data for smoke tests')
    parser.add_argument('--pert_col', type=str, default=DEFAULT_PERT_COL,
                        help='obs column containing perturbation/target labels')
    parser.add_argument('--control_col', type=str, default=DEFAULT_CONTROL_COL,
                        help='Optional obs boolean control column for legacy data')
    parser.add_argument('--control_label', type=str, default=DEFAULT_CONTROL_LABEL,
                        help='Control perturbation label')
    args = parser.parse_args()
    
    run_hyperparameter_search(
        search_mode=args.mode,
        n_trials=args.trials,
        max_epochs_per_trial=args.epochs,
        data_path=args.data_path,
        use_mock_data=args.use_mock_data,
        pert_col=args.pert_col,
        control_col=args.control_col,
        control_label=args.control_label,
        seed=args.seed,
    )
