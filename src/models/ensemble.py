"""
Ensemble model for combining predictions from multiple models.

Strategy: Weighted average of predictions from Foundation model, GNN,
and statistical baselines. Weights can be learned or set manually.

Key insight from winning solutions:
    - Ensemble of diverse models consistently outperforms single models
    - Use different model types to capture different aspects of biology
    - Stacking (learned weights) > simple averaging
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
import json
import os


class EnsemblePredictor(nn.Module):
    """
    Weighted ensemble of multiple perturbation prediction models.
    
    Supports:
        1. Static weights (manual)
        2. Learned weights (stacking)
        3. Per-gene weights (different models excel at different genes)
    """
    
    def __init__(self, n_models: int, n_genes: int,
                 weight_mode: str = "learned"):
        """
        Args:
            n_models: Number of models in the ensemble
            n_genes: Number of genes
            weight_mode: "static" | "learned" | "per_gene"
        """
        super().__init__()
        self.n_models = n_models
        self.n_genes = n_genes
        self.weight_mode = weight_mode
        
        if weight_mode == "learned":
            # Single learned weight per model
            self.raw_weights = nn.Parameter(torch.ones(n_models) / n_models)
        elif weight_mode == "per_gene":
            # Per-gene weights for each model
            self.raw_weights = nn.Parameter(
                torch.ones(n_models, n_genes) / n_models
            )
        elif weight_mode == "static":
            self.register_buffer(
                'raw_weights',
                torch.ones(n_models) / n_models
            )
        else:
            raise ValueError(f"Unknown weight mode: {weight_mode}")
    
    @property
    def weights(self):
        """Softmax-normalized weights."""
        if self.weight_mode == "per_gene":
            return torch.softmax(self.raw_weights, dim=0)  # (M, G)
        else:
            return torch.softmax(self.raw_weights, dim=0)  # (M,)
    
    def set_static_weights(self, weights: List[float]):
        """Set weights manually (for static mode)."""
        assert len(weights) == self.n_models
        w = torch.tensor(weights, dtype=torch.float32)
        w = w / w.sum()  # Normalize
        if self.weight_mode == "static":
            self.raw_weights.copy_(w)
        else:
            self.raw_weights.data.copy_(w)
    
    def forward(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """
        Combine predictions from multiple models.
        
        Args:
            predictions: List of (B, G) tensors from each model
            
        Returns:
            (B, G) weighted ensemble prediction
        """
        assert len(predictions) == self.n_models
        
        # Stack: (M, B, G)
        stacked = torch.stack(predictions, dim=0)
        
        w = self.weights
        
        if self.weight_mode == "per_gene":
            # w: (M, G) -> (M, 1, G) for broadcasting with (M, B, G)
            w = w.unsqueeze(1)
            result = (stacked * w).sum(dim=0)  # (B, G)
        else:
            # w: (M,) -> (M, 1, 1) for broadcasting
            w = w.view(-1, 1, 1)
            result = (stacked * w).sum(dim=0)  # (B, G)
        
        return result


class NumpyEnsemble:
    """
    NumPy-based ensemble for combining baseline + neural predictions.
    Used during inference when not all models are PyTorch-based.
    """
    
    def __init__(self, model_names: List[str],
                 weights: Optional[Dict[str, float]] = None):
        self.model_names = model_names
        
        if weights is None:
            # Equal weights
            self.weights = {name: 1.0 / len(model_names) for name in model_names}
        else:
            total = sum(weights.values())
            self.weights = {k: v / total for k, v in weights.items()}
    
    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Combine predictions from named models.
        
        Args:
            predictions: {model_name: (n_cells, n_genes) array}
            
        Returns:
            (n_cells, n_genes) weighted ensemble prediction
        """
        result = None
        
        for name in self.model_names:
            if name not in predictions:
                print(f"[Warning] Missing predictions from {name}, skipping")
                continue
            
            pred = predictions[name]
            w = self.weights[name]
            
            if result is None:
                result = pred * w
            else:
                result = result + pred * w
        
        return result
    
    def predict_perturbations(self, per_model_predictions: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        """
        Combine per-perturbation predictions from multiple models.
        Averages each model's predictions to a single mean before ensembling
        to handle different numbers of cells per model.
        
        Args:
            per_model_predictions: {model_name: {pert_name: (n_cells, n_genes)}}
            
        Returns:
            {pert_name: (1, n_genes)} ensemble predictions (mean per perturbation)
        """
        # Get all perturbation names
        all_perts = set()
        for model_preds in per_model_predictions.values():
            all_perts.update(model_preds.keys())
        
        ensemble_preds = {}
        for pert in sorted(all_perts):
            pert_preds = {}
            for model_name in self.model_names:
                if model_name in per_model_predictions:
                    model_preds = per_model_predictions[model_name]
                    if pert in model_preds:
                        # Average to single row to handle shape mismatches
                        pred = model_preds[pert]
                        if pred.ndim == 2 and pred.shape[0] > 1:
                            pred = pred.mean(axis=0, keepdims=True)
                        elif pred.ndim == 1:
                            pred = pred.reshape(1, -1)
                        pert_preds[model_name] = pred
            
            if pert_preds:
                ensemble_preds[pert] = self.predict(pert_preds)
        
        return ensemble_preds
    
    def save(self, path: str):
        """Save ensemble config."""
        config = {
            'model_names': self.model_names,
            'weights': self.weights,
        }
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'NumpyEnsemble':
        """Load ensemble config."""
        with open(path) as f:
            config = json.load(f)
        return cls(config['model_names'], config['weights'])


def optimize_ensemble_weights(predictions: Dict[str, Dict[str, np.ndarray]],
                              ground_truth: Dict[str, np.ndarray],
                              metric: str = "mae",
                              n_trials: int = 100,
                              control_expr: np.ndarray = None) -> Dict[str, float]:
    """
    Find optimal ensemble weights via random search.
    
    Args:
        predictions: {model_name: {pert_name: array}}
        ground_truth: {pert_name: array}
        metric: "mae" | "des" | "pds" — which metric to optimize
        n_trials: Number of random weight combinations to try
        control_expr: (n_ctrl_cells, n_genes) — required for DES metric
        
    Returns:
        {model_name: optimal_weight}
    """
    from src.evaluation.metrics import compute_mae, compute_des, compute_pds
    
    model_names = list(predictions.keys())
    n_models = len(model_names)
    
    # Higher is better for DES/PDS; lower is better for MAE
    best_score = float('inf') if metric == "mae" else float('-inf')
    best_weights = None
    
    rng = np.random.RandomState(42)
    
    for trial in range(n_trials):
        # Random Dirichlet weights
        raw = rng.dirichlet(np.ones(n_models))
        weights = {name: float(raw[i]) for i, name in enumerate(model_names)}
        
        ensemble = NumpyEnsemble(model_names, weights)
        ensemble_preds = ensemble.predict_perturbations(predictions)
        
        # Evaluate
        common_perts = sorted(set(ensemble_preds.keys()) & set(ground_truth.keys()))
        if not common_perts:
            continue
        
        # Average ground truth to match ensemble mean predictions
        all_pred = np.vstack([ensemble_preds[p] for p in common_perts])
        all_true = np.vstack([ground_truth[p].mean(axis=0, keepdims=True) 
                              if ground_truth[p].ndim == 2 
                              else ground_truth[p].reshape(1, -1) 
                              for p in common_perts])
        
        if metric == "mae":
            score = compute_mae(all_true, all_pred)
            improved = score < best_score
        elif metric == "des":
            if control_expr is None:
                raise ValueError("control_expr required for DES metric optimization")
            score = np.mean([
                compute_des(ground_truth[p], ensemble_preds[p], control_expr)
                for p in common_perts
            ])
            improved = score > best_score
        elif metric == "pds":
            pred_dict = {p: ensemble_preds[p] for p in common_perts}
            gt_dict = {p: ground_truth[p] for p in common_perts}
            score = compute_pds(pred_dict, gt_dict, k=5)
            improved = score > best_score
        else:
            score = compute_mae(all_true, all_pred)
            improved = score < best_score
        
        if improved:
            best_score = score
            best_weights = weights
    
    print(f"[Ensemble] Optimized weights ({n_trials} trials):")
    for name, w in best_weights.items():
        print(f"  {name}: {w:.4f}")
    print(f"  Best {metric}: {best_score:.4f}")
    
    return best_weights
