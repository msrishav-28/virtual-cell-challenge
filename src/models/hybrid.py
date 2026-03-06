"""
Hybrid model combining Foundation Model + BiologicalGNN predictions.

The hybrid architecture:
    1. Foundation model captures global patterns via pre-trained representations
    2. GNN captures local gene-gene regulatory interactions
    3. Gating network learns when to trust each model per-gene

This is the complete model aligned with winning strategies:
    - 1st place (BioMap): Foundation model dominance
    - 3rd place (Outlier): Biological priors for small perturbation signals
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


class HybridPredictionModel(nn.Module):
    """
    Combines Foundation model and GNN via learned gating.
    
    For each gene, learns α_g ∈ [0,1]:
        pred_g = α_g * foundation_pred_g + (1 - α_g) * gnn_pred_g
    """
    
    def __init__(self, foundation_model: nn.Module, gnn_model: nn.Module,
                 n_genes: int, gate_hidden: int = 64):
        super().__init__()
        
        self.foundation = foundation_model
        self.gnn = gnn_model
        self.n_genes = n_genes
        self._last_alpha = None  # store gate activations for diagnostics
        
        # Per-gene gating network: learns which model to trust per gene
        self.gate = nn.Sequential(
            nn.Linear(n_genes * 2, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, n_genes),
            # NO Sigmoid here — single sigmoid applied in forward
        )
        
        # Temperature for gate softness
        self.temperature = nn.Parameter(torch.tensor(1.0))
    
    def forward(self, expression: torch.Tensor,
                perturbation_idx: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            expression: (B, G) control expression
            perturbation_idx: (B,) perturbation indices
            
        Returns:
            predicted: (B, G)
            embeddings: (B, D) or None
        """
        # Get predictions from both models
        foundation_out = self.foundation(expression, perturbation_idx)
        gnn_out = self.gnn(expression, perturbation_idx)
        
        # Extract predictions and embeddings
        if isinstance(foundation_out, tuple):
            foundation_pred, foundation_emb = foundation_out
        else:
            foundation_pred, foundation_emb = foundation_out, None
        
        if isinstance(gnn_out, tuple):
            gnn_pred, gnn_emb = gnn_out
        else:
            gnn_pred, gnn_emb = gnn_out, None
        
        # Compute gate values from both predictions
        gate_input = torch.cat([
            foundation_pred - expression,  # Foundation delta
            gnn_pred - expression,         # GNN delta
        ], dim=-1)  # (B, 2G)
        
        alpha = self.gate(gate_input)  # (B, G) unbounded logits
        
        # Single sigmoid with temperature scaling
        alpha = torch.sigmoid(alpha * self.temperature)
        self._last_alpha = alpha.detach()  # cache for diagnostics
        
        # Weighted combination
        predicted = alpha * foundation_pred + (1 - alpha) * gnn_pred
        
        # Combine embeddings if available
        embeddings = None
        if foundation_emb is not None:
            embeddings = foundation_emb  # Use foundation embeddings for contrastive loss
        
        return predicted, embeddings
    
    def get_gate_stats(self) -> dict:
        """Get gate statistics for analysis."""
        with torch.no_grad():
            result = {
                'temperature': self.temperature.item(),
                'n_params': sum(p.numel() for p in self.parameters()),
            }
            if self._last_alpha is not None:
                mean_alpha = self._last_alpha.mean(dim=0)  # (n_genes,)
                result['mean_gate'] = mean_alpha.mean().item()
                result['gate_per_gene'] = mean_alpha.cpu().numpy()
            else:
                result['mean_gate'] = None
                result['gate_per_gene'] = None
            return result


class HybridModelBuilder:
    """Factory for building hybrid models from checkpoints."""
    
    @staticmethod
    def build(n_genes: int, n_perturbations: int,
              edge_index: torch.Tensor,
              foundation_checkpoint: Optional[str] = None,
              gnn_checkpoint: Optional[str] = None,
              d_model: int = 256,
              gnn_hidden: int = 128,
              gnn_layers: int = 3,
              device: str = 'cpu') -> HybridPredictionModel:
        """
        Build hybrid model, optionally loading pre-trained weights.
        """
        from src.models.foundation_adapter import FoundationModelAdapter
        from src.models.gnn import BiologicalGNN
        
        # Foundation model
        foundation = FoundationModelAdapter.from_pretrained(
            backbone_type="scratch",
            n_genes=n_genes,
            n_perturbations=n_perturbations,
            d_model=d_model,
            return_embeddings=True,
        )
        
        if foundation_checkpoint and __import__('os').path.exists(foundation_checkpoint):
            ckpt = torch.load(foundation_checkpoint, map_location=device, weights_only=False)
            foundation.load_state_dict(ckpt['model_state_dict'])
            print(f"[Hybrid] Loaded foundation from {foundation_checkpoint}")
        
        # GNN model
        gnn = BiologicalGNN(
            n_genes=n_genes,
            n_perturbations=n_perturbations,
            edge_index=edge_index,
            hidden_dim=gnn_hidden,
            n_layers=gnn_layers,
            return_embeddings=True,
        )
        
        if gnn_checkpoint and __import__('os').path.exists(gnn_checkpoint):
            ckpt = torch.load(gnn_checkpoint, map_location=device, weights_only=False)
            gnn.load_state_dict(ckpt['model_state_dict'])
            print(f"[Hybrid] Loaded GNN from {gnn_checkpoint}")
        
        # Build hybrid
        hybrid = HybridPredictionModel(foundation, gnn, n_genes)
        
        n_params = sum(p.numel() for p in hybrid.parameters())
        print(f"[Hybrid] Built: {n_params:,} params "
              f"(Foundation + GNN + Gate)")
        
        return hybrid.to(device)
