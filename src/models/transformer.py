"""
Transformer-based model for perturbation prediction.
Aligned with BioMap's strategy (1st Place) of using Foundation Model architectures.

Key Features:
    - Gene Value Encoding (continuous expression -> embedding)
    - Gene Identity Embedding (unique learned vector per gene)
    - Perturbation Token integration (global context injection)
    - Self-Attention to capture gene-gene interactions
    - Optional embedding return for contrastive loss
    - Gradient checkpointing for memory efficiency
"""

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint_utils
import math


class PerturbationTransformer(nn.Module):
    """
    Encoder-only Transformer for perturbation response prediction.
    
    Architecture (following scGPT/scFoundation patterns):
        Input = GeneValueEncoder(expression) + GeneIDEmbedding + PerturbationEmbedding
        → TransformerEncoder (self-attention)
        → Linear decoder → predicted delta expression
        → Add residual (control + delta)
    """
    
    def __init__(self, n_genes: int, n_perturbations: int, d_model: int = 256,
                 nhead: int = 4, num_layers: int = 4, dropout: float = 0.1,
                 use_gradient_checkpointing: bool = False,
                 return_embeddings: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_genes = n_genes
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.return_embeddings = return_embeddings
        
        # 1. Gene Value Encoder: continuous expression -> d_model embedding
        # This encodes the MAGNITUDE of expression (like scGPT's value encoding)
        self.gene_value_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        
        # 2. Gene Identity Embedding (positional encoding equivalent)
        # Each gene has a unique learned vector encoding its identity
        self.gene_id_embedding = nn.Embedding(n_genes, d_model)
        
        # 3. Perturbation Embedding
        # Encodes which perturbation is applied — added as global context
        self.perturbation_embedding = nn.Embedding(n_perturbations, d_model)
        
        # 4. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-Norm for stable deep training
            activation='gelu',
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        
        # 5. Output Projection: d_model -> scalar delta per gene
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        
        # Embedding projection for contrastive loss
        self.embedding_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Xavier uniform initialization for linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
    
    def forward(self, x: torch.Tensor, perturbation_idx: torch.Tensor):
        """
        Args:
            x: (batch_size, n_genes) — Baseline/Control gene expression
            perturbation_idx: (batch_size,) — Indices of perturbations
            
        Returns:
            predicted_expression: (batch_size, n_genes)
            embeddings (optional): (batch_size, d_model) — for contrastive loss
        """
        batch_size, n_genes = x.shape
        
        # --- Embedding Stage ---
        
        # 1. Encode expression values: (B, G, 1) -> (B, G, D)
        val_emb = self.gene_value_encoder(x.unsqueeze(-1))
        
        # 2. Add Gene Identity: (B, G, D) + (1, G, D) -> (B, G, D)
        gene_ids = torch.arange(n_genes, device=x.device).unsqueeze(0).expand(batch_size, -1)
        id_emb = self.gene_id_embedding(gene_ids)
        x_emb = val_emb + id_emb
        
        # 3. Inject Perturbation as global context to ALL genes
        pert_emb = self.perturbation_embedding(perturbation_idx)  # (B, D)
        pert_emb_expanded = pert_emb.unsqueeze(1).expand(-1, n_genes, -1)  # (B, G, D)
        x_emb = x_emb + pert_emb_expanded
        
        # Normalize and dropout
        x_emb = self.input_norm(x_emb)
        x_emb = self.input_dropout(x_emb)
        
        # --- Transformer Processing ---
        if self.use_gradient_checkpointing and self.training:
            latent = checkpoint_utils.checkpoint(
                self.transformer_encoder, x_emb, use_reentrant=False
            )
        else:
            latent = self.transformer_encoder(x_emb)  # (B, G, D)
        
        # --- Embedding for Contrastive Loss ---
        # Mean-pool over genes to get a single representation per sample
        embedding = latent.mean(dim=1)  # (B, D)
        embedding = self.embedding_proj(embedding)  # (B, D)
        
        # --- Decoding: predict delta per gene ---
        delta = self.decoder(latent).squeeze(-1)  # (B, G)
        
        # Residual: predicted = control + delta
        predicted_expression = x + delta
        
        if self.return_embeddings:
            return predicted_expression, embedding
        return predicted_expression
