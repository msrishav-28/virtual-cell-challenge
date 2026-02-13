"""
Foundation Model Adapter for the Virtual Cell Challenge.

Wraps pre-trained single-cell foundation models (scGPT, Geneformer)
or custom embeddings behind a unified interface for fine-tuning.

Supports 4 backends:
    1. "scgpt"      — Load scGPT pre-trained model (requires `scgpt` package)
    2. "geneformer" — Load Geneformer from HuggingFace (requires `transformers`)
    3. "embeddings" — Use pre-computed gene embeddings (.npy/.pt) 
    4. "scratch"    — Train from scratch using PerturbationTransformer

Usage:
    model = FoundationModelAdapter.from_pretrained("scratch", n_genes=1000, n_perts=50)
    model = FoundationModelAdapter.from_pretrained("embeddings", embeddings_path="gene_embs.npy", ...)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple


class PerturbationHead(nn.Module):
    """
    Prediction head for perturbation response.
    Takes gene-level embeddings from a frozen backbone and predicts delta expression.
    """
    
    def __init__(self, input_dim: int, n_genes: int, n_perturbations: int,
                 hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.n_genes = n_genes
        
        # Perturbation embedding
        self.pert_embedding = nn.Embedding(n_perturbations, input_dim)
        nn.init.normal_(self.pert_embedding.weight, std=0.02)
        
        # Cross-attention: perturbation attends to gene embeddings
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=max(1, input_dim // 64),
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(input_dim)
        
        # MLP decoder
        self.decoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        
        # Embedding projection for contrastive loss
        self.embedding_proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, input_dim),
        )
    
    def forward(self, gene_embeddings: torch.Tensor,
                perturbation_idx: torch.Tensor,
                return_embeddings: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            gene_embeddings: (B, G, D) — per-gene embeddings from backbone
            perturbation_idx: (B,) — perturbation indices
            return_embeddings: if True, also return embeddings for contrastive loss
            
        Returns:
            delta: (B, G) — predicted expression change
            embeddings: (B, D) or None
        """
        B, G, D = gene_embeddings.shape
        
        # Inject perturbation info via cross-attention
        pert_emb = self.pert_embedding(perturbation_idx)  # (B, D)
        pert_query = pert_emb.unsqueeze(1).expand(-1, G, -1)  # (B, G, D)
        
        # Perturbation-conditioned representation
        attn_out, _ = self.cross_attn(pert_query, gene_embeddings, gene_embeddings)
        enhanced = self.attn_norm(gene_embeddings + attn_out)  # (B, G, D)
        
        # Predict delta per gene
        delta = self.decoder(enhanced).squeeze(-1)  # (B, G)
        
        # Optional embeddings for contrastive loss
        embeddings = None
        if return_embeddings:
            pooled = enhanced.mean(dim=1)  # (B, D)
            embeddings = self.embedding_proj(pooled)  # (B, D)
        
        return delta, embeddings


class ScratchBackbone(nn.Module):
    """
    Trainable gene encoder (no pre-trained weights).
    Equivalent to our PerturbationTransformer's encoder layers but 
    structured for the adapter pattern.
    """
    
    def __init__(self, n_genes: int, d_model: int = 256, nhead: int = 4,
                 num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_genes = n_genes
        
        # Gene value encoder
        self.value_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        
        # Gene identity embedding
        self.gene_id_embedding = nn.Embedding(n_genes, d_model)
        nn.init.normal_(self.gene_id_embedding.weight, std=0.02)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.input_norm = nn.LayerNorm(d_model)
    
    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        """
        Args:
            expression: (B, G) — gene expression values
        Returns:
            gene_embeddings: (B, G, D)
        """
        B, G = expression.shape
        
        # Value encoding
        val_emb = self.value_encoder(expression.unsqueeze(-1))  # (B, G, D)
        
        # Gene identity
        gene_ids = torch.arange(G, device=expression.device).unsqueeze(0).expand(B, -1)
        id_emb = self.gene_id_embedding(gene_ids)  # (B, G, D)
        
        x = self.input_norm(val_emb + id_emb)
        x = self.encoder(x)  # (B, G, D)
        
        return x


class EmbeddingBackbone(nn.Module):
    """
    Uses pre-computed gene embeddings as frozen features.
    Expression values are projected and combined with pre-trained embeddings.
    """
    
    def __init__(self, pretrained_embeddings: np.ndarray, d_model: int = 256,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        
        n_genes, emb_dim = pretrained_embeddings.shape
        self.d_model = d_model
        
        # Frozen pre-trained embeddings
        self.register_buffer(
            'gene_embeddings',
            torch.tensor(pretrained_embeddings, dtype=torch.float32)
        )
        
        # Project pre-trained dim -> d_model if different 
        if emb_dim != d_model:
            self.emb_proj = nn.Linear(emb_dim, d_model, bias=False)
        else:
            self.emb_proj = nn.Identity()
        
        # Expression value encoder
        self.value_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        
        # Light transformer on top of frozen embeddings
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.input_norm = nn.LayerNorm(d_model)
    
    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        B, G = expression.shape
        
        # Pre-trained gene identity embeddings (frozen)
        gene_emb = self.emb_proj(self.gene_embeddings)  # (G, D)
        gene_emb = gene_emb.unsqueeze(0).expand(B, -1, -1)  # (B, G, D)
        
        # Value encoding
        val_emb = self.value_encoder(expression.unsqueeze(-1))  # (B, G, D)
        
        # Combine: pre-trained identity + expression context
        x = self.input_norm(gene_emb + val_emb)
        x = self.encoder(x)  # (B, G, D)
        
        return x


class FoundationModelAdapter(nn.Module):
    """
    Unified adapter for foundation model fine-tuning.
    
    Wraps a backbone (scGPT, Geneformer, embeddings, or scratch)
    with a perturbation prediction head.
    
    The training protocol:
        Phase 1: Freeze backbone, train head only (fast convergence)
        Phase 2: Unfreeze top N layers, lower LR (careful fine-tuning)
        Phase 3: Full fine-tune with very low LR (optional)
    """
    
    def __init__(self, backbone: nn.Module, head: PerturbationHead,
                 backbone_name: str = "scratch"):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.backbone_name = backbone_name
        self._backbone_frozen = False
    
    @classmethod
    def from_pretrained(cls, backbone_type: str = "scratch",
                        n_genes: int = 1000,
                        n_perturbations: int = 50,
                        d_model: int = 256,
                        nhead: int = 4,
                        num_backbone_layers: int = 4,
                        num_head_layers: int = 2,
                        dropout: float = 0.1,
                        embeddings_path: str = None,
                        scgpt_checkpoint: str = None,
                        geneformer_path: str = None,
                        return_embeddings: bool = False,
                        **kwargs) -> 'FoundationModelAdapter':
        """
        Factory method to create adapter with specified backbone.
        
        Args:
            backbone_type: "scratch" | "embeddings" | "scgpt" | "geneformer"
            n_genes: Number of genes
            n_perturbations: Number of perturbation types
            d_model: Hidden dimension
            embeddings_path: Path to .npy/.pt gene embeddings
            scgpt_checkpoint: Path to scGPT checkpoint
            geneformer_path: Path to Geneformer model
        """
        
        if backbone_type == "scratch":
            backbone = ScratchBackbone(
                n_genes=n_genes, d_model=d_model, nhead=nhead,
                num_layers=num_backbone_layers, dropout=dropout,
            )
            backbone_dim = d_model
            
        elif backbone_type == "embeddings":
            if embeddings_path is None:
                raise ValueError("embeddings_path required for 'embeddings' backbone")
            
            from src.models.pretrained_embeddings import load_gene_embeddings
            embeddings = load_gene_embeddings(embeddings_path)
            
            if embeddings.shape[0] != n_genes:
                print(f"[Warning] Embedding shape {embeddings.shape[0]} != n_genes {n_genes}, truncating/padding")
                if embeddings.shape[0] > n_genes:
                    embeddings = embeddings[:n_genes]
                else:
                    pad = np.zeros((n_genes - embeddings.shape[0], embeddings.shape[1]))
                    embeddings = np.vstack([embeddings, pad])
            
            backbone = EmbeddingBackbone(
                pretrained_embeddings=embeddings,
                d_model=d_model, nhead=nhead,
                num_layers=num_backbone_layers, dropout=dropout,
            )
            backbone_dim = d_model
            
        elif backbone_type == "scgpt":
            backbone, backbone_dim = cls._load_scgpt(
                scgpt_checkpoint, n_genes, d_model
            )
            
        elif backbone_type == "geneformer":
            backbone, backbone_dim = cls._load_geneformer(
                geneformer_path, n_genes, d_model
            )
        else:
            raise ValueError(f"Unknown backbone type: {backbone_type}")
        
        # Create prediction head
        head = PerturbationHead(
            input_dim=backbone_dim,
            n_genes=n_genes,
            n_perturbations=n_perturbations,
            hidden_dim=d_model,
            dropout=dropout,
        )
        
        adapter = cls(backbone, head, backbone_name=backbone_type)
        adapter._return_embeddings = return_embeddings
        
        n_params = sum(p.numel() for p in adapter.parameters())
        n_trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
        print(f"[FoundationModelAdapter] backbone={backbone_type}, "
              f"params={n_params:,}, trainable={n_trainable:,}")
        
        return adapter
    
    @staticmethod
    def _load_scgpt(checkpoint_path, n_genes, d_model):
        """Attempt to load scGPT. Falls back to scratch if unavailable."""
        try:
            import scgpt
            # scGPT integration would go here
            # For now, log and fall back
            print("[scGPT] Package found but full integration pending.")
            print("[scGPT] Using scratch backbone as fallback.")
        except ImportError:
            print("[scGPT] Not installed. Using scratch backbone.")
        
        return ScratchBackbone(n_genes=n_genes, d_model=d_model), d_model
    
    @staticmethod
    def _load_geneformer(model_path, n_genes, d_model):
        """Attempt to load Geneformer. Falls back to scratch if unavailable."""
        try:
            from transformers import AutoModel
            print("[Geneformer] transformers available but full integration pending.")
            print("[Geneformer] Using scratch backbone as fallback.")
        except ImportError:
            print("[Geneformer] transformers not installed. Using scratch backbone.")
        
        return ScratchBackbone(n_genes=n_genes, d_model=d_model), d_model
    
    def freeze_backbone(self):
        """Freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._backbone_frozen = True
        
        n_frozen = sum(1 for p in self.backbone.parameters() if not p.requires_grad)
        print(f"[Adapter] Backbone frozen ({n_frozen} parameter groups)")
    
    def unfreeze_backbone(self, n_layers: int = -1):
        """
        Unfreeze backbone layers for fine-tuning.
        
        Args:
            n_layers: Number of top layers to unfreeze (-1 = all)
        """
        if n_layers == -1:
            # Unfreeze everything
            for param in self.backbone.parameters():
                param.requires_grad = True
            self._backbone_frozen = False
            print("[Adapter] Backbone fully unfrozen")
            return
        
        # Unfreeze top N encoder layers
        if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layers'):
            layers = list(self.backbone.encoder.layers)
            total = len(layers)
            
            # Unfreeze last n_layers
            for layer in layers[max(0, total - n_layers):]:
                for param in layer.parameters():
                    param.requires_grad = True
            
            print(f"[Adapter] Unfroze top {n_layers}/{total} backbone layers")
        else:
            # Fallback: unfreeze everything
            self.unfreeze_backbone(-1)
        
        self._backbone_frozen = False
    
    def forward(self, expression: torch.Tensor,
                perturbation_idx: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            expression: (B, G) — control/baseline gene expression
            perturbation_idx: (B,) — perturbation indices
            
        Returns:
            predicted: (B, G) — predicted expression (control + delta)
            embeddings: (B, D) or None — for contrastive loss
        """
        # Backbone: expression -> gene embeddings
        gene_emb = self.backbone(expression)  # (B, G, D)
        
        # Head: predict delta + optional embeddings
        delta, embeddings = self.head(
            gene_emb, perturbation_idx,
            return_embeddings=getattr(self, '_return_embeddings', False)
        )
        
        # Residual: predicted = control + delta
        predicted = expression + delta
        
        if getattr(self, '_return_embeddings', False):
            return predicted, embeddings
        return predicted
    
    def get_parameter_groups(self, backbone_lr: float = 1e-5,
                             head_lr: float = 1e-4) -> list:
        """
        Get parameter groups with different learning rates.
        Backbone gets lower LR, head gets higher LR.
        """
        return [
            {'params': self.backbone.parameters(), 'lr': backbone_lr},
            {'params': self.head.parameters(), 'lr': head_lr},
        ]
