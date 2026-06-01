"""
Centralized configuration for the Virtual Cell Challenge pipeline.
Single source of truth for all hyperparameters, paths, and constants.
"""

import os
import torch
from dataclasses import dataclass, field
from typing import Optional

from src.data.contracts import DEFAULT_CONTROL_LABEL


@dataclass
class VCCConfig:
    """
    Configuration for Virtual Cell Challenge pipeline.
    
    Covers data paths, model architecture, training hyperparameters,
    and evaluation settings.
    """
    
    # --- Project Paths ---
    project_root: str = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    data_dir: str = field(default=None)
    raw_data_dir: str = field(default=None)
    external_data_dir: str = field(default=None)
    checkpoint_dir: str = field(default=None)
    results_dir: str = field(default=None)
    
    # --- Data ---
    n_genes: int = 1000          # Number of genes (will be overridden by real data)
    n_perturbations: int = 50    # Number of perturbation types
    n_cells_per_pert: int = 100  # Cells to predict per perturbation for submission
    control_label: str = DEFAULT_CONTROL_LABEL
    
    # --- Model Architecture ---
    model_type: str = "transformer"  # "transformer", "gnn", "hybrid"
    d_model: int = 256               # Transformer hidden dimension
    nhead: int = 4                   # Transformer attention heads
    num_layers: int = 4              # Transformer encoder layers
    gnn_hidden_dim: int = 128        # GNN hidden dimension
    gnn_layers: int = 3              # GNN message passing layers
    dropout: float = 0.1
    
    # --- Training ---
    seed: int = 42
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 50
    patience: int = 10              # Early stopping patience
    grad_clip: float = 1.0
    use_scheduler: bool = True
    scheduler_type: str = "cosine"  # "cosine", "step", "plateau"
    warmup_epochs: int = 5
    
    # --- Loss Function ---
    loss_alpha: float = 1.0    # Reconstruction loss weight
    loss_beta: float = 0.1     # Discrimination loss weight
    loss_gamma: float = 0.05   # Differential expression loss weight
    loss_temperature: float = 0.1
    delta_learning: bool = True  # Predict changes, not absolutes (CRITICAL)
    
    # --- Evaluation ---
    des_top_n: int = 50        # Top-N DEGs for DES
    pds_k: int = 5             # K neighbors for PDS
    des_baseline: float = 0.105
    pds_baseline: float = 0.514
    mae_baseline: float = 0.264
    
    # --- Compute ---
    device: str = field(default=None)
    num_workers: int = 0       # DataLoader workers (0 for Windows compatibility)
    pin_memory: bool = True
    use_amp: bool = False      # Automatic mixed precision
    
    # --- Logging ---
    use_wandb: bool = False
    wandb_project: str = "virtual-cell-challenge"
    log_interval: int = 10     # Log every N batches
    
    def __post_init__(self):
        """Set computed defaults after initialization."""
        if self.data_dir is None:
            self.data_dir = os.path.join(self.project_root, 'data')
        if self.raw_data_dir is None:
            self.raw_data_dir = os.path.join(self.data_dir, 'raw')
        if self.external_data_dir is None:
            self.external_data_dir = os.path.join(self.data_dir, 'external')
        if self.checkpoint_dir is None:
            self.checkpoint_dir = os.path.join(self.project_root, 'checkpoints')
        if self.results_dir is None:
            self.results_dir = os.path.join(self.project_root, 'results')
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Ensure directories exist
        for d in [self.data_dir, self.raw_data_dir, self.external_data_dir,
                  self.checkpoint_dir, self.results_dir]:
            os.makedirs(d, exist_ok=True)
    
    def to_dict(self) -> dict:
        """Convert config to dictionary for serialization."""
        return {k: str(v) if isinstance(v, (type(None),)) else v 
                for k, v in self.__dict__.items()}
