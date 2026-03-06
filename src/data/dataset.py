"""
PyTorch Dataset classes for the Virtual Cell Challenge.

Implements two key dataset types:
- PerturbationDataset: Standard (control, pert_id) -> perturbed expression
- DeltaLearningDataset: (control, pert_id) -> delta expression (CRITICAL for winning)

Delta learning is the single most important pattern from competition winners.
Instead of predicting absolute expression, we predict the CHANGE caused by perturbation.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import anndata as ad
from typing import Optional, Dict, List, Tuple


class PerturbationDataset(Dataset):
    """
    PyTorch Dataset wrapping AnnData for perturbation prediction.
    
    Each sample returns:
        - control_expr: Mean control expression vector (n_genes,)
        - pert_id: Integer perturbation index
        - target_expr: True perturbed expression for this cell (n_genes,)
        - pert_name: String name of perturbation (for evaluation)
    """
    
    def __init__(self, adata: ad.AnnData, control_label: str = "CONTROL",
                 pert_col: str = "perturbation", control_col: str = "is_control",
                 global_pert_to_id: Optional[Dict[str, int]] = None):
        """
        Args:
            adata: AnnData object with expression data
            control_label: Label for control cells in obs
            pert_col: Column name for perturbation labels
            control_col: Column name for control indicator
            global_pert_to_id: Shared perturbation->ID mapping (must be same for train/val)
        """
        self.adata = adata
        self.control_label = control_label
        self.pert_col = pert_col
        self.control_col = control_col
        
        # Pre-compute control mean (used as model input)
        control_mask = adata.obs[control_col].values.astype(bool)
        control_X = adata[control_mask].X
        if hasattr(control_X, 'toarray'):
            control_X = control_X.toarray()
        self.control_mean = np.array(control_X.mean(axis=0)).flatten().astype(np.float32)
        
        # Filter to perturbed cells only (we predict these)
        self.perturbed_mask = ~control_mask
        self.perturbed_indices = np.where(self.perturbed_mask)[0]
        
        # Build perturbation name -> integer ID mapping
        if global_pert_to_id is not None:
            self.pert_to_id = global_pert_to_id
            self.id_to_pert = {v: k for k, v in global_pert_to_id.items()}
            self.n_perturbations = len(global_pert_to_id)
        else:
            pert_names = adata.obs[pert_col].values
            unique_perts = sorted([p for p in np.unique(pert_names) if p != control_label])
            self.pert_to_id = {name: i for i, name in enumerate(unique_perts)}
            self.id_to_pert = {i: name for name, i in self.pert_to_id.items()}
            self.n_perturbations = len(unique_perts)
        self.n_genes = adata.n_vars
        
        # Pre-extract perturbed cell data for fast access
        perturbed_adata = adata[self.perturbed_indices]
        X = perturbed_adata.X
        if hasattr(X, 'toarray'):
            X = X.toarray()
        self.X_perturbed = np.array(X, dtype=np.float32)
        self.pert_labels = perturbed_adata.obs[pert_col].values
        
        print(f"[Dataset] {len(self)} perturbed cells, {self.n_perturbations} perturbations, "
              f"{self.n_genes} genes")
    
    def __len__(self) -> int:
        return len(self.perturbed_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            control_expr: (n_genes,) float32
            pert_id: scalar int64
            target_expr: (n_genes,) float32
        """
        target = self.X_perturbed[idx]
        pert_name = self.pert_labels[idx]
        pert_id = self.pert_to_id.get(pert_name, self.n_perturbations)  # unknown -> padding slot
        
        return (
            torch.tensor(self.control_mean, dtype=torch.float32),
            torch.tensor(pert_id, dtype=torch.long),
            torch.tensor(target, dtype=torch.float32),
        )
    
    def get_perturbation_name(self, pert_id: int) -> str:
        """Map integer ID back to perturbation name."""
        return self.id_to_pert.get(pert_id, "UNKNOWN")
    
    def get_cells_by_perturbation(self, pert_name: str) -> np.ndarray:
        """Get all cells for a given perturbation (for evaluation)."""
        mask = self.pert_labels == pert_name
        return self.X_perturbed[mask]


class DeltaLearningDataset(PerturbationDataset):
    """
    Delta Learning Dataset — predicts CHANGE in expression, not absolute values.
    
    This is the CRITICAL difference from standard approaches. All top-3 winners
    in the 2025 VCC used delta learning:
        target = perturbed_expression - control_mean
    
    At inference, we add the predicted delta back to control to get absolute:
        predicted_expression = control_mean + model_output
    """
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            control_expr: (n_genes,) float32
            pert_id: scalar int64
            delta_expr: (n_genes,) float32 — the CHANGE from control
        """
        target = self.X_perturbed[idx]
        pert_name = self.pert_labels[idx]
        pert_id = self.pert_to_id.get(pert_name, self.n_perturbations)  # unknown -> padding slot
        
        # DELTA = perturbed - control
        delta = target - self.control_mean
        
        return (
            torch.tensor(self.control_mean, dtype=torch.float32),
            torch.tensor(pert_id, dtype=torch.long),
            torch.tensor(delta, dtype=torch.float32),
        )
    
    def delta_to_absolute(self, delta: np.ndarray) -> np.ndarray:
        """Convert predicted delta back to absolute expression."""
        return self.control_mean + delta


def create_dataloaders(adata: ad.AnnData, batch_size: int = 32,
                       delta: bool = True, val_split: float = 0.2,
                       seed: int = 42, num_workers: int = 0,
                       **kwargs) -> Tuple[torch.utils.data.DataLoader, 
                                          torch.utils.data.DataLoader,
                                          Dataset]:
    """
    Create train/validation DataLoaders from AnnData.
    
    Splits by perturbation (not by cell) to simulate the held-out test setting.
    
    Args:
        adata: Full AnnData object
        batch_size: Batch size for DataLoader
        delta: If True, use DeltaLearningDataset
        val_split: Fraction of perturbations to hold out for validation
        seed: Random seed for split
        num_workers: DataLoader workers
        
    Returns:
        train_loader, val_loader, full_dataset
    """
    rng = np.random.RandomState(seed)
    
    # Split by perturbation (realistic evaluation)
    all_perts = adata.obs['perturbation'].unique()
    non_control = sorted([p for p in all_perts if p != 'CONTROL'])  # sorted for reproducibility
    rng.shuffle(non_control)
    
    n_val = max(1, int(len(non_control) * val_split))
    val_perts = set(non_control[:n_val])
    train_perts = set(non_control[n_val:])
    
    # Global pert_to_id built from ALL perturbations before split
    all_non_ctrl = sorted([p for p in all_perts if p != 'CONTROL'])
    global_pert_to_id = {name: i for i, name in enumerate(all_non_ctrl)}
    
    # Control cells go to both
    control_mask = adata.obs['is_control'].values.astype(bool)
    train_mask = control_mask | adata.obs['perturbation'].isin(train_perts).values
    val_mask = control_mask | adata.obs['perturbation'].isin(val_perts).values
    
    train_adata = adata[train_mask].copy()
    val_adata = adata[val_mask].copy()
    
    DatasetClass = DeltaLearningDataset if delta else PerturbationDataset
    
    train_ds = DatasetClass(train_adata, global_pert_to_id=global_pert_to_id)
    val_ds = DatasetClass(val_adata, global_pert_to_id=global_pert_to_id)
    
    _pin = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=_pin, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=_pin
    )
    
    print(f"[DataLoader] Train: {len(train_ds)} cells ({len(train_perts)} perts), "
          f"Val: {len(val_ds)} cells ({len(val_perts)} perts)")
    
    return train_loader, val_loader, train_ds
