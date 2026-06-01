"""
PyTorch Dataset classes for the Virtual Cell Challenge.

Implements two key dataset types:
- PerturbationDataset: Standard (control, pert_id) -> perturbed expression
- DeltaLearningDataset: (control, pert_id) -> delta expression (CRITICAL for winning)

Delta learning is the single most important pattern from competition winners.
Instead of predicting absolute expression, we predict the CHANGE caused by perturbation.
"""

import anndata as ad
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, Optional, Tuple

from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    assert_no_split_overlap,
    control_mask_for_anndata,
    make_perturbation_split,
    mask_for_perturbations,
    validate_anndata_contract,
)


def _matrix_rows_to_dense_float32(matrix, rows) -> np.ndarray:
    """Read selected rows and return a 2D float32 dense array."""
    chunk = matrix[rows]
    if hasattr(chunk, "toarray"):
        chunk = chunk.toarray()
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _mean_rows(matrix, rows: np.ndarray, n_vars: int, *, chunk_size: int = 256) -> np.ndarray:
    """Compute a row mean in chunks without materializing the whole slice."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        raise ValueError("Cannot compute a mean over zero rows")

    total = np.zeros(n_vars, dtype=np.float64)
    for start in range(0, rows.size, chunk_size):
        chunk_rows = rows[start:start + chunk_size]
        chunk = _matrix_rows_to_dense_float32(matrix, chunk_rows)
        total += chunk.sum(axis=0, dtype=np.float64)
    return (total / rows.size).astype(np.float32)


def _subset_for_loader(adata: ad.AnnData, mask: np.ndarray) -> ad.AnnData:
    """Subset AnnData, handling AnnData's backed-view-of-view limitation."""
    if getattr(adata, "isbacked", False) and getattr(adata, "is_view", False):
        return adata.to_memory()[mask]
    return adata[mask]


class PerturbationDataset(Dataset):
    """
    PyTorch Dataset wrapping AnnData for perturbation prediction.
    
    Each sample returns:
        - control_expr: Mean control expression vector (n_genes,)
        - pert_id: Integer perturbation index
        - target_expr: True perturbed expression for this cell (n_genes,)
        - pert_name: String name of perturbation (for evaluation)
    """
    
    def __init__(self, adata: ad.AnnData,
                 control_label: str = DEFAULT_CONTROL_LABEL,
                 pert_col: str = DEFAULT_PERT_COL,
                 control_col: Optional[str] = DEFAULT_CONTROL_COL,
                 global_pert_to_id: Optional[Dict[str, int]] = None,
                 preload: bool = False,
                 mean_chunk_size: int = 256):
        """
        Args:
            adata: AnnData object with expression data
            control_label: Label for control cells in obs
            pert_col: Column name for perturbation labels
            control_col: Column name for control indicator
            global_pert_to_id: Train-only perturbation->ID mapping shared by splits.
                Held-out perturbations resolve to the reserved unknown ID.
            preload: If True, load all perturbed rows into memory. Defaults to
                False so official support-pack files are not densified.
            mean_chunk_size: Rows per chunk when computing the control mean.
        """
        self.adata = adata
        self.control_label = control_label
        self.pert_col = pert_col
        self.control_col = control_col
        self.preload = preload
        
        # Pre-compute control mean (used as model input)
        control_mask = control_mask_for_anndata(
            adata,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )
        control_indices = np.where(control_mask)[0]
        self.control_mean = _mean_rows(
            adata.X,
            control_indices,
            adata.n_vars,
            chunk_size=mean_chunk_size,
        )
        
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
        
        self.pert_labels = (
            adata.obs[pert_col]
            .astype(str)
            .to_numpy()[self.perturbed_indices]
        )

        # Optional fast path for tiny smoke-test datasets.
        self.X_perturbed = None
        if preload:
            self.X_perturbed = _matrix_rows_to_dense_float32(
                adata.X,
                self.perturbed_indices,
            )
        
        print(f"[Dataset] {len(self)} perturbed cells, {self.n_perturbations} perturbations, "
              f"{self.n_genes} genes, preload={self.preload}")
    
    def __len__(self) -> int:
        return len(self.perturbed_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            control_expr: (n_genes,) float32
            pert_id: scalar int64
            target_expr: (n_genes,) float32
        """
        target = self._target_expr(idx)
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
        if self.X_perturbed is not None:
            return self.X_perturbed[mask]
        rows = self.perturbed_indices[mask]
        return _matrix_rows_to_dense_float32(self.adata.X, rows)

    def _target_expr(self, idx: int) -> np.ndarray:
        """Read one target expression vector."""
        if self.X_perturbed is not None:
            return self.X_perturbed[idx]
        row = self.perturbed_indices[idx]
        return _matrix_rows_to_dense_float32(self.adata.X, [row])[0]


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
        target = self._target_expr(idx)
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
                       pert_col: str = DEFAULT_PERT_COL,
                       control_col: Optional[str] = DEFAULT_CONTROL_COL,
                       control_label: str = DEFAULT_CONTROL_LABEL,
                       preload: bool = False,
                       mean_chunk_size: int = 256,
                       return_split: bool = False,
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
    validate_anndata_contract(
        adata,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    split = make_perturbation_split(
        adata,
        val_split=val_split,
        seed=seed,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    assert_no_split_overlap(split)
    
    # Control cells go to both
    train_mask = mask_for_perturbations(
        adata,
        split.train_perturbations,
        include_control=True,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    val_mask = mask_for_perturbations(
        adata,
        split.val_perturbations,
        include_control=True,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    
    train_adata = _subset_for_loader(adata, train_mask)
    val_adata = _subset_for_loader(adata, val_mask)
    
    DatasetClass = DeltaLearningDataset if delta else PerturbationDataset
    
    train_ds = DatasetClass(
        train_adata,
        control_label=control_label,
        pert_col=pert_col,
        control_col=control_col,
        global_pert_to_id=split.global_pert_to_id,
        preload=preload,
        mean_chunk_size=mean_chunk_size,
    )
    val_ds = DatasetClass(
        val_adata,
        control_label=control_label,
        pert_col=pert_col,
        control_col=control_col,
        global_pert_to_id=split.global_pert_to_id,
        preload=preload,
        mean_chunk_size=mean_chunk_size,
    )
    
    _pin = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=_pin, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=_pin
    )
    
    print(f"[DataLoader] Train: {len(train_ds)} cells ({len(split.train_perturbations)} perts), "
          f"Val: {len(val_ds)} cells ({len(split.val_perturbations)} perts)")
    
    if return_split:
        return train_loader, val_loader, train_ds, split
    return train_loader, val_loader, train_ds
