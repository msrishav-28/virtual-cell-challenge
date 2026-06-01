"""
Data augmentation for perturbation prediction.

With only ~50-200 cells per perturbation, augmentation is critical.
Implements three strategies from winning teams:
    1. Gaussian noise injection
    2. Mixup between cells of same perturbation
    3. Control-perturbed interpolation (virtual perturbation states)

Usage:
    adata_aug = augment_perturbation_data(adata, augmentation_factor=3)
"""

import numpy as np
import anndata as ad
import pandas as pd
from typing import Optional

from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
)


def add_gaussian_noise(X: np.ndarray, noise_std: float = 0.1,
                       seed: int = None) -> np.ndarray:
    """Add Gaussian noise to expression matrix."""
    rng = np.random.RandomState(seed)
    noise = rng.normal(0, noise_std, X.shape)
    return np.clip(X + noise, 0, None)  # Non-negative expression


def mixup_cells(X: np.ndarray, alpha: float = 0.4,
                seed: int = None) -> np.ndarray:
    """
    Mixup augmentation: interpolate between random pairs of cells.
    
    Uses Beta(alpha, alpha) distribution for mixing coefficient.
    Small alpha (0.2-0.4) creates diverse interpolations.
    """
    rng = np.random.RandomState(seed)
    n_cells = X.shape[0]
    
    if n_cells < 2:
        return X.copy()
    
    # Random permutation for pairing
    indices = rng.permutation(n_cells)
    lam = rng.beta(alpha, alpha, size=(n_cells, 1))
    
    mixed = lam * X + (1 - lam) * X[indices]
    return np.clip(mixed, 0, None)


def interpolate_control_perturbed(control_X: np.ndarray, perturbed_X: np.ndarray,
                                   n_interpolations: int = None,
                                   seed: int = None) -> np.ndarray:
    """
    Create virtual intermediate perturbation states.
    
    Interpolates between control and perturbed cells with random coefficients,
    simulating partial knockdown effects (biologically plausible since
    CRISPRi achieves 80-99% knockdown, not always 100%).
    """
    rng = np.random.RandomState(seed)
    
    if n_interpolations is None:
        n_interpolations = perturbed_X.shape[0]
    
    ctrl_mean = control_X.mean(axis=0)
    
    interp_cells = []
    for _ in range(n_interpolations):
        # Random perturbation "strength" — biased toward full knockdown
        lam = rng.beta(5.0, 1.0)  # Skewed toward 1.0 (mean=0.833, less control blending)
        
        # Pick a random perturbed cell
        idx = rng.randint(perturbed_X.shape[0])
        cell = lam * perturbed_X[idx] + (1 - lam) * ctrl_mean
        interp_cells.append(cell)
    
    return np.clip(np.array(interp_cells), 0, None)


def augment_perturbation_data(adata: ad.AnnData,
                              augmentation_factor: int = 3,
                              noise_std: float = 0.1,
                              mixup_alpha: float = 0.4,
                              seed: int = 42,
                              control_label: str = DEFAULT_CONTROL_LABEL,
                              pert_col: str = DEFAULT_PERT_COL,
                              control_col: Optional[str] = DEFAULT_CONTROL_COL) -> ad.AnnData:
    """
    Augment training data to increase sample size.
    
    Applies three augmentation strategies per perturbation:
        1. Original data (aug_idx=0)
        2. Gaussian noise (aug_idx=1)
        3. Mixup between cells of same perturbation (aug_idx=2)
        4. Control-perturbed interpolation (aug_idx=3, if factor>=4)
    
    Args:
        adata: AnnData with training data
        augmentation_factor: How many copies (1=original only, 3=original+2 augmented)
        noise_std: Std dev for Gaussian noise
        mixup_alpha: Beta distribution parameter for mixup
        seed: Random seed
        
    Returns:
        Augmented AnnData with ~augmentation_factor * original cells
    """
    rng = np.random.RandomState(seed)
    
    augmented_X = []
    augmented_obs = []
    
    # Keep all control cells unchanged
    control_mask = control_mask_for_anndata(
        adata,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    control_X = adata[control_mask].X
    if hasattr(control_X, 'toarray'):
        control_X = control_X.toarray()
    control_X = np.array(control_X, dtype=np.float32)
    
    augmented_X.append(control_X)
    for i in range(control_X.shape[0]):
        row = {
            pert_col: control_label,
            'augmented': False,
            'aug_type': 'original',
        }
        if control_col:
            row[control_col] = True
        augmented_obs.append(row)
    
    # Augment each perturbation
    perturbations = [p for p in adata.obs[pert_col].unique() if p != control_label]
    
    for pert in perturbations:
        pert_mask = adata.obs[pert_col].values == pert
        pert_X = adata[pert_mask].X
        if hasattr(pert_X, 'toarray'):
            pert_X = pert_X.toarray()
        pert_X = np.array(pert_X, dtype=np.float32)
        n_original = pert_X.shape[0]
        
        for aug_idx in range(augmentation_factor):
            if aug_idx == 0:
                # Original data
                aug_X = pert_X
                aug_type = 'original'
                is_aug = False
            elif aug_idx == 1:
                # Gaussian noise
                aug_X = add_gaussian_noise(pert_X, noise_std, 
                                           seed=rng.randint(1e9))
                aug_type = 'gaussian'
                is_aug = True
            elif aug_idx == 2:
                # Mixup
                aug_X = mixup_cells(pert_X, mixup_alpha,
                                    seed=rng.randint(1e9))
                aug_type = 'mixup'
                is_aug = True
            else:
                # Control-perturbed interpolation
                aug_X = interpolate_control_perturbed(
                    control_X, pert_X, n_original,
                    seed=rng.randint(1e9)
                )
                aug_type = 'interpolation'
                is_aug = True
            
            augmented_X.append(aug_X)
            for _ in range(aug_X.shape[0]):
                row = {
                    pert_col: pert,
                    'augmented': is_aug,
                    'aug_type': aug_type,
                }
                if control_col:
                    row[control_col] = False
                augmented_obs.append(row)
    
    # Combine
    X_combined = np.vstack(augmented_X)
    obs_combined = pd.DataFrame(augmented_obs)
    
    adata_aug = ad.AnnData(
        X=X_combined,
        obs=obs_combined,
        var=adata.var.copy(),
    )
    
    n_original = adata.n_obs
    n_augmented = adata_aug.n_obs
    print(f"[Augmentation] {n_original} → {n_augmented} cells "
          f"({n_augmented/n_original:.1f}x, factor={augmentation_factor})")
    
    return adata_aug
