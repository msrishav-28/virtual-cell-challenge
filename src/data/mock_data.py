"""
Synthetic data generator for the Virtual Cell Challenge pipeline.
Generates biologically realistic mock AnnData objects for testing
when real H1 hESC data is not available.

Key improvements over naive random data:
    - Perturbation-specific affected gene sets (not all genes 0-50)
    - Varying effect sizes per perturbation
    - Proper control cell proportions
    - Log-normal expression distribution (biologically realistic)
    - Sparse matrix format matching real scRNA-seq data
"""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def generate_mock_anndata(n_cells: int = 500, n_genes: int = 1000,
                          n_perturbations: int = 10, control_fraction: float = 0.2,
                          n_affected_genes: int = 50, sparsity: float = 0.8,
                          seed: int = 42) -> ad.AnnData:
    """
    Generate a synthetic AnnData object that mimics VCC H1 hESC data structure.
    
    Generates data with:
    - Log-normal base expression (biologically realistic)
    - Each perturbation affects a DIFFERENT set of genes
    - Effect sizes vary by perturbation and gene
    - Proper control/perturbed cell ratio
    
    Args:
        n_cells: Total number of cells
        n_genes: Number of genes
        n_perturbations: Number of perturbation types (excluding control)
        control_fraction: Fraction of cells that are controls
        n_affected_genes: Genes affected per perturbation
        sparsity: Fraction of zero entries (dropout)
        seed: Random seed
        
    Returns:
        AnnData object with official .obs['target_gene'] plus legacy
        .obs['perturbation']/.obs['is_control'] compatibility columns.
    """
    rng = np.random.RandomState(seed)
    
    # --- 1. Base expression (log-normal, biologically motivated) ---
    # Gene means follow log-normal (some genes highly expressed, most low)
    gene_means = rng.lognormal(mean=0.0, sigma=1.0, size=n_genes)
    gene_means = gene_means / gene_means.max() * 3.0  # Scale to reasonable range
    
    # Cell-specific expression with gene-specific variance
    gene_std = gene_means * 0.3 + 0.05  # Higher-expressed genes have more variance
    X = np.zeros((n_cells, n_genes), dtype=np.float32)
    for j in range(n_genes):
        X[:, j] = rng.normal(gene_means[j], gene_std[j], size=n_cells)
    X = np.maximum(X, 0)  # Expression >= 0
    
    # --- 2. Apply dropout (zeros in scRNA-seq) ---
    dropout_mask = rng.random(size=X.shape) < sparsity
    X[dropout_mask] = 0.0
    
    # --- 3. Assign perturbations ---
    n_control = max(10, int(n_cells * control_fraction))
    n_perturbed = n_cells - n_control
    
    control_label = "non-targeting"
    pert_names = [control_label] + [f'GENE_{i}' for i in range(1, n_perturbations + 1)]
    
    # Assign control cells
    assignments = [control_label] * n_control
    
    # Distribute remaining cells across perturbations
    cells_per_pert = n_perturbed // n_perturbations
    remainder = n_perturbed % n_perturbations
    for i, pert in enumerate(pert_names[1:]):
        count = cells_per_pert + (1 if i < remainder else 0)
        assignments.extend([pert] * count)
    
    # Shuffle assignment order
    rng.shuffle(assignments)
    
    # --- 4. Add perturbation-specific biological signals ---
    for pert in pert_names[1:]:
        mask = np.array([a == pert for a in assignments])
        
        # Each perturbation affects a DIFFERENT random set of genes
        affected_genes = rng.choice(n_genes, size=min(n_affected_genes, n_genes), replace=False)
        
        # Effect size varies per gene (some upregulated, some downregulated)
        effects = rng.normal(0.0, 0.5, size=len(affected_genes))
        # Make a few genes have strong effects (like real perturbation targets)
        n_strong = max(1, len(affected_genes) // 5)
        strong_idx = rng.choice(len(affected_genes), size=n_strong, replace=False)
        effects[strong_idx] *= 3.0  # Strong DE genes
        
        X[mask][:, affected_genes] += effects
    
    # Ensure non-negative
    X = np.maximum(X, 0.0)
    
    # --- 5. Build AnnData ---
    obs = pd.DataFrame({
        'target_gene': assignments,
        'cell_type': ['mock_h1'] * n_cells,
        'batch_var': ['mock_batch'] * n_cells,
        'perturbation': assignments,
        'is_control': [a == control_label for a in assignments],
        'n_counts': X.sum(axis=1),
    }, index=[f"cell_{i}" for i in range(n_cells)])
    
    var = pd.DataFrame({
        'gene_name': [f"gene_{i}" for i in range(n_genes)],
        'mean_expression': gene_means,
    }, index=[f"gene_{i}" for i in range(n_genes)])
    
    # Convert to sparse (matches real data format)
    X_sparse = sparse.csr_matrix(X)
    adata = ad.AnnData(X=X_sparse, obs=obs, var=var)
    
    # Summary
    n_actual_perts = len([p for p in adata.obs['target_gene'].unique() if p != control_label])
    print(f"[MockData] Generated: {n_cells} cells, {n_genes} genes, "
          f"{n_actual_perts} perturbations, {n_control} controls")
    
    return adata
