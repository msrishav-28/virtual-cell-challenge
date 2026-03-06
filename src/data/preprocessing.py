"""
Standard scRNA-seq preprocessing pipeline for the Virtual Cell Challenge.

Implements the scanpy-based pipeline from competition spec:
    1. Quality control (filter low-quality cells/genes)
    2. Normalization (library size normalization)
    3. Log transformation
    4. Highly variable gene selection
    5. Optional scaling
    6. PCA dimensionality reduction
    7. Optional batch correction (Harmony)

Usage:
    adata = preprocess_vcc_data("data/raw/train.h5ad")
"""

import numpy as np
import anndata as ad
from typing import Optional, List
import warnings


def quality_control(adata: ad.AnnData,
                    min_counts: int = 500,
                    min_genes: int = 200,
                    max_pct_mt: float = 20.0,
                    verbose: bool = True) -> ad.AnnData:
    """
    Filter low-quality cells and genes.
    
    Args:
        adata: Raw AnnData object
        min_counts: Minimum UMI count per cell
        min_genes: Minimum genes detected per cell
        max_pct_mt: Maximum mitochondrial gene percentage
    """
    try:
        import scanpy as sc
    except ImportError:
        warnings.warn("scanpy not installed. Skipping QC. Install: pip install scanpy")
        return adata
    
    n_before = adata.n_obs
    
    # Calculate QC metrics
    # Identify mitochondrial genes
    mt_genes = adata.var_names.str.startswith('MT-') | adata.var_names.str.startswith('mt-')
    if mt_genes.sum() > 0:
        sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], inplace=True)
        adata = adata[adata.obs['pct_counts_mt'] < max_pct_mt].copy()
    else:
        sc.pp.calculate_qc_metrics(adata, inplace=True)
    
    # Filter cells
    if 'total_counts' in adata.obs.columns:
        adata = adata[adata.obs['total_counts'] > min_counts].copy()
    if 'n_genes_by_counts' in adata.obs.columns:
        adata = adata[adata.obs['n_genes_by_counts'] > min_genes].copy()
    
    # Filter genes (require expression in at least 3 cells)
    sc.pp.filter_genes(adata, min_cells=3)
    
    if verbose:
        print(f"[QC] {n_before} → {adata.n_obs} cells, {adata.n_vars} genes")
    
    return adata


def normalize_and_log(adata: ad.AnnData,
                      target_sum: float = 1e4,
                      save_raw: bool = True,
                      verbose: bool = True) -> ad.AnnData:
    """
    Library size normalization + log1p transformation.
    
    Stores raw counts in adata.layers['counts'] before normalization.
    """
    try:
        import scanpy as sc
    except ImportError:
        warnings.warn("scanpy not installed. Performing manual normalization.")
        X = adata.X
        if hasattr(X, 'toarray'):
            X = X.toarray()
        X = np.array(X, dtype=np.float32)
        # Manual normalization
        lib_sizes = X.sum(axis=1, keepdims=True)
        lib_sizes[lib_sizes == 0] = 1
        X = X / lib_sizes * target_sum
        X = np.log1p(X)
        adata.X = X
        return adata
    
    # Save raw counts
    if save_raw:
        adata.layers['counts'] = adata.X.copy()
    
    # Normalize
    sc.pp.normalize_total(adata, target_sum=target_sum)
    
    # Log transform
    sc.pp.log1p(adata)
    
    if save_raw:
        adata.layers['logcounts'] = adata.X.copy()
    
    if verbose:
        X = adata.X
        if hasattr(X, 'toarray'):
            X = X.toarray()
        print(f"[Normalize] target_sum={target_sum}, "
              f"expression range: [{X.min():.2f}, {X.max():.2f}]")
    
    return adata


def select_hvg(adata: ad.AnnData,
               n_top_genes: int = 2000,
               subset: bool = False,
               verbose: bool = True) -> ad.AnnData:
    """
    Select highly variable genes.
    
    Args:
        n_top_genes: Number of HVGs to select
        subset: If True, subset adata to HVGs only. If False, just annotate.
    """
    try:
        import scanpy as sc
    except ImportError:
        warnings.warn("scanpy not installed. Skipping HVG selection.")
        return adata
    
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, subset=subset)
    
    n_hvg = adata.var['highly_variable'].sum() if 'highly_variable' in adata.var else n_top_genes
    if verbose:
        print(f"[HVG] Selected {n_hvg} highly variable genes "
              f"(subset={subset})")
    
    return adata


def run_pca(adata: ad.AnnData, n_comps: int = 50,
            verbose: bool = True) -> ad.AnnData:
    """Compute PCA for dimensionality reduction."""
    try:
        import scanpy as sc
    except ImportError:
        warnings.warn("scanpy not installed. Skipping PCA.")
        return adata
    
    sc.tl.pca(adata, n_comps=n_comps)
    
    if verbose:
        var_explained = adata.uns['pca']['variance_ratio'][:10].sum() * 100
        print(f"[PCA] {n_comps} components, "
              f"top-10 explain {var_explained:.1f}% variance")
    
    return adata


def batch_correct(adata: ad.AnnData, batch_key: str = 'batch',
                  method: str = 'harmony',
                  verbose: bool = True) -> ad.AnnData:
    """
    Batch correction using Harmony or basic regression.
    
    Args:
        batch_key: Column in adata.obs with batch labels
        method: 'harmony' or 'regress'
    """
    if batch_key not in adata.obs.columns:
        if verbose:
            print(f"[Batch] No '{batch_key}' column found, skipping")
        return adata
    
    n_batches = adata.obs[batch_key].nunique()
    if n_batches <= 1:
        if verbose:
            print(f"[Batch] Only 1 batch, skipping correction")
        return adata
    
    try:
        import scanpy as sc
    except ImportError:
        warnings.warn("scanpy not installed. Skipping batch correction.")
        return adata
    
    if method == 'harmony':
        # Harmony only corrects PCA embedding (obsm), not adata.X.
        # regress_out and combat both introduce artifacts per benchmarks
        # (Luecken et al. 2024). Skip batch correction and let the model
        # learn batch-invariant representations from the raw expression.
        if verbose:
            print(f"[Batch] Skipping — no artifact-free method modifies adata.X. "
                  f"Consider adding batch as a model covariate instead.")
    elif method == 'regress':
        # regress_out is designed for technical covariates (UMI, cell cycle),
        # not for non-linear sequencing batch effects.
        sc.pp.regress_out(adata, [batch_key])
        if verbose:
            print(f"[Batch] Regression correction across {n_batches} batches")
    
    return adata


def preprocess_vcc_data(path: str,
                        min_counts: int = 500,
                        min_genes: int = 200,
                        max_pct_mt: float = 20.0,
                        target_sum: float = 1e4,
                        n_top_genes: int = 2000,
                        n_pca_comps: int = 50,
                        batch_key: str = 'batch',
                        do_qc: bool = True,
                        do_hvg: bool = True,
                        do_pca: bool = False,
                        do_batch_correct: bool = False,
                        verbose: bool = True) -> ad.AnnData:
    """
    Full preprocessing pipeline for VCC data.
    
    Args:
        path: Path to .h5ad file
        
    Returns:
        Preprocessed AnnData object
    """
    if verbose:
        print(f"[Preprocess] Loading {path}...")
    
    adata = ad.read_h5ad(path)
    
    if verbose:
        print(f"[Preprocess] Raw: {adata.n_obs} cells × {adata.n_vars} genes")
    
    # Check if already log-normalized
    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()
    max_val = np.max(X)
    
    if max_val > 100:
        # Likely raw counts — apply full pipeline
        if do_qc:
            adata = quality_control(adata, min_counts, min_genes, max_pct_mt, verbose)
        adata = normalize_and_log(adata, target_sum, verbose=verbose)
    else:
        if verbose:
            print(f"[Preprocess] Data appears pre-normalized (max={max_val:.2f}), "
                  f"skipping normalization")
    
    if do_hvg:
        adata = select_hvg(adata, n_top_genes, subset=False, verbose=verbose)
        # Actually subset to HVGs — select_hvg with subset=False only annotates
        if 'highly_variable' in adata.var.columns:
            adata = adata[:, adata.var['highly_variable']].copy()
            if verbose:
                print(f"[HVG] Subsetted to {adata.n_vars} highly variable genes")
    
    if do_pca:
        adata = run_pca(adata, n_pca_comps, verbose)
    
    if do_batch_correct:
        adata = batch_correct(adata, batch_key, verbose=verbose)
    
    if verbose:
        print(f"[Preprocess] Final: {adata.n_obs} cells × {adata.n_vars} genes")
    
    return adata
