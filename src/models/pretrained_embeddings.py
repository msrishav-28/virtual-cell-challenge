"""
Pre-trained gene embedding utilities.

Handles downloading, loading, and mapping pre-trained gene embeddings
from various sources (scGPT, Geneformer, Gene2Vec, custom).

Supported formats:
    - .npy (numpy arrays)
    - .pt  (PyTorch tensors)
    - .csv (gene_name, emb_0, emb_1, ...)
    - .npz (with 'embeddings' and 'gene_names' keys)
"""

import os
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
import json


def load_gene_embeddings(path: str) -> np.ndarray:
    """
    Load pre-trained gene embeddings from file.
    
    Args:
        path: Path to embedding file (.npy, .pt, .csv, .npz)
        
    Returns:
        (n_genes, embedding_dim) numpy array
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Embedding file not found: {path}")
    
    ext = os.path.splitext(path)[1].lower()
    
    if ext == '.npy':
        embeddings = np.load(path)
    elif ext == '.pt':
        embeddings = torch.load(path, map_location='cpu', weights_only=True).numpy()
    elif ext == '.npz':
        data = np.load(path, allow_pickle=True)
        embeddings = data['embeddings']
    elif ext == '.csv':
        import pandas as pd
        df = pd.read_csv(path, index_col=0)
        embeddings = df.values.astype(np.float32)
    else:
        raise ValueError(f"Unsupported embedding format: {ext}")
    
    print(f"[Embeddings] Loaded: {embeddings.shape} from {os.path.basename(path)}")
    return embeddings.astype(np.float32)


def load_gene_embeddings_with_names(path: str) -> Tuple[np.ndarray, List[str]]:
    """
    Load embeddings along with gene names.
    
    Returns:
        embeddings: (n_genes, dim) array
        gene_names: list of gene name strings
    """
    ext = os.path.splitext(path)[1].lower()
    
    if ext == '.npz':
        data = np.load(path, allow_pickle=True)
        embeddings = data['embeddings'].astype(np.float32)
        gene_names = list(data['gene_names'])
    elif ext == '.csv':
        import pandas as pd
        df = pd.read_csv(path, index_col=0)
        embeddings = df.values.astype(np.float32)
        gene_names = list(df.index)
    else:
        # For .npy/.pt, try loading companion _names file
        embeddings = load_gene_embeddings(path)
        names_path = path.replace(ext, '_names.json')
        if os.path.exists(names_path):
            with open(names_path) as f:
                gene_names = json.load(f)
        else:
            gene_names = [f"gene_{i}" for i in range(embeddings.shape[0])]
    
    return embeddings, gene_names


def map_gene_names(pretrained_embeddings: np.ndarray,
                   pretrained_gene_names: List[str],
                   target_gene_names: List[str],
                   fill_strategy: str = "random") -> np.ndarray:
    """
    Map pre-trained embeddings to target gene order.
    
    Handles mismatches between pre-trained gene set and VCC gene set:
    - Matched genes: use pre-trained embedding
    - Unmatched genes: fill with mean, zeros, or random
    
    Args:
        pretrained_embeddings: (N_pretrained, dim) pre-trained embeddings
        pretrained_gene_names: gene names matching rows of pretrained_embeddings
        target_gene_names: gene names we need embeddings for (VCC gene list)
        fill_strategy: "mean" | "zeros" | "random" for unmatched genes
        
    Returns:
        (len(target_gene_names), dim) mapped embeddings
    """
    dim = pretrained_embeddings.shape[1]
    name_to_idx = {name.upper(): i for i, name in enumerate(pretrained_gene_names)}
    
    # Fill value for unmatched genes
    if fill_strategy == "mean":
        fill_value = pretrained_embeddings.mean(axis=0)
    elif fill_strategy == "zeros":
        fill_value = np.zeros(dim, dtype=np.float32)
    elif fill_strategy == "random":
        std = pretrained_embeddings.std()
        rng = np.random.RandomState(42)
        fill_value = None  # Generate per-gene
    else:
        raise ValueError(f"Unknown fill strategy: {fill_strategy}")
    
    mapped = np.zeros((len(target_gene_names), dim), dtype=np.float32)
    matched = 0
    
    for i, gene in enumerate(target_gene_names):
        idx = name_to_idx.get(gene.upper())
        if idx is not None:
            mapped[i] = pretrained_embeddings[idx]
            matched += 1
        elif fill_strategy == "random":
            std = pretrained_embeddings.std()
            rng = np.random.RandomState(42 + i)
            mapped[i] = rng.randn(dim).astype(np.float32) * std * 0.1
        else:
            mapped[i] = fill_value
    
    coverage = matched / len(target_gene_names) * 100
    print(f"[Embeddings] Gene mapping: {matched}/{len(target_gene_names)} matched "
          f"({coverage:.1f}% coverage)")
    
    if coverage < 50.0:
        raise ValueError(
            f"Gene embedding coverage critically low: {coverage:.1f}% "
            f"({matched}/{len(target_gene_names)} matched). "
            f"Check that embedding file gene names match adata.var_names format "
            f"(HGNC symbol vs Ensembl ID vs ENSG... prefix)."
        )
    elif coverage < 80.0:
        import warnings
        warnings.warn(f"Gene embedding coverage low: {coverage:.1f}%. "
                      f"Consider a gene name mapping file.")
    
    return mapped


def generate_random_embeddings(n_genes: int, dim: int = 256,
                                seed: int = 42) -> np.ndarray:
    """
    Generate random embeddings for testing.
    Uses orthogonal initialization for better representation spreading.
    """
    rng = np.random.RandomState(seed)
    
    if n_genes <= dim:
        # Use orthogonal vectors (ideal for small gene sets)
        from scipy.stats import ortho_group
        Q = ortho_group.rvs(dim, random_state=rng)
        embeddings = Q[:n_genes].astype(np.float32)
    else:
        # Random normal, then L2 normalize
        embeddings = rng.randn(n_genes, dim).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
    
    return embeddings


def save_embeddings(embeddings: np.ndarray, gene_names: List[str],
                    path: str):
    """Save embeddings with gene names as .npz."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    np.savez(path,
             embeddings=embeddings,
             gene_names=np.array(gene_names))
    print(f"[Embeddings] Saved: {embeddings.shape} to {path}")
