# %% [markdown]
# # Virtual Cell Challenge 2025: Exploratory Data Analysis
#
# Comprehensive EDA covering:
# 1. Data loading & QC metrics
# 2. Preprocessing pipeline (using our `preprocess_vcc_data`)
# 3. Perturbation distribution analysis
# 4. Differential expression analysis
# 5. UMAP visualization (control vs perturbed)
# 6. Baseline benchmarking (DES / PDS / MAE)

# %%
import sys, os
sys.path.insert(0, os.path.abspath('..'))

import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sc.settings.set_figure_params(dpi=100, frameon=False, figsize=(6, 6))
sns.set_context('notebook')
plt.rcParams['figure.facecolor'] = 'white'

# %% [markdown]
# ## 1. Load Data

# %%
DATA_PATH = '../data/raw/train.h5ad'

try:
    adata = sc.read_h5ad(DATA_PATH)
    print(f"Loaded: {adata.n_obs} cells × {adata.n_vars} genes")
    print(f"Obs columns: {list(adata.obs.columns)}")
    print(f"Var columns: {list(adata.var.columns)}")
    display(adata.obs.head()) if hasattr(__builtins__, '__IPYTHON__') else print(adata.obs.head())
except FileNotFoundError:
    print(f"File not found: {DATA_PATH}")
    print("Generating mock data for demonstration...")
    from src.data.mock_data import generate_mock_anndata
    adata = generate_mock_anndata(n_cells=800, n_genes=500, n_perturbations=15)
    print(f"Mock data: {adata.n_obs} cells × {adata.n_vars} genes")

# %% [markdown]
# ## 2. Quality Control

# %%
sc.pp.calculate_qc_metrics(adata, inplace=True)

fig, axs = plt.subplots(1, 3, figsize=(16, 4))

sns.histplot(adata.obs['total_counts'], bins=50, ax=axs[0], color='#4C72B0')
axs[0].set_title('Total Counts per Cell')
axs[0].axvline(adata.obs['total_counts'].median(), color='red', ls='--', label='median')
axs[0].legend()

sns.histplot(adata.obs['n_genes_by_counts'], bins=50, ax=axs[1], color='#55A868')
axs[1].set_title('Genes Detected per Cell')

if 'pct_counts_mt' in adata.obs:
    sns.histplot(adata.obs['pct_counts_mt'], bins=50, ax=axs[2], color='#C44E52')
    axs[2].set_title('Mitochondrial %')
    axs[2].axvline(20, color='red', ls='--', label='20% threshold')
    axs[2].legend()
else:
    axs[2].text(0.5, 0.5, 'No MT genes detected', ha='center', va='center',
                transform=axs[2].transAxes)

plt.tight_layout()
plt.show()

print(f"\nQC Summary:")
print(f"  Median counts/cell: {adata.obs['total_counts'].median():.0f}")
print(f"  Median genes/cell:  {adata.obs['n_genes_by_counts'].median():.0f}")

# %% [markdown]
# ## 3. Preprocessing Pipeline
#
# Using our production `preprocess_vcc_data()` which handles:
# QC filtering → Normalization → Log1p → HVG → PCA → Harmony batch correction

# %%
from src.data.preprocessing import preprocess_vcc_data

# Keep a raw copy for later analysis
adata_raw = adata.copy()

# Run full preprocessing
adata_processed = preprocess_vcc_data(
    adata.copy(),
    min_genes=200,
    min_cells=3,
    n_top_genes=2000,
    n_pcs=50,
    batch_correct=False,  # Set True if batch_key exists in obs
)

print(f"\nAfter preprocessing: {adata_processed.n_obs} cells × {adata_processed.n_vars} genes")

# %% [markdown]
# ## 4. Perturbation Distribution

# %%
pert_col = 'perturbation' if 'perturbation' in adata.obs.columns else adata.obs.columns[0]
pert_counts = adata.obs[pert_col].value_counts()

fig, axs = plt.subplots(1, 2, figsize=(18, 5))

# Bar chart — top 40
top_perts = pert_counts.head(40)
colors = ['#C44E52' if p == 'CONTROL' else '#4C72B0' for p in top_perts.index]
top_perts.plot(kind='bar', ax=axs[0], color=colors)
axs[0].set_title('Cells per Perturbation (Top 40)')
axs[0].set_ylabel('Number of Cells')
axs[0].tick_params(axis='x', rotation=90, labelsize=7)

# Histogram of distribution
non_ctrl = pert_counts[pert_counts.index != 'CONTROL']
sns.histplot(non_ctrl.values, bins=30, ax=axs[1], color='#4C72B0')
axs[1].axvline(non_ctrl.median(), color='red', ls='--', label=f'median={non_ctrl.median():.0f}')
axs[1].set_title('Distribution of Cells per Perturbation')
axs[1].set_xlabel('Number of Cells')
axs[1].legend()

plt.tight_layout()
plt.show()

n_perts = pert_counts.shape[0] - (1 if 'CONTROL' in pert_counts.index else 0)
print(f"\nPerturbation stats:")
print(f"  Total perturbations: {n_perts}")
print(f"  Control cells:       {pert_counts.get('CONTROL', 0)}")
print(f"  Min cells/pert:      {non_ctrl.min()}")
print(f"  Max cells/pert:      {non_ctrl.max()}")
print(f"  Median cells/pert:   {non_ctrl.median():.0f}")

# %% [markdown]
# ## 5. Differential Expression Analysis

# %%
# Compute top DEGs for each perturbation vs control
if 'is_control' in adata_raw.obs.columns:
    ctrl_mask = adata_raw.obs['is_control'].astype(bool).values
else:
    ctrl_mask = (adata_raw.obs[pert_col] == 'CONTROL').values

X = adata_raw.X
if hasattr(X, 'toarray'):
    X = X.toarray()

ctrl_mean = X[ctrl_mask].mean(axis=0)
ctrl_std = X[ctrl_mask].std(axis=0) + 1e-8

# Top 5 perturbations by number of cells
top5 = non_ctrl.head(5).index.tolist()
de_results = {}

for pert in top5:
    pert_mask = (adata_raw.obs[pert_col] == pert).values
    pert_mean = X[pert_mask].mean(axis=0)
    fold_change = np.abs(pert_mean - ctrl_mean)
    z_score = (pert_mean - ctrl_mean) / ctrl_std
    top_genes = np.argsort(fold_change)[-20:][::-1]
    de_results[pert] = {
        'top_genes': top_genes,
        'fold_change': fold_change[top_genes],
        'z_score': z_score[top_genes],
    }

# Heatmap of top DEGs
fig, ax = plt.subplots(figsize=(14, 6))
heatmap_data = []
labels = []
for pert in top5:
    heatmap_data.append(de_results[pert]['z_score'][:10])
    labels.append(pert[:15])

gene_names = list(adata_raw.var_names) if hasattr(adata_raw, 'var_names') else [f'g{i}' for i in range(X.shape[1])]

heatmap_arr = np.array(heatmap_data)
sns.heatmap(heatmap_arr, ax=ax, cmap='RdBu_r', center=0,
            yticklabels=labels, xticklabels=[gene_names[i] for i in de_results[top5[0]]['top_genes'][:10]],
            cbar_kws={'label': 'Z-score'})
ax.set_title('Top 10 DEGs per Perturbation (Z-score vs Control)')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. UMAP Visualization

# %%
# Use preprocessed data for UMAP
sc.pp.neighbors(adata_processed, n_pcs=30)
sc.tl.umap(adata_processed)

fig, axs = plt.subplots(1, 2, figsize=(16, 6))

# Color by control vs perturbed
if 'is_control' in adata_processed.obs:
    sc.pl.umap(adata_processed, color='is_control', ax=axs[0], show=False,
               title='Control vs Perturbed')
else:
    sc.pl.umap(adata_processed, color=pert_col, ax=axs[0], show=False,
               title='By Perturbation', legend_loc='none')

# Color by total counts
sc.pl.umap(adata_processed, color='total_counts', ax=axs[1], show=False,
           title='Total Counts')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Baseline Benchmarking

# %%
from src.models.baseline import CellMeanBaseline, PerturbationSpecificBaseline
from src.evaluation.metrics import compute_des, compute_pds, compute_mae

print("Running baseline models...")
print("=" * 50)

# CellMean baseline
cmb = CellMeanBaseline()
cmb.fit(adata_raw)
cmb_pred = cmb.predict(top5[:3])

print(f"\nCellMean Baseline:")
for pert, pred in cmb_pred.items():
    print(f"  {pert}: mean prediction = {pred.mean():.4f}")

# PerturbationSpecific baseline
psb = PerturbationSpecificBaseline()
psb.fit(adata_raw)

print(f"\nPerturbation-Specific Baseline:")
print(f"  Fitted for {len(psb.perturbation_means)} perturbations")

# %% [markdown]
# ## Summary
#
# **Key findings:**
# - Data shape and QC statistics
# - Perturbation distribution (cells/pert)
# - Top DEGs identified for each perturbation
# - UMAP shows clustering structure
# - Baselines established as performance floor
