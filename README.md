# Virtual Cell Challenge 2025 Solution

A production-grade implementation for the [Virtual Cell Challenge 2025](https://www.kaggle.com/competitions/virtual-cell-challenge), predicting cellular responses to genetic perturbations (CRISPRi) in human H1 embryonic stem cells.

This solution integrates insights from the top 3 winning strategies with a robust biological prior framework.

## 🏆 Strategy Overview

| Strategy | Inspiration | Implementation |
|----------|-------------|----------------|
| **Foundation Architecture** | BioMap (1st Place) | `PerturbationTransformer` with gene value + identity + perturbation embeddings |
| **Contrastive/Triplet Learning** | XLearning (2nd Place) | `CompositeLoss` with switchable NT-Xent or Triplet discrimination |
| **Statistical Baselines** | Outlier (3rd Place) | 4 baselines: CellMean, PostMean, KNN, Ridge regression |
| **Biological GNN** | Hybrid approaches | `BiologicalGNN` with per-gene perturbation injection + GAT attention |
| **Foundation Adapter** | Transfer learning | `FoundationModelAdapter` wrapping scGPT / Geneformer / custom embeddings |

### Key Differentiators

- **Per-gene perturbation injection**: CRISPRi knocks down a *specific* gene. Our GNN injects the perturbation signal at that gene's node, then propagates through the regulatory network via message passing — biologically accurate.
- **Composite loss targeting all 3 metrics**: MSE/MAE (→ MAE metric), Contrastive/Triplet (→ PDS metric), DE-weighted (→ DES metric).
- **Data augmentation for low-cell perturbations**: Gaussian noise, Mixup, and control-perturbed interpolation to combat the ~50-200 cells/perturbation bottleneck.

## 📂 Project Structure

```
virtual-cell-challenge/
├── src/
│   ├── models/
│   │   ├── transformer.py          # PerturbationTransformer (scGPT-aligned)
│   │   ├── gnn.py                  # BiologicalGNN (GAT + per-gene injection)
│   │   ├── foundation_adapter.py   # scGPT / Geneformer adapter
│   │   ├── hybrid.py               # HybridPredictionModel (ensemble builder)
│   │   ├── ensemble.py             # NumpyEnsemble (weighted averaging)
│   │   └── baseline.py             # CellMean, PostMean, KNN, Ridge baselines
│   ├── training/
│   │   ├── loss.py                 # CompositeLoss (MSE + Contrastive/Triplet + DE)
│   │   ├── train.py                # Training loop (AMP, augmentation, W&B)
│   │   ├── finetune.py             # 3-phase progressive fine-tuning
│   │   └── hyperparam_search.py    # Optuna hyperparameter optimization
│   ├── evaluation/
│   │   └── metrics.py              # DES, PDS, MAE (official challenge metrics)
│   ├── data/
│   │   ├── dataset.py              # PerturbationDataset, DeltaLearningDataset
│   │   ├── augmentation.py         # Gaussian noise, Mixup, interpolation
│   │   ├── preprocessing.py        # scanpy QC → normalize → HVG → PCA → Harmony
│   │   ├── biological_knowledge.py # GRN builder (STRING/KEGG/coexpr) + features
│   │   └── mock_data.py            # Synthetic data generator for testing
│   └── utils/
│       ├── config.py               # VCCConfig dataclass
│       └── seed.py                 # Reproducibility utility
├── scripts/
│   ├── generate_submission.py      # Submission builder (control cells + .vcc)
│   ├── download_data.py            # Dataset fetcher
│   ├── run_baselines_test.py       # Baseline verification
│   └── run_advanced_models_test.py # Model verification
├── notebooks/
│   ├── 01_eda.py                   # Exploratory Data Analysis
│   └── 02_pipeline_demo.py         # End-to-end pipeline demonstration
└── requirements.txt
```

## 🚀 Getting Started

### 1. Installation

```bash
pip install -r requirements.txt
```

**Key dependencies**: `torch`, `anndata`, `scanpy`, `scikit-learn`, `numpy`, `pandas`

**Optional**: `torch_geometric` (for PyG GATConv), `mygene` (for GO features), `wandb` (logging), `optuna` (HPO)

### 2. Data

Place your training data at `data/raw/train.h5ad`, or use mock data for testing:

```python
from src.data.mock_data import generate_mock_anndata
adata = generate_mock_anndata(n_cells=800, n_genes=500, n_perturbations=15)
```

### 3. Preprocessing

```python
from src.data.preprocessing import preprocess_vcc_data
adata_clean = preprocess_vcc_data(adata, n_top_genes=2000, batch_correct=True)
```

### 4. Training

```bash
# Transformer with contrastive loss + mixed precision
python -m src.training.train --model transformer --epochs 50 --use_embeddings \
    --discrimination contrastive --amp --data_path data/raw/train.h5ad

# GNN with triplet loss + 3x augmentation
python -m src.training.train --model gnn --epochs 50 --use_embeddings \
    --discrimination triplet --augment 3 --data_path data/raw/train.h5ad
```

**All training flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `transformer` | `transformer` or `gnn` |
| `--epochs` | `50` | Training epochs |
| `--lr` | `1e-4` | Learning rate |
| `--batch_size` | `32` | Batch size |
| `--alpha` | `1.0` | Reconstruction loss weight |
| `--beta` | `0.1` | Discrimination loss weight |
| `--gamma` | `0.05` | DE loss weight |
| `--discrimination` | `contrastive` | `contrastive` or `triplet` |
| `--amp` | off | Mixed precision training |
| `--augment` | `1` | Augmentation factor (1 = none) |
| `--use_embeddings` | off | Enable discrimination loss |
| `--wandb` | off | W&B logging |

### 5. Submission

```bash
python scripts/generate_submission.py --model transformer \
    --checkpoint checkpoints/best_transformer.pt \
    --data_path data/raw/train.h5ad \
    --output submission.h5ad --n_cells 100 --n_control 500
```

Submission includes:
- 500 control cells (with noise for diversity)
- 100 predicted perturbed cells per perturbation (with noise)
- Automatic `.vcc` packaging via `cell_eval` if installed

## 🧠 Model Details

### PerturbationTransformer

**Architecture**: Encoder-only Transformer (scGPT-aligned)

- **Inputs**: Gene value embedding (continuous → d_model) + Gene identity embedding + Perturbation embedding
- **Output**: Predicted Δexpression (delta learning)
- **Features**: Gradient checkpointing, optional embedding output for contrastive loss

### BiologicalGNN

**Architecture**: Graph Attention Network on Gene Regulatory Network

- **Graph**: Nodes = genes, Edges = regulatory interactions (STRING/KEGG/co-expression)
- **Key innovation**: Perturbation signal injected at the **specific target gene node**, not broadcast globally. This models real CRISPRi biology where gene knockdown propagates through the regulatory network.
- **Supports**: Multi-head GAT attention (`use_attention=True`) or basic GCN (`use_attention=False`)

### CompositeLoss

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{recon}} + \beta \cdot \mathcal{L}_{\text{disc}} + \gamma \cdot \mathcal{L}_{\text{DE}}$$

| Component | Targets | Options |
|-----------|---------|---------|
| Reconstruction | MAE metric | 50/50 MAE + MSE blend |
| Discrimination | PDS metric | NT-Xent (contrastive) or Triplet loss |
| DE-weighted | DES metric | Top-K DEGs upweighted 5× |

### FoundationModelAdapter

Wraps pre-trained models behind a unified interface:
- **scGPT**: Transformer-based single-cell foundation model
- **Geneformer**: Attention-based gene expression encoder
- **Custom embeddings**: Load pre-computed gene embeddings (`.npy`)
- **Learnable**: Randomly initialized (no pre-training needed)

Supports 3-phase progressive fine-tuning: frozen → partial unfreeze → full fine-tune.

## 📊 Evaluation Metrics

| Metric | Description | Our Optimization |
|--------|-------------|-----------------|
| **DES** | Differential Expression Score — overlap of top-K DEGs | DE-weighted loss (γ=0.05) |
| **PDS** | Perturbation Discrimination Score — are perturbations distinguishable? | Contrastive/Triplet loss (β=0.1) |
| **MAE** | Mean Absolute Error — raw prediction accuracy | MSE+MAE reconstruction (α=1.0) |

**Overall Score** = mean of relative improvements over baseline for each metric.

## 📓 Notebooks

| Notebook | Description |
|----------|-------------|
| `01_eda.py` | QC metrics, perturbation distribution, DEG analysis, UMAP, baseline benchmarks |
| `02_pipeline_demo.py` | End-to-end: preprocessing → augmentation → GRN → training → eval → submission |

Open in VS Code with Python cell markers (`# %%`) for interactive execution.

## 🔬 Biological Knowledge Integration

- **STRING database**: Protein-protein interaction edges (score ≥ 700)
- **KEGG pathways**: Complete subgraph per pathway (weight ∝ 1/pathway_size)
- **Co-expression**: Top-K correlated genes from training data
- **BiologicalFeatureExtractor**: Network degree, betweenness centrality, GO terms (via mygene), expression statistics, perturbation target indicators

## License

MIT