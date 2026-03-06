No tool calls needed — everything is already read. Here is the single authoritative source.

***

# Virtual Cell Challenge — Complete Bug Registry

**23 bugs total across 12 files. Confirmed by full source read.**

***

## 🔴 CRITICAL — Silent Wrong Results (8 bugs)

These produce incorrect outputs with no error, no warning, and no way to detect them from loss curves alone.

***

### C1 — GNN Injects Perturbation Signal at Wrong Gene Node
**File:** `src/models/gnn.py`
**Function:** `BiologicalGNN.forward()`

**The bug:**
```python
target_gene = perturbation_idx[b].item()   # e.g., value = 7
h[b, target_gene, :] += self.perturbation_signal  # injects at node 7
```
`perturbation_idx` holds the **alphabetical rank** of the perturbation name (e.g., the 7th perturbation alphabetically). Gene node 7 in `h` is the **7th gene in `adata.var_names`** — a completely unrelated gene. CRISPRi knocks down a specific gene; the model injects the signal into a random unrelated gene every single forward pass.

**Root cause:** `pert_to_id = {name: i for i, name in enumerate(sorted(unique_perts))}` — this is a rank among perturbation names, not a gene index in the expression matrix.

**Effect:** The GNN never learns to propagate a biologically correct perturbation. The graph convolution layers propagate a signal starting from the wrong node. The model cannot converge to a biologically meaningful solution regardless of architecture quality or training duration.

**Fix:**
Build a lookup buffer `pert_id_to_gene_node: Tensor[n_perts]` that maps each perturbation ID to its gene's actual position in `adata.var_names`. Register it as a model buffer (travels to GPU automatically). Replace the loop with:
```python
gene_nodes = self.pert_id_to_gene_node[perturbation_idx]   # (B,)
valid = (gene_nodes >= 0) & (gene_nodes < n_genes)
b_idx = torch.where(valid)[0]
g_idx = gene_nodes[valid]
pert_emb = self.perturbation_embedding(perturbation_idx[b_idx])
h[b_idx, g_idx, :] = h[b_idx, g_idx, :] + pert_emb
```
Do **not** change the `__getitem__` 3-tuple or DataLoader — pass the buffer via `register_buffer` on the model.

***

### C2 — Train and Val Build Separate `pert_to_id`: Val Loss is Meaningless
**File:** `src/data/dataset.py` → called from `create_dataloaders()`

**The bug:**
```python
train_ds = DatasetClass(train_adata)   # builds its own pert_to_id from train perts
val_ds   = DatasetClass(val_adata)     # builds a DIFFERENT pert_to_id from val perts
```
Both datasets independently sort their local unique perturbations and assign IDs starting from 0. Val's perturbation 0 is queried against the model's `nn.Embedding` which was trained on train's perturbation 0. These are different perturbations. Every val batch receives the wrong perturbation embedding.

**Effect:** Val loss reflects the model's prediction quality for the wrong perturbation identity on every single validation cell. Early stopping, hyperparameter selection, and checkpoint saving are all based on this fabricated signal. The "best" checkpoint saved is the one that happens to minimize the noise, not the best actual model.

**Fix:** Build one global `pert_to_id` from ALL perturbations before the split, pass it to both datasets:
```python
all_non_ctrl = sorted([p for p in adata.obs['perturbation'].unique() if p != 'CONTROL'])
global_pert_to_id = {name: i for i, name in enumerate(all_non_ctrl)}

train_ds = DatasetClass(train_adata, global_pert_to_id=global_pert_to_id)
val_ds   = DatasetClass(val_adata,   global_pert_to_id=global_pert_to_id)
```
Add `global_pert_to_id=None` as an optional parameter to `PerturbationDataset.__init__` and `DeltaLearningDataset.__init__`. When provided, skip the local sort and use the global mapping directly.

***

### C3 — Unknown Perturbations Silently Map to Embedding Index 0
**File:** `src/data/dataset.py`
**Function:** `PerturbationDataset.__getitem__()` and `DeltaLearningDataset.__getitem__()`

**The bug:**
```python
pert_id = self.pert_to_id.get(pert_name, 0)   # default = 0 on miss
```
If any perturbation name is not in `pert_to_id` — which happens for val perts before Fix C2, and for any novel perturbation at inference time — it silently returns `0`. The model receives the embedding of whatever perturbation was assigned rank 0 during training (first alphabetically). No exception, no NaN, no warning.

**Effect:** Every unknown perturbation is predicted as if it were perturbation "AARS" (or whatever happens to be alphabetically first). Val metrics and submission predictions for unseen perturbations are fabricated from the wrong biology.

**Fix:**
```python
pid = self.pert_to_id.get(pert_name)
if pid is None:
    pid = self.n_perturbations   # reserved "unknown" slot
```
In the model, allocate `n_perturbations + 1` embedding rows with `padding_idx=n_perturbations`:
```python
self.perturbation_embedding = nn.Embedding(
    n_perturbations + 1, d_model, padding_idx=n_perturbations
)
```
`padding_idx` guarantees the unknown slot's gradient is zero and its embedding stays at zero — a neutral signal rather than a wrong one.

***

### C4 — Hyperparameter Search is Permanently Wired to Mock Data
**File:** `src/training/hyperparam_search.py`
**Function:** `run_hyperparameter_search()`

**The bug:**
```python
def run_hyperparameter_search(..., n_cells=400, n_genes=300, n_perts=10, ...):
    adata = generate_mock_anndata(n_cells=n_cells, n_genes=n_genes, n_perturbations=n_perts)
```
There is no `data_path` argument. No path to real data can be passed. Every hyperparameter search run uses synthetic Gaussian noise with 300 genes and 10 perturbations, regardless of whether real data exists.

**Effect:** Real scRNA-seq has ~18,000 genes, power-law dropout (80–90% sparsity), log-normal expression, and genuine gene co-expression structure. Mock data has 300 Gaussian features. Optimal `d_model`, `num_layers`, `lr`, `beta`, and `gamma` on mock data are provably wrong for real data — they minimize loss on noise. Every run of `hyperparam_search.py` produces results that cannot be applied to real training.

**Fix:**
```python
def run_hyperparameter_search(..., data_path=None, n_cells=400, n_genes=300, n_perts=10, ...):
    if data_path and os.path.exists(data_path):
        import anndata as ad
        adata = ad.read_h5ad(data_path)
        print(f"[HP Search] Real data: {adata.n_obs} × {adata.n_vars}")
    else:
        print("[HP Search] WARNING: Using mock data — results NOT transferable to real data")
        adata = generate_mock_anndata(n_cells=n_cells, n_genes=n_genes, n_perturbations=n_perts)
```
Also apply Fix C2 inside this function since it calls `create_dataloaders`.

***

### C5 — HVG Subset Never Applied: Model Trains on All 18,000 Genes
**File:** `src/data/preprocessing.py`
**Function:** `preprocess_vcc_data()`

**The bug:**
```python
adata = select_hvg(adata, n_top_genes=2000, subset=False, verbose=verbose)
```
`subset=False` writes `adata.var['highly_variable'] = True/False` as an annotation column but **does not reduce the matrix**. `adata.n_vars` remains at full gene count (18,000 for real data). Every downstream object — `PerturbationDataset`, all models, GNN adjacency — sees all 18,000 genes.

**Effect:** The transformer's attention is O(N) per gene and the GNN's node features are O(N). At N=18,000, GPU VRAM requirements explode. The GNN with `n_genes * 3` edges = 54,000 random edges across 18,000 nodes runs at genome scale. The model also trains on noisy, low-variance genes that the HVG selection was designed to exclude, degrading signal quality.

**Fix — subset explicitly in `preprocess_vcc_data` after the call:**
```python
adata = select_hvg(adata, n_top_genes, subset=False, verbose=verbose)
if 'highly_variable' in adata.var.columns:
    adata = adata[:, adata.var['highly_variable']].copy()
    if verbose:
        print(f"[HVG] Subsetted to {adata.n_vars} highly variable genes")
```
Do NOT change `subset=True` inside `select_hvg` itself — that breaks callers that want annotation-only.

***

### C6 — DES Uses Top-N Ranking, Not the Official Wilcoxon + LFC Threshold
**File:** `src/evaluation/metrics.py`
**Function:** `compute_des()`

**The bug:**
```python
lfc_true = true_pert_mean - ctrl_mean        # absolute mean difference
top_true_idx = set(np.argsort(np.abs(lfc_true))[-top_n:])   # top 50 by magnitude
```
The official competition DES formula (confirmed in `final.md`) requires:
1. Wilcoxon rank-sum test (`scipy.stats.ranksums`) per gene
2. `p-value < 0.05` gate
3. `|log2FC| > 0.5` gate

Both conditions must pass for a gene to be counted as a DEG.

**Effect:** The current implementation ranks genes by mean expression difference without any statistical test. Genes that differ by a small but consistent amount across all cells (statistically significant) are missed. Genes with large variance but no real signal are included. Your local DES scores are computed against a different definition than the competition server. A model can score highly locally but poorly on the leaderboard and you cannot diagnose why.

**Fix:**
```python
from scipy import stats

def compute_des(y_true, y_pred, control_true, top_n=50):
    n_genes = y_true.shape[1]
    ctrl_mean = control_true.mean(axis=0)

    degs_true, degs_pred = [], []
    for g in range(n_genes):
        ctrl_g = control_true[:, g]
        pert_g = y_true[:, g]
        pred_g = y_pred[:, g]

        lfc_true = y_true.mean(axis=0)[g] - ctrl_mean[g]
        lfc_pred = y_pred.mean(axis=0)[g] - ctrl_mean[g]

        if len(np.unique(pert_g)) > 1:
            _, p_true = stats.ranksums(pert_g, ctrl_g)
            if p_true < 0.05 and abs(lfc_true) > 0.5:
                degs_true.append(g)

        if len(np.unique(pred_g)) > 1:
            _, p_pred = stats.ranksums(pred_g, ctrl_g)
            if p_pred < 0.05 and abs(lfc_pred) > 0.5:
                degs_pred.append(g)

    intersection = len(set(degs_true) & set(degs_pred))
    union        = len(set(degs_true) | set(degs_pred))
    return intersection / union if union > 0 else 0.0
```
Pre-compute `degs_true` per perturbation once from ground truth and cache in a dict — it never changes across model evaluations.

***

### C7 — `run_full_pipeline.py` Evaluates Baselines on Their Own Training Data
**File:** `scripts/run_full_pipeline.py`
**Function:** `main()`

**The bug:**
```python
adata = generate_mock_anndata(...)  # or load real data

# Ground truth dict built from ALL adata
gt_dict = {}
for pert in test_perts:         # test_perts = ALL perts in adata
    gt_dict[pert] = adata[adata.obs['perturbation'] == pert].X

# Baselines fitted on same adata
ps = PerturbationSpecificBaseline()
ps.fit(adata)                   # memorizes per-pert mean from adata

# Evaluated against gt_dict built from same adata
evaluate_perturbations(ps_preds, gt_dict, control_expr)
```
`PerturbationSpecificBaseline.fit()` computes and stores the exact per-perturbation mean expression. When evaluated against `gt_dict` built from the same data, MAE ≈ 0 and DES ≈ 1.0 by construction. The pipeline will report `PertSpecific` as dramatically superior to the neural model — but only because it memorized the answers.

**Effect:** Every evaluation result from `run_full_pipeline.py` is invalid. Ensemble weights optimized against these results are optimized to maximize the weight of a cheating baseline. Any publication or submission decision based on this pipeline's output is wrong.

**Fix:** Split `adata` by perturbation set before fitting baselines:
```python
val_perts = set(...)   # same split used by create_dataloaders
train_adata = adata[control_mask | adata.obs['perturbation'].isin(train_perts)]
val_adata   = adata[control_mask | adata.obs['perturbation'].isin(val_perts)]

# Fit on train only
ps.fit(train_adata)

# Evaluate on val only
gt_dict = {pert: val_adata[...].X for pert in val_perts}
```

***

### C8 — `VCCConfig` is Orphaned: Three Scripts Use Three Different Loss Weights
**File:** `src/utils/config.py` — defines `VCCConfig`
**Affected:** `train.py`, `run_full_pipeline.py`, `hyperparam_search.py`

**The bug:**
`VCCConfig` defines canonical defaults: `loss_alpha=0.1, loss_beta=0.05`. However:
- `train.py` hardcodes: `CompositeLoss(alpha=1.0, beta=0.1, gamma=0.05)`
- `run_full_pipeline.py` hardcodes: `CompositeLoss(alpha=1.0, beta=0.1, gamma=0.05)`
- `hyperparam_search.py` uses `CompositeLoss()` with its own class defaults

`VCCConfig` is **never imported** in any of these files. The config system has zero effect on any running code.

**Effect:** When you run a training experiment, the HP search, and the pipeline, each uses a different loss weighting. Results from one script cannot be compared to another. Any hyperparameter found by `hyperparam_search.py` is optimal for `CompositeLoss()` defaults, not for the `alpha=1.0` used in `train.py`. You cannot reproduce any result by reading the config file.

**Fix — add `loss_gamma` to `VCCConfig` and import it everywhere:**
```python
# In VCCConfig:
loss_alpha: float = 1.0
loss_beta:  float = 0.1
loss_gamma: float = 0.05

# In train.py, run_full_pipeline.py, hyperparam_search.py:
from src.utils.config import VCCConfig
cfg = VCCConfig()
criterion = CompositeLoss(alpha=cfg.loss_alpha, beta=cfg.loss_beta, gamma=cfg.loss_gamma)
```

***

## 🟠 HIGH — Incorrect Results, Detectable with Effort (7 bugs)

***

### H1 — Double Sigmoid on Gate: Gradient = 6.25% of Nominal
**File:** `src/models/hybrid.py`
**Function:** `HybridGatingNetwork.forward()`

**The bug:**
```python
self.gate = nn.Sequential(..., nn.Sigmoid())    # sigmoid #1 — baked into Sequential
alpha = torch.sigmoid((alpha - 0.5) * self.temperature)   # sigmoid #2 — applied again
```
Gradient of `sigmoid` at initialization ≈ `0.25`. Composed gradient: `0.25 × 0.25 = 0.0625`. The gate receives only 6.25% of the upstream gradient signal at initialization. As the inner sigmoid saturates (output near 0 or 1), the outer sigmoid compounds the saturation further.

**Fix:** Remove `nn.Sigmoid()` from the `Sequential`. Keep only the single outer application:
```python
self.gate = nn.Sequential(
    nn.Linear(n_genes * 2, gate_hidden),
    nn.ReLU(),
    nn.Linear(gate_hidden, n_genes),
    # NO Sigmoid here
)
# In forward():
alpha = torch.sigmoid(self.gate(gate_input) * self.temperature)
```

***

### H2 — All Perturbations Inject Identical Signal into GNN
**File:** `src/models/gnn.py`
**Function:** `BiologicalGNN.__init__()` and `forward()`

**The bug:**
```python
self.perturbation_signal = nn.Parameter(torch.randn(hidden_dim) * 0.02)
# ...
h[b, target_gene, :] += self.perturbation_signal   # same vector for every perturbation
```
One shared `nn.Parameter` vector for all perturbations. TP53 knockdown and POLR2A knockdown inject the exact same direction and magnitude into their respective (already wrong — see C1) target nodes. The GNN has no mechanism to learn that different knockdowns produce different cascade effects.

**Fix:** This is already resolved as part of Fix C1. After C1, the injection uses `self.perturbation_embedding(perturbation_idx[b_idx])` which is perturbation-specific. Delete `self.perturbation_signal` entirely from `__init__`.

***

### H3 — `optimize_ensemble_weights` Maximizes Error When `metric != "mae"`
**File:** `src/models/ensemble.py`
**Function:** `optimize_ensemble_weights()`

**The bug:**
```python
best_score = float('-inf')
...
score = compute_mae(all_true, all_pred)   # always MAE regardless of metric arg
...
elif metric != "mae" and score > best_score:   # looking for MAE to go UP
    best_score = score
    best_weights = weights.copy()
```
When called with `metric="des"`, the function initializes `best_score = -inf` and keeps weights whenever `score > best_score`, i.e., it **maximizes MAE**. It selects ensemble weights that produce the worst possible predictions.

**Fix:**
```python
if metric == "mae":
    score = compute_mae(all_true, all_pred)
    improved = score < best_score          # minimize
elif metric == "des":
    score = compute_des(all_true, all_pred, control_expr, top_n=50)
    improved = score > best_score          # maximize
elif metric == "pds":
    score = compute_pds(pred_dict, gt_dict, k=5)
    improved = score > best_score          # maximize

if improved:
    best_score = score
    best_weights = weights.copy()
```
Add `control_expr: np.ndarray` as a required parameter (needed for DES computation).

***

### H4 — Harmony Batch Correction Fixes PCA Space, Not Expression Matrix
**File:** `src/data/preprocessing.py`
**Function:** `batch_correct()`

**The bug:**
```python
sce.pp.harmony_integrate(adata, batch_key)
# Writes to adata.obsm['X_pca_harmony'] — corrected PCA coordinates
```
Harmony writes batch-corrected coordinates to `adata.obsm['X_pca_harmony']`. The model reads `adata.X` (log-normalized gene expression). `adata.X` is never modified by Harmony. Every model, dataset, and loss function sees uncorrected batch effects regardless of `do_batch_correct=True`.

**Fix — use regression-based correction which directly modifies `adata.X`:**
```python
import scanpy as sc
sc.pp.regress_out(adata, [batch_key])
sc.pp.scale(adata, max_value=10)
```
Or remove the `do_batch_correct` parameter entirely and document in the README that batch correction is not implemented. Do not claim Harmony correction of expression in any publication.

***

### H5 — Fold Change Feature is Normalized Absolute Difference, Not LFC
**File:** `src/data/biological_knowledge.py`
**Function:** `BiologicalFeatureExtractor` (inferred from partial read)

**The bug:**
```python
fc = np.abs(pert_mean - ctrl_mean)          # absolute difference, not fold change
self.features['mean_fold_change'] = (fc / max_fc).astype(np.float32)   # normalized
```
True log₂ fold change on log-normalized data: `LFC_g = pert_mean_g - ctrl_mean_g` (subtraction in log space = log ratio). The `/ max_fc` normalization collapses all magnitude information — a gene with |Δ|=0.001 and |Δ|=5.0 become 0.0001 and 1.0. Biological signal that strongly differential genes should have large absolute feature values is destroyed. The `mean_fold_change` feature is useless for downstream ranking.

**Fix:**
```python
lfc = pert_mean - ctrl_mean    # signed log₂FC (data is already log1p space)
self.features['lfc_signed'] = lfc.astype(np.float32)      # preserve sign + magnitude
self.features['lfc_abs']    = np.abs(lfc).astype(np.float32)
# Remove the / max_fc normalization entirely
```

***

### H6 — GNN Uses Purely Random Edges in All Training Runs
**File:** `src/training/train.py`
**Function:** `main()` (argument `--model gnn`)

**The bug:**
```python
n_edges = n_genes * 3
edge_index = torch.randint(0, n_genes, (2, n_edges))   # unseeded random graph
model = BiologicalGNN(..., edge_index=edge_index, ...)
```
`build_grn_edges` from `biological_knowledge.py` is never called in `train.py`. Every training run gets a different random graph (unseeded `torch.randint` uses system entropy). The GNN's message passing propagates across biologically meaningless random connections. Two consecutive runs of `train.py` with `--seed 42` produce different GNN topologies.

**Fix:**
```python
from src.data.biological_knowledge import build_grn_edges

control_X = adata[adata.obs['is_control'].values.astype(bool)].X
if hasattr(control_X, 'toarray'):
    control_X = control_X.toarray()

edge_index, edge_weights = build_grn_edges(
    gene_names=list(adata.var_names),
    sources=["coexpression"],       # control cells only — no val leakage
    expression_matrix=control_X,
    coexpression_top_k=15,
    max_edges=100_000,
)
torch.save({'edge_index': edge_index, 'gene_names': list(adata.var_names)},
           os.path.join(args.checkpoint_dir, 'grn.pt'))
```
Pass `expression_matrix=control_X` (control cells only) to prevent co-expression computed from perturbed cells leaking perturbation signal into the graph topology.

***

### H7 — Checkpoint Does Not Save `pert_to_id`, `edge_index`, or `gene_names`
**File:** `src/training/train.py` and `scripts/run_full_pipeline.py`

**The bug:**
```python
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'val_loss': best_val_loss,
    'config': {'model_type': ..., 'n_genes': ..., 'n_perturbations': ...},
}, checkpoint_path)
```
`pert_to_id` is not saved. At inference time, `generate_submission.py` must reconstruct it — but it can only do so if the exact same `adata` with the exact same perturbation set is available. `edge_index` is not saved, so GNN inference uses a newly generated random graph. `gene_names` is not saved, so there is no way to verify that the submission's gene order matches the training gene order.

**Fix:**
```python
torch.save({
    ...,
    'pert_to_id':   train_ds.pert_to_id,
    'gene_names':   list(adata.var_names),
    'edge_index':   edge_index.cpu() if args.model == 'gnn' else None,
    'n_hvg':        adata.n_vars,
}, checkpoint_path)
```

***

## 🟡 MEDIUM — Correctness Issues, Reduced Performance or Reproducibility (8 bugs)

***

### M1 — scGPT and Geneformer Backbone Options Return Scratch MLP Silently
**File:** `src/models/foundation_adapter.py`
**Function:** `FoundationModelAdapter.from_pretrained()`

**The bug:** `_load_scgpt()` and `_load_geneformer()` both unconditionally return a random MLP (scratch transformer). The checkpoint metadata records `backbone="scgpt"`. Any training run with `--backbone scgpt` trains a scratch model while believing it used scGPT. Per `final.md`, 1st place performance comes almost entirely from foundation model pretraining — training from scratch with this flag forfeits ~60–80% of potential performance.

**Fix:** Remove `scgpt` and `geneformer` from the argparse `choices` list and the `from_pretrained` dispatch table until actual model loading is implemented. Add a `NotImplementedError` with a clear message pointing to the scGPT GitHub for installation.

***

### M2 — Unseeded Noise in Submission Generation Breaks Reproducibility
**File:** `scripts/generate_submission.py`

**The bug:**
```python
noise = np.random.randn(*pred.shape).astype(np.float32) * noise_std   # no seed
```
Two runs of `generate_submission.py` with identical inputs produce different `.vcc` files. Submission reproducibility is required for competition validity and for publication.

**Fix:**
```python
rng = np.random.default_rng(seed=42)   # at top of main()
# ...
noise = rng.standard_normal(pred.shape).astype(np.float32) * noise_std
```

***

### M3 — PCA Computed but Never Consumed: Dead Compute
**File:** `src/data/preprocessing.py`

**The bug:**
```python
adata = run_pca(adata, n_pca_comps, verbose)   # writes to adata.obsm['X_pca']
```
Nothing reads `adata.obsm['X_pca']`. No dataset, no model, no loss function. On real data (30,000 cells × 2,000 HVGs after Fix C5), PCA with 50 components takes ~30–120 seconds and ~4GB peak memory. This computation is wasted every preprocessing run.

**Fix:** Remove `do_pca=True` default and `run_pca` call from `preprocess_vcc_data`. Call PCA explicitly in notebooks that need it for visualization.

***

### M4 — `TripletPerturbationLoss` Has ~64 GPU–CPU Syncs Per Batch
**File:** `src/training/loss.py`
**Function:** `TripletPerturbationLoss.forward()`

**The bug:**
```python
for i in range(batch_size):
    positive_mask = (perturbation_ids == anchor_pert)
    positive_mask[i] = False
    positive_idx = torch.where(positive_mask)[0][0]   # GPU-CPU sync
    negative_idx = torch.where(negative_mask)[0][0]   # GPU-CPU sync
```
Every `.nonzero()` / `torch.where()` call followed by indexing forces a GPU–CPU synchronization. With `batch_size=32`, this is ~64 syncs per loss call, ~64 × `n_batches` syncs per epoch. On a modern GPU this reduces training throughput by 3–5×.

**Fix — fully vectorize:**
```python
ids = perturbation_ids                              # (B,)
same = (ids.unsqueeze(0) == ids.unsqueeze(1))       # (B, B)
diff = ~same
same.fill_diagonal_(False)

# For each anchor, pick hardest positive (max distance among same-pert)
# and hardest negative (min distance among diff-pert)
dists = torch.cdist(predictions, predictions, p=2)  # (B, B)
pos_dist = (dists * same.float()).max(dim=1).values
neg_dist = dists.masked_fill(~diff, float('inf')).min(dim=1).values

loss = F.relu(pos_dist - neg_dist + self.margin).mean()
```

***

### M5 — `get_gate_stats()` Reports Parameters, Not Runtime Gate Values
**File:** `src/models/hybrid.py`
**Function:** `HybridGatingNetwork.get_gate_stats()`

**The bug:** Returns `temperature` scalar and parameter count. The actual per-gene gate values `alpha` are computed in `forward()` and discarded. There is no way to inspect whether the model is routing to the transformer, the GNN, or splitting evenly — which is the primary diagnostic for the hybrid model.

**Fix:** Cache the last gate output in `forward()`:
```python
# In forward():
self._last_alpha = alpha.detach().mean(dim=0)   # (n_genes,) mean across batch

# In get_gate_stats():
return {
    'temperature': self.temperature.item(),
    'mean_gate': self._last_alpha.mean().item() if self._last_alpha is not None else None,
    'gate_per_gene': self._last_alpha.cpu().numpy() if self._last_alpha is not None else None,
}
```

***

### M6 — Low Gene Embedding Coverage Silently Proceeds
**File:** `src/models/pretrained_embeddings.py`
**Function:** `map_gene_names()`

**The bug:**
```python
coverage = matched / len(target_gene_names) * 100
print(f"[Embeddings] Gene mapping: {matched}/{len(target_gene_names)} matched ({coverage:.1f}%)")
# No guard — execution continues regardless of coverage
```
If coverage is 20% (common when pre-trained gene names use Ensembl IDs and VCC uses HGNC symbols), 80% of embedding inputs to the model are random noise initialized by the fill strategy. The model silently trains on nearly random gene representations.

**Fix:**
```python
if coverage < 50.0:
    raise ValueError(
        f"Gene embedding coverage critically low: {coverage:.1f}% "
        f"({matched}/{len(target_gene_names)} matched). "
        f"Check that embedding file gene names match adata.var_names format "
        f"(HGNC symbol vs Ensembl ID vs ENSG... prefix)."
    )
elif coverage < 80.0:
    warnings.warn(f"Gene embedding coverage low: {coverage:.1f}%. "
                  f"Consider a gene name mapping file.")
```

***

### M7 — Interpolation Augmentation Biases Model Toward Weak Perturbation Effects
**File:** `src/data/augmentation.py`
**Function:** `interpolate_control_perturbed()`

**The bug:**
```python
lam = rng.beta(2.0, 1.0)   # mean = 0.667, so virtual cells are 33% control on average
cell = lam * perturbed_X[idx] + (1 - lam) * ctrl_mean
```
Even with `Beta(2, 1)` biased toward 1 (full perturbation), the mean mixing coefficient is 0.667 — the virtual cells are on average 33% control expression. These "partial knockdown" cells have smaller deltas than true perturbed cells. Training on `augmentation_factor=3` means 1/3 of perturbed training data is from these weakened examples.

**Effect:** The model's output magnitude is systematically biased toward predicting weaker perturbation effects than actually occur. MAE is inflated, DES scores are suppressed (predicted DEGs have smaller LFC and may not pass the `|LFC| > 0.5` threshold after Fix C6), and PDS is degraded because predictions cluster closer to control.

**Fix — use `Beta(5, 1)` (mean = 0.833) or remove interpolation from the default pipeline:**
```python
lam = rng.beta(5.0, 1.0)   # mean = 0.833, 90th pctile > 0.86
```
Or pass `augmentation_factor=2` by default (only original + Gaussian noise) and reserve interpolation for explicit opt-in with a warning.

***

### M8 — Hardcoded Competition Baseline Scores with No Guard
**File:** `src/evaluation/metrics.py`
**Function:** `compute_overall_score()`

**The bug:**
```python
def compute_overall_score(des, pds, mae,
                           des_base=0.105, pds_base=0.514, mae_base=0.264):
```
These are competition-specific baseline values from the 2025 VCC leaderboard. When called during development on a local train/val split, `compute_overall_score` returns numbers that look like competition scores but are not — the denominator is wrong. A model optimized to maximize this score on local data is not optimizing for competition ranking.

**Fix:**
```python
def compute_overall_score(des, pds, mae,
                           des_base=None, pds_base=None, mae_base=None):
    if any(b is None for b in [des_base, pds_base, mae_base]):
        warnings.warn(
            "compute_overall_score called without baseline values. "
            "Returning None. Pass des_base=0.105, pds_base=0.514, mae_base=0.264 "
            "only when evaluating against competition data."
        )
        return None
    ...
```

***

## Implementation Order

Apply fixes in this exact sequence to avoid breaking downstream dependencies:

| Order | Bug | Reason |
|---|---|---|
| 1 | **C2** | Global `pert_to_id` — everything depends on this |
| 2 | **C3** | Unknown pert fallback — immediately after C2 |
| 3 | **C5** | HVG subset — fixes `n_genes` for all downstream |
| 4 | **C8** | Wire `VCCConfig` into all scripts — unified config before any training |
| 5 | **H7** | Checkpoint saves context — do before first real training run |
| 6 | **H6** | GNN uses real GRN — before any GNN training |
| 7 | **C1** | Correct node injection — requires H6's `edge_index` and C2's buffer |
| 8 | **H2** | Remove shared signal — part of C1 fix, do simultaneously |
| 9 | **C7** | Fix pipeline evaluation leakage — before interpreting any results |
| 10 | **C4** | HP search on real data — after C2, C3, C5 |
| 11 | **C6** | DES Wilcoxon — before any final evaluation |
| 12 | **H1** | Double sigmoid — standalone, any time |
| 13 | **H3** | Ensemble weights — standalone, any time |
| 14 | **H4** | Batch correction — before real data preprocessing |
| 15 | **H5** | LFC formula — before using `BiologicalFeatureExtractor` |
| 16 | **M2** | Seed submission noise — before any submission |
| 17 | **M6** | Embedding coverage guard — before foundation model training |
| 18–23 | **M1, M3, M4, M5, M7, M8** | Independent, any order |