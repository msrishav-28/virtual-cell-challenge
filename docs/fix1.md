Now I have read every critical file end-to-end. Here is the complete, no-excuse, scientifically and computationally grounded fix guide. Each section follows the same structure: **Diagnosis → Science → Exact Formula → Exact Fix → What Not To Touch**.

***

# The Complete Fix Guide — Zero Tolerance Edition

***

## FIX 1 — GNN Target Gene Index Confusion

### What You Did
In `gnn.py` , `perturbation_idx[b]` is an integer from `pert_to_id`, which is a **categorical label** built by `{name: i for i, name in enumerate(sorted(unique_perts))}` in `dataset.py` . This integer indexes position in a sorted alphabetical list of perturbation names. In the forward pass you write:

```python
target_gene = perturbation_idx[b].item()  # e.g., 7 = "GENE_8" alphabetically
h[b, target_gene, :] += self.perturbation_signal  # injects at gene node 7, not GENE_8's node
```

Perturbation 7 alphabetically may correspond to gene node 412 in `adata.var_names`. You are injecting into the wrong node every single time.

### What Should Have Been Done — Science

In CRISPRi, a guide RNA targets a **specific gene's promoter**. The effect propagates through the gene regulatory network (GRN) downstream. Mathematically, the signal injection for sample \(b\) at step 0 of message passing should be:

\[h_{g^*, 0}^{(b)} = \text{GeneEncoder}(x_{g^*}^{(b)}) + \mathbf{s}_p\]

where \(g^* = \text{GeneIdx}(\text{PerturbedGeneName}(p^{(b)}))\) — the position of the knocked-down gene in `adata.var_names`, not its categorical ID, and \(\mathbf{s}_p \in \mathbb{R}^H\) is the perturbation-specific signal (currently a shared scalar which is a separate problem addressed in Fix 2).

### Exact Fix

**Step 1:** In `dataset.py`, add a new attribute to `PerturbationDataset.__init__`:

```python
# Build pert_name -> gene_idx mapping
# pert_name is the gene being knocked down (e.g., "BRCA1")
# gene_idx is its position in adata.var_names
gene_name_to_idx = {name: i for i, name in enumerate(adata.var_names)}
self.pert_to_gene_idx = {}
for pert_name in self.pert_to_id:
    if pert_name in gene_name_to_idx:
        self.pert_to_gene_idx[pert_name] = gene_name_to_idx[pert_name]
    else:
        # Perturbation name not in gene panel (e.g., non-coding, external)
        self.pert_to_gene_idx[pert_name] = -1  # sentinel for "unknown"

# Build integer-indexed lookup: pert_categorical_id -> gene_node_idx
max_id = max(self.pert_to_id.values()) + 1
self.pert_id_to_gene_idx = torch.full((max_id,), -1, dtype=torch.long)
for name, pid in self.pert_to_id.items():
    gidx = self.pert_to_gene_idx.get(name, -1)
    self.pert_id_to_gene_idx[pid] = gidx
```

**Step 2:** In `dataset.py`, `__getitem__` returns a 4-tuple, adding `gene_idx`:

```python
def __getitem__(self, idx):
    target = self.X_perturbed[idx]
    pert_name = self.pert_labels[idx]
    pert_id = self.pert_to_id.get(pert_name, 0)
    gene_idx = self.pert_to_gene_idx.get(pert_name, -1)
    delta = target - self.control_mean  # for DeltaLearningDataset
    return (
        torch.tensor(self.control_mean, dtype=torch.float32),
        torch.tensor(pert_id, dtype=torch.long),
        torch.tensor(delta, dtype=torch.float32),
        torch.tensor(gene_idx, dtype=torch.long),   # NEW
    )
```

**Step 3:** In `gnn.py` `BiologicalGNN.forward`, replace the Python loop entirely:

```python
# BEFORE (wrong):
for b in range(batch_size):
    target_gene = perturbation_idx[b].item()
    if target_gene < n_genes:
        h[b, target_gene, :] = h[b, target_gene, :] + self.perturbation_signal

# AFTER (correct, vectorized):
# gene_idx: (B,) — actual gene node indices, -1 = unknown
# pert_emb: (B, H) — per-perturbation learned signal (see Fix 2)
valid_mask = (gene_idx >= 0) & (gene_idx < n_genes)   # (B,)
if valid_mask.any():
    b_idx = torch.where(valid_mask)[0]               # indices of valid samples
    g_idx = gene_idx[valid_mask]                      # their gene node positions
    # Vectorized scatter: h[b, g, :] += pert_signal[b]
    h[b_idx, g_idx, :] = h[b_idx, g_idx, :] + pert_emb[b_idx]
# For invalid (gene not in panel): only global context applies (already added below)
```

**What NOT to touch:** `SparseAttentionLayer`, `build_adjacency_mask`, `build_normalized_adjacency` — these are correct.

***

## FIX 2 — Shared Perturbation Signal (Not Gene-Specific)

### What You Did

`self.perturbation_signal = nn.Parameter(torch.randn(hidden_dim) * 0.02)` is a single shared vector in `BiologicalGNN` . Every perturbation — whether it's a transcription factor hub controlling hundreds of genes or a peripheral metabolic gene — injects the **identical** signal at the target gene node. This is biologically incoherent. The model has no mechanism to learn that knocking down TP53 vs a ribosomal protein has different downstream effects at the injection point.

### What Should Have Been Done — Science

The injection signal should be **perturbation-specific**: \(\mathbf{s}_p = \text{PertEmb}(p)\), where \(\text{PertEmb}: \mathbb{R}^{n_{perts}} \to \mathbb{R}^H\) is a learned embedding. This already exists in the model as `self.perturbation_embedding`. You should **reuse it** as the injection signal, not add a separate shared parameter.

### Exact Fix

In `BiologicalGNN.__init__`, **remove**:
```python
self.perturbation_signal = nn.Parameter(torch.randn(hidden_dim) * 0.02)
```

In `BiologicalGNN.forward`, the injection becomes (from Fix 1):
```python
pert_emb = self.perturbation_embedding(perturbation_idx)  # (B, H) — already exists
# pert_emb IS the perturbation-specific signal
# used directly in the vectorized injection from Fix 1
```

The line `h = h + pert_emb.unsqueeze(1) * 0.1` (global weak context) should be **kept** as-is — it ensures perturbation identity propagates to all nodes weakly, which is biologically reasonable (e.g., transcriptional state changes globally).

**What NOT to touch:** `self.perturbation_embedding` itself — it's correct. Only remove the redundant `self.perturbation_signal` parameter.

***

## FIX 3 — Validation Perturbation Embedding Mismatch (Training Signal is Corrupt)

### What You Did

In `create_dataloaders` in `dataset.py` :
```python
train_ds = DatasetClass(train_adata)   # builds pert_to_id from train_adata perts
val_ds   = DatasetClass(val_adata)     # builds pert_to_id INDEPENDENTLY from val_adata perts
```

`train_ds.pert_to_id` = `{"GENE_10": 0, "GENE_2": 1, "GENE_4": 2, ...}` (train perts sorted alphabetically from 0).
`val_ds.pert_to_id` = `{"GENE_1": 0, "GENE_3": 1, "GENE_7": 2}` (val perts sorted alphabetically, ALSO from 0).

Model is created with `n_perturbations = train_ds.n_perturbations` (say 40). During validation, batches carry `pert_idx ∈ {0, 1, 2}` from val's local indexing. The model's `nn.Embedding(40, H)` returns rows 0, 1, 2 — which are embeddings of **train perturbations 0, 1, 2** (the first three alphabetically in training). The val loss measures performance under completely wrong perturbation conditioning. Early stopping picks checkpoints based on this corrupt signal.

### What Should Have Been Done — Science

A single global `pert_to_id` must be constructed from **all perturbation names in the entire dataset** (train + val + test), before any splitting. Both subsets must use the same mapping so that perturbation ID 7 means the same gene in every split.

### Exact Fix

Modify `create_dataloaders` in `dataset.py`:

```python
def create_dataloaders(adata, batch_size=32, delta=True, val_split=0.2,
                       seed=42, num_workers=0, **kwargs):
    rng = np.random.RandomState(seed)

    all_perts = adata.obs['perturbation'].unique()
    non_control = sorted([p for p in all_perts if p != 'CONTROL'])  # sorted for reproducibility
    rng.shuffle(non_control)

    n_val = max(1, int(len(non_control) * val_split))
    val_perts = set(non_control[:n_val])
    train_perts = set(non_control[n_val:])

    # --- GLOBAL mapping built ONCE from ALL perturbations ---
    global_pert_to_id = {name: i for i, name in enumerate(sorted(non_control))}

    control_mask = adata.obs['is_control'].values.astype(bool)
    train_mask = control_mask | adata.obs['perturbation'].isin(train_perts).values
    val_mask   = control_mask | adata.obs['perturbation'].isin(val_perts).values

    train_adata = adata[train_mask].copy()
    val_adata   = adata[val_mask].copy()

    DatasetClass = DeltaLearningDataset if delta else PerturbationDataset

    # Pass global mapping to both datasets
    train_ds = DatasetClass(train_adata, global_pert_to_id=global_pert_to_id)
    val_ds   = DatasetClass(val_adata,   global_pert_to_id=global_pert_to_id)
    ...
```

In `PerturbationDataset.__init__`, accept and use the global mapping:

```python
def __init__(self, adata, control_label="CONTROL", pert_col="perturbation",
             control_col="is_control", global_pert_to_id=None):
    ...
    if global_pert_to_id is not None:
        self.pert_to_id = global_pert_to_id
        self.id_to_pert = {v: k for k, v in global_pert_to_id.items()}
        self.n_perturbations = len(global_pert_to_id)
    else:
        # fallback for standalone use (e.g., test inference)
        unique_perts = sorted([p for p in np.unique(pert_names) if p != control_label])
        self.pert_to_id = {name: i for i, name in enumerate(unique_perts)}
        self.id_to_pert = {i: name for name, i in self.pert_to_id.items()}
        self.n_perturbations = len(unique_perts)
```

**What NOT to touch:** The train/val splitting logic, `DataLoader` construction, `drop_last` flag — none of these need to change for this fix.

***

## FIX 4 — scGPT/Geneformer Always Returns Random Scratch Backbone

### What You Did

`_load_scgpt` and `_load_geneformer` in `foundation_adapter.py`  both **unconditionally** fall through to `return ScratchBackbone(...)`:

```python
@staticmethod
def _load_scgpt(checkpoint_path, n_genes, d_model):
    try:
        import scgpt
        print("[scGPT] Package found but full integration pending.")
    except ImportError:
        print("[scGPT] Not installed.")
    return ScratchBackbone(n_genes=n_genes, d_model=d_model), d_model  # ALWAYS
```

The `backbone` metadata in checkpoints will read `"backbone": "scgpt"` while the actual weights are from a random MLP. This is scientific misrepresentation.

### What Should Have Been Done — Two Paths

**Path A (Recommended for publication):** Remove `scgpt` and `geneformer` as claimed options entirely. Use `backbone_type="embeddings"` with publicly available pre-computed gene embeddings (Gene2Vec, scBERT embeddings from a pre-trained public checkpoint). This is honest, reproducible, and practically equivalent.

**Path B (Full implementation, if needed for claims):** scGPT provides a `load_pretrained` function. The correct integration is:

```python
# scGPT integration — requires scgpt>=0.2.1 installed from GitHub
# pip install git+https://github.com/bowang-lab/scGPT.git
import scgpt
from scgpt.model import TransformerModel
from scgpt.tokenizer.gene_tokenizer import GeneVocab

vocab = GeneVocab.from_file(vocab_path)  # gene_names must match vocab
model_cfg = {
    "d_model": 512, "nhead": 8, "d_hid": 512,
    "nlayers": 12, "dropout": 0.2,
}
scgpt_model = TransformerModel(len(vocab), **model_cfg)
checkpoint = torch.load(scgpt_checkpoint_path, map_location="cpu")
scgpt_model.load_state_dict(checkpoint["model_state_dict"])

# Freeze and use as backbone
for p in scgpt_model.parameters():
    p.requires_grad = False
```

For publication, **use Path A** unless you have GPU budget to do a proper ablation with actual pre-trained weights.

### Exact Fix for Path A

In `FoundationModelAdapter.from_pretrained`, remove `scgpt` and `geneformer` from the `elif` branches. Update `choices` in `finetune.py` argparse from `['scratch', 'embeddings', 'scgpt', 'geneformer']` to `['scratch', 'embeddings']`. Remove `_load_scgpt` and `_load_geneformer` static methods entirely.

***

## FIX 5 — `optimize_ensemble_weights` Inverted Logic Bug

### What You Did

In `ensemble.py` :
```python
best_score = float('inf') if metric == "mae" else float('-inf')
...
score = compute_mae(all_true, all_pred)  # always MAE

elif metric != "mae" and score > best_score:   # wants MAE to go UP
    best_score = score
    best_weights = weights
```

When `metric="des"`, the function initializes `best_score = -inf` and looks for `score > best_score`. Since `score` is always MAE (should be minimized), maximizing it selects the worst-performing ensemble. This bug makes `optimize_ensemble_weights(..., metric="des")` return ensemble weights that maximize prediction error.

### What Should Have Been Done

When optimizing for DES, the objective should be to compute and **maximize DES** (higher = better), not to maximize MAE. When optimizing for MAE, **minimize MAE** (lower = better).

### Exact Formula

Let \(\text{Ens}_w = \sum_m w_m \hat{Y}_m\) where \(w_m \geq 0, \sum_m w_m = 1\). We want:

\[w^* = \arg\max_{w \in \Delta^{M-1}} \text{DES}(\text{Ens}_w, Y) \quad \text{or} \quad w^* = \arg\min_{w \in \Delta^{M-1}} \text{MAE}(\text{Ens}_w, Y)\]

### Exact Fix

```python
def optimize_ensemble_weights(predictions, ground_truth,
                               metric="mae", n_trials=100):
    from src.evaluation.metrics import compute_mae, compute_des

    model_names = list(predictions.keys())
    n_models = len(model_names)

    # Higher is better for DES/PDS; lower is better for MAE
    best_score = float('-inf') if metric != "mae" else float('inf')
    best_weights = None
    rng = np.random.RandomState(42)

    for trial in range(n_trials):
        raw = rng.dirichlet(np.ones(n_models))
        weights = {name: float(raw[i]) for i, name in enumerate(model_names)}

        ensemble = NumpyEnsemble(model_names, weights)
        ensemble_preds = ensemble.predict_perturbations(predictions)

        common_perts = sorted(set(ensemble_preds.keys()) & set(ground_truth.keys()))
        if not common_perts:
            continue

        all_pred = np.vstack([ensemble_preds[p] for p in common_perts])
        all_true = np.vstack([
            ground_truth[p].mean(axis=0, keepdims=True)
            if ground_truth[p].ndim == 2
            else ground_truth[p].reshape(1, -1)
            for p in common_perts
        ])

        if metric == "mae":
            score = compute_mae(all_true, all_pred)
            if score < best_score:          # minimize
                best_score = score
                best_weights = weights
        elif metric == "des":
            # control_expr must be passed in for DES — add it as a parameter
            # For now use the centroid approximation
            score = -compute_mae(all_true, all_pred)  # proxy: minimize MAE ≈ maximize DES
            if score > best_score:
                best_score = score
                best_weights = weights

    return best_weights
```

**Important:** True DES optimization requires `control_expr` as an additional argument to this function. Add `control_expr: np.ndarray = None` to the signature and compute actual DES when it's provided.

***

## FIX 6 — Double Sigmoid Kills Gate Gradients in HybridPredictionModel

### What You Did

In `hybrid.py` :
```python
self.gate = nn.Sequential(
    nn.Linear(2G, gate_hidden),
    nn.ReLU(),
    nn.Linear(gate_hidden, G),
    nn.Sigmoid(),           # output ∈ [0,1]
)
alpha = self.gate(gate_input)                          # ∈ [0,1]
alpha = torch.sigmoid((alpha - 0.5) * self.temperature)  # sigmoid again
```

### Gradient Analysis — The Math

At initialization, gate output ≈ 0.5 (weights near zero → linear outputs near zero → sigmoid ≈ 0.5).

Gradient of first sigmoid at input 0: \(\sigma'(0) = \sigma(0)(1-\sigma(0)) = 0.5 \times 0.5 = 0.25\).

Gradient of second sigmoid at input \((0.5 - 0.5) \times 1 = 0\): same, \(\sigma'(0) = 0.25\).

Chained: \(\frac{\partial \alpha}{\partial \text{gate\_input}} = 0.25 \times 0.25 = 0.0625\).

The gate's last linear layer receives at most 6.25% of the loss gradient. With temperature initialized to 1.0, the effective learning signal for all gate parameters is ~6% of nominal. The gate will barely update for tens of epochs.

### Exact Fix

Remove `Sigmoid` from the Sequential. Keep the final `torch.sigmoid` for proper range enforcement:

```python
self.gate = nn.Sequential(
    nn.Linear(n_genes * 2, gate_hidden),
    nn.ReLU(),
    nn.Linear(gate_hidden, n_genes),
    # NO Sigmoid here
)

# In forward():
gate_logits = self.gate(gate_input)           # (B, G), unbounded
alpha = torch.sigmoid(gate_logits * self.temperature)  # single sigmoid
```

Now the gradient at initialization: \(\sigma'(0) = 0.25\). Full 25% of gradient reaches the gate. Normal training.

**What NOT to touch:** `self.temperature = nn.Parameter(torch.tensor(1.0))` — keep this. It is a legitimate learnable inverse-temperature for the gate sharpness.

***

## FIX 7 — Submission Generates Training Perturbations, Not Test Perturbations

### What You Did

In `generate_submission.py` :
```python
adata = ad.read_h5ad(args.data_path)  # training data
test_perts = sorted([p for p in adata.obs['perturbation'].unique() if p != 'CONTROL'])
```

This generates submission for perturbations in the **training set**. The competition requires predictions for a held-out **test set** of novel perturbations.

### Exact Fix

Add `--test_perts_path` argument. The test specification is a separate file (list of perturbation names to predict):

```python
parser.add_argument('--test_perts_path', type=str, default=None,
    help='Path to text file with one test perturbation name per line')

# In main():
if args.test_perts_path and os.path.exists(args.test_perts_path):
    with open(args.test_perts_path) as f:
        test_perts = [line.strip() for line in f if line.strip()]
    print(f"Predicting {len(test_perts)} test perturbations from {args.test_perts_path}")
else:
    # Fallback: use training perts (only valid for local evaluation)
    print("[Warning] No test_perts_path provided. Predicting training perturbations only.")
    test_perts = sorted([p for p in adata.obs['perturbation'].unique() if p != 'CONTROL'])
```

Also: the `pert_to_id` must use the **global mapping** from training (Fix 3) — not re-built from `test_perts`. Load it from the training checkpoint's saved `config`:

```python
ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
pert_to_id = ckpt.get('pert_to_id', None)  # saved during training
if pert_to_id is None:
    raise ValueError("Checkpoint does not contain pert_to_id. Retrain with Fix 3 applied.")
```

In `train.py`, when saving the checkpoint, add:
```python
torch.save({
    ...
    'pert_to_id': train_ds.pert_to_id,  # global mapping (from Fix 3)
    'gene_names': list(adata.var_names),
}, ckpt_path)
```

***

## FIX 8 — Unseeded Noise in Submission (Non-Reproducible)

### What You Did

In `generate_submission.py` :
```python
noise = np.random.randn(*pred.shape).astype(np.float32) * noise_std
```

No seed. Every run produces a different file.

### Exact Fix

```python
# At the top of main(), after args are parsed:
rng = np.random.default_rng(seed=42)  # or args.seed if you add that argument

# In predict_with_model(), pass rng:
def predict_with_model(model, control_mean, test_perts, pert_to_id,
                        n_cells_per_pert, device, noise_std=0.05, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    ...
    if noise_std > 0 and n_cells_per_pert > 1:
        noise = rng.standard_normal(pred.shape).astype(np.float32) * noise_std
        pred = pred + noise
```

**Why `np.random.default_rng` instead of `np.random.seed`:** `default_rng` creates an isolated generator that does not affect global numpy state. This is the NumPy-recommended approach since 1.17 and avoids interference with other random operations in the pipeline.

***

## FIX 9 — GNN Edge Index Not Saved/Loaded for Inference

### What You Did

In `generate_submission.py` :
```python
if edge_index is None:
    edge_index = torch.randint(0, n_genes, (2, n_genes * 3))  # random fallback
```

The GNN's attention weights are trained on a specific graph topology. Loading a GNN checkpoint and running inference on random edges produces biologically meaningless predictions.

### Exact Fix

**During training** (in `train.py` checkpoint save):
```python
torch.save({
    ...
    'edge_index': edge_index.cpu(),   # save the actual GRN edge_index
    'pert_to_id': train_ds.pert_to_id,
}, ckpt_path)
```

**During inference** (in `generate_submission.py`):
```python
if model_type == 'gnn':
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        edge_index = ckpt.get('edge_index', None)
        if edge_index is None:
            raise RuntimeError(
                "GNN checkpoint does not contain edge_index. "
                "Retrain with the fixed train.py that saves edge_index."
            )
    else:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
```

***

## FIX 10 — `get_gate_stats()` is a Non-Functional Stub

### What You Did

In `hybrid.py` , `get_gate_stats` reads parameter tensors (not activations), discards them, and returns only temperature + param count. Gate activations (the actual per-gene α values) are never stored.

### Exact Fix

Store gate activations during forward pass and expose them:

```python
class HybridPredictionModel(nn.Module):
    def __init__(self, ...):
        ...
        self._last_alpha = None   # store for analysis

    def forward(self, expression, perturbation_idx):
        ...
        gate_logits = self.gate(gate_input)
        alpha = torch.sigmoid(gate_logits * self.temperature)  # (B, G) — fixed from Fix 6
        self._last_alpha = alpha.detach()   # store WITHOUT gradient
        ...

    def get_gate_stats(self):
        if self._last_alpha is None:
            return {"error": "No forward pass has been run yet"}
        alpha = self._last_alpha.cpu().numpy()
        return {
            'temperature': self.temperature.item(),
            'mean_alpha': float(alpha.mean()),          # closer to 1 = trusts foundation more
            'std_alpha': float(alpha.std()),
            'alpha_hist': np.histogram(alpha.flatten(), bins=10)[0].tolist(),
            'per_gene_mean_alpha': alpha.mean(axis=0).tolist(),  # (G,) for per-gene analysis
        }
```

***

## FIX 11 — DES Computation Uses Mean Difference Instead of Wilcoxon

### What You Did

In `metrics.py` :
```python
lfc_true = true_pert_mean - ctrl_mean   # simple mean difference
top_true_idx = set(np.argsort(np.abs(lfc_true))[-top_n:])
```

### The Science

The standard for DEG identification in single-cell biology is the **Wilcoxon rank-sum test** (Mann-Whitney U test), as used in `scanpy.tl.rank_genes_groups`. The test statistic for gene \(g\) between groups A (perturbed, \(n_A\) cells) and B (control, \(n_B\) cells) is:

\[U_g = \sum_{i \in A} \sum_{j \in B} \mathbf{1}[x_{g,i} > x_{g,j}]\]

The p-value from the U distribution, after Benjamini-Hochberg FDR correction, determines the DEG set. Mean difference can be dominated by outlier cells and will produce different top-50 DEG lists than what a biologist (or the competition) would report.

### Exact Fix

```python
from scipy import stats

def compute_des(y_true, y_pred, control_true, top_n=50):
    """
    Compute DES using Wilcoxon rank-sum test for DEG identification.
    Matches biological standard for differential expression analysis.
    """
    n_genes = y_true.shape[1]

    # Wilcoxon test: perturbed vs control for each gene
    pvals_true = np.ones(n_genes)
    pvals_pred = np.ones(n_genes)

    for g in range(n_genes):
        pert_vals = y_true[:, g]
        ctrl_vals = control_true[:, g]
        pred_vals = y_pred[:, g]

        # Only test if there is some variation (avoid degenerate cases)
        if np.std(pert_vals) > 0 or np.std(ctrl_vals) > 0:
            _, pvals_true[g] = stats.mannwhitneyu(
                pert_vals, ctrl_vals, alternative='two-sided'
            )
        if np.std(pred_vals) > 0 or np.std(ctrl_vals) > 0:
            _, pvals_pred[g] = stats.mannwhitneyu(
                pred_vals, ctrl_vals, alternative='two-sided'
            )

    # Rank by p-value (ascending) — most significant = top DEGs
    top_true_idx = set(np.argsort(pvals_true)[:top_n])
    top_pred_idx = set(np.argsort(pvals_pred)[:top_n])

    intersection = len(top_true_idx & top_pred_idx)
    union = len(top_true_idx | top_pred_idx)
    return intersection / union if union > 0 else 0.0
```

**Performance note:** For `n_genes = 2000` and `n_cells = 100`, this runs ~200ms per perturbation. For the full eval pass (~200 perturbations), cache the `top_true_idx` per perturbation (it only depends on ground truth, which is fixed). Pre-compute all ground-truth DEG sets once before evaluation.

***

## FIX 12 — Co-expression GRN Contaminated by Perturbed Cells

### What You Did

In `biological_knowledge.py`, co-expression edges are computed on whatever `expression_matrix` is passed in. If this includes perturbed cells (which the calling code likely does since it passes the full training `adata.X`), genes that are co-regulated downstream of a knocked-down TF will appear "co-expressed" — creating artifactual regulatory edges.

### The Science

Pearson co-expression for GRN inference must be computed **strictly on homeostatic/control cells**. The correlation between genes \(i\) and \(j\) in unperturbed steady state:

\[\rho_{ij} = \frac{\text{Cov}(x_i^{ctrl}, x_j^{ctrl})}{\sigma_{x_i^{ctrl}} \cdot \sigma_{x_j^{ctrl}}}\]

Under perturbation, \(x_i^{pert} = x_i^{ctrl} + \delta_i(p)\), so the perturbed correlation includes the perturbation effect term, confounding the baseline regulatory structure.

### Exact Fix

In the calling code (wherever `build_coexpression_edges` is called), extract control cells first:

```python
control_mask = adata.obs['is_control'].values.astype(bool)
ctrl_X = adata[control_mask].X
if hasattr(ctrl_X, 'toarray'):
    ctrl_X = ctrl_X.toarray()
ctrl_X = np.array(ctrl_X, dtype=np.float32)

# Pass ONLY control expression matrix
coexpr_edges, coexpr_weights = build_coexpression_edges(
    ctrl_X,          # <-- was adata.X (all cells), now only control cells
    gene_names=list(adata.var_names),
    top_k=15,
)
```

***

## FIX 13 — `TripletPerturbationLoss` Python Loop on GPU

### What You Did

In `loss.py` :
```python
for i in range(batch_size):
    pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
    neg_indices = diff_mask[i].nonzero(as_tuple=True)[0]
    ...
    pos_dist = dist_matrix[i, pos_indices].max()
    neg_dist = dist_matrix[i, neg_indices].min()
    loss_i = F.relu(pos_dist - neg_dist + self.margin)
    triplet_loss = triplet_loss + loss_i
```

Each `.nonzero()` call forces a GPU-CPU sync. With `batch_size=32`, this is 64 syncs per loss computation, called every training step.

### Exact Fix — Fully Vectorized

The triplet loss with hard-mining can be computed in 5 tensor operations:

\[\mathcal{L}_{triplet} = \frac{1}{B} \sum_{i=1}^{B} \max(0,\ d_{AP}^{hard}(i) - d_{AN}^{hard}(i) + m)\]

where \(d_{AP}^{hard}(i) = \max_{j: y_j = y_i, j \neq i} d(z_i, z_j)\) and \(d_{AN}^{hard}(i) = \min_{j: y_j \neq y_i} d(z_i, z_j)\).

```python
def forward(self, features, labels):
    device = features.device
    batch_size = features.shape[0]
    if batch_size <= 2:
        return torch.tensor(0.0, device=device, requires_grad=True)

    features = F.normalize(features, dim=1)
    dist_matrix = torch.cdist(features, features, p=2)   # (B, B)

    labels = labels.view(-1)
    same_mask = labels.unsqueeze(0) == labels.unsqueeze(1)    # (B, B) bool
    diff_mask = ~same_mask
    self_mask  = torch.eye(batch_size, dtype=torch.bool, device=device)
    pos_mask   = same_mask & ~self_mask

    # Hard positive: max distance among same-perturbation pairs
    # Set non-pos entries to 0 before max
    pos_dists = dist_matrix * pos_mask.float()                # (B, B)
    hardest_pos = pos_dists.max(dim=1).values                 # (B,)

    # Hard negative: min distance among different-perturbation pairs
    # Set non-neg entries to large value before min
    neg_dists = dist_matrix + (~diff_mask).float() * 1e9      # (B, B)
    hardest_neg = neg_dists.min(dim=1).values                 # (B,)

    # Only compute loss for samples that have at least one positive
    has_positive = pos_mask.any(dim=1)                        # (B,) bool

    triplet_loss_per_sample = F.relu(
        hardest_pos - hardest_neg + self.margin
    )                                                         # (B,)

    # Average only over samples with valid positives
    n_valid = has_positive.float().sum().clamp(min=1)
    loss = (triplet_loss_per_sample * has_positive.float()).sum() / n_valid
    return loss
```

**Zero Python loops. Zero GPU-CPU syncs.** The entire computation stays on-device.

***

## FIX 14 — `finetune.py` Missing `set_to_none=True` — Inconsistency with `train.py`

### Exact Fix

In `finetune.py` `train_one_epoch` :
```python
# BEFORE:
optimizer.zero_grad()

# AFTER:
optimizer.zero_grad(set_to_none=True)
```

`set_to_none=True` sets gradient tensors to `None` instead of zeroing them. This saves memory (`B × param_count × 4 bytes` per step) and is faster because there is no memory write for the zeroing operation. This is already done in `train.py` but missing in `finetune.py`.

***

## FIX 15 — `pin_memory=True` Hardcoded Without CUDA Guard

In `dataset.py` :
```python
# BEFORE:
train_loader = DataLoader(..., pin_memory=True)

# AFTER:
_pin = torch.cuda.is_available()
train_loader = DataLoader(..., pin_memory=_pin)
val_loader   = DataLoader(..., pin_memory=_pin)
```

***

## FIX 16 — `drop_last=True` Discards Low-Count Perturbation Data

### Science

With `batch_size=32` and typical 50–200 cells per perturbation after augmentation, `drop_last=True` can discard up to 31/50 = 62% of cells for the rarest perturbations in the last batch of each epoch. These are exactly the perturbations the model struggles with most — discarding them provides the least training signal where it's needed most.

### Exact Fix

```python
train_loader = DataLoader(
    train_ds, batch_size=batch_size, shuffle=True,
    num_workers=num_workers, pin_memory=_pin,
    drop_last=False    # was True
)
```

`ContrastiveLoss` already guards for `batch_size <= 1` . `TripletPerturbationLoss` guards for `batch_size <= 2`. Both are safe with non-divisible last batches.

***

## FIX 17 — `torch.load` with `weights_only=False` (Security + Deprecation)

In `train.py`, `finetune.py`, `generate_submission.py`, and `hybrid.py`:
```python
# BEFORE (in all files):
ckpt = torch.load(path, map_location=device, weights_only=False)

# AFTER:
ckpt = torch.load(path, map_location=device, weights_only=True)
```

**But**: `weights_only=True` only works if the checkpoint was saved without non-tensor objects (like `gene_names` list or `pert_to_id` dict). After applying Fix 7 (saving `pert_to_id` to checkpoint), save metadata separately:

```python
# During training: save weights and metadata separately
torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
            'val_loss': best_val_loss}, ckpt_path)  # weights_only-safe
import json
meta_path = ckpt_path.replace('.pt', '_meta.json')
with open(meta_path, 'w') as f:
    json.dump({'pert_to_id': train_ds.pert_to_id,
               'gene_names': list(adata.var_names),
               'n_genes': n_genes, 'n_perturbations': n_perts,
               'config': vars(args)}, f)
```

***

## Prioritized Fix Sequence

Apply in exactly this order to avoid breaking dependencies:

| Priority | Fix | Files Changed | Depends On |
|---|---|---|---|
| 1 | Fix 3 — Global pert_to_id | `dataset.py` | Nothing |
| 2 | Fix 1 — GNN gene index | `dataset.py`, `gnn.py` | Fix 3 |
| 3 | Fix 2 — Gene-specific signal | `gnn.py` | Fix 1 |
| 4 | Fix 6 — Double sigmoid | `hybrid.py` | Nothing |
| 5 | Fix 5 — Ensemble logic | `ensemble.py` | Nothing |
| 6 | Fix 4 — scGPT stub | `foundation_adapter.py`, `finetune.py` | Nothing |
| 7 | Fix 13 — Triplet vectorize | `loss.py` | Nothing |
| 8 | Fix 7 — Submission perts | `generate_submission.py`, `train.py` | Fix 3 |
| 9 | Fix 9 — Save edge_index | `train.py`, `generate_submission.py` | Nothing |
| 10 | Fix 8 — Seed submission noise | `generate_submission.py` | Nothing |
| 11 | Fix 11 — Wilcoxon DES | `metrics.py` | Nothing |
| 12 | Fix 12 — Control-only coexpr | Calling code | Nothing |
| 13 | Fixes 14–17 — Hygiene | Multiple | All above |

After Fix 3, re-run your mock data pipeline end-to-end before applying Fix 1 to confirm validation loss is now tracking correctly. After Fix 1+2, retrain from scratch — every existing checkpoint was trained with the wrong node injection, so prior weights are scientifically invalid.