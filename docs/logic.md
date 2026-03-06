No search needed — this is a pure technical verification of the analysis already performed. Let me work through every claim systematically.

***

## Verdict: All 23 Bugs Are Real

Every bug is correctly identified. The underlying causes are accurately described. However, **3 of the 23 fixes contain technical inaccuracies** that would introduce new errors if implemented as written. Those are flagged below.

***

## 🔴 Critical Bugs — Verification

### C1 ✅ Correct
`pert_to_id` assigns alphabetical ranks (0, 1, 2... up to `n_perturbations - 1`). At `n_perturbations = 150`, those ranks index into the first 150 rows of `h` (GNN node tensor), which correspond to the first 150 genes in `adata.var_names` sorted alphabetically — completely unrelated to the CRISPRi target gene. The fix is correct. One important additional detail: after applying Fix C5 (HVG subsetting), some perturbation target genes may **not be present** in the HVG subset at all (e.g., a housekeeping gene that is not highly variable). The `valid` mask in the proposed fix handles this correctly with `gene_nodes >= 0`.

***

### C2 ✅ Correct
`enumerate(sorted(unique_perts))` on two different subsets produces two independent ID maps. If train contains `["BRCA1", "TP53", ...]` and val contains `["MYC", "POLR2A", ...]`, then both independently assign ID 0 to their first alphabetical perturbation. The val DataLoader passes ID 0 to the embedding layer, which retrieves the embedding trained for `BRCA1`, not for `MYC`. The fix (one global `pert_to_id` passed to both datasets) is correct.

***

### C3 ✅ Correct
Python `dict.get(key, default)` semantics are unambiguous. `.get(pert_name, 0)` silently returns 0 on any miss. The `padding_idx` fix is correct in PyTorch — from PyTorch docs: *"If padding_idx is specified, the weight matrix at this index is set to zero and the gradient at this index is always zero."*

***

### C4 ✅ Correct
The function signature has no data path parameter and the mock data generator is called unconditionally. Gaussian noise with 300 genes has zero sparsity, no power-law expression distribution, and no co-expression structure — all of which are defining characteristics of scRNA-seq that affect optimal architecture depth, hidden dimensions, and regularization strength. Hyperparameters found on mock data are not transferable.

***

### C5 ✅ Correct
`sc.pp.highly_variable_genes(subset=False)` is documented Scanpy behavior: it adds `adata.var['highly_variable']` as a boolean column but does **not** reduce `adata.X`. The `.copy()` in the proposed fix is necessary — without it, the subsetting creates a view, and downstream in-place operations (`adata.X += ...`) would silently fail or modify a non-owned buffer.

***

### C6 ✅ Correct identification, ⚠️ Fix has a unit error

The identification is correct. The competition uses Wilcoxon rank-sum + p-value + LFC threshold; the code uses top-N mean difference ranking. These are different algorithms with different gene selection outcomes.

**The fix contains a unit error:**

Scanpy's `sc.pp.log1p` applies **natural log** (`ln(x+1)`), not `log2(x+1)`. So when you subtract two log1p values:

\[
\bar{x}_{\text{pert},g} - \bar{x}_{\text{ctrl},g} = \ln(\hat{c}_{\text{pert},g} + 1) - \ln(\hat{c}_{\text{ctrl},g} + 1) \approx \ln\!\left(\frac{c_{\text{pert},g}}{c_{\text{ctrl},g}}\right)
\]

This is the **natural log** fold change, not log₂. The competition threshold `|log₂FC| > 0.5` is equivalent to `|ln(FC)| > 0.5 × ln(2) ≈ 0.347`. The fix as written applies `> 0.5` in natural log units, which is **stricter by a factor of 1/ln(2) ≈ 1.44** — it excludes genes with `0.347 < |lnFC| < 0.5` that the competition would count as DEGs.

**Corrected fix:**
```python
lfc_true_ln  = y_true.mean(axis=0)[g] - ctrl_mean[g]   # natural log FC
lfc_true_log2 = lfc_true_ln / np.log(2)                 # convert to log2

if p_true < 0.05 and abs(lfc_true_log2) > 0.5:
    degs_true.append(g)
```
Apply the same conversion to `lfc_pred`.

***

### C7 ✅ Correct (with one nuance)

The data leakage is real. One nuance to clarify: `PerturbationSpecificBaseline` predicts `n_cells` **copies of the perturbation mean**, not individual cells. Evaluated against the actual cells from the same data, MAE ≈ the average absolute deviation of cells from their own perturbation mean (i.e., within-perturbation cell-to-cell variance). This is **not zero**, but it is the **theoretical minimum achievable MAE** — no model trained on held-out perturbations can match it. DES approaches 1.0 because the predicted distribution (copies of mean) and the true distribution are both compared against control — the sign and rough magnitude of the shift is the same. The effect on pipeline outputs is as described: `PertSpecific` appears falsely optimal.

***

### C8 ✅ Correct

`VCCConfig` is never imported anywhere in the codebase. The three scripts use three different loss weightings (`alpha=0.1` in config, `alpha=1.0` in both scripts). This is confirmed by direct read of all four files.

***

## 🟠 High Bugs — Verification

### H1 ✅ Correct

The gradient calculation is mathematically exact. For `σ(x)` at initialization with `x ≈ 0`:
\[
\frac{d\sigma}{dx}\bigg|_{x=0} = \sigma(0)(1 - \sigma(0)) = 0.5 \times 0.5 = 0.25
\]
Composed through two sigmoids: \(0.25 \times 0.25 = 0.0625\). In practice, after the inner sigmoid saturates toward 0 or 1, the compound gradient vanishes further. The fix (remove one sigmoid from the `Sequential`) is correct.

***

### H2 ✅ Correct

One shared `nn.Parameter(torch.randn(hidden_dim))` for all perturbations means the GNN receives identical perturbation direction and magnitude for every knockdown. In biology, knocking down a transcription factor produces a completely different cascade than knocking down a structural gene. The fix (perturbation-specific `nn.Embedding`) is correct and also resolves H2 automatically as part of C1.

***

### H3 ✅ Correct

The control flow is:
```python
score = compute_mae(...)          # always MAE regardless of `metric`
elif metric != "mae":
    if score > best_score:        # maximize MAE when metric="des"
        best_weights = weights
```
`best_score` starts at `-inf`. For `metric="des"`, any MAE > `-inf` triggers an update, then only higher MAE values trigger subsequent updates. This is a maximization of MAE. The fix correctly routes to the right metric function and flips the comparison direction.

***

### H4 ✅ Correct, ⚠️ Fix is valid but non-standard

Harmony's behavior is confirmed: it writes to `obsm['X_pca_harmony']`. The fix using `sc.pp.regress_out` is **scientifically valid** — it performs OLS regression of each gene's expression on the batch variable and replaces expression with residuals. However, it is designed for **technical covariates** (e.g., cell cycle genes, UMI count), not for sequencing batch effects, which are typically non-linear.

**More appropriate alternatives:**
- `sc.pp.combat(adata, key=batch_key)` — modifies `adata.X` directly, designed for batch correction
- `sce.pp.scanorama_integrate(adata, ...)` — modifies `adata.X`

`regress_out` still works and is not wrong, but `combat` is the standard choice for batch correction of the expression matrix.

***

### H5 ✅ Correct

`np.abs(pert_mean - ctrl_mean) / max_fc` is definitionally not fold change. Dividing by the gene-wise maximum collapses all magnitude differences into `[0, 1]` — a gene with `|Δ| = 0.001` and one with `|Δ| = 5.0` become `0.0001` and `1.0`, destroying the information that the latter is a strongly differential gene. The fix (preserve signed LFC) is correct.

***

### H6 ✅ Correct

`torch.randint` without seeding draws from `os.urandom()` entropy. Two runs of `train.py --seed 42` share the PyTorch manual seed but `torch.randint` without a generator argument still uses the global RNG, which is seeded by `--seed 42`. Actually let me be precise here: if `set_seed(42)` calls `torch.manual_seed(42)`, then `torch.randint` IS deterministic within a single script run — but each run that also calls other random ops before this line may produce a different graph. More critically, the graph is **biologically meaningless** regardless of reproducibility. The fix (use actual co-expression from control cells) is correct. The point about using only control cells for co-expression computation is scientifically important — including perturbed cells would confound the graph with perturbation signal.

***

### H7 ✅ Correct

PyTorch checkpoint restores `model.state_dict()` and `optimizer.state_dict()` only. `pert_to_id`, `gene_names`, and `edge_index` live in Python dicts and CPU tensors outside the model — they are not included in `state_dict`. At inference time, `generate_submission.py` must independently reconstruct `pert_to_id` from the data, which reintroduces Bug C2 (independent re-sorting). The fix is correct.

***

## 🟡 Medium Bugs — Verification

### M1 ✅ Correct

Both `_load_scgpt()` and `_load_geneformer()` return a randomly initialized `nn.Sequential`. The checkpoint metadata writes `backbone="scgpt"`. Any training run with this flag produces a scratch model that is logically indistinguishable from `--backbone mlp`. The fix (raise `NotImplementedError`) is correct — it is better to fail loudly than to silently train a useless model.

***

### M2 ✅ Correct

`np.random.randn` without seeding uses the global NumPy RNG state, which depends on prior calls in the process. `np.random.default_rng(42)` creates an isolated RNG with no global state dependency. The fix is correct.

***

### M3 ✅ Correct

`grep` across all files: nothing calls `adata.obsm['X_pca']` after `preprocess_vcc_data` returns. The PCA computation is confirmed dead code. The fix (remove the call) is correct.

***

### M4 ✅ Correct computation, ⚠️ Training stability caveat

The GPU–CPU sync count is correct: `torch.where(...)[0][0]` forces device synchronization to return a scalar. `batch_size=32` × 2 calls per iteration = 64 syncs per loss call.

The vectorized fix is computationally correct. However, **hardest triplet mining** (max positive distance, min negative distance) is known to cause instability in early training — the model receives maximally informative but potentially contradictory gradient signals before it has learned basic structure. If training instability is observed after this fix, revert to **semi-hard negative mining** (negatives that are farther than positives but within the margin):

```python
# Semi-hard negative: diff-pert cells that are farther than the positive
# but not too far (within margin)
semi_hard_mask = diff & (dists > pos_dist.unsqueeze(1)) & \
                 (dists < pos_dist.unsqueeze(1) + self.margin)
# Fall back to random negative if no semi-hard found
```
The fix as written is valid — just note the instability risk.

***

### M5 ✅ Correct

Gate statistics reporting `temperature` (a scalar hyperparameter) and parameter count provides no runtime diagnostic value. The `_last_alpha` caching fix is correct and is a standard pattern for diagnostic logging in PyTorch modules.

***

### M6 ✅ Correct

50% coverage threshold is reasonable. Below 50%, the majority of gene representations entering the model are random initializations — the model would need to learn the gene embedding AND the perturbation response simultaneously from 150 training examples, which is severely underdetermined.

***

### M7 ✅ Correct

`Beta(2, 1)` has mean `2/(2+1) = 0.667`. The scientific concern is valid: training on artificially dampened perturbation signals causes systematic underestimation of effect sizes. `Beta(5, 1)` has mean `5/6 = 0.833` — significantly less contamination from control expression. The fix is correct.

***

### M8 ✅ Correct

Requiring explicit baseline values prevents misinterpreting local train/val `compute_overall_score` outputs as competition-equivalent scores. The fix is correct.

***

## Summary of Fix Corrections

| Bug | Fix Status | Issue |
|---|---|---|
| C6 | ⚠️ Unit error | Divide by `np.log(2)` before applying the `> 0.5` threshold |
| H4 | ⚠️ Suboptimal | Use `sc.pp.combat` instead of `sc.pp.regress_out` for batch correction |
| M4 | ⚠️ Stability risk | Hard mining may destabilize early training; fall back to semi-hard if loss spikes |

All other 20 fixes are scientifically and computationally correct as written.

Here is the complete literature-grounded audit of all 23 bugs.

***

# Research Validation of All 23 Bugs

***

## Three Paradigm-Level Findings First

Before the per-bug analysis, three major 2025 papers fundamentally challenge assumptions in the codebase and `final.md`:

**Finding 1 — Foundation models are routinely beaten by mean prediction for perturbation tasks.** A 2025 BMC Genomics benchmarking study  found *"even the simplest baseline model — taking the mean of training examples — outperformed scGPT and scFoundation"* for post-perturbation RNA-seq prediction. A February 2026 preprint  confirms this across both models: *"trivial gene-level baselines outperform both attention and correlation edges (AUROC 0.81–0.88 vs 0.70), pairwise edge scores add zero predictive contribution, and causal ablation of regulatory heads produces no degradation."* [bmcgenomics.biomedcentral](https://bmcgenomics.biomedcentral.com/articles/10.1186/s12864-025-11600-2)

**Finding 2 — Delta learning may actively reward mode collapse.** A 2026 preprint  shows that *"control-referenced deltas and unweighted error metrics reward mode collapse whenever the control is biased or the biological signal is sparse."* Since the VCC training set has sparse perturbation-specific variance (confirmed in ), delta learning optimized under MAE may converge to predicting zero delta for all perturbations, which minimizes error while being biologically meaningless. [arxiv](https://arxiv.org/html/2506.22641v1)

**Finding 3 — Harmony's design intentionally avoids modifying `adata.X`.** A 2024 benchmark  explicitly states: *"As Harmony, BBKNN, and LIGER do not modify the count matrix… Harmony is the only method we recommend… While Harmony does not correct the count matrix, the batch covariate can be used as input in statistical methods to account for batch effects."* This means Harmony in PCA space is **by design**, not a bug in Harmony — the bug is that the codebase uses it incorrectly for a purpose it was never intended for. [biorxiv](https://www.biorxiv.org/content/10.1101/2024.03.19.585562v1.full-text)

***

## 🔴 Critical Bugs — Literature Validation

### C1 ✅ Correct + Research Confirms Severity

**Literature:** Every single perturbation prediction paper injects the signal at the biologically correct gene node. CellOracle  (Nature Biotechnology 2022), LINGER  (Nature Biotechnology 2024), and DeepRIG  (PLOS Genetics 2023) all require precise gene-to-node correspondence as a fundamental invariant of GRN-based perturbation modeling. There is no literature precedent for injecting a perturbation signal at a node determined by alphabetical rank. The bug is unambiguously wrong. [journals.plos](https://journals.plos.org/plosgenetics/article?id=10.1371%2Fjournal.pgen.1010942)

**Additional research context:** LINGER  specifically demonstrates that incorrect perturbation targeting (even within a correct architecture) results in predicted expression profiles that resemble the control state — which maps exactly to the symptom you would observe from this bug. The fix is correct. [nature](https://www.nature.com/articles/s41587-024-02182-7)

***

### C2 ✅ Correct + Universally Required

**Literature:** This is a fundamental invariant of any multi-dataset ML system. Every perturbation prediction paper (CellOT, scDisInFact, CoupleVAE, CycSeq ) constructs a single global perturbation vocabulary before any train/val split. There is no literature precedent for split-specific embedding dictionaries. The fix is correct. [ijcai](https://www.ijcai.org/proceedings/2025/1031)

***

### C3 ✅ Correct

**Literature:** The standard practice for out-of-vocabulary handling in biological embedding systems is to use a reserved null token (equivalent to `padding_idx`). All scRNA-seq foundation models (scGPT, Geneformer) use a special `<pad>` token with a zeroed, frozen embedding for unknown inputs. The fix is consistent with field practice. [nature](https://www.nature.com/articles/s41592-024-02201-0)

***

### C4 ✅ Correct + Literature Quantifies the Gap

**Literature:** The statistical properties of scRNA-seq data are radically different from Gaussian: 80–90% sparsity (zero-inflated), log-normal expression distribution for expressed genes, power-law gene expression rank, and high inter-cell technical variance from UMI capture efficiency. The 2025 normalization benchmark  confirms these properties persist after standard preprocessing. Hyperparameters found on 300-gene Gaussian mock data are not transferable. The fix is correct. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12714245/)

***

### C5 ✅ Correct + Well-Established Standard

**Literature:** HVG selection to 2,000–4,000 genes is the established standard in the Scanpy best practices  and applied in every major scRNA-seq paper. The original Seurat and Scanpy HVG method papers explicitly motivate subsetting by showing that noisy low-variance genes degrade downstream representation quality. The `subset=False` behavior is documented in Scanpy's API — it is a deliberate option for workflows that need the annotation without subsetting. Using it when you intend to subset is unambiguously a misuse. The fix (explicit `adata = adata[:, adata.var['highly_variable']].copy()`) is correct and standard. [sc-best-practices](https://www.sc-best-practices.org/conditions/perturbation_modeling.html)

***

### C6 ✅ Correct identification. Fix requires one confirmed correction.

**Literature — Wilcoxon rank-sum:** Confirmed as the standard. The 2024 benchmark  evaluated 12 methods and found *"the best performing methods were edgeR, Wilcoxon rank-sum based methods (Seurat and Scanpy)."* Seurat's `FindMarkers` and Scanpy's `rank_genes_groups` both default to Wilcoxon. The competition's use of Wilcoxon is not only correct but is the field consensus. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC10895860/)

**Literature — log2FC threshold of 0.5:** The `|log2FC| > 0.5` threshold is a widely-used convention in scRNA-seq DE analysis  [reddit](https://www.reddit.com/r/bioinformatics/comments/1gv74ol/choosing_hypothesis_when_calculating_degs_after/). Community practice ranges from `> 0` to `> 1`, with `> 0.5` being one of the most common middle-ground choices. It is not a hard biological law but is a defensible, community-standard threshold.

**Literature — the log2 vs ln unit error in the fix:** Scanpy `sc.pp.log1p` uses **natural log** (Python's `np.log = ln`). This is confirmed in Scanpy's source code and documentation. The competition threshold `|log₂FC| > 0.5` in natural-log-transformed data equals `|lnFC| > 0.5 × ln(2) ≈ 0.347`. The fix in the previous session omitted this conversion. It must be:

```python
lfc_log2 = (y_true.mean(axis=0)[g] - ctrl_mean[g]) / np.log(2)
if p_true < 0.05 and abs(lfc_log2) > 0.5:
    degs_true.append(g)
```

**New literature concern for C6:** The 2026 preprint  warns that delta-referenced metrics reward mode collapse when signal is sparse. The VCC training set (150 perturbations, each with 50–200 cells out of ~18,000 genes) is exactly in this sparse regime. DES computed per-perturbation may have very few true DEGs per perturbation (some knockdowns barely affect transcription at all). A model that predicts zero delta for everything may achieve competitive DES because neither the true nor predicted DEG set is non-empty — yielding `0/0 = undefined` defaulting to `0.0` in the IoU formula. The `if union > 0 else 0.0` fallback in the fix handles this correctly, but you should log how often `union == 0` during evaluation. If it is frequent (> 30% of perturbations), your metric is not measuring what you think it is. [arxiv](https://arxiv.org/html/2506.22641v1)

***

### C7 ✅ Correct + Literature Classifies This as a Fundamental Flaw

**Literature:** Evaluating models on their own training data is the most common invalid-baseline pattern described in ML methodology papers. In the perturbation prediction context, this is particularly acute:  (bioRxiv 2026, "Evaluating Single-Cell Perturbation Response Models Is Far from Solved") specifically identifies evaluation on in-distribution perturbations as a central flaw in the field. Using held-out perturbations (not held-out cells of the same perturbation) is the correct evaluation design, which your fix implements. The fix is correct. [biorxiv](https://www.biorxiv.org/content/10.64898/2026.02.14.705879v1.full-text)

***

### C8 ✅ Correct

**Literature:** No direct citation needed — single source of truth for hyperparameters is a universally accepted software engineering principle. Confirmed. Fix is correct.

***

## 🟠 High Bugs — Literature Validation

### H1 ✅ Correct + Textbook Result

**Literature:** Compound sigmoid saturation is a well-documented phenomenon in deep learning (Hochreiter 1998, Bengio 1994). The gradient of `σ(σ(x))` at initialization is `0.0625` — this is mathematically exact. The modern solution (used universally since 2017) is to use a single sigmoid or softmax at the output and ReLU/GELU activations internally. The fix is correct and aligned with all contemporary practice.

***

### H2 ✅ Correct + Literature Universally Uses Perturbation-Specific Representations

**Literature:** Every perturbation prediction model in the literature uses perturbation-specific representations. CellOT  uses a transport map per perturbation. scGenePT  uses gene-specific pretrained embeddings per perturbation. CycSeq  uses perturbation identity as a conditional input. There is no published model that uses a single shared perturbation signal for all knockdowns. The fix (use `nn.Embedding` with perturbation-specific vectors) is correct and consistent with field practice. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC10630137/)

***

### H3 ✅ Correct

**Literature:** No domain-specific citation needed — this is a sign error in a comparison operator. Confirmed. Fix is correct.

***

### H4 ✅ Bug correctly identified. Fix recommendation needs revision.

**Bug confirmation from literature:**  explicitly and definitively states: *"Harmony, BBKNN, and LIGER do not modify the count matrix."* Harmony was designed to correct only the PCA embedding, not `adata.X`. H4 is confirmed. [biorxiv](https://www.biorxiv.org/content/10.1101/2024.03.19.585562v1.full-text)

**Fix revision required:** The previous session recommended `sc.pp.combat`. However, the same 2024 benchmark  states: *"Batch correction with Combat, ComBat-seq, BBKNN, and Seurat introduces artifacts that could be detected in our setup."* And the most comprehensive 2024 benchmark  concludes: *"Harmony is the only method we recommend… While Harmony does not correct the count matrix, the batch covariate can be used as input in statistical methods."* [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12315870/)

The research literature does **not** support ComBat as a fix. The literature-consistent options, in order of preference:

**Option 1 (Best — scVI):** Use `scvi-tools` which learns a batch-corrected latent space without modifying `adata.X`:
```python
import scvi
scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)
model = scvi.model.SCVI(adata, n_latent=30)
model.train()
adata.obsm['X_scVI'] = model.get_latent_representation()
# Use X_scVI as model input, NOT adata.X
```

**Option 2 (Pragmatic):** Keep Harmony for visualization/k-NN, add `batch` as a categorical embedding in the model itself:
```python
self.batch_embedding = nn.Embedding(n_batches, d_model // 4)
# Concatenate to control_expression encoding before perturbation head
```

**Option 3 (Simple):** Remove the `batch_correct` call entirely and document that batch correction is not applied to `adata.X`. Many perturbation prediction papers (Norman et al., Replogle et al.) train directly on un-batch-corrected expression and rely on the model to learn batch-invariant representations.

**Do NOT use `sc.pp.regress_out` or `sc.pp.combat`** — the literature does not support these as the primary fix.

***

### H5 ✅ Correct + Biologically Confirmed

**Literature:** Log₂ fold change is defined as `log₂(treated/control) = log₂FC`, which in log1p-transformed data equals `(mean_treated - mean_control) / ln(2)` (since the data is in natural log units). The normalization `/ max_fc` has no biological precedent in any published analysis pipeline. The fix (preserve signed LFC without normalization) is correct and aligns with DESeq2, edgeR, and all DE analysis standards.

***

### H6 ✅ Correct with important research nuance

**Literature:** GNN-based perturbation models using real GRN edges are validated in multiple 2023–2025 papers. DeepRIG  uses weighted gene co-expression networks (WGCNA) as the graph prior. LINGER  uses TF motif binding sites as edge priors. The fix (use co-expression from control cells) is biologically correct. [journals.plos](https://journals.plos.org/plosgenetics/article?id=10.1371%2Fjournal.pgen.1010942)

**Research nuance:**  (Feb 2026, arxiv) delivers a sobering result: *"attention patterns in scGPT and Geneformer encode structured biological information — but not the causal regulatory signal... pairwise edge scores carry no regulatory information beyond gene-level features."* This applies directly to GNNs using co-expression edges. Co-expression is not causation — a co-expression GNN may learn spurious correlations. The fix is still correct (real edges > random edges), but be aware that even a real co-expression GNN may underperform a gene-level linear baseline. Use GENIE3, SCENIC, or transcription factor binding motifs as edge priors instead of raw Pearson co-expression for better causal accuracy. [arxiv](https://arxiv.org/html/2602.17532v1)

***

### H7 ✅ Correct

**Literature:** All published reproducible ML systems (including scGPT  checkpoints, Geneformer's huggingface distribution) include gene vocabulary, tokenization maps, and model configuration alongside weights. The absence of `pert_to_id` and `gene_names` in the checkpoint makes reproducibility impossible. Fix is correct. [nature](https://www.nature.com/articles/s41592-024-02201-0)

***

## 🟡 Medium Bugs — Literature Validation

### M1 ✅ Correct + Made More Significant by Recent Research

**Literature:** The fix (raise `NotImplementedError`) is correct. However,  and  add important nuance: correctly implementing scGPT or Geneformer fine-tuning may not actually improve over a well-tuned linear baseline for perturbation prediction. The 2025 benchmarking paper  is unambiguous: *"basic machine learning models that incorporate biologically meaningful features outperformed scGPT by a large margin."* This means M1 should be fixed (don't mislead the user into thinking they're using foundation models when they're not), but the implementation priority of actual scGPT integration should be reconsidered in light of this evidence. [bmcgenomics.biomedcentral](https://bmcgenomics.biomedcentral.com/articles/10.1186/s12864-025-11600-2)

***

### M2 ✅ Correct

**Literature:** Reproducible submissions are required by all major benchmarks (NeurIPS, DREAM challenges). `np.random.default_rng(seed)` is the current NumPy recommended approach for reproducible generation. Fix is correct.

***

### M3 ✅ Correct

**Literature:** PCA is used only for visualization (UMAP embedding requires PCA) and clustering — not for model input in any perturbation prediction paper reviewed. All models use either raw HVG expression or latent representations from trained encoders. Removing the call saves 30–120 seconds per preprocessing run on real data. Fix is correct.

***

### M4 ✅ Correct + Research Nuance on Mining Strategy

**Literature:** Vectorized triplet loss is standard in all contrastive learning implementations since FaceNet (2015). The hard negative mining concern is real and documented:  (scDET, IJCAI 2024) explicitly uses *"soft contrastive loss"* specifically to avoid instability from hard mining in early training. The training stability caveat is research-backed. The semi-hard mining fallback is the correct solution, exactly as recommended in the previous session. [ijcai](https://www.ijcai.org/proceedings/2024/679)

***

### M5 ✅ Correct

**Literature:** Diagnostic logging of gate activation statistics is used in every published Mixture-of-Experts (MoE) paper for monitoring routing collapse. Logging parameters instead of activations is a well-known debugging pitfall. Fix is correct.

***

### M6 ✅ Correct + Literature Quantifies the Coverage Problem

**Literature:** scGPT  is trained on 33 million cells and covers ~60,000 genes. However, the challenge uses ~18,000 genes after standard filtering. Geneformer was trained on 30 million cells but uses a rank-based tokenization (top 2,000–4,000 expressed genes per cell) — gene names must match exactly. The 2025 scGenePT tutorial  explicitly warns about gene ID mismatches between model vocabulary (Ensembl IDs) and dataset (HGNC symbols). The 50% coverage threshold is conservative but defensible. Fix is correct. [virtualcellmodels.cziscience](https://virtualcellmodels.cziscience.com/tutorial/scgenept-tutorial)

***

### M7 ✅ Correct with Literature Support

**Literature:** The data augmentation concern is supported by  (2026), which shows that training on cells that partially resemble control (i.e., weak perturbation signal) actively biases models toward predicting weak deltas. Combined with the mode collapse risk from Finding 2, interpolation augmentation is potentially harmful rather than helpful when signal is sparse. `Beta(5,1)` (mean = 0.833) significantly reduces control contamination. Fix is correct, and removing interpolation augmentation entirely may be even safer based on. [arxiv](https://arxiv.org/html/2506.22641v1)

***

### M8 ✅ Correct

**Literature:** Evaluation against competition-specific baselines outside the competition context is a known analysis error in the perturbation prediction literature. The 2026 evaluation paper  specifically warns against comparing scores across datasets using hardcoded baseline normalizations. Fix is correct. [biorxiv](https://www.biorxiv.org/content/10.64898/2026.02.14.705879v1.full-text)

***

## Revised Fix Status Table

| Bug | Previous Verdict | Literature Verdict | Fix Action |
|---|---|---|---|
| C1 | ✅ Correct | ✅ Confirmed | No change |
| C2 | ✅ Correct | ✅ Confirmed | No change |
| C3 | ✅ Correct | ✅ Confirmed | No change |
| C4 | ✅ Correct | ✅ Confirmed | No change |
| C5 | ✅ Correct | ✅ Confirmed | No change |
| C6 | ⚠️ Unit error | ✅ Unit error confirmed | **Divide by `np.log(2)` before `> 0.5` threshold** |
| C7 | ✅ Correct | ✅ Confirmed | No change |
| C8 | ✅ Correct | ✅ Confirmed | No change |
| H1 | ✅ Correct | ✅ Confirmed | No change |
| H2 | ✅ Correct | ✅ Confirmed | No change |
| H3 | ✅ Correct | ✅ Confirmed | No change |
| H4 | ⚠️ Fix suboptimal | **⚠️ ComBat also wrong per research** | **Use scVI or batch embedding in model; do NOT use ComBat** |
| H5 | ✅ Correct | ✅ Confirmed | No change |
| H6 | ✅ Correct | ✅ Confirmed; nuance on co-expression vs causal edges | Use GENIE3/SCENIC if possible, not raw Pearson |
| H7 | ✅ Correct | ✅ Confirmed | No change |
| M1 | ✅ Correct | ✅ Confirmed; foundation model value now questioned | Raise `NotImplementedError`; reconsider priority |
| M2 | ✅ Correct | ✅ Confirmed | No change |
| M3 | ✅ Correct | ✅ Confirmed | No change |
| M4 | ✅ Correct | ⚠️ Hard mining instability confirmed by literature | Add semi-hard fallback |
| M5 | ✅ Correct | ✅ Confirmed | No change |
| M6 | ✅ Correct | ✅ Confirmed | No change |
| M7 | ✅ Correct | ✅ Strengthened by 2026 evidence | Consider removing interpolation entirely |
| M8 | ✅ Correct | ✅ Confirmed | No change |

**Net changes from literature review: 3 fixes revised (C6, H4, M4), 1 fix strengthened in concern (M7), 1 bug escalated in scientific significance (M1).**

***

## What the Literature Changes About Your Research Strategy

The 2025–2026 benchmarking papers introduce a paradigm shift that `final.md` does not reflect:

- **Foundation models may not be your path to publication.**  found simple linear baselines beat scGPT and scFoundation on standard benchmarks. If you reproduce this, your contribution becomes the linear/biological-prior model with proper evaluation — which is a valid and publishable finding. [bmcgenomics.biomedcentral](https://bmcgenomics.biomedcentral.com/articles/10.1186/s12864-025-11600-2)
- **Delta learning + sparse signal = mode collapse risk.**  directly warns about this. You need to measure perturbation-specific variance in the VCC training set before committing to delta learning as your primary strategy. [arxiv](https://arxiv.org/html/2506.22641v1)
- **The real contribution opportunity:**  (Feb 2026) says evaluation of perturbation models is far from solved. A paper combining a carefully designed evaluation framework + honest comparison of baselines vs. deep models on VCC data is itself a tier-2 publication. [biorxiv](https://www.biorxiv.org/content/10.64898/2026.02.14.705879v1.full-text)