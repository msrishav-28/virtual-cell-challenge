# %% [markdown]
# # Virtual Cell Challenge 2025: Full Pipeline Demo
#
# End-to-end demonstration of all pipeline components:
# 1. Data loading & preprocessing
# 2. Data augmentation
# 3. Biological knowledge integration (GRN construction)
# 4. Model training (Transformer + GNN)
# 5. Evaluation (DES / PDS / MAE)
# 6. Submission generation

# %%
import sys, os
sys.path.insert(0, os.path.abspath('..'))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# %% [markdown]
# ## 1. Data Loading & Preprocessing

# %%
from src.data.mock_data import generate_mock_anndata
from src.data.preprocessing import preprocess_vcc_data

# Generate mock data (replace with real data path)
adata = generate_mock_anndata(n_cells=800, n_genes=500, n_perturbations=15, seed=42)
print(f"Raw data: {adata.n_obs} cells × {adata.n_vars} genes")

# Run preprocessing pipeline
adata_clean = preprocess_vcc_data(adata.copy(), n_top_genes=min(400, adata.n_vars))
print(f"Preprocessed: {adata_clean.n_obs} cells × {adata_clean.n_vars} genes")

# %% [markdown]
# ## 2. Data Augmentation

# %%
from src.data.augmentation import augment_perturbation_data

# 3x augmentation (Gaussian noise + Mixup + Interpolation)
adata_aug = augment_perturbation_data(adata, augmentation_factor=3, seed=42)
print(f"Original:  {adata.n_obs} cells")
print(f"Augmented: {adata_aug.n_obs} cells ({adata_aug.n_obs / adata.n_obs:.1f}x)")

# Visualize augmentation effect
fig, axs = plt.subplots(1, 2, figsize=(12, 4))

orig_expr = adata.X.mean(axis=0) if not hasattr(adata.X, 'toarray') else adata.X.toarray().mean(axis=0)
aug_expr = adata_aug.X.mean(axis=0) if not hasattr(adata_aug.X, 'toarray') else adata_aug.X.toarray().mean(axis=0)

axs[0].scatter(orig_expr[:50], aug_expr[:50], alpha=0.6, s=20)
axs[0].plot([0, orig_expr[:50].max()], [0, orig_expr[:50].max()], 'r--', alpha=0.5)
axs[0].set_xlabel('Original Mean Expression')
axs[0].set_ylabel('Augmented Mean Expression')
axs[0].set_title('Mean Expression: Original vs Augmented')

# Distribution of expression values
axs[1].hist(orig_expr, bins=50, alpha=0.5, label='Original', density=True)
axs[1].hist(aug_expr, bins=50, alpha=0.5, label='Augmented', density=True)
axs[1].set_xlabel('Mean Expression')
axs[1].legend()
axs[1].set_title('Expression Distribution')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Biological Knowledge Integration

# %%
from src.data.biological_knowledge import build_grn_edges, BiologicalFeatureExtractor

gene_names = list(adata.var_names)
X = adata.X if not hasattr(adata.X, 'toarray') else adata.X.toarray()

# Build GRN from co-expression + random regulatory
edge_index, edge_weights = build_grn_edges(
    gene_names,
    sources=["coexpression", "random_regulatory"],
    expression_matrix=X,
    coexpression_top_k=10,
)
print(f"\nGRN: {edge_index.shape[1]} edges for {len(gene_names)} genes")

# Extract biological features
extractor = BiologicalFeatureExtractor(gene_names)
extractor.add_network_features(edge_index, edge_weights)

ctrl_mask = adata.obs['is_control'].astype(bool).values
extractor.add_expression_features(X, ctrl_mask)

bio_features = extractor.get_features()
print(f"Biological features: {bio_features.shape}")

# Visualize gene degree distribution
feat_dict = extractor.get_feature_dict()
fig, axs = plt.subplots(1, 2, figsize=(12, 4))

axs[0].hist(feat_dict['degree'] * feat_dict['degree'].max(), bins=30, color='#4C72B0')
axs[0].set_title('Gene Degree Distribution (GRN)')
axs[0].set_xlabel('Degree')

axs[1].scatter(feat_dict['degree'], feat_dict['mean_fold_change'], alpha=0.4, s=15)
axs[1].set_xlabel('Normalized Degree')
axs[1].set_ylabel('Mean Fold Change')
axs[1].set_title('Hub Genes vs Perturbation Sensitivity')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Model Training

# %% [markdown]
# ### 4a. PerturbationTransformer

# %%
from src.data.dataset import DeltaLearningDataset, create_dataloaders
from src.models.transformer import PerturbationTransformer
from src.training.loss import CompositeLoss
from src.utils.seed import set_seed

set_seed(42)

# Create dataloaders
train_loader, val_loader, train_ds = create_dataloaders(
    adata, batch_size=32, delta=True, val_split=0.2, seed=42
)

n_genes = train_ds.n_genes
n_perts = train_ds.n_perturbations
print(f"Dataset: {n_genes} genes, {n_perts} perturbations")

# Initialize transformer
transformer = PerturbationTransformer(
    n_genes=n_genes, n_perturbations=n_perts,
    d_model=128, nhead=4, num_layers=3,
    dropout=0.1, return_embeddings=True,
).to(device)

n_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
print(f"Transformer parameters: {n_params:,}")

# Quick training (5 epochs for demo)
optimizer = torch.optim.AdamW(transformer.parameters(), lr=1e-4, weight_decay=1e-5)
criterion = CompositeLoss(alpha=1.0, beta=0.1, gamma=0.05, discrimination_type='contrastive')

train_losses = []
for epoch in range(5):
    transformer.train()
    epoch_loss = 0
    for batch in train_loader:
        expr, pert_idx, target = [b.to(device) for b in batch]
        optimizer.zero_grad(set_to_none=True)
        pred, emb = transformer(expr, pert_idx)
        loss, _ = criterion(pred, expr + target, emb, pert_idx, pred - expr, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(transformer.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
    avg = epoch_loss / len(train_loader)
    train_losses.append(avg)
    print(f"  Epoch {epoch+1}/5: loss={avg:.4f}")

# %% [markdown]
# ### 4b. BiologicalGNN (with GAT attention)

# %%
from src.models.gnn import BiologicalGNN

set_seed(42)

# Initialize GNN with biological edges
gnn = BiologicalGNN(
    n_genes=n_genes, n_perturbations=n_perts,
    edge_index=edge_index, hidden_dim=64, n_layers=2,
    use_attention=True, n_heads=4, return_embeddings=True,
).to(device)

n_params_gnn = sum(p.numel() for p in gnn.parameters() if p.requires_grad)
print(f"GNN parameters: {n_params_gnn:,}")

# Quick training with triplet loss
optimizer_gnn = torch.optim.AdamW(gnn.parameters(), lr=1e-4, weight_decay=1e-5)
criterion_triplet = CompositeLoss(alpha=1.0, beta=0.1, gamma=0.05, discrimination_type='triplet')

gnn_losses = []
for epoch in range(5):
    gnn.train()
    epoch_loss = 0
    for batch in train_loader:
        expr, pert_idx, target = [b.to(device) for b in batch]
        optimizer_gnn.zero_grad(set_to_none=True)
        pred, emb = gnn(expr, pert_idx)
        loss, _ = criterion_triplet(pred, expr + target, emb, pert_idx, pred - expr, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gnn.parameters(), 1.0)
        optimizer_gnn.step()
        epoch_loss += loss.item()
    avg = epoch_loss / len(train_loader)
    gnn_losses.append(avg)
    print(f"  Epoch {epoch+1}/5: loss={avg:.4f}")

# %% [markdown]
# ### Training Curves

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, 6), train_losses, 'o-', label='Transformer (Contrastive)', color='#4C72B0')
ax.plot(range(1, 6), gnn_losses, 's-', label='GNN (Triplet)', color='#C44E52')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Training Curves (5 epochs demo)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Evaluation

# %%
from src.evaluation.metrics import compute_des, compute_pds, compute_mae

# Generate predictions
transformer.eval()
gnn.eval()

all_preds_t, all_preds_g, all_targets = [], [], []

with torch.no_grad():
    for batch in val_loader:
        expr, pert_idx, target = [b.to(device) for b in batch]
        pred_t, _ = transformer(expr, pert_idx)
        pred_g, _ = gnn(expr, pert_idx)
        all_preds_t.append((pred_t - expr).cpu().numpy())
        all_preds_g.append((pred_g - expr).cpu().numpy())
        all_targets.append(target.cpu().numpy())

preds_t = np.vstack(all_preds_t)
preds_g = np.vstack(all_preds_g)
targets = np.vstack(all_targets)

# Compute metrics
print("=" * 50)
print(f"{'Metric':<15} {'Transformer':<15} {'GNN':<15}")
print("=" * 50)

mae_t = np.abs(preds_t - targets).mean()
mae_g = np.abs(preds_g - targets).mean()
print(f"{'MAE':<15} {mae_t:<15.4f} {mae_g:<15.4f}")

des_t = compute_des(preds_t, targets, top_k=20)
des_g = compute_des(preds_g, targets, top_k=20)
print(f"{'DES (top-20)':<15} {des_t:<15.4f} {des_g:<15.4f}")

print("=" * 50)

# %% [markdown]
# ## 6. Submission Generation (Demo)

# %%
from scripts.generate_submission import build_submission_adata, validate_submission

# Create mock predictions
ctrl_mean = X[ctrl_mask].mean(axis=0)
test_perts = sorted([p for p in adata.obs['perturbation'].unique() if p != 'CONTROL'])

predictions = {}
transformer.eval()
with torch.no_grad():
    ctrl_tensor = torch.tensor(ctrl_mean, dtype=torch.float32).to(device)
    for pert_name in test_perts[:5]:  # Demo with 5 perturbations
        pert_id = train_ds.pert_to_id.get(pert_name, 0)
        ctrl_batch = ctrl_tensor.unsqueeze(0).repeat(10, 1)
        pert_batch = torch.tensor([pert_id] * 10, dtype=torch.long).to(device)
        pred, _ = transformer(ctrl_batch, pert_batch)
        noise = torch.randn_like(pred) * 0.05
        predictions[pert_name] = torch.clamp(pred + noise, min=0).cpu().numpy()

# Build submission with control cells
adata_sub = build_submission_adata(
    predictions, gene_names, n_cells_per_pert=10,
    control_expr=ctrl_mean, n_control_cells=50
)

# Validate
is_valid = validate_submission(adata_sub)

n_ctrl = int((adata_sub.obs['is_control'] == True).sum())
n_pert = int((adata_sub.obs['is_control'] == False).sum())
print(f"\nSubmission shape: {adata_sub.shape}")
print(f"  Control cells: {n_ctrl}")
print(f"  Perturbed cells: {n_pert}")
print(f"  Valid: {'YES' if is_valid else 'NO'}")

# %% [markdown]
# ## Summary
#
# | Component | Status |
# |-----------|--------|
# | Preprocessing | ✅ QC + normalize + HVG + PCA |
# | Augmentation | ✅ 3x (noise + mixup + interpolation) |
# | GRN Construction | ✅ Co-expression + regulatory |
# | Bio Features | ✅ Degree + centrality + expression stats |
# | Transformer | ✅ Training with contrastive loss |
# | GNN (GAT) | ✅ Training with triplet loss + per-gene injection |
# | Evaluation | ✅ DES + MAE computed |
# | Submission | ✅ Control cells + noise + validation |
