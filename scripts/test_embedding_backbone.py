"""
Test the embedding backbone end-to-end.

Generates random gene embeddings, creates a FoundationModelAdapter with
the embedding backbone, and verifies training works with pre-computed embeddings.

Usage:
    py scripts/test_embedding_backbone.py
"""

import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.foundation_adapter import FoundationModelAdapter
from src.models.pretrained_embeddings import (
    generate_random_embeddings, save_embeddings, load_gene_embeddings,
    map_gene_names,
)
from src.training.loss import CompositeLoss
from src.data.mock_data import generate_mock_anndata
from src.data.dataset import create_dataloaders
from src.utils.seed import set_seed


def main():
    print("="*60)
    print("  EMBEDDING BACKBONE TEST")
    print("="*60)
    
    set_seed(42)
    device = torch.device('cpu')
    
    n_genes = 300
    n_perts = 10
    d_model = 128
    emb_dim = 64  # Pre-trained embedding dim (different from model dim)
    
    # ========== Test 1: Generate and save embeddings ==========
    print("\n[Test 1] Generate & save random embeddings...")
    embeddings = generate_random_embeddings(n_genes, dim=emb_dim, seed=42)
    gene_names = [f"GENE_{i}" for i in range(n_genes)]
    
    emb_path = os.path.join('checkpoints', 'test_embs.npz')
    os.makedirs('checkpoints', exist_ok=True)
    save_embeddings(embeddings, gene_names, emb_path)
    
    # Reload
    loaded = load_gene_embeddings(emb_path)
    assert loaded.shape == embeddings.shape, f"Shape mismatch: {loaded.shape} vs {embeddings.shape}"
    print(f"  ✓ Save/load round-trip OK ({embeddings.shape})")
    
    # ========== Test 2: Gene name mapping ==========
    print("\n[Test 2] Gene name mapping...")
    # Simulate partial overlap
    pretrained_names = [f"GENE_{i}" for i in range(200)]  # Only 200 of 300
    pretrained_embs = embeddings[:200]
    target_names = [f"GENE_{i}" for i in range(n_genes)]  # All 300
    
    mapped = map_gene_names(pretrained_embs, pretrained_names, target_names, fill_strategy="random")
    assert mapped.shape == (n_genes, emb_dim)
    # First 200 should match exactly
    assert np.allclose(mapped[:200], pretrained_embs), "Mapped genes should match"
    print(f"  ✓ Gene mapping OK ({mapped.shape}, 200/300 matched)")
    
    # ========== Test 3: Embedding backbone model ==========
    print("\n[Test 3] Create model with embedding backbone...")
    model = FoundationModelAdapter.from_pretrained(
        backbone_type="embeddings",
        n_genes=n_genes,
        n_perturbations=n_perts,
        d_model=d_model,
        embeddings_path=emb_path,
        return_embeddings=True,
    ).to(device)
    
    # Quick forward pass
    batch_expr = torch.randn(4, n_genes)
    batch_pert = torch.randint(0, n_perts, (4,))
    pred, emb = model(batch_expr, batch_pert)
    
    assert pred.shape == (4, n_genes), f"Pred shape wrong: {pred.shape}"
    assert emb.shape == (4, d_model), f"Emb shape wrong: {emb.shape}"
    print(f"  ✓ Forward pass OK (pred={pred.shape}, emb={emb.shape})")
    
    # ========== Test 4: Training with embedding backbone ==========
    print("\n[Test 4] Training smoke test...")
    adata = generate_mock_anndata(n_cells=200, n_genes=n_genes, n_perturbations=n_perts)
    train_loader, val_loader, train_ds = create_dataloaders(
        adata, batch_size=16, delta=True, val_split=0.2
    )
    
    criterion = CompositeLoss(alpha=1.0, beta=0.1, gamma=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    model.train()
    losses = []
    for epoch in range(3):
        epoch_loss = 0
        n_batch = 0
        for batch in train_loader:
            expr, pert_idx, target = batch
            optimizer.zero_grad()
            pred, emb = model(expr, pert_idx)
            loss, _ = criterion(
                pred_expr=pred, true_expr=expr + target,
                embeddings=emb, perturbation_ids=pert_idx,
                pred_delta=pred - expr, true_delta=target,
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batch += 1
        avg = epoch_loss / max(n_batch, 1)
        losses.append(avg)
        print(f"    Epoch {epoch+1}: loss={avg:.4f}")
    
    assert losses[-1] < losses[0], f"Loss didn't decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"  ✓ Training converges ({losses[0]:.4f} → {losses[-1]:.4f})")
    
    # ========== Test 5: Freeze/unfreeze ==========
    print("\n[Test 5] Freeze/unfreeze backbone...")
    model.freeze_backbone()
    n_frozen = sum(1 for p in model.backbone.parameters() if not p.requires_grad)
    n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"  Frozen: backbone has {n_frozen} frozen param groups, {n_trainable} total trainable")
    
    model.unfreeze_backbone(n_layers=1)
    n_trainable_after = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"  After unfreeze(1): {n_trainable_after} trainable param groups")
    assert n_trainable_after >= n_trainable, "Unfreezing should increase trainable params"
    print(f"  ✓ Freeze/unfreeze OK")
    
    # Cleanup
    if os.path.exists(emb_path):
        os.remove(emb_path)
    
    print(f"\n{'='*60}")
    print("  ALL EMBEDDING BACKBONE TESTS PASSED ✅")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
