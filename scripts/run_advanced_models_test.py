"""
Advanced model training test script.

Verifies that the Transformer and GNN training pipelines run
successfully for a few epochs on mock data.

Usage:
    python scripts/run_advanced_models_test.py
"""

import sys
import os
import subprocess


def main():
    print("=" * 60)
    print("  ADVANCED MODELS TRAINING TEST")
    print("=" * 60)
    
    project_root = os.path.join(os.path.dirname(__file__), '..')
    train_module = "src.training.train"
    
    # 1. Test Transformer
    print("\n[TEST 1] Training PerturbationTransformer (2 epochs)...")
    try:
        result = subprocess.run(
            [sys.executable, '-m', train_module,
             '--model', 'transformer',
             '--epochs', '2',
             '--batch_size', '16',
             '--use_embeddings'],
            check=True,
            cwd=project_root,
            capture_output=True,
            text=True,
        )
        print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
        print("[SUCCESS] Transformer training completed.")
    except subprocess.CalledProcessError as e:
        print(f"[FAILURE] Transformer training failed:")
        print(e.stderr[-500:] if e.stderr else str(e))
    
    # 2. Test GNN
    print("\n[TEST 2] Training BiologicalGNN (2 epochs)...")
    try:
        result = subprocess.run(
            [sys.executable, '-m', train_module,
             '--model', 'gnn',
             '--epochs', '2',
             '--batch_size', '16',
             '--use_embeddings'],
            check=True,
            cwd=project_root,
            capture_output=True,
            text=True,
        )
        print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
        print("[SUCCESS] GNN training completed.")
    except subprocess.CalledProcessError as e:
        print(f"[FAILURE] GNN training failed:")
        print(e.stderr[-500:] if e.stderr else str(e))
    
    # 3. Verify checkpoints were created
    print("\n[TEST 3] Checking checkpoint files...")
    ckpt_dir = os.path.join(project_root, 'checkpoints')
    if os.path.exists(ckpt_dir):
        files = os.listdir(ckpt_dir)
        if files:
            for f in files:
                fpath = os.path.join(ckpt_dir, f)
                size = os.path.getsize(fpath) / 1024
                print(f"  ✓ {f} ({size:.1f} KB)")
        else:
            print("  ⚠ No checkpoint files found")
    else:
        print("  ⚠ Checkpoint directory not found")
    
    print("\n" + "=" * 60)
    print("  TEST COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
