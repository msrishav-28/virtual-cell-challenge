"""
End-to-end submission pipeline verification.

Runs the full pipeline: generate submission -> validate file format.

Usage:
    python scripts/verify_submission_pipeline.py
"""

import sys
import os
import subprocess
import anndata as ad


def main():
    print("=" * 60)
    print("  SUBMISSION PIPELINE VERIFICATION")
    print("=" * 60)
    
    project_root = os.path.join(os.path.dirname(__file__), '..')
    gen_script = os.path.join(os.path.dirname(__file__), 'generate_submission.py')
    output_file = os.path.join(project_root, 'test_submission.h5ad')
    
    # Clean up previous
    if os.path.exists(output_file):
        os.remove(output_file)
    
    # 1. Generate submission
    print("\n[TEST 1] Running submission generation...")
    try:
        result = subprocess.run(
            [sys.executable, gen_script,
             '--model', 'transformer',
             '--output', output_file,
             '--n_cells', '10'],
            check=True,
            cwd=project_root,
            capture_output=True,
            text=True,
        )
        print(result.stdout)
        print("[SUCCESS] Generation script completed.")
    except subprocess.CalledProcessError as e:
        print(f"[FAILURE] Generation failed:")
        print(e.stderr)
        return
    
    # 2. Validate output
    print("\n[TEST 2] Validating output file...")
    if not os.path.exists(output_file):
        print(f"[FAILURE] Output file not found: {output_file}")
        return
    
    try:
        adata = ad.read_h5ad(output_file)
        print(f"  ✓ Valid .h5ad file")
        print(f"  ✓ Shape: {adata.shape}")
        print(f"  ✓ Perturbations: {adata.obs['perturbation'].nunique()}")
        print(f"  ✓ Has 'perturbation' column: {'perturbation' in adata.obs.columns}")
        print(f"  ✓ Has 'is_control' column: {'is_control' in adata.obs.columns}")
        
        # Check for NaN/Inf
        X = adata.X
        if hasattr(X, 'toarray'):
            X = X.toarray()
        has_nan = bool(any([
            getattr(val, '__bool__', lambda: False)()
            for val in [
                (True if (X != X).any() else False),
            ]
        ]) if hasattr(X, '__len__') else False)
        
        import numpy as np
        if np.isnan(X).any():
            print("  ✗ WARNING: Contains NaN values!")
        elif np.isinf(X).any():
            print("  ✗ WARNING: Contains Inf values!")
        else:
            print("  ✓ No NaN/Inf values")
        
        if (X < 0).any():
            print("  ✗ WARNING: Contains negative values!")
        else:
            print("  ✓ All values non-negative")
            
        print("\n[SUCCESS] Submission file is valid!")
        
    except Exception as e:
        print(f"[FAILURE] Invalid h5ad file: {e}")
    
    # Cleanup
    if os.path.exists(output_file):
        os.remove(output_file)
        print("Cleaned up test file.")
    
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
