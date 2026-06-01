# AMD Developer Cloud Runbook

This repo treats the local laptop as an inspection and smoke-test environment.
Full preprocessing, baseline evaluation, and model training should move to AMD
Developer Cloud only after static checks and metadata checks pass locally.

## First VM

Use a single MI300X ROCm/PyTorch quick-start image first. Do not start an 8 GPU
instance until single-GPU data loading, checkpoint resume, validation, and
throughput are stable.

Record environment facts immediately:

```powershell
python --version
python -m pip list
rocm-smi
python - <<'PY'
import torch
print(torch.__version__)
print("cuda api available:", torch.cuda.is_available())
print("hip build:", getattr(torch.version, "hip", None))
print("cuda build:", getattr(torch.version, "cuda", None))
PY
cell-eval --help
```

## Bootstrap

1. Clone the repo.
2. Copy or mount `competition_support_set`.
3. Run metadata-only checks:

```powershell
python scripts/inspect_competition_pack.py --support_dir competition_support_set
python scripts/local_readiness_check.py
python scripts/write_run_manifest.py --output results/cloud_manifest.json --data_path competition_support_set/competition_train.h5 --data_path competition_support_set/competition_val_template.h5ad
```

4. Run tiny loader and baseline smoke tests only after the inspector passes.

## ROCm Compatibility Rules

- `torch.cuda.is_available()` is still the PyTorch API path under ROCm, but logs
  must record `torch.version.hip`.
- Do not rely on `nvidia-smi`.
- Avoid PyG/GNN runs until ROCm-compatible wheels are confirmed.
- Keep AMP optional and validate it on ROCm before using it in real training.
- Start with pseudobulk and residual MLP models before transformer/GNN variants.

## Training Order

1. Official metadata inspection.
2. Tiny CPU/GPU slice smoke test.
3. Official H1 validation baseline with Cell-Eval.
4. Pseudobulk residual baseline.
5. Residual MLP with ESM2 perturbation features.
6. Wider sweeps only after deterministic validation and checkpoint resume work.
7. Multi-GPU only after single-GPU throughput is proven.

## Cost Hygiene

Stop or destroy instances when idle. Sync checkpoints, manifests, configs, and
Cell-Eval outputs to durable storage before shutting down the VM.
