# Hugging Face Publication Checklist

Do not publish official competition raw data unless the competition terms
explicitly allow redistribution. Publish code, configs, manifests, evaluation
outputs, and permitted derived checkpoints.

## Private First

Create a private model repo before any public release. Include:

- checkpoint shards
- model config
- run manifest
- environment file
- validation Cell-Eval outputs
- leakage-audit notes
- README/model card draft

Use resumable large-folder uploads for large artifacts:

```powershell
hf upload-large-folder <namespace>/<repo> checkpoints/
hf upload-large-folder <namespace>/<repo> results/
```

## Required Evidence Before Public Release

- Local metadata inspector passes on `competition_support_set`.
- At least one official-compatible baseline run exists.
- Cell-Eval outputs are saved with raw aggregate metrics.
- Training manifest records git SHA, package versions, data file sizes, and
  accelerator facts.
- Submission generation is reproducible from checkpoint plus manifest.
- Validation beats the official-compatible baseline cleanly.
- No validation/test perturbations enter training artifacts.

## Model Card Notes

The model card should state:

- VCC CRISPRi perturbation prediction context.
- Data provenance and redistribution limits.
- Intended research use only.
- No clinical-use disclaimer.
- Validation metric table with DES, PDS, MAE, and normalized score when available.
- Known limitations: support-set scope, zero-shot uncertainty, cell-type transfer,
  and dependence on official template/gene order.

## Release Path

1. Internal technical report.
2. Private HF checkpoint and reproducibility package.
3. Public HF model/demo only if terms permit and validation is reproducible.
4. Blog/preprint after ablations, leakage audit, and cloud training manifest exist.
