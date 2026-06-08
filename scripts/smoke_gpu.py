"""Tiny CUDA smoke test for the local RTX 3050 path."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.pseudobulk_mlp import PseudobulkMLPConfig, PseudobulkResidualMLP  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a tiny CUDA forward/backward smoke test")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_genes", type=int, default=18080)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("results/gpu_smoke.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available to PyTorch. Install the CUDA PyTorch wheel in .venv-vcc first."
        )

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    config = PseudobulkMLPConfig(
        n_genes=args.n_genes,
        n_perturbations=4,
        n_cell_types=3,
        n_batches=3,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=0.0,
    )
    model = PseudobulkResidualMLP(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    control = torch.rand(args.batch_size, args.n_genes, device=device)
    target_delta = torch.randn(args.batch_size, args.n_genes, device=device) * 0.01
    pert_id = torch.zeros(args.batch_size, dtype=torch.long, device=device)
    cell_id = torch.zeros(args.batch_size, dtype=torch.long, device=device)
    batch_id = torch.zeros(args.batch_size, dtype=torch.long, device=device)

    optimizer.zero_grad(set_to_none=True)
    pred_delta = model(control, pert_id, cell_id, batch_id)
    loss = F.mse_loss(pred_delta, target_delta)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)

    props = torch.cuda.get_device_properties(device)
    result = {
        "torch": torch.__version__,
        "cuda_build": getattr(torch.version, "cuda", None),
        "device_name": props.name,
        "device_total_memory_bytes": props.total_memory,
        "batch_size": args.batch_size,
        "n_genes": args.n_genes,
        "loss": float(loss.detach().cpu()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
