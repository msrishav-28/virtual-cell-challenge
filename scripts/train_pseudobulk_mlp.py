"""Train a memory-safe pseudobulk residual MLP for VCC data."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import anndata as ad
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.pseudobulk import (  # noqa: E402
    PseudobulkTable,
    build_id_map,
    build_pseudobulk_table,
    close_backed,
    matrix_rows_to_dense_float32,
    read_gene_names,
    read_non_control_targets,
    split_indices_by_target,
)
from src.data.contracts import (  # noqa: E402
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
    validate_anndata_contract,
)
from src.evaluation.metrics import evaluate_perturbations  # noqa: E402
from src.models.pseudobulk_mlp import PseudobulkMLPConfig, PseudobulkResidualMLP  # noqa: E402
from src.utils.manifest import build_run_manifest, write_run_manifest  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


SUPPORT_TRAIN_FILES = ["k562_gwps.h5", "k562.h5", "rpe1.h5", "jurkat.h5"]


class PseudobulkTorchDataset(Dataset):
    """Torch dataset wrapping a PseudobulkTable and explicit row indices."""

    def __init__(
        self,
        table: PseudobulkTable,
        indices: np.ndarray,
        *,
        pert_to_id: dict[str, int],
        cell_type_to_id: dict[str, int],
        batch_to_id: dict[str, int],
        perturbation_features: Optional[np.ndarray] = None,
    ):
        self.table = table
        self.indices = np.asarray(indices, dtype=np.int64)
        self.pert_to_id = pert_to_id
        self.cell_type_to_id = cell_type_to_id
        self.batch_to_id = batch_to_id
        self.perturbation_features = perturbation_features

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int):
        row = int(self.indices[item])
        pert = str(self.table.target_gene[row])
        cell = str(self.table.cell_type[row])
        batch = str(self.table.batch_var[row])
        unknown_pert = len(self.pert_to_id)
        unknown_cell = len(self.cell_type_to_id)
        unknown_batch = len(self.batch_to_id)
        pert_id = int(self.pert_to_id.get(pert, unknown_pert))
        payload = {
            "control": torch.tensor(self.table.control_expression[row], dtype=torch.float32),
            "delta": torch.tensor(self.table.target_delta[row], dtype=torch.float32),
            "pert_id": torch.tensor(pert_id, dtype=torch.long),
            "cell_type_id": torch.tensor(self.cell_type_to_id.get(cell, unknown_cell), dtype=torch.long),
            "batch_id": torch.tensor(self.batch_to_id.get(batch, unknown_batch), dtype=torch.long),
        }
        if self.perturbation_features is not None:
            payload["perturbation_features"] = torch.tensor(
                self.perturbation_features[pert_id],
                dtype=torch.float32,
            )
        return payload


def _git_sha(project_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _loader(
    table: PseudobulkTable,
    indices: np.ndarray,
    *,
    pert_to_id: dict[str, int],
    cell_type_to_id: dict[str, int],
    batch_to_id: dict[str, int],
    perturbation_features: Optional[np.ndarray],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = PseudobulkTorchDataset(
        table,
        indices,
        pert_to_id=pert_to_id,
        cell_type_to_id=cell_type_to_id,
        batch_to_id=batch_to_id,
        perturbation_features=perturbation_features,
    )
    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=bool(torch.cuda.is_available()),
    )


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) for key, value in batch.items()}


def _forward_loss(model: PseudobulkResidualMLP, batch: dict) -> torch.Tensor:
    pred_delta = model(
        batch["control"],
        batch["pert_id"],
        batch["cell_type_id"],
        batch["batch_id"],
        batch.get("perturbation_features"),
    )
    return 0.5 * F.mse_loss(pred_delta, batch["delta"]) + 0.5 * F.l1_loss(pred_delta, batch["delta"])


def train_one_epoch(model, loader, optimizer, device: torch.device) -> float:
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        batch = _batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = _forward_loss(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += float(loss.detach().cpu()) * int(batch["control"].shape[0])
        n += int(batch["control"].shape[0])
    return total / max(n, 1)


def eval_loss(model, loader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = _batch_to_device(batch, device)
            loss = _forward_loss(model, batch)
            total += float(loss.detach().cpu()) * int(batch["control"].shape[0])
            n += int(batch["control"].shape[0])
    return total / max(n, 1)


def load_esm2_feature_matrix(
    path: Optional[Path],
    pert_to_id: dict[str, int],
    *,
    min_coverage: float,
) -> tuple[Optional[np.ndarray], dict]:
    """Load optional perturbation feature vectors aligned to train IDs."""
    if path is None:
        return None, {"enabled": False}
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise ValueError("ESM2 perturbation feature file must load as a dict")
    normalized = {str(k).upper(): v for k, v in data.items()}
    first = next(iter(normalized.values()))
    first_arr = np.asarray(first.detach().cpu() if torch.is_tensor(first) else first, dtype=np.float32).reshape(-1)
    features = np.zeros((len(pert_to_id) + 1, first_arr.size), dtype=np.float32)
    matched = 0
    missing = []
    for pert, idx in pert_to_id.items():
        raw = normalized.get(str(pert).upper())
        if raw is None:
            missing.append(pert)
            continue
        arr = np.asarray(raw.detach().cpu() if torch.is_tensor(raw) else raw, dtype=np.float32).reshape(-1)
        if arr.size != first_arr.size:
            raise ValueError(f"ESM2 feature dimension mismatch for {pert!r}")
        features[idx] = arr
        matched += 1
    coverage = matched / max(len(pert_to_id), 1)
    manifest = {
        "enabled": True,
        "path": str(path),
        "dim": int(first_arr.size),
        "matched": int(matched),
        "total": int(len(pert_to_id)),
        "coverage": float(coverage),
        "missing_preview": missing[:10],
    }
    if coverage < float(min_coverage):
        raise ValueError(
            f"ESM2 coverage {coverage:.3f} is below required {float(min_coverage):.3f}"
        )
    return features, manifest


def _map(values: np.ndarray, mapping: dict[str, int]) -> np.ndarray:
    unknown = len(mapping)
    return np.asarray([mapping.get(str(v), unknown) for v in values], dtype=np.int64)


def _predict_for_validation_slice(
    model: PseudobulkResidualMLP,
    val: ad.AnnData,
    *,
    train_control_mean: np.ndarray,
    targets: list[str],
    pert_to_id: dict[str, int],
    cell_type_to_id: dict[str, int],
    batch_to_id: dict[str, int],
    perturbation_features: Optional[np.ndarray],
    max_cells_per_target: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = val.obs[DEFAULT_PERT_COL].astype(str).to_numpy()
    cell_types = val.obs["cell_type"].astype(str).to_numpy()
    batches = val.obs["batch_var"].astype(str).to_numpy()
    pred_dict = {}
    gt_dict = {}
    model.eval()
    with torch.no_grad():
        for target in targets:
            rows = np.where(labels == target)[0]
            if rows.size > int(max_cells_per_target):
                rows = rng.choice(rows, size=int(max_cells_per_target), replace=False)
            rows = np.sort(rows)
            if rows.size == 0:
                raise ValueError(f"No validation rows for {target!r}")
            control = np.tile(train_control_mean.reshape(1, -1), (rows.size, 1)).astype(np.float32)
            pert_ids = np.asarray(
                [pert_to_id.get(target, len(pert_to_id))] * rows.size,
                dtype=np.int64,
            )
            batch = {
                "control": torch.tensor(control, dtype=torch.float32, device=device),
                "pert_id": torch.tensor(pert_ids, dtype=torch.long, device=device),
                "cell_type_id": torch.tensor(_map(cell_types[rows], cell_type_to_id), dtype=torch.long, device=device),
                "batch_id": torch.tensor(_map(batches[rows], batch_to_id), dtype=torch.long, device=device),
            }
            if perturbation_features is not None:
                batch["perturbation_features"] = torch.tensor(
                    perturbation_features[pert_ids],
                    dtype=torch.float32,
                    device=device,
                )
            delta = model(
                batch["control"],
                batch["pert_id"],
                batch["cell_type_id"],
                batch["batch_id"],
                batch.get("perturbation_features"),
            )
            pred_dict[target] = torch.clamp(batch["control"] + delta, min=0).cpu().numpy()
            gt_dict[target] = matrix_rows_to_dense_float32(val.X, rows)

    control_mask = control_mask_for_anndata(val, pert_col=DEFAULT_PERT_COL, control_label=DEFAULT_CONTROL_LABEL)
    control_rows = np.where(control_mask)[0]
    if control_rows.size > 256:
        control_rows = rng.choice(control_rows, size=256, replace=False)
    control_expr = matrix_rows_to_dense_float32(val.X, np.sort(control_rows))
    return pred_dict, gt_dict, control_expr


def save_checkpoint(
    path: Path,
    *,
    model: PseudobulkResidualMLP,
    config: PseudobulkMLPConfig,
    table: PseudobulkTable,
    pert_to_id: dict[str, int],
    cell_type_to_id: dict[str, int],
    batch_to_id: dict[str, int],
    train_files: list[str],
    heldout_targets: list[str],
    internal_val_targets: list[str],
    seed: int,
    epoch: int,
    val_loss: float,
    esm2_manifest: dict,
    project_root: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_dict(),
            "pert_to_id": dict(pert_to_id),
            "cell_type_to_id": dict(cell_type_to_id),
            "batch_to_id": dict(batch_to_id),
            "gene_names": list(table.gene_names),
            "feature_gene_names": list(table.gene_names),
            "output_gene_names": list(table.gene_names),
            "train_files": list(train_files),
            "held_out_targets": list(heldout_targets),
            "internal_val_targets": list(internal_val_targets),
            "seed": int(seed),
            "epoch": int(epoch),
            "val_loss": float(val_loss),
            "git_sha": _git_sha(project_root),
            "pseudobulk_manifest": dict(table.manifest),
            "esm2_manifest": dict(esm2_manifest),
        },
        path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train pseudobulk residual MLP")
    parser.add_argument("--support_dir", type=Path, default=Path("competition_support_set"))
    parser.add_argument("--train_files", nargs="*", default=["competition_train.h5"])
    parser.add_argument("--include_support", action="store_true",
                        help="Also train on k562/rpe1/jurkat support files; hepg2 remains held out")
    parser.add_argument("--cache_path", type=Path, default=None)
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_pseudobulk_mlp.pt"))
    parser.add_argument("--results_output", type=Path, default=Path("results/pseudobulk_mlp_smoke_eval.json"))
    parser.add_argument("--manifest_output", type=Path, default=Path("results/pseudobulk_mlp_manifest.json"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max_targets", type=int, default=None)
    parser.add_argument("--max_groups_per_target", type=int, default=None)
    parser.add_argument("--max_groups", type=int, default=None)
    parser.add_argument("--max_rows_per_group", type=int, default=None)
    parser.add_argument("--max_control_rows_per_group", type=int, default=None)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--eval_template", type=Path, default=None)
    parser.add_argument("--max_val_targets", type=int, default=2)
    parser.add_argument("--max_cells_per_target", type=int, default=8)
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--esm2_path", type=Path, default=None)
    parser.add_argument("--esm2_min_coverage", type=float, default=0.5)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    set_seed(args.seed)
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[pseudobulk] device={device}")

    gene_names = read_gene_names(args.support_dir / "gene_names.csv")
    heldout_targets = read_non_control_targets(args.support_dir / "competition_val_template.h5ad")
    train_files = list(args.train_files)
    if args.include_support:
        train_files.extend(SUPPORT_TRAIN_FILES)
    train_paths = [args.support_dir / name for name in train_files]

    if args.cache_path and args.cache_path.exists() and not args.rebuild_cache:
        table = PseudobulkTable.load_npz(args.cache_path)
    else:
        table = build_pseudobulk_table(
            train_paths,
            expected_gene_names=gene_names,
            heldout_targets=heldout_targets,
            chunk_size=args.chunk_size,
            max_rows_per_group=args.max_rows_per_group,
            max_control_rows_per_group=args.max_control_rows_per_group,
            max_targets=args.max_targets,
            max_groups_per_target=args.max_groups_per_target,
            max_groups=args.max_groups,
            seed=args.seed,
        )
        if args.cache_path:
            table.save_npz(args.cache_path)
    if table.n_examples < 2:
        raise RuntimeError("Need at least two pseudobulk examples for training")

    train_idx, val_idx, internal_val_targets = split_indices_by_target(
        table.target_gene,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    if val_idx.size == 0:
        raise RuntimeError("Need at least two target genes for held-out internal validation")
    pert_to_id = build_id_map(table.target_gene[train_idx])
    cell_type_to_id = build_id_map(table.cell_type[train_idx])
    batch_to_id = build_id_map(table.batch_var[train_idx])

    perturbation_features, esm2_manifest = load_esm2_feature_matrix(
        args.esm2_path,
        pert_to_id,
        min_coverage=args.esm2_min_coverage,
    )
    pert_feature_dim = 0 if perturbation_features is None else int(perturbation_features.shape[1])

    config = PseudobulkMLPConfig(
        n_genes=table.n_genes,
        n_perturbations=len(pert_to_id) + 1,
        n_cell_types=len(cell_type_to_id) + 1,
        n_batches=len(batch_to_id) + 1,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        pert_feature_dim=pert_feature_dim,
    )
    model = PseudobulkResidualMLP(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = _loader(
        table,
        train_idx,
        pert_to_id=pert_to_id,
        cell_type_to_id=cell_type_to_id,
        batch_to_id=batch_to_id,
        perturbation_features=perturbation_features,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = _loader(
        table,
        val_idx,
        pert_to_id=pert_to_id,
        cell_type_to_id=cell_type_to_id,
        batch_to_id=batch_to_id,
        perturbation_features=perturbation_features,
        batch_size=args.batch_size,
        shuffle=False,
    )

    best_val = float("inf")
    history = []
    for epoch in range(1, int(args.epochs) + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = eval_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[pseudobulk] epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss <= best_val:
            best_val = val_loss
            save_checkpoint(
                args.checkpoint,
                model=model,
                config=config,
                table=table,
                pert_to_id=pert_to_id,
                cell_type_to_id=cell_type_to_id,
                batch_to_id=batch_to_id,
                train_files=[str(p) for p in train_paths],
                heldout_targets=heldout_targets,
                internal_val_targets=internal_val_targets,
                seed=args.seed,
                epoch=epoch,
                val_loss=val_loss,
                esm2_manifest=esm2_manifest,
                project_root=project_root,
            )

    eval_results = None
    eval_template = args.eval_template or (args.support_dir / "competition_val_template.h5ad")
    if not args.skip_eval:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        val = ad.read_h5ad(eval_template, backed="r")
        try:
            validate_anndata_contract(
                val,
                expected_gene_names=table.gene_names,
            )
            eval_targets = sorted(heldout_targets)[: int(args.max_val_targets)]
            train_control_mean = table.control_expression[train_idx].mean(axis=0).astype(np.float32)
            pred_dict, gt_dict, control_expr = _predict_for_validation_slice(
                model,
                val,
                train_control_mean=train_control_mean,
                targets=eval_targets,
                pert_to_id=pert_to_id,
                cell_type_to_id=cell_type_to_id,
                batch_to_id=batch_to_id,
                perturbation_features=perturbation_features,
                max_cells_per_target=args.max_cells_per_target,
                seed=args.seed,
                device=device,
            )
            eval_results = evaluate_perturbations(
                pred_dict,
                gt_dict,
                control_expr,
                gene_names=table.gene_names,
                evaluator="cell_eval",
                allow_approximate=False,
            )
        finally:
            close_backed(val)

    payload = {
        "history": history,
        "best_val_loss": best_val,
        "checkpoint": str(args.checkpoint),
        "n_examples": table.n_examples,
        "n_train_examples": int(train_idx.size),
        "n_internal_val_examples": int(val_idx.size),
        "internal_val_targets": internal_val_targets,
        "heldout_targets_count": len(heldout_targets),
        "config": config.to_dict(),
        "esm2_manifest": esm2_manifest,
        "cell_eval": eval_results,
    }
    args.results_output.parent.mkdir(parents=True, exist_ok=True)
    args.results_output.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")

    manifest = build_run_manifest(
        project_root=project_root,
        data_paths=[str(p) for p in train_paths] + [str(eval_template), str(args.support_dir / "gene_names.csv")],
        config={
            "script": "train_pseudobulk_mlp.py",
            "args": vars(args),
            "n_examples": table.n_examples,
            "train_files": [str(p) for p in train_paths],
        },
    )
    write_run_manifest(args.manifest_output, manifest)
    print(json.dumps(payload, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
