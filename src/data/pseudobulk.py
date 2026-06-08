"""Pseudobulk aggregation utilities for official VCC support-pack data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd

from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    DataContractError,
    control_mask_for_anndata,
    read_name_list,
    validate_anndata_contract,
)


CELL_TYPE_COL = "cell_type"
BATCH_COL = "batch_var"


@dataclass
class PseudobulkTable:
    """Dense pseudobulk examples with labels and provenance metadata."""

    control_expression: np.ndarray
    target_delta: np.ndarray
    target_gene: np.ndarray
    cell_type: np.ndarray
    batch_var: np.ndarray
    source_file: np.ndarray
    n_cells: np.ndarray
    control_scope: np.ndarray
    gene_names: Tuple[str, ...]
    manifest: dict

    @property
    def n_examples(self) -> int:
        return int(self.target_delta.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.target_delta.shape[1])

    def save_npz(self, path: str | Path) -> None:
        """Write a portable cache without pickled Python objects."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            control_expression=self.control_expression.astype(np.float32, copy=False),
            target_delta=self.target_delta.astype(np.float32, copy=False),
            target_gene=self.target_gene.astype(str),
            cell_type=self.cell_type.astype(str),
            batch_var=self.batch_var.astype(str),
            source_file=self.source_file.astype(str),
            n_cells=self.n_cells.astype(np.int64, copy=False),
            control_scope=self.control_scope.astype(str),
            gene_names=np.asarray(self.gene_names, dtype=str),
            manifest_json=json.dumps(self.manifest, default=str),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "PseudobulkTable":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                control_expression=data["control_expression"].astype(np.float32),
                target_delta=data["target_delta"].astype(np.float32),
                target_gene=data["target_gene"].astype(str),
                cell_type=data["cell_type"].astype(str),
                batch_var=data["batch_var"].astype(str),
                source_file=data["source_file"].astype(str),
                n_cells=data["n_cells"].astype(np.int64),
                control_scope=data["control_scope"].astype(str),
                gene_names=tuple(map(str, data["gene_names"].tolist())),
                manifest=json.loads(str(data["manifest_json"])),
            )


def read_gene_names(path: str | Path) -> list[str]:
    """Read the official gene list preserving order."""
    return read_name_list(str(path))


def read_non_control_targets(
    path: str | Path,
    *,
    pert_col: str = DEFAULT_PERT_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
) -> list[str]:
    """Read sorted non-control perturbation labels from an AnnData file."""
    adata = ad.read_h5ad(path, backed="r")
    try:
        labels = adata.obs[pert_col].astype(str)
        return sorted([p for p in labels.unique() if p != control_label])
    finally:
        close_backed(adata)


def close_backed(adata: ad.AnnData) -> None:
    """Close a backed AnnData file if it has an open file handle."""
    file_obj = getattr(adata, "file", None)
    if file_obj is not None:
        try:
            file_obj.close()
        except Exception:
            pass


def matrix_rows_to_dense_float32(matrix, rows: Sequence[int]) -> np.ndarray:
    """Read selected rows as a 2D float32 array."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        raise ValueError("Cannot read zero rows")
    rows = np.sort(rows)
    chunk = matrix[rows]
    if hasattr(chunk, "toarray"):
        chunk = chunk.toarray()
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def sample_rows(
    rows: Sequence[int],
    *,
    limit: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Return sorted rows, optionally sampling without replacement."""
    arr = np.asarray(rows, dtype=np.int64)
    if limit is not None and limit > 0 and arr.size > limit:
        if rng is None:
            rng = np.random.default_rng(0)
        arr = rng.choice(arr, size=int(limit), replace=False)
    return np.sort(arr)


def mean_rows(
    matrix,
    rows: Sequence[int],
    n_vars: int,
    *,
    chunk_size: int = 256,
    max_rows: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Compute a row mean in chunks without materializing the whole selection."""
    selected = sample_rows(rows, limit=max_rows, rng=rng)
    if selected.size == 0:
        raise ValueError("Cannot compute a mean over zero rows")

    total = np.zeros(int(n_vars), dtype=np.float64)
    for start in range(0, selected.size, int(chunk_size)):
        chunk_rows = selected[start:start + int(chunk_size)]
        chunk = matrix_rows_to_dense_float32(matrix, chunk_rows)
        total += chunk.sum(axis=0, dtype=np.float64)
    return (total / float(selected.size)).astype(np.float32)


def _group_rows(obs: pd.DataFrame, rows: np.ndarray, columns: Sequence[str]) -> Dict[Tuple[str, ...], np.ndarray]:
    """Group absolute row indexes by obs columns."""
    if rows.size == 0:
        return {}
    frame = obs.iloc[rows][list(columns)].copy()
    frame["_row"] = rows
    groups: Dict[Tuple[str, ...], np.ndarray] = {}
    group_key = list(columns)
    for key, sub in frame.groupby(group_key, sort=True, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        groups[tuple(map(str, key))] = sub["_row"].to_numpy(dtype=np.int64)
    return groups


def _control_rows_for_context(
    *,
    cell_type: str,
    batch_var: str,
    control_by_cell_batch: Dict[Tuple[str, str], np.ndarray],
    control_by_cell: Dict[Tuple[str], np.ndarray],
    all_control_rows: np.ndarray,
) -> tuple[np.ndarray, str]:
    exact = control_by_cell_batch.get((cell_type, batch_var))
    if exact is not None and exact.size:
        return exact, "cell_type+batch_var"
    by_cell = control_by_cell.get((cell_type,))
    if by_cell is not None and by_cell.size:
        return by_cell, "cell_type"
    return all_control_rows, "global"


def _empty_table(gene_names: Sequence[str], manifest: dict) -> PseudobulkTable:
    n_genes = len(gene_names)
    return PseudobulkTable(
        control_expression=np.empty((0, n_genes), dtype=np.float32),
        target_delta=np.empty((0, n_genes), dtype=np.float32),
        target_gene=np.asarray([], dtype=str),
        cell_type=np.asarray([], dtype=str),
        batch_var=np.asarray([], dtype=str),
        source_file=np.asarray([], dtype=str),
        n_cells=np.asarray([], dtype=np.int64),
        control_scope=np.asarray([], dtype=str),
        gene_names=tuple(map(str, gene_names)),
        manifest=manifest,
    )


def build_pseudobulk_table(
    data_paths: Iterable[str | Path],
    *,
    expected_gene_names: Sequence[str],
    heldout_targets: Iterable[str] = (),
    pert_col: str = DEFAULT_PERT_COL,
    control_col: Optional[str] = DEFAULT_CONTROL_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
    cell_type_col: str = CELL_TYPE_COL,
    batch_col: str = BATCH_COL,
    chunk_size: int = 256,
    max_rows_per_group: Optional[int] = None,
    max_control_rows_per_group: Optional[int] = None,
    max_targets: Optional[int] = None,
    max_groups_per_target: Optional[int] = None,
    max_groups: Optional[int] = None,
    seed: int = 42,
) -> PseudobulkTable:
    """
    Build pseudobulk delta examples from official AnnData/HDF5 files.

    Each example represents one `(source_file, cell_type, batch_var, target_gene)`
    perturbed group and uses matched controls from the same cell type and batch
    when available.
    """
    rng = np.random.default_rng(seed)
    heldout = {str(v) for v in heldout_targets if str(v) != control_label}
    gene_names = tuple(map(str, expected_gene_names))
    data_paths = [Path(p) for p in data_paths]

    controls = []
    deltas = []
    target_labels = []
    cell_labels = []
    batch_labels = []
    source_labels = []
    n_cells = []
    control_scopes = []
    examples_by_target: Dict[str, int] = {}

    manifest = {
        "data_paths": [str(p) for p in data_paths],
        "heldout_targets": sorted(heldout),
        "pert_col": pert_col,
        "control_label": control_label,
        "cell_type_col": cell_type_col,
        "batch_col": batch_col,
        "chunk_size": int(chunk_size),
        "max_rows_per_group": max_rows_per_group,
        "max_control_rows_per_group": max_control_rows_per_group,
        "max_targets": max_targets,
        "max_groups_per_target": max_groups_per_target,
        "max_groups": max_groups,
        "seed": int(seed),
        "files": [],
    }

    for path in data_paths:
        if max_groups is not None and len(deltas) >= max_groups:
            break
        adata = ad.read_h5ad(path, backed="r")
        try:
            validate_anndata_contract(
                adata,
                pert_col=pert_col,
                control_col=control_col,
                control_label=control_label,
                expected_gene_names=gene_names,
            )
            for col in (cell_type_col, batch_col):
                if col not in adata.obs.columns:
                    raise DataContractError(f"{path} missing obs column: {col}")

            labels = adata.obs[pert_col].astype(str).to_numpy()
            control_mask = control_mask_for_anndata(
                adata,
                pert_col=pert_col,
                control_col=control_col,
                control_label=control_label,
            )
            control_rows = np.where(control_mask)[0]
            pert_rows = np.where(~control_mask)[0]
            allowed_targets = sorted(set(labels[pert_rows]) - heldout - {control_label})
            if max_targets is not None and max_targets > 0:
                allowed_targets = allowed_targets[: int(max_targets)]
                pert_rows = pert_rows[np.isin(labels[pert_rows], allowed_targets)]

            control_by_cell_batch = _group_rows(
                adata.obs,
                control_rows,
                (cell_type_col, batch_col),
            )
            control_by_cell = _group_rows(adata.obs, control_rows, (cell_type_col,))
            pert_groups = _group_rows(
                adata.obs,
                pert_rows,
                (pert_col, cell_type_col, batch_col),
            )

            file_manifest = {
                "path": str(path),
                "shape": [int(adata.n_obs), int(adata.n_vars)],
                "n_control_rows": int(control_rows.size),
                "n_perturbed_rows": int(pert_rows.size),
                "n_candidate_groups": int(len(pert_groups)),
                "n_examples_added": 0,
            }

            for (target, cell_type, batch_var), rows in pert_groups.items():
                if max_groups is not None and len(deltas) >= max_groups:
                    break
                if target in heldout or target == control_label:
                    continue
                if max_groups_per_target is not None:
                    current = examples_by_target.get(target, 0)
                    if current >= int(max_groups_per_target):
                        continue

                ctrl_rows, scope = _control_rows_for_context(
                    cell_type=cell_type,
                    batch_var=batch_var,
                    control_by_cell_batch=control_by_cell_batch,
                    control_by_cell=control_by_cell,
                    all_control_rows=control_rows,
                )
                if ctrl_rows.size == 0:
                    raise DataContractError(f"No controls available in {path}")

                pert_mean = mean_rows(
                    adata.X,
                    rows,
                    adata.n_vars,
                    chunk_size=chunk_size,
                    max_rows=max_rows_per_group,
                    rng=rng,
                )
                ctrl_mean = mean_rows(
                    adata.X,
                    ctrl_rows,
                    adata.n_vars,
                    chunk_size=chunk_size,
                    max_rows=max_control_rows_per_group,
                    rng=rng,
                )

                controls.append(ctrl_mean)
                deltas.append(pert_mean - ctrl_mean)
                target_labels.append(target)
                cell_labels.append(cell_type)
                batch_labels.append(batch_var)
                source_labels.append(path.name)
                n_cells.append(int(min(len(rows), max_rows_per_group or len(rows))))
                control_scopes.append(scope)
                examples_by_target[target] = examples_by_target.get(target, 0) + 1
                file_manifest["n_examples_added"] += 1

            manifest["files"].append(file_manifest)
        finally:
            close_backed(adata)

    manifest["n_examples"] = int(len(deltas))
    manifest["n_genes"] = int(len(gene_names))
    manifest["targets"] = sorted(examples_by_target)
    manifest["examples_by_target"] = dict(sorted(examples_by_target.items()))

    if not deltas:
        return _empty_table(gene_names, manifest)

    return PseudobulkTable(
        control_expression=np.vstack(controls).astype(np.float32, copy=False),
        target_delta=np.vstack(deltas).astype(np.float32, copy=False),
        target_gene=np.asarray(target_labels, dtype=str),
        cell_type=np.asarray(cell_labels, dtype=str),
        batch_var=np.asarray(batch_labels, dtype=str),
        source_file=np.asarray(source_labels, dtype=str),
        n_cells=np.asarray(n_cells, dtype=np.int64),
        control_scope=np.asarray(control_scopes, dtype=str),
        gene_names=gene_names,
        manifest=manifest,
    )


def split_indices_by_target(
    targets: Sequence[str],
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create train/validation indices with held-out target labels."""
    targets = np.asarray(targets, dtype=str)
    unique = sorted(set(targets))
    if len(unique) < 2:
        idx = np.arange(targets.size)
        return idx, idx[:0], []

    rng = np.random.default_rng(seed)
    shuffled = np.asarray(unique, dtype=str)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * float(val_fraction))))
    if n_val >= len(shuffled):
        n_val = len(shuffled) - 1
    val_targets = sorted(map(str, shuffled[:n_val]))
    val_set = set(val_targets)
    val_idx = np.where(np.isin(targets, list(val_set)))[0]
    train_idx = np.where(~np.isin(targets, list(val_set)))[0]
    return train_idx.astype(np.int64), val_idx.astype(np.int64), val_targets


def build_id_map(values: Sequence[str]) -> Dict[str, int]:
    """Build a stable string-to-id map."""
    return {value: idx for idx, value in enumerate(sorted(set(map(str, values))))}
