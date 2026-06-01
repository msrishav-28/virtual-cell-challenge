"""
Data contracts and perturbation-held-out split helpers for VCC workflows.

These helpers are intentionally small and strict. They make leakage-sensitive
assumptions explicit before training, evaluation, or submission code runs.
"""

import csv
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np


DEFAULT_PERT_COL = "target_gene"
DEFAULT_CONTROL_COL = None
DEFAULT_CONTROL_LABEL = "non-targeting"


class DataContractError(ValueError):
    """Raised when an AnnData object does not satisfy the expected VCC schema."""


@dataclass(frozen=True)
class PerturbationSplit:
    """A perturbation-held-out split with a train-only perturbation vocabulary."""

    train_perturbations: Tuple[str, ...]
    val_perturbations: Tuple[str, ...]
    train_pert_to_id: Dict[str, int]
    control_label: str = DEFAULT_CONTROL_LABEL

    @property
    def all_perturbations(self) -> Tuple[str, ...]:
        return tuple(sorted(set(self.train_perturbations) | set(self.val_perturbations)))

    @property
    def global_pert_to_id(self) -> Dict[str, int]:
        """
        Backwards-compatible name for the shared DataLoader mapping.

        The mapping is intentionally train-only. Held-out perturbations resolve
        to the reserved unknown ID in datasets and models.
        """
        return self.train_pert_to_id

    def to_dict(self) -> dict:
        return {
            "train_perturbations": list(self.train_perturbations),
            "val_perturbations": list(self.val_perturbations),
            "all_perturbations": list(self.all_perturbations),
            "train_pert_to_id": dict(self.train_pert_to_id),
            "unknown_perturbation_id": len(self.train_pert_to_id),
            "control_label": self.control_label,
        }


def read_name_list(path: str, *, column: Optional[str] = None) -> List[str]:
    """Read names from a one-column file or a CSV column, preserving order."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    rows = [row for row in rows if row and any(cell.strip() for cell in row)]
    if not rows:
        raise DataContractError(f"No names found in {path}")

    if all(len(row) == 1 for row in rows):
        first = rows[0][0].strip().lower()
        skip_first = first in {"name", "gene", "gene_name", "target_gene", "perturbation"}
        names = [row[0].strip() for row in rows[1 if skip_first else 0:] if row[0].strip()]
    else:
        header = [cell.strip() for cell in rows[0]]
        candidates = [column] if column else ["target_gene", "gene_name", "gene", "perturbation", "name"]
        selected = next((name for name in candidates if name in header), None)
        if selected is None:
            raise DataContractError(
                f"Could not find a name column in {path}; expected one of {candidates}"
            )
        idx = header.index(selected)
        names = [row[idx].strip() for row in rows[1:] if len(row) > idx and row[idx].strip()]
    if not names:
        raise DataContractError(f"No names found in {path}")
    return names


def read_name_count_map(
    path: str,
    *,
    name_column: str = "target_gene",
    count_column: str = "n_cells",
) -> Dict[str, int]:
    """Read optional per-name cell counts from a CSV metadata file."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    rows = [row for row in rows if row and any(cell.strip() for cell in row)]
    if not rows or all(len(row) == 1 for row in rows):
        return {}

    header = [cell.strip() for cell in rows[0]]
    if name_column not in header or count_column not in header:
        return {}
    name_idx = header.index(name_column)
    count_idx = header.index(count_column)

    counts: Dict[str, int] = {}
    for row in rows[1:]:
        if len(row) <= max(name_idx, count_idx):
            continue
        name = row[name_idx].strip()
        count_raw = row[count_idx].strip()
        if not name or not count_raw:
            continue
        try:
            count = int(float(count_raw))
        except ValueError as exc:
            raise DataContractError(
                f"Invalid {count_column!r} value for {name!r} in {path}: {count_raw!r}"
            ) from exc
        if count <= 0:
            raise DataContractError(
                f"Invalid non-positive {count_column!r} for {name!r} in {path}: {count}"
            )
        counts[name] = count
    return counts


def perturbation_labels(
    adata: ad.AnnData,
    *,
    pert_col: str = DEFAULT_PERT_COL,
) -> np.ndarray:
    """Return perturbation labels as strings after checking the obs column exists."""
    if pert_col not in adata.obs.columns:
        raise DataContractError(f"Missing obs column: {pert_col}")
    raw = adata.obs[pert_col]
    if raw.isna().any():
        raise DataContractError(f"obs[{pert_col!r}] contains null perturbation labels")
    return raw.astype(str).to_numpy()


def control_mask_from_obs(
    obs,
    *,
    pert_col: str = DEFAULT_PERT_COL,
    control_col: Optional[str] = DEFAULT_CONTROL_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
) -> np.ndarray:
    """
    Return a boolean control-cell mask using official VCC semantics by default.

    Official support-pack files identify controls by
    ``obs[target_gene] == "non-targeting"``. Older local experiments used an
    ``is_control`` boolean column; callers can still pass that column name for
    compatibility.
    """
    if pert_col not in obs.columns:
        raise DataContractError(f"Missing obs column: {pert_col}")
    labels = obs[pert_col].astype(str)
    if control_col and control_col in obs.columns:
        return np.asarray(obs[control_col].to_numpy(), dtype=bool)
    return np.asarray(labels.to_numpy() == str(control_label), dtype=bool)


def control_mask_for_anndata(
    adata: ad.AnnData,
    *,
    pert_col: str = DEFAULT_PERT_COL,
    control_col: Optional[str] = DEFAULT_CONTROL_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
) -> np.ndarray:
    """Return a boolean control-cell mask for an AnnData object."""
    return control_mask_from_obs(
        adata.obs,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )


def validate_anndata_contract(
    adata: ad.AnnData,
    *,
    pert_col: str = DEFAULT_PERT_COL,
    control_col: Optional[str] = DEFAULT_CONTROL_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
    expected_gene_names: Optional[Sequence[str]] = None,
    require_control_col: bool = False,
    require_controls: bool = True,
    require_perturbations: bool = True,
) -> None:
    """Fail fast when required VCC AnnData fields or gene order are missing."""
    if adata.n_obs == 0:
        raise DataContractError("AnnData has no cells")
    if adata.n_vars == 0:
        raise DataContractError("AnnData has no genes")
    if pert_col not in adata.obs.columns:
        raise DataContractError(f"Missing obs column: {pert_col}")
    if require_control_col and (not control_col or control_col not in adata.obs.columns):
        raise DataContractError(f"Missing obs column: {control_col}")
    if not adata.var_names.is_unique:
        raise DataContractError("adata.var_names must be unique and ordered")

    pert_values = adata.obs[pert_col].astype(str)

    if require_controls:
        control_mask = control_mask_for_anndata(
            adata,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )
        has_control = bool(control_mask.any())
        if not has_control:
            raise DataContractError(
                f"No control cells found via {control_col!r} or label {control_label!r}"
            )

    if require_perturbations:
        non_control = [p for p in sorted(pert_values.unique()) if p != control_label]
        if not non_control:
            raise DataContractError("No non-control perturbations found")

    if expected_gene_names is not None:
        observed = list(map(str, adata.var_names))
        expected = list(map(str, expected_gene_names))
        if observed != expected:
            if len(observed) != len(expected):
                detail = f"length mismatch observed={len(observed)} expected={len(expected)}"
            else:
                first_bad = next(
                    (i for i, (a, b) in enumerate(zip(observed, expected)) if a != b),
                    None,
                )
                detail = f"first mismatch at index {first_bad}: {observed[first_bad]!r} != {expected[first_bad]!r}"
            raise DataContractError(f"Gene list/order mismatch: {detail}")


def make_perturbation_split(
    adata: ad.AnnData,
    *,
    val_split: float = 0.2,
    seed: int = 42,
    pert_col: str = DEFAULT_PERT_COL,
    control_col: Optional[str] = DEFAULT_CONTROL_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
) -> PerturbationSplit:
    """Create a deterministic held-out perturbation split."""
    validate_anndata_contract(
        adata,
        pert_col=pert_col,
        control_col=control_col,
        control_label=control_label,
    )
    if not 0 < val_split < 1:
        raise DataContractError("val_split must be between 0 and 1")

    all_perts = adata.obs[pert_col].astype(str).unique()
    non_control = sorted([p for p in all_perts if p != control_label])
    if len(non_control) < 2:
        raise DataContractError("At least two non-control perturbations are required")

    rng = np.random.RandomState(seed)
    shuffled = list(non_control)
    rng.shuffle(shuffled)

    n_val = max(1, int(len(shuffled) * val_split))
    if n_val >= len(shuffled):
        n_val = len(shuffled) - 1

    val_perts = tuple(sorted(shuffled[:n_val]))
    train_perts = tuple(sorted(shuffled[n_val:]))
    train_pert_to_id = {name: i for i, name in enumerate(train_perts)}

    return PerturbationSplit(
        train_perturbations=train_perts,
        val_perturbations=val_perts,
        train_pert_to_id=train_pert_to_id,
        control_label=control_label,
    )


def mask_for_perturbations(
    adata: ad.AnnData,
    perturbations: Iterable[str],
    *,
    include_control: bool = True,
    pert_col: str = DEFAULT_PERT_COL,
    control_col: Optional[str] = DEFAULT_CONTROL_COL,
    control_label: str = DEFAULT_CONTROL_LABEL,
) -> np.ndarray:
    """Return a boolean mask for selected perturbations plus optional controls."""
    labels = adata.obs[pert_col].astype(str)
    mask = labels.isin(list(perturbations)).values
    if include_control:
        mask = mask | control_mask_for_anndata(
            adata,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )
    return np.asarray(mask, dtype=bool)


def assert_no_split_overlap(split: PerturbationSplit) -> None:
    """Ensure train and validation perturbation labels are disjoint."""
    overlap = set(split.train_perturbations) & set(split.val_perturbations)
    if overlap:
        raise DataContractError(
            f"Train/validation perturbation overlap detected: {sorted(overlap)}"
        )
