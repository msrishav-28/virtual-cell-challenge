"""Residual MLP for pseudobulk VCC perturbation prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class PseudobulkMLPConfig:
    n_genes: int
    n_perturbations: int
    n_cell_types: int
    n_batches: int
    hidden_dim: int = 256
    embedding_dim: int = 128
    dropout: float = 0.1
    pert_feature_dim: int = 0
    output_scale: float = 1.0

    def to_dict(self) -> dict:
        return {
            "model_type": "pseudobulk_mlp",
            "n_genes": int(self.n_genes),
            "n_perturbations": int(self.n_perturbations),
            "model_n_perturbations": int(self.n_perturbations),
            "n_cell_types": int(self.n_cell_types),
            "n_batches": int(self.n_batches),
            "hidden_dim": int(self.hidden_dim),
            "embedding_dim": int(self.embedding_dim),
            "dropout": float(self.dropout),
            "pert_feature_dim": int(self.pert_feature_dim),
            "output_scale": float(self.output_scale),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PseudobulkMLPConfig":
        return cls(
            n_genes=int(data["n_genes"]),
            n_perturbations=int(data.get("model_n_perturbations", data["n_perturbations"])),
            n_cell_types=int(data.get("n_cell_types", 1)),
            n_batches=int(data.get("n_batches", 1)),
            hidden_dim=int(data.get("hidden_dim", 256)),
            embedding_dim=int(data.get("embedding_dim", 128)),
            dropout=float(data.get("dropout", 0.1)),
            pert_feature_dim=int(data.get("pert_feature_dim", 0)),
            output_scale=float(data.get("output_scale", 1.0)),
        )


class PseudobulkResidualMLP(nn.Module):
    """
    Predict pseudobulk perturbation deltas from matched control expression.

    The model keeps one reserved unknown slot in each categorical vocabulary.
    Checkpoint builders should pass `n_* = len(mapping) + 1`.
    """

    def __init__(self, config: PseudobulkMLPConfig):
        super().__init__()
        self.config = config
        e = int(config.embedding_dim)
        h = int(config.hidden_dim)

        self.control_encoder = nn.Sequential(
            nn.LayerNorm(config.n_genes),
            nn.Linear(config.n_genes, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, h),
            nn.GELU(),
        )
        self.pert_embedding = nn.Embedding(config.n_perturbations, e)
        self.cell_type_embedding = nn.Embedding(config.n_cell_types, e)
        self.batch_embedding = nn.Embedding(config.n_batches, e)

        if config.pert_feature_dim > 0:
            self.pert_feature_encoder = nn.Sequential(
                nn.LayerNorm(config.pert_feature_dim),
                nn.Linear(config.pert_feature_dim, e),
                nn.GELU(),
            )
            feature_width = e
        else:
            self.pert_feature_encoder = None
            feature_width = 0

        combined_width = h + (3 * e) + feature_width
        self.decoder = nn.Sequential(
            nn.LayerNorm(combined_width),
            nn.Linear(combined_width, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, config.n_genes),
        )
        self.output_scale = float(config.output_scale)
        self.reset_parameters()

    @property
    def unknown_perturbation_id(self) -> int:
        return int(self.config.n_perturbations) - 1

    @property
    def unknown_cell_type_id(self) -> int:
        return int(self.config.n_cell_types) - 1

    @property
    def unknown_batch_id(self) -> int:
        return int(self.config.n_batches) - 1

    def reset_parameters(self) -> None:
        nn.init.normal_(self.pert_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cell_type_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.batch_embedding.weight, mean=0.0, std=0.02)

    def forward(
        self,
        control_expression: torch.Tensor,
        perturbation_id: torch.Tensor,
        cell_type_id: Optional[torch.Tensor] = None,
        batch_id: Optional[torch.Tensor] = None,
        perturbation_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = control_expression.shape[0]
        device = control_expression.device

        if cell_type_id is None:
            cell_type_id = torch.full(
                (batch_size,),
                self.unknown_cell_type_id,
                dtype=torch.long,
                device=device,
            )
        if batch_id is None:
            batch_id = torch.full(
                (batch_size,),
                self.unknown_batch_id,
                dtype=torch.long,
                device=device,
            )

        parts = [
            self.control_encoder(control_expression),
            self.pert_embedding(perturbation_id),
            self.cell_type_embedding(cell_type_id),
            self.batch_embedding(batch_id),
        ]
        if self.pert_feature_encoder is not None:
            if perturbation_features is None:
                perturbation_features = torch.zeros(
                    batch_size,
                    self.config.pert_feature_dim,
                    dtype=control_expression.dtype,
                    device=device,
                )
            parts.append(self.pert_feature_encoder(perturbation_features))

        return self.decoder(torch.cat(parts, dim=-1)) * self.output_scale


def build_pseudobulk_mlp_from_checkpoint_config(config: dict) -> PseudobulkResidualMLP:
    """Rebuild a pseudobulk MLP from checkpoint config metadata."""
    return PseudobulkResidualMLP(PseudobulkMLPConfig.from_dict(config))
