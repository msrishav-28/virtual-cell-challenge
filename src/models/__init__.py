"""Model exports loaded lazily to avoid importing Torch for baseline-only checks."""

from importlib import import_module


_EXPORTS = {
    "CellMeanBaseline": ("src.models.baseline", "CellMeanBaseline"),
    "PerturbationSpecificBaseline": ("src.models.baseline", "PerturbationSpecificBaseline"),
    "KNNPerturbationPredictor": ("src.models.baseline", "KNNPerturbationPredictor"),
    "LinearRegressionBaseline": ("src.models.baseline", "LinearRegressionBaseline"),
    "PerturbationTransformer": ("src.models.transformer", "PerturbationTransformer"),
    "BiologicalGNN": ("src.models.gnn", "BiologicalGNN"),
    "FoundationModelAdapter": ("src.models.foundation_adapter", "FoundationModelAdapter"),
    "EnsemblePredictor": ("src.models.ensemble", "EnsemblePredictor"),
    "NumpyEnsemble": ("src.models.ensemble", "NumpyEnsemble"),
    "HybridPredictionModel": ("src.models.hybrid", "HybridPredictionModel"),
    "HybridModelBuilder": ("src.models.hybrid", "HybridModelBuilder"),
    "PseudobulkMLPConfig": ("src.models.pseudobulk_mlp", "PseudobulkMLPConfig"),
    "PseudobulkResidualMLP": ("src.models.pseudobulk_mlp", "PseudobulkResidualMLP"),
    "build_pseudobulk_mlp_from_checkpoint_config": (
        "src.models.pseudobulk_mlp",
        "build_pseudobulk_mlp_from_checkpoint_config",
    ),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = _EXPORTS[name]
    value = getattr(import_module(module_name), attr)
    globals()[name] = value
    return value
