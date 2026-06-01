"""Training exports loaded lazily so CLI discovery stays lightweight."""

from importlib import import_module


_EXPORTS = {
    "ContrastiveLoss": ("src.training.loss", "ContrastiveLoss"),
    "TripletPerturbationLoss": ("src.training.loss", "TripletPerturbationLoss"),
    "CompositeLoss": ("src.training.loss", "CompositeLoss"),
    "DifferentialExpressionLoss": ("src.training.loss", "DifferentialExpressionLoss"),
    "WMSELoss": ("src.training.loss", "WMSELoss"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = _EXPORTS[name]
    value = getattr(import_module(module_name), attr)
    globals()[name] = value
    return value
