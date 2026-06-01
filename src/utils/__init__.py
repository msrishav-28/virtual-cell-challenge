"""Utility exports loaded lazily to keep metadata tools lightweight."""

from importlib import import_module


_EXPORTS = {
    "VCCConfig": ("src.utils.config", "VCCConfig"),
    "set_seed": ("src.utils.seed", "set_seed"),
    "build_run_manifest": ("src.utils.manifest", "build_run_manifest"),
    "write_run_manifest": ("src.utils.manifest", "write_run_manifest"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = _EXPORTS[name]
    value = getattr(import_module(module_name), attr)
    globals()[name] = value
    return value
