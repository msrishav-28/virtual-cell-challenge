"""Data utilities with lazy exports to keep lightweight checks cheap."""

from importlib import import_module


_EXPORTS = {
    "generate_mock_anndata": ("src.data.mock_data", "generate_mock_anndata"),
    "PerturbationDataset": ("src.data.dataset", "PerturbationDataset"),
    "DeltaLearningDataset": ("src.data.dataset", "DeltaLearningDataset"),
    "create_dataloaders": ("src.data.dataset", "create_dataloaders"),
    "DataContractError": ("src.data.contracts", "DataContractError"),
    "PerturbationSplit": ("src.data.contracts", "PerturbationSplit"),
    "assert_no_split_overlap": ("src.data.contracts", "assert_no_split_overlap"),
    "control_mask_for_anndata": ("src.data.contracts", "control_mask_for_anndata"),
    "control_mask_from_obs": ("src.data.contracts", "control_mask_from_obs"),
    "make_perturbation_split": ("src.data.contracts", "make_perturbation_split"),
    "mask_for_perturbations": ("src.data.contracts", "mask_for_perturbations"),
    "perturbation_labels": ("src.data.contracts", "perturbation_labels"),
    "read_name_count_map": ("src.data.contracts", "read_name_count_map"),
    "read_name_list": ("src.data.contracts", "read_name_list"),
    "validate_anndata_contract": ("src.data.contracts", "validate_anndata_contract"),
    "build_grn_edges": ("src.data.biological_knowledge", "build_grn_edges"),
    "build_causal_edges": ("src.data.biological_knowledge", "build_causal_edges"),
    "save_grn": ("src.data.biological_knowledge", "save_grn"),
    "load_grn": ("src.data.biological_knowledge", "load_grn"),
    "BiologicalFeatureExtractor": ("src.data.biological_knowledge", "BiologicalFeatureExtractor"),
    "augment_perturbation_data": ("src.data.augmentation", "augment_perturbation_data"),
    "add_gaussian_noise": ("src.data.augmentation", "add_gaussian_noise"),
    "mixup_cells": ("src.data.augmentation", "mixup_cells"),
    "interpolate_control_perturbed": ("src.data.augmentation", "interpolate_control_perturbed"),
    "preprocess_vcc_data": ("src.data.preprocessing", "preprocess_vcc_data"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = _EXPORTS[name]
    value = getattr(import_module(module_name), attr)
    globals()[name] = value
    return value
