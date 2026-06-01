"""
Statistical baseline models for the Virtual Cell Challenge.

These baselines establish the performance floor. Any deep learning model
must beat these to justify its complexity.

Models:
    1. CellMeanBaseline: Global mean expression (absolute floor)
    2. PerturbationSpecificBaseline: Per-perturbation mean effect
    3. KNNPerturbationPredictor: KNN in external feature space (3rd place insight)
    4. LinearRegressionBaseline: Ridge regression on perturbation features
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
import anndata as ad
from typing import Dict, List, Optional

from src.data.contracts import (
    DEFAULT_CONTROL_COL,
    DEFAULT_CONTROL_LABEL,
    DEFAULT_PERT_COL,
    control_mask_for_anndata,
)


def _matrix_rows_to_dense_float32(matrix, rows) -> np.ndarray:
    chunk = matrix[rows]
    if hasattr(chunk, "toarray"):
        chunk = chunk.toarray()
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _mean_rows(matrix, rows: np.ndarray, n_vars: int, *, chunk_size: int = 512) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        raise ValueError("Cannot compute a mean over zero rows")
    total = np.zeros(n_vars, dtype=np.float64)
    for start in range(0, rows.size, chunk_size):
        chunk = _matrix_rows_to_dense_float32(matrix, rows[start:start + chunk_size])
        total += chunk.sum(axis=0, dtype=np.float64)
    return (total / rows.size).astype(np.float32)


class CellMeanBaseline:
    """
    Predict mean expression across all training cells.
    Acts as the absolute floor for performance.
    """
    
    def __init__(self):
        self.mean_expression = None
    
    def fit(self, train_data: ad.AnnData):
        """Compute mean expression of all training data."""
        print("Fitting CellMeanBaseline...")
        rows = np.arange(train_data.n_obs)
        self.mean_expression = _mean_rows(train_data.X, rows, train_data.n_vars)
        print(f"  Mean expression range: [{self.mean_expression.min():.3f}, {self.mean_expression.max():.3f}]")
    
    def predict(self, perturbation_ids: List[str], n_cells_per_perturbation: int = 100) -> np.ndarray:
        """Return global mean expression for all perturbations."""
        predictions = []
        for _ in perturbation_ids:
            pred_cells = np.tile(self.mean_expression, (n_cells_per_perturbation, 1))
            predictions.append(pred_cells)
        return np.vstack(predictions)
    
    def predict_delta(self, perturbation_ids: List[str], n_cells_per_perturbation: int = 100) -> np.ndarray:
        """Return zero delta (no change predicted)."""
        n_genes = len(self.mean_expression)
        return np.zeros((len(perturbation_ids) * n_cells_per_perturbation, n_genes))


class PerturbationSpecificBaseline:
    """
    Learn average effect per perturbation type from training data.
    Uses delta learning: effect = mean_perturbed - mean_control.
    
    For unseen perturbations, falls back to the global mean effect.
    """
    
    def __init__(self):
        self.control_mean = None
        self.perturbation_effects = {}
        self.global_mean_effect = None
    
    def fit(self, train_data: ad.AnnData,
            control_label: str = DEFAULT_CONTROL_LABEL,
            pert_col: str = DEFAULT_PERT_COL,
            control_col: Optional[str] = DEFAULT_CONTROL_COL):
        print("Fitting PerturbationSpecificBaseline...")
        
        # Control mean
        control_mask = control_mask_for_anndata(
            train_data,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )
        self.control_mean = _mean_rows(
            train_data.X,
            np.where(control_mask)[0],
            train_data.n_vars,
        )
        
        # Per-perturbation delta effects
        effects = []
        labels = train_data.obs[pert_col].astype(str).to_numpy()
        for pert in sorted(set(labels)):
            if pert == control_label:
                continue

            pert_mean = _mean_rows(
                train_data.X,
                np.where(labels == pert)[0],
                train_data.n_vars,
            )
            
            effect = pert_mean - self.control_mean
            self.perturbation_effects[pert] = effect
            effects.append(effect)
        
        # Global fallback
        if effects:
            self.global_mean_effect = np.mean(effects, axis=0)
        else:
            self.global_mean_effect = np.zeros_like(self.control_mean)
        
        print(f"  Fitted {len(self.perturbation_effects)} perturbation effects")
    
    def predict(self, perturbation_ids: List[str], n_cells_per_perturbation: int = 100) -> np.ndarray:
        """Predict absolute expression."""
        predictions = []
        for pert in perturbation_ids:
            effect = self.perturbation_effects.get(pert, self.global_mean_effect)
            predicted_profile = np.maximum(self.control_mean + effect, 0)
            pred_cells = np.tile(predicted_profile, (n_cells_per_perturbation, 1))
            predictions.append(pred_cells)
        return np.vstack(predictions)
    
    def predict_delta(self, perturbation_ids: List[str], n_cells_per_perturbation: int = 100) -> np.ndarray:
        """Predict delta (change from control)."""
        predictions = []
        for pert in perturbation_ids:
            effect = self.perturbation_effects.get(pert, self.global_mean_effect)
            pred_cells = np.tile(effect, (n_cells_per_perturbation, 1))
            predictions.append(pred_cells)
        return np.vstack(predictions)


class KNNPerturbationPredictor:
    """
    Winning Strategy (3rd Place Insight):
    Predict perturbation effect using K-Nearest Neighbors in an external
    feature space (e.g., gene embeddings, GO term vectors).
    
    The key idea: if two genes have similar functions, knocking them down
    will produce similar cellular responses.
    """
    
    def __init__(self, k: int = 5):
        self.k = k
        self.nn_model = None
        self.perturbation_ids = []
        self.control_mean = None
        self.train_effects = {}
    
    def fit(self, train_data: ad.AnnData, external_features_dict: Dict[str, np.ndarray],
            control_label: str = DEFAULT_CONTROL_LABEL,
            pert_col: str = DEFAULT_PERT_COL,
            control_col: Optional[str] = DEFAULT_CONTROL_COL):
        """
        Args:
            train_data: AnnData with training cells
            external_features_dict: {perturbation_name: feature_vector}
        """
        print("Fitting KNNPerturbationPredictor...")
        
        # Control mean
        control_mask = control_mask_for_anndata(
            train_data,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )
        self.control_mean = _mean_rows(
            train_data.X,
            np.where(control_mask)[0],
            train_data.n_vars,
        )
        
        # Build KNN on external features
        self.perturbation_ids = list(external_features_dict.keys())
        features_matrix = np.array([external_features_dict[p] for p in self.perturbation_ids])
        
        actual_k = min(self.k, len(self.perturbation_ids) - 1)
        if actual_k < 1:
            actual_k = 1
        self.nn_model = NearestNeighbors(n_neighbors=actual_k, metric='cosine')
        self.nn_model.fit(features_matrix)
        
        # Pre-compute training effects
        labels = train_data.obs[pert_col].astype(str).to_numpy()
        for pert in sorted(set(labels)):
            if pert == control_label:
                continue
            pm = _mean_rows(
                train_data.X,
                np.where(labels == pert)[0],
                train_data.n_vars,
            )
            self.train_effects[pert] = pm - self.control_mean
        
        print(f"  KNN fitted with k={actual_k}, {len(self.perturbation_ids)} perturbations")
    
    def predict(self, query_features: np.ndarray, n_cells_per_perturbation: int = 100) -> np.ndarray:
        """
        Args:
            query_features: (n_queries, feature_dim) — features for query perturbations
        """
        if query_features.ndim == 1:
            query_features = query_features.reshape(1, -1)
            
        distances, indices = self.nn_model.kneighbors(query_features)
        
        predictions = []
        for i in range(len(query_features)):
            neighbor_names = [self.perturbation_ids[n] for n in indices[i]]
            
            valid_effects = [self.train_effects[name] 
                           for name in neighbor_names 
                           if name in self.train_effects]
            
            if valid_effects:
                avg_effect = np.mean(valid_effects, axis=0)
            else:
                avg_effect = np.zeros_like(self.control_mean)
            
            pred_profile = np.maximum(self.control_mean + avg_effect, 0)
            pred_cells = np.tile(pred_profile, (n_cells_per_perturbation, 1))
            predictions.append(pred_cells)
        
        return np.vstack(predictions)


class LinearRegressionBaseline:
    """
    Ridge regression baseline: predict delta expression from perturbation features.
    
    Uses perturbation identity (one-hot) or external features as input,
    predicts the gene expression change (delta) for each gene independently.
    """
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = None
        self.control_mean = None
        self.pert_to_idx = {}
    
    def fit(self, train_data: ad.AnnData,
            control_label: str = DEFAULT_CONTROL_LABEL,
            pert_col: str = DEFAULT_PERT_COL,
            control_col: Optional[str] = DEFAULT_CONTROL_COL):
        print("Fitting LinearRegressionBaseline...")
        
        # Control mean
        control_mask = control_mask_for_anndata(
            train_data,
            pert_col=pert_col,
            control_col=control_col,
            control_label=control_label,
        )
        self.control_mean = _mean_rows(
            train_data.X,
            np.where(control_mask)[0],
            train_data.n_vars,
        )
        
        # Build one-hot encoding for perturbations
        labels = train_data.obs[pert_col].astype(str).to_numpy()
        perts = sorted([p for p in set(labels) if p != control_label])
        self.pert_to_idx = {p: i for i, p in enumerate(perts)}
        n_perts = len(perts)
        
        # Collect perturbed cells
        perturbed_rows = np.where(~control_mask)[0]
        X_pert = _matrix_rows_to_dense_float32(train_data.X, perturbed_rows)
        
        # Build feature matrix (one-hot perturbation)
        features = np.zeros((len(perturbed_rows), n_perts), dtype=np.float32)
        for i, pert in enumerate(labels[perturbed_rows]):
            if pert in self.pert_to_idx:
                features[i, self.pert_to_idx[pert]] = 1.0
        
        # Target = delta
        targets = np.array(X_pert) - self.control_mean
        
        # Fit Ridge regression
        self.model = Ridge(alpha=self.alpha)
        self.model.fit(features, targets)
        
        print(f"  Ridge regression fitted: {n_perts} perturbations -> {targets.shape[1]} genes")
    
    def predict(self, perturbation_ids: List[str], n_cells_per_perturbation: int = 100) -> np.ndarray:
        """Predict absolute expression for given perturbations."""
        n_perts_total = len(self.pert_to_idx)
        predictions = []
        
        for pert in perturbation_ids:
            feature = np.zeros((1, n_perts_total), dtype=np.float32)
            if pert in self.pert_to_idx:
                feature[0, self.pert_to_idx[pert]] = 1.0
            
            delta = self.model.predict(feature).flatten()
            predicted = np.maximum(self.control_mean + delta, 0)
            pred_cells = np.tile(predicted, (n_cells_per_perturbation, 1))
            predictions.append(pred_cells)
        
        return np.vstack(predictions)
    
    def predict_delta(self, perturbation_ids: List[str], n_cells_per_perturbation: int = 100) -> np.ndarray:
        """Predict delta expression for given perturbations."""
        n_perts_total = len(self.pert_to_idx)
        predictions = []
        
        for pert in perturbation_ids:
            feature = np.zeros((1, n_perts_total), dtype=np.float32)
            if pert in self.pert_to_idx:
                feature[0, self.pert_to_idx[pert]] = 1.0
            
            delta = self.model.predict(feature).flatten()
            pred_cells = np.tile(delta, (n_cells_per_perturbation, 1))
            predictions.append(pred_cells)
        
        return np.vstack(predictions)
