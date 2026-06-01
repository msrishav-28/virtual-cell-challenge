"""
Biological knowledge integration for GNN edge construction.

Provides gene regulatory network (GRN) edges from:
    1. STRING database (protein-protein interactions)
    2. KEGG pathways (metabolic/signaling pathways)
    3. Co-expression networks (computed from training data)
    4. Curated perturbation-target edges (literature-based)

These edges define the graph topology for BiologicalGNN, encoding
which genes directly interact or regulate each other.

Usage:
    edge_index, edge_weights = build_grn_edges(gene_names, sources=["string", "coexpression"])
"""

import os
import json
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict

from src.data.contracts import DEFAULT_CONTROL_LABEL


def load_string_edges(gene_names: List[str],
                      string_file: Optional[str] = None,
                      score_threshold: int = 700) -> Tuple[List[Tuple[int,int]], List[float]]:
    """
    Load protein-protein interaction edges from STRING database TSV.
    
    Expected format (TSV, one row per interaction):
        protein1  protein2  combined_score
        
    Args:
        gene_names: List of gene names in the VCC dataset
        string_file: Path to STRING interactions file
        score_threshold: Minimum combined_score (0-1000) to include edge
        
    Returns:
        edges: list of (src, dst) gene index pairs
        weights: list of edge weights (score/1000)
    """
    gene_to_idx = {g.upper(): i for i, g in enumerate(gene_names)}
    edges = []
    weights = []
    
    if string_file is None or not os.path.exists(string_file):
        print(f"[STRING] No file provided or not found. Use download_string_data().")
        return edges, weights
    
    with open(string_file) as f:
        header = f.readline()  # Skip header
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            gene1 = parts[0].split('.')[-1].upper()  # Remove species prefix
            gene2 = parts[1].split('.')[-1].upper()
            score = int(parts[2])
            
            if score < score_threshold:
                continue
            
            idx1 = gene_to_idx.get(gene1)
            idx2 = gene_to_idx.get(gene2)
            
            if idx1 is not None and idx2 is not None and idx1 != idx2:
                edges.append((idx1, idx2))
                edges.append((idx2, idx1))  # Undirected
                w = score / 1000.0
                weights.extend([w, w])
    
    print(f"[STRING] Loaded {len(edges)//2} undirected edges "
          f"(threshold={score_threshold})")
    return edges, weights


def load_kegg_edges(gene_names: List[str],
                    kegg_file: Optional[str] = None) -> Tuple[List[Tuple[int,int]], List[float]]:
    """
    Load pathway-based edges from KEGG.
    
    Expected format (JSON):
        {"pathway_id": {"name": "...", "genes": ["GENE1", "GENE2", ...]}}
    
    Genes in the same pathway get edges (complete subgraph per pathway).
    """
    gene_to_idx = {g.upper(): i for i, g in enumerate(gene_names)}
    edges = []
    weights = []
    
    if kegg_file is None or not os.path.exists(kegg_file):
        print(f"[KEGG] No file provided or not found.")
        return edges, weights
    
    with open(kegg_file) as f:
        pathways = json.load(f)
    
    for pw_id, pw_data in pathways.items():
        pw_genes = pw_data.get('genes', [])
        # Map to indices
        pw_indices = []
        for g in pw_genes:
            idx = gene_to_idx.get(g.upper())
            if idx is not None:
                pw_indices.append(idx)
        
        # Connect all genes in the pathway (complete subgraph)
        # Weight inversely proportional to pathway size (smaller = stronger)
        if len(pw_indices) > 1:
            w = 1.0 / len(pw_indices)
            for i, src in enumerate(pw_indices):
                for dst in pw_indices[i+1:]:
                    edges.append((src, dst))
                    edges.append((dst, src))
                    weights.extend([w, w])
    
    print(f"[KEGG] Loaded {len(edges)//2} undirected edges "
          f"from {len(pathways)} pathways")
    return edges, weights


def build_coexpression_edges(expression_matrix: np.ndarray,
                              top_k: int = 10,
                              min_correlation: float = 0.3) -> Tuple[List[Tuple[int,int]], List[float]]:
    """
    Build co-expression edges from gene expression data.
    
    For each gene, connect to its top-K most correlated genes.
    This captures functional relationships not in curated databases.
    
    Args:
        expression_matrix: (n_cells, n_genes) expression values
        top_k: Number of neighbors per gene
        min_correlation: Minimum absolute correlation to include
        
    Returns:
        edges, weights
    """
    n_genes = expression_matrix.shape[1]
    
    # Compute pairwise correlation (chunked for memory efficiency)
    print(f"[CoExpression] Computing correlation for {n_genes} genes...")
    
    # Standardize
    X = expression_matrix - expression_matrix.mean(axis=0, keepdims=True)
    std = expression_matrix.std(axis=0, keepdims=True)
    std[std == 0] = 1
    X = X / std
    
    edges = []
    weights = []
    
    # Process in chunks to avoid huge correlation matrix
    chunk_size = min(500, n_genes)
    
    for start in range(0, n_genes, chunk_size):
        end = min(start + chunk_size, n_genes)
        # Correlation of genes[start:end] with ALL genes
        chunk_corr = (X[:, start:end].T @ X) / max(X.shape[0] - 1, 1)
        
        for local_i in range(end - start):
            global_i = start + local_i
            corr_row = np.abs(chunk_corr[local_i])
            corr_row[global_i] = 0  # Remove self-correlation
            
            # Top-K neighbors
            top_indices = np.argsort(corr_row)[-top_k:]
            
            for j in top_indices:
                if corr_row[j] >= min_correlation:
                    edges.append((global_i, int(j)))
                    weights.append(float(corr_row[j]))
    
    print(f"[CoExpression] Built {len(edges)} directed edges "
          f"(top-{top_k}, min_corr={min_correlation})")
    return edges, weights


def build_perturbation_target_edges(gene_names: List[str],
                                     perturbation_targets: Optional[Dict[str, List[str]]] = None) -> Tuple[List[Tuple[int,int]], List[float]]:
    """
    Build edges from perturbation targets to downstream genes.

    Each perturbed gene gets high-weight self-edges and edges to 
    known downstream targets.
    
    Args:
        gene_names: Gene names in the dataset
        perturbation_targets: {pert_gene: [target_gene1, target_gene2, ...]}
    
    Returns:
        edges, weights
    """
    if perturbation_targets is None:
        return [], []
    
    gene_to_idx = {g.upper(): i for i, g in enumerate(gene_names)}
    edges = []
    weights = []
    
    for pert_gene, targets in perturbation_targets.items():
        src = gene_to_idx.get(pert_gene.upper())
        if src is None:
            continue
        
        for target in targets:
            dst = gene_to_idx.get(target.upper())
            if dst is not None and src != dst:
                edges.append((src, dst))
                edges.append((dst, src))
                weights.extend([1.0, 0.5])  # Asymmetric: pert→target stronger
    
    print(f"[PertTargets] {len(edges)//2} directed edges from "
          f"{len(perturbation_targets)} perturbations")
    return edges, weights


def build_causal_edges(expression_matrix: np.ndarray,
                       perturbation_labels: np.ndarray,
                       gene_names: List[str],
                       control_label: str = DEFAULT_CONTROL_LABEL,
                       p_threshold: float = 0.05,
                       lfc_threshold: float = 0.5,
                       top_k_targets: int = 20) -> Tuple[List[Tuple[int, int]], List[float]]:
    """
    RENGE-style causal edge inference from CRISPRi perturbation data.

    When gene A is knocked down (CRISPRi) and gene B changes significantly
    compared to control, that is direct evidence of a **directed causal edge**
    A → B.  This is fundamentally different from co-expression (correlation).

    For each perturbation targeting gene P:
        1. Compute Wilcoxon rank-sum test for every gene G: perturbed vs control
        2. Compute log2 fold-change for every gene G
        3. If p < threshold AND |log2FC| > lfc_threshold → edge P → G

    Edge weight = |log2FC| (stronger effect = stronger edge).

    Args:
        expression_matrix: (n_cells, n_genes) full expression matrix
        perturbation_labels: (n_cells,) perturbation name per cell
        gene_names: list of gene names matching columns of expression_matrix
        control_label: label for control cells
        p_threshold: significance threshold
        lfc_threshold: log2 fold-change threshold
        top_k_targets: max downstream targets per perturbation

    Returns:
        edges: list of (src_idx, dst_idx) directed edges
        weights: list of edge weights (|log2FC|)
    """
    from scipy import stats

    gene_to_idx = {g.upper(): i for i, g in enumerate(gene_names)}
    control_mask = perturbation_labels == control_label
    ctrl_expr = expression_matrix[control_mask]

    if ctrl_expr.shape[0] < 5:
        print("[CausalEdges] Too few control cells, skipping")
        return [], []

    ctrl_mean = ctrl_expr.mean(axis=0)
    n_genes = len(gene_names)
    edges = []
    weights = []

    unique_perts = [p for p in np.unique(perturbation_labels) if p != control_label]
    print(f"[CausalEdges] Inferring causal edges from {len(unique_perts)} perturbations...")

    for pert_name in unique_perts:
        # Find the source gene node for this perturbation
        src_idx = gene_to_idx.get(pert_name.upper())
        if src_idx is None:
            continue  # perturbation target not in gene list

        pert_mask = perturbation_labels == pert_name
        pert_expr = expression_matrix[pert_mask]
        if pert_expr.shape[0] < 3:
            continue

        pert_mean = pert_expr.mean(axis=0)

        # Score every gene as a potential downstream target
        gene_scores = []
        for g in range(n_genes):
            if g == src_idx:
                continue
            pert_g = pert_expr[:, g]
            ctrl_g = ctrl_expr[:, g]
            if len(np.unique(pert_g)) <= 1 and len(np.unique(ctrl_g)) <= 1:
                continue

            _, pval = stats.ranksums(pert_g, ctrl_g)
            lfc_ln = pert_mean[g] - ctrl_mean[g]
            lfc_log2 = lfc_ln / np.log(2)

            if pval < p_threshold and abs(lfc_log2) > lfc_threshold:
                gene_scores.append((g, abs(lfc_log2), pval))

        # Keep top-K strongest targets
        gene_scores.sort(key=lambda x: -x[1])
        for g, score, _ in gene_scores[:top_k_targets]:
            edges.append((src_idx, g))
            weights.append(float(score))

    print(f"[CausalEdges] Inferred {len(edges)} directed causal edges "
          f"(p<{p_threshold}, |log2FC|>{lfc_threshold}, top-{top_k_targets}/pert)")
    return edges, weights


def build_grn_edges(gene_names: List[str],
                    sources: List[str] = None,
                    expression_matrix: Optional[np.ndarray] = None,
                    string_file: Optional[str] = None,
                    kegg_file: Optional[str] = None,
                    perturbation_targets: Optional[Dict[str, List[str]]] = None,
                    perturbation_labels: Optional[np.ndarray] = None,
                    control_label: str = DEFAULT_CONTROL_LABEL,
                    coexpression_top_k: int = 10,
                    string_threshold: int = 700,
                    max_edges: int = 50000,
                    allow_random_fallback: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build unified GRN edge_index from multiple biological sources.
    
    Args:
        gene_names: Gene names matching model's gene order
        sources: List of sources to use. Default: ["coexpression", "random_regulatory"]
                 Options: \"string\", \"kegg\", \"coexpression\", \"causal\",
                          \"perturbation_targets\", \"random_regulatory\"
        expression_matrix: (n_cells, n_genes) for co-expression or causal inference
        string_file: Path to STRING TSV
        kegg_file: Path to KEGG JSON
        perturbation_targets: {pert: [target_genes]}
        perturbation_labels: (n_cells,) perturbation name per cell — required for \"causal\"
        control_label: label for control cells in perturbation_labels
        max_edges: Maximum number of edges to keep
        
    Returns:
        edge_index: (2, n_edges) LongTensor
        edge_weights: (n_edges,) FloatTensor
    """
    if sources is None:
        sources = ["coexpression"]
    
    all_edges = []
    all_weights = []
    n_genes = len(gene_names)
    
    for source in sources:
        if source == "string":
            e, w = load_string_edges(gene_names, string_file, string_threshold)
        elif source == "kegg":
            e, w = load_kegg_edges(gene_names, kegg_file)
        elif source == "coexpression":
            if expression_matrix is not None:
                e, w = build_coexpression_edges(
                    expression_matrix, top_k=coexpression_top_k
                )
            else:
                print("[CoExpression] No expression matrix provided, skipping")
                continue
        elif source == "perturbation_targets":
            e, w = build_perturbation_target_edges(gene_names, perturbation_targets)
        elif source == "causal":
            if expression_matrix is not None and perturbation_labels is not None:
                e, w = build_causal_edges(
                    expression_matrix, perturbation_labels,
                    gene_names, control_label=control_label
                )
            else:
                print("[Causal] Requires expression_matrix and perturbation_labels, skipping")
                continue
        elif source == "random_regulatory":
            # Generate plausible random regulatory edges for testing
            e, w = _generate_random_regulatory(n_genes)
        else:
            print(f"[GRN] Unknown source: {source}")
            continue
        
        all_edges.extend(e)
        all_weights.extend(w)
    
    if not all_edges:
        if not allow_random_fallback:
            raise ValueError(
                "No GRN edges were built. Provide a real edge source or pass "
                "allow_random_fallback=True for debug-only smoke tests."
            )
        print("[GRN] No edges from any source, generating debug-only random sparse graph")
        all_edges, all_weights = _generate_random_regulatory(n_genes)
    
    # Deduplicate edges (keep max weight for duplicates)
    edge_dict = {}
    for (s, d), w in zip(all_edges, all_weights):
        key = (s, d)
        if key not in edge_dict or w > edge_dict[key]:
            edge_dict[key] = w
    
    # Sort by weight and truncate
    sorted_edges = sorted(edge_dict.items(), key=lambda x: -x[1])
    if len(sorted_edges) > max_edges:
        sorted_edges = sorted_edges[:max_edges]
    
    if not sorted_edges:
        # Ultimate fallback
        sorted_edges = [((0, 1), 1.0), ((1, 0), 1.0)]
    
    src_list = [e[0] for (e, w) in sorted_edges]
    dst_list = [e[1] for (e, w) in sorted_edges]
    weight_list = [w for (e, w) in sorted_edges]
    
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weights = torch.tensor(weight_list, dtype=torch.float32)
    
    print(f"[GRN] Final graph: {edge_index.shape[1]} edges, "
          f"{n_genes} genes, sources={sources}")
    
    return edge_index, edge_weights


def _generate_random_regulatory(n_genes: int,
                                 n_tfs: int = None,
                                 edges_per_tf: int = 20,
                                 seed: int = 42) -> Tuple[List[Tuple[int,int]], List[float]]:
    """
    Generate a biologically plausible random regulatory network.
    
    Models a scale-free-like network:
    - Small set of "transcription factors" (hubs) regulate many targets
    - Most genes have few connections
    """
    rng = np.random.RandomState(seed)
    
    if n_tfs is None:
        n_tfs = max(5, n_genes // 20)  # ~5% are TFs
    
    tf_indices = rng.choice(n_genes, size=n_tfs, replace=False)
    
    edges = []
    weights = []
    
    for tf in tf_indices:
        n_targets = rng.poisson(edges_per_tf)
        n_targets = min(n_targets, n_genes - 1)
        targets = rng.choice(
            [i for i in range(n_genes) if i != tf],
            size=n_targets, replace=False
        )
        
        for target in targets:
            w = rng.uniform(0.3, 1.0)
            edges.append((int(tf), int(target)))
            weights.append(w)
            # Reverse edge with lower weight
            edges.append((int(target), int(tf)))
            weights.append(w * 0.3)
    
    print(f"[RandomReg] Generated {len(edges)//2} edges "
          f"({n_tfs} TFs, ~{edges_per_tf} targets/TF)")
    return edges, weights


def save_grn(edge_index: torch.Tensor, edge_weights: torch.Tensor,
             gene_names: List[str], path: str):
    """Save GRN to file."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    torch.save({
        'edge_index': edge_index,
        'edge_weights': edge_weights,
        'gene_names': gene_names,
    }, path)
    print(f"[GRN] Saved to {path}")


def load_grn(path: str) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Load GRN from file."""
    data = torch.load(path, map_location='cpu', weights_only=False)
    return data['edge_index'], data['edge_weights'], data['gene_names']


# ──────────────────────────────────────────────────────────────────────────────
# Biological Feature Extractor
# ──────────────────────────────────────────────────────────────────────────────

class BiologicalFeatureExtractor:
    """
    Extract per-gene biological features for use in baselines and GNN models.
    
    Features extracted:
        1. Network degree (from GRN) — genes with more connections are often hubs
        2. Betweenness centrality approximation — identifies bottleneck genes
        3. Gene Ontology (GO) term binary vectors (via mygene)
        4. DE statistics from expression data (mean, variance, fold-change)
        5. Perturbation target indicator
    
    Usage:
        extractor = BiologicalFeatureExtractor(gene_names)
        extractor.add_network_features(edge_index)
        extractor.add_expression_features(expression_matrix, control_mask)
        features = extractor.get_features()  # (n_genes, n_features)
    """
    
    def __init__(self, gene_names: List[str]):
        self.gene_names = gene_names
        self.n_genes = len(gene_names)
        self.features: Dict[str, np.ndarray] = {}
    
    def add_network_features(self, edge_index: torch.Tensor,
                              edge_weights: Optional[torch.Tensor] = None):
        """
        Compute graph topology features from GRN.
        
        - Degree: number of edges per gene
        - Weighted degree: sum of edge weights
        - Betweenness centrality (approximate via random walks)
        """
        edge_np = edge_index.cpu().numpy()
        n_edges = edge_np.shape[1]
        
        # Degree
        degree = np.zeros(self.n_genes, dtype=np.float32)
        for i in range(n_edges):
            degree[edge_np[0, i]] += 1
        
        # Normalize to [0, 1]
        max_deg = max(degree.max(), 1)
        self.features['degree'] = degree / max_deg
        
        # Weighted degree
        if edge_weights is not None:
            w = edge_weights.cpu().numpy()
            weighted_deg = np.zeros(self.n_genes, dtype=np.float32)
            for i in range(n_edges):
                weighted_deg[edge_np[0, i]] += w[i]
            max_wdeg = max(weighted_deg.max(), 1)
            self.features['weighted_degree'] = weighted_deg / max_wdeg
        
        # Approximate betweenness via random walk hitting probability
        # Full betweenness is O(V*E), too expensive for large graphs
        n_walks = min(1000, self.n_genes * 5)
        visit_count = np.zeros(self.n_genes, dtype=np.float32)
        
        # Build adjacency list
        adj_list = defaultdict(list)
        for i in range(n_edges):
            adj_list[edge_np[0, i]].append(edge_np[1, i])
        
        rng = np.random.RandomState(42)
        for _ in range(n_walks):
            start = rng.randint(0, self.n_genes)
            node = start
            walk_len = min(10, self.n_genes)
            for _ in range(walk_len):
                neighbors = adj_list.get(node, [])
                if not neighbors:
                    break
                node = neighbors[rng.randint(0, len(neighbors))]
                visit_count[node] += 1
        
        max_visits = max(visit_count.max(), 1)
        self.features['betweenness_approx'] = visit_count / max_visits
        
        print(f"[Features] Network features: degree, weighted_degree, betweenness_approx")
    
    def add_expression_features(self, expression_matrix: np.ndarray,
                                 control_mask: np.ndarray):
        """
        Compute gene-level expression statistics.
        
        Args:
            expression_matrix: (n_cells, n_genes)
            control_mask: (n_cells,) boolean — True for control cells
        """
        ctrl = expression_matrix[control_mask]
        pert = expression_matrix[~control_mask]
        
        # Per-gene statistics
        self.features['mean_expression'] = ctrl.mean(axis=0).astype(np.float32)
        self.features['var_expression'] = ctrl.var(axis=0).astype(np.float32)
        
        # Log fold change (signed, in log1p space: subtraction = log ratio)
        ctrl_mean = ctrl.mean(axis=0)
        pert_mean = pert.mean(axis=0) if pert.shape[0] > 0 else ctrl_mean
        lfc = pert_mean - ctrl_mean  # signed LFC in log space
        self.features['lfc_signed'] = lfc.astype(np.float32)
        self.features['lfc_abs'] = np.abs(lfc).astype(np.float32)
        
        # Coefficient of variation
        std = ctrl.std(axis=0)
        mean = ctrl.mean(axis=0)
        cv = np.divide(std, mean, out=np.zeros_like(std), where=mean > 0)
        self.features['cv'] = cv.astype(np.float32)
        
        print(f"[Features] Expression features: mean, variance, fold_change, cv")
    
    def add_go_features(self, max_go_terms: int = 200):
        """
        Add Gene Ontology binary feature vectors using mygene.
        
        Falls back gracefully if mygene is not installed or API fails.
        """
        try:
            import mygene
        except ImportError:
            print("[Features] mygene not installed. Skipping GO features.")
            return
        
        try:
            mg = mygene.MyGeneInfo()
            results = mg.querymany(self.gene_names, scopes='symbol',
                                   fields='go.BP.id', species='human',
                                   verbose=False)
            
            # Collect all GO terms
            all_go_terms: Set[str] = set()
            gene_go: Dict[int, Set[str]] = {}
            
            for i, r in enumerate(results):
                if isinstance(r, dict) and 'go' in r:
                    bp = r['go'].get('BP', [])
                    if isinstance(bp, dict):
                        bp = [bp]
                    terms = {t['id'] for t in bp if isinstance(t, dict) and 'id' in t}
                    gene_go[i] = terms
                    all_go_terms.update(terms)
            
            # Take most common terms
            from collections import Counter
            term_counts = Counter()
            for terms in gene_go.values():
                term_counts.update(terms)
            top_terms = [t for t, _ in term_counts.most_common(max_go_terms)]
            term_to_idx = {t: j for j, t in enumerate(top_terms)}
            
            # Build binary matrix
            go_matrix = np.zeros((self.n_genes, len(top_terms)), dtype=np.float32)
            for i, terms in gene_go.items():
                for t in terms:
                    if t in term_to_idx:
                        go_matrix[i, term_to_idx[t]] = 1.0
            
            self.features['go_terms'] = go_matrix
            print(f"[Features] GO features: {len(top_terms)} terms for "
                  f"{len(gene_go)} genes")
            
        except Exception as e:
            print(f"[Features] GO feature extraction failed: {e}")
    
    def add_perturbation_targets(self, perturbation_targets: Dict[str, List[str]]):
        """Mark genes that are perturbation targets."""
        gene_set = {g.upper() for targets in perturbation_targets.values()
                     for g in targets}
        gene_to_upper = {g.upper(): i for i, g in enumerate(self.gene_names)}
        
        is_target = np.zeros(self.n_genes, dtype=np.float32)
        for g in gene_set:
            idx = gene_to_upper.get(g)
            if idx is not None:
                is_target[idx] = 1.0
        
        self.features['is_pert_target'] = is_target
        print(f"[Features] Perturbation target indicator: "
              f"{int(is_target.sum())} target genes")
    
    def get_features(self) -> np.ndarray:
        """
        Concatenate all features into (n_genes, n_features) matrix.
        Each feature column is already normalized to [0, 1] range.
        """
        arrays = []
        feature_names = []
        
        for name, arr in sorted(self.features.items()):
            if arr.ndim == 1:
                arrays.append(arr.reshape(-1, 1))
                feature_names.append(name)
            else:
                arrays.append(arr)
                feature_names.extend([f"{name}_{j}" for j in range(arr.shape[1])])
        
        if not arrays:
            return np.zeros((self.n_genes, 1), dtype=np.float32)
        
        combined = np.hstack(arrays)
        print(f"[Features] Combined: {combined.shape[1]} features × {self.n_genes} genes")
        print(f"  Names: {feature_names[:10]}{'...' if len(feature_names) > 10 else ''}")
        return combined
    
    def get_feature_dict(self) -> Dict[str, np.ndarray]:
        """Return raw feature dictionary."""
        return self.features.copy()
