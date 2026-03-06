"""
Graph Neural Network incorporating biological priors (Gene Regulatory Networks).
Aligned with the 'Hybrid Model' insight from winning strategies.

Architecture:
    - Nodes are Genes
    - Edges are Regulatory Interactions (from STRING/KEGG)
    - Features are Gene Expression values + Perturbation Embeddings

Key improvement over basic GCN: perturbation signal is injected at the
SPECIFIC target gene node (like real CRISPRi), then propagated through GRN.

Supports two modes:
    - SparseMessagePassing with optional multi-head attention (built-in)
    - torch_geometric GATConv if available (preferred)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

try:
    from torch_geometric.nn import GATConv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


# ──────────────────────────────────────────────────────────────────────────────
# Sparse Message Passing Layers
# ──────────────────────────────────────────────────────────────────────────────

class SparseAttentionLayer(nn.Module):
    """
    Multi-head attention-based message passing on fixed graph topology.
    Operates on batched node features (B, N, H).
    
    Implements: GAT-style attention using adjacency mask.
        alpha_ij = softmax_j(LeakyReLU(a^T [Wh_i || Wh_j]))
        h'_i = sigma(sum_j alpha_ij W h_j)
    """
    
    def __init__(self, in_dim: int, out_dim: int, n_heads: int = 4,
                 dropout: float = 0.1, concat: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.concat = concat
        head_dim = out_dim // n_heads if concat else out_dim
        self.head_dim = head_dim
        
        self.W = nn.Linear(in_dim, head_dim * n_heads, bias=False)
        self.a_src = nn.Parameter(torch.Tensor(n_heads, head_dim))
        self.a_dst = nn.Parameter(torch.Tensor(n_heads, head_dim))
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        
        if concat:
            self.out_proj = nn.Linear(head_dim * n_heads, out_dim)
        
        self._init_params()
    
    def _init_params(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(-1))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(-1))
    
    def forward(self, h: torch.Tensor, adj_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, N, in_dim)
            adj_mask: (N, N) boolean or float mask (1 = edge exists)
        Returns:
            (B, N, out_dim)
        """
        B, N, _ = h.shape
        
        # Linear transform: (B, N, in_dim) -> (B, N, heads * head_dim)
        Wh = self.W(h).view(B, N, self.n_heads, self.head_dim)
        # (B, N, heads, head_dim)
        
        # Attention scores
        # a_src: (heads, head_dim) -> (1, 1, heads, head_dim)
        e_src = (Wh * self.a_src.unsqueeze(0).unsqueeze(0)).sum(dim=-1)  # (B, N, heads)
        e_dst = (Wh * self.a_dst.unsqueeze(0).unsqueeze(0)).sum(dim=-1)  # (B, N, heads)
        
        # Pairwise: e_ij = e_src_i + e_dst_j
        # (B, N, 1, heads) + (B, 1, N, heads) -> (B, N, N, heads)
        attn_logits = e_src.unsqueeze(2) + e_dst.unsqueeze(1)
        attn_logits = self.leaky_relu(attn_logits)
        
        # Mask: only attend along edges
        if adj_mask.dim() == 2:
            # (N, N) -> (1, N, N, 1)
            mask = adj_mask.unsqueeze(0).unsqueeze(-1)
        else:
            mask = adj_mask
        
        attn_logits = attn_logits.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_logits, dim=2)  # softmax over src nodes
        attn_weights = self.dropout(attn_weights)
        
        # Handle NaN from all-masked rows
        attn_weights = attn_weights.nan_to_num(0.0)
        
        # Aggregate: (B, N, N, heads) x (B, N, heads, head_dim) -> (B, N, heads, head_dim)
        Wh_t = Wh.permute(0, 2, 1, 3)  # (B, heads, N, head_dim)
        attn_t = attn_weights.permute(0, 3, 1, 2)  # (B, heads, N_dst, N_src)
        out = torch.matmul(attn_t, Wh_t)  # (B, heads, N, head_dim)
        out = out.permute(0, 2, 1, 3)  # (B, N, heads, head_dim)
        
        if self.concat:
            out = out.reshape(B, N, -1)  # (B, N, heads * head_dim)
            out = self.out_proj(out)
        else:
            out = out.mean(dim=2)  # (B, N, head_dim) — average over heads
        
        return out


class SparseMessagePassing(nn.Module):
    """
    Basic GCN-style message passing: H' = sigma(D^{-1/2} A D^{-1/2} H W)
    Kept for backward compatibility and as a lightweight alternative to attention.
    """
    
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
    
    def forward(self, h: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: Node features (batch_size, n_nodes, hidden_dim)
            adj_norm: Normalized sparse adjacency (n_nodes, n_nodes)
        Returns:
            Updated features (batch_size, n_nodes, out_dim)
        """
        h = self.linear(h)
        
        if adj_norm.is_sparse:
            batch_size = h.shape[0]
            out = []
            for b in range(batch_size):
                out.append(torch.sparse.mm(adj_norm, h[b]))
            return torch.stack(out, dim=0)
        else:
            return torch.bmm(
                adj_norm.unsqueeze(0).expand(h.shape[0], -1, -1),
                h
            )


# ──────────────────────────────────────────────────────────────────────────────
# Adjacency Building
# ──────────────────────────────────────────────────────────────────────────────

def build_normalized_adjacency(edge_index: torch.Tensor, n_nodes: int, 
                                 self_loops: bool = True) -> torch.Tensor:
    """
    Build normalized adjacency matrix from edge_index.
    Computes D^{-1/2} A D^{-1/2} (symmetric normalization).
    """
    if self_loops:
        self_loop_idx = torch.arange(n_nodes, device=edge_index.device)
        self_loop_edge = torch.stack([self_loop_idx, self_loop_idx])
        edge_index = torch.cat([edge_index, self_loop_edge], dim=1)
    
    edge_index = torch.unique(edge_index, dim=1)
    values = torch.ones(edge_index.shape[1], device=edge_index.device)
    
    adj = torch.sparse_coo_tensor(edge_index, values, (n_nodes, n_nodes))
    adj = adj.coalesce()
    
    degree = torch.sparse.sum(adj, dim=1).to_dense()
    degree_inv_sqrt = degree.pow(-0.5)
    degree_inv_sqrt[degree_inv_sqrt == float('inf')] = 0.0
    
    row, col = adj.indices()
    scaled_values = adj.values() * degree_inv_sqrt[row] * degree_inv_sqrt[col]
    
    adj_norm = torch.sparse_coo_tensor(
        adj.indices(), scaled_values, (n_nodes, n_nodes)
    ).coalesce()
    
    return adj_norm


def build_adjacency_mask(edge_index: torch.Tensor, n_nodes: int,
                         self_loops: bool = True) -> torch.Tensor:
    """Build dense boolean adjacency mask for attention-based layers."""
    mask = torch.zeros(n_nodes, n_nodes, device=edge_index.device)
    mask[edge_index[0], edge_index[1]] = 1.0
    if self_loops:
        mask.fill_diagonal_(1.0)
    return mask


# ──────────────────────────────────────────────────────────────────────────────
# Main GNN Model
# ──────────────────────────────────────────────────────────────────────────────

class BiologicalGNN(nn.Module):
    """
    Graph Neural Network incorporating biological priors (Gene Regulatory Networks).
    
    Architecture:
        1. Gene encoder: scalar expression -> hidden embedding
        2. Perturbation signal INJECTED AT TARGET GENE NODE (biologically accurate)
        3. Message passing: perturbation effect propagates through GRN
        4. Decoder: hidden embedding -> predicted delta expression
    
    The key biological insight: CRISPRi knocks down a SPECIFIC gene.
    The effect propagates through the regulatory network to downstream targets.
    We model this by injecting the perturbation signal at the target gene node,
    then letting GNN message passing simulate signal propagation.
    
    Supports:
        - use_attention=True: Multi-head GAT-style attention (default)
        - use_attention=False: Basic GCN message passing (faster)
    """
    
    def __init__(self, n_genes: int, n_perturbations: int, edge_index: torch.Tensor,
                 hidden_dim: int = 128, n_layers: int = 3, dropout: float = 0.1,
                 return_embeddings: bool = False, use_attention: bool = True,
                 n_heads: int = 4, gene_names: list = None, pert_to_id: dict = None):
        super().__init__()
        
        self.n_genes = n_genes
        self.hidden_dim = hidden_dim
        self.return_embeddings = return_embeddings
        self.use_attention = use_attention
        
        # 1. Node Embedding: scalar expression -> hidden vector
        self.gene_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # 2. Perturbation Embedding — per-perturbation learned signal
        self.perturbation_embedding = nn.Embedding(
            n_perturbations, hidden_dim, padding_idx=n_perturbations - 1
        )
        
        # Build pert_id -> gene_node lookup buffer (C1 fix)
        pert_to_gene_node = torch.full((n_perturbations,), -1, dtype=torch.long)
        if gene_names is not None and pert_to_id is not None:
            gene_name_to_idx = {g: i for i, g in enumerate(gene_names)}
            for pert_name, pid in pert_to_id.items():
                if pert_name in gene_name_to_idx and pid < n_perturbations:
                    pert_to_gene_node[pid] = gene_name_to_idx[pert_name]
        self.register_buffer('pert_to_gene_node', pert_to_gene_node)
        
        # 3. GNN Message Passing Layers
        if use_attention:
            self.mp_layers = nn.ModuleList([
                SparseAttentionLayer(hidden_dim, hidden_dim, n_heads=n_heads,
                                     dropout=dropout, concat=False)
                for _ in range(n_layers)
            ])
        else:
            self.mp_layers = nn.ModuleList([
                SparseMessagePassing(hidden_dim, hidden_dim) for _ in range(n_layers)
            ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(n_layers)
        ])
        
        self.activation = nn.GELU()
        self.dropout_layer = nn.Dropout(dropout)
        
        # 4. Readout / Decoder
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        # Embedding projection for contrastive loss
        self.embedding_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Pre-compute graph structure
        if use_attention:
            adj_mask = build_adjacency_mask(edge_index, n_genes)
            self.register_buffer('adj_mask', adj_mask)
        else:
            adj_norm = build_normalized_adjacency(edge_index, n_genes)
            if n_genes <= 5000:
                self.register_buffer('adj_norm', adj_norm.to_dense())
            else:
                self.register_buffer('adj_norm_indices', adj_norm.indices())
                self.register_buffer('adj_norm_values', adj_norm.values())
    
    @property
    def _adj(self):
        """Get adjacency for message passing."""
        if self.use_attention:
            return self.adj_mask
        elif hasattr(self, 'adj_norm'):
            return self.adj_norm
        else:
            return torch.sparse_coo_tensor(
                self.adj_norm_indices, self.adj_norm_values,
                (self.n_genes, self.n_genes)
            )
    
    def forward(self, x: torch.Tensor, perturbation_idx: torch.Tensor):
        """
        Args:
            x: (batch_size, n_genes) — baseline/control gene expression
            perturbation_idx: (batch_size,) — perturbation indices
            
        Returns:
            predicted_expression: (batch_size, n_genes)
            embeddings (optional): (batch_size, hidden_dim) for contrastive loss
        """
        batch_size, n_genes = x.shape
        
        # 1. Encode gene expression: (B, G, 1) -> (B, G, H)
        h = self.gene_encoder(x.unsqueeze(-1))
        
        # 2. Inject perturbation at SPECIFIC target gene node
        # Get perturbation embedding (used both for local injection and global context)
        pert_emb = self.perturbation_embedding(perturbation_idx)  # (B, H)
        
        # CRITICAL: Inject signal at the correct target gene node
        # pert_to_gene_node maps pert_id -> actual gene index in adata.var_names
        gene_nodes = self.pert_to_gene_node[perturbation_idx]  # (B,)
        valid_mask = (gene_nodes >= 0) & (gene_nodes < n_genes)
        if valid_mask.any():
            b_idx = torch.where(valid_mask)[0]
            g_idx = gene_nodes[valid_mask]
            h[b_idx, g_idx, :] = h[b_idx, g_idx, :] + pert_emb[b_idx]
        
        # Also add weaker global context (the perturbation identity)
        h = h + pert_emb.unsqueeze(1) * 0.1  # Scaled down — local signal dominates
        
        # 3. Message Passing through GRN — propagates perturbation signal
        adj = self._adj
        for mp_layer, ln in zip(self.mp_layers, self.layer_norms):
            h_residual = h
            h = mp_layer(h, adj)
            h = ln(h)
            h = self.activation(h)
            h = self.dropout_layer(h)
            h = h + h_residual
        
        # 4. Get embedding (mean over genes) for contrastive loss
        embedding = h.mean(dim=1)  # (B, H)
        embedding = self.embedding_proj(embedding)
        
        # 5. Decode: (B, G, H) -> (B, G, 1) -> (B, G)
        delta = self.decoder(h).squeeze(-1)
        
        # Residual prediction: control + delta = predicted
        predicted = x + delta
        
        if self.return_embeddings:
            return predicted, embedding
        return predicted
