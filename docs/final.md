# **VIRTUAL CELL CHALLENGE: COMPLETE TECHNICAL REFERENCE (REVISED 2026)**
## **Knowledge Transfer Document for AI Implementation - Updated with Winner Strategies**

***

## **PART 1: BIOLOGICAL FOUNDATIONS**

### **1.1 Molecular Biology Basics**

**Genes and DNA**
- Human genome contains ~20,000 protein-coding genes
- Each gene = DNA sequence that encodes instructions for making proteins
- Genes located on chromosomes in cell nucleus
- Gene expression = process of converting DNA information → RNA → Protein

**Central Dogma of Molecular Biology**
```
DNA → (Transcription) → RNA → (Translation) → Protein
```

**Transcription Process**
1. RNA polymerase binds to gene promoter region
2. DNA unwinds, RNA polymerase reads template strand
3. Synthesizes complementary messenger RNA (mRNA)
4. mRNA exits nucleus → translation into protein

**Gene Expression Regulation**
- **Transcription factors (TFs)**: Proteins that bind DNA and control transcription rates
- **Promoters**: DNA regions where transcription initiates
- **Enhancers/Silencers**: Regulatory regions that increase/decrease transcription
- **Chromatin state**: DNA packaging affects accessibility for transcription

**Key Concept for Modeling**
```
Gene A (transcription factor) → Regulates → Gene B expression
                               ↓
                         Creates network of gene interactions
```

### **1.2 Gene Regulatory Networks (GRNs)**

**Network Structure**
```python
# Conceptual representation
GRN = {
    'gene_A': {
        'activates': ['gene_B', 'gene_C'],
        'represses': ['gene_D'],
        'type': 'transcription_factor'
    },
    'gene_B': {
        'activates': ['gene_E'],
        'type': 'signaling_protein'
    }
}
```

**Network Properties Relevant for ML**
1. **Hierarchy**: Master regulators → intermediate regulators → effector genes
2. **Modules**: Groups of co-regulated genes (pathways)
3. **Feedback loops**: Gene A → Gene B → Gene A (creates stability or oscillations)
4. **Hub genes**: Highly connected genes (often essential)

**Biological Databases for GRN Information**
- STRING: Protein-protein interactions (confidence scored 0-1000)
- Reactome: Biological pathways
- KEGG: Metabolic and signaling pathways
- Gene Ontology (GO): Functional annotations

### **1.3 CRISPRi Technology**

**Mechanism**
```
Normal transcription:
DNA ═══[Promoter]═══[Gene]═══
       ↑
       RNA Polymerase binds → Transcription occurs

CRISPRi knockdown:
DNA ═══[Promoter]═══[Gene]═══
       ↑
       dCas9-KRAB blocks → Transcription BLOCKED
```

**Technical Details**
- **dCas9**: Catalytically dead Cas9 (cannot cut DNA)
- **KRAB domain**: Recruits repressive chromatin modifiers
- **gRNA**: Guide RNA (20 nucleotides) directs dCas9 to specific gene
- **Efficiency**: Typically 80-99% knockdown
- **Reversible**: Unlike knockout (permanent deletion)

**CRISPRi vs Other Perturbation Methods**

| Method | Mechanism | Reversibility | Efficiency | Data Availability |
|--------|-----------|---------------|------------|-------------------|
| CRISPRi | Block transcription | Reversible | 80-99% | Growing |
| CRISPR knockout | Delete gene | Permanent | 90-100% | Common |
| RNAi | Degrade mRNA | Reversible | 50-90% | Very common |
| Drug treatment | Protein inhibition | Reversible | Variable | Very common |

**For Your Model**: CRISPRi data represents clean, specific perturbations (one gene at a time).

### **1.4 H1 Human Embryonic Stem Cells (H1 hESCs)**

**Cell Type Characteristics**
- **Origin**: Derived from human blastocyst inner cell mass
- **Pluripotency**: Can differentiate into any adult cell type
- **Self-renewal**: Divide indefinitely while maintaining pluripotency
- **Epigenetics**: Open chromatin structure (easier gene regulation)

**Key Marker Genes (Always Expressed in H1 hESCs)**
```python
STEM_CELL_MARKERS = [
    'POU5F1',  # Also known as OCT4
    'SOX2',    # SRY-box transcription factor 2
    'NANOG',   # Homeobox protein
    'LIN28A',  # RNA-binding protein
    'TDGF1',   # Also known as CRIPTO
]
```

**Biological Significance for Challenge**
- If perturbation affects these markers → likely disrupts stem cell identity
- H1 hESCs have unique metabolic profiles (high glycolysis)
- Different from differentiated cells (liver, lung, etc.) used in training data

**Why H1 hESCs for Virtual Cell Challenge?**
1. Biomedical relevance (regenerative medicine, disease modeling)
2. Well-characterized cell line
3. Tests generalization across cell contexts
4. Limited public perturbation data (forces transfer learning)

***

## **PART 2: SINGLE-CELL RNA SEQUENCING (scRNA-seq)**

### **2.1 Technology Overview**

**Experimental Workflow**
```
1. Cell suspension
   ↓
2. Single-cell isolation (microfluidics, e.g., 10x Genomics)
   ↓
3. Cell lysis + mRNA capture (each cell gets unique barcode)
   ↓
4. Reverse transcription (RNA → cDNA)
   ↓
5. PCR amplification + Sequencing
   ↓
6. Computational processing → Gene expression matrix
```

**10x Genomics Technology** (Most Common)
- Droplet-based microfluidics
- Each droplet = 1 cell + barcode beads + reagents
- Captures ~6,000 genes per cell (due to dropout)
- Unique Molecular Identifiers (UMIs) for accurate counting

### **2.2 Data Structure**

**Raw Output Format**
```
Gene Expression Matrix:
          Gene1  Gene2  Gene3  ...  Gene20000
Cell_1      3      0      15   ...     1
Cell_2      0      8       2   ...     0
Cell_3      5      1       0   ...     12
...
Cell_N      2      0       7   ...     3
```

**Data Characteristics**
1. **Sparsity**: 80-90% of values are zero (technical + biological)
   - Technical: Limited mRNA capture efficiency
   - Biological: Most genes not expressed in most cells
   
2. **Counts**: Integer values representing transcript abundance
   - Raw counts: 0, 1, 2, 3, ..., ~10,000 per cell total
   - Highly variable across genes
   
3. **Dropout**: Genes expressed but not detected (false zeros)

4. **Batch effects**: Technical variation between experiments

### **2.3 Standard Preprocessing Pipeline**

**Step-by-Step Processing**

```python
import scanpy as sc
import numpy as np

# 1. QUALITY CONTROL
# Remove low-quality cells
sc.pp.calculate_qc_metrics(adata, inplace=True)
adata = adata[adata.obs['total_counts'] > 500]  # Min UMI count
adata = adata[adata.obs['n_genes_by_counts'] > 200]  # Min genes detected
adata = adata[adata.obs['pct_counts_mt'] < 20]  # Mitochondrial content < 20%

# 2. NORMALIZATION
# Account for differences in sequencing depth (total UMIs per cell)
sc.pp.normalize_total(adata, target_sum=1e4)  # Scale to 10,000 UMIs per cell

# 3. LOG TRANSFORMATION
# Stabilizes variance, makes distribution more Gaussian
sc.pp.log1p(adata)  # log(x + 1) transformation

# 4. FEATURE SELECTION
# Identify highly variable genes (HVGs)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)

# 5. SCALING (optional for some analyses)
# Zero-mean, unit-variance scaling
sc.pp.scale(adata, max_value=10)

# 6. DIMENSIONALITY REDUCTION
# PCA for computational efficiency
sc.tl.pca(adata, n_comps=50)

# 7. BATCH CORRECTION (if needed)
# Methods: Harmony, Scanorama, BBKNN
import scanpy.external as sce
sce.pp.harmony_integrate(adata, 'batch')
```

**Mathematical Details**

**Normalization**:
\[
x_{ij}^{\text{norm}} = \frac{x_{ij}}{\sum_{j} x_{ij}} \times 10^4
\]
where \(x_{ij}\) = raw count for gene \(j\) in cell \(i\)

**Log transformation**:
\[
x_{ij}^{\text{log}} = \log(x_{ij}^{\text{norm}} + 1)
\]

**Scaling** (per gene):
\[
x_j^{\text{scaled}} = \frac{x_j - \mu_j}{\sigma_j}
\]

### **2.4 AnnData Format (Standard for scRNA-seq in Python)**

**Structure**
```python
import anndata as ad

adata = ad.AnnData(
    X=expression_matrix,  # (n_cells, n_genes) - main data
    
    obs=cell_metadata,    # DataFrame with rows = cells
    # Columns: 'cell_type', 'batch', 'perturbation', 'n_counts', etc.
    
    var=gene_metadata,    # DataFrame with rows = genes
    # Columns: 'gene_name', 'highly_variable', 'mean_expression', etc.
    
    obsm={                # Cell embeddings (dimensionality reductions)
        'X_pca': pca_coords,       # (n_cells, n_pcs)
        'X_umap': umap_coords,     # (n_cells, 2)
    },
    
    varm={                # Gene embeddings
        'PCs': gene_loadings,      # (n_genes, n_pcs)
    },
    
    layers={              # Alternative representations of X
        'counts': raw_counts,      # Before normalization
        'logcounts': log_normalized,
    },
    
    uns={                 # Unstructured metadata (dictionaries)
        'hvg': {'means': [...], 'dispersions': [...]},
        'pca': {'variance_ratio': [...]},
    }
)
```

**File Format**: `.h5ad` (HDF5-based, efficient for large datasets)

***

## **PART 3: VIRTUAL CELL CHALLENGE SPECIFICATION**

### **3.1 Dataset Details**

**Training Set**
- **150 perturbations** in H1 hESCs
- Each perturbation = one gene knocked down via CRISPRi
- **~50-200 cells per perturbation** (biological replicates)
- **Control cells**: Unperturbed H1 hESCs
- **~18,000 genes** measured per cell

**Gene Selection Criteria** (for perturbation targets)
```python
# Perturbation targets selected to represent:
SELECTION_CRITERIA = {
    'diverse_pathways': True,        # Different biological functions
    'range_of_effects': True,        # Weak to strong phenotypes
    'public_data_availability': True, # Present in other cell type datasets
    'essential_genes': 'mix',        # Include but not exclusively
}
```

**Validation Set**
- **50 perturbations** (held-out genes)
- Used for live leaderboard during competition
- One submission per 24 hours allowed

**Test Set**
- **100 perturbations** (final evaluation)
- Released in last week of competition
- Single submission window

**Data Format**
```python
# AnnData structure for challenge data
adata_train = ad.read_h5ad('train.h5ad')

print(adata_train)
# AnnData object with n_obs × n_vars = 30000 × 18000
#     obs: 'perturbation', 'is_control', 'cell_id', 'batch'
#     var: 'gene_name', 'ensembl_id', 'gene_type'
#     obsm: 'X_pca', 'X_umap'
#     layers: 'counts', 'logcounts'

# Access perturbation information
perturbations = adata_train.obs['perturbation'].unique()
# ['CONTROL', 'GENE1', 'GENE2', ..., 'GENE150']

# Get cells for specific perturbation
gene1_cells = adata_train[adata_train.obs['perturbation'] == 'GENE1']
control_cells = adata_train[adata_train.obs['is_control'] == True]
```

### **3.2 External Training Data Sources**

**Arc Virtual Cell Atlas**
- **>500 million cells** with various perturbations
- **NOT H1 hESCs** - different cell types (K562, A549, MCF7, etc.)
- Format: Multiple `.h5ad` files per cell type
- Access: Via Arc Institute data portal

**CellxGene**
- Public repository of scRNA-seq datasets
- Search for: perturbation experiments, stem cells
- Diverse quality and preprocessing standards

**ARCHS4**
- Bulk RNA-seq data (not single-cell)
- Gene-level differential expression across thousands of experiments
- Format: Gene × Experiment matrix

**Perturbation-Specific Datasets**
```python
EXTERNAL_DATASETS = {
    'Norman2019': {
        'cell_type': 'K562 (leukemia)',
        'perturbations': 115,
        'technology': 'Perturb-seq (CRISPR knockout)',
        'cells': ~230,000,
        'source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344'
    },
    'Replogle2022': {
        'cell_type': 'Multiple (K562, RPE1)',
        'perturbations': ~2,000,
        'technology': 'CRISPRi',
        'cells': ~2.5 million,
        'source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE201108'
    },
    'Adamson2016': {
        'cell_type': 'K562',
        'perturbations': 90,
        'technology': 'Perturb-seq',
        'cells': ~50,000,
        'source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90063'
    }
}
```

### **3.3 Evaluation Metrics (Mathematical Definitions)**

**Metric 1: Differential Expression Score (DES)**

```python
def compute_DES(y_true, y_pred):
    """
    Compute Differential Expression Score
    
    Args:
        y_true: (n_cells, n_genes) - actual perturbed expression
        y_pred: (n_cells, n_genes) - predicted perturbed expression
    
    Returns:
        DES: float in [0, 1]
    """
    # 1. Identify DEGs in ground truth
    # Compare perturbed vs. control cells using statistical test
    from scipy.stats import ranksums
    
    control_expr = y_true[is_control]
    perturbed_expr_true = y_true[~is_control]
    
    degs_true = []
    for gene_idx in range(n_genes):
        stat, pval = ranksums(
            control_expr[:, gene_idx],
            perturbed_expr_true[:, gene_idx]
        )
        if pval < 0.05 and abs(log2_fold_change) > 0.5:
            degs_true.append(gene_idx)
    
    # 2. Identify DEGs in prediction
    perturbed_expr_pred = y_pred[~is_control]
    degs_pred = []
    for gene_idx in range(n_genes):
        stat, pval = ranksums(
            control_expr[:, gene_idx],
            perturbed_expr_pred[:, gene_idx]
        )
        if pval < 0.05 and abs(log2_fold_change) > 0.5:
            degs_pred.append(gene_idx)
    
    # 3. Compute overlap (like F1 score)
    intersection = len(set(degs_true) & set(degs_pred))
    union = len(set(degs_true) | set(degs_pred))
    
    DES = intersection / union if union > 0 else 0.0
    
    return DES
```

**Simplified DES Formula**:
\[
\text{DES} = \frac{|\text{DEGs}_{\text{true}} \cap \text{DEGs}_{\text{pred}}|}{|\text{DEGs}_{\text{true}} \cup \text{DEGs}_{\text{pred}}|}
\]

**Metric 2: Perturbation Discrimination Score (PDS)**

```python
def compute_PDS(predictions_dict, ground_truth_dict, k=5):
    """
    Compute Perturbation Discrimination Score
    
    Args:
        predictions_dict: {perturbation_id: predicted_expression_matrix}
        ground_truth_dict: {perturbation_id: actual_expression_matrix}
        k: number of nearest neighbors to check
    
    Returns:
        PDS: float in [0, 1]
    """
    from sklearn.neighbors import NearestNeighbors
    
    # 1. Aggregate each perturbation to single vector (mean across cells)
    pred_centroids = {}
    true_centroids = {}
    
    for pert_id in predictions_dict.keys():
        pred_centroids[pert_id] = predictions_dict[pert_id].mean(axis=0)
        true_centroids[pert_id] = ground_truth_dict[pert_id].mean(axis=0)
    
    # 2. For each predicted perturbation, find k-NN in true perturbations
    pred_vectors = np.array(list(pred_centroids.values()))
    true_vectors = np.array(list(true_centroids.values()))
    pert_ids = list(pred_centroids.keys())
    
    nbrs = NearestNeighbors(n_neighbors=k, metric='cosine')
    nbrs.fit(true_vectors)
    
    distances, indices = nbrs.kneighbors(pred_vectors)
    
    # 3. Check if correct perturbation is in k-NN
    correct_in_knn = 0
    for i, pert_id in enumerate(pert_ids):
        true_idx = pert_ids.index(pert_id)
        if true_idx in indices[i]:
            correct_in_knn += 1
    
    PDS = correct_in_knn / len(pert_ids)
    
    return PDS
```

**PDS Interpretation**: 
- PDS = 1.0: Every predicted perturbation's nearest neighbors include the correct true perturbation
- PDS = 0.2: Only 20% of predictions are discriminable
- Measures if model creates **distinct, biologically meaningful responses**

**Metric 3: Mean Absolute Error (MAE)**

```python
def compute_MAE(y_true, y_pred):
    """
    Compute Mean Absolute Error
    
    Args:
        y_true: (n_cells, n_genes) - actual expression
        y_pred: (n_cells, n_genes) - predicted expression
    
    Returns:
        MAE: float (average absolute error per gene)
    """
    mae = np.abs(y_true - y_pred).mean()
    return mae
```

\[
\text{MAE} = \frac{1}{N \times G} \sum_{i=1}^{N} \sum_{j=1}^{G} |y_{ij} - \hat{y}_{ij}|
\]

where \(N\) = number of cells, \(G\) = number of genes

**Overall Score**

```python
def compute_overall_score(DES, PDS, MAE, DES_base, PDS_base, MAE_base):
    """
    Compute final competition score
    
    Args:
        DES, PDS, MAE: Your model's metrics
        DES_base, PDS_base, MAE_base: Baseline model's metrics
    
    Returns:
        Overall score: float (higher is better)
    """
    des_improvement = (DES - DES_base) / DES_base
    pds_improvement = (PDS - PDS_base) / PDS_base
    mae_improvement = (MAE_base - MAE) / MAE_base  # Note: inverted (lower MAE is better)
    
    overall = (des_improvement + pds_improvement + mae_improvement) / 3
    
    return overall
```

\[
\text{Overall} = \frac{1}{3}\left(\frac{\text{DES} - \text{DES}_0}{\text{DES}_0} + \frac{\text{PDS} - \text{PDS}_0}{\text{PDS}_0} + \frac{\text{MAE}_0 - \text{MAE}}{\text{MAE}_0}\right)
\]

**Baseline Values** (from competition):
- \(\text{DES}_0 \approx 0.105\)
- \(\text{PDS}_0 \approx 0.514\)
- \(\text{MAE}_0 \approx 0.264\)

**2025 Competition Winners (Performance Benchmarks)**:
- **1st Place (BioMap)**: Overall Score ~23.9 (DES: +158%, PDS: +50%, MAE: +69%)
- **2nd Place (XLearning)**: Overall Score ~20.6 (DES: +155%, PDS: +41%, MAE: +63%)
- **3rd Place (Outlier)**: Competitive with statistical methods

### **3.4 Submission Format**

**Required Structure**
```python
import anndata as ad
import pandas as pd
import numpy as np
from cell_eval import prep

# Create prediction AnnData object
submission = ad.AnnData(
    X=predicted_expression,  # (n_cells, 18000) log-normalized
    
    obs=pd.DataFrame({
        'perturbation': perturbation_ids,    # e.g., ['GENE1', 'GENE1', 'GENE2', ...]
        'is_control': is_control_flags,       # [False, False, False, True, ...]
        'cell_id': cell_identifiers,          # Unique ID per cell
    }),
    
    var=pd.DataFrame({
        'gene_name': gene_names,              # Must match challenge gene list
    }, index=gene_names)
)

# Save in .vcc format
from cell_eval import prep
prep.generate_submission(submission, 'submission.vcc')
```

**Critical Requirements**
1. **Gene order**: Must exactly match challenge specification
2. **Expression format**: Log-normalized counts (not raw counts)
3. **Cell count**: 50-200 cells per perturbation recommended
4. **Include controls**: Control cells for each batch/perturbation
5. **File size**: Typically 100-500 MB for 150 perturbations

***

## **PART 4: MACHINE LEARNING PROBLEM FORMULATION (UPDATED WITH WINNER STRATEGIES)**

### **4.1 Problem Definition**

**Supervised Learning Task**

**Input** \(X\):
- \(x_{\text{control}} \in \mathbb{R}^{G}\): Baseline gene expression (control cells)
- \(p \in \{1, 2, ..., P\}\): Perturbation target gene ID
- Optional: External data \(D_{\text{ext}}\) from other cell types

**Output** \(Y\):
- \(y_{\text{perturbed}} \in \mathbb{R}^{G}\): Predicted gene expression after perturbation
- \(G \approx 18,000\) genes

**CRITICAL INSIGHT FROM 2025 WINNERS**: Predict **delta** (change), not absolute expression
\[
\Delta = y_{\text{perturbed}} - x_{\text{control}}
\]

**Why Delta Learning?**
- Absolute expression varies wildly between cell types
- Change direction is more conserved across contexts
- Better transfer learning from K562 → H1 hESCs

### **4.2 Loss Function Design (Metric-Optimized)**

**WINNER STRATEGY (2nd Place - XLearning)**: Optimize loss to match evaluation metrics

**Composite Loss Function**:

```python
class CompositeChallengeOptimizedLoss(nn.Module):
    """
    Multi-objective loss that directly optimizes for competition metrics
    
    Components:
    1. Reconstruction loss (MAE metric)
    2. Contrastive loss (PDS metric - perturbation discrimination)
    3. Differential expression loss (DES metric)
    """
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.3):
        super().__init__()
        self.alpha = alpha  # Weight for reconstruction (MAE)
        self.beta = beta    # Weight for discrimination (PDS)
        self.gamma = gamma  # Weight for differential expression (DES)
        
        self.triplet_loss = TripletPerturbationLoss(margin=1.0)
    
    def forward(self, predicted, target, perturbation_ids, control_expression):
        # Loss 1: MAE (reconstruction accuracy)
        mae_loss = F.l1_loss(predicted, target)
        
        # Loss 2: Triplet Loss (perturbation discrimination)
        # Forces different perturbations to have distinct signatures
        triplet_loss = self.triplet_loss(predicted, perturbation_ids)
        
        # Loss 3: Differential Expression Encouragement
        # Ensure predictions differ meaningfully from control
        control_broadcast = control_expression.unsqueeze(0).repeat(predicted.size(0), 1)
        delta = predicted - control_broadcast
        
        # Penalize too-small changes (model predicting everything ~= control)
        de_loss = -torch.abs(delta).mean()  # Negative: want larger absolute changes
        
        # Combined
        total_loss = (
            self.alpha * mae_loss + 
            self.beta * triplet_loss + 
            self.gamma * de_loss
        )
        
        return total_loss, {
            'mae': mae_loss.item(),
            'triplet': triplet_loss.item(),
            'de': de_loss.item()
        }

class TripletPerturbationLoss(nn.Module):
    """
    Triplet Loss for Perturbation Discrimination
    
    For each prediction (anchor):
    - Positive: another cell with same perturbation → should be close
    - Negative: cell with different perturbation → should be far
    
    Goal: distance(anchor, positive) + margin < distance(anchor, negative)
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, predictions, perturbation_ids):
        """
        Args:
            predictions: (batch_size, n_genes)
            perturbation_ids: (batch_size,) - integer IDs
        """
        batch_size = predictions.size(0)
        loss = 0
        n_triplets = 0
        
        for i in range(batch_size):
            anchor = predictions[i]
            anchor_pert = perturbation_ids[i]
            
            # Find positive (same perturbation, different cell)
            positive_mask = (perturbation_ids == anchor_pert)
            positive_mask[i] = False  # Exclude anchor itself
            
            if positive_mask.sum() == 0:
                continue
            
            positive_idx = torch.where(positive_mask)[0][0]
            positive = predictions[positive_idx]
            
            # Find negative (different perturbation)
            negative_mask = perturbation_ids != anchor_pert
            
            if negative_mask.sum() == 0:
                continue
            
            negative_idx = torch.where(negative_mask)[0][0]
            negative = predictions[negative_idx]
            
            # Compute distances
            pos_dist = F.pairwise_distance(anchor.unsqueeze(0), positive.unsqueeze(0))
            neg_dist = F.pairwise_distance(anchor.unsqueeze(0), negative.unsqueeze(0))
            
            # Triplet loss: want pos_dist + margin < neg_dist
            triplet_loss = F.relu(pos_dist - neg_dist + self.margin)
            
            loss += triplet_loss
            n_triplets += 1
        
        return loss / max(n_triplets, 1)

# Alternative: Contrastive Loss (Simpler, also effective)
class ContrastiveLoss(nn.Module):
    """
    NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss
    Used in SimCLR and other contrastive learning methods
    """
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, predictions, perturbation_ids):
        # Normalize predictions
        predictions = F.normalize(predictions, dim=1)
        
        # Compute similarity matrix: (batch, batch)
        similarity_matrix = torch.mm(predictions, predictions.t()) / self.temperature
        
        # Create label matrix: 1 if same perturbation, 0 otherwise
        labels = (perturbation_ids.unsqueeze(0) == perturbation_ids.unsqueeze(1)).float()
        
        # Mask out diagonal (self-similarity)
        mask = torch.eye(labels.shape[0], device=labels.device).bool()
        labels = labels.masked_fill(mask, 0)
        
        # Contrastive loss
        # Maximize similarity for same perturbation, minimize for different
        loss = -torch.log(
            (similarity_matrix * labels).sum(1) / similarity_matrix.sum(1)
        ).mean()
        
        return loss
```

### **4.3 Key Challenges & Solutions**

**Challenge 1: High Dimensionality**
- Input: ~18,000 genes
- Output: ~18,000 genes
- Parameters needed: Potentially billions

**WINNER SOLUTION (1st Place - BioMap)**: Use pre-trained foundation models
- scFoundation/scGPT/Geneformer already learned low-dimensional representations
- Fine-tune instead of training from scratch
- Reduces parameters from billions to millions

**Challenge 2: Context Generalization (Transfer Learning)**
- Training: K562, A549, etc. (different cell types)
- Test: H1 hESCs (stem cells)
- Perturbations affect genes differently in different contexts

**WINNER SOLUTION**: 
1. Foundation models trained on 100M+ cells (diverse contexts)
2. Delta learning (predict changes, not absolutes)
3. Cell-type embeddings + adaptation layers

**Challenge 3: Data Sparsity & Noise**
- 80-90% zeros in expression matrix
- Technical noise (dropout, amplification bias)
- Biological noise (cell heterogeneity)

**Solution Approaches**:
- Foundation models handle sparsity (trained on massive scRNA-seq data)
- Data augmentation
- Denoising objectives in pre-training

**Challenge 4: Gene Regulatory Network Structure**
- Genes interact in complex, nonlinear ways
- Perturbation cascades through network
- Direct vs. indirect effects

**WINNER SOLUTION (General Insight)**: Hybrid models
- Combine deep learning (foundation models) with biological priors (GRNs)
- Graph neural networks on top of foundation encoders

### **4.4 Model Architecture Design Patterns (UPDATED)**

**Pattern 1: Foundation Model Fine-Tuning (1st Place Winner Strategy)**

```python
class FoundationModelAdapter(nn.Module):
    """
    Adapter architecture for fine-tuning foundation models
    
    Key Strategy (BioMap - 1st Place):
    - Use pre-trained scFoundation/scGPT as frozen encoder
    - Add lightweight trainable layers for perturbation task
    - Predict delta (change) rather than absolute expression
    """
    def __init__(
        self,
        foundation_model,
        n_perturbations=150,
        n_genes=18000,
        adapter_dim=512,
        freeze_foundation=True
    ):
        super().__init__()
        
        # Pre-trained foundation model (encoder)
        self.foundation_encoder = foundation_model
        
        if freeze_foundation:
            # Freeze foundation weights (only train adapter)
            for param in self.foundation_encoder.parameters():
                param.requires_grad = False
        
        self.hidden_dim = foundation_model.config.hidden_size  # e.g., 512 or 1024
        
        # Perturbation embedding
        self.perturbation_embedding = nn.Embedding(n_perturbations, adapter_dim)
        
        # Adapter layers (trainable)
        self.adapter = nn.Sequential(
            nn.Linear(self.hidden_dim + adapter_dim, adapter_dim),
            nn.LayerNorm(adapter_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(adapter_dim, adapter_dim),
            nn.LayerNorm(adapter_dim),
            nn.ReLU()
        )
        
        # Delta prediction head (predict change, not absolute)
        self.delta_head = nn.Sequential(
            nn.Linear(adapter_dim, adapter_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(adapter_dim * 2, n_genes)
        )
    
    def forward(self, control_expression, perturbation_id):
        """
        Args:
            control_expression: (batch, n_genes) - baseline expression
            perturbation_id: (batch,) - which gene is perturbed
        
        Returns:
            perturbed_expression: (batch, n_genes) - predicted expression
            delta_prediction: (batch, n_genes) - predicted change
        """
        batch_size = control_expression.size(0)
        
        # Encode baseline expression using foundation model (no gradient)
        with torch.no_grad() if self.training else torch.enable_grad():
            # Foundation models typically expect: (batch, genes, 1) or specific format
            foundation_encoding = self.foundation_encoder(
                control_expression,
                return_hidden=True
            )  # (batch, hidden_dim)
        
        # Get perturbation embedding
        pert_embedding = self.perturbation_embedding(perturbation_id)  # (batch, adapter_dim)
        
        # Combine encodings
        combined = torch.cat([foundation_encoding, pert_embedding], dim=1)
        
        # Adapter transformation
        adapted_features = self.adapter(combined)
        
        # Predict delta (change from control)
        delta_prediction = self.delta_head(adapted_features)
        
        # Final prediction: control + delta
        perturbed_expression = control_expression + delta_prediction
        
        return perturbed_expression, delta_prediction

# Loading pre-trained foundation models
def load_foundation_model(model_name='scgpt', device='cuda'):
    """
    Load pre-trained single-cell foundation model
    
    Available models:
    - scGPT: GPT-style decoder, trained on ~10M cells
    - Geneformer: BERT-style encoder, trained on ~30M cells
    - scFoundation: Large-scale model (1st place winner used this)
    """
    if model_name == 'scgpt':
        try:
            from scgpt import scGPT
            model = scGPT.load_from_pretrained(
                model_dir="path/to/scGPT-human",
                model_config_file="config.json"
            )
        except ImportError:
            print("scGPT not installed. Install with: pip install scgpt-pytorch")
            return None
    
    elif model_name == 'geneformer':
        try:
            from transformers import BertModel, BertConfig
            model = BertModel.from_pretrained("ctheodoris/Geneformer")
        except ImportError:
            print("Geneformer requires transformers. Install with: pip install transformers")
            return None
    
    elif model_name == 'scfoundation':
        # scFoundation may require specific access/installation
        # Check Arc Institute or BioMap publications for access
        try:
            from scfoundation import load_model
            model = load_model("scfoundation-large")
        except ImportError:
            print("scFoundation not publicly available or requires specific installation")
            return None
    
    return model.to(device)
```

**Pattern 2: Hybrid GNN + Foundation Model**

```python
class HybridFoundationGNN(nn.Module):
    """
    Combine foundation model with biological graph neural network
    
    Key Insight (General Winner Strategy):
    - Foundation model learns general cell representations
    - GNN propagates perturbation through biological network
    - Hybrid approach beats pure black-box models
    """
    def __init__(
        self,
        foundation_model,
        grn_edge_index,
        grn_edge_attr,
        n_genes=18000,
        gnn_hidden_dim=256,
        n_gnn_layers=3
    ):
        super().__init__()
        
        # Foundation encoder (frozen)
        self.foundation_encoder = foundation_model
        for param in self.foundation_encoder.parameters():
            param.requires_grad = False
        
        # Gene regulatory network structure
        self.register_buffer('edge_index', grn_edge_index)
        self.register_buffer('edge_attr', grn_edge_attr)
        
        # Initial gene feature projection
        self.gene_projection = nn.Linear(
            foundation_model.config.hidden_size,
            gnn_hidden_dim
        )
        
        # Graph Neural Network layers
        from torch_geometric.nn import GATConv
        
        self.gnn_layers = nn.ModuleList([
            GATConv(
                gnn_hidden_dim,
                gnn_hidden_dim,
                heads=4,
                concat=False,
                edge_dim=grn_edge_attr.size(1) if grn_edge_attr is not None else None
            )
            for _ in range(n_gnn_layers)
        ])
        
        # Perturbation injection layer
        self.perturbation_signal = nn.Parameter(torch.randn(gnn_hidden_dim))
        
        # Output head
        self.output = nn.Sequential(
            nn.Linear(gnn_hidden_dim, gnn_hidden_dim),
            nn.ReLU(),
            nn.Linear(gnn_hidden_dim, 1)  # Predict delta per gene
        )
    
    def forward(self, control_expression, perturbation_idx):
        """
        Args:
            control_expression: (batch, n_genes)
            perturbation_idx: (batch,) - which gene index is perturbed
        """
        batch_size = control_expression.size(0)
        n_genes = control_expression.size(1)
        
        # Encode with foundation model
        with torch.no_grad():
            foundation_features = self.foundation_encoder(control_expression)
        
        # Project to gene-level features
        gene_features = self.gene_projection(foundation_features)  # (batch, gnn_hidden_dim)
        
        # Expand to per-gene: (batch, n_genes, gnn_hidden_dim)
        gene_features = gene_features.unsqueeze(1).repeat(1, n_genes, 1)
        
        # Initialize with baseline expression information
        expr_scaled = control_expression.unsqueeze(-1)  # (batch, n_genes, 1)
        gene_features = gene_features + expr_scaled * 0.1  # Small scaling
        
        # Inject perturbation signal at target gene
        for b in range(batch_size):
            gene_features[b, perturbation_idx[b], :] += self.perturbation_signal
        
        # Propagate through GNN (process each batch separately)
        predictions = []
        for b in range(batch_size):
            node_features = gene_features[b]  # (n_genes, gnn_hidden_dim)
            
            # GNN propagation
            for gnn_layer in self.gnn_layers:
                node_features = gnn_layer(
                    node_features,
                    self.edge_index,
                    edge_attr=self.edge_attr
                )
                node_features = F.relu(node_features)
            
            # Predict delta for each gene
            delta = self.output(node_features).squeeze(-1)  # (n_genes,)
            predictions.append(delta)
        
        delta_predictions = torch.stack(predictions)  # (batch, n_genes)
        
        # Final prediction
        perturbed_expression = control_expression + delta_predictions
        
        return perturbed_expression, delta_predictions
```

**Pattern 3: Statistical Baseline (3rd Place Winner - Outlier)**

```python
class LinearRegressionBaseline:
    """
    Simple but effective baseline from 3rd place winner
    
    Key Insight: Often beats complex neural networks
    
    Approach:
    - For each gene, fit linear regression: delta_gene = f(perturbation_features)
    - Perturbation features: target gene's expression, GO terms, network degree
    """
    def __init__(self, use_biological_features=True):
        self.use_biological_features = use_biological_features
        self.gene_models = {}  # One model per gene
        self.feature_extractor = BiologicalFeatureExtractor() if use_biological_features else None
    
    def fit(self, train_data):
        """
        Train one linear model per gene
        """
        from sklearn.linear_model import Ridge
        
        n_genes = train_data.n_vars
        
        # Extract features for each perturbation
        X_train = []  # Features for each perturbation
        y_train = {gene_idx: [] for gene_idx in range(n_genes)}  # Target deltas per gene
        
        control_mean = train_data[train_data.obs['is_control'] == True].X.mean(axis=0)
        
        for pert in train_data.obs['perturbation'].unique():
            if pert == 'CONTROL':
                continue
            
            # Get perturbation features
            if self.use_biological_features:
                features = self.feature_extractor.extract(pert, control_mean)
            else:
                # Simple: one-hot encoding of perturbation ID
                features = self.perturbation_onehot(pert)
            
            X_train.append(features)
            
            # Get delta for each gene
            pert_cells = train_data[train_data.obs['perturbation'] == pert]
            pert_mean = pert_cells.X.mean(axis=0)
            delta = pert_mean - control_mean
            
            for gene_idx in range(n_genes):
                y_train[gene_idx].append(delta[gene_idx])
        
        X_train = np.array(X_train)
        
        # Train one model per gene
        print(f"Training {n_genes} linear models...")
        for gene_idx in tqdm(range(n_genes)):
            y = np.array(y_train[gene_idx])
            
            model = Ridge(alpha=1.0)
            model.fit(X_train, y)
            
            self.gene_models[gene_idx] = model
    
    def predict(self, perturbation, control_expression, n_cells=100):
        """
        Predict for a new perturbation
        """
        # Extract features
        if self.use_biological_features:
            features = self.feature_extractor.extract(perturbation, control_expression)
        else:
            features = self.perturbation_onehot(perturbation)
        
        features = features.reshape(1, -1)
        
        # Predict delta for each gene
        delta = np.zeros(len(self.gene_models))
        for gene_idx, model in self.gene_models.items():
            delta[gene_idx] = model.predict(features)[0]
        
        # Generate multiple cells (sample around prediction)
        predictions = []
        for _ in range(n_cells):
            # Add small noise to create population
            noise = np.random.normal(0, 0.1, delta.shape)
            cell_delta = delta + noise
            
            cell_prediction = control_expression + cell_delta
            predictions.append(cell_prediction)
        
        return np.array(predictions)

class BiologicalFeatureExtractor:
    """
    Extract biologically-informed features for perturbations
    """
    def __init__(self):
        self.grn = self.load_gene_regulatory_network()
        self.go_terms = self.load_go_annotations()
    
    def extract(self, gene_name, control_expression):
        """
        Extract features for a gene perturbation
        
        Features:
        - Baseline expression of target gene
        - Network degree (how many genes does it regulate?)
        - GO term embeddings
        - Pathway memberships
        """
        features = []
        
        # 1. Target gene baseline expression
        gene_idx = self.get_gene_index(gene_name)
        features.append(control_expression[gene_idx])
        
        # 2. Network properties
        degree = self.grn.degree(gene_name)
        betweenness = self.grn.betweenness_centrality(gene_name)
        features.extend([degree, betweenness])
        
        # 3. GO term binary features (is gene in this pathway?)
        go_features = self.go_terms.get_binary_vector(gene_name)
        features.extend(go_features)
        
        return np.array(features)
```

### **4.5 Training Strategies (UPDATED)**

**Strategy 1: Foundation Model Fine-Tuning (CRITICAL)**

```python
def finetune_foundation_model(
    foundation_model,
    h1_train_data,
    n_epochs=50,
    lr=1e-5,  # Very small learning rate
    batch_size=32,
    device='cuda'
):
    """
    Fine-tune pre-trained foundation model on H1 hESC data
    
    Key Points (from 1st place winner):
    - Start from pre-trained weights (100M+ cells)
    - Use very small learning rate (1e-5 to 1e-6)
    - Short fine-tuning (50 epochs sufficient)
    - Focus on adapter layers, not full model
    """
    # Create adapter model
    adapter = FoundationModelAdapter(
        foundation_model=foundation_model,
        n_perturbations=150,
        freeze_foundation=True  # Only train adapter
    ).to(device)
    
    # Optimizer: only adapter parameters
    trainable_params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=0.01
    )
    
    # Composite loss (metric-optimized)
    criterion = CompositeChallengeOptimizedLoss(
        alpha=1.0,  # MAE
        beta=0.5,   # Perturbation discrimination
        gamma=0.3   # Differential expression
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2
    )
    
    # Training loop
    for epoch in range(n_epochs):
        adapter.train()
        epoch_loss = 0
        
        for batch in h1_train_data:
            control_expr = batch['control_expression'].to(device)
            target_expr = batch['perturbed_expression'].to(device)
            pert_ids = batch['perturbation_id'].to(device)
            
            # Forward pass
            pred_expr, pred_delta = adapter(control_expr, pert_ids)
            
            # Composite loss
            loss, loss_components = criterion(
                pred_expr,
                target_expr,
                pert_ids,
                control_expr
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (important for fine-tuning)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()
        
        scheduler.step()
        
        # Log
        print(f"Epoch {epoch+1}/{n_epochs} - Loss: {epoch_loss/len(h1_train_data):.4f}")
        print(f"  MAE: {loss_components['mae']:.4f}")
        print(f"  Triplet: {loss_components['triplet']:.4f}")
        print(f"  DE: {loss_components['de']:.4f}")
    
    return adapter
```

**Strategy 2: Delta Learning Dataset**

```python
class DeltaLearningDataset(Dataset):
    """
    Dataset that predicts changes (delta) rather than absolute expression
    
    Key Insight: Delta is more transferable across cell types
    
    Example:
    - K562: Gene A expression = 5, After perturbation = 8 (delta = +3)
    - H1: Gene A expression = 7, After perturbation = ? (predict delta = +3, so output = 10)
    """
    def __init__(self, adata, perturbation_to_idx):
        self.adata = adata
        self.perturbation_to_idx = perturbation_to_idx
        
        # Calculate control mean (reference point)
        control_cells = adata[adata.obs['is_control'] == True]
        self.control_mean = control_cells.X.mean(axis=0)
        
        if isinstance(self.control_mean, np.matrix):
            self.control_mean = np.array(self.control_mean).flatten()
        
        # Get perturbed cells
        self.perturbed_data = adata[adata.obs['is_control'] == False]
    
    def __len__(self):
        return self.perturbed_data.n_obs
    
    def __getitem__(self, idx):
        # Get perturbed cell
        perturbed_cell = self.perturbed_data[idx]
        perturbation_name = perturbed_cell.obs['perturbation'].values[0]
        
        # Get expression values
        control_expr = self.control_mean
        perturbed_expr = np.array(perturbed_cell.X.toarray()).flatten()
        
        # Calculate delta (KEY: this is what we predict)
        delta = perturbed_expr - control_expr
        
        return {
            'control_expression': torch.FloatTensor(control_expr),
            'perturbed_expression': torch.FloatTensor(perturbed_expr),
            'delta_expression': torch.FloatTensor(delta),  # NEW: target
            'perturbation_id': torch.LongTensor([self.perturbation_to_idx[perturbation_name]]).squeeze(),
            'perturbation_name': perturbation_name
        }

# Training with delta predictions
def train_with_delta_learning(model, train_loader, val_loader, device='cuda'):
    """
    Train model to predict delta (change) rather than absolute expression
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.L1Loss()  # MAE on delta
    
    for epoch in range(n_epochs):
        model.train()
        
        for batch in train_loader:
            control = batch['control_expression'].to(device)
            target_delta = batch['delta_expression'].to(device)
            pert_id = batch['perturbation_id'].to(device)
            
            # Model predicts delta
            predicted_expr, predicted_delta = model(control, pert_id)
            
            # Loss on delta (more transferable than absolute expression)
            loss = criterion(predicted_delta, target_delta)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

**Strategy 3: Data Augmentation (Enhanced)**

```python
def augment_perturbation_data(adata, augmentation_factor=3):
    """
    Augment training data to increase sample size
    
    Techniques:
    1. Add realistic noise to expression values
    2. Mixup between cells of same perturbation
    3. Interpolate between control and perturbed states
    """
    augmented_cells = []
    augmented_obs = []
    
    for pert in adata.obs['perturbation'].unique():
        if pert == 'CONTROL':
            continue
        
        pert_cells = adata[adata.obs['perturbation'] == pert]
        n_original = pert_cells.n_obs
        
        for aug_idx in range(augmentation_factor):
            if aug_idx == 0:
                # Original data
                augmented_cells.append(pert_cells.X)
                augmented_obs.extend([{'perturbation': pert, 'is_control': False, 'augmented': False}] * n_original)
            
            elif aug_idx == 1:
                # Add Gaussian noise
                noisy_expr = pert_cells.X + np.random.normal(0, 0.1, pert_cells.X.shape)
                augmented_cells.append(noisy_expr)
                augmented_obs.extend([{'perturbation': pert, 'is_control': False, 'augmented': True}] * n_original)
            
            elif aug_idx == 2:
                # Mixup: interpolate between pairs of cells
                indices = np.random.permutation(n_original)
                lambda_mix = np.random.beta(0.4, 0.4, n_original)
                
                mixed_expr = []
                for i, idx in enumerate(indices):
                    cell1 = pert_cells.X[i]
                    cell2 = pert_cells.X[idx]
                    mixed = lambda_mix[i] * cell1 + (1 - lambda_mix[i]) * cell2
                    mixed_expr.append(mixed)
                
                mixed_expr = np.vstack(mixed_expr)
                augmented_cells.append(mixed_expr)
                augmented_obs.extend([{'perturbation': pert, 'is_control': False, 'augmented': True}] * n_original)
    
    # Combine into new AnnData
    X_augmented = np.vstack([np.array(x.toarray()) if hasattr(x, 'toarray') else x for x in augmented_cells])
    obs_augmented = pd.DataFrame(augmented_obs)
    
    adata_augmented = ad.AnnData(X=X_augmented, obs=obs_augmented, var=adata.var)
    
    return adata_augmented
```

***

## **PART 5: IMPLEMENTATION ROADMAP (REVISED WITH WINNER STRATEGIES)**

### **5.1 Environment Setup**

```bash
# Create conda environment
conda create -n virtual_cell python=3.10
conda activate virtual_cell

# Install PyTorch (with CUDA support)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install scRNA-seq tools
pip install scanpy anndata numpy pandas matplotlib seaborn

# Install foundation models (CRITICAL - NEW)
# Option 1: scGPT
pip install scgpt

# Option 2: Geneformer
pip install transformers datasets

# Option 3: scFoundation (if available)
# Check https://github.com/biomap-research/scFoundation for installation

# Install graph libraries (for GNN)
pip install torch-geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

# Install challenge evaluation tools
pip install cell-eval

# Install utilities
pip install scikit-learn scipy tqdm wandb jupyterlab
pip install bioservices mygene goatools  # For biological annotations
```

**File Structure**
```
virtual_cell_project/
│
├── data/
│   ├── raw/
│   │   ├── train.h5ad
│   │   ├── val.h5ad
│   │   └── test.h5ad
│   ├── processed/
│   └── external/
│       ├── k562_perturb.h5ad
│       └── replogle2022.h5ad
│
├── models/
│   ├── pretrained/
│   │   ├── scgpt/              # Pre-trained foundation models
│   │   ├── geneformer/
│   │   └── scfoundation/
│   └── checkpoints/
│       └── best_adapter.pt
│
├── src/
│   ├── models/
│   │   ├── baseline.py          # Statistical baselines
│   │   ├── foundation_adapter.py # Foundation model fine-tuning
│   │   ├── hybrid_gnn.py        # GNN + foundation model
│   │   └── losses.py            # Metric-optimized losses
│   ├── data/
│   │   ├── dataset.py           # Delta learning dataset
│   │   ├── preprocessing.py
│   │   └── augmentation.py
│   ├── training/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── utils.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── biological/
│       ├── grn_loader.py        # Gene regulatory networks
│       ├── go_annotations.py    # Gene Ontology
│       └── pathway_analysis.py
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_foundation_model_test.ipynb  # NEW
│   └── 04_model_dev.ipynb
│
├── configs/
│   └── config.yaml
│
├── scripts/
│   ├── download_data.py
│   ├── download_foundation_models.py   # NEW
│   ├── preprocess.py
│   └── submit.py
│
├── requirements.txt
└── README.md
```

### **5.2 Updated 12-Week Implementation Plan**

**WEEK 1: Data & Statistical Baselines (CRITICAL FOUNDATION)**

**Day 1-2: Environment Setup & Data Loading**
```python
# scripts/setup_environment.py
import anndata as ad
import scanpy as sc

def load_virtual_cell_data():
    # Download from virtualcellchallenge.org
    train_data = ad.read_h5ad('data/raw/train.h5ad')
    
    print(f"Training data: {train_data.n_obs} cells, {train_data.n_vars} genes")
    print(f"Perturbations: {train_data.obs['perturbation'].nunique()}")
    
    # Basic QC
    sc.pp.calculate_qc_metrics(train_data, inplace=True)
    
    return train_data

if __name__ == '__main__':
    data = load_virtual_cell_data()
```

**Day 3-4: Exploratory Data Analysis**
```python
# notebooks/01_eda.ipynb

# Key analyses:
# 1. Expression distributions
# 2. Perturbation effects (which genes are most affected?)
# 3. UMAP visualization colored by perturbation
# 4. Correlation between perturbations
# 5. Identify highly variable genes
```

**Day 5-7: Statistical Baselines (3rd Place Strategy)**
```python
# src/models/baseline.py

# Implement THREE baselines:
# 1. Cell-mean baseline (simplest)
# 2. Perturbation-specific mean
# 3. Linear regression per gene (competitive!)

# Expected baseline scores (from competition):
# - DES: ~0.105
# - PDS: ~0.514
# - MAE: ~0.264
```

**WEEK 2: Foundation Model Setup (NEW - CRITICAL)**

**Day 8-10: Download & Test Foundation Models**
```python
# scripts/download_foundation_models.py

def setup_scgpt():
    """
    Download and test scGPT pre-trained model
    """
    from scgpt import scGPT
    
    # Download pre-trained weights
    model = scGPT.load_from_pretrained(
        model_dir="models/pretrained/scgpt",
        model_config_file="config.json"
    )
    
    print(f"Loaded scGPT with {model.num_parameters()} parameters")
    
    # Test inference
    test_expr = torch.randn(32, 18000)  # Batch of 32 cells
    with torch.no_grad():
        encoding = model(test_expr, return_hidden=True)
    
    print(f"Encoding shape: {encoding.shape}")
    
    return model

def setup_geneformer():
    """
    Download and test Geneformer
    """
    from transformers import BertModel
    
    model = BertModel.from_pretrained("ctheodoris/Geneformer")
    
    print(f"Loaded Geneformer with {model.num_parameters()} parameters")
    
    return model

# Run setup
if __name__ == '__main__':
    print("Setting up scGPT...")
    scgpt_model = setup_scgpt()
    
    print("\nSetting up Geneformer...")
    geneformer_model = setup_geneformer()
    
    print("\nFoundation models ready!")
```

**Day 11-14: Create Adapter Architecture**
```python
# src/models/foundation_adapter.py

# Implement FoundationModelAdapter class (see Pattern 1)
# Test forward pass with dummy data
# Verify gradient flow only in adapter layers
```

**WEEK 3-4: Fine-Tuning Foundation Model**

**Day 15-21: First Fine-Tuning Run**
```python
# src/training/finetune_foundation.py

# Implement:
# 1. DeltaLearningDataset (predict changes, not absolutes)
# 2. CompositeChallengeOptimizedLoss (metric-optimized)
# 3. Fine-tuning training loop

# Training parameters (from 1st place winner strategy):
# - Learning rate: 1e-5 (very small)
# - Epochs: 50 (short fine-tuning)
# - Batch size: 32
# - Freeze foundation encoder, train adapter only
```

**Day 22-28: Evaluation & Hyperparameter Tuning**
```python
# Evaluate on validation set
# Compute DES, PDS, MAE
# Compare against baselines

# Expected performance after Week 4:
# - Should beat baselines by 50-100%
# - Overall score: ~15-18 (respectable)
```

**WEEK 5-6: Biological Integration (Hybrid Approach)**

**Day 29-35: Build Gene Regulatory Network**
```python
# src/biological/grn_loader.py

def build_grn():
    """
    Download STRING network and convert to graph
    """
    # Download STRING interactions (confidence > 400)
    # Convert to PyTorch Geometric format
    # Map to challenge gene list
    
    return edge_index, edge_attr
```

**Day 36-42: Implement Hybrid GNN Model**
```python
# src/models/hybrid_gnn.py

# Implement HybridFoundationGNN (see Pattern 2)
# Combines foundation encoder + GNN propagation
# Test on training data
```

**WEEK 7-8: Advanced Training & Optimization**

**Day 43-49: Train Hybrid Model**
```python
# Train HybridFoundationGNN with:
# - Composite loss (MAE + triplet + DE)
# - Delta learning
# - Data augmentation

# Expected performance:
# - Overall score: ~20-22 (competitive with winners)
```

**Day 50-56: Loss Function Tuning**
```python
# Tune loss weights (alpha, beta, gamma)
# Grid search or Bayesian optimization

# Find optimal balance:
# - MAE (reconstruction accuracy)
# - Triplet loss (perturbation discrimination)
# - DE loss (force meaningful changes)
```

**WEEK 9-10: Ablation Studies & Ensembles**

**Day 57-63: Ablation Study**
```python
# Systematically test:
# 1. Foundation model alone (no GNN)
# 2. Foundation + GNN (no contrastive loss)
# 3. Foundation + GNN + contrastive (full model)
# 4. Different foundation models (scGPT vs Geneformer)
# 5. Delta learning vs absolute prediction

# Document which components contribute most
```

**Day 64-70: Ensemble Methods**
```python
# Train 3-5 models with different:
# - Random seeds
# - Foundation models (scGPT, Geneformer)
# - Architectures (adapter-only, hybrid GNN)

# Ensemble predictions (weighted average)
# Expected boost: +2-5% overall score
```

**WEEK 11-12: Final Evaluation & Submission Prep**

**Day 71-77: Comprehensive Evaluation**
```python
# Evaluate on test set (if available) or cross-validation
# Compute all metrics with confidence intervals
# Error analysis: which perturbations fail? why?

# Generate final predictions
# Verify submission format
```

**Day 78-84: Documentation & Analysis**
```python
# Create submission file
# Write technical report
# Biological interpretation of results
# Prepare code repository for publication
```

**WEEK 13-14: Writing & Submission**

### **5.3 Expected Performance Milestones**

**After Week 2 (Baselines)**:
- DES: ~0.105 (baseline)
- PDS: ~0.514 (baseline)
- MAE: ~0.264 (baseline)
- Overall Score: ~0 (by definition)

**After Week 4 (Foundation Fine-Tuning)**:
- DES: ~0.20-0.25 (+90-140%)
- PDS: ~0.65-0.70 (+25-35%)
- MAE: ~0.19-0.21 (+20-30% improvement)
- Overall Score: ~15-18

**After Week 8 (Hybrid GNN + Optimization)**:
- DES: ~0.27-0.30 (+150-180%)
- PDS: ~0.72-0.77 (+40-50%)
- MAE: ~0.17-0.19 (+35-45% improvement)
- Overall Score: ~20-23 (competitive with winners)

**After Week 10 (Ensemble)**:
- Overall Score: ~22-25 (top-tier competitive)

***

## **PART 6: BIOLOGICAL KNOWLEDGE INTEGRATION**

### **6.1 Gene Regulatory Network Databases**

**STRING Database**
```python
# Download STRING interactions
import requests
import pandas as pd

def download_string_network(organism=9606, score_threshold=400):
    """
    Download protein-protein interaction network from STRING
    
    Args:
        organism: 9606 for Homo sapiens
        score_threshold: confidence score 0-1000 (400 = medium confidence)
    """
    url = f"https://stringdb-downloads.org/download/protein.links.v12.0/{organism}.protein.links.v12.0.txt.gz"
    
    # Download and parse
    df = pd.read_csv(url, sep=' ')
    
    # Filter by confidence
    df = df[df['combined_score'] >= score_threshold]
    
    print(f"Downloaded {len(df)} interactions with score >= {score_threshold}")
    
    return df

# Convert to PyTorch Geometric format
def string_to_graph(string_df, gene_list):
    """
    Convert STRING network to graph structure for GNN
    """
    import torch
    
    # Map genes to indices
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}
    
    # Create edge list
    edges = []
    edge_weights = []
    
    for _, row in string_df.iterrows():
        gene1, gene2 = row['protein1'], row['protein2']
        
        # Map STRING IDs to gene names (requires mapping file)
        gene1_name = map_string_to_gene(gene1)
        gene2_name = map_string_to_gene(gene2)
        
        if gene1_name in gene_to_idx and gene2_name in gene_to_idx:
            i, j = gene_to_idx[gene1_name], gene_to_idx[gene2_name]
            edges.append([i, j])
            edges.append([j, i])  # Undirected graph
            
            # Normalize confidence score to [0, 1]
            weight = row['combined_score'] / 1000.0
            edge_weights.extend([weight, weight])
    
    edge_index = torch.LongTensor(edges).t()
    edge_attr = torch.FloatTensor(edge_weights).unsqueeze(-1)
    
    print(f"Created graph with {edge_index.size(1)} edges")
    
    return edge_index, edge_attr
```

**Gene Ontology (GO) Terms**
```python
from goatools import obo_parser
import mygene

def load_gene_ontology():
    """
    Load GO annotations for biological context
    """
    # Download GO database
    go_obo = "http://geneontology.org/ontology/go-basic.obo"
    go = obo_parser.GODag(go_obo)
    
    return go

def get_gene_go_terms(gene_name):
    """
    Get GO terms associated with a gene
    """
    mg = mygene.MyGeneInfo()
    
    gene_info = mg.query(gene_name, fields='go', species='human')
    
    if 'hits' in gene_info and len(gene_info['hits']) > 0:
        go_terms = gene_info['hits'][0].get('go', {})
        return go_terms
    
    return {}

def create_gene_features_from_go(gene_list):
    """
    Create feature vectors for genes based on GO terms
    """
    from sklearn.preprocessing import MultiLabelBinarizer
    
    # Get GO terms for all genes
    gene_go_dict = {}
    for gene in gene_list:
        go_terms = get_gene_go_terms(gene)
        gene_go_dict[gene] = list(go_terms.keys()) if go_terms else []
    
    # Create binary feature vectors
    mlb = MultiLabelBinarizer()
    go_features = mlb.fit_transform([gene_go_dict[g] for g in gene_list])
    
    return go_features
```

### **6.2 Pathway Analysis**

```python
import gseapy as gp

def pathway_enrichment_analysis(deg_list, background_genes):
    """
    Identify enriched pathways in differentially expressed genes
    """
    enr = gp.enrichr(
        gene_list=deg_list,
        gene_sets='KEGG_2021_Human',
        organism='Human',
        background=background_genes
    )
    
    return enr.results

def pathway_based_gene_grouping(gene_list):
    """
    Group genes into pathway modules for module-level modeling
    """
    from bioservices import KEGG
    k = KEGG()
    
    # Get all human pathways
    pathways = k.list("pathway", organism="hsa")
    
    # Map genes to pathways
    gene_to_pathways = {}
    pathway_to_genes = {}
    
    for pathway_id, pathway_name in pathways.items():
        genes_in_pathway = k.get(pathway_id)
        
        for gene in genes_in_pathway:
            if gene in gene_list:
                if gene not in gene_to_pathways:
                    gene_to_pathways[gene] = []
                gene_to_pathways[gene].append(pathway_id)
                
                if pathway_id not in pathway_to_genes:
                    pathway_to_genes[pathway_id] = []
                pathway_to_genes[pathway_id].append(gene)
    
    return gene_to_pathways, pathway_to_genes
```

***

## **PART 7: EVALUATION & DEBUGGING**

### **7.1 Common Issues & Solutions**

**Issue 1: Foundation Model Out of Memory**

```python
# Problem: Foundation models are large (1-10GB)
# Solution: Use gradient checkpointing and mixed precision

from torch.cuda.amp import autocast, GradScaler

# Enable gradient checkpointing
foundation_model.gradient_checkpointing_enable()

# Mixed precision training
scaler = GradScaler()

for batch in dataloader:
    optimizer.zero_grad()
    
    with autocast():
        output = model(batch)
        loss = criterion(output, target)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

**Issue 2: Foundation Model Incompatible with Dataset**

```python
# Problem: Foundation models expect specific input format
# Solution: Preprocess data to match expected format

def preprocess_for_foundation_model(adata, model_type='scgpt'):
    """
    Convert AnnData to foundation model input format
    """
    if model_type == 'scgpt':
        # scGPT expects: (batch, genes, 1)
        X = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
        X = torch.FloatTensor(X).unsqueeze(-1)
        
    elif model_type == 'geneformer':
        # Geneformer expects: tokenized gene IDs (rank-ordered)
        # Genes sorted by expression level
        X = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
        gene_ranks = np.argsort(-X, axis=1)  # Descending order
        X = torch.LongTensor(gene_ranks)
    
    return X
```

**Issue 3: PDS Score Not Improving**

```python
# Problem: Model predicts similar responses for all perturbations
# Solution: Increase triplet loss weight, verify perturbation embedding

# Check if perturbation embeddings are being used
def check_perturbation_embeddings(model):
    """
    Verify that different perturbations have distinct embeddings
    """
    # Get embeddings for all perturbations
    embeddings = model.perturbation_embedding.weight.data
    
    # Compute pairwise distances
    from sklearn.metrics import pairwise_distances
    distances = pairwise_distances(embeddings.cpu().numpy())
    
    # Should have high variance (distinct embeddings)
    print(f"Embedding distance mean: {distances.mean():.4f}")
    print(f"Embedding distance std: {distances.std():.4f}")
    
    if distances.std() < 0.1:
        print("WARNING: Perturbation embeddings are too similar!")
        print("Try: Increase embedding dimension or triplet loss weight")
```

**Issue 4: Overfitting to Training Perturbations**

```python
# Solution: Stronger regularization and cross-perturbation validation

# 1. Increase weight decay
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)

# 2. Use perturbation-aware cross-validation
from sklearn.model_selection import KFold

perturbations = train_data.obs['perturbation'].unique()
kf = KFold(n_splits=5, shuffle=True)

for fold, (train_perts, val_perts) in enumerate(kf.split(perturbations)):
    train_data_fold = train_data[train_data.obs['perturbation'].isin(perturbations[train_perts])]
    val_data_fold = train_data[train_data.obs['perturbation'].isin(perturbations[val_perts])]
    
    # Train and evaluate
```

### **7.2 Ablation Study Framework**

```python
def comprehensive_ablation_study(base_config, train_data, val_data):
    """
    Systematically test components to understand importance
    """
    results = {}
    
    # Baseline: Statistical method
    print("Testing statistical baseline...")
    baseline_model = LinearRegressionBaseline()
    baseline_model.fit(train_data)
    baseline_score = evaluate_model(baseline_model, val_data)
    results['statistical_baseline'] = baseline_score
    
    # Ablation 1: Foundation model alone (no adapter, no GNN)
    print("Testing foundation model alone...")
    foundation_only = FoundationModelDirect()
    foundation_only_score = train_and_evaluate(foundation_only, train_data, val_data)
    results['foundation_only'] = foundation_only_score
    
    # Ablation 2: Foundation + Adapter (no GNN)
    print("Testing foundation + adapter...")
    foundation_adapter = FoundationModelAdapter(use_gnn=False)
    adapter_score = train_and_evaluate(foundation_adapter, train_data, val_data)
    results['foundation_adapter'] = adapter_score
    
    # Ablation 3: Foundation + Adapter + GNN (no contrastive loss)
    print("Testing hybrid model without contrastive loss...")
    hybrid_no_contrastive = HybridFoundationGNN(use_contrastive_loss=False)
    hybrid_nc_score = train_and_evaluate(hybrid_no_contrastive, train_data, val_data)
    results['hybrid_no_contrastive'] = hybrid_nc_score
    
    # Ablation 4: Full model (Foundation + Adapter + GNN + Contrastive)
    print("Testing full model...")
    full_model = HybridFoundationGNN(use_contrastive_loss=True)
    full_score = train_and_evaluate(full_model, train_data, val_data)
    results['full_model'] = full_score
    
    # Ablation 5: Absolute vs Delta Learning
    print("Testing absolute expression prediction...")
    absolute_model = HybridFoundationGNN(predict_delta=False)
    absolute_score = train_and_evaluate(absolute_model, train_data, val_data)
    results['absolute_prediction'] = absolute_score
    
    # Print summary table
    print("\n" + "="*80)
    print("ABLATION STUDY RESULTS")
    print("="*80)
    print(f"{'Model Variant':<40} {'DES':>10} {'PDS':>10} {'MAE':>10} {'Overall':>10}")
    print("-"*80)
    
    for name, scores in results.items():
        print(f"{name:<40} {scores['DES']:>10.3f} {scores['PDS']:>10.3f} {scores['MAE']:>10.3f} {scores['overall']:>10.3f}")
    
    print("="*80)
    
    return results
```

***

## **PART 8: SUBMISSION & DEPLOYMENT**

### **8.1 Generate Submission File**

```python
# scripts/generate_submission.py

import torch
import anndata as ad
import pandas as pd
import numpy as np
from cell_eval import prep

def generate_submission(model, test_perturbations, control_data, output_path='submission.vcc'):
    """
    Generate submission file for Virtual Cell Challenge
    
    Args:
        model: Trained model (foundation adapter or hybrid)
        test_perturbations: List of perturbation gene names to predict
        control_data: AnnData with control H1 hESC cells
        output_path: Where to save submission file
    """
    model.eval()
    device = next(model.parameters()).device
    
    # Calculate control mean
    control_mean = control_data.X.mean(axis=0)
    if isinstance(control_mean, np.matrix):
        control_mean = np.array(control_mean).flatten()
    
    # Storage for predictions
    all_predictions = []
    all_obs = []
    
    # Generate predictions for each perturbation
    for pert_idx, pert_name in enumerate(test_perturbations):
        print(f"Predicting perturbation {pert_idx+1}/{len(test_perturbations)}: {pert_name}")
        
        # Convert control to tensor
        control_tensor = torch.FloatTensor(control_mean).unsqueeze(0).to(device)
        
        # Perturbation ID
        pert_id = torch.LongTensor([pert_idx]).to(device)
        
        # Generate multiple cells (100 per perturbation)
        n_cells = 100
        control_batch = control_tensor.repeat(n_cells, 1)
        pert_batch = pert_id.repeat(n_cells)
        
        with torch.no_grad():
            if hasattr(model, 'predict_with_uncertainty'):
                # Sample from learned distribution
                predicted = model.predict_with_uncertainty(control_batch, pert_batch, n_samples=n_cells)
            else:
                # Standard prediction + add small noise for population
                predicted, _ = model(control_batch, pert_batch)
                
                # Add biological noise to create realistic population
                noise = torch.randn_like(predicted) * 0.05
                predicted = predicted + noise
            
            predicted = predicted.cpu().numpy()
        
        # Ensure log-normalized format
        # (models should output this, but verify)
        predicted = np.clip(predicted, 0, None)  # Non-negative
        
        # Store predictions
        all_predictions.append(predicted)
        
        # Create observation metadata
        for cell_idx in range(n_cells):
            all_obs.append({
                'perturbation': pert_name,
                'is_control': False,
                'cell_id': f"{pert_name}_cell_{cell_idx}"
            })
    
    # Add control cells
    n_control_cells = 500
    if control_data.n_obs >= n_control_cells:
        control_sample_idx = np.random.choice(control_data.n_obs, n_control_cells, replace=False)
    else:
        control_sample_idx = np.arange(control_data.n_obs)
    
    control_cells = control_data[control_sample_idx]
    control_expr = control_cells.X.toarray() if hasattr(control_cells.X, 'toarray') else control_cells.X
    all_predictions.append(control_expr)
    
    for cell_idx in range(len(control_sample_idx)):
        all_obs.append({
            'perturbation': 'CONTROL',
            'is_control': True,
            'cell_id': f"CONTROL_cell_{cell_idx}"
        })
    
    # Combine all predictions
    X = np.vstack(all_predictions)
    obs = pd.DataFrame(all_obs)
    var = pd.DataFrame(index=control_data.var_names)
    
    # Create AnnData object
    submission_adata = ad.AnnData(X=X, obs=obs, var=var)
    
    # Verify format
    print(f"\nSubmission Statistics:")
    print(f"Total cells: {submission_adata.n_obs}")
    print(f"Total genes: {submission_adata.n_vars}")
    print(f"Expression range: [{X.min():.3f}, {X.max():.3f}]")
    print(f"Sparsity: {(X == 0).mean()*100:.1f}%")
    
    # Generate .vcc file
    prep.generate_submission(submission_adata, output_path)
    
    print(f"\nSubmission file saved to {output_path}")
    
    return submission_adata

### **8.2 Local Evaluation Before Submission**

```python
def evaluate_before_submission(submission_adata, validation_adata):
    """
    Test submission file against validation set locally
    """
    from cell_eval import evaluation
    
    # Compute metrics
    results = evaluation.evaluate(
        submission_adata,
        validation_adata,
        metrics=['DES', 'PDS', 'MAE']
    )
    
    # Calculate baseline improvements
    baseline_scores = {'DES': 0.105, 'PDS': 0.514, 'MAE': 0.264}
    
    des_improvement = (results['DES'] - baseline_scores['DES']) / baseline_scores['DES'] * 100
    pds_improvement = (results['PDS'] - baseline_scores['PDS']) / baseline_scores['PDS'] * 100
    mae_improvement = (baseline_scores['MAE'] - results['MAE']) / baseline_scores['MAE'] * 100
    
    overall = (
        (results['DES'] - baseline_scores['DES']) / baseline_scores['DES'] +
        (results['PDS'] - baseline_scores['PDS']) / baseline_scores['PDS'] +
        (baseline_scores['MAE'] - results['MAE']) / baseline_scores['MAE']
    ) / 3
    
    # Print report
    print("\n" + "="*60)
    print("LOCAL EVALUATION RESULTS")
    print("="*60)
    print(f"{'Metric':<20} {'Score':>15} {'vs Baseline':>20}")
    print("-"*60)
    print(f"{'DES':<20} {results['DES']:>15.4f} {des_improvement:>18.1f}%")
    print(f"{'PDS':<20} {results['PDS']:>15.4f} {pds_improvement:>18.1f}%")
    print(f"{'MAE':<20} {results['MAE']:>15.4f} {mae_improvement:>18.1f}%")
    print("-"*60)
    print(f"{'Overall Score':<20} {overall:>15.4f}")
    print("="*60)
    
    # Compare to winner performance
    print("\nComparison to 2025 Competition Winners:")
    print(f"  1st Place (BioMap): Overall ~23.9")
    print(f"  2nd Place (XLearning): Overall ~20.6")
    print(f"  Your Score: Overall ~{overall:.1f}")
    
    if overall > 20:
        print("  → Competitive with winners! 🎉")
    elif overall > 15:
        print("  → Strong performance, room for optimization")
    else:
        print("  → Needs improvement, check ablation study")
    
    return results
```

---

## **PART 9: OPTIMIZATION & ADVANCED TECHNIQUES**

### **9.1 Hyperparameter Tuning**

```python
import optuna

def objective(trial):
    """
    Objective function for Optuna hyperparameter optimization
    """
    # Foundation model selection
    foundation_model_name = trial.suggest_categorical('foundation_model', ['scgpt', 'geneformer'])
    
    # Adapter hyperparameters
    adapter_dim = trial.suggest_categorical('adapter_dim', )
    learning_rate = trial.suggest_loguniform('lr', 1e-6, 1e-4)
    weight_decay = trial.suggest_loguniform('weight_decay', 1e-4, 1e-1)
    
    # Loss function weights
    alpha_mae = trial.suggest_uniform('alpha', 0.5, 2.0)
    beta_triplet = trial.suggest_uniform('beta', 0.1, 1.0)
    gamma_de = trial.suggest_uniform('gamma', 0.05, 0.5)
    
    # GNN parameters (if using hybrid)
    use_gnn = trial.suggest_categorical('use_gnn', [True, False])
    if use_gnn:
        gnn_layers = trial.suggest_int('gnn_layers', 2, 5)
        gnn_hidden = trial.suggest_categorical('gnn_hidden', ) [semanticscholar](https://www.semanticscholar.org/paper/cf1b85f371588846523673af667d70878a43ace6)
    
    # Load foundation model
    foundation_model = load_foundation_model(foundation_model_name)
    
    # Create model
    if use_gnn:
        model = HybridFoundationGNN(
            foundation_model=foundation_model,
            adapter_dim=adapter_dim,
            gnn_hidden_dim=gnn_hidden,
            n_gnn_layers=gnn_layers
        )
    else:
        model = FoundationModelAdapter(
            foundation_model=foundation_model,
            adapter_dim=adapter_dim
        )
    
    # Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = CompositeChallengeOptimizedLoss(alpha=alpha_mae, beta=beta_triplet, gamma=gamma_de)
    
    val_score = train_and_evaluate(
        model, 
        train_data, 
        val_data, 
        optimizer, 
        criterion,
        n_epochs=30  # Shorter for tuning
    )
    
    return val_score['overall']

# Run optimization
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50, n_jobs=1)

print("Best hyperparameters:", study.best_params)
print("Best score:", study.best_value)
```

### **9.2 Ensemble Methods**

```python
class EnsemblePredictor:
    """
    Ensemble of multiple models for robust predictions
    
    Strategy (optional but improves score by ~2-5%):
    - Train multiple models with different seeds/architectures
    - Weighted average based on validation performance
    """
    def __init__(self, models, weights=None):
        self.models = models
        
        if weights is None:
            # Equal weights
            self.weights = [1/len(models)] * len(models)
        else:
            # Normalize weights
            total = sum(weights)
            self.weights = [w/total for w in weights]
    
    def predict(self, control_expression, perturbation_id):
        """
        Generate ensemble prediction
        """
        predictions = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred, _ = model(control_expression, perturbation_id)
                predictions.append(pred.cpu().numpy())
        
        # Weighted average
        ensemble_pred = sum(w * p for w, p in zip(self.weights, predictions))
        
        return ensemble_pred

# Train ensemble
def train_ensemble(n_models=5):
    """
    Train ensemble of diverse models
    """
    models = []
    val_scores = []
    
    for i in range(n_models):
        print(f"\nTraining model {i+1}/{n_models}")
        
        # Vary model architecture or seed
        if i < 3:
            # Foundation adapter models
            foundation = load_foundation_model('scgpt' if i % 2 == 0 else 'geneformer')
            model = FoundationModelAdapter(foundation, seed=i)
        else:
            # Hybrid GNN models
            foundation = load_foundation_model('scgpt')
            model = HybridFoundationGNN(foundation, seed=i)
        
        # Train
        trained_model = finetune_foundation_model(model, train_data, seed=i)
        
        # Evaluate
        val_score = evaluate_model(trained_model, val_data)
        
        models.append(trained_model)
        val_scores.append(val_score['overall'])
    
    # Create ensemble with validation-based weights
    weights = np.array(val_scores)
    weights = weights / weights.sum()  # Normalize
    
    ensemble = EnsemblePredictor(models, weights=weights.tolist())
    
    return ensemble
```

---

## **SUMMARY FOR AI CODING AGENT (WINNER-OPTIMIZED)**

**Critical Updates Based on 2025 Competition Results:**

### **✅ MUST DO (Essential for Success)**

1. **Use Foundation Models** (1st Place Strategy)
   - Load scGPT or Geneformer pre-trained weights
   - Fine-tune with lightweight adapter (freeze encoder)
   - Learning rate: 1e-5, short fine-tuning (50 epochs)

2. **Delta Learning** (Transfer Learning Insight)
   - Predict change (Δ = perturbed - control), not absolute expression
   - More transferable across cell types

3. **Metric-Optimized Loss** (2nd Place Strategy)
   - Composite loss: MAE + Triplet/Contrastive + DE
   - Directly optimize for DES, PDS, MAE metrics

4. **Statistical Baselines** (3rd Place Validation)
   - Implement simple baselines FIRST
   - Linear regression per gene is highly competitive
   - Never skip baseline validation

5. **Biological Priors** (General Winner Insight)
   - Hybrid models (foundation + GNN) beat pure black-box
   - Integrate STRING network, GO terms, pathways

### **⚠️ AVOID (Common Pitfalls)**

1. ❌ Training transformers from scratch (1st place used pre-trained)
2. ❌ Predicting absolute expression (use delta learning)
3. ❌ Ignoring PDS metric (need contrastive/triplet loss)
4. ❌ Pure deep learning without biology (hybrid wins)
5. ❌ Skipping baselines (statistical methods are competitive)

### **📊 Performance Targets**

**Minimum Viable (Publication-worthy)**:
- Overall Score: 15-18
- Beats baseline by 100%+ on 2 metrics

**Competitive (Top-tier)**:
- Overall Score: 20-25
- Comparable to 2025 competition winners

**Components Contributing to Success**:
- Foundation model: +60-80% of performance
- Delta learning: +10-15%
- Metric-optimized loss: +15-20%
- Biological integration (GNN): +10-15%
- Ensemble: +2-5%

### **🚀 Quick Start Checklist**

**Week 1:**
- [ ] Download Virtual Cell Challenge data
- [ ] Implement cell-mean baseline
- [ ] Implement linear regression baseline
- [ ] Evaluate baselines (target: DES ~0.105, PDS ~0.514, MAE ~0.264)

**Week 2:**
- [ ] Install scGPT or Geneformer
- [ ] Test foundation model inference
- [ ] Build FoundationModelAdapter class
- [ ] Test forward pass

**Week 3-4:**
- [ ] Implement DeltaLearningDataset
- [ ] Implement CompositeChallengeOptimizedLoss
- [ ] Fine-tune foundation model
- [ ] Target: Overall score ~15-18

**Week 5-8:**
- [ ] Download STRING network
- [ ] Build HybridFoundationGNN
- [ ] Train with full pipeline
- [ ] Target: Overall score ~20-23

**Week 9-12:**
- [ ] Ablation studies
- [ ] Ensemble (optional)
- [ ] Final evaluation
- [ ] Submission prep

This revised document incorporates all insights from Virtual Cell Challenge 2025 winners and provides a clear path to competitive performance. Focus on foundation model fine-tuning, delta learning, and metric-optimized losses as the core strategy.