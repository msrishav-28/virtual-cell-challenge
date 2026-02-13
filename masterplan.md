# Virtual Cell Challenge — Technical Masterplan

## Project Goal
Build a competitive ML solution for predicting cellular responses to genetic perturbations in H1 human embryonic stem cells (H1 hESCs). Target Overall Score: 20+ (competitive with 2025 winners).

## Architecture Overview

### Models
| Model | File | Strategy | Purpose |
|---|---|---|---|
| CellMean | `baseline.py` | Global mean | Performance floor |
| PertSpecific | `baseline.py` | Per-perturbation delta | Statistical baseline |
| KNN | `baseline.py` | Neighbor transfer | 3rd place insight |
| LinearReg | `baseline.py` | Ridge regression | Linear upper bound |
| **PerturbationTransformer** | `transformer.py` | scGPT-style encoder | **Primary model** |
| BiologicalGNN | `gnn.py` | GRN message passing | Hybrid integration |

### Key Design Decisions
1. **Delta Learning**: All models predict `Δexpression = perturbed - control` (not absolute values)
2. **Composite Loss**: `L = α·MSE + β·Contrastive + γ·DE_weighted`
3. **Evaluation**: DES (DEG overlap), PDS (perturbation discrimination), MAE (accuracy)

## Metrics (Official)
- **DES** (Differential Expression Score): Jaccard overlap of top-50 DEGs
- **PDS** (Perturbation Discrimination Score): KNN self-match in centroid space
- **MAE** (Mean Absolute Error): Prediction accuracy
- **Overall**: Mean relative improvement over baselines (DES=0.105, PDS=0.514, MAE=0.264)

## Development Phases
| Phase | Weeks | Goal | Target Score |
|---|---|---|---|
| 1. Setup & Baselines | 1 | Working baselines | Baseline (~0) |
| 2. Foundation Models | 2 | scGPT/Geneformer integration | 5-10 |
| 3. Fine-Tuning | 3-4 | Delta learning + composite loss | 15-18 |
| 4. Biological Integration | 5-6 | GRN-enhanced hybrid model | 18-20 |
| 5. Optimization | 7-8 | Hyperparameter tuning + ensemble | 20-23 |
| 6. Submission | 9-12 | Validation + ablation studies | 22+ |

## Winner Strategies (2025)
1. **1st (BioMap)**: Foundation model (scFoundation) + fine-tuning
2. **2nd (XLearning)**: Contrastive learning for PDS optimization
3. **3rd (Outlier)**: KNN transfer + strong statistical baselines

## Key Constraints
- ✅ Delta learning (predict changes from control)
- ✅ Pre-trained foundation models (not train from scratch)
- ✅ Composite loss targeting all 3 metrics
- ✅ Biological priors (GRN edges from STRING/KEGG)
- ✅ Validate against baselines before submission
- ❌ Never predict absolute expression directly
- ❌ Never skip PDS optimization
- ❌ Never ignore baseline validation
