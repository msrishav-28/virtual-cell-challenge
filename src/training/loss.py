"""
Loss functions for the Virtual Cell Challenge.

Implements a composite loss aligned with winning strategies:
    L = alpha * L_recon + beta * L_discrimination + gamma * L_DE

Discrimination options (for PDS):
    - ContrastiveLoss (NT-Xent / SupCon) — 2nd Place XLearning
    - TripletPerturbationLoss — margin-based, stable with small batches

DES optimization:
    - DifferentialExpressionLoss — upweights top-K DEGs by 5x
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss (NT-Xent) for PDS optimization.
    Pulls embeddings of SAME perturbation together, pushes DIFFERENT apart.
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, D) — L2-normalized embeddings
            labels: (B,) — perturbation IDs
        """
        device = features.device
        batch_size = features.shape[0]
        
        if batch_size <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        features = F.normalize(features, dim=1)
        similarity = torch.matmul(features, features.T) / self.temperature
        
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        self_mask = torch.eye(batch_size, device=device)
        mask = mask - self_mask
        
        logits_max, _ = torch.max(similarity, dim=1, keepdim=True)
        logits = similarity - logits_max.detach()
        
        exp_logits = torch.exp(logits) * (1 - self_mask)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        
        n_positives = mask.sum(dim=1)
        has_positives = (n_positives > 0).float()
        n_positives = torch.clamp(n_positives, min=1)
        
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / n_positives
        loss = -(mean_log_prob_pos * has_positives).sum() / max(has_positives.sum(), 1)
        
        return loss


class TripletPerturbationLoss(nn.Module):
    """
    Triplet loss for PDS optimization.
    
    For each sample (anchor), finds:
        - Positive: another sample with the SAME perturbation
        - Negative: a sample with a DIFFERENT perturbation
    
    Pulls anchor-positive pairs closer than anchor-negative pairs by a margin.
    More stable than NT-Xent when batch sizes are small (<64) or when
    perturbations have few cells.
    
    From final.md: margin=1.0 (2nd Place strategy)
    """
    
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, D) — embeddings (will be L2-normalized)
            labels: (B,) — perturbation IDs
        """
        device = features.device
        batch_size = features.shape[0]
        
        if batch_size <= 2:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        features = F.normalize(features, dim=1)
        
        # Pairwise distance matrix
        dist_matrix = torch.cdist(features, features, p=2)  # (B, B)
        
        labels = labels.view(-1)
        # Masks
        same_mask = (labels.unsqueeze(0) == labels.unsqueeze(1))  # (B, B)
        diff_mask = ~same_mask
        self_mask = torch.eye(batch_size, dtype=torch.bool, device=device)
        pos_mask = same_mask & ~self_mask  # Same pert, different sample
        
        triplet_loss = torch.tensor(0.0, device=device, requires_grad=True)
        n_valid = 0
        
        for i in range(batch_size):
            pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
            neg_indices = diff_mask[i].nonzero(as_tuple=True)[0]
            
            if len(pos_indices) == 0 or len(neg_indices) == 0:
                continue
            
            # Hardest positive (farthest same-perturbation sample)
            pos_dist = dist_matrix[i, pos_indices].max()
            
            # Hardest negative (closest different-perturbation sample)
            neg_dist = dist_matrix[i, neg_indices].min()
            
            # Triplet: max(pos_dist - neg_dist + margin, 0)
            loss_i = F.relu(pos_dist - neg_dist + self.margin)
            triplet_loss = triplet_loss + loss_i
            n_valid += 1
        
        if n_valid > 0:
            triplet_loss = triplet_loss / n_valid
        
        return triplet_loss


class DifferentialExpressionLoss(nn.Module):
    """
    Loss component targeting DES metric.
    Upweights top-K differentially expressed genes by 5x.
    """
    
    def __init__(self, top_k: int = 50):
        super().__init__()
        self.top_k = top_k
    
    def forward(self, pred_delta: torch.Tensor, true_delta: torch.Tensor) -> torch.Tensor:
        abs_true = torch.abs(true_delta)
        _, top_indices = torch.topk(abs_true, self.top_k, dim=1)
        
        weights = torch.ones_like(true_delta)
        weights.scatter_(1, top_indices, 5.0)
        
        loss = (weights * torch.abs(pred_delta - true_delta)).mean()
        return loss


class CompositeLoss(nn.Module):
    """
    Combined loss for VCC optimizing all three metrics simultaneously.
    
    Loss = alpha * L_reconstruction + beta * L_discrimination + gamma * L_de
    
    Supports both ContrastiveLoss and TripletPerturbationLoss for discrimination.
    
    Args:
        alpha: Weight for reconstruction (MAE metric)
        beta: Weight for discrimination (PDS metric)
        gamma: Weight for DE (DES metric)
        discrimination_type: 'contrastive' (NT-Xent) or 'triplet'
        temperature: For contrastive loss
        triplet_margin: For triplet loss
        top_k_de: Top-K genes for DE loss
    """
    
    def __init__(self, alpha: float = 1.0, beta: float = 0.1, gamma: float = 0.05,
                 discrimination_type: str = 'contrastive',
                 temperature: float = 0.1, triplet_margin: float = 1.0,
                 top_k_de: int = 50):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.discrimination_type = discrimination_type
        
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()
        
        if discrimination_type == 'triplet':
            self.discrimination = TripletPerturbationLoss(margin=triplet_margin)
        else:
            self.discrimination = ContrastiveLoss(temperature=temperature)
        
        self.de_loss = DifferentialExpressionLoss(top_k=top_k_de)
    
    def forward(self, pred_expr: torch.Tensor, true_expr: torch.Tensor,
                embeddings: torch.Tensor = None,
                perturbation_ids: torch.Tensor = None,
                pred_delta: torch.Tensor = None,
                true_delta: torch.Tensor = None):
        """
        Args:
            pred_expr: Predicted expression (B, G)
            true_expr: True expression (B, G)
            embeddings: Latent representations (B, D) — for discrimination loss
            perturbation_ids: Labels (B,) — for discrimination loss
            pred_delta: Predicted delta (B, G) — for DE loss
            true_delta: True delta (B, G) — for DE loss
            
        Returns:
            total_loss, dict of component losses
        """
        losses = {}
        
        # 1. Reconstruction: L1 (MAE) + L2 (MSE) combined
        mae_loss = self.mae(pred_expr, true_expr)
        mse_loss = self.mse(pred_expr, true_expr)
        rec_loss = 0.5 * mae_loss + 0.5 * mse_loss
        losses['reconstruction'] = rec_loss.item()
        losses['mae'] = mae_loss.item()
        total = self.alpha * rec_loss
        
        # 2. Discrimination loss (if embeddings provided)
        if embeddings is not None and perturbation_ids is not None:
            disc_loss = self.discrimination(embeddings, perturbation_ids)
            losses[self.discrimination_type] = disc_loss.item()
            total = total + self.beta * disc_loss
        
        # 3. DE loss (if deltas provided)
        if pred_delta is not None and true_delta is not None:
            de_loss = self.de_loss(pred_delta, true_delta)
            losses['de_weighted'] = de_loss.item()
            total = total + self.gamma * de_loss
        
        losses['total'] = total.item()
        
        return total, losses
