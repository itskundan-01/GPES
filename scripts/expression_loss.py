"""
Expression Loss Functions Module - Phase 2

Comprehensive loss functions for training expression encoder.
Includes reconstruction, disentanglement, and regularization losses.

Loss Components:
  - Reconstruction Loss: L2 distance for landmark reconstruction
  - Temporal Smoothness: Penalizes abrupt changes in latent space
  - Disentanglement Loss: Separates expression from identity
  - KL Divergence: Regularizes latent distribution
  - Feature Matching: Aligns spatial and temporal features

Author: GPES Project Team
Phase: 2 (Loss Functions)
Status: 🚀 In Development
Version: 1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LossWeights:
    """Weights for different loss components."""
    reconstruction: float = 1.0       # Landmark reconstruction
    temporal_smooth: float = 0.1      # Temporal smoothness
    disentangle: float = 0.05         # Expression-identity separation
    kl_divergence: float = 0.01       # Latent regularization
    feature_match: float = 0.05       # Feature alignment
    contrastive: float = 0.02         # Contrastive learning


class ReconstructionLoss(nn.Module):
    """
    Landmark Reconstruction Loss
    
    Measures how well reconstructed landmarks match the original.
    Uses weighted L2 distance with confidence scores.
    """
    
    def __init__(self, reduction: str = 'mean', use_confidence: bool = True):
        """
        Initialize reconstruction loss.
        
        Args:
            reduction: 'mean', 'sum', or 'none'
            use_confidence: Whether to use confidence weights
        """
        super().__init__()
        self.reduction = reduction
        self.use_confidence = use_confidence
    
    def forward(self, reconstructed: torch.Tensor, original: torch.Tensor,
                confidence: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Calculate reconstruction loss.
        
        Args:
            reconstructed: Reconstructed landmarks, shape (batch, T, 478, 3)
            original: Original landmarks, shape (batch, T, 478, 3)
            confidence: Confidence scores, shape (batch, T, 478)
            
        Returns:
            Scalar loss value
        """
        # Calculate L2 distance
        diff = torch.norm(reconstructed - original, dim=-1, p=2)  # (batch, T, 478)
        
        # Apply confidence weights if provided
        if self.use_confidence and confidence is not None:
            diff = diff * confidence
        
        # Reduce
        if self.reduction == 'mean':
            loss = diff.mean()
        elif self.reduction == 'sum':
            loss = diff.sum()
        else:
            loss = diff
        
        return loss


class TemporalSmoothness(nn.Module):
    """
    Temporal Smoothness Loss
    
    Encourages smooth transitions in latent space and reconstructed landmarks.
    Penalizes abrupt changes between consecutive frames.
    """
    
    def __init__(self, order: int = 1, reduction: str = 'mean'):
        """
        Initialize temporal smoothness loss.
        
        Args:
            order: Derivative order (1 for velocity, 2 for acceleration)
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.order = order
        self.reduction = reduction
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calculate temporal smoothness loss.
        
        Args:
            x: Sequence of features, shape (batch, T, feature_dim)
            
        Returns:
            Scalar loss value
        """
        batch_size, T = x.shape[:2]
        
        # Calculate first derivative (velocity)
        if T < self.order + 1:
            return torch.tensor(0.0, device=x.device)
        
        x_diff = x[:, 1:] - x[:, :-1]  # (batch, T-1, feature_dim)
        
        # Calculate higher order derivatives if needed
        for _ in range(self.order - 1):
            x_diff = x_diff[:, 1:] - x_diff[:, :-1]
        
        # L2 norm of derivatives
        loss = torch.norm(x_diff, dim=-1).mean()
        
        return loss


class DisentanglementLoss(nn.Module):
    """
    Disentanglement Loss
    
    Encourages separation of expression latents from identity information.
    Uses independence-maximization principle.
    """
    
    def __init__(self, reduction: str = 'mean'):
        """
        Initialize disentanglement loss.
        
        Args:
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.reduction = reduction
    
    def forward(self, expression_latent: torch.Tensor,
                identity_latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Calculate disentanglement loss.
        
        If identity_latent is provided, maximize independence.
        Otherwise, maximize variance (within expression).
        
        Args:
            expression_latent: Expression latent vector, shape (batch, latent_dim)
            identity_latent: Identity latent (optional), shape (batch, latent_dim)
            
        Returns:
            Scalar loss value
        """
        batch_size = expression_latent.size(0)
        
        if identity_latent is not None:
            # Maximize independence between expression and identity
            # Using cosine similarity
            expr_norm = F.normalize(expression_latent, dim=1)
            ident_norm = F.normalize(identity_latent, dim=1)
            
            # Cosine similarity matrix
            similarity = torch.mm(expr_norm, ident_norm.t())  # (batch, batch)
            
            # Maximize diagonal (same sample) and minimize off-diagonal
            diag_sim = torch.diag(similarity)
            off_diag_sim = similarity - torch.diag(diag_sim)
            
            # Loss: maximize off-diagonal independence (minimize similarity)
            loss = (diag_sim.mean() + off_diag_sim.abs().mean()) * 0.5
        else:
            # Maximize variance within expression latent
            mean = expression_latent.mean(dim=0)
            centered = expression_latent - mean
            cov = torch.mm(centered.t(), centered) / batch_size
            
            # Loss: maximize determinant (volume of covariance ellipsoid)
            loss = -torch.logdet(cov + 1e-6 * torch.eye(cov.size(0), device=cov.device))
        
        return loss


class KLDivergenceLoss(nn.Module):
    """
    KL Divergence Loss
    
    Regularizes latent distribution to match standard normal.
    Used in VAE-style training.
    """
    
    def __init__(self, target_mean: float = 0.0, target_std: float = 1.0):
        """
        Initialize KL divergence loss.
        
        Args:
            target_mean: Target mean of latent distribution
            target_std: Target standard deviation
        """
        super().__init__()
        self.target_mean = target_mean
        self.target_std = target_std
    
    def forward(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Calculate KL divergence from standard normal.
        
        Args:
            mean: Mean of latent distribution, shape (batch, latent_dim)
            logvar: Log variance, shape (batch, latent_dim)
            
        Returns:
            Scalar KL divergence loss
        """
        # KL(N(mean, std) || N(target_mean, target_std))
        target_logvar = np.log(self.target_std ** 2)
        
        kl = -0.5 * torch.sum(
            1 + logvar - target_logvar - 
            (mean - self.target_mean) ** 2 / (2 * np.exp(target_logvar)) -
            torch.exp(logvar - target_logvar) / 2
        )
        
        return kl.mean()


class FeatureMatchingLoss(nn.Module):
    """
    Feature Matching Loss
    
    Aligns features from different encoders (spatial and temporal).
    Encourages consistent representation.
    """
    
    def __init__(self, reduction: str = 'mean'):
        """
        Initialize feature matching loss.
        
        Args:
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.reduction = reduction
    
    def forward(self, spatial_features: torch.Tensor,
                temporal_features: torch.Tensor) -> torch.Tensor:
        """
        Calculate feature matching loss.
        
        Args:
            spatial_features: Features from spatial encoder, shape (batch, feature_dim)
            temporal_features: Features from temporal encoder, shape (batch, feature_dim)
            
        Returns:
            Scalar loss value
        """
        # L2 distance between normalized features
        spatial_norm = F.normalize(spatial_features, dim=1)
        temporal_norm = F.normalize(temporal_features, dim=1)
        
        loss = torch.norm(spatial_norm - temporal_norm, dim=1)
        
        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        
        return loss


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss
    
    Pulls positive pairs together and pushes negative pairs apart.
    Used for metric learning in latent space.
    """
    
    def __init__(self, temperature: float = 0.07, margin: float = 0.5):
        """
        Initialize contrastive loss.
        
        Args:
            temperature: Temperature for softmax scaling
            margin: Margin for triplet-style losses
        """
        super().__init__()
        self.temperature = temperature
        self.margin = margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor,
                negative: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Calculate contrastive loss.
        
        Args:
            anchor: Anchor representations, shape (batch, latent_dim)
            positive: Positive examples, shape (batch, latent_dim)
            negative: Negative examples (optional), shape (batch, latent_dim)
            
        Returns:
            Scalar contrastive loss
        """
        # Normalize
        anchor_norm = F.normalize(anchor, dim=1)
        positive_norm = F.normalize(positive, dim=1)
        
        # Positive similarity
        pos_sim = torch.mm(anchor_norm, positive_norm.t())  # (batch, batch)
        pos_sim = torch.diag(pos_sim) / self.temperature
        
        if negative is not None:
            negative_norm = F.normalize(negative, dim=1)
            neg_sim = torch.mm(anchor_norm, negative_norm.t()) / self.temperature
            
            # Margin-based loss
            loss = F.relu(self.margin - (pos_sim.diag() - neg_sim.diag().max(dim=1)[0])).mean()
        else:
            # InfoNCE loss
            logits = torch.mm(anchor_norm, torch.cat([positive_norm], dim=0).t())
            loss = F.cross_entropy(logits, torch.zeros(anchor.size(0), dtype=torch.long, device=anchor.device))
        
        return loss


class ExpressionEncoderLoss(nn.Module):
    """
    Combined Loss for Expression Encoder Training
    
    Combines multiple loss components with configurable weights.
    """
    
    def __init__(self, weights: Optional[LossWeights] = None, use_confidence: bool = True):
        """
        Initialize combined loss.
        
        Args:
            weights: LossWeights object with component weights
            use_confidence: Whether to use confidence scores
        """
        super().__init__()
        self.weights = weights or LossWeights()
        
        # Individual loss functions
        self.reconstruction_loss = ReconstructionLoss(use_confidence=use_confidence)
        self.temporal_smooth = TemporalSmoothness(order=1)
        self.disentanglement = DisentanglementLoss()
        self.kl_divergence = KLDivergenceLoss()
        self.feature_matching = FeatureMatchingLoss()
        self.contrastive = ContrastiveLoss()
        
        logger.info("Initialized ExpressionEncoderLoss with combined components")
    
    def forward(self, reconstructed: torch.Tensor, original: torch.Tensor,
                latent: torch.Tensor, temporal_context: torch.Tensor,
                spatial_features: torch.Tensor,
                confidence: Optional[torch.Tensor] = None,
                identity_latent: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Calculate combined loss.
        
        Args:
            reconstructed: Reconstructed landmarks
            original: Original landmarks
            latent: Expression latent vector
            temporal_context: Temporal context features
            spatial_features: Spatial features
            confidence: Confidence scores (optional)
            identity_latent: Identity latent (optional)
            
        Returns:
            Dictionary with loss components and total loss
        """
        losses = {}
        total_loss = 0.0
        
        # Reconstruction loss
        recon_loss = self.reconstruction_loss(reconstructed, original, confidence)
        losses['reconstruction'] = recon_loss
        total_loss += self.weights.reconstruction * recon_loss
        
        # Temporal smoothness
        temporal_smooth_loss = self.temporal_smooth(latent)
        losses['temporal_smoothness'] = temporal_smooth_loss
        total_loss += self.weights.temporal_smooth * temporal_smooth_loss
        
        # Disentanglement loss
        disentangle_loss = self.disentanglement(latent, identity_latent)
        losses['disentanglement'] = disentangle_loss
        total_loss += self.weights.disentangle * disentangle_loss
        
        # Feature matching loss
        feature_match_loss = self.feature_matching(spatial_features, temporal_context)
        losses['feature_matching'] = feature_match_loss
        total_loss += self.weights.feature_match * feature_match_loss
        
        # Total loss
        losses['total'] = total_loss
        
        return losses
    
    def update_weights(self, weights: LossWeights):
        """Update loss weights."""
        self.weights = weights
        logger.info(f"Updated loss weights: {weights}")


class AdaptiveLossScheduler:
    """
    Adaptive Loss Weight Scheduler
    
    Dynamically adjusts loss weights during training based on metrics.
    """
    
    def __init__(self, initial_weights: LossWeights, schedule: str = 'linear'):
        """
        Initialize scheduler.
        
        Args:
            initial_weights: Initial LossWeights
            schedule: 'linear', 'exponential', or 'cosine'
        """
        self.initial_weights = initial_weights
        self.schedule = schedule
        self.epoch = 0
        self.total_epochs = 100
    
    def step(self, epoch: int, total_epochs: int):
        """Update scheduler state."""
        self.epoch = epoch
        self.total_epochs = total_epochs
    
    def get_weights(self) -> LossWeights:
        """Get current loss weights."""
        progress = self.epoch / max(self.total_epochs, 1)
        
        if self.schedule == 'linear':
            # Gradually increase reconstruction, decrease smoothness
            scale = progress
        elif self.schedule == 'exponential':
            scale = 1 - np.exp(-3 * progress)
        elif self.schedule == 'cosine':
            scale = 0.5 * (1 - np.cos(np.pi * progress))
        else:
            scale = 1.0
        
        return LossWeights(
            reconstruction=self.initial_weights.reconstruction,
            temporal_smooth=self.initial_weights.temporal_smooth * (1 - 0.5 * scale),
            disentangle=self.initial_weights.disentangle,
            kl_divergence=self.initial_weights.kl_divergence * scale,
            feature_match=self.initial_weights.feature_match,
            contrastive=self.initial_weights.contrastive * scale
        )


# Example usage
if __name__ == "__main__":
    logger.info("Expression Loss Functions Module Loaded")
    
    # Create combined loss
    weights = LossWeights(
        reconstruction=1.0,
        temporal_smooth=0.1,
        disentangle=0.05,
        kl_divergence=0.01,
        feature_match=0.05,
        contrastive=0.02
    )
    
    combined_loss = ExpressionEncoderLoss(weights=weights)
    logger.info("Combined loss function created")
    
    # Test with dummy data
    batch_size, T, num_landmarks = 4, 30, 478
    
    reconstructed = torch.randn(batch_size, T, num_landmarks, 3)
    original = torch.randn(batch_size, T, num_landmarks, 3)
    latent = torch.randn(batch_size, 512)
    temporal_context = torch.randn(batch_size, 512)
    spatial_features = torch.randn(batch_size, 256)
    
    losses = combined_loss(
        reconstructed, original, latent,
        temporal_context, spatial_features
    )
    
    logger.info(f"Loss calculation successful")
    for loss_name, loss_value in losses.items():
        logger.info(f"  {loss_name}: {loss_value:.6f}")
    
    # Test scheduler
    scheduler = AdaptiveLossScheduler(weights, schedule='cosine')
    scheduler.step(50, 100)
    new_weights = scheduler.get_weights()
    logger.info(f"Adaptive weights at epoch 50/100: {new_weights}")
