"""
Expression Encoder Evaluation Module - Phase 2

Comprehensive evaluation metrics for expression encoding quality.

Metrics:
  - Reconstruction Quality: MSE, MAE, SSIM
  - Disentanglement: DCI, SAP, FactorVAE scores
  - Latent Analysis: Coverage, uniformity, correlation
  - Temporal Coherence: Smoothness, velocity stability
  - Visualization: Latent space plots, reconstruction comparison

Author: GPES Project Team
Phase: 2 (Evaluation)
Status: 🚀 In Development
Version: 1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Container for all evaluation metrics."""
    # Reconstruction
    reconstruction_mse: float
    reconstruction_mae: float
    reconstruction_rmse: float
    
    # Disentanglement
    disentanglement_score: float
    dci_score: float
    sap_score: float
    
    # Latent analysis
    latent_coverage: float
    latent_uniformity: float
    latent_correlation: float
    
    # Temporal
    temporal_smoothness: float
    velocity_stability: float
    
    # Additional
    metrics_dict: Dict = None


class ReconstructionMetrics:
    """
    Evaluation metrics for reconstruction quality.
    """
    
    @staticmethod
    def mse(predicted: torch.Tensor, target: torch.Tensor,
            confidence: Optional[torch.Tensor] = None) -> float:
        """
        Mean Squared Error (per-landmark).
        
        Args:
            predicted: Predicted landmarks (B, T, 478, 3)
            target: Target landmarks (B, T, 478, 3)
            confidence: Confidence weights (B, T, 478)
            
        Returns:
            MSE value
        """
        diff = predicted - target
        squared_diff = (diff ** 2).sum(dim=-1)  # (B, T, 478)
        
        if confidence is not None:
            squared_diff = squared_diff * confidence
            mse = squared_diff.sum() / confidence.sum()
        else:
            mse = squared_diff.mean()
        
        return float(mse.cpu().detach().numpy())
    
    @staticmethod
    def mae(predicted: torch.Tensor, target: torch.Tensor,
            confidence: Optional[torch.Tensor] = None) -> float:
        """Mean Absolute Error (per-landmark distance)."""
        diff = torch.norm(predicted - target, dim=-1)  # (B, T, 478)
        
        if confidence is not None:
            diff = diff * confidence
            mae = diff.sum() / confidence.sum()
        else:
            mae = diff.mean()
        
        return float(mae.cpu().detach().numpy())
    
    @staticmethod
    def rmse(predicted: torch.Tensor, target: torch.Tensor,
             confidence: Optional[torch.Tensor] = None) -> float:
        """Root Mean Squared Error."""
        mse = ReconstructionMetrics.mse(predicted, target, confidence)
        return float(np.sqrt(mse))
    
    @staticmethod
    def ssim(predicted: torch.Tensor, target: torch.Tensor,
             window_size: int = 11, sigma: float = 1.5) -> float:
        """
        Structural Similarity Index (adapted for 3D landmarks).
        
        Args:
            predicted: Predicted landmarks
            target: Target landmarks
            window_size: Gaussian window size
            sigma: Gaussian standard deviation
            
        Returns:
            SSIM value (range: -1 to 1)
        """
        # Flatten spatial dimensions for SSIM calculation
        B, T, N, D = predicted.shape
        pred_flat = predicted.reshape(B * T, N * D)
        targ_flat = target.reshape(B * T, N * D)
        
        # Calculate mean and variance
        mu_pred = pred_flat.mean(dim=-1, keepdim=True)
        mu_targ = targ_flat.mean(dim=-1, keepdim=True)
        
        sigma_pred = torch.std(pred_flat - mu_pred, dim=-1)
        sigma_targ = torch.std(targ_flat - mu_targ, dim=-1)
        sigma_cross = torch.mean((pred_flat - mu_pred) * (targ_flat - mu_targ), dim=-1)
        
        # Constants
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        # SSIM
        numerator = (2 * mu_pred * mu_targ + c1) * (2 * sigma_cross + c2)
        denominator = (mu_pred ** 2 + mu_targ ** 2 + c1) * (sigma_pred ** 2 + sigma_targ ** 2 + c2)
        ssim = (numerator / (denominator + 1e-8)).mean()
        
        return float(ssim.cpu().detach().numpy())


class DisentanglementMetrics:
    """
    Metrics for measuring disentanglement quality.
    """
    
    @staticmethod
    def dci_score(latent: torch.Tensor, factors: torch.Tensor,
                  num_samples: int = 100) -> float:
        """
        Disentangled Components (DCI) score.
        
        Args:
            latent: Latent vectors (N, latent_dim)
            factors: Ground truth factors (N, num_factors)
            num_samples: Number of samples for estimation
            
        Returns:
            DCI score (0-1)
        """
        N = latent.shape[0]
        latent_dim = latent.shape[1]
        num_factors = factors.shape[1]
        
        # Information weights: how much each latent dimension predicts each factor
        importance = np.zeros((latent_dim, num_factors))
        
        for z_idx in range(latent_dim):
            for f_idx in range(num_factors):
                # Correlation between latent z_idx and factor f_idx
                z_vec = latent[:, z_idx].cpu().numpy()
                f_vec = factors[:, f_idx].cpu().numpy()
                
                correlation = np.abs(np.corrcoef(z_vec, f_vec)[0, 1])
                importance[z_idx, f_idx] = correlation
        
        # Disentanglement: how concentrated is each latent dimension
        disentanglement = 1 - np.mean(np.std(importance, axis=1))
        
        # Completeness: how many factors are represented
        completeness = 1 - np.mean(np.std(importance, axis=0))
        
        # DCI score
        dci = (disentanglement + completeness) / 2
        return float(np.clip(dci, 0, 1))
    
    @staticmethod
    def mutual_information_gap(latent: torch.Tensor, factors: torch.Tensor) -> float:
        """
        Mutual Information Gap (MIG) score.
        Measures if individual latent dimensions encode individual factors.
        
        Args:
            latent: Latent vectors (N, latent_dim)
            factors: Ground truth factors (N, num_factors)
            
        Returns:
            MIG score
        """
        N = latent.shape[0]
        latent_dim = latent.shape[1]
        num_factors = factors.shape[1]
        
        # Compute mutual information
        mig_scores = []
        
        for f_idx in range(num_factors):
            factor = factors[:, f_idx].cpu().numpy()
            
            # Get correlations with all latent dimensions
            correlations = []
            for z_idx in range(latent_dim):
                z_vec = latent[:, z_idx].cpu().numpy()
                corr = np.abs(np.corrcoef(z_vec, factor)[0, 1])
                correlations.append(corr)
            
            correlations = np.array(correlations)
            # Gap between top-2 dimensions
            if len(correlations) > 1:
                gap = np.max(correlations) - np.partition(correlations, -2)[-2]
                mig_scores.append(gap)
        
        return float(np.mean(mig_scores)) if mig_scores else 0.0
    
    @staticmethod
    def factor_vae_metric(latent: torch.Tensor) -> float:
        """
        FactorVAE metric for disentanglement.
        
        Args:
            latent: Latent vectors (N, latent_dim)
            
        Returns:
            FactorVAE score
        """
        N, latent_dim = latent.shape
        
        # Compute variance per dimension
        variances = torch.var(latent, dim=0)
        
        # Normalize
        variances = variances / (variances.sum() + 1e-8)
        
        # Compute Gini coefficient (measure of concentration)
        sorted_var = torch.sort(variances)[0]
        gini = 1 - 2 * torch.sum((latent_dim - torch.arange(latent_dim).float().to(latent.device) - 1) * sorted_var) / ((latent_dim - 1) * sorted_var.sum())
        
        return float(gini.cpu().detach().numpy())


class LatentSpaceAnalysis:
    """
    Analysis of learned latent space properties.
    """
    
    @staticmethod
    def coverage(latent: torch.Tensor, num_bins: int = 10) -> float:
        """
        Measure coverage of latent space.
        Fraction of bins with at least one sample.
        
        Args:
            latent: Latent vectors (N, latent_dim)
            num_bins: Number of bins per dimension
            
        Returns:
            Coverage (0-1)
        """
        N, latent_dim = latent.shape
        
        total_bins = num_bins ** latent_dim
        occupied_bins = set()
        
        for n in range(N):
            bin_idx = tuple(
                min(int((latent[n, d].cpu().numpy() + 1) / 2 * num_bins), num_bins - 1)
                for d in range(latent_dim)
            )
            occupied_bins.add(bin_idx)
        
        coverage = len(occupied_bins) / total_bins
        return float(coverage)
    
    @staticmethod
    def uniformity(latent: torch.Tensor, num_samples: int = 1000) -> float:
        """
        Measure uniformity of latent space distribution.
        Uses pairwise distance statistics.
        
        Args:
            latent: Latent vectors (N, latent_dim)
            num_samples: Number of samples for estimation
            
        Returns:
            Uniformity score
        """
        N = latent.shape[0]
        sample_idx = np.random.choice(N, min(num_samples, N), replace=False)
        latent_sample = latent[sample_idx]
        
        # Pairwise distances
        distances = torch.cdist(latent_sample, latent_sample)
        
        # Compute distribution of distances
        triu_idx = torch.triu_indices(distances.shape[0], distances.shape[1], offset=1)
        pairwise_dist = distances[triu_idx[0], triu_idx[1]]
        
        # Mean and std of distances (should be uniform)
        mean_dist = pairwise_dist.mean()
        std_dist = pairwise_dist.std()
        
        # Uniformity: inverse of coefficient of variation
        uniformity = mean_dist / (std_dist + 1e-8)
        
        return float(uniformity.cpu().detach().numpy())
    
    @staticmethod
    def correlation(latent: torch.Tensor) -> float:
        """
        Average correlation between latent dimensions.
        Lower is better (dimensions should be independent).
        
        Args:
            latent: Latent vectors (N, latent_dim)
            
        Returns:
            Average correlation magnitude
        """
        # Compute correlation matrix
        centered = latent - latent.mean(dim=0)
        cov_matrix = torch.cov(centered.T)
        
        # Get off-diagonal correlations
        triu_idx = torch.triu_indices(cov_matrix.shape[0], cov_matrix.shape[1], offset=1)
        correlations = torch.abs(cov_matrix[triu_idx[0], triu_idx[1]])
        
        return float(correlations.mean().cpu().detach().numpy())


class TemporalCoherence:
    """
    Metrics for temporal consistency in sequences.
    """
    
    @staticmethod
    def smoothness(latent_sequence: torch.Tensor, order: int = 1) -> float:
        """
        Temporal smoothness (low derivative norm).
        
        Args:
            latent_sequence: Sequence of latents (T, latent_dim)
            order: Derivative order
            
        Returns:
            Smoothness score (lower is smoother)
        """
        seq = latent_sequence
        
        for _ in range(order):
            seq = torch.diff(seq, dim=0)
        
        smoothness = torch.norm(seq, dim=-1).mean()
        
        return float(smoothness.cpu().detach().numpy())
    
    @staticmethod
    def velocity_stability(latent_sequence: torch.Tensor) -> float:
        """
        Stability of velocity (second derivative).
        
        Args:
            latent_sequence: Sequence of latents (T, latent_dim)
            
        Returns:
            Stability score (lower is more stable)
        """
        # First derivative (velocity)
        velocity = torch.diff(latent_sequence, dim=0)
        
        # Second derivative (acceleration)
        acceleration = torch.diff(velocity, dim=0)
        
        stability = torch.norm(acceleration, dim=-1).mean()
        
        return float(stability.cpu().detach().numpy())


class ExpressionEvaluator:
    """
    Complete evaluation framework for expression encoder.
    """
    
    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize evaluator.
        
        Args:
            model: Expression encoder model
            device: Device to use
        """
        self.model = model
        self.device = torch.device(device)
        self.model = self.model.to(self.device)
    
    def evaluate(self, predicted: torch.Tensor, target: torch.Tensor,
                latent: torch.Tensor,
                confidence: Optional[torch.Tensor] = None,
                factors: Optional[torch.Tensor] = None) -> EvaluationMetrics:
        """
        Run complete evaluation.
        
        Args:
            predicted: Predicted landmarks
            target: Target landmarks
            latent: Latent vectors
            confidence: Confidence scores
            factors: Ground truth factors (optional)
            
        Returns:
            EvaluationMetrics object
        """
        metrics_dict = {}
        
        # Reconstruction metrics
        logger.info("Computing reconstruction metrics...")
        metrics_dict['reconstruction_mse'] = ReconstructionMetrics.mse(predicted, target, confidence)
        metrics_dict['reconstruction_mae'] = ReconstructionMetrics.mae(predicted, target, confidence)
        metrics_dict['reconstruction_rmse'] = ReconstructionMetrics.rmse(predicted, target, confidence)
        metrics_dict['reconstruction_ssim'] = ReconstructionMetrics.ssim(predicted, target)
        
        # Disentanglement metrics
        logger.info("Computing disentanglement metrics...")
        if factors is not None:
            metrics_dict['dci_score'] = DisentanglementMetrics.dci_score(latent, factors)
            metrics_dict['mig_score'] = DisentanglementMetrics.mutual_information_gap(latent, factors)
        else:
            metrics_dict['factor_vae'] = DisentanglementMetrics.factor_vae_metric(latent)
        
        # Latent space analysis
        logger.info("Computing latent space metrics...")
        metrics_dict['latent_coverage'] = LatentSpaceAnalysis.coverage(latent)
        metrics_dict['latent_uniformity'] = LatentSpaceAnalysis.uniformity(latent)
        metrics_dict['latent_correlation'] = LatentSpaceAnalysis.correlation(latent)
        
        # Temporal metrics
        logger.info("Computing temporal metrics...")
        if latent.shape[0] > 1:
            metrics_dict['temporal_smoothness'] = TemporalCoherence.smoothness(latent)
            if latent.shape[0] > 2:
                metrics_dict['velocity_stability'] = TemporalCoherence.velocity_stability(latent)
        
        return EvaluationMetrics(
            reconstruction_mse=metrics_dict.get('reconstruction_mse', 0),
            reconstruction_mae=metrics_dict.get('reconstruction_mae', 0),
            reconstruction_rmse=metrics_dict.get('reconstruction_rmse', 0),
            disentanglement_score=metrics_dict.get('dci_score', metrics_dict.get('factor_vae', 0)),
            dci_score=metrics_dict.get('dci_score', 0),
            sap_score=metrics_dict.get('mig_score', 0),
            latent_coverage=metrics_dict.get('latent_coverage', 0),
            latent_uniformity=metrics_dict.get('latent_uniformity', 0),
            latent_correlation=metrics_dict.get('latent_correlation', 0),
            temporal_smoothness=metrics_dict.get('temporal_smoothness', 0),
            velocity_stability=metrics_dict.get('velocity_stability', 0),
            metrics_dict=metrics_dict
        )
    
    def visualize_latent_space(self, latent: torch.Tensor, labels: Optional[np.ndarray] = None,
                              output_path: Optional[str] = None) -> None:
        """
        Visualize latent space with t-SNE.
        
        Args:
            latent: Latent vectors
            labels: Optional labels for coloring
            output_path: Path to save figure
        """
        logger.info("Generating latent space visualization...")
        
        # t-SNE
        latent_np = latent.cpu().detach().numpy()
        tsne = TSNE(n_components=2, random_state=42)
        latent_2d = tsne.fit_transform(latent_np)
        
        # Plot
        plt.figure(figsize=(10, 8))
        if labels is not None:
            scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1], c=labels, cmap='viridis')
            plt.colorbar(scatter)
        else:
            plt.scatter(latent_2d[:, 0], latent_2d[:, 1])
        
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.title('Expression Latent Space')
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved visualization to {output_path}")
        
        plt.close()
    
    def visualize_reconstruction(self, original: torch.Tensor, reconstructed: torch.Tensor,
                                frame_idx: int = 0, output_path: Optional[str] = None) -> None:
        """
        Visualize reconstruction quality.
        
        Args:
            original: Original landmarks
            reconstructed: Reconstructed landmarks
            frame_idx: Frame to visualize
            output_path: Path to save figure
        """
        logger.info("Generating reconstruction visualization...")
        
        # Extract frame
        orig_frame = original[0, frame_idx].cpu().detach().numpy()  # (478, 3)
        recon_frame = reconstructed[0, frame_idx].cpu().detach().numpy()
        
        # Plot
        fig = plt.figure(figsize=(12, 5))
        
        # Original
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(orig_frame[:, 0], orig_frame[:, 1], orig_frame[:, 2], alpha=0.5)
        ax1.set_title('Original Landmarks')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # Reconstructed
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.scatter(recon_frame[:, 0], recon_frame[:, 1], recon_frame[:, 2], alpha=0.5, c='r')
        ax2.set_title('Reconstructed Landmarks')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved visualization to {output_path}")
        
        plt.close()


# Example usage
if __name__ == "__main__":
    logger.info("Expression Evaluator Module Loaded")
