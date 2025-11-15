"""
Landmark Normalizer Module

Normalizes facial landmarks to isolate expressions from pose, position, and scale.
Provides multiple normalization methods and robustness features.

Author: GPES Project Team
Version: 1.0
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
import logging
from scipy.spatial.distance import euclidean

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class NormalizationParams:
    """Parameters used for normalization (for denormalization)."""
    centroid: np.ndarray      # Shape: (3,)
    scale_factor: float
    method: str               # 'STD' or 'IDP'


class LandmarkNormalizer:
    """
    Normalizes facial landmarks to remove effects of pose, position, and scale.
    Supports multiple normalization methods.
    """
    
    # Standard landmark indices for key features
    LEFT_EYE_CENTER = 468
    RIGHT_EYE_CENTER = 469
    NOSE_TIP = 4
    MOUTH_CENTER = 13
    
    def __init__(self, method: str = 'IDP'):
        """
        Initialize the landmark normalizer.
        
        Args:
            method: Normalization method - 'STD' (simple) or 'IDP' (recommended)
        """
        if method not in ['STD', 'IDP']:
            raise ValueError(f"Method must be 'STD' or 'IDP', got {method}")
        
        self.method = method
        logger.info(f"Initialized LandmarkNormalizer with method: {method}")
    
    def center_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Center landmarks by subtracting centroid.
        
        Args:
            landmarks: Shape (478, 3) - x, y, z coordinates
            
        Returns:
            Tuple of (centered_landmarks, centroid)
        """
        centroid = np.mean(landmarks, axis=0)
        centered = landmarks - centroid
        return centered, centroid
    
    def calculate_ipd(self, landmarks: np.ndarray) -> float:
        """
        Calculate Inter-Pupil Distance (IPD) between eyes.
        
        Args:
            landmarks: Shape (478, 3)
            
        Returns:
            Inter-pupil distance (scalar)
        """
        left_eye = landmarks[self.LEFT_EYE_CENTER]
        right_eye = landmarks[self.RIGHT_EYE_CENTER]
        ipd = euclidean(left_eye, right_eye)
        return ipd
    
    def calculate_scale(self, landmarks: np.ndarray) -> float:
        """
        Calculate scale factor for normalization.
        
        Args:
            landmarks: Shape (478, 3)
            
        Returns:
            Scale factor based on IPD or bounding box
        """
        if self.method == 'IDP':
            # Use inter-pupil distance as reference
            ipd = self.calculate_ipd(landmarks)
            scale_factor = ipd / 65.0  # Normalize to average IPD of 65mm
        else:  # STD method
            # Use bounding box size
            min_coords = np.min(landmarks, axis=0)
            max_coords = np.max(landmarks, axis=0)
            bbox_size = np.max(max_coords - min_coords)
            scale_factor = bbox_size / 100.0  # Normalize to 100 unit face
        
        return max(scale_factor, 0.001)  # Prevent division by zero
    
    def normalize(self, landmarks: np.ndarray) -> Tuple[np.ndarray, NormalizationParams]:
        """
        Normalize landmarks to remove pose and scale variations.
        
        Args:
            landmarks: Shape (478, 3) - original landmarks
            
        Returns:
            Tuple of (normalized_landmarks, normalization_params)
        """
        # Step 1: Center by subtracting centroid
        centered, centroid = self.center_landmarks(landmarks)
        
        # Step 2: Calculate scale factor
        scale_factor = self.calculate_scale(landmarks)
        
        # Step 3: Scale landmarks
        normalized = centered / scale_factor
        
        # Store parameters for denormalization
        params = NormalizationParams(
            centroid=centroid,
            scale_factor=scale_factor,
            method=self.method
        )
        
        logger.debug(f"Normalized {len(landmarks)} landmarks (scale: {scale_factor:.4f})")
        
        return normalized, params
    
    def denormalize(self, normalized: np.ndarray, params: NormalizationParams) -> np.ndarray:
        """
        Reverse the normalization process.
        
        Args:
            normalized: Normalized landmarks
            params: Normalization parameters from normalize()
            
        Returns:
            Original-space landmarks
        """
        # Reverse scaling
        scaled = normalized * params.scale_factor
        
        # Reverse centering
        original = scaled + params.centroid
        
        logger.debug(f"Denormalized {len(normalized)} landmarks")
        
        return original
    
    def normalize_with_confidence(self, landmarks: np.ndarray, 
                                 confidence: np.ndarray) -> Tuple[np.ndarray, NormalizationParams]:
        """
        Normalize with confidence weighting for robustness.
        
        Args:
            landmarks: Shape (478, 3)
            confidence: Shape (478,) - confidence scores [0, 1]
            
        Returns:
            Tuple of (normalized_landmarks, normalization_params)
        """
        # Weight landmarks by confidence
        weights = np.expand_dims(confidence, axis=1)  # Shape: (478, 1)
        
        # Compute weighted centroid
        weighted_sum = np.sum(landmarks * weights, axis=0)
        total_weight = np.sum(weights)
        centroid = weighted_sum / total_weight
        
        centered = landmarks - centroid
        
        # Compute weighted scale using high-confidence landmarks
        high_conf_mask = confidence > 0.5
        if np.any(high_conf_mask):
            high_conf_landmarks = landmarks[high_conf_mask]
            scale_factor = self.calculate_scale(high_conf_landmarks)
        else:
            scale_factor = self.calculate_scale(landmarks)
        
        normalized = centered / scale_factor
        
        params = NormalizationParams(
            centroid=centroid,
            scale_factor=scale_factor,
            method=self.method
        )
        
        logger.debug(f"Normalized with confidence (high-conf: {np.sum(high_conf_mask)} landmarks)")
        
        return normalized, params


class RobustLandmarkNormalizer(LandmarkNormalizer):
    """
    Extended normalizer with head pose quality estimation.
    """
    
    def estimate_head_pose_quality(self, landmarks: np.ndarray) -> float:
        """
        Estimate head pose quality based on landmark distribution.
        
        Quality 0.0-1.0 where 1.0 is frontal face.
        
        Args:
            landmarks: Shape (478, 3)
            
        Returns:
            Quality score [0, 1]
        """
        # Use symmetry of face landmarks as quality metric
        left_face_landmarks = landmarks[0:100]
        right_face_landmarks = landmarks[100:200]
        
        # Calculate variance in z-coordinates (head tilt)
        z_variance = np.var(landmarks[:, 2])
        
        # Quality based on z-variance (lower = more frontal)
        quality = max(0.0, 1.0 - min(z_variance, 1.0))
        
        logger.debug(f"Head pose quality: {quality:.3f}")
        
        return quality
    
    def normalize_robust(self, landmarks: np.ndarray, 
                        confidence: np.ndarray) -> Tuple[np.ndarray, NormalizationParams, float]:
        """
        Robustly normalize with head pose quality check.
        
        Args:
            landmarks: Shape (478, 3)
            confidence: Shape (478,)
            
        Returns:
            Tuple of (normalized_landmarks, params, quality_score)
        """
        quality = self.estimate_head_pose_quality(landmarks)
        normalized, params = self.normalize_with_confidence(landmarks, confidence)
        
        if quality < 0.3:
            logger.warning(f"Low head pose quality detected: {quality:.3f}")
        
        return normalized, params, quality


# Utility functions

def batch_normalize(landmarks_list: list, method: str = 'IDP') -> list:
    """
    Normalize a batch of landmark arrays.
    
    Args:
        landmarks_list: List of landmark arrays
        method: Normalization method
        
    Returns:
        List of normalized landmark arrays
    """
    normalizer = LandmarkNormalizer(method=method)
    normalized_list = []
    
    for landmarks in landmarks_list:
        normalized, _ = normalizer.normalize(landmarks)
        normalized_list.append(normalized)
    
    return normalized_list


def compute_landmark_statistics(landmarks: np.ndarray) -> dict:
    """
    Compute statistics of landmark distribution.
    
    Args:
        landmarks: Shape (478, 3)
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        'mean': np.mean(landmarks, axis=0),
        'std': np.std(landmarks, axis=0),
        'min': np.min(landmarks, axis=0),
        'max': np.max(landmarks, axis=0),
        'range': np.max(landmarks, axis=0) - np.min(landmarks, axis=0),
        'center_of_mass': np.mean(landmarks, axis=0),
    }
    
    return stats


# Example usage
if __name__ == "__main__":
    # Create sample landmarks (dummy data)
    sample_landmarks = np.random.randn(478, 3)
    sample_confidence = np.random.uniform(0.7, 1.0, 478)
    
    # Normalize
    normalizer = LandmarkNormalizer(method='IDP')
    normalized, params = normalizer.normalize(sample_landmarks)
    
    # Denormalize
    reconstructed = normalizer.denormalize(normalized, params)
    
    # Check reconstruction error
    mse = np.mean((sample_landmarks - reconstructed) ** 2)
    logger.info(f"Reconstruction MSE: {mse:.6f}")
    
    logger.info("Landmark Normalizer ready for use")
