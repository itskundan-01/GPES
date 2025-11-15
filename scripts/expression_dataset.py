"""
Expression Dataset Preparation Module - Phase 2

Loads normalized landmarks from Phase 1 and prepares sequences for training.
Handles data augmentation, batching, and PyTorch DataLoader integration.

Features:
  - Load Phase 1 normalized landmarks (.npz format)
  - Create sliding window landmark sequences
  - Data augmentation (rotations, noise, scaling)
  - Train/val/test splits
  - PyTorch Dataset and DataLoader integration
  - Automatic batch padding and masking

Author: GPES Project Team
Phase: 2 (Data Pipeline)
Status: 🚀 In Development
Version: 1.0
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
import logging
from pathlib import Path
import os
import pickle
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SequenceBatch:
    """Container for batch of landmark sequences."""
    landmarks: torch.Tensor          # (batch, T, 478, 3)
    confidence: Optional[torch.Tensor]  # (batch, T, 478)
    sequence_ids: List[str]          # Sequence identifiers
    lengths: torch.Tensor            # (batch,) actual sequence lengths
    masks: torch.Tensor              # (batch, T) padding masks


@dataclass
class DatasetConfig:
    """Configuration for dataset preparation."""
    sequence_length: int = 30        # Frames per sequence
    stride: int = 10                 # Window stride
    normalize: bool = True           # Use Phase 1 normalization
    augment: bool = True             # Apply augmentation
    augment_prob: float = 0.5        # Probability of augmentation
    train_split: float = 0.7         # Train/val/test split
    val_split: float = 0.15
    test_split: float = 0.15
    batch_size: int = 32
    num_workers: int = 4
    shuffle: bool = True
    seed: int = 42


class ExpressionSequenceDataset(Dataset):
    """
    PyTorch Dataset for landmark sequences.
    
    Loads normalized landmarks and creates sliding window sequences.
    Supports data augmentation and confidence scoring.
    """
    
    def __init__(self, sequences: List[np.ndarray],
                 confidences: Optional[List[np.ndarray]] = None,
                 config: Optional[DatasetConfig] = None,
                 augment: bool = True):
        """
        Initialize dataset.
        
        Args:
            sequences: List of landmark sequences, each (T, 478, 3)
            confidences: Optional list of confidence scores, each (T, 478)
            config: DatasetConfig object
            augment: Whether to apply augmentation
        """
        super().__init__()
        self.sequences = sequences
        self.confidences = confidences or [None] * len(sequences)
        self.config = config or DatasetConfig()
        self.augment = augment and self.config.augment
        
        # Create sliding windows
        self.sequence_ids = []
        self.windows = []  # (seq_idx, start_frame, end_frame)
        
        for seq_idx, seq in enumerate(sequences):
            seq_len = seq.shape[0]
            for start in range(0, seq_len - self.config.sequence_length + 1, 
                              self.config.stride):
                end = start + self.config.sequence_length
                self.windows.append((seq_idx, start, end))
                self.sequence_ids.append(f"seq_{seq_idx:04d}_frame_{start:04d}")
        
        logger.info(f"Created dataset with {len(self.windows)} sequences "
                   f"from {len(sequences)} videos")
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.windows)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get single sequence.
        
        Args:
            idx: Sequence index
            
        Returns:
            Dictionary with landmarks, confidence, id, and mask
        """
        seq_idx, start, end = self.windows[idx]
        
        # Extract sequence
        landmarks = self.sequences[seq_idx][start:end]  # (T, 478, 3)
        confidence = self.confidences[seq_idx][start:end] if self.confidences[seq_idx] is not None else None
        
        # Apply augmentation
        if self.augment and np.random.rand() < self.config.augment_prob:
            landmarks, confidence = self._augment(landmarks, confidence)
        
        # Convert to tensors
        landmarks = torch.from_numpy(landmarks).float()
        if confidence is not None:
            confidence = torch.from_numpy(confidence).float()
        
        return {
            'landmarks': landmarks,
            'confidence': confidence,
            'sequence_id': self.sequence_ids[idx],
            'mask': torch.ones(landmarks.shape[0], dtype=torch.bool),  # All valid
        }
    
    def _augment(self, landmarks: np.ndarray,
                 confidence: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply data augmentation.
        
        Args:
            landmarks: (T, 478, 3) landmark sequence
            confidence: (T, 478) confidence scores
            
        Returns:
            Augmented landmarks and confidence
        """
        # Random rotation (small angle)
        angle = np.random.uniform(-0.1, 0.1)  # radians
        rotation_matrix = self._rotation_matrix(angle)
        landmarks = landmarks @ rotation_matrix.T
        
        # Random noise
        noise = np.random.normal(0, 0.001, landmarks.shape)
        landmarks = landmarks + noise
        
        # Random scaling
        scale = np.random.uniform(0.95, 1.05)
        landmarks = landmarks * scale
        
        return landmarks, confidence
    
    @staticmethod
    def _rotation_matrix(angle: float) -> np.ndarray:
        """Create 3D rotation matrix around Y-axis."""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        return np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])


class ExpressionDataLoader:
    """
    High-level interface for loading and preparing expression data.
    
    Handles loading from files, creating splits, and batching.
    """
    
    def __init__(self, data_dir: str, config: Optional[DatasetConfig] = None):
        """
        Initialize data loader.
        
        Args:
            data_dir: Directory containing normalized landmark files (.npz)
            config: DatasetConfig object
        """
        self.data_dir = Path(data_dir)
        self.config = config or DatasetConfig()
        
        logger.info(f"Loading data from {self.data_dir}")
    
    def load_landmarks(self, file_path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Load landmarks from NPZ file (Phase 1 output).
        
        Args:
            file_path: Path to .npz file
            
        Returns:
            Tuple of (landmarks, confidence) arrays
        """
        data = np.load(file_path)
        
        # Extract landmarks (expected shape: T, 478, 3)
        if 'landmarks' in data:
            landmarks = data['landmarks']
        else:
            # Fallback: use first array
            landmarks = data[list(data.keys())[0]]
        
        # Extract confidence if available
        confidence = None
        if 'confidence' in data:
            confidence = data['confidence']
        
        return landmarks, confidence
    
    def load_all_landmarks(self) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]:
        """
        Load all landmark files from data directory.
        
        Returns:
            Tuple of (landmark sequences, confidence scores)
        """
        all_landmarks = []
        all_confidences = []
        
        # Find all .npz files
        npz_files = list(self.data_dir.glob('*.npz'))
        logger.info(f"Found {len(npz_files)} landmark files")
        
        for npz_file in sorted(npz_files):
            try:
                landmarks, confidence = self.load_landmarks(str(npz_file))
                all_landmarks.append(landmarks)
                all_confidences.append(confidence)
            except Exception as e:
                logger.warning(f"Failed to load {npz_file}: {e}")
                continue
        
        logger.info(f"Loaded {len(all_landmarks)} sequences")
        return all_landmarks, all_confidences
    
    def create_datasets(self) -> Tuple[ExpressionSequenceDataset, 
                                      ExpressionSequenceDataset, 
                                      ExpressionSequenceDataset]:
        """
        Load data and create train/val/test splits.
        
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        # Load all landmarks
        all_landmarks, all_confidences = self.load_all_landmarks()
        
        if not all_landmarks:
            raise ValueError("No landmark files found in data directory")
        
        # Split indices
        n_samples = len(all_landmarks)
        indices = np.arange(n_samples)
        
        # Train/test split
        train_indices, test_indices = train_test_split(
            indices,
            test_size=self.config.test_split,
            random_state=self.config.seed
        )
        
        # Train/val split
        val_size = self.config.val_split / (1 - self.config.test_split)
        train_indices, val_indices = train_test_split(
            train_indices,
            test_size=val_size,
            random_state=self.config.seed
        )
        
        # Create datasets
        train_landmarks = [all_landmarks[i] for i in train_indices]
        train_confidences = [all_confidences[i] for i in train_indices]
        
        val_landmarks = [all_landmarks[i] for i in val_indices]
        val_confidences = [all_confidences[i] for i in val_indices]
        
        test_landmarks = [all_landmarks[i] for i in test_indices]
        test_confidences = [all_confidences[i] for i in test_indices]
        
        logger.info(f"Split: train={len(train_landmarks)}, "
                   f"val={len(val_landmarks)}, test={len(test_landmarks)}")
        
        train_dataset = ExpressionSequenceDataset(
            train_landmarks, train_confidences, self.config, augment=True
        )
        val_dataset = ExpressionSequenceDataset(
            val_landmarks, val_confidences, self.config, augment=False
        )
        test_dataset = ExpressionSequenceDataset(
            test_landmarks, test_confidences, self.config, augment=False
        )
        
        return train_dataset, val_dataset, test_dataset
    
    def create_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create train/val/test dataloaders.
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        train_ds, val_ds, test_ds = self.create_datasets()
        
        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=self.config.shuffle,
            num_workers=self.config.num_workers,
            collate_fn=self._collate_fn
        )
        
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=self._collate_fn
        )
        
        test_loader = DataLoader(
            test_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=self._collate_fn
        )
        
        logger.info(f"Created dataloaders: train={len(train_loader)}, "
                   f"val={len(val_loader)}, test={len(test_loader)}")
        
        return train_loader, val_loader, test_loader
    
    @staticmethod
    def _collate_fn(batch: List[Dict]) -> SequenceBatch:
        """
        Custom collate function for batching.
        
        Args:
            batch: List of samples from dataset
            
        Returns:
            SequenceBatch with stacked tensors
        """
        landmarks = torch.stack([item['landmarks'] for item in batch])
        confidence = torch.stack([item['confidence'] if item['confidence'] is not None 
                                 else torch.ones_like(item['landmarks'][..., 0])
                                 for item in batch])
        sequence_ids = [item['sequence_id'] for item in batch]
        masks = torch.stack([item['mask'] for item in batch])
        
        # Lengths (all same in this batch)
        lengths = torch.full((len(batch),), landmarks.shape[1], dtype=torch.long)
        
        return SequenceBatch(
            landmarks=landmarks,
            confidence=confidence,
            sequence_ids=sequence_ids,
            lengths=lengths,
            masks=masks
        )


class DataAugmentationPipeline:
    """
    Advanced data augmentation with multiple strategies.
    """
    
    @staticmethod
    def rotate_3d(landmarks: torch.Tensor, angles: Tuple[float, float, float]) -> torch.Tensor:
        """
        Rotate landmarks in 3D space.
        
        Args:
            landmarks: (T, 478, 3) tensor
            angles: (rx, ry, rz) rotation angles in radians
            
        Returns:
            Rotated landmarks
        """
        # Rotation matrices
        rx, ry, rz = angles
        
        # X rotation
        cos_x, sin_x = torch.cos(rx), torch.sin(rx)
        Rx = torch.tensor([
            [1, 0, 0],
            [0, cos_x, -sin_x],
            [0, sin_x, cos_x]
        ], dtype=landmarks.dtype, device=landmarks.device)
        
        # Y rotation
        cos_y, sin_y = torch.cos(ry), torch.sin(ry)
        Ry = torch.tensor([
            [cos_y, 0, sin_y],
            [0, 1, 0],
            [-sin_y, 0, cos_y]
        ], dtype=landmarks.dtype, device=landmarks.device)
        
        # Z rotation
        cos_z, sin_z = torch.cos(rz), torch.sin(rz)
        Rz = torch.tensor([
            [cos_z, -sin_z, 0],
            [sin_z, cos_z, 0],
            [0, 0, 1]
        ], dtype=landmarks.dtype, device=landmarks.device)
        
        # Combined rotation
        R = Rz @ Ry @ Rx
        landmarks = torch.matmul(landmarks, R.T)
        
        return landmarks
    
    @staticmethod
    def add_gaussian_noise(landmarks: torch.Tensor, std: float = 0.001) -> torch.Tensor:
        """Add Gaussian noise to landmarks."""
        noise = torch.randn_like(landmarks) * std
        return landmarks + noise
    
    @staticmethod
    def scale(landmarks: torch.Tensor, scale_factor: float) -> torch.Tensor:
        """Scale landmarks uniformly."""
        return landmarks * scale_factor
    
    @staticmethod
    def temporal_dropout(landmarks: torch.Tensor, dropout_rate: float = 0.1) -> torch.Tensor:
        """Randomly drop frames."""
        if torch.rand(1).item() < dropout_rate:
            T = landmarks.shape[0]
            # Randomly select frames to keep
            keep_idx = torch.randperm(T)[:int(T * (1 - dropout_rate))]
            keep_idx = torch.sort(keep_idx)[0]
            # Interpolate missing frames
            landmarks = landmarks[keep_idx]
            # Linear interpolation to restore length
            landmarks = torch.nn.functional.interpolate(
                landmarks.permute(1, 2, 0).unsqueeze(0),
                size=T,
                mode='linear',
                align_corners=True
            ).squeeze(0).permute(2, 0, 1)
        return landmarks


def create_example_dataset(output_dir: str = "/tmp/gpes_example_data",
                          num_sequences: int = 10,
                          seq_length: int = 100) -> None:
    """
    Create example dataset for testing.
    
    Args:
        output_dir: Directory to save example data
        num_sequences: Number of sequences to generate
        seq_length: Frames per sequence
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for seq_idx in range(num_sequences):
        # Generate synthetic landmarks (MediaPipe Face Mesh = 468 landmarks)
        landmarks = np.random.randn(seq_length, 468, 3).astype(np.float32)
        confidence = np.random.uniform(0.8, 1.0, (seq_length, 468)).astype(np.float32)
        
        # Save
        output_file = f"{output_dir}/sequence_{seq_idx:04d}.npz"
        np.savez(output_file, landmarks=landmarks, confidence=confidence)
        logger.info(f"Saved {output_file}")


# Example usage
if __name__ == "__main__":
    logger.info("Expression Dataset Module Loaded")
    
    # Create example data
    example_dir = "/tmp/gpes_example_data"
    create_example_dataset(example_dir, num_sequences=5)
    
    # Create data loader
    config = DatasetConfig(batch_size=2, num_workers=0)
    loader = ExpressionDataLoader(example_dir, config)
    
    # Create dataloaders
    train_dl, val_dl, test_dl = loader.create_dataloaders()
    logger.info(f"Created dataloaders successfully")
    
    # Test batch
    for batch in train_dl:
        logger.info(f"Batch landmarks shape: {batch.landmarks.shape}")
        logger.info(f"Batch confidence shape: {batch.confidence.shape}")
        logger.info(f"Batch sequences: {len(batch.sequence_ids)}")
        break
