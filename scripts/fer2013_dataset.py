"""
FER2013 Landmark Dataset Loader

Loads preprocessed facial landmarks from FER2013 dataset and creates
temporal sequences for training the expression autoencoder.

Author: GPES Team
Date: November 2025
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class FER2013LandmarkDataset(Dataset):
    """
    Load preprocessed FER2013 landmarks and create temporal sequences.
    
    Since FER2013 images are static, we create synthetic temporal sequences
    by adding slight variations to simulate video frames.
    """
    
    def __init__(
        self,
        landmarks_file: str,
        labels_file: str,
        sequence_length: int = 30,
        augmentation_noise: float = 0.002,
        normalize: bool = True
    ):
        """
        Initialize FER2013 landmark dataset.
        
        Args:
            landmarks_file: Path to preprocessed landmarks (.npy file)
            labels_file: Path to emotion labels (.npy file)
            sequence_length: Number of frames per sequence
            augmentation_noise: Std dev of Gaussian noise for temporal variation
            normalize: Whether to normalize landmarks to [0, 1]
        """
        self.landmarks = np.load(landmarks_file)  # Shape: (N, 468, 3)
        self.labels = np.load(labels_file)        # Shape: (N,)
        self.sequence_length = sequence_length
        self.augmentation_noise = augmentation_noise
        self.normalize = normalize
        
        logger.info(f"Loaded FER2013 dataset:")
        logger.info(f"  • Landmarks: {self.landmarks.shape}")
        logger.info(f"  • Labels: {self.labels.shape}")
        logger.info(f"  • Sequence length: {sequence_length}")
        logger.info(f"  • Augmentation noise: {augmentation_noise}")
    
    def __len__(self) -> int:
        return len(self.landmarks)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a single sequence.
        
        Args:
            idx: Index of the base landmark
            
        Returns:
            Dictionary with 'landmarks' and 'label' keys
        """
        # Get base landmark and label
        base_landmarks = self.landmarks[idx].copy()  # Shape: (468, 3)
        label = self.labels[idx]
        
        # Create temporal sequence by adding progressive noise
        sequence = []
        for t in range(self.sequence_length):
            # Add time-varying noise to simulate motion
            # Noise increases slightly over time to simulate natural movement
            noise_scale = self.augmentation_noise * (1.0 + 0.1 * t / self.sequence_length)
            noise = np.random.normal(0, noise_scale, base_landmarks.shape)
            
            frame = base_landmarks + noise
            
            # Clip to valid range if normalized
            if self.normalize:
                frame = np.clip(frame, 0.0, 1.0)
            
            sequence.append(frame)
        
        sequence = np.array(sequence, dtype=np.float32)  # Shape: (30, 468, 3)
        
        return {
            'landmarks': torch.FloatTensor(sequence),
            'label': torch.LongTensor([label]),
            'confidence': None
        }
    
    def get_emotion_counts(self) -> dict:
        """Get count of samples per emotion."""
        emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        counts = {}
        for idx, emotion in enumerate(emotions):
            counts[emotion] = int(np.sum(self.labels == idx))
        return counts


def collate_fn(batch):
    """Custom collate function to handle None values in confidence."""
    landmarks = torch.stack([item['landmarks'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    
    return {
        'landmarks': landmarks,
        'label': labels,
        'confidence': None
    }


def create_fer2013_dataloaders(
    landmarks_file: str,
    labels_file: str,
    batch_size: int = 4,
    sequence_length: int = 30,
    train_split: float = 0.8,
    val_split: float = 0.1,
    num_workers: int = 0,
    seed: int = 42
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, validation, and test dataloaders from FER2013 landmarks.
    
    Args:
        landmarks_file: Path to landmarks file
        labels_file: Path to labels file
        batch_size: Batch size
        sequence_length: Sequence length
        train_split: Fraction for training
        val_split: Fraction for validation (rest is test)
        num_workers: Number of data loading workers
        seed: Random seed for reproducibility
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create full dataset
    dataset = FER2013LandmarkDataset(
        landmarks_file=landmarks_file,
        labels_file=labels_file,
        sequence_length=sequence_length
    )
    
    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    torch.manual_seed(seed)
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size, test_size]
    )
    
    # Create dataloaders with custom collate function
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    logger.info(f"Created dataloaders:")
    logger.info(f"  • Train: {len(train_dataset)} samples ({train_size/total_size*100:.1f}%)")
    logger.info(f"  • Val: {len(val_dataset)} samples ({val_size/total_size*100:.1f}%)")
    logger.info(f"  • Test: {len(test_dataset)} samples ({test_size/total_size*100:.1f}%)")
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset
    dataset = FER2013LandmarkDataset(
        landmarks_file="data/fer2013_preprocessed/train_landmarks.npy",
        labels_file="data/fer2013_preprocessed/train_labels.npy",
        sequence_length=30
    )
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"\nEmotion counts:")
    for emotion, count in dataset.get_emotion_counts().items():
        print(f"  {emotion:8s}: {count}")
    
    # Test getting a sample
    sequence, label = dataset[0]
    print(f"\nSample sequence shape: {sequence.shape}")
    print(f"Sample label: {label}")
