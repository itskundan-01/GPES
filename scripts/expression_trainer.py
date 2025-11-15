"""
Expression Encoder Training Pipeline - Phase 2

Complete training framework with validation, checkpointing, and monitoring.

Features:
  - Training loop with adaptive loss scheduling
  - Validation and early stopping
  - Model checkpointing
  - Tensorboard and wandb logging
  - Learning rate scheduling
  - Gradient clipping and normalization
  - Mixed precision training support

Author: GPES Project Team
Phase: 2 (Training)
Status: 🚀 In Development
Version: 1.0
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass, field
import logging
from pathlib import Path
import json
from datetime import datetime
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional tensorboard import
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    logger.warning("TensorBoard not available. Install with: pip install tensorboard")


@dataclass
class TrainingConfig:
    """Configuration for training."""
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    
    # Optimization
    optimizer: str = 'adam'  # adam, sgd, adamw
    scheduler: str = 'cosine'  # cosine, plateau, none
    warmup_epochs: int = 5
    
    # Validation
    val_every: int = 1  # Validate every N epochs
    early_stopping_patience: int = 15
    
    # Logging
    log_every: int = 100  # Log every N batches
    log_dir: str = './logs'
    checkpoint_dir: str = './checkpoints'
    
    # Devices
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    mixed_precision: bool = False
    
    # Seeds
    seed: int = 42


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    epoch: int = 0
    batch: int = 0
    loss: float = 0.0
    reconstruction_loss: float = 0.0
    temporal_loss: float = 0.0
    disentangle_loss: float = 0.0
    learning_rate: float = 0.0
    time_elapsed: float = 0.0
    
    metrics: Dict = field(default_factory=dict)


class Trainer:
    """
    Training orchestrator for Expression Encoder.
    
    Handles training loop, validation, checkpointing, and monitoring.
    """
    
    def __init__(self, model: nn.Module, loss_fn: nn.Module,
                 train_loader: DataLoader, val_loader: DataLoader,
                 config: Optional[TrainingConfig] = None):
        """
        Initialize trainer.
        
        Args:
            model: Expression encoder model
            loss_fn: Combined loss function
            train_loader: Training dataloader
            val_loader: Validation dataloader
            config: TrainingConfig object
        """
        self.model = model
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or TrainingConfig()
        
        # Setup device
        self.device = torch.device(self.config.device)
        self.model = self.model.to(self.device)
        self.loss_fn = self.loss_fn.to(self.device)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup scheduler
        self.scheduler = self._create_scheduler()
        
        # Logging
        self.log_dir = Path(self.config.log_dir)
        self.log_dir.mkdir(exist_ok=True)
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(str(self.log_dir))
        else:
            self.writer = None
        
        # Checkpointing
        self.checkpoint_dir = Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Metrics tracking
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.global_step = 0
        
        # History
        self.train_history = []
        self.val_history = []
        
        logger.info(f"Trainer initialized on device: {self.device}")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer."""
        if self.config.optimizer == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")
    
    def _create_scheduler(self) -> Optional[object]:
        """Create learning rate scheduler."""
        if self.config.scheduler == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs,
                eta_min=1e-6
            )
        elif self.config.scheduler == 'plateau':
            return ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                verbose=True
            )
        else:
            return None
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Epoch number
            
        Returns:
            Dictionary of epoch metrics
        """
        self.model.train()
        epoch_losses = []
        epoch_metrics = {
            'reconstruction': [],
            'temporal': [],
            'disentangle': [],
        }
        
        start_time = time.time()
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            landmarks = batch['landmarks'].to(self.device)
            confidence = batch['confidence'].to(self.device) if 'confidence' in batch and batch['confidence'] is not None else None
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Expression encoding
            expression_data = self.model(landmarks)
            
            # Loss calculation
            loss_dict = self.loss_fn(
                expression_data.reconstructed_landmarks,
                landmarks,
                expression_data.latent_vector,
                expression_data.temporal_context,
                expression_data.spatial_features,
                confidence=confidence
            )
            
            loss = loss_dict['total']
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
            
            # Optimization step
            self.optimizer.step()
            
            # Track metrics
            epoch_losses.append(loss.item())
            epoch_metrics['reconstruction'].append(loss_dict['reconstruction'].item())
            epoch_metrics['temporal'].append(loss_dict['temporal_smoothness'].item())
            epoch_metrics['disentangle'].append(loss_dict['disentanglement'].item())
            
            # Logging
            if (batch_idx + 1) % self.config.log_every == 0:
                avg_loss = np.mean(epoch_losses[-self.config.log_every:])
                logger.info(
                    f"Epoch {epoch} [{batch_idx+1}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.6f}"
                )
                
                # Tensorboard logging
                if self.writer is not None:
                    self.writer.add_scalar('train/loss_batch', loss.item(), self.global_step)
                    self.writer.add_scalar('train/lr', 
                                          self.optimizer.param_groups[0]['lr'],
                                          self.global_step)
            
            self.global_step += 1
        
        # Epoch statistics
        epoch_time = time.time() - start_time
        metrics = {
            'loss': np.mean(epoch_losses),
            'reconstruction': np.mean(epoch_metrics['reconstruction']),
            'temporal': np.mean(epoch_metrics['temporal']),
            'disentangle': np.mean(epoch_metrics['disentangle']),
            'time': epoch_time,
            'lr': self.optimizer.param_groups[0]['lr'],
        }
        
        # Tensorboard logging
        if self.writer is not None:
            self.writer.add_scalar('train/loss_epoch', metrics['loss'], epoch)
            self.writer.add_scalar('train/reconstruction', metrics['reconstruction'], epoch)
            self.writer.add_scalar('train/temporal', metrics['temporal'], epoch)
        
        logger.info(
            f"Epoch {epoch} completed - Loss: {metrics['loss']:.6f}, "
            f"Time: {epoch_time:.2f}s"
        )
        
        return metrics
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Validate on validation set.
        
        Args:
            epoch: Epoch number
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        val_losses = []
        val_metrics = {
            'reconstruction': [],
            'temporal': [],
            'disentangle': [],
        }
        
        start_time = time.time()
        
        for batch in self.val_loader:
            # Move to device
            landmarks = batch['landmarks'].to(self.device)
            confidence = batch['confidence'].to(self.device) if 'confidence' in batch and batch['confidence'] is not None else None
            
            # Forward pass
            expression_data = self.model(landmarks)
            
            # Loss calculation
            loss_dict = self.loss_fn(
                expression_data.reconstructed_landmarks,
                landmarks,
                expression_data.latent_vector,
                expression_data.temporal_context,
                expression_data.spatial_features,
                confidence=confidence
            )
            
            loss = loss_dict['total']
            
            # Track metrics
            val_losses.append(loss.item())
            val_metrics['reconstruction'].append(loss_dict['reconstruction'].item())
            val_metrics['temporal'].append(loss_dict['temporal_smoothness'].item())
            val_metrics['disentangle'].append(loss_dict['disentanglement'].item())
        
        # Validation statistics
        val_time = time.time() - start_time
        metrics = {
            'loss': np.mean(val_losses),
            'reconstruction': np.mean(val_metrics['reconstruction']),
            'temporal': np.mean(val_metrics['temporal']),
            'disentangle': np.mean(val_metrics['disentangle']),
            'time': val_time,
        }
        
        # Tensorboard logging
        if self.writer is not None:
            self.writer.add_scalar('val/loss', metrics['loss'], epoch)
            self.writer.add_scalar('val/reconstruction', metrics['reconstruction'], epoch)
            self.writer.add_scalar('val/temporal', metrics['temporal'], epoch)
        
        logger.info(
            f"Validation {epoch} - Loss: {metrics['loss']:.6f}, "
            f"Time: {val_time:.2f}s"
        )
        
        # Early stopping check
        if metrics['loss'] < self.best_val_loss:
            self.best_val_loss = metrics['loss']
            self.patience_counter = 0
            self._save_checkpoint(epoch, is_best=True)
        else:
            self.patience_counter += 1
        
        return metrics
    
    def train(self) -> Dict[str, List]:
        """
        Full training loop.
        
        Returns:
            Dictionary with training and validation history
        """
        logger.info(f"Starting training for {self.config.epochs} epochs")
        
        for epoch in range(self.config.epochs):
            # Training
            train_metrics = self.train_epoch(epoch)
            self.train_history.append(train_metrics)
            
            # Validation
            if (epoch + 1) % self.config.val_every == 0:
                val_metrics = self.validate(epoch)
                self.val_history.append(val_metrics)
                
                # Learning rate scheduling
                if self.config.scheduler == 'plateau' and self.scheduler is not None:
                    self.scheduler.step(val_metrics['loss'])
                
                # Early stopping
                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            # Learning rate scheduling (cosine)
            if self.config.scheduler == 'cosine' and self.scheduler is not None:
                self.scheduler.step()
            
            # Checkpoint
            if (epoch + 1) % 10 == 0:
                self._save_checkpoint(epoch)
        
        logger.info("Training completed")
        self._save_history()
        if self.writer is not None:
            self.writer.close()
        
        return {
            'train': self.train_history,
            'val': self.val_history,
        }
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """
        Save model checkpoint.
        
        Args:
            epoch: Epoch number
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'loss': self.best_val_loss,
            'global_step': self.global_step,
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(checkpoint, checkpoint_path)
        logger.debug(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best checkpoint: {best_path}")
    
    def _save_history(self) -> None:
        """Save training history to JSON."""
        history = {
            'train': self.train_history,
            'val': self.val_history,
            'config': self.config.__dict__,
        }
        
        history_path = self.log_dir / "training_history.json"
        
        # Convert to JSON-serializable format
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        history = convert_to_serializable(history)
        
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info(f"Saved training history: {history_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        logger.info(f"Loaded checkpoint from {checkpoint_path}")


class ValidationCallback:
    """
    Callback for validation monitoring and early stopping.
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        """
        Initialize callback.
        
        Args:
            patience: Number of epochs without improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check early stopping condition.
        
        Args:
            val_loss: Validation loss
            
        Returns:
            True if should stop training
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


class GradientAccumulator:
    """
    Utility for gradient accumulation (useful for large batch sizes).
    """
    
    def __init__(self, accumulation_steps: int = 1):
        """
        Initialize accumulator.
        
        Args:
            accumulation_steps: Number of steps to accumulate
        """
        self.accumulation_steps = accumulation_steps
        self.step = 0
    
    def should_update(self) -> bool:
        """Check if should update optimizer."""
        self.step += 1
        return self.step % self.accumulation_steps == 0
    
    def reset(self) -> None:
        """Reset step counter."""
        self.step = 0


# Example usage
if __name__ == "__main__":
    logger.info("Expression Trainer Module Loaded")
    logger.info("Use this module with ExpressionAutoencoder and ExpressionEncoderLoss")
