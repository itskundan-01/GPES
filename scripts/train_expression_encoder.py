"""
Train Expression Encoder - Phase 2

Training script for the expression encoding model.
Generates synthetic data for initial testing and validation.

Usage:
    python scripts/train_expression_encoder.py --epochs 10 --batch_size 4

Author: GPES Project Team
Phase: 2 (Training)
Status: 🚀 Active
Version: 1.0
"""

import sys
from pathlib import Path

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import argparse
import logging
import os
from datetime import datetime

from expression_encoder import ExpressionAutoencoder
from expression_loss import ExpressionEncoderLoss
from expression_dataset import (
    ExpressionSequenceDataset, DatasetConfig, 
    ExpressionDataLoader, create_example_dataset
)
from expression_trainer import Trainer, TrainingConfig
from expression_evaluator import ExpressionEvaluator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Expression Encoder')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size (default: 8)')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--sequence_length', type=int, default=30,
                        help='Sequence length (default: 30)')
    
    # Model parameters
    parser.add_argument('--latent_dim', type=int, default=512,
                        help='Latent dimension (default: 512)')
    parser.add_argument('--temporal_hidden', type=int, default=512,
                        help='Temporal hidden dimension (default: 512)')
    parser.add_argument('--spatial_hidden', type=int, default=512,
                        help='Spatial hidden dimension (default: 512 - must match temporal for feature matching loss)')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Directory with landmark data (if None, uses synthetic)')
    parser.add_argument('--num_synthetic_sequences', type=int, default=100,
                        help='Number of synthetic sequences (default: 100)')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cuda, cpu, or auto (default: auto)')
    
    # Checkpointing
    parser.add_argument('--checkpoint_dir', type=str, 
                        default='checkpoints/expression_encoder',
                        help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str,
                        default='logs/expression_encoder',
                        help='TensorBoard log directory')
    
    # Optimizer
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'adamw', 'sgd'],
                        help='Optimizer type (default: adam)')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'plateau', 'none'],
                        help='Learning rate scheduler (default: cosine)')
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience (default: 10)')
    
    return parser.parse_args()


def create_synthetic_data(args):
    """
    Create synthetic data for testing.
    
    Args:
        args: Command line arguments
        
    Returns:
        Dictionary with train/val/test dataloaders
    """
    logger.info("Generating synthetic training data...")
    
    # Create temporary directory for synthetic data
    temp_dir = "/tmp/gpes_synthetic_train"
    os.makedirs(temp_dir, exist_ok=True)
    
    # Generate synthetic sequences (saves to files)
    create_example_dataset(
        output_dir=temp_dir,
        num_sequences=args.num_synthetic_sequences,
        seq_length=args.sequence_length
    )
    
    # Load the generated files
    sequences = []
    confidences = []
    for i in range(args.num_synthetic_sequences):
        file_path = f"{temp_dir}/sequence_{i:04d}.npz"
        data = np.load(file_path)
        sequences.append(data['landmarks'])
        confidences.append(data['confidence'])
    
    logger.info(f"Generated {len(sequences)} synthetic sequences")
    
    # Create dataset config
    config = DatasetConfig(
        sequence_length=args.sequence_length,
        stride=10,
        augment=True,
        augment_prob=0.5,
        normalize=True
    )
    
    # Split into train/val/test
    num_train = int(0.7 * len(sequences))
    num_val = int(0.15 * len(sequences))
    
    train_sequences = sequences[:num_train]
    train_confidences = confidences[:num_train]
    val_sequences = sequences[num_train:num_train + num_val]
    val_confidences = confidences[num_train:num_train + num_val]
    test_sequences = sequences[num_train + num_val:]
    test_confidences = confidences[num_train + num_val:]
    
    logger.info(f"Split: Train={len(train_sequences)}, "
                f"Val={len(val_sequences)}, Test={len(test_sequences)}")
    
    # Create datasets
    train_dataset = ExpressionSequenceDataset(
        train_sequences, confidences=train_confidences, config=config, augment=True
    )
    val_dataset = ExpressionSequenceDataset(
        val_sequences, confidences=val_confidences, config=config, augment=False
    )
    test_dataset = ExpressionSequenceDataset(
        test_sequences, confidences=test_confidences, config=config, augment=False
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Use 0 for simplicity
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


def load_real_data(args):
    """
    Load real landmark data.
    
    Args:
        args: Command line arguments
        
    Returns:
        Dictionary with train/val/test dataloaders
    """
    logger.info(f"Loading data from {args.data_dir}...")
    
    loader = ExpressionDataLoader()
    dataloaders = loader.create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        train_split=0.7,
        val_split=0.15,
        test_split=0.15,
        num_workers=0
    )
    
    return dataloaders


def main():
    """Main training function."""
    args = parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Create data loaders
    if args.data_dir is None:
        logger.info("Using synthetic data for training")
        dataloaders = create_synthetic_data(args)
    else:
        logger.info("Loading real data")
        dataloaders = load_real_data(args)
    
    # Create model
    logger.info("Creating Expression Autoencoder model...")
    model = ExpressionAutoencoder(
        latent_dim=args.latent_dim,
        temporal_hidden=args.temporal_hidden,
        spatial_hidden=args.spatial_hidden,
        num_landmarks=468,  # MediaPipe Face Mesh landmark count
        num_gcn_layers=2,
        max_seq_len=args.sequence_length
    ).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model has {num_params:,} parameters")
    
    # Create loss function
    loss_fn = ExpressionEncoderLoss()
    
    # Create training config
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        optimizer=args.optimizer,
        scheduler=args.scheduler if args.scheduler != 'none' else None,
        gradient_clip=1.0,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        early_stopping_patience=args.patience,
        val_every=1,
        mixed_precision=False,  # Can enable for faster training
        device=str(device)
    )
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        config=config
    )
    
    # Train model
    logger.info("Starting training...")
    logger.info(f"Training for {args.epochs} epochs")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Sequence length: {args.sequence_length}")
    logger.info("=" * 80)
    
    try:
        history = trainer.train()
        
        logger.info("=" * 80)
        logger.info("Training completed successfully!")
        
        # Print final metrics
        if history and 'train' in history and 'val' in history:
            train_losses = [h['loss'] for h in history['train']]
            val_losses = [h['loss'] for h in history['val']]
            
            if train_losses and val_losses:
                final_train_loss = train_losses[-1]
                final_val_loss = val_losses[-1]
                best_val_loss = min(val_losses)
                
                logger.info(f"Final Training Loss: {final_train_loss:.6f}")
                logger.info(f"Final Validation Loss: {final_val_loss:.6f}")
                logger.info(f"Best Validation Loss: {best_val_loss:.6f}")
        
        # Evaluate on test set
        logger.info("=" * 80)
        logger.info("Evaluating on test set...")
        
        evaluator = ExpressionEvaluator(model)
        
        # Collect test data
        test_data = {
            'landmarks': [],
            'reconstructed': [],
            'latent': [],
            'confidence': []
        }
        
        model.eval()
        with torch.no_grad():
            for batch in dataloaders['test']:
                landmarks = batch['landmarks'].to(device)
                confidence = batch['confidence'].to(device)
                
                output = model(landmarks)
                
                test_data['landmarks'].append(landmarks.cpu())
                test_data['reconstructed'].append(
                    output.reconstructed_landmarks.cpu()
                )
                test_data['latent'].append(output.latent_vector.cpu())
                test_data['confidence'].append(confidence.cpu())
        
        # Concatenate
        test_data = {
            k: torch.cat(v, dim=0) for k, v in test_data.items()
        }
        
        # Evaluate
        metrics = evaluator.evaluate(
            test_data['landmarks'],
            test_data['reconstructed'],
            test_data['latent'],
            test_data['confidence']
        )
        
        # Print test metrics
        logger.info("Test Set Metrics:")
        logger.info(f"  Reconstruction MSE: {metrics.reconstruction_mse:.6f}")
        logger.info(f"  Reconstruction MAE: {metrics.reconstruction_mae:.6f}")
        logger.info(f"  Reconstruction RMSE: {metrics.reconstruction_rmse:.6f}")
        logger.info(f"  Latent Coverage: {metrics.latent_coverage:.4f}")
        logger.info(f"  Latent Uniformity: {metrics.latent_uniformity:.4f}")
        logger.info(f"  Temporal Smoothness: {metrics.temporal_smoothness:.6f}")
        
        logger.info("=" * 80)
        logger.info("Training and evaluation complete!")
        logger.info(f"Checkpoints saved to: {args.checkpoint_dir}")
        logger.info(f"Logs saved to: {args.log_dir}")
        
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        logger.info("Saving checkpoint...")
        trainer._save_checkpoint(epoch=trainer.current_epoch, is_best=False)
        logger.info("Checkpoint saved")
    
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
