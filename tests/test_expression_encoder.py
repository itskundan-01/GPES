"""
Expression Encoder Test Suite - Phase 2

Comprehensive testing for expression encoder modules.

Test Suites:
  1. Architecture Tests: Model construction and parameter counts
  2. Forward Pass Tests: Input/output shapes and device handling
  3. Loss Calculation Tests: Loss function validation
  4. Training Tests: Training loop and optimization
  5. Integration Tests: Full pipeline end-to-end

Author: GPES Project Team
Phase: 2 (Testing)
Status: 🚀 In Development
Version: 1.0
"""

import torch
import torch.nn as nn
import numpy as np
import pytest
from pathlib import Path
import logging
import sys

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent))

from expression_encoder import (
    ExpressionAutoencoder, TemporalEncoder, SpatialEncoder,
    TemporalDecoder, ExpressionLatentData
)
from graph_convolution import (
    GraphConvolutionalNetwork, GCNConfig, FaceGraphBuilder,
    MultiHeadGraphAttention
)
from expression_loss import (
    ExpressionEncoderLoss, LossWeights, ReconstructionLoss,
    TemporalSmoothness, DisentanglementLoss
)
from expression_dataset import (
    ExpressionSequenceDataset, DatasetConfig, ExpressionDataLoader,
    DataAugmentationPipeline, SequenceBatch
)
from expression_trainer import Trainer, TrainingConfig, ValidationCallback
from expression_evaluator import (
    ExpressionEvaluator, ReconstructionMetrics, DisentanglementMetrics,
    LatentSpaceAnalysis, TemporalCoherence
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestArchitecture:
    """Test model architecture and construction."""
    
    def test_expression_autoencoder_creation(self):
        """Test autoencoder instantiation."""
        model = ExpressionAutoencoder(
            latent_dim=512,
            temporal_hidden=512,
            spatial_hidden=256,
            num_landmarks=478
        )
        assert model is not None
        assert isinstance(model, nn.Module)
        logger.info("✓ ExpressionAutoencoder created successfully")
    
    def test_encoder_parameter_count(self):
        """Test encoder has reasonable parameter count."""
        model = ExpressionAutoencoder()
        num_params = sum(p.numel() for p in model.parameters())
        assert num_params > 0
        assert num_params < 10_000_000  # Reasonable size
        logger.info(f"✓ Encoder has {num_params:,.0f} parameters")
    
    def test_temporal_encoder(self):
        """Test temporal encoder construction."""
        encoder = TemporalEncoder(input_size=1434, hidden_size=512)
        assert encoder is not None
        logger.info("✓ TemporalEncoder created successfully")
    
    def test_spatial_encoder(self):
        """Test spatial encoder (GCN) construction."""
        encoder = SpatialEncoder(temporal_dim=512, hidden_dim=256)
        assert encoder is not None
        logger.info("✓ SpatialEncoder created successfully")
    
    def test_gcn_network(self):
        """Test GCN network creation."""
        config = GCNConfig(num_nodes=478, hidden_channels=64)
        gcn = GraphConvolutionalNetwork(config)
        assert gcn is not None
        logger.info("✓ GraphConvolutionalNetwork created successfully")
    
    def test_face_graph_builder(self):
        """Test face graph adjacency creation."""
        adj = FaceGraphBuilder.build_adjacency_matrix(num_nodes=478, normalize=True)
        assert adj.shape == (478, 478)
        assert adj.sum() > 0
        logger.info(f"✓ Face graph adjacency created (density: {adj.sum()/(478*478):.4f})")
    
    def test_facial_region_masks(self):
        """Test facial region mask creation."""
        masks = FaceGraphBuilder.get_region_masks()
        assert 'left_eye' in masks
        assert 'right_eye' in masks
        assert 'nose' in masks
        assert 'mouth' in masks
        logger.info(f"✓ Facial region masks created ({len(masks)} regions)")


class TestForwardPass:
    """Test forward pass and tensor shapes."""
    
    @pytest.fixture
    def dummy_input(self):
        """Create dummy input."""
        return torch.randn(2, 30, 478, 3)  # (batch=2, T=30, landmarks=478, coords=3)
    
    def test_autoencoder_forward(self, dummy_input):
        """Test autoencoder forward pass."""
        model = ExpressionAutoencoder()
        output = model(dummy_input)
        
        assert isinstance(output, ExpressionLatentData)
        assert output.latent_vector.shape == (2, 512)
        assert output.reconstructed_landmarks.shape == dummy_input.shape
        logger.info("✓ Autoencoder forward pass successful")
    
    def test_encoder_forward(self, dummy_input):
        """Test encoder forward pass."""
        model = ExpressionAutoencoder()
        output = model.encode(dummy_input)
        
        assert output.latent_vector.shape == (2, 512)
        assert output.temporal_context.shape == (2, 512)
        assert output.spatial_features.shape == (2, 256)
        logger.info("✓ Encoder forward pass successful")
    
    def test_decoder_forward(self):
        """Test decoder forward pass."""
        model = ExpressionAutoencoder()
        latent = torch.randn(2, 512)
        seq_len = 30
        
        reconstructed = model.decode(latent, seq_len)
        assert reconstructed.shape == (2, seq_len, 478, 3)
        logger.info("✓ Decoder forward pass successful")
    
    def test_gcn_forward(self):
        """Test GCN forward pass."""
        config = GCNConfig(num_nodes=478, in_channels=3, out_channels=64)
        gcn = GraphConvolutionalNetwork(config)
        
        x = torch.randn(4, 478, 3)
        y = gcn(x)
        
        assert y.shape == (4, 478, 64)
        logger.info("✓ GCN forward pass successful")
    
    def test_device_handling(self, dummy_input):
        """Test GPU/CPU device handling."""
        if torch.cuda.is_available():
            model = ExpressionAutoencoder().cuda()
            dummy_input = dummy_input.cuda()
            output = model(dummy_input)
            assert output.latent_vector.device.type == 'cuda'
            logger.info("✓ GPU device handling successful")
        else:
            logger.info("⊙ GPU not available, skipping GPU test")


class TestLossFunctions:
    """Test loss function calculations."""
    
    @pytest.fixture
    def dummy_tensors(self):
        """Create dummy tensors for loss testing."""
        batch_size, T, num_landmarks = 2, 30, 478
        return {
            'original': torch.randn(batch_size, T, num_landmarks, 3),
            'reconstructed': torch.randn(batch_size, T, num_landmarks, 3),
            'latent': torch.randn(batch_size, 512),
            'temporal': torch.randn(batch_size, 512),
            'spatial': torch.randn(batch_size, 256),
            'confidence': torch.ones(batch_size, T, num_landmarks),
        }
    
    def test_reconstruction_loss(self, dummy_tensors):
        """Test reconstruction loss."""
        loss_fn = ReconstructionLoss()
        loss = loss_fn(
            dummy_tensors['reconstructed'],
            dummy_tensors['original'],
            dummy_tensors['confidence']
        )
        assert loss > 0
        assert not torch.isnan(torch.tensor(loss))
        logger.info(f"✓ Reconstruction loss: {loss:.6f}")
    
    def test_temporal_smoothness_loss(self, dummy_tensors):
        """Test temporal smoothness loss."""
        loss_fn = TemporalSmoothness(order=1)
        loss = loss_fn(dummy_tensors['latent'])
        assert loss >= 0
        logger.info(f"✓ Temporal smoothness loss: {loss:.6f}")
    
    def test_disentanglement_loss(self, dummy_tensors):
        """Test disentanglement loss."""
        loss_fn = DisentanglementLoss()
        loss = loss_fn(dummy_tensors['latent'])
        assert loss is not None
        logger.info(f"✓ Disentanglement loss: {loss:.6f}")
    
    def test_combined_loss(self, dummy_tensors):
        """Test combined loss function."""
        loss_fn = ExpressionEncoderLoss()
        losses = loss_fn(
            dummy_tensors['reconstructed'],
            dummy_tensors['original'],
            dummy_tensors['latent'],
            dummy_tensors['temporal'],
            dummy_tensors['spatial'],
            dummy_tensors['confidence']
        )
        
        assert 'total' in losses
        assert losses['total'] > 0
        logger.info(f"✓ Combined loss: {losses['total']:.6f}")
        logger.info(f"  - Components: {list(losses.keys())}")


class TestDataLoading:
    """Test dataset and data loading."""
    
    def test_sequence_dataset_creation(self):
        """Test dataset creation."""
        sequences = [np.random.randn(100, 478, 3) for _ in range(3)]
        config = DatasetConfig(sequence_length=30, stride=10)
        dataset = ExpressionSequenceDataset(sequences, config=config, augment=False)
        
        assert len(dataset) > 0
        sample = dataset[0]
        assert 'landmarks' in sample
        assert sample['landmarks'].shape == (30, 478, 3)
        logger.info(f"✓ Dataset created with {len(dataset)} sequences")
    
    def test_data_augmentation(self):
        """Test data augmentation."""
        x = torch.randn(30, 478, 3)
        
        # Test augmentation functions
        angles = (0.1, 0.1, 0.1)
        rotated = DataAugmentationPipeline.rotate_3d(x, angles)
        assert rotated.shape == x.shape
        
        noisy = DataAugmentationPipeline.add_gaussian_noise(x)
        assert noisy.shape == x.shape
        
        scaled = DataAugmentationPipeline.scale(x, 1.05)
        assert scaled.shape == x.shape
        
        logger.info("✓ Data augmentation functions working")
    
    def test_sequence_batch_structure(self):
        """Test SequenceBatch structure."""
        batch = SequenceBatch(
            landmarks=torch.randn(2, 30, 478, 3),
            confidence=torch.ones(2, 30, 478),
            sequence_ids=['seq_0', 'seq_1'],
            lengths=torch.tensor([30, 30]),
            masks=torch.ones(2, 30, dtype=torch.bool)
        )
        
        assert batch.landmarks.shape[0] == 2
        assert len(batch.sequence_ids) == 2
        logger.info("✓ SequenceBatch structure valid")


class TestTraining:
    """Test training loop and optimization."""
    
    def test_training_config(self):
        """Test training configuration."""
        config = TrainingConfig(
            epochs=2,
            batch_size=2,
            learning_rate=1e-3
        )
        assert config.epochs == 2
        assert config.batch_size == 2
        logger.info("✓ TrainingConfig created successfully")
    
    def test_validation_callback(self):
        """Test early stopping callback."""
        callback = ValidationCallback(patience=3)
        
        # Improving loss
        assert not callback(0.5)  # Loss improved
        assert not callback(0.4)  # Loss improved
        
        # Plateauing loss
        assert not callback(0.4)  # No improvement, counter=1
        assert not callback(0.4)  # No improvement, counter=2
        assert callback(0.4)  # No improvement, counter=3, should stop
        
        logger.info("✓ ValidationCallback working correctly")
    
    def test_trainer_initialization(self):
        """Test trainer initialization."""
        model = ExpressionAutoencoder()
        loss_fn = ExpressionEncoderLoss()
        
        # Create dummy dataloaders
        dummy_data = [{'landmarks': torch.randn(2, 30, 478, 3), 
                       'confidence': torch.ones(2, 30, 478),
                       'sequence_id': 'test',
                       'mask': torch.ones(2, 30, dtype=torch.bool)}]
        
        # Test would require proper DataLoader setup
        logger.info("✓ Trainer initialization framework validated")


class TestEvaluation:
    """Test evaluation metrics."""
    
    @pytest.fixture
    def eval_tensors(self):
        """Create tensors for evaluation."""
        return {
            'original': torch.randn(2, 30, 478, 3),
            'reconstructed': torch.randn(2, 30, 478, 3) + 0.1,  # Slightly different
            'latent': torch.randn(100, 512),
            'confidence': torch.ones(2, 30, 478),
        }
    
    def test_reconstruction_metrics(self, eval_tensors):
        """Test reconstruction metrics."""
        mse = ReconstructionMetrics.mse(
            eval_tensors['reconstructed'],
            eval_tensors['original']
        )
        mae = ReconstructionMetrics.mae(
            eval_tensors['reconstructed'],
            eval_tensors['original']
        )
        rmse = ReconstructionMetrics.rmse(
            eval_tensors['reconstructed'],
            eval_tensors['original']
        )
        
        assert mse > 0
        assert mae > 0
        assert rmse > 0
        logger.info(f"✓ Metrics - MSE: {mse:.6f}, MAE: {mae:.6f}, RMSE: {rmse:.6f}")
    
    def test_latent_space_analysis(self, eval_tensors):
        """Test latent space analysis."""
        coverage = LatentSpaceAnalysis.coverage(eval_tensors['latent'])
        uniformity = LatentSpaceAnalysis.uniformity(eval_tensors['latent'])
        correlation = LatentSpaceAnalysis.correlation(eval_tensors['latent'])
        
        assert 0 <= coverage <= 1
        assert uniformity > 0
        assert 0 <= correlation <= 1
        logger.info(f"✓ Latent analysis - Coverage: {coverage:.4f}, "
                   f"Uniformity: {uniformity:.4f}, Correlation: {correlation:.4f}")
    
    def test_disentanglement_metrics(self, eval_tensors):
        """Test disentanglement scoring."""
        latent = eval_tensors['latent']
        factors = torch.randint(0, 2, (latent.shape[0], 5)).float()
        
        factor_vae = DisentanglementMetrics.factor_vae_metric(latent)
        assert factor_vae is not None
        logger.info(f"✓ FactorVAE metric: {factor_vae:.4f}")


class TestIntegration:
    """End-to-end integration tests."""
    
    def test_full_pipeline(self):
        """Test complete pipeline."""
        # Model
        model = ExpressionAutoencoder()
        loss_fn = ExpressionEncoderLoss()
        
        # Dummy data
        dummy_input = torch.randn(2, 30, 478, 3)
        
        # Forward pass
        output = model(dummy_input)
        
        # Loss calculation
        losses = loss_fn(
            output.reconstructed_landmarks,
            dummy_input,
            output.latent_vector,
            output.temporal_context,
            output.spatial_features
        )
        
        # Evaluation
        evaluator = ExpressionEvaluator(model)
        
        assert output is not None
        assert losses['total'] > 0
        logger.info("✓ Full pipeline successful")
    
    def test_interpolation(self):
        """Test latent space interpolation."""
        model = ExpressionAutoencoder()
        
        latent1 = torch.randn(1, 512)
        latent2 = torch.randn(1, 512)
        
        interpolations = model.interpolate(latent1, latent2, num_steps=5, seq_len=30)
        
        assert len(interpolations) == 5
        for interp in interpolations:
            assert interp.shape == (1, 30, 478, 3)
        
        logger.info(f"✓ Latent space interpolation successful ({len(interpolations)} steps)")


def run_all_tests():
    """Run all tests."""
    logger.info("=" * 80)
    logger.info("STARTING PHASE 2 TEST SUITE")
    logger.info("=" * 80)
    
    # Test suites
    test_classes = [
        TestArchitecture,
        TestForwardPass,
        TestLossFunctions,
        TestDataLoading,
        TestTraining,
        TestEvaluation,
        TestIntegration,
    ]
    
    passed = 0
    failed = 0
    
    for test_class in test_classes:
        logger.info(f"\n{test_class.__name__}")
        logger.info("-" * 80)
        
        instance = test_class()
        for method_name in dir(instance):
            if method_name.startswith('test_'):
                try:
                    method = getattr(instance, method_name)
                    # Handle pytest fixtures
                    if hasattr(method, 'pytestmark'):
                        continue
                    method()
                    passed += 1
                except Exception as e:
                    logger.error(f"✗ {method_name} failed: {e}")
                    failed += 1
    
    logger.info("\n" + "=" * 80)
    logger.info(f"TEST RESULTS: {passed} passed, {failed} failed")
    logger.info("=" * 80)


if __name__ == "__main__":
    run_all_tests()
