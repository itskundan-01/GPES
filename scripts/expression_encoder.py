"""
Expression Encoder Module - Phase 2

Graph Autoencoder for encoding facial expression dynamics into latent space.
Separates expression patterns from identity characteristics.

Architecture:
  - Temporal Encoder (LSTM): Captures expression changes over time
  - Spatial Encoder (GCN): Processes facial structure graph
  - Bottleneck: Expression latent vector (512D)
  - Decoder: Reconstructs landmarks from expression latent

Author: GPES Project Team
Phase: 2 (Expression Encoder)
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
class ExpressionLatentData:
    """Container for expression encoding data."""
    latent_vector: torch.Tensor       # Shape: (batch, 512)
    temporal_context: torch.Tensor    # Shape: (batch, 512)
    spatial_features: torch.Tensor    # Shape: (batch, 256)
    reconstructed_landmarks: torch.Tensor  # Shape: (batch, T, 478, 3)
    reconstruction_loss: float
    sequence_length: int


class GraphConvLayer(nn.Module):
    """
    Graph Convolutional Network Layer
    
    Applies convolution on facial landmark graph.
    Uses pre-defined MediaPipe face mesh connectivity.
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 num_nodes: int = 478, dropout: float = 0.1):
        """
        Initialize GCN layer.
        
        Args:
            in_features: Input feature dimension per node
            out_features: Output feature dimension per node
            num_nodes: Number of nodes in graph (landmarks)
            dropout: Dropout rate
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_nodes = num_nodes
        
        # Weight matrix for each node
        self.weight = nn.Linear(in_features, out_features)
        
        # Adjacency matrix (will be set externally)
        self.adjacency = None
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        logger.debug(f"Initialized GCN layer: {in_features} -> {out_features} ({num_nodes} nodes)")
    
    def set_adjacency(self, adjacency: torch.Tensor):
        """
        Set the graph adjacency matrix.
        
        Args:
            adjacency: Shape (num_nodes, num_nodes), typically sparse
        """
        self.adjacency = adjacency
        # Normalize adjacency (degree normalization)
        degrees = adjacency.sum(dim=1, keepdim=True)
        degrees[degrees == 0] = 1
        self.normalized_adjacency = adjacency / (degrees + 1e-6)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Shape (batch, num_nodes, in_features)
            
        Returns:
            Output: Shape (batch, num_nodes, out_features)
        """
        batch_size = x.size(0)
        
        # Apply linear transformation
        x = self.weight(x)  # (batch, num_nodes, out_features)
        
        # Apply graph convolution (if adjacency available)
        if self.adjacency is not None:
            adj = self.normalized_adjacency.to(x.device)
            # Graph convolution: aggregate neighborhood information
            x = torch.bmm(adj.unsqueeze(0).expand(batch_size, -1, -1), x)
        
        x = F.relu(x)
        x = self.dropout(x)
        
        return x


class TemporalEncoder(nn.Module):
    """
    LSTM-based Temporal Encoder
    
    Encodes temporal sequence of landmarks into temporal context vector.
    Captures how expressions change over time.
    """
    
    def __init__(self, input_size: int = 1434, hidden_size: int = 512, 
                 num_layers: int = 2, dropout: float = 0.2):
        """
        Initialize temporal encoder.
        
        Args:
            input_size: Input feature size per timestep (478*3 = 1434)
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        logger.debug(f"Initialized TemporalEncoder: input={input_size}, hidden={hidden_size}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Shape (batch, T, 478, 3) - sequence of landmarks
            
        Returns:
            Temporal context: Shape (batch, hidden_size)
        """
        batch_size, T, num_landmarks, coords = x.shape
        
        # Flatten landmarks: (batch, T, 478*3)
        x = x.reshape(batch_size, T, -1)
        
        # LSTM forward
        _, (h_n, _) = self.lstm(x)
        
        # Take final hidden state from last layer
        temporal_context = h_n[-1]  # (batch, hidden_size)
        
        return temporal_context


class SpatialEncoder(nn.Module):
    """
    Graph Convolutional Network for Spatial Encoding
    
    Processes facial structure using graph convolutions.
    Aggregates spatial relationships between landmarks.
    """
    
    def __init__(self, temporal_dim: int = 512, hidden_dim: int = 256, 
                 output_dim: int = 256, num_nodes: int = 478, num_layers: int = 2):
        """
        Initialize spatial encoder.
        
        Args:
            temporal_dim: Temporal context dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output feature dimension
            num_nodes: Number of landmarks (478)
            num_layers: Number of GCN layers
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.num_layers = num_layers
        
        # Broadcast temporal context to all nodes
        self.temporal_to_nodes = nn.Linear(temporal_dim, hidden_dim)
        
        # GCN layers
        self.gcn_layers = nn.ModuleList([
            GraphConvLayer(hidden_dim, hidden_dim, num_nodes)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        logger.debug(f"Initialized SpatialEncoder: {num_layers} GCN layers")
    
    def forward(self, temporal_context: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            temporal_context: Shape (batch, temporal_dim)
            
        Returns:
            Spatial features: Shape (batch, output_dim)
        """
        batch_size = temporal_context.size(0)
        
        # Broadcast to all nodes
        x = self.temporal_to_nodes(temporal_context)  # (batch, hidden_dim)
        x = x.unsqueeze(1).expand(-1, self.num_nodes, -1)  # (batch, num_nodes, hidden_dim)
        
        # Apply GCN layers
        for gcn_layer in self.gcn_layers:
            x = gcn_layer(x)
        
        # Global average pooling
        spatial_features = x.mean(dim=1)  # (batch, hidden_dim)
        
        # Project to output dimension
        spatial_features = self.output_proj(spatial_features)
        
        return spatial_features


class TemporalDecoder(nn.Module):
    """
    LSTM-based Temporal Decoder
    
    Reconstructs landmark sequences from expression latent vector.
    Reverses the temporal encoding process.
    """
    
    def __init__(self, latent_size: int = 512, hidden_size: int = 512,
                 output_size: int = 1434, num_layers: int = 2, 
                 max_seq_len: int = 60):
        """
        Initialize temporal decoder.
        
        Args:
            latent_size: Expression latent vector size
            hidden_size: LSTM hidden size
            output_size: Output size per timestep (478*3)
            num_layers: Number of LSTM layers
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.max_seq_len = max_seq_len
        
        # Project latent to initial hidden state
        self.latent_to_hidden = nn.Linear(latent_size, hidden_size * num_layers)
        
        # LSTM decoder
        self.lstm = nn.LSTM(
            input_size=output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_size, output_size)
        
        logger.debug(f"Initialized TemporalDecoder: latent={latent_size}, hidden={hidden_size}")
    
    def forward(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            latent: Shape (batch, latent_size)
            seq_len: Sequence length to generate
            
        Returns:
            Reconstructed landmarks: Shape (batch, seq_len, 478, 3)
        """
        batch_size = latent.size(0)
        device = latent.device
        
        # Initialize hidden state from latent
        hidden = self.latent_to_hidden(latent)  # (batch, hidden_size*num_layers)
        hidden = hidden.view(batch_size, -1, self.hidden_size).transpose(0, 1)  # (num_layers, batch, hidden_size)
        
        # Initialize cell state
        cell = torch.zeros_like(hidden)
        
        # Start token (zero vector)
        current_input = torch.zeros(batch_size, self.output_size, device=device)
        
        # Generate sequence
        outputs = []
        for t in range(seq_len):
            # LSTM step
            current_input_expanded = current_input.unsqueeze(1)  # (batch, 1, output_size)
            output, (hidden, cell) = self.lstm(current_input_expanded, (hidden, cell))
            
            # Project to landmark space
            current_input = self.output_proj(output[:, 0, :])  # (batch, output_size)
            outputs.append(current_input)
        
        # Stack outputs
        reconstructed = torch.stack(outputs, dim=1)  # (batch, seq_len, output_size)
        
        # Reshape to landmark format (num_landmarks computed from output_size)
        num_landmarks = self.output_size // 3
        reconstructed = reconstructed.view(batch_size, seq_len, num_landmarks, 3)
        
        return reconstructed


class ExpressionAutoencoder(nn.Module):
    """
    Complete Expression Autoencoder
    
    Combines temporal encoder, spatial encoder, and decoder.
    Encodes expression dynamics and reconstructs landmarks.
    """
    
    def __init__(self, latent_dim: int = 512, temporal_hidden: int = 512,
                 spatial_hidden: int = 256, num_landmarks: int = 468,  # MediaPipe Face Mesh
                 num_gcn_layers: int = 2, max_seq_len: int = 60):
        """
        Initialize expression autoencoder.
        
        Args:
            latent_dim: Expression latent vector dimension
            temporal_hidden: Temporal encoder LSTM hidden size
            spatial_hidden: Spatial encoder hidden size
            num_landmarks: Number of facial landmarks
            num_gcn_layers: Number of GCN layers
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.num_landmarks = num_landmarks
        self.max_seq_len = max_seq_len
        
        # Temporal Encoder
        self.temporal_encoder = TemporalEncoder(
            input_size=num_landmarks * 3,
            hidden_size=temporal_hidden,
            num_layers=2,
            dropout=0.2
        )
        
        # Spatial Encoder
        self.spatial_encoder = SpatialEncoder(
            temporal_dim=temporal_hidden,
            hidden_dim=spatial_hidden,
            output_dim=spatial_hidden,
            num_nodes=num_landmarks,
            num_layers=num_gcn_layers
        )
        
        # Bottleneck: combine temporal and spatial features
        self.bottleneck = nn.Sequential(
            nn.Linear(temporal_hidden + spatial_hidden, latent_dim),
            nn.ReLU(),
            nn.LayerNorm(latent_dim)
        )
        
        # Temporal Decoder
        self.temporal_decoder = TemporalDecoder(
            latent_size=latent_dim,
            hidden_size=temporal_hidden,
            output_size=num_landmarks * 3,
            num_layers=2,
            max_seq_len=max_seq_len
        )
        
        logger.info(f"Initialized ExpressionAutoencoder (latent_dim={latent_dim})")
    
    def encode(self, landmarks: torch.Tensor) -> ExpressionLatentData:
        """
        Encode landmarks into expression latent vector.
        
        Args:
            landmarks: Shape (batch, T, 478, 3)
            
        Returns:
            ExpressionLatentData with latent vector and intermediate features
        """
        batch_size, T = landmarks.shape[:2]
        
        # Temporal encoding
        temporal_context = self.temporal_encoder(landmarks)
        
        # Spatial encoding
        spatial_features = self.spatial_encoder(temporal_context)
        
        # Combine and bottleneck
        combined = torch.cat([temporal_context, spatial_features], dim=1)
        latent_vector = self.bottleneck(combined)
        
        return ExpressionLatentData(
            latent_vector=latent_vector,
            temporal_context=temporal_context,
            spatial_features=spatial_features,
            reconstructed_landmarks=None,
            reconstruction_loss=0.0,
            sequence_length=T
        )
    
    def decode(self, latent_vector: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Decode expression latent vector into landmark sequence.
        
        Args:
            latent_vector: Shape (batch, latent_dim)
            seq_len: Sequence length to generate
            
        Returns:
            Reconstructed landmarks: Shape (batch, seq_len, 478, 3)
        """
        reconstructed = self.temporal_decoder(latent_vector, seq_len)
        return reconstructed
    
    def forward(self, landmarks: torch.Tensor) -> ExpressionLatentData:
        """
        Forward pass: encode and reconstruct.
        
        Args:
            landmarks: Shape (batch, T, 478, 3)
            
        Returns:
            ExpressionLatentData with reconstructed landmarks
        """
        # Encode
        expression_data = self.encode(landmarks)
        
        # Decode
        reconstructed = self.decode(
            expression_data.latent_vector,
            expression_data.sequence_length
        )
        
        # Calculate reconstruction loss
        reconstruction_loss = F.mse_loss(landmarks, reconstructed)
        
        expression_data.reconstructed_landmarks = reconstructed
        expression_data.reconstruction_loss = reconstruction_loss.item()
        
        return expression_data
    
    def interpolate(self, latent1: torch.Tensor, latent2: torch.Tensor,
                    num_steps: int = 10, seq_len: int = 30) -> List[torch.Tensor]:
        """
        Interpolate between two expression latent vectors.
        
        Args:
            latent1: First expression latent (batch, latent_dim)
            latent2: Second expression latent (batch, latent_dim)
            num_steps: Number of interpolation steps
            seq_len: Sequence length for each interpolation
            
        Returns:
            List of interpolated landmark sequences
        """
        interpolations = []
        
        for alpha in np.linspace(0, 1, num_steps):
            # Linear interpolation in latent space
            latent_interp = (1 - alpha) * latent1 + alpha * latent2
            
            # Decode
            landmarks_interp = self.decode(latent_interp, seq_len)
            interpolations.append(landmarks_interp)
        
        return interpolations


def create_expression_autoencoder(config: Dict = None) -> ExpressionAutoencoder:
    """
    Create expression autoencoder with specified configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        ExpressionAutoencoder model
    """
    if config is None:
        config = {}
    
    return ExpressionAutoencoder(
        latent_dim=config.get('latent_dim', 512),
        temporal_hidden=config.get('temporal_hidden', 512),
        spatial_hidden=config.get('spatial_hidden', 256),
        num_landmarks=config.get('num_landmarks', 468),  # MediaPipe default
        num_gcn_layers=config.get('num_gcn_layers', 2),
        max_seq_len=config.get('max_seq_len', 60)
    )


# Example usage
if __name__ == "__main__":
    logger.info("Expression Encoder Module Loaded")
    
    # Create model
    model = create_expression_autoencoder()
    logger.info("Model created successfully")
    
    # Test with dummy data
    dummy_landmarks = torch.randn(2, 30, 478, 3)  # batch_size=2, T=30
    logger.info(f"Testing with input shape: {dummy_landmarks.shape}")
    
    # Forward pass
    output = model(dummy_landmarks)
    logger.info(f"Latent vector shape: {output.latent_vector.shape}")
    logger.info(f"Reconstructed shape: {output.reconstructed_landmarks.shape}")
    logger.info(f"Reconstruction loss: {output.reconstruction_loss:.6f}")
