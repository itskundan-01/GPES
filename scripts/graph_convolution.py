"""
Graph Convolution Network Module - Phase 2

Implements Graph Convolutional Networks for spatial processing of facial landmarks.
Uses MediaPipe face mesh connectivity structure.

Features:
  - Pre-defined face mesh adjacency matrix
  - Graph normalization (degree normalization)
  - Multi-layer GCN support
  - Attention-based graph convolution
  - Spectral filtering

Author: GPES Project Team
Phase: 2 (Spatial Processing)
Status: 🚀 In Development
Version: 1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GCNConfig:
    """Configuration for Graph Convolutional Network."""
    num_nodes: int = 478           # MediaPipe face mesh landmarks
    in_channels: int = 3            # XYZ coordinates
    hidden_channels: int = 64       # Hidden layer dimension
    out_channels: int = 64          # Output dimension
    num_layers: int = 3             # Number of GCN layers
    dropout: float = 0.2            # Dropout rate
    use_attention: bool = True      # Use graph attention
    attention_heads: int = 4        # Number of attention heads


class FaceGraphBuilder:
    """
    Builds face mesh graph structure using MediaPipe connectivity.
    
    MediaPipe Face Mesh defines landmarks with specific connectivity
    representing face structure, contours, and features.
    """
    
    # MediaPipe face mesh connectivity (simplified for key regions)
    # Format: (source_landmark, target_landmark)
    FACE_CONNECTIONS = [
        # Face outline (silhouette)
        (10, 338), (338, 297), (297, 332), (332, 284), (284, 251),
        (251, 389), (389, 356), (356, 454), (454, 323), (323, 361),
        (361, 288), (288, 397), (397, 365), (365, 379), (379, 378),
        (378, 400), (400, 377), (377, 152), (152, 148), (148, 176),
        (176, 149), (149, 150), (150, 136), (136, 172), (172, 58),
        (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
        
        # Left eyebrow
        (46, 53), (53, 52), (52, 65), (65, 55), (55, 193),
        
        # Right eyebrow
        (276, 283), (283, 282), (282, 295), (295, 285), (285, 413),
        
        # Left eye
        (33, 7), (7, 163), (163, 144), (144, 145), (145, 153),
        (153, 154), (154, 155), (155, 133), (133, 33),
        
        # Right eye
        (263, 249), (249, 390), (390, 373), (373, 374), (374, 380),
        (380, 381), (381, 382), (382, 362), (362, 263),
        
        # Nose
        (168, 6), (6, 195), (195, 4), (4, 5), (5, 3),
        (3, 195), (195, 197), (197, 198),
        
        # Mouth outer
        (61, 185), (185, 40), (40, 39), (39, 37), (37, 0),
        (0, 267), (267, 269), (269, 270), (270, 409),
        (409, 291), (291, 375), (375, 321), (321, 405),
        (405, 314), (314, 17), (17, 84), (84, 181),
        (181, 91), (91, 146), (146, 61),
    ]
    
    @staticmethod
    def build_adjacency_matrix(num_nodes: int = 478,
                              normalize: bool = True) -> torch.Tensor:
        """
        Build face mesh adjacency matrix.
        
        Args:
            num_nodes: Number of landmarks (478 for MediaPipe)
            normalize: Whether to apply degree normalization
            
        Returns:
            Adjacency matrix: Shape (num_nodes, num_nodes)
        """
        # Initialize adjacency matrix
        adj = torch.zeros(num_nodes, num_nodes)
        
        # Add edges
        for src, tgt in FaceGraphBuilder.FACE_CONNECTIONS:
            if src < num_nodes and tgt < num_nodes:
                adj[src, tgt] = 1.0
                adj[tgt, src] = 1.0
        
        # Add self-loops
        adj = adj + torch.eye(num_nodes)
        
        if normalize:
            # Degree normalization: D^(-1/2) A D^(-1/2)
            degrees = adj.sum(dim=1)
            degrees[degrees == 0] = 1
            
            # D^(-1/2)
            deg_inv_sqrt = torch.diag(degrees.pow(-0.5))
            
            # D^(-1/2) A D^(-1/2)
            adj = deg_inv_sqrt @ adj @ deg_inv_sqrt
        
        logger.info(f"Built adjacency matrix: {adj.shape}, density: {adj.sum()/(num_nodes**2):.4f}")
        return adj
    
    @staticmethod
    def get_region_masks(num_nodes: int = 478) -> dict:
        """
        Get masks for different facial regions.
        
        Args:
            num_nodes: Number of landmarks
            
        Returns:
            Dictionary with region names and corresponding masks
        """
        regions = {
            'left_eye': list(range(33, 42)),
            'right_eye': list(range(263, 272)),
            'nose': list(range(1, 32)),
            'mouth': list(range(61, 76)) + list(range(81, 95)),
            'face_outline': [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162],
        }
        
        # Convert to masks
        masks = {}
        for region_name, indices in regions.items():
            mask = torch.zeros(num_nodes, dtype=torch.bool)
            for idx in indices:
                if idx < num_nodes:
                    mask[idx] = True
            masks[region_name] = mask
        
        return masks


class GraphConvolutionLayer(nn.Module):
    """
    Single Graph Convolutional Layer
    
    Performs convolution on graph-structured data using adjacency matrix.
    """
    
    def __init__(self, in_channels: int, out_channels: int,
                 use_bias: bool = True, dropout: float = 0.0):
        """
        Initialize GCN layer.
        
        Args:
            in_channels: Number of input features per node
            out_channels: Number of output features per node
            use_bias: Whether to use bias
            dropout: Dropout rate
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Weight matrix
        self.weight = nn.Parameter(
            torch.Tensor(in_channels, out_channels)
        )
        
        if use_bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()
        
        logger.debug(f"Initialized GCN layer: {in_channels} -> {out_channels}")
    
    def reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features, shape (batch, num_nodes, in_channels)
            adj: Adjacency matrix, shape (num_nodes, num_nodes)
            
        Returns:
            Output features: Shape (batch, num_nodes, out_channels)
        """
        # Move to same device
        adj = adj.to(x.device)
        
        # Dropout
        x = self.dropout(x)
        
        # Linear transformation
        x = torch.matmul(x, self.weight)  # (batch, num_nodes, out_channels)
        
        # Graph convolution (neighborhood aggregation)
        x = torch.matmul(adj.unsqueeze(0), x)  # (batch, num_nodes, out_channels)
        
        # Add bias
        if self.bias is not None:
            x = x + self.bias
        
        return x


class MultiHeadGraphAttention(nn.Module):
    """
    Multi-head Graph Attention for weighted neighborhood aggregation.
    
    Learns importance weights for each edge in the graph dynamically.
    """
    
    def __init__(self, in_channels: int, out_channels: int,
                 num_heads: int = 4, dropout: float = 0.0):
        """
        Initialize multi-head attention.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"
        self.head_dim = out_channels // num_heads
        
        # Linear projections for query, key, value
        self.linear_q = nn.Linear(in_channels, out_channels)
        self.linear_k = nn.Linear(in_channels, out_channels)
        self.linear_v = nn.Linear(in_channels, out_channels)
        
        self.dropout = nn.Dropout(dropout)
        self.output_linear = nn.Linear(out_channels, out_channels)
        
        logger.debug(f"Initialized MultiHeadGraphAttention: {num_heads} heads")
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features, shape (batch, num_nodes, in_channels)
            adj: Adjacency matrix, shape (num_nodes, num_nodes)
            
        Returns:
            Attention-weighted aggregation: Shape (batch, num_nodes, out_channels)
        """
        batch_size, num_nodes = x.shape[:2]
        adj = adj.to(x.device)
        
        # Project to query, key, value
        q = self.linear_q(x)  # (batch, num_nodes, out_channels)
        k = self.linear_k(x)
        v = self.linear_v(x)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        
        # Mask attention based on adjacency
        adj_mask = adj.unsqueeze(0).unsqueeze(1)  # (1, 1, num_nodes, num_nodes)
        scores = scores + (1 - adj_mask) * (-1e9)
        
        # Softmax
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        out = torch.matmul(attention, v)  # (batch, num_heads, num_nodes, head_dim)
        
        # Concatenate heads
        out = out.transpose(1, 2).contiguous()  # (batch, num_nodes, num_heads, head_dim)
        out = out.view(batch_size, num_nodes, -1)  # (batch, num_nodes, out_channels)
        
        # Output projection
        out = self.output_linear(out)
        
        return out


class GraphConvolutionalNetwork(nn.Module):
    """
    Multi-layer Graph Convolutional Network
    
    Stacks multiple GCN layers with optional attention.
    Processes facial landmarks through graph structure.
    """
    
    def __init__(self, config: GCNConfig):
        """
        Initialize GCN.
        
        Args:
            config: GCNConfig object with network parameters
        """
        super().__init__()
        self.config = config
        
        # Build adjacency matrix
        self.register_buffer(
            'adjacency',
            FaceGraphBuilder.build_adjacency_matrix(config.num_nodes, normalize=True)
        )
        
        # Input projection layer
        self.input_proj = nn.Linear(config.in_channels, config.hidden_channels)
        
        # GCN layers
        self.gcn_layers = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        
        for i in range(config.num_layers):
            in_ch = config.hidden_channels if i > 0 else config.hidden_channels
            out_ch = config.hidden_channels if i < config.num_layers - 1 else config.out_channels
            
            self.gcn_layers.append(
                GraphConvolutionLayer(in_ch, out_ch, dropout=config.dropout)
            )
            
            if config.use_attention:
                self.attention_layers.append(
                    MultiHeadGraphAttention(in_ch, out_ch, config.attention_heads, config.dropout)
                )
        
        # Output projection
        self.output_proj = nn.Linear(config.out_channels, config.out_channels)
        self.layer_norm = nn.LayerNorm(config.out_channels)
        
        logger.info(f"Initialized GraphConvolutionalNetwork: {config.num_layers} layers")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input node features, shape (batch, num_nodes, in_channels)
            
        Returns:
            Output features: Shape (batch, num_nodes, out_channels)
        """
        # Input projection
        x = self.input_proj(x)
        x = F.relu(x)
        
        # GCN layers
        for i, (gcn_layer, adj) in enumerate(
            zip(self.gcn_layers, [self.adjacency] * len(self.gcn_layers))
        ):
            # Graph convolution
            gcn_out = gcn_layer(x, adj)
            
            # Attention (optional)
            if self.config.use_attention and i < len(self.attention_layers):
                att_out = self.attention_layers[i](x, adj)
                gcn_out = gcn_out + att_out  # Residual connection with attention
            
            # Activation and residual connection
            gcn_out = F.relu(gcn_out)
            if gcn_out.shape == x.shape:
                x = x + gcn_out  # Residual connection
            else:
                x = gcn_out
        
        # Output projection and normalization
        x = self.output_proj(x)
        x = self.layer_norm(x)
        
        return x
    
    def get_region_features(self, x: torch.Tensor, region_name: str) -> torch.Tensor:
        """
        Extract features for a specific facial region.
        
        Args:
            x: Input features, shape (batch, num_nodes, in_channels)
            region_name: Name of facial region
            
        Returns:
            Region features: Shape (batch, num_region_nodes, in_channels)
        """
        masks = FaceGraphBuilder.get_region_masks(self.config.num_nodes)
        if region_name not in masks:
            raise ValueError(f"Unknown region: {region_name}")
        
        mask = masks[region_name].to(x.device)
        region_features = x[:, mask, :]
        
        return region_features


class SpatialGraphAutoencoder(nn.Module):
    """
    Graph Autoencoder for spatial compression
    
    Encodes graph into latent space and reconstructs.
    """
    
    def __init__(self, config: GCNConfig, latent_dim: int = 256):
        """
        Initialize spatial autoencoder.
        
        Args:
            config: GCN configuration
            latent_dim: Latent dimension
        """
        super().__init__()
        self.config = config
        self.latent_dim = latent_dim
        
        # Encoder (GCN)
        encoder_config = GCNConfig(
            num_nodes=config.num_nodes,
            in_channels=config.in_channels,
            hidden_channels=config.hidden_channels,
            out_channels=latent_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_attention=config.use_attention,
            attention_heads=config.attention_heads
        )
        self.encoder = GraphConvolutionalNetwork(encoder_config)
        
        # Decoder (reverse)
        decoder_config = GCNConfig(
            num_nodes=config.num_nodes,
            in_channels=latent_dim,
            hidden_channels=config.hidden_channels,
            out_channels=config.in_channels,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_attention=config.use_attention,
            attention_heads=config.attention_heads
        )
        self.decoder = GraphConvolutionalNetwork(decoder_config)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode to latent space."""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode from latent space."""
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: encode and decode.
        
        Args:
            x: Input features
            
        Returns:
            Tuple of (latent, reconstructed)
        """
        z = self.encode(x)
        x_recon = self.decode(z)
        return z, x_recon


# Example usage
if __name__ == "__main__":
    logger.info("Graph Convolution Network Module Loaded")
    
    # Create configuration
    config = GCNConfig(
        num_nodes=478,
        in_channels=3,
        hidden_channels=64,
        out_channels=64,
        num_layers=3,
        dropout=0.2,
        use_attention=True,
        attention_heads=4
    )
    
    # Create model
    gcn = GraphConvolutionalNetwork(config)
    logger.info("GCN model created successfully")
    
    # Test with dummy data
    dummy_input = torch.randn(4, 478, 3)  # batch_size=4, num_nodes=478, in_channels=3
    logger.info(f"Testing with input shape: {dummy_input.shape}")
    
    # Forward pass
    output = gcn(dummy_input)
    logger.info(f"Output shape: {output.shape}")
    
    # Test region features
    eye_features = gcn.get_region_features(output, 'left_eye')
    logger.info(f"Left eye features shape: {eye_features.shape}")
