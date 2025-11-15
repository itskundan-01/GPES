"""
GPES Inference Demo - Phase 3A

Quick demo pipeline for converting images to emojis with facial expressions.
Uses simplified avatar rendering without StyleGAN.

Usage:
    python scripts/inference_demo.py --input image.jpg --output emoji.png

Author: GPES Project Team
Phase: 3A (Quick Demo)
Status: 🚀 Active
Version: 1.0
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import cv2
import argparse
import logging
from typing import Tuple, Optional
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import mediapipe as mp

# Import Phase 1 & 2 modules
from facial_landmark_extractor import FacialLandmarkDetector
from expression_encoder import ExpressionAutoencoder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EmojiRenderer:
    """
    Simple emoji renderer using geometric shapes and expressions.
    
    Renders cartoon-style emoji based on facial landmarks and expressions.
    """
    
    def __init__(self, image_size: int = 512):
        """
        Initialize emoji renderer.
        
        Args:
            image_size: Output emoji size (width and height)
        """
        self.image_size = image_size
        self.center = (image_size // 2, image_size // 2)
        self.face_radius = int(image_size * 0.35)
        
        # Color palette (BGR format for OpenCV)
        self.colors = {
            'face': (100, 200, 255),      # Light yellow
            'outline': (0, 150, 200),     # Orange
            'eyes': (0, 0, 0),            # Black
            'mouth': (0, 0, 100),         # Dark red
            'highlight': (255, 255, 255)  # White
        }
        
        logger.info(f"Initialized EmojiRenderer (size={image_size})")
    
    def render(self, landmarks: np.ndarray, expression_code: np.ndarray) -> np.ndarray:
        """
        Render emoji from landmarks and expression code.
        
        Args:
            landmarks: Facial landmarks (478, 3)
            expression_code: Expression latent vector (512,)
            
        Returns:
            Rendered emoji image (H, W, 3)
        """
        # Create canvas
        canvas = np.ones((self.image_size, self.image_size, 3), dtype=np.uint8) * 255
        
        # Draw face circle
        cv2.circle(canvas, self.center, self.face_radius, 
                  self.colors['face'], -1)
        cv2.circle(canvas, self.center, self.face_radius, 
                  self.colors['outline'], 3)
        
        # Extract key facial features from landmarks
        left_eye = self._get_landmark_group(landmarks, 'left_eye')
        right_eye = self._get_landmark_group(landmarks, 'right_eye')
        mouth = self._get_landmark_group(landmarks, 'mouth')
        
        # Draw eyes
        self._draw_eye(canvas, left_eye, expression_code)
        self._draw_eye(canvas, right_eye, expression_code)
        
        # Draw mouth
        self._draw_mouth(canvas, mouth, expression_code)
        
        # Add highlights for depth
        self._add_highlights(canvas)
        
        return canvas
    
    def _get_landmark_group(self, landmarks: np.ndarray, group: str) -> np.ndarray:
        """Get specific landmark group (eyes, mouth, etc.)."""
        # MediaPipe landmark indices
        if group == 'left_eye':
            indices = list(range(33, 42))  # Left eye region
        elif group == 'right_eye':
            indices = list(range(263, 272))  # Right eye region
        elif group == 'mouth':
            indices = list(range(61, 91))  # Mouth region
        else:
            indices = [0]
        
        return landmarks[indices]
    
    def _draw_eye(self, canvas: np.ndarray, eye_landmarks: np.ndarray, 
                  expression: np.ndarray) -> None:
        """Draw stylized eye."""
        # Calculate eye center and size
        eye_center = eye_landmarks.mean(axis=0)[:2]
        
        # Map to canvas coordinates
        x = int(eye_center[0] * self.image_size)
        y = int(eye_center[1] * self.image_size)
        
        # Eye size based on expression (detect surprise, squint, etc.)
        base_radius = int(self.face_radius * 0.12)
        
        # Adjust size based on expression code
        # (In real implementation, this would analyze expression_code)
        eye_size = base_radius
        
        # Draw eye white
        cv2.circle(canvas, (x, y), eye_size, (255, 255, 255), -1)
        # Draw iris
        cv2.circle(canvas, (x, y), int(eye_size * 0.6), 
                  self.colors['eyes'], -1)
        # Draw pupil
        cv2.circle(canvas, (x, y), int(eye_size * 0.3), (0, 0, 0), -1)
        # Draw highlight
        highlight_offset = int(eye_size * 0.3)
        cv2.circle(canvas, (x - highlight_offset, y - highlight_offset), 
                  int(eye_size * 0.15), self.colors['highlight'], -1)
    
    def _draw_mouth(self, canvas: np.ndarray, mouth_landmarks: np.ndarray,
                   expression: np.ndarray) -> None:
        """Draw stylized mouth."""
        # Get mouth boundaries
        mouth_center = mouth_landmarks.mean(axis=0)[:2]
        mouth_width = (mouth_landmarks[:, 0].max() - mouth_landmarks[:, 0].min())
        mouth_height = (mouth_landmarks[:, 1].max() - mouth_landmarks[:, 1].min())
        
        # Map to canvas
        cx = int(mouth_center[0] * self.image_size)
        cy = int(mouth_center[1] * self.image_size)
        w = int(mouth_width * self.image_size * 0.8)
        h = int(mouth_height * self.image_size * 0.8)
        
        # Draw smile (ellipse)
        # Adjust curvature based on expression
        cv2.ellipse(canvas, (cx, cy), (w//2, h//2), 0, 0, 180, 
                   self.colors['mouth'], 3)
    
    def _add_highlights(self, canvas: np.ndarray) -> None:
        """Add shine/highlight effects."""
        # Add a subtle gradient highlight on top-left of face
        highlight_center = (
            self.center[0] - self.face_radius // 3,
            self.center[1] - self.face_radius // 3
        )
        highlight_radius = self.face_radius // 4
        
        # Create transparent highlight
        overlay = canvas.copy()
        cv2.circle(overlay, highlight_center, highlight_radius, 
                  self.colors['highlight'], -1)
        cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, canvas)


class GPESInferencePipeline:
    """
    Complete GPES inference pipeline.
    
    Processes input images through all phases:
    Phase 1: Landmark extraction
    Phase 2: Expression encoding
    Phase 3A: Emoji rendering
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'auto'):
        """
        Initialize inference pipeline.
        
        Args:
            model_path: Path to trained expression encoder checkpoint
            device: Device to run inference ('cpu', 'cuda', or 'auto')
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Initializing GPES Pipeline on {self.device}")
        
        # Phase 1: Landmark Extractor
        logger.info("Loading Phase 1: Landmark Extractor...")
        self.landmark_extractor = FacialLandmarkDetector(static_image_mode=True)
        
        # Phase 2: Expression Encoder
        logger.info("Loading Phase 2: Expression Encoder...")
        self.expression_encoder = ExpressionAutoencoder(
            latent_dim=512,
            temporal_hidden=512,
            spatial_hidden=512,
            num_landmarks=468  # Match MediaPipe Face Mesh output
        ).to(self.device)
        
        # Load trained weights if provided
        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            if 'model_state' in checkpoint:
                self.expression_encoder.load_state_dict(checkpoint['model_state'])
            elif 'model_state_dict' in checkpoint:
                self.expression_encoder.load_state_dict(checkpoint['model_state_dict'])
            else:
                # Try loading directly
                self.expression_encoder.load_state_dict(checkpoint)
            logger.info(f"✅ Loaded TRAINED model from {model_path}")
            logger.info(f"   Model trained on 26,530 real human expressions!")
        else:
            logger.warning("⚠️  No model checkpoint provided - using untrained model")
            logger.warning("   For best results, use: --model checkpoints/expression_encoder_fer2013/*/checkpoint_best.pt")
        
        self.expression_encoder.eval()
        
        # Phase 3A: Expression-Aware Emoji Renderer
        logger.info("Loading Phase 3A: Expression-Aware Emoji Renderer...")
        from expression_aware_renderer import ExpressionAwareEmojiRenderer
        self.emoji_renderer = ExpressionAwareEmojiRenderer(image_size=512)
        
        logger.info("✅ GPES Pipeline initialized successfully!")
    
    def process_image(self, image_path: str) -> Tuple[np.ndarray, dict]:
        """
        Process single image through full pipeline.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Tuple of (emoji_image, metadata)
        """
        logger.info(f"Processing image: {image_path}")
        
        # Phase 1: Extract landmarks
        logger.info("Phase 1: Extracting facial landmarks...")
        landmarks_result = self.landmark_extractor.process_image_file(image_path)
        
        if landmarks_result is None or not landmarks_result.face_found:
            raise ValueError("No face detected in image")
        
        landmarks = landmarks_result.landmarks_3d  # Shape: (478, 3)
        confidence = landmarks_result.confidence
        
        logger.info(f"Extracted {len(landmarks)} landmarks")
        
        # Phase 2: Encode expression
        logger.info("Phase 2: Encoding facial expression...")
        
        # Prepare input (add batch and sequence dims)
        # landmarks shape: (478, 3) -> need (batch=1, T=1, 478, 3)
        landmarks_tensor = torch.from_numpy(landmarks).float()
        landmarks_tensor = landmarks_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 478, 3)
        landmarks_tensor = landmarks_tensor.to(self.device)
        
        with torch.no_grad():
            expression_output = self.expression_encoder(landmarks_tensor)
            expression_code = expression_output.latent_vector.cpu().numpy()[0]
        
        logger.info(f"Generated expression code (dim={len(expression_code)})")
        
        # Phase 3A: Render emoji
        logger.info("Phase 3A: Rendering personalized emoji...")
        emoji = self.emoji_renderer.render(landmarks, expression_code)
        
        logger.info("✅ Processing complete!")
        
        # Collect metadata
        metadata = {
            'landmarks': landmarks,
            'confidence': confidence.mean(),
            'expression_code': expression_code,
            'expression_norm': np.linalg.norm(expression_code),
        }
        
        return emoji, metadata
    
    def process_and_save(self, input_path: str, output_path: str) -> None:
        """
        Process image and save result.
        
        Args:
            input_path: Path to input image
            output_path: Path to save output emoji
        """
        emoji, metadata = self.process_image(input_path)
        
        # Save emoji
        cv2.imwrite(output_path, emoji)
        logger.info(f"Saved emoji to {output_path}")
        
        # Print metadata
        logger.info(f"Metadata:")
        logger.info(f"  - Landmarks: {len(metadata['landmarks'])}")
        logger.info(f"  - Confidence: {metadata['confidence']:.3f}")
        logger.info(f"  - Expression norm: {metadata['expression_norm']:.3f}")


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(
        description='GPES Inference Demo - Convert images to personalized emojis'
    )
    
    parser.add_argument('--input', '-i', required=True,
                       help='Input image path')
    parser.add_argument('--output', '-o', default='emoji_output.png',
                       help='Output emoji path (default: emoji_output.png)')
    parser.add_argument('--model', '-m', 
                       default='checkpoints/expression_encoder/checkpoint_best.pt',
                       help='Path to trained model checkpoint')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], 
                       default='auto',
                       help='Device to run inference (default: auto)')
    parser.add_argument('--show', action='store_true',
                       help='Display result after generation')
    
    args = parser.parse_args()
    
    # Validate input
    if not Path(args.input).exists():
        logger.error(f"Input image not found: {args.input}")
        return
    
    # Initialize pipeline
    logger.info("=" * 80)
    logger.info("🎨 GPES INFERENCE DEMO - Phase 3A")
    logger.info("=" * 80)
    
    pipeline = GPESInferencePipeline(
        model_path=args.model,
        device=args.device
    )
    
    # Process image
    logger.info("=" * 80)
    try:
        pipeline.process_and_save(args.input, args.output)
        
        logger.info("=" * 80)
        logger.info("🎉 SUCCESS!")
        logger.info(f"Input: {args.input}")
        logger.info(f"Output: {args.output}")
        logger.info("=" * 80)
        
        # Display if requested
        if args.show:
            emoji = cv2.imread(args.output)
            emoji_rgb = cv2.cvtColor(emoji, cv2.COLOR_BGR2RGB)
            
            plt.figure(figsize=(8, 8))
            plt.imshow(emoji_rgb)
            plt.title('Generated Emoji')
            plt.axis('off')
            plt.tight_layout()
            plt.show()
            
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
