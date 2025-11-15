"""
Landmark Visualizer Module

Visualizes 3D facial landmarks with various plot types and animations.

Author: GPES Project Team
Version: 1.0
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from typing import Optional, Union, List, Tuple
import logging
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LandmarkVisualizer:
    """
    Visualizes facial landmarks in 3D and 2D projections.
    """
    
    # MediaPipe Face Mesh connectivity (simplified)
    FACE_MESH_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),
        (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15),
        (15, 16), (16, 17), (17, 18), (18, 19), (19, 20), (20, 21),
        # Add more connections for full mesh
        (61, 146), (146, 91), (91, 181), (181, 84), (84, 17),
        # Eyes, eyebrows, etc.
    ]
    
    def __init__(self, figure_size: Tuple[int, int] = (12, 8), dpi: int = 100):
        """
        Initialize the visualizer.
        
        Args:
            figure_size: Size of the figure (width, height) in inches
            dpi: Dots per inch for output
        """
        self.figure_size = figure_size
        self.dpi = dpi
        logger.info(f"Initialized LandmarkVisualizer (size: {figure_size}, dpi: {dpi})")
    
    def plot_3d_landmarks(self, landmarks: np.ndarray, confidence: Optional[np.ndarray] = None,
                         title: str = "3D Facial Landmarks", save_path: Optional[Union[str, Path]] = None,
                         show_connections: bool = True) -> None:
        """
        Plot 3D landmarks with connectivity mesh.
        
        Args:
            landmarks: Shape (478, 3) - x, y, z coordinates
            confidence: Optional shape (478,) - confidence scores for coloring
            title: Plot title
            save_path: Path to save the figure
            show_connections: Whether to draw connections between landmarks
        """
        fig = plt.figure(figsize=self.figure_size, dpi=self.dpi)
        ax = fig.add_subplot(111, projection='3d')
        
        # Color points by confidence or z-coordinate
        if confidence is not None:
            colors = confidence
            cmap = 'viridis'
        else:
            colors = landmarks[:, 2]  # Use z-coordinate
            cmap = 'RdYlBu_r'
        
        # Plot landmarks
        scatter = ax.scatter(landmarks[:, 0], landmarks[:, 1], landmarks[:, 2],
                           c=colors, cmap=cmap, s=10, alpha=0.6)
        
        # Draw connections
        if show_connections:
            for connection in self.FACE_MESH_CONNECTIONS:
                start, end = connection
                if start < len(landmarks) and end < len(landmarks):
                    ax.plot(landmarks[[start, end], 0],
                           landmarks[[start, end], 1],
                           landmarks[[start, end], 2],
                           'gray', alpha=0.1, linewidth=0.5)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        
        plt.colorbar(scatter, ax=ax, label='Confidence' if confidence is not None else 'Z-coordinate')
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Saved 3D plot to {save_path}")
        
        plt.close()
    
    def plot_2d_projection(self, landmarks: np.ndarray, projection: str = 'xy',
                          title: str = "2D Landmark Projection", 
                          save_path: Optional[Union[str, Path]] = None) -> None:
        """
        Plot 2D projection of landmarks.
        
        Args:
            landmarks: Shape (478, 3)
            projection: 'xy', 'xz', or 'yz'
            title: Plot title
            save_path: Path to save the figure
        """
        fig, ax = plt.subplots(figsize=(10, 8), dpi=self.dpi)
        
        # Select axes
        if projection == 'xy':
            x, y = landmarks[:, 0], landmarks[:, 1]
            xlabel, ylabel = 'X', 'Y'
        elif projection == 'xz':
            x, y = landmarks[:, 0], landmarks[:, 2]
            xlabel, ylabel = 'X', 'Z'
        elif projection == 'yz':
            x, y = landmarks[:, 1], landmarks[:, 2]
            xlabel, ylabel = 'Y', 'Z'
        else:
            raise ValueError(f"Unknown projection: {projection}")
        
        # Plot
        ax.scatter(x, y, s=20, alpha=0.6, c='blue')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Saved 2D projection to {save_path}")
        
        plt.close()
    
    def plot_comparison(self, original: np.ndarray, normalized: np.ndarray,
                       title: str = "Original vs Normalized",
                       save_path: Optional[Union[str, Path]] = None) -> None:
        """
        Side-by-side comparison of original and normalized landmarks.
        
        Args:
            original: Original landmarks (478, 3)
            normalized: Normalized landmarks (478, 3)
            title: Plot title
            save_path: Path to save the figure
        """
        fig = plt.figure(figsize=(16, 6), dpi=self.dpi)
        
        # Original (3D)
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(original[:, 0], original[:, 1], original[:, 2], s=10, alpha=0.6, c='red')
        ax1.set_title('Original Landmarks')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # Normalized (3D)
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.scatter(normalized[:, 0], normalized[:, 1], normalized[:, 2], s=10, alpha=0.6, c='blue')
        ax2.set_title('Normalized Landmarks')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        plt.suptitle(title)
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Saved comparison plot to {save_path}")
        
        plt.close()
    
    def plot_movement_statistics(self, landmarks_sequence: List[np.ndarray],
                                title: str = "Landmark Movement Statistics",
                                save_path: Optional[Union[str, Path]] = None) -> dict:
        """
        Plot movement statistics across a sequence of frames.
        
        Args:
            landmarks_sequence: List of landmark arrays
            title: Plot title
            save_path: Path to save the figure
            
        Returns:
            Dictionary with statistics
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        
        # Calculate statistics
        landmarks_array = np.array(landmarks_sequence)  # Shape: (frames, 478, 3)
        
        # Frame-to-frame movement
        diffs = np.linalg.norm(np.diff(landmarks_array, axis=0), axis=2)  # Shape: (frames-1, 478)
        mean_movement = np.mean(diffs, axis=1)
        
        # Per-landmark stability
        landmark_std = np.std(landmarks_array, axis=0)  # Shape: (478, 3)
        landmark_stability = np.mean(landmark_std, axis=1)
        
        # Plot 1: Mean movement per frame
        axes[0, 0].plot(mean_movement)
        axes[0, 0].set_title('Mean Landmark Movement per Frame')
        axes[0, 0].set_xlabel('Frame')
        axes[0, 0].set_ylabel('Mean Movement')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Landmark stability distribution
        axes[0, 1].hist(landmark_stability, bins=50)
        axes[0, 1].set_title('Landmark Stability Distribution')
        axes[0, 1].set_xlabel('Stability')
        axes[0, 1].set_ylabel('Count')
        
        # Plot 3: Movement over time (per axis)
        mean_x = np.mean(np.diff(landmarks_array[:, :, 0], axis=0), axis=1)
        mean_y = np.mean(np.diff(landmarks_array[:, :, 1], axis=0), axis=1)
        mean_z = np.mean(np.diff(landmarks_array[:, :, 2], axis=0), axis=1)
        
        axes[1, 0].plot(mean_x, label='X', alpha=0.7)
        axes[1, 0].plot(mean_y, label='Y', alpha=0.7)
        axes[1, 0].plot(mean_z, label='Z', alpha=0.7)
        axes[1, 0].set_title('Movement by Axis')
        axes[1, 0].set_xlabel('Frame')
        axes[1, 0].set_ylabel('Mean Movement')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Cumulative movement
        cumulative = np.cumsum(mean_movement)
        axes[1, 1].plot(cumulative)
        axes[1, 1].set_title('Cumulative Landmark Movement')
        axes[1, 1].set_xlabel('Frame')
        axes[1, 1].set_ylabel('Cumulative Movement')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Saved statistics plot to {save_path}")
        
        plt.close()
        
        stats = {
            'mean_movement': float(np.mean(mean_movement)),
            'max_movement': float(np.max(mean_movement)),
            'landmark_stability_mean': float(np.mean(landmark_stability)),
            'landmark_stability_std': float(np.std(landmark_stability)),
        }
        
        return stats
    
    @staticmethod
    def create_animation(landmarks_sequence: List[np.ndarray], output_path: Union[str, Path],
                        fps: int = 30) -> None:
        """
        Create animation video from landmark sequence.
        
        Args:
            landmarks_sequence: List of landmark arrays
            output_path: Path to save the video
            fps: Frames per second
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create temporary images
        temp_dir = output_path.parent / ".temp_frames"
        temp_dir.mkdir(exist_ok=True)
        
        visualizer = LandmarkVisualizer()
        
        for idx, landmarks in enumerate(landmarks_sequence):
            temp_file = temp_dir / f"frame_{idx:06d}.png"
            visualizer.plot_3d_landmarks(landmarks, save_path=temp_file, show_connections=True)
        
        # Combine images into video
        try:
            import imageio
            images = sorted(temp_dir.glob("frame_*.png"))
            imageio.mimsave(output_path, [imageio.imread(str(img)) for img in images], fps=fps)
            logger.info(f"Saved animation to {output_path}")
        except ImportError:
            logger.warning("imageio not available, skipping animation creation")
        
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


# Example usage
if __name__ == "__main__":
    # Create sample landmarks
    sample_landmarks = np.random.randn(478, 3)
    sample_confidence = np.random.uniform(0.7, 1.0, 478)
    
    visualizer = LandmarkVisualizer()
    
    # Plot 3D landmarks
    visualizer.plot_3d_landmarks(sample_landmarks, confidence=sample_confidence,
                               save_path="/tmp/landmarks_3d.png")
    
    # Plot 2D projection
    visualizer.plot_2d_projection(sample_landmarks, projection='xy',
                                 save_path="/tmp/landmarks_xy.png")
    
    logger.info("Landmark Visualizer ready for use")
