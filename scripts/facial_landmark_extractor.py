"""
Facial Landmark Extractor Module

Extracts 3D facial landmarks from images and videos using MediaPipe Face Mesh.
Provides batch processing capabilities and confidence scoring for each landmark.

Author: GPES Project Team
Version: 1.0
"""

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union
import logging
from datetime import datetime
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LandmarkData:
    """Container for facial landmark information."""
    landmarks_3d: np.ndarray  # Shape: (478, 3) - x, y, z coordinates
    confidence: np.ndarray    # Shape: (478,) - confidence scores
    image_width: int
    image_height: int
    timestamp: Optional[float] = None
    frame_id: Optional[int] = None
    face_found: bool = True


class FacialLandmarkDetector:
    """
    Extracts 3D facial landmarks from images and videos using MediaPipe Face Mesh.
    
    Attributes:
        mp_face_mesh: MediaPipe Face Mesh model
        drawing_spec: Specification for drawing landmarks
    """
    
    def __init__(self, static_image_mode: bool = False, max_num_faces: int = 1,
                 min_detection_confidence: float = 0.5):
        """
        Initialize the facial landmark detector.
        
        Args:
            static_image_mode: Whether to treat input as static image (slower but more accurate)
            max_num_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum confidence threshold for face detection
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence
        )
        
        self.static_image_mode = static_image_mode
        self.max_num_faces = max_num_faces
        self.min_detection_confidence = min_detection_confidence
        
        logger.info(f"Initialized FacialLandmarkDetector (static_mode={static_image_mode})")
    
    def process_image(self, image: np.ndarray) -> List[LandmarkData]:
        """
        Process a single image (numpy array) and extract facial landmarks.
        
        Args:
            image: Input image as numpy array (H, W, C) with RGB format
            
        Returns:
            List of LandmarkData objects (one per face detected)
        """
        if image is None or image.size == 0:
            logger.warning("Empty image provided")
            return []
        
        height, width = image.shape[:2]
        results = self.face_mesh.process(image)
        landmarks_list = []
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Extract 3D coordinates and confidence
                landmarks_3d = np.array([(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark])
                # MediaPipe doesn't provide explicit confidence per landmark, use 1.0
                confidence = np.ones(478)
                
                landmark_data = LandmarkData(
                    landmarks_3d=landmarks_3d,
                    confidence=confidence,
                    image_width=width,
                    image_height=height,
                    face_found=True
                )
                landmarks_list.append(landmark_data)
                logger.debug(f"Extracted landmarks from face (size: {width}x{height})")
        else:
            logger.warning("No face detected in image")
            landmark_data = LandmarkData(
                landmarks_3d=np.zeros((478, 3)),
                confidence=np.zeros(478),
                image_width=width,
                image_height=height,
                face_found=False
            )
            landmarks_list.append(landmark_data)
        
        return landmarks_list
    
    def process_image_file(self, image_path: Union[str, Path]) -> Optional[LandmarkData]:
        """
        Process a single image file and extract facial landmarks.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            LandmarkData object for the first face detected, or None if error
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            logger.error(f"Image file not found: {image_path}")
            return None
        
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                logger.error(f"Failed to read image: {image_path}")
                return None
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            landmarks_list = self.process_image(image)
            
            if landmarks_list:
                logger.info(f"Successfully processed image: {image_path}")
                return landmarks_list[0]
            else:
                logger.warning(f"No landmarks extracted from: {image_path}")
                return None
                
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {str(e)}")
            return None
    
    def process_video(self, video_path: Union[str, Path], frame_skip: int = 1,
                     max_frames: Optional[int] = None) -> List[Tuple[LandmarkData, int]]:
        """
        Process a video file and extract landmarks from frames.
        
        Args:
            video_path: Path to the video file
            frame_skip: Process every nth frame (default: 1 = process all frames)
            max_frames: Maximum number of frames to process (None = all)
            
        Returns:
            List of tuples (LandmarkData, frame_number) for frames with faces
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            logger.error(f"Video file not found: {video_path}")
            return []
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return []
        
        landmarks_list = []
        frame_count = 0
        processed_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Apply frame skip
                if (frame_count - 1) % frame_skip != 0:
                    continue
                
                # Check max frames limit
                if max_frames is not None and processed_count >= max_frames:
                    break
                
                # Process frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_landmarks = self.process_image(frame_rgb)
                
                if frame_landmarks and frame_landmarks[0].face_found:
                    landmarks_list.append((frame_landmarks[0], frame_count - 1))
                    processed_count += 1
                
                if processed_count % 10 == 0:
                    logger.info(f"Processed {processed_count} frames...")
            
            logger.info(f"Video processing complete: {processed_count} frames extracted from {frame_count} total")
            
        except Exception as e:
            logger.error(f"Error processing video: {str(e)}")
        
        finally:
            cap.release()
        
        return landmarks_list
    
    def batch_process_videos(self, video_dir: Union[str, Path], output_dir: Union[str, Path],
                           frame_skip: int = 1) -> Dict[str, int]:
        """
        Batch process all videos in a directory.
        
        Args:
            video_dir: Directory containing video files
            output_dir: Directory to save NPZ files
            frame_skip: Process every nth frame
            
        Returns:
            Dictionary with statistics {filename: num_frames_processed}
        """
        video_dir = Path(video_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not video_dir.exists():
            logger.error(f"Video directory not found: {video_dir}")
            return {}
        
        stats = {}
        video_files = list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.avi")) + \
                     list(video_dir.glob("*.mov"))
        
        logger.info(f"Found {len(video_files)} video files to process")
        
        for idx, video_file in enumerate(video_files, 1):
            logger.info(f"Processing {idx}/{len(video_files)}: {video_file.name}")
            
            landmarks = self.process_video(video_file, frame_skip=frame_skip)
            
            if landmarks:
                # Save to NPZ
                landmarks_array = np.array([lm[0].landmarks_3d for lm in landmarks])
                confidence_array = np.array([lm[0].confidence for lm in landmarks])
                frame_ids = np.array([lm[1] for lm in landmarks])
                
                output_file = output_dir / f"{video_file.stem}_landmarks.npz"
                np.savez(output_file, 
                        landmarks=landmarks_array,
                        confidence=confidence_array,
                        frame_ids=frame_ids)
                
                stats[video_file.name] = len(landmarks)
                logger.info(f"Saved {len(landmarks)} frames to {output_file}")
            else:
                stats[video_file.name] = 0
                logger.warning(f"No landmarks extracted from {video_file.name}")
        
        return stats
    
    def save_landmarks(self, landmark_data: LandmarkData, output_path: Union[str, Path]) -> bool:
        """
        Save landmark data to NPZ file.
        
        Args:
            landmark_data: LandmarkData object to save
            output_path: Path for output NPZ file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            np.savez(output_path,
                    landmarks=landmark_data.landmarks_3d,
                    confidence=landmark_data.confidence,
                    width=landmark_data.image_width,
                    height=landmark_data.image_height,
                    timestamp=landmark_data.timestamp)
            
            logger.info(f"Saved landmarks to {output_path}")
            return True
        
        except Exception as e:
            logger.error(f"Error saving landmarks: {str(e)}")
            return False
    
    def load_landmarks(self, npz_path: Union[str, Path]) -> Optional[LandmarkData]:
        """
        Load landmark data from NPZ file.
        
        Args:
            npz_path: Path to NPZ file
            
        Returns:
            LandmarkData object, or None if error
        """
        try:
            data = np.load(npz_path)
            
            landmark_data = LandmarkData(
                landmarks_3d=data['landmarks'],
                confidence=data['confidence'],
                image_width=int(data['width']),
                image_height=int(data['height']),
                timestamp=float(data['timestamp']) if 'timestamp' in data else None,
                face_found=True
            )
            
            logger.info(f"Loaded landmarks from {npz_path}")
            return landmark_data
        
        except Exception as e:
            logger.error(f"Error loading landmarks: {str(e)}")
            return None
    
    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()
            logger.debug("Cleaned up FaceMesh resources")


# Example usage
if __name__ == "__main__":
    # Initialize detector
    detector = FacialLandmarkDetector(static_image_mode=False)
    
    # Example: Process an image
    # image_path = "path/to/your/image.jpg"
    # landmarks = detector.process_image_file(image_path)
    
    # Example: Process a video
    # video_path = "path/to/your/video.mp4"
    # video_landmarks = detector.process_video(video_path, frame_skip=5)
    
    # Example: Batch process
    # detector.batch_process_videos("data/videos", "outputs/landmarks")
    
    logger.info("Facial Landmark Detector ready for use")
