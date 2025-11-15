"""
FER2013 Dataset Preprocessor - Extract Facial Landmarks

This script processes the FER2013 dataset by:
1. Reading all emotion images from data/archive/train/
2. Extracting 468 facial landmarks using MediaPipe Face Mesh
3. Saving preprocessed landmarks and labels to data/fer2013_preprocessed/

Author: GPES Team
Date: November 2025
"""

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_landmarks_from_fer2013(
    input_dir: str = "data/archive/train",
    output_dir: str = "data/fer2013_preprocessed",
    max_images_per_emotion: int = None
):
    """
    Extract 468 facial landmarks from FER2013 images.
    
    Args:
        input_dir: Path to FER2013 train directory with emotion subfolders
        output_dir: Path to save preprocessed landmarks
        max_images_per_emotion: Optional limit per emotion (for testing)
    """
    # Initialize MediaPipe Face Mesh (468 landmarks without iris refinement)
    mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,  # False = 468 landmarks, True = 478 with iris
        min_detection_confidence=0.5
    )
    
    # Emotion mapping
    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    emotion_to_idx = {emotion: idx for idx, emotion in enumerate(emotions)}
    
    # Storage
    all_landmarks = []
    all_labels = []
    skipped_count = 0
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting FER2013 preprocessing from: {input_dir}")
    logger.info(f"Output will be saved to: {output_dir}")
    logger.info(f"Emotions: {emotions}")
    
    # Process each emotion category
    for emotion in emotions:
        emotion_dir = Path(input_dir) / emotion
        
        if not emotion_dir.exists():
            logger.warning(f"Emotion directory not found: {emotion_dir}")
            continue
        
        # Get all image files
        image_files = list(emotion_dir.glob("*.png")) + list(emotion_dir.glob("*.jpg"))
        
        if max_images_per_emotion:
            image_files = image_files[:max_images_per_emotion]
        
        emotion_idx = emotion_to_idx[emotion]
        logger.info(f"\nProcessing {emotion}: {len(image_files)} images")
        
        # Process each image
        for img_path in tqdm(image_files, desc=f"{emotion:8s}"):
            try:
                # Read image (grayscale for FER2013)
                img = cv2.imread(str(img_path))
                
                if img is None:
                    skipped_count += 1
                    continue
                
                # Convert BGR to RGB for MediaPipe
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Detect landmarks
                results = mp_face_mesh.process(img_rgb)
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
                    
                    # Extract (x, y, z) coordinates
                    landmarks_3d = np.array([
                        [lm.x, lm.y, lm.z] for lm in landmarks
                    ], dtype=np.float32)  # Shape: (468, 3)
                    
                    all_landmarks.append(landmarks_3d)
                    all_labels.append(emotion_idx)
                else:
                    skipped_count += 1
                    
            except Exception as e:
                logger.warning(f"Error processing {img_path.name}: {e}")
                skipped_count += 1
                continue
    
    # Convert to numpy arrays
    all_landmarks = np.array(all_landmarks, dtype=np.float32)  # Shape: (N, 468, 3)
    all_labels = np.array(all_labels, dtype=np.int64)          # Shape: (N,)
    
    # Save preprocessed data
    landmarks_file = output_path / "train_landmarks.npy"
    labels_file = output_path / "train_labels.npy"
    
    np.save(landmarks_file, all_landmarks)
    np.save(labels_file, all_labels)
    
    # Print statistics
    logger.info("\n" + "=" * 80)
    logger.info("PREPROCESSING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"✅ Successfully processed: {len(all_landmarks)} images")
    logger.info(f"⚠️  Skipped (no face detected): {skipped_count} images")
    logger.info(f"📊 Success rate: {len(all_landmarks) / (len(all_landmarks) + skipped_count) * 100:.1f}%")
    logger.info(f"\nSaved to:")
    logger.info(f"  • Landmarks: {landmarks_file}")
    logger.info(f"  • Labels: {labels_file}")
    logger.info(f"\nData shapes:")
    logger.info(f"  • Landmarks: {all_landmarks.shape}")
    logger.info(f"  • Labels: {all_labels.shape}")
    
    # Emotion distribution
    logger.info(f"\nEmotion distribution:")
    for emotion_idx, emotion in enumerate(emotions):
        count = np.sum(all_labels == emotion_idx)
        logger.info(f"  • {emotion:8s}: {count:5d} samples ({count/len(all_labels)*100:5.1f}%)")
    
    mp_face_mesh.close()
    
    return len(all_landmarks), skipped_count


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess FER2013 dataset")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/archive/train",
        help="Path to FER2013 train directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/fer2013_preprocessed",
        help="Path to save preprocessed landmarks"
    )
    parser.add_argument(
        "--max_per_emotion",
        type=int,
        default=None,
        help="Max images per emotion (for testing)"
    )
    
    args = parser.parse_args()
    
    # Run preprocessing
    extract_landmarks_from_fer2013(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_images_per_emotion=args.max_per_emotion
    )
