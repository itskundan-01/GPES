# QUICKSTART Guide - 10 Minutes to First Results

Get GPES running in 10 minutes!

## ⏱️ 1 Minute: Setup

```bash
cd /Users/kundan/PROJECTS/GPES
pip install -r requirements.txt
```

## ⏱️ 2 Minutes: Verify Installation

```bash
python -m tests.test_facial_landmarks
```

You should see all tests passing ✅

## ⏱️ 3 Minutes: Extract Landmarks from Image

```python
from scripts.facial_landmark_extractor import FacialLandmarkDetector

# Initialize
detector = FacialLandmarkDetector()

# Process image
landmarks = detector.process_image_file("path/to/your/image.jpg")

# Check results
if landmarks.face_found:
    print(f"✅ Found face!")
    print(f"   Landmarks: {landmarks.landmarks_3d.shape[0]}")
    print(f"   Confidence: {landmarks.confidence.mean():.2%}")
else:
    print("❌ No face detected")
```

## ⏱️ 2 Minutes: Normalize Landmarks

```python
from scripts.landmark_normalizer import LandmarkNormalizer
import numpy as np

# Initialize normalizer
normalizer = LandmarkNormalizer(method='IDP')

# Normalize (remove pose/scale variations)
normalized, params = normalizer.normalize(landmarks.landmarks_3d)

# Denormalize (reconstruct)
reconstructed = normalizer.denormalize(normalized, params)

# Check reconstruction error
error = np.mean((landmarks.landmarks_3d - reconstructed) ** 2)
print(f"Reconstruction Error: {error:.6f}")
```

## ⏱️ 2 Minutes: Visualize Results

```python
from scripts.landmark_visualizer import LandmarkVisualizer

# Initialize visualizer
visualizer = LandmarkVisualizer()

# Create 3D plot
visualizer.plot_3d_landmarks(
    landmarks.landmarks_3d,
    confidence=landmarks.confidence,
    save_path="output_3d.png"
)

# Create 2D projection
visualizer.plot_2d_projection(
    landmarks.landmarks_3d,
    projection='xy',
    save_path="output_2d.png"
)

# Compare original vs normalized
visualizer.plot_comparison(
    landmarks.landmarks_3d,
    normalized,
    save_path="comparison.png"
)

print("✅ Visualizations saved!")
```

## 🎥 Bonus: Process Video (1 Minute)

```python
detector = FacialLandmarkDetector()

# Process video with frame skipping
video_landmarks = detector.process_video(
    "path/to/video.mp4",
    frame_skip=5  # Process every 5th frame
)

print(f"Extracted {len(video_landmarks)} frames from video")

# Get first frame
if video_landmarks:
    landmark_data, frame_num = video_landmarks[0]
    print(f"First frame: #{frame_num}, landmarks: {landmark_data.landmarks_3d.shape}")
```

## 📊 Full Example: Complete Pipeline

```python
import numpy as np
from scripts.facial_landmark_extractor import FacialLandmarkDetector
from scripts.landmark_normalizer import LandmarkNormalizer, RobustLandmarkNormalizer
from scripts.landmark_visualizer import LandmarkVisualizer

print("=" * 60)
print("GPES Phase 1 - Complete Pipeline Demo")
print("=" * 60)

# ============ STEP 1: Extract Landmarks ============
print("\n[1] Extracting facial landmarks...")
detector = FacialLandmarkDetector(static_image_mode=True)
landmarks = detector.process_image_file("image.jpg")

if not landmarks.face_found:
    print("❌ No face found in image!")
    exit(1)

print(f"✅ Extracted {landmarks.landmarks_3d.shape[0]} landmarks")
print(f"   Confidence: min={landmarks.confidence.min():.3f}, "
      f"max={landmarks.confidence.max():.3f}, "
      f"mean={landmarks.confidence.mean():.3f}")

# ============ STEP 2: Normalize (Method 1: Standard) ============
print("\n[2] Normalizing landmarks (IDP method)...")
normalizer = LandmarkNormalizer(method='IDP')
normalized_idp, params_idp = normalizer.normalize(landmarks.landmarks_3d)

print(f"✅ Normalized successfully")
print(f"   Scale factor: {params_idp.scale_factor:.4f}")
print(f"   Centroid: {params_idp.centroid}")

# ============ STEP 3: Normalize (Method 2: Robust) ============
print("\n[3] Robust normalization with confidence weighting...")
robust_normalizer = RobustLandmarkNormalizer(method='IDP')
normalized_robust, params_robust, quality = robust_normalizer.normalize_robust(
    landmarks.landmarks_3d,
    landmarks.confidence
)

print(f"✅ Robust normalization complete")
print(f"   Head pose quality: {quality:.3f}")
print(f"   Quality rating: {'Excellent' if quality > 0.8 else 'Good' if quality > 0.6 else 'Fair'}")

# ============ STEP 4: Validate Reconstruction ============
print("\n[4] Validating reconstruction...")
reconstructed = normalizer.denormalize(normalized_idp, params_idp)
reconstruction_error = np.mean((landmarks.landmarks_3d - reconstructed) ** 2)

print(f"✅ Reconstruction validated")
print(f"   MSE: {reconstruction_error:.6f}")
print(f"   Status: {'✅ PASS' if reconstruction_error < 0.01 else '❌ FAIL'} "
      f"(threshold: 0.01)")

# ============ STEP 5: Visualize ============
print("\n[5] Creating visualizations...")
visualizer = LandmarkVisualizer()

visualizer.plot_3d_landmarks(
    landmarks.landmarks_3d,
    confidence=landmarks.confidence,
    title="Original Landmarks",
    save_path="output_original_3d.png"
)

visualizer.plot_3d_landmarks(
    normalized_idp,
    title="Normalized Landmarks",
    save_path="output_normalized_3d.png"
)

visualizer.plot_comparison(
    landmarks.landmarks_3d,
    normalized_idp,
    save_path="output_comparison.png"
)

print(f"✅ Visualizations created")

print("\n" + "=" * 60)
print("✅ Pipeline complete!")
print("=" * 60)
```

## 🔄 Common Workflows

### Batch Process Images in Directory
```python
from pathlib import Path

image_dir = Path("data/raw/images")
detector = FacialLandmarkDetector()
normalizer = LandmarkNormalizer(method='IDP')

for image_path in image_dir.glob("*.jpg"):
    landmarks = detector.process_image_file(image_path)
    if landmarks.face_found:
        normalized, _ = normalizer.normalize(landmarks.landmarks_3d)
        print(f"✅ {image_path.name}")
```

### Process All Videos in Directory
```python
video_dir = Path("data/raw/videos")
output_dir = Path("data/processed/facial_landmarks")

detector = FacialLandmarkDetector()
stats = detector.batch_process_videos(video_dir, output_dir, frame_skip=5)

for filename, count in stats.items():
    print(f"{filename}: {count} frames extracted")
```

### Find and Store Landmarks
```python
landmarks = detector.process_image_file("image.jpg")
detector.save_landmarks(landmarks, "landmarks.npz")

# Later, load them
loaded = detector.load_landmarks("landmarks.npz")
```

## 🐛 Troubleshooting

### "ImportError: No module named mediapipe"
```bash
pip install mediapipe
```

### "No module named 'scripts'"
```bash
# Make sure you're in the GPES directory
cd /Users/kundan/PROJECTS/GPES

# Add to Python path if needed
export PYTHONPATH="${PYTHONPATH}:/Users/kundan/PROJECTS/GPES"
```

### "Failed to read image"
```python
# Check file exists and is readable
from pathlib import Path
image_path = Path("image.jpg")
print(f"Exists: {image_path.exists()}")
print(f"Size: {image_path.stat().st_size} bytes")

# Try with absolute path
landmarks = detector.process_image_file(str(image_path.absolute()))
```

## ⚡ Performance Tips

1. **Use frame_skip for videos:** Process every Nth frame
   ```python
   video_landmarks = detector.process_video("video.mp4", frame_skip=5)
   ```

2. **Enable GPU if available:** PyTorch will auto-detect
   ```python
   import torch
   print(f"GPU available: {torch.cuda.is_available()}")
   ```

3. **Batch processing:** Use batch_process_videos() for efficiency
   ```python
   stats = detector.batch_process_videos(video_dir, output_dir)
   ```

## 📊 Configuration

Customize in `config/facial_landmarks_config.yaml`:

```yaml
normalization:
  method: "IDP"  # or "STD"

processing:
  frame_skip: 1
  batch_size: 32

validation:
  min_confidence_score: 0.5
```

## 🎓 Next Steps

1. ✅ You've run the basic pipeline
2. 📖 Read IMPLEMENTATION.md for architecture
3. 🔬 Explore Phase 2 (Expression Encoder)
4. 🎨 Try Phase 3 (Identity Encoder)

## 📝 Code Templates

### Custom Processing Pipeline
```python
from scripts.facial_landmark_extractor import FacialLandmarkDetector
from scripts.landmark_normalizer import LandmarkNormalizer
from scripts.landmark_visualizer import LandmarkVisualizer
import numpy as np

def process_and_analyze(image_path):
    """Process image and return analysis."""
    detector = FacialLandmarkDetector()
    normalizer = LandmarkNormalizer(method='IDP')
    visualizer = LandmarkVisualizer()
    
    # Extract
    landmarks = detector.process_image_file(image_path)
    if not landmarks.face_found:
        return None
    
    # Normalize
    normalized, params = normalizer.normalize(landmarks.landmarks_3d)
    
    # Analyze
    face_size = np.linalg.norm(
        np.max(landmarks.landmarks_3d, axis=0) - 
        np.min(landmarks.landmarks_3d, axis=0)
    )
    
    return {
        'landmarks': landmarks.landmarks_3d,
        'normalized': normalized,
        'confidence': landmarks.confidence.mean(),
        'face_size': face_size,
    }

# Use it
result = process_and_analyze("image.jpg")
if result:
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Face size: {result['face_size']:.2f}")
```

---

**✅ Ready to explore further? Read [IMPLEMENTATION.md](./IMPLEMENTATION.md) for the complete technical guide!**
