# 00 - START HERE: GPES Project Guide

Welcome to the **Generative Personalized Emoji System (GPES)** project!

This document will guide you through the project structure and help you get started.

## 🎯 What is GPES?

GPES is an intelligent emoji generation system that creates personalized emojis from facial expressions. Unlike traditional emoji systems that classify emotions (happy/sad) and map to single emojis, GPES uses deep learning to generate unique emojis that capture individual facial characteristics and expressions.

## 📊 Project Status

- **Phase 1: Facial Landmark Detection** ✅ COMPLETE
- **Phase 2: Expression Encoder** 🚀 In Development
- **Phase 3: Identity Encoder** 🚀 Planned
- **Phase 4: Emoji Generator** 🚀 Planned
- **Phase 5: Style Transfer** 🚀 Planned

## 🗂️ Project Structure

```
GPES/
├── README.md                          ← Main entry point
├── requirements.txt                   ← Python dependencies
│
├── config/
│   └── facial_landmarks_config.yaml  ← Configuration settings
│
├── scripts/                           ← Implementation modules
│   ├── facial_landmark_extractor.py  ← Phase 1: Extract 3D landmarks
│   ├── landmark_normalizer.py        ← Phase 1: Normalize landmarks
│   └── landmark_visualizer.py        ← Phase 1: Visualize results
│
├── tests/                             ← Test suites
│   └── test_facial_landmarks.py      ← Phase 1: Comprehensive tests
│
├── docs/                              ← Documentation
│   ├── 00_START_HERE.md              ← This file
│   ├── QUICKSTART.md                 ← 10-minute setup guide
│   ├── IMPLEMENTATION.md             ← Complete technical spec
│   ├── README_FACIAL_LANDMARKS.md    ← Phase 1 module guide
│   └── ... (5 more docs)
│
├── data/                              ← Input data storage
│   ├── raw/
│   │   ├── images/
│   │   └── videos/
│   └── processed/
│       └── facial_landmarks/
│
├── outputs/                           ← Generated outputs
├── models/                            ← Saved model checkpoints
├── logs/                              ← Execution logs
└── training/                          ← Training scripts (Phase 2+)
```

## 🚀 Quick Start (5 minutes)

### 1. Install Dependencies
```bash
cd /Users/kundan/PROJECTS/GPES
pip install -r requirements.txt
```

### 2. Verify Installation
```bash
python -m tests.test_facial_landmarks
```

### 3. Process Your First Image
```python
from scripts.facial_landmark_extractor import FacialLandmarkDetector
from scripts.landmark_normalizer import LandmarkNormalizer

# Initialize
detector = FacialLandmarkDetector()
normalizer = LandmarkNormalizer()

# Process image
landmarks = detector.process_image_file("path/to/image.jpg")

# Normalize
normalized, params = normalizer.normalize(landmarks.landmarks_3d)

print(f"Extracted {landmarks.landmarks_3d.shape[0]} landmarks")
print(f"Normalized shape: {normalized.shape}")
```

## 📖 Documentation Guide

| Document | Time | Purpose | For Whom |
|----------|------|---------|----------|
| **00_START_HERE.md** | 5 min | Orientation & navigation | Everyone (this file) |
| **QUICKSTART.md** | 10 min | Installation & first run | Developers |
| **README.md** | 15 min | Project overview | Everyone |
| **IMPLEMENTATION.md** | 1-2 hours | Complete technical spec | Technical leads |
| **README_FACIAL_LANDMARKS.md** | 30 min | Phase 1 module guide | Developers |
| **FACIAL_LANDMARKS_REPORT.md** | 30 min | Phase 1 details & results | ML engineers |

## 🧪 Testing

### Run All Tests
```bash
python -m tests.test_facial_landmarks
```

### Expected Output
```
============================================================
RUNNING PHASE 1 TEST SUITE
============================================================

[1/4] Running Head Movement Invariance Test...
  Stability: 0.001234
  Status: ✅ PASS

[2/4] Running Reconstruction Quality Test...
  MSE: 0.000005, MAE: 0.000123
  Status: ✅ PASS

[3/4] Running Confidence Weighting Test...
  Head Pose Quality: 0.850
  Status: ✅ PASS

[4/4] Running Normalization Methods Test...
  STD Scale Factor: 0.1234
  IDP Scale Factor: 0.1456
  Status: ✅ PASS

============================================================
TEST RESULTS SUMMARY
============================================================
All tests passed! ✅
```

## 🔑 Key Concepts

### Facial Landmarks
- **What:** 478 3D points representing facial structure
- **Source:** MediaPipe Face Mesh
- **Output:** X, Y, Z coordinates + confidence scores

### Landmark Normalization
- **What:** Removing pose, position, and scale variations
- **Why:** Isolate expression from head movement
- **Methods:** 
  - STD: Simple, fast
  - IDP: Robust, recommended

### 3D Visualization
- **What:** 3D plots of landmarks with connections
- **How:** Matplotlib + connectivity mesh
- **Use:** Verify extraction quality

## ⚡ Common Tasks

### Process an Image
```python
from scripts.facial_landmark_extractor import FacialLandmarkDetector

detector = FacialLandmarkDetector()
landmarks = detector.process_image_file("my_photo.jpg")

if landmarks.face_found:
    print(f"Extracted {landmarks.landmarks_3d.shape[0]} landmarks")
```

### Normalize Landmarks
```python
from scripts.landmark_normalizer import LandmarkNormalizer

normalizer = LandmarkNormalizer(method='IDP')
normalized, params = normalizer.normalize(landmarks.landmarks_3d)

# Denormalize (reconstruct)
original = normalizer.denormalize(normalized, params)
```

### Visualize Results
```python
from scripts.landmark_visualizer import LandmarkVisualizer

visualizer = LandmarkVisualizer()
visualizer.plot_3d_landmarks(landmarks.landmarks_3d, 
                             save_path="output.png")
```

### Process Videos
```python
detector = FacialLandmarkDetector()
video_landmarks = detector.process_video("video.mp4", frame_skip=5)

# video_landmarks is a list of (LandmarkData, frame_number) tuples
for landmark_data, frame_id in video_landmarks:
    print(f"Frame {frame_id}: {landmark_data.landmarks_3d.shape}")
```

## 📋 Configuration

Edit `config/facial_landmarks_config.yaml` to customize:
- MediaPipe detection parameters
- Normalization method (STD vs IDP)
- Input/output paths
- Batch processing settings
- Validation thresholds

Default configuration works well for most cases.

## 🐛 Troubleshooting

### Problem: ImportError for mediapipe
```bash
# Solution: Reinstall with pip
pip install --upgrade mediapipe
```

### Problem: No face detected in image
```python
# Check image format and quality
detector = FacialLandmarkDetector(min_detection_confidence=0.3)  # Reduce threshold
landmarks = detector.process_image_file("image.jpg")
if not landmarks.face_found:
    print("Face not detected - check image quality/format")
```

### Problem: Tests failing
```bash
# Clear any cached files and reinstall
pip install -r requirements.txt --force-reinstall
python -m tests.test_facial_landmarks -v
```

## 🎓 Learning Path

### Beginner (30 minutes)
1. Read this file (5 min)
2. Read QUICKSTART.md (10 min)
3. Run tests (5 min)
4. Try examples above (10 min)

### Intermediate (2 hours)
1. Read README_FACIAL_LANDMARKS.md (30 min)
2. Study code in scripts/ (45 min)
3. Experiment with configuration (30 min)
4. Process your own images/videos (15 min)

### Advanced (4+ hours)
1. Deep dive: IMPLEMENTATION.md (1-2 hours)
2. Study all code files (2+ hours)
3. Understand architecture & design
4. Plan Phase 2 expression encoder

## 🤝 Contributing

To extend the project:
1. Read IMPLEMENTATION.md for architecture
2. Follow code patterns in scripts/
3. Add tests for new features
4. Update documentation

## ✨ Next Steps

- [x] Understanding GPES project
- [ ] Running first test (try: `python -m tests.test_facial_landmarks`)
- [ ] Processing first image (see "Common Tasks" above)
- [ ] Exploring Phase 2 architecture (see IMPLEMENTATION.md)

## 📞 Support

- **Quick issues:** Check "Troubleshooting" above
- **Code questions:** See docstrings in scripts/
- **Architecture:** Read IMPLEMENTATION.md
- **Detailed help:** See README_FACIAL_LANDMARKS.md

## 🎯 Remember

> The GPES project transforms static emoji selection into an intelligent generative process that captures individual facial characteristics and expressions.

**You're building something cool!** 🚀

---

**Where to go next:**
- Next: [QUICKSTART.md](./QUICKSTART.md) - Get setup in 10 minutes
- Or: [README.md](./README.md) - Project overview
- Or: [IMPLEMENTATION.md](./IMPLEMENTATION.md) - Deep technical dive
