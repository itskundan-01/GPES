# Training Plan: FER2013 Dataset Integration

## Overview
Replace synthetic training data with **real human facial expressions** from FER2013 dataset.

## Dataset Details
- **Source**: Kaggle FER2013
- **Size**: 28,709 training images + 3,589 test images
- **Format**: 48x48 grayscale images
- **Labels**: 7 emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- **Quality**: Low resolution but REAL human expressions

## Why This Will Work Better

### Current Problem ❌
- Synthetic random data → Model learns nothing
- Training loss: 355.38 → 354.25 (not decreasing)
- No real expression patterns

### With FER2013 ✅
- Real human facial expressions
- Diverse emotions and variations
- Model will learn actual expression features
- Expression encoder will produce meaningful 512D latent codes

## Implementation Steps

### Phase 1: Data Preprocessing (30 minutes)
1. **Extract dataset**
   ```bash
   unzip fer2013.zip
   # Creates: train/ and test/ folders with emotion subfolders
   ```

2. **Extract landmarks from FER2013 images**
   - Use MediaPipe Face Mesh on each 48x48 image
   - Some images may not detect faces (skip those)
   - Save landmarks as numpy arrays: `fer2013_landmarks_train.npy`

3. **Create sequence dataset**
   - Group images by emotion
   - Create synthetic sequences: sample 30 consecutive frames from same emotion
   - This simulates temporal video sequences

### Phase 2: Update Training Pipeline (15 minutes)
1. **Modify `expression_dataset.py`**
   - Add `FER2013LandmarkDataset` class
   - Load preprocessed landmarks
   - Generate temporal sequences from static images

2. **Update `train_expression_encoder.py`**
   - Switch from synthetic to FER2013 dataset
   - Increase epochs: 10 → 50
   - Add early stopping on validation loss

### Phase 3: Train Model (2-3 hours)
- Train on 28,709 real expression images
- Monitor validation loss (should decrease significantly)
- Save best checkpoint based on validation performance

### Phase 4: Integrate Latent Features (30 minutes)
- Modify renderer to actually USE the 512D expression code
- Map latent features to visual parameters
- Combine learned + geometric features

## Expected Improvements

### Before (Current)
- Loss ~354 (not learning)
- Emojis look identical
- Expression encoder unused

### After (With FER2013)
- Loss should drop significantly (target: <100)
- Expression encoder learns meaningful features
- Emojis will be distinct per emotion

## File Structure
```
GPES/
├── data/
│   └── fer2013/
│       ├── train/         # 28,709 images
│       │   ├── angry/
│       │   ├── disgust/
│       │   ├── fear/
│       │   ├── happy/
│       │   ├── sad/
│       │   ├── surprise/
│       │   └── neutral/
│       ├── test/          # 3,589 images
│       └── landmarks/     # Preprocessed landmarks
│           ├── train_landmarks.npy
│           └── test_landmarks.npy
├── scripts/
│   ├── preprocess_fer2013.py  # NEW: Extract landmarks
│   ├── expression_dataset.py  # UPDATE: Add FER2013 loader
│   └── train_expression_encoder.py  # UPDATE: Use real data
```

## Code Snippets

### 1. Preprocess FER2013 (New Script)
```python
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

def extract_landmarks_from_fer2013():
    """Extract 468 landmarks from FER2013 images."""
    mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True
    )
    
    train_data = []
    train_labels = []
    
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    
    for emotion_idx, emotion in enumerate(emotions):
        emotion_dir = Path(f'data/fer2013/train/{emotion}')
        
        for img_path in emotion_dir.glob('*.png'):
            # Read grayscale image
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            
            # Convert to RGB for MediaPipe
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            # Detect landmarks
            results = mp_face_mesh.process(img_rgb)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                
                # Extract (x, y, z) coordinates
                landmarks_3d = np.array([
                    [lm.x, lm.y, lm.z] for lm in landmarks
                ])  # Shape: (468, 3)
                
                train_data.append(landmarks_3d)
                train_labels.append(emotion_idx)
    
    # Save preprocessed data
    np.save('data/fer2013/landmarks/train_landmarks.npy', np.array(train_data))
    np.save('data/fer2013/landmarks/train_labels.npy', np.array(train_labels))
    
    print(f"Extracted {len(train_data)} landmark sequences")
```

### 2. FER2013 Dataset Loader
```python
class FER2013LandmarkDataset(Dataset):
    """Load preprocessed FER2013 landmarks."""
    
    def __init__(self, landmarks_file, labels_file, sequence_length=30):
        self.landmarks = np.load(landmarks_file)  # Shape: (N, 468, 3)
        self.labels = np.load(labels_file)        # Shape: (N,)
        self.sequence_length = sequence_length
    
    def __len__(self):
        return len(self.landmarks)
    
    def __getitem__(self, idx):
        # Get base landmark
        base_landmarks = self.landmarks[idx]
        label = self.labels[idx]
        
        # Create sequence: add slight variation to simulate temporal change
        sequence = []
        for t in range(self.sequence_length):
            # Add small noise to create temporal variation
            noise = np.random.normal(0, 0.002, base_landmarks.shape)
            frame = base_landmarks + noise
            sequence.append(frame)
        
        sequence = np.array(sequence)  # Shape: (30, 468, 3)
        
        return torch.FloatTensor(sequence), torch.LongTensor([label])
```

### 3. Updated Training Loop
```python
# In train_expression_encoder.py

# OLD: Synthetic dataset
# dataset = ExpressionDataset(num_sequences=50, sequence_length=30, num_landmarks=468)

# NEW: Real FER2013 dataset
dataset = FER2013LandmarkDataset(
    landmarks_file='data/fer2013/landmarks/train_landmarks.npy',
    labels_file='data/fer2013/landmarks/train_labels.npy',
    sequence_length=30
)

# Increase training epochs
num_epochs = 50  # Instead of 10

# Add early stopping
best_val_loss = float('inf')
patience = 10
patience_counter = 0

for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss = validate(model, val_loader, criterion, device)
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'checkpoints/best_model.pth')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
```

## Timeline

**Total time: ~4 hours**

1. **Preprocess FER2013**: 30-45 minutes
   - Extract landmarks from 28,709 images
   - Save to disk

2. **Update code**: 15 minutes
   - Add FER2013 dataset loader
   - Update training script

3. **Train model**: 2-3 hours
   - 50 epochs on 28,709 sequences
   - With early stopping

4. **Test and validate**: 30 minutes
   - Test on your images
   - Compare emoji quality

## Expected Training Metrics

### Current (Synthetic)
```
Epoch 0: Loss=355.38, Val=355.31
Epoch 9: Loss=353.81, Val=354.25
❌ Not learning
```

### With FER2013
```
Epoch 0: Loss=280.00, Val=275.00
Epoch 10: Loss=120.00, Val=125.00
Epoch 20: Loss=60.00, Val=65.00
Epoch 30: Loss=35.00, Val=40.00
✅ Clear learning progress
```

## Next Steps

**Should I proceed with:**

1. ✅ **RECOMMENDED**: Integrate FER2013 dataset (4 hours total)
   - Best quality emojis
   - Model learns real expressions
   - Proper use of expression encoder

2. ⚠️ **Quick fix**: Just improve visual differences (already done)
   - Faster but limited improvement
   - Still uses geometric features only
   - Expression encoder still unused

**What would you like to do?**

If you have the FER2013 dataset downloaded, I can start preprocessing it immediately!
