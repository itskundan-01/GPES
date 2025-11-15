# Phase 3A: Quick Demo Pipeline 🎨

**Status**: ✅ Ready for testing  
**Time to complete**: Implemented  
**What it does**: Converts your photos into personalized emojis with facial expressions

## Quick Start

### 1. Test with Sample Image

```bash
# Activate virtual environment
cd /Users/kundan/PROJECTS/GPES
source venv/bin/activate

# Run inference on an image
python scripts/inference_demo.py --input your_photo.jpg --output emoji.png --show
```

### 2. What It Does

The pipeline processes your image through 3 phases:

1. **Phase 1**: Extracts 478 facial landmarks using MediaPipe
2. **Phase 2**: Encodes facial expression into 512D latent vector
3. **Phase 3A**: Renders personalized emoji with your expression

### 3. Command Line Options

```bash
python scripts/inference_demo.py \
  --input PATH          # Input image (required)
  --output PATH         # Output emoji path (default: emoji_output.png)
  --model PATH          # Model checkpoint (default: checkpoints/expression_encoder/checkpoint_best.pt)
  --device cpu|cuda|auto  # Device (default: auto)
  --show                # Display result after generation
```

### 4. Example Usage

```bash
# Basic usage
python scripts/inference_demo.py --input selfie.jpg

# With custom output
python scripts/inference_demo.py --input photo.jpg --output my_emoji.png

# Display result immediately
python scripts/inference_demo.py --input image.jpg --show
```

## What You Need

### Required (Already Have ✅)
- ✅ Virtual environment with dependencies
- ✅ Trained expression encoder model
- ✅ Phase 1 & 2 modules

### To Provide
- **Your photo(s)**: Any selfie or portrait image
  - Formats: JPG, PNG, JPEG
  - Requirements: Clear face, good lighting
  - No specific size requirements

### Optional
- Multiple photos to test different expressions
- Webcam for real-time demo (coming next)

## Current Limitations (Phase 3A)

This is a **simplified demo version**:

- ✅ Extracts real facial landmarks
- ✅ Encodes real expressions
- ⚠️ Uses geometric shapes for emoji (not StyleGAN)
- ⚠️ Limited customization (basic cartoon style)

**Phase 3B will add**:
- 🎨 StyleGAN2 for photorealistic avatars
- 🎭 Full expression transfer in latent space
- 💎 High-quality personalized emojis
- 🎬 Real-time video processing

## Output Examples

### Input
Your photo with any facial expression (smile, surprise, sad, etc.)

### Output
512×512 cartoon emoji with:
- Personalized face shape (from your landmarks)
- Your facial expression (encoded in latent space)
- Cartoon style rendering

## Next Steps

### Test Now
1. Take or find a selfie/portrait photo
2. Run the inference script
3. Check the generated emoji
4. Try different expressions!

### After Testing
Let me know:
- Does it detect your face correctly?
- Does the emoji capture your expression?
- Ready to proceed to Phase 3B (StyleGAN)?

## Troubleshooting

**"No face detected"**
- Ensure face is clearly visible
- Check image quality and lighting
- Try a different photo

**"Module not found"**
- Make sure you're in the virtual environment: `source venv/bin/activate`
- Check you're in the GPES directory

**"Model checkpoint not found"**
- Default looks for: `checkpoints/expression_encoder/checkpoint_best.pt`
- Specify custom path with `--model PATH`

## Technical Details

### Pipeline Architecture
```
Input Image (any size)
    ↓
[Phase 1] FacialLandmarkExtractor
    ↓
478 Landmarks (x, y, z)
    ↓
[Phase 2] ExpressionAutoencoder (15M params)
    ↓
Expression Code (512D latent vector)
    ↓
[Phase 3A] EmojiRenderer
    ↓
Output Emoji (512×512 PNG)
```

### Processing Time
- Landmark extraction: ~100-200ms
- Expression encoding: ~50-100ms (CPU)
- Emoji rendering: ~10-20ms
- **Total**: ~200-300ms per image

### Model Info
- Expression Encoder: 15M parameters
- Trained for: 10 epochs (demo)
- Latent dimension: 512
- Device: CPU (GPU optional)

---

**Ready to test?** Run the script with your photo! 📸 → 😊

**Questions?** Let me know and I'll help! 🚀
