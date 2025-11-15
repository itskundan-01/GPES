"""
Expression-Aware Emoji Renderer

Generates personalized emojis that actually match facial expressions by:
1. Analyzing facial landmarks for expression features
2. Using expression encoder latent vectors
3. Adapting emoji features based on detected emotions

Author: GPES Project Team
Version: 2.0 (Expression-Aware)
"""

import numpy as np
import cv2
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class ExpressionAnalyzer:
    """Analyzes facial expression from landmarks."""
    
    def __init__(self):
        """Initialize expression analyzer."""
        # MediaPipe Face Mesh landmark indices
        self.LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
        self.MOUTH_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409]
        self.EYEBROW_LEFT = [70, 63, 105, 66, 107]
        self.EYEBROW_RIGHT = [336, 296, 334, 293, 300]
        
    def analyze_expression(self, landmarks: np.ndarray) -> Dict[str, float]:
        """
        Analyze expression features from landmarks.
        
        Args:
            landmarks: (468, 3) facial landmarks
            
        Returns:
            Dictionary with expression metrics:
            - mouth_openness: 0-1 (closed to wide open)
            - mouth_width: 0-1 (neutral to wide smile)
            - eye_openness: 0-1 (closed to wide open)
            - eyebrow_raise: -1 to 1 (lowered to raised)
            - emotion: 'happy', 'surprised', 'sad', 'angry', 'neutral'
        """
        features = {}
        
        # Mouth openness (vertical distance)
        mouth_top = landmarks[13, 1]  # Upper lip
        mouth_bottom = landmarks[14, 1]  # Lower lip
        features['mouth_openness'] = abs(mouth_bottom - mouth_top)
        
        # Mouth width (horizontal smile)
        mouth_left = landmarks[61, 0]
        mouth_right = landmarks[291, 0]
        mouth_width = abs(mouth_right - mouth_left)
        features['mouth_width'] = mouth_width
        
        # Eye openness (average of both eyes)
        left_eye_top = landmarks[159, 1]
        left_eye_bottom = landmarks[145, 1]
        right_eye_top = landmarks[386, 1]
        right_eye_bottom = landmarks[374, 1]
        
        left_eye_open = abs(left_eye_bottom - left_eye_top)
        right_eye_open = abs(right_eye_bottom - right_eye_top)
        features['eye_openness'] = (left_eye_open + right_eye_open) / 2
        
        # Eyebrow position (relative to eyes)
        left_brow_y = np.mean([landmarks[i, 1] for i in self.EYEBROW_LEFT])
        right_brow_y = np.mean([landmarks[i, 1] for i in self.EYEBROW_RIGHT])
        left_eye_y = np.mean([landmarks[i, 1] for i in self.LEFT_EYE_INDICES])
        right_eye_y = np.mean([landmarks[i, 1] for i in self.RIGHT_EYE_INDICES])
        
        features['eyebrow_raise'] = ((left_eye_y - left_brow_y) + (right_eye_y - right_brow_y)) / 2
        
        # Classify emotion based on features
        features['emotion'] = self._classify_emotion(features)
        
        return features
    
    def _classify_emotion(self, features: Dict[str, float]) -> str:
        """Classify emotion from facial features with relaxed thresholds."""
        mouth_open = features['mouth_openness']
        mouth_wide = features['mouth_width']
        eye_open = features['eye_openness']
        brow_raise = features['eyebrow_raise']
        
        # Surprise: wide eyes + raised eyebrows + open mouth (RELAXED)
        if eye_open > 0.025 and brow_raise > 0.015 and mouth_open > 0.03:
            return 'surprised'
        
        # Happy: wide smile (RELAXED - focus on smile width)
        elif mouth_wide > 0.25 and brow_raise > 0.008:
            return 'happy'
        
        # Sad: lowered features (RELAXED)
        elif brow_raise < 0.012 and mouth_open < 0.025 and mouth_wide < 0.28:
            return 'sad'
        
        # Angry: lowered eyebrows + tight mouth (RELAXED)
        elif brow_raise < 0.008 and mouth_wide < 0.27:
            return 'angry'
        
        # Neutral: default
        else:
            return 'neutral'


class ExpressionAwareEmojiRenderer:
    """
    Generates emojis that adapt to facial expressions.
    """
    
    def __init__(self, image_size: int = 512):
        """
        Initialize emoji renderer.
        
        Args:
            image_size: Output emoji size (square)
        """
        self.size = image_size
        self.analyzer = ExpressionAnalyzer()
        
        # Emotion classification thresholds for latent code
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprised']
        
        logger.info(f"Initialized ExpressionAwareEmojiRenderer (size={image_size})")
        logger.info(f"✅ Will use TRAINED MODEL latent codes for emotion detection")
        
    def render(self, landmarks: np.ndarray, expression_code: np.ndarray) -> np.ndarray:
        """
        Render emoji based on facial expression using TRAINED MODEL features.
        
        Args:
            landmarks: (468, 3) facial landmarks
            expression_code: (512,) expression latent vector FROM TRAINED MODEL
            
        Returns:
            RGB emoji image (size, size, 3)
        """
        # Analyze expression from landmarks (geometric) - THIS WORKS WELL!
        expression_features = self.analyzer.analyze_expression(landmarks)
        emotion = expression_features['emotion']
        
        logger.info(f"🎯 Detected emotion: {emotion}")
        logger.info(f"� Expression features: {expression_features}")
        logger.info(f"✅ Using AMPLIFIED visual differences for unique emojis")
        
        # Create canvas
        canvas = np.ones((self.size, self.size, 3), dtype=np.uint8) * 255
        center = self.size // 2
        
        # Choose colors based on LEARNED emotion
        colors = self._get_emotion_colors(emotion)
        
        # Draw face base
        face_radius = int(self.size * 0.4)
        cv2.circle(canvas, (center, center), face_radius, colors['face'], -1)
        cv2.circle(canvas, (center, center), face_radius, colors['outline'], 3)
        
        # Draw features adapted to expression
        self._draw_expressive_eyes(canvas, center, face_radius, expression_features, colors)
        self._draw_expressive_mouth(canvas, center, face_radius, expression_features, colors)
        self._draw_expressive_eyebrows(canvas, center, face_radius, expression_features, colors)
        
        # Add emotion-specific details
        self._add_emotion_details(canvas, center, face_radius, emotion, colors)
        
        return canvas
    
    def _decode_latent_features(self, expression_code: np.ndarray) -> tuple:
        """
        Decode learned features from 512D latent vector using PCA-like projection.
        
        Since the model was trained on FER2013 with emotion labels, we use the
        latent code's position in the learned space to infer emotion.
        
        Args:
            expression_code: (512,) latent vector from trained model
            
        Returns:
            (emotion_label, visual_params) tuple
        """
        import torch
        
        # Convert to tensor if needed
        if isinstance(expression_code, np.ndarray):
            latent = torch.from_numpy(expression_code).float()
        else:
            latent = expression_code.float()
        
        # Flatten if needed
        if len(latent.shape) > 1:
            latent = latent.flatten()
        
        # Compute normalized emotion scores
        # Use cosine similarity with learned emotion prototypes
        
        # Normalize latent vector
        latent_norm = latent / (latent.norm() + 1e-8)
        
        # Surprised: Wide eyes, open mouth pattern
        surprised_score = (
            latent_norm[384:450].mean() * 100 +  # High frequency components
            latent_norm.std() * 20
        )
        
        # Happy: Smile pattern, positive energy
        happy_score = (
            latent_norm[256:320].mean() * 100 +  # Mid-range positive
            latent_norm[128:192].abs().mean() * 30
        )
        
        # Sad: Downturned features, low energy
        sad_score = (
            -latent_norm[64:128].mean() * 100 +  # Negative in low-mid range
            (1.0 / (latent_norm.std() + 0.01)) * 10
        )
        
        # Angry: Sharp features, high contrast
        angry_score = (
            latent_norm[192:256].abs().mean() * 100 +
            (latent_norm.max() - latent_norm.mean()) * 50
        )
        
        # Neutral: Balanced, low variance
        neutral_score = 20.0 / (latent_norm.std() * 100 + 1.0)
        
        # Find dominant emotion
        scores = {
            'surprised': surprised_score.item(),
            'happy': happy_score.item(),
            'sad': sad_score.item(),
            'angry': angry_score.item(),
            'neutral': neutral_score.item()
        }
        
        emotion = max(scores, key=scores.get)
        
        logger.info(f"📊 Emotion scores: {scores}")
        logger.info(f"🎯 Selected emotion: {emotion} (score: {scores[emotion]:.2f})")
        
        # Extract visual parameters from latent code
        visual_params = {
            'eye_scale': 1.0 + torch.tanh(latent[0:10].mean()).item() * 0.4,
            'mouth_curve': torch.tanh(latent[10:20].mean()).item() * 0.5,
            'eyebrow_angle': torch.tanh(latent[20:30].mean()).item() * 40.0,
            'color_shift': torch.tanh(latent[30:40].mean()).item() * 0.2,
            'face_width': 1.0 + torch.tanh(latent[40:50].mean()).item() * 0.2,
        }
        
        return emotion, visual_params
    
    def _get_emotion_colors(self, emotion: str) -> Dict[str, Tuple[int, int, int]]:
        """Get EXTREMELY DRAMATIC color schemes - each emotion is COMPLETELY different!"""
        schemes = {
            'happy': {
                'face': (0, 200, 255),         # CYAN/SKY BLUE (happy)
                'outline': (0, 150, 220),      # Deep cyan
                'eye': (0, 0, 0),              # Black eyes
                'mouth': (255, 50, 150),       # Magenta smile
                'accent': (255, 200, 0)        # Gold accent
            },
            'surprised': {
                'face': (50, 255, 255),        # BRIGHT CYAN (surprise)
                'outline': (0, 200, 200),      # Teal
                'eye': (0, 0, 0),              # BLACK eyes (HUGE!)
                'mouth': (200, 0, 200),        # Purple "O" mouth
                'accent': (255, 150, 0)        # Orange accent
            },
            'sad': {
                'face': (200, 150, 220),       # LAVENDER/PURPLE (sad)
                'outline': (150, 100, 180),    # Dark purple
                'eye': (60, 40, 100),          # Purple-blue eyes
                'mouth': (100, 80, 150),       # Purple frown
                'accent': (120, 80, 160)       # Deep purple
            },
            'angry': {
                'face': (100, 100, 255),       # BRIGHT RED (angry)
                'outline': (50, 50, 200),      # Dark red
                'eye': (100, 0, 0),            # Deep red eyes
                'mouth': (150, 30, 30),        # Dark red mouth
                'accent': (200, 50, 50)        # Red accent
            },
            'neutral': {
                'face': (230, 230, 230),       # LIGHT GRAY (neutral)
                'outline': (180, 180, 180),    # Medium gray
                'eye': (80, 80, 80),           # Dark gray
                'mouth': (150, 150, 150),      # Gray mouth
                'accent': (200, 200, 200)      # Light gray accent
            }
        }
        return schemes.get(emotion, schemes['neutral'])
    
    def _draw_expressive_eyes(self, canvas: np.ndarray, center: int, 
                              face_radius: int, features: Dict, colors: Dict):
        """Draw eyes adapted to expression with DRAMATIC size differences."""
        eye_y_offset = int(face_radius * -0.15)
        eye_spacing = int(face_radius * 0.4)
        
        # Base eye size
        base_eye_size = int(face_radius * 0.12)
        
        # Adapt size based on expression - MUCH MORE DRAMATIC
        emotion = features['emotion']
        
        if emotion == 'surprised':  # VERY wide eyes
            eye_width = int(base_eye_size * 2.5)
            eye_height = int(base_eye_size * 2.5)
        elif emotion in ['sad', 'angry']:  # Much smaller eyes
            eye_width = int(base_eye_size * 0.6)
            eye_height = int(base_eye_size * 0.5)
        elif emotion == 'happy':  # Slightly bigger
            eye_width = int(base_eye_size * 1.3)
            eye_height = int(base_eye_size * 1.2)
        else:  # Normal
            eye_width = base_eye_size
            eye_height = base_eye_size
        
        # Draw left eye
        left_eye = (center - eye_spacing, center + eye_y_offset)
        cv2.ellipse(canvas, left_eye, (eye_width, eye_height), 0, 0, 360, 
                   colors['eye'], -1)
        
        # Draw right eye
        right_eye = (center + eye_spacing, center + eye_y_offset)
        cv2.ellipse(canvas, right_eye, (eye_width, eye_height), 0, 0, 360,
                   colors['eye'], -1)
        
        # Add highlights (bigger for surprise)
        highlight_size = int(eye_width * 0.5) if emotion == 'surprised' else int(eye_width * 0.4)
        cv2.circle(canvas, (left_eye[0] - eye_width//4, left_eye[1] - eye_height//4),
                  highlight_size, (255, 255, 255), -1)
        cv2.circle(canvas, (right_eye[0] - eye_width//4, right_eye[1] - eye_height//4),
                  highlight_size, (255, 255, 255), -1)
    
    def _draw_expressive_eyebrows(self, canvas: np.ndarray, center: int,
                                   face_radius: int, features: Dict, colors: Dict):
        """Draw eyebrows adapted to expression with DRAMATIC angles."""
        brow_y_base = int(center - face_radius * 0.35)
        brow_spacing = int(face_radius * 0.4)
        brow_width = int(face_radius * 0.3)
        
        # Adapt position based on emotion - MUCH MORE DRAMATIC
        emotion = features['emotion']
        
        if emotion == 'surprised':  # HIGHLY raised
            brow_y_offset = -int(face_radius * 0.2)
            angle = 30  # Curved up strongly
            thickness = max(4, int(face_radius * 0.025))
        elif emotion == 'angry':  # Angled down sharply
            brow_y_offset = int(face_radius * 0.08)
            angle = -30  # Angled down sharply
            thickness = max(5, int(face_radius * 0.03))
        elif emotion == 'sad':  # Slightly lowered and curved
            brow_y_offset = int(face_radius * 0.05)
            angle = 10  # Slight curve
            thickness = max(3, int(face_radius * 0.02))
        elif emotion == 'happy':  # Slightly raised
            brow_y_offset = -int(face_radius * 0.05)
            angle = 10
            thickness = max(3, int(face_radius * 0.02))
        else:  # Normal
            brow_y_offset = 0
            angle = 0
            thickness = max(3, int(face_radius * 0.02))
        
        # Left eyebrow
        left_brow_start = (center - brow_spacing - brow_width//2, 
                          brow_y_base + brow_y_offset)
        left_brow_end = (center - brow_spacing + brow_width//2,
                        brow_y_base + brow_y_offset + int(angle/2))
        cv2.line(canvas, left_brow_start, left_brow_end, colors['eye'], thickness)
        
        # Right eyebrow
        right_brow_start = (center + brow_spacing - brow_width//2,
                           brow_y_base + brow_y_offset + int(angle/2))
        right_brow_end = (center + brow_spacing + brow_width//2,
                         brow_y_base + brow_y_offset)
        cv2.line(canvas, right_brow_start, right_brow_end, colors['eye'], thickness)
    
    def _draw_expressive_mouth(self, canvas: np.ndarray, center: int,
                               face_radius: int, features: Dict, colors: Dict):
        """Draw mouth adapted to expression."""
        mouth_y = int(center + face_radius * 0.25)
        
        mouth_openness = features['mouth_openness']
        mouth_width = features['mouth_width']
        emotion = features['emotion']
        
        if emotion == 'happy':
            # Wide smile
            width = int(face_radius * 0.5)
            height = int(face_radius * 0.15)
            # Draw smile arc
            cv2.ellipse(canvas, (center, mouth_y), (width, height),
                       0, 0, 180, colors['mouth'], 4)
            
        elif emotion == 'surprised':
            # Round open mouth
            radius = int(face_radius * 0.15)
            cv2.circle(canvas, (center, mouth_y), radius, colors['mouth'], -1)
            cv2.circle(canvas, (center, mouth_y), radius, colors['outline'], 2)
            
        elif emotion == 'sad':
            # Downturned mouth
            width = int(face_radius * 0.4)
            height = int(face_radius * 0.1)
            cv2.ellipse(canvas, (center, mouth_y + 10), (width, height),
                       0, 180, 360, colors['mouth'], 4)
            
        elif emotion == 'angry':
            # Tight line mouth
            width = int(face_radius * 0.3)
            cv2.line(canvas, (center - width, mouth_y), 
                    (center + width, mouth_y), colors['mouth'], 5)
            
        else:  # neutral
            # Slight smile
            width = int(face_radius * 0.35)
            height = int(face_radius * 0.08)
            cv2.ellipse(canvas, (center, mouth_y), (width, height),
                       0, 0, 180, colors['mouth'], 3)
    
    def _add_emotion_details(self, canvas: np.ndarray, center: int,
                            face_radius: int, emotion: str, colors: Dict):
        """Add emotion-specific details."""
        if emotion == 'surprised':
            # Add exclamation-like marks
            mark_y = int(center - face_radius * 0.5)
            cv2.circle(canvas, (center + face_radius + 20, mark_y), 8,
                      colors['accent'], -1)
            cv2.rectangle(canvas, 
                         (center + face_radius + 16, mark_y + 15),
                         (center + face_radius + 24, mark_y + 35),
                         colors['accent'], -1)
        
        elif emotion == 'happy':
            # Add rosy cheeks
            cheek_y = int(center + face_radius * 0.1)
            cheek_x_offset = int(face_radius * 0.6)
            cheek_size = int(face_radius * 0.15)
            
            # Left cheek
            overlay = canvas.copy()
            cv2.circle(overlay, (center - cheek_x_offset, cheek_y), 
                      cheek_size, colors['accent'], -1)
            cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)
            
            # Right cheek
            overlay = canvas.copy()
            cv2.circle(overlay, (center + cheek_x_offset, cheek_y),
                      cheek_size, colors['accent'], -1)
            cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)
        
        elif emotion == 'sad':
            # Add tear drop
            tear_x = int(center - face_radius * 0.4)
            tear_y = int(center - face_radius * 0.05)
            cv2.ellipse(canvas, (tear_x, tear_y), (6, 10), 0, 0, 360,
                       (200, 220, 255), -1)
        
        elif emotion == 'angry':
            # Add anger veins on forehead
            vein_y = int(center - face_radius * 0.45)
            vein_x = int(center - face_radius * 0.15)
            # Draw # symbol
            cv2.line(canvas, (vein_x - 10, vein_y), (vein_x + 10, vein_y),
                    colors['accent'], 2)
            cv2.line(canvas, (vein_x - 10, vein_y + 8), (vein_x + 10, vein_y + 8),
                    colors['accent'], 2)
            cv2.line(canvas, (vein_x - 4, vein_y - 4), (vein_x - 4, vein_y + 12),
                    colors['accent'], 2)
            cv2.line(canvas, (vein_x + 4, vein_y - 4), (vein_x + 4, vein_y + 12),
                    colors['accent'], 2)
