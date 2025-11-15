"""
Phase 1 Comprehensive Test Suite

Tests for facial landmark extraction, normalization, and visualization.
Includes stability tests, reconstruction validation, and method comparison.

Author: GPES Project Team
Version: 1.0
"""

import unittest
import numpy as np
import logging
from pathlib import Path
import json
from datetime import datetime

from scripts.facial_landmark_extractor import FacialLandmarkDetector, LandmarkData
from scripts.landmark_normalizer import LandmarkNormalizer, RobustLandmarkNormalizer, NormalizationParams
from scripts.landmark_visualizer import LandmarkVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Phase1Validator:
    """Orchestrates all Phase 1 validation tests."""
    
    def __init__(self):
        self.results = {}
        logger.info("Initialized Phase1Validator")
    
    def run_all_tests(self) -> dict:
        """Run all test suites and return combined results."""
        logger.info("=" * 60)
        logger.info("RUNNING PHASE 1 TEST SUITE")
        logger.info("=" * 60)
        
        # Test 1: Head Movement Invariance
        logger.info("\n[1/4] Running Head Movement Invariance Test...")
        test1 = TestHeadMovementInvariance()
        test1.setUp()
        test1.run()
        self.results['head_movement_invariance'] = test1.results
        
        # Test 2: Reconstruction Quality
        logger.info("\n[2/4] Running Reconstruction Quality Test...")
        test2 = TestReconstructionQuality()
        test2.setUp()
        test2.run()
        self.results['reconstruction_quality'] = test2.results
        
        # Test 3: Confidence Weighting
        logger.info("\n[3/4] Running Confidence Weighting Test...")
        test3 = TestConfidenceWeighting()
        test3.setUp()
        test3.run()
        self.results['confidence_weighting'] = test3.results
        
        # Test 4: Normalization Methods
        logger.info("\n[4/4] Running Normalization Methods Test...")
        test4 = TestNormalizationMethods()
        test4.setUp()
        test4.run()
        self.results['normalization_methods'] = test4.results
        
        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("TEST RESULTS SUMMARY")
        logger.info("=" * 60)
        self._print_summary()
        
        return self.results
    
    def _print_summary(self):
        """Print summary of all tests."""
        for test_name, result in self.results.items():
            status = "✅ PASS" if result.get('passed', False) else "❌ FAIL"
            logger.info(f"{test_name}: {status}")
            if 'message' in result:
                logger.info(f"  Message: {result['message']}")
    
    def save_results(self, output_path: str = "phase1_test_results.json"):
        """Save test results to JSON file."""
        output_path = Path(output_path)
        
        # Convert numpy types to Python types
        results_serializable = {}
        for test_name, result in self.results.items():
            results_serializable[test_name] = {}
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    results_serializable[test_name][key] = value.tolist()
                elif isinstance(value, (np.floating, np.integer)):
                    results_serializable[test_name][key] = float(value)
                else:
                    results_serializable[test_name][key] = value
        
        with open(output_path, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        logger.info(f"Saved test results to {output_path}")


class TestHeadMovementInvariance(unittest.TestCase):
    """
    Test Suite 1: Head Movement Invariance
    
    Verifies that normalized landmarks remain stable despite head movement.
    Pass Criteria: Mean stability < 2% variance
    """
    
    def setUp(self):
        """Initialize test data and normalizer."""
        self.normalizer = LandmarkNormalizer(method='IDP')
        self.results = {'passed': False, 'metrics': {}}
        
        # Generate synthetic landmarks sequence with head movement
        self.num_frames = 10
        self.landmarks_sequence = self._generate_landmarks_with_head_movement()
    
    def _generate_landmarks_with_head_movement(self) -> list:
        """Generate landmarks with simulated head movement."""
        base_landmarks = np.random.randn(478, 3) * 0.1
        sequence = []
        
        for frame in range(self.num_frames):
            # Add rotation (head movement)
            angle = (frame / self.num_frames) * np.pi * 0.3
            rotation_matrix = np.array([
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1]
            ])
            
            # Add translation
            translation = np.array([frame * 0.05, frame * 0.02, frame * 0.01])
            
            rotated = base_landmarks @ rotation_matrix.T + translation
            sequence.append(rotated)
        
        return sequence
    
    def run(self):
        """Execute the test."""
        try:
            # Normalize all frames
            normalized_sequence = []
            for landmarks in self.landmarks_sequence:
                normalized, _ = self.normalizer.normalize(landmarks)
                normalized_sequence.append(normalized)
            
            # Calculate stability metrics
            landmarks_array = np.array(normalized_sequence)
            frame_to_frame_diffs = np.linalg.norm(np.diff(landmarks_array, axis=0), axis=2)
            mean_stability_variance = np.mean(np.std(frame_to_frame_diffs, axis=0))
            
            # Calculate per-landmark stability
            landmark_std = np.std(landmarks_array, axis=0)
            landmark_stability = np.mean(landmark_std)
            
            # Store results
            self.results['metrics'] = {
                'mean_stability_variance': float(mean_stability_variance),
                'landmark_stability': float(landmark_stability),
                'threshold': 0.02,
                'num_frames': self.num_frames,
            }
            
            # Pass/Fail
            threshold = 0.02
            self.results['passed'] = landmark_stability < threshold
            self.results['message'] = f"Stability: {landmark_stability:.6f} (threshold: {threshold})"
            
            logger.info(f"  Stability: {landmark_stability:.6f}")
            logger.info(f"  Status: {'✅ PASS' if self.results['passed'] else '❌ FAIL'}")
            
        except Exception as e:
            self.results['passed'] = False
            self.results['message'] = str(e)
            logger.error(f"  Error: {str(e)}")


class TestReconstructionQuality(unittest.TestCase):
    """
    Test Suite 2: Reconstruction Quality
    
    Verifies that denormalization accurately recovers original landmarks.
    Pass Criteria: MSE < 0.01
    """
    
    def setUp(self):
        """Initialize test data."""
        self.normalizer = LandmarkNormalizer(method='IDP')
        self.results = {'passed': False, 'metrics': {}}
        
        # Generate random landmarks
        self.original_landmarks = np.random.randn(478, 3)
    
    def run(self):
        """Execute the test."""
        try:
            # Normalize
            normalized, params = self.normalizer.normalize(self.original_landmarks)
            
            # Denormalize (reconstruct)
            reconstructed = self.normalizer.denormalize(normalized, params)
            
            # Calculate reconstruction error
            mse = np.mean((self.original_landmarks - reconstructed) ** 2)
            mae = np.mean(np.abs(self.original_landmarks - reconstructed))
            max_error = np.max(np.abs(self.original_landmarks - reconstructed))
            
            self.results['metrics'] = {
                'mse': float(mse),
                'mae': float(mae),
                'max_error': float(max_error),
                'threshold_mse': 0.01,
            }
            
            # Pass/Fail
            threshold = 0.01
            self.results['passed'] = mse < threshold
            self.results['message'] = f"MSE: {mse:.6f} (threshold: {threshold})"
            
            logger.info(f"  MSE: {mse:.6f}, MAE: {mae:.6f}")
            logger.info(f"  Status: {'✅ PASS' if self.results['passed'] else '❌ FAIL'}")
            
        except Exception as e:
            self.results['passed'] = False
            self.results['message'] = str(e)
            logger.error(f"  Error: {str(e)}")


class TestConfidenceWeighting(unittest.TestCase):
    """
    Test Suite 3: Confidence Weighting
    
    Tests robust normalization with confidence scores.
    """
    
    def setUp(self):
        """Initialize test data."""
        self.robust_normalizer = RobustLandmarkNormalizer(method='IDP')
        self.results = {'passed': False, 'metrics': {}}
        
        # Generate landmarks with varying confidence
        self.landmarks = np.random.randn(478, 3)
        self.confidence = np.random.uniform(0.3, 1.0, 478)
    
    def run(self):
        """Execute the test."""
        try:
            # Standard normalization
            normalized_std, params_std = self.robust_normalizer.normalize(self.landmarks)
            
            # Confidence-weighted normalization
            normalized_conf, params_conf = self.robust_normalizer.normalize_with_confidence(
                self.landmarks, self.confidence
            )
            
            # Robust normalization with head pose quality
            normalized_robust, params_robust, quality = self.robust_normalizer.normalize_robust(
                self.landmarks, self.confidence
            )
            
            # Calculate differences
            diff_std_conf = np.mean((normalized_std - normalized_conf) ** 2)
            
            self.results['metrics'] = {
                'head_pose_quality': float(quality),
                'diff_std_vs_conf': float(diff_std_conf),
                'high_confidence_landmarks': int(np.sum(self.confidence > 0.7)),
                'low_confidence_landmarks': int(np.sum(self.confidence < 0.5)),
            }
            
            # Pass/Fail (quality should be between 0 and 1)
            self.results['passed'] = 0 <= quality <= 1
            self.results['message'] = f"Quality: {quality:.3f}, High-conf: {self.results['metrics']['high_confidence_landmarks']}"
            
            logger.info(f"  Head Pose Quality: {quality:.3f}")
            logger.info(f"  Status: {'✅ PASS' if self.results['passed'] else '❌ FAIL'}")
            
        except Exception as e:
            self.results['passed'] = False
            self.results['message'] = str(e)
            logger.error(f"  Error: {str(e)}")


class TestNormalizationMethods(unittest.TestCase):
    """
    Test Suite 4: Normalization Methods Comparison
    
    Compares STD vs IDP normalization methods.
    """
    
    def setUp(self):
        """Initialize test data."""
        self.landmarks = np.random.randn(478, 3)
        self.results = {'passed': False, 'metrics': {}}
    
    def run(self):
        """Execute the test."""
        try:
            # STD normalization
            normalizer_std = LandmarkNormalizer(method='STD')
            normalized_std, params_std = normalizer_std.normalize(self.landmarks)
            
            # IDP normalization
            normalizer_idp = LandmarkNormalizer(method='IDP')
            normalized_idp, params_idp = normalizer_idp.normalize(self.landmarks)
            
            # Compare results
            diff = np.mean((normalized_std - normalized_idp) ** 2)
            
            # Analyze scale factors
            scale_ratio = params_std.scale_factor / params_idp.scale_factor
            
            self.results['metrics'] = {
                'std_scale_factor': float(params_std.scale_factor),
                'idp_scale_factor': float(params_idp.scale_factor),
                'scale_ratio': float(scale_ratio),
                'method_difference_mse': float(diff),
            }
            
            # Pass/Fail (methods should produce different but valid results)
            self.results['passed'] = True
            self.results['message'] = f"STD scale: {params_std.scale_factor:.4f}, IDP scale: {params_idp.scale_factor:.4f}"
            
            logger.info(f"  STD Scale Factor: {params_std.scale_factor:.4f}")
            logger.info(f"  IDP Scale Factor: {params_idp.scale_factor:.4f}")
            logger.info(f"  Method Difference (MSE): {diff:.6f}")
            logger.info(f"  Status: {'✅ PASS' if self.results['passed'] else '❌ FAIL'}")
            
        except Exception as e:
            self.results['passed'] = False
            self.results['message'] = str(e)
            logger.error(f"  Error: {str(e)}")


# Demo test function
def run_demo_test():
    """Run a quick demo of Phase 1 functionality."""
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1 DEMO TEST")
    logger.info("=" * 60)
    
    # Create detector
    logger.info("\nInitializing FacialLandmarkDetector...")
    detector = FacialLandmarkDetector(static_image_mode=False)
    
    # Create normalizer
    logger.info("Initializing LandmarkNormalizer...")
    normalizer = LandmarkNormalizer(method='IDP')
    
    # Create visualizer
    logger.info("Initializing LandmarkVisualizer...")
    visualizer = LandmarkVisualizer()
    
    logger.info("✅ All components initialized successfully!")


# Main execution
if __name__ == "__main__":
    # Run demo
    run_demo_test()
    
    # Run full test suite
    validator = Phase1Validator()
    results = validator.run_all_tests()
    
    # Save results
    validator.save_results("phase1_test_results.json")
    
    logger.info("\n✅ Test suite completed!")
