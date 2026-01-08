"""
Face Botox - Main Integration Module
Combines forehead, eye corner, and smile line wrinkle removal.

Integration rules:
- All module imports are explicit (no wildcards)
- Each module operates only on its own region via binary mask
- No shared state between modules
- Processing order: forehead -> eyes -> lips
"""

import cv2
import numpy as np
import os
import sys

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fh_botox import fh_process_forehead
from eye_wrinkle_remover import eye_remove_wrinkles
from lip_detector import MouthLipDetector


def apply_masked_result(original, modified, mask):
    """
    Apply modified region to original image using binary mask.
    
    Args:
        original: Original image (BGR)
        modified: Modified image (BGR)
        mask: Binary mask (255 = use modified, 0 = use original)
    
    Returns:
        Blended image
    """
    if mask is None or np.sum(mask > 0) == 0:
        return original
    
    mask_float = mask.astype(np.float32) / 255.0
    mask_3ch = np.stack([mask_float, mask_float, mask_float], axis=2)
    
    result = (modified.astype(np.float32) * mask_3ch + 
              original.astype(np.float32) * (1 - mask_3ch))
    return result.astype(np.uint8)


def process_face_botox(image_path, output_path, intensity=0.5, debug=False):
    """
    Main processing function that applies all botox modules.
    
    Args:
        image_path: Path to input image
        output_path: Path to save output image
        intensity: Smoothing intensity (0.0 to 1.0)
        debug: If True, save debug visualization
    
    Returns:
        True if successful, False otherwise
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image: {image_path}")
        return False
    
    print(f"Processing: {image_path}")
    print(f"Intensity: {intensity}")
    
    # Store original for debug
    original = image.copy()
    
    # ============================================================
    # STEP 1: FOREHEAD MODULE
    # ============================================================
    print("\n[1/3] Applying Forehead & Glabella Botox...")
    fh_result, fh_mask = fh_process_forehead(image, fh_intensity=intensity)
    image = apply_masked_result(image, fh_result, fh_mask)
    print(f"      Forehead mask area: {np.sum(fh_mask > 0)} pixels")
    
    # ============================================================
    # STEP 2: EYE WRINKLE MODULE
    # ============================================================
    print("\n[2/3] Applying Eye Wrinkle Removal...")
    eye_result, eye_mask = eye_remove_wrinkles(image)
    image = apply_masked_result(image, eye_result, eye_mask)
    print(f"      Eye mask area: {np.sum(eye_mask > 0)} pixels")
    
    # ============================================================
    # STEP 3: LIP/SMILE LINES MODULE (using detector.py)
    # ============================================================
    print("\n[3/3] Applying Smile Line Removal...")
    lip_detector = MouthLipDetector()
    
    # Detect wrinkles using advanced method
    lip_results = lip_detector.detect(image, method='advanced')
    
    # Create wrinkle mask from results
    lip_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    if lip_results.get('wrinkle_contours'):
        for lip_wrinkle_group in lip_results['wrinkle_contours']:
            for lip_contour in lip_wrinkle_group:
                cv2.fillPoly(lip_mask, [lip_contour], 255)
    
    # Remove wrinkles if any detected
    if np.sum(lip_mask > 0) > 0:
        lip_result = lip_detector.remove_wrinkles(image, lip_results, method='combined', strength=intensity)
        image = apply_masked_result(image, lip_result, lip_mask)
    
    print(f"      Lip/Smile mask area: {np.sum(lip_mask > 0)} pixels")
    
    # ============================================================
    # SAVE RESULTS
    # ============================================================
    cv2.imwrite(output_path, image)
    print(f"\n✓ Output saved: {output_path}")
    
    # Debug visualization
    if debug:
        debug_image = original.copy()
        
        # Draw region boundaries
        # Forehead - Green
        fh_contours, _ = cv2.findContours(fh_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(debug_image, fh_contours, -1, (0, 255, 0), 2)
        
        # Eye - Blue
        eye_contours, _ = cv2.findContours(eye_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(debug_image, eye_contours, -1, (255, 0, 0), 2)
        
        # Lip - Red
        lip_contours, _ = cv2.findContours(lip_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(debug_image, lip_contours, -1, (0, 0, 255), 2)
        
        # Add legend
        cv2.putText(debug_image, "Green: Forehead", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(debug_image, "Blue: Eye Corners", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(debug_image, "Red: Smile Lines", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        debug_path = output_path.replace('.jpg', '_debug.jpg').replace('.jpeg', '_debug.jpeg').replace('.png', '_debug.png')
        cv2.imwrite(debug_path, debug_image)
        print(f"✓ Debug saved: {debug_path}")
    
    return True


def main():
    """Command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Face Botox - Wrinkle removal for forehead, eye corners, and smile lines"
    )
    parser.add_argument("input", help="Path to input image")
    parser.add_argument("output", help="Path to save output image")
    parser.add_argument("--intensity", type=float, default=0.8, 
                       help="Smoothing intensity (0.0-1.0, default: 0.8)")
    parser.add_argument("--debug", action="store_true",
                       help="Save debug visualization with region boundaries")
    
    args = parser.parse_args()
    
    success = process_face_botox(
        args.input, 
        args.output, 
        intensity=args.intensity,
        debug=args.debug
    )
    
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
