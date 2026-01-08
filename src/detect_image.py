"""
Example script to detect mouth/lip contours in a static image.
Supports wrinkle detection and removal.

Usage: 
  Detection only: python detect_image.py <image_path> [output_path] [method]
  With removal:   python detect_image.py <image_path> [output_path] advanced --remove [strength]
"""

import cv2
import sys
from lip_detector import MouthLipDetector

def detect_in_image(image_path, output_path=None, method='combined', remove_wrinkles=False, strength=0.7):
    """
    Detect mouth/lip contours in an image file.
    Optionally remove detected wrinkles.
    
    Args:
        image_path: Path to input image
        output_path: Path to save output image (optional)
        method: Detection method ('edge', 'color', 'combined', or 'advanced')
        remove_wrinkles: If True, remove detected wrinkles (requires method='advanced')
        strength: Wrinkle removal strength (0.0 to 1.0)
    """
    # Read image
    frame = cv2.imread(image_path)
    
    if frame is None:
        print(f"Error: Could not read image from {image_path}")
        return
    
    print(f"Processing image: {image_path}")
    print(f"Image size: {frame.shape[1]}x{frame.shape[0]}")
    
    # Initialize detector
    print("Initializing detector...")
    detector = MouthLipDetector()
    
    # Force advanced method if wrinkle removal is requested
    if remove_wrinkles and method != 'advanced':
        print("Note: Wrinkle removal requires 'advanced' method. Switching to advanced...")
        method = 'advanced'
    
    # Detect faces and mouth/lip contours
    print(f"Detecting using '{method}' method...")
    results = detector.detect(frame, method=method)
    
    # Print results
    print(f"\nDetection Results:")
    print(f"  Faces detected: {len(results['faces'])}")
    print(f"  Mouth regions found: {len(results['mouth_rois'])}")
    print(f"  Lip contour groups: {len(results['lip_contours'])}")
    print(f"  Mouth corner pairs: {len(results['mouth_corners'])}")
    
    # Show wrinkle detection results if using advanced method
    if method == 'advanced':
        if 'wrinkle_contours' in results and results['wrinkle_contours']:
            total_wrinkles = sum(len(wg) for wg in results['wrinkle_contours'])
            print(f"  Wrinkle contour groups: {len(results['wrinkle_contours'])}")
            print(f"  Total wrinkle contours: {total_wrinkles}")
        else:
            print(f"  Wrinkle contours: 0 (none detected)")
    
    # Determine output frame
    if remove_wrinkles and results.get('wrinkle_contours'):
        # Remove wrinkles from the image
        print(f"\nRemoving wrinkles (strength={strength})...")
        output_frame = detector.remove_wrinkles(frame, results, method='combined', strength=strength)
        print("Wrinkle removal complete!")
    else:
        # Just draw detection results
        output_frame = detector.draw_results(frame, results)
        
        # Add information text
        info_text = [
            f"Method: {method}",
            f"Faces: {len(results['faces'])}",
            f"Mouths: {len(results['mouth_rois'])}"
        ]
        
        y_offset = 25
        for i, text in enumerate(info_text):
            cv2.putText(output_frame, text, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Save or display
    if output_path:
        cv2.imwrite(output_path, output_frame)
        print(f"\nOutput saved to: {output_path}")
    else:
        print("\nDisplaying result (press any key to close)...")
        cv2.imshow("Mouth/Lip Detection Result", output_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main():
    if len(sys.argv) < 2:
        print("Usage: python detect_image.py <image_path> [output_path] [method] [--remove] [strength]")
        print("\nArguments:")
        print("  image_path:  Path to input image")
        print("  output_path: (Optional) Path to save output image")
        print("  method:      (Optional) Detection method:")
        print("               - 'edge': Edge detection only")
        print("               - 'color': Color segmentation only")
        print("               - 'combined': Both edge and color (default)")
        print("               - 'advanced': Full detection with wrinkles")
        print("  --remove:    (Optional) Remove detected wrinkles")
        print("  strength:    (Optional) Wrinkle removal strength 0.0-1.0 (default: 0.7)")
        print("\nExamples:")
        print("  # Detect only:")
        print("  python detect_image.py face.jpg output.jpg combined")
        print("")
        print("  # Detect and visualize wrinkles:")
        print("  python detect_image.py face.jpg output.jpg advanced")
        print("")
        print("  # Detect and remove wrinkles:")
        print("  python detect_image.py face.jpg output.jpg advanced --remove 0.7")
        return
    
    image_path = sys.argv[1]
    output_path = None
    method = 'combined'
    remove_wrinkles = False
    strength = 0.7
    
    # Parse arguments
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == '--remove':
            remove_wrinkles = True
        elif arg in ['edge', 'color', 'combined', 'advanced']:
            method = arg
        elif arg.replace('.', '').isdigit():
            # Could be output path or strength
            try:
                val = float(arg)
                if 0 <= val <= 1:
                    strength = val
                else:
                    output_path = arg
            except:
                output_path = arg
        else:
            # Assume it's output path
            if output_path is None:
                output_path = arg
        i += 1
    
    detect_in_image(image_path, output_path, method, remove_wrinkles, strength)

if __name__ == "__main__":
    main()

