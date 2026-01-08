import cv2
import numpy as np
import os

class MouthLipDetector:
    """
    Face and mouth/lip contour detection using traditional OpenCV methods (no AI).
    Uses Haar cascades for face detection and edge detection + contour analysis for lip detection.
    """
    
    def __init__(self, cascade_path=None):
        """
        Initialize the detector with Haar cascade for face detection.
        
        Args:
            cascade_path: Path to Haar cascade XML file. If None, uses default OpenCV face cascade.
        """
        self.face_cascade = None
        
        if cascade_path is None:
            # First try the standard OpenCV data path (most reliable)
            try:
                cascade_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(cascade_file)
                if not self.face_cascade.empty():
                    print(f"Successfully loaded cascade from: {cascade_file}")
                    return
            except Exception as e:
                print(f"Could not load from cv2.data.haarcascades: {e}")
            
            # Try alternative paths if the standard one didn't work
            alternative_paths = [
                os.path.join(os.path.dirname(cv2.__file__), 'data', 'haarcascades', 'haarcascade_frontalface_default.xml'),
                '/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml',
                '/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml',
            ]
            
            for path in alternative_paths:
                if os.path.exists(path):
                    self.face_cascade = cv2.CascadeClassifier(path)
                    if not self.face_cascade.empty():
                        print(f"Successfully loaded cascade from: {path}")
                        return
        else:
            # Use provided path
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Final check
        if self.face_cascade is None or self.face_cascade.empty():
            raise ValueError("Failed to load face cascade. Please ensure OpenCV is properly installed with haarcascades data.")
    
    def detect_face(self, frame, scale_factor=1.1, min_neighbors=5):
        """
        Detect face in the frame using Haar cascade.
        
        Args:
            frame: Input frame (BGR image)
            scale_factor: Parameter specifying how much the image size is reduced at each scale
            min_neighbors: Minimum number of neighbors each candidate rectangle should have
        
        Returns:
            List of detected face rectangles [(x, y, w, h), ...]
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        return faces
    
    def get_largest_face(self, faces):
        """
        Select the largest face from multiple detected faces.
        Uses face area (width * height) to determine size.
        
        Args:
            faces: List of face rectangles [(x, y, w, h), ...]
        
        Returns:
            Largest face rectangle (x, y, w, h) or None if empty
        """
        if len(faces) == 0:
            return None
        
        if len(faces) == 1:
            return faces[0]
        
        # Find face with largest area
        largest_face = max(faces, key=lambda face: face[2] * face[3])  # w * h
        return largest_face
    
    def get_mouth_roi(self, face_rect, frame_shape):
        """
        Calculate mouth region of interest based on face rectangle.
        Mouth is located in the lower 70%-100% of the face, below the nose area.
        
        Args:
            face_rect: Face rectangle (x, y, w, h)
            frame_shape: Shape of the frame (height, width, channels)
        
        Returns:
            Tuple (roi_x, roi_y, roi_w, roi_h) or None if invalid
        """
        x, y, w, h = face_rect
        
        # Mouth is in the lower part of the face: 70%-100%
        # This ensures we capture the entire mouth/lip area at the bottom of the face
        mouth_y_offset = int(h * 0.70)  # Start from 70% down the face
        mouth_height = h - mouth_y_offset  # Cover from 70% to 100% (rest of face)
        
        # Horizontal positioning: centered with margins
        roi_x = x + int(w * 0.15)       # Leave 15% margin on each side
        roi_y = y + mouth_y_offset
        roi_w = int(w * 0.7)            # 70% of face width (centered)
        roi_h = min(mouth_height, frame_shape[0] - roi_y)  # Ensure within frame
        
        # Adjust if ROI would go outside frame boundaries
        if roi_y + roi_h > frame_shape[0]:
            roi_h = frame_shape[0] - roi_y
        
        if roi_h < 10:  # Too small to be useful
            return None
        
        # Validate ROI bounds
        if roi_x < 0 or roi_y < 0 or roi_x + roi_w > frame_shape[1]:
            # Adjust ROI to fit within frame
            if roi_x < 0:
                roi_w += roi_x
                roi_x = 0
            if roi_x + roi_w > frame_shape[1]:
                roi_w = frame_shape[1] - roi_x
            if roi_y < 0:
                roi_h += roi_y
                roi_y = 0
        
        if roi_w < 10 or roi_h < 10:  # Too small
            return None
        
        return (roi_x, roi_y, roi_w, roi_h)
    
    def enhance_mouth_region(self, mouth_roi):
        """
        Enhance the mouth region for better edge detection.
        Applies CLAHE to make smooth lip-to-skin transitions harsher.
        
        Args:
            mouth_roi: Mouth region image (BGR)
        
        Returns:
            Enhanced grayscale image with harsh transitions
        """
        gray = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE with higher clip limit to make transitions harsher
        # This artificially enhances the contrast between lips and skin
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))  # Increased from 2.0 to 3.0
        enhanced = clahe.apply(gray)
        
        # Apply CLAHE again for even harsher transitions (double pass)
        clahe2 = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))  # Smaller tiles for local contrast
        enhanced = clahe2.apply(enhanced)
        
        # Minimal noise reduction to preserve enhanced edges
        # Using weaker bilateral filter to maintain edge sharpness
        denoised = cv2.bilateralFilter(enhanced, 5, 50, 50)  # Reduced from (9, 75, 75)
        
        return denoised
    
    def refine_with_grabcut(self, mouth_roi, initial_mask):
        """
        Refine lip segmentation using GrabCut-like algorithm.
        Uses the initial mask as a starting point and refines it.
        
        Args:
            mouth_roi: Mouth region image (BGR)
            initial_mask: Binary mask as starting point
        
        Returns:
            Refined binary mask
        """
        if mouth_roi.size == 0 or initial_mask.size == 0:
            return initial_mask
        
        h, w = mouth_roi.shape[:2]
        
        # Create mask for GrabCut (must be single channel, uint8)
        # Values: 0=bg, 1=fg, 2=probable_bg, 3=probable_fg
        grabcut_mask = np.zeros((h, w), np.uint8)
        
        # Convert initial mask to GrabCut mask format
        # Dilate probable foreground (initial mask)
        kernel = np.ones((5, 5), np.uint8)
        dilated_fg = cv2.dilate(initial_mask, kernel, iterations=2)
        grabcut_mask[dilated_fg > 0] = cv2.GC_PR_FGD  # Probable foreground
        
        # Erode for sure foreground
        eroded_fg = cv2.erode(initial_mask, kernel, iterations=2)
        grabcut_mask[eroded_fg > 0] = cv2.GC_FGD  # Sure foreground
        
        # Background is everything else
        grabcut_mask[initial_mask == 0] = cv2.GC_BGD  # Background
        
        # Create bounding rectangle from initial mask
        contours, _ = cv2.findContours(initial_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w_rect, h_rect = cv2.boundingRect(max(contours, key=cv2.contourArea))
            rect = (x, y, w_rect, h_rect)
        else:
            rect = (5, 5, w-10, h-10)
        
        # Initialize background and foreground models
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        try:
            # Apply GrabCut (just a few iterations for speed)
            cv2.grabCut(mouth_roi, grabcut_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            
            # Create final mask (0 and 2 -> background, 1 and 3 -> foreground)
            refined_mask = np.where((grabcut_mask == 2) | (grabcut_mask == 0), 0, 255).astype('uint8')
            
            return refined_mask
        except:
            # If GrabCut fails, return original mask
            return initial_mask
    
    def detect_lip_contours_edge(self, mouth_roi_gray):
        """
        Detect lip contours using edge detection and contour analysis.
        Uses multiple edge detection methods for better accuracy.
        
        Args:
            mouth_roi_gray: Grayscale mouth region image
        
        Returns:
            List of contours that likely represent lips
        """
        # Use Bilateral Filter instead of Gaussian blur
        # Bilateral filter smooths skin texture while preserving sharp lip edges
        filtered = cv2.bilateralFilter(mouth_roi_gray, 9, 75, 75)
        
        # Method 1: Gradient-based edge detection (Sobel/Scharr)
        # Sobel operators for better edge detection
        sobel_x = cv2.Sobel(filtered, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(filtered, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        gradient_magnitude = np.uint8(255 * gradient_magnitude / gradient_magnitude.max())
        
        # Scharr operator (more accurate than Sobel)
        scharr_x = cv2.Scharr(filtered, cv2.CV_64F, 1, 0)
        scharr_y = cv2.Scharr(filtered, cv2.CV_64F, 0, 1)
        scharr_magnitude = np.sqrt(scharr_x**2 + scharr_y**2)
        scharr_magnitude = np.uint8(255 * scharr_magnitude / scharr_magnitude.max())
        
        # Combine gradient methods
        combined_gradient = cv2.addWeighted(gradient_magnitude, 0.5, scharr_magnitude, 0.5, 0)
        
        # Method 2: Canny edge detection with adaptive thresholds (relaxed for sensitivity)
        sigma = 0.5  # Increased sigma for more sensitivity
        median_val = np.median(filtered)
        lower_threshold = int(max(0, (1.0 - sigma) * median_val))
        upper_threshold = int(min(255, (1.0 + sigma) * median_val))
        
        # Ensure minimum threshold separation (relaxed)
        if upper_threshold - lower_threshold < 10:  # Reduced from 20 to 10
            lower_threshold = max(0, median_val - 10)  # Reduced from 20 to 10
            upper_threshold = min(255, median_val + 10)  # Reduced from 20 to 10
        
        # Use more sensitive thresholds
        lower_threshold = max(5, lower_threshold // 2)  # Halve the threshold for sensitivity
        upper_threshold = min(255, lower_threshold * 3)  # 3:1 ratio is standard
        
        canny_edges = cv2.Canny(filtered, lower_threshold, upper_threshold)
        
        # Multi-scale edge detection
        scales = [1, 1.5, 0.75]
        multi_scale_edges = np.zeros_like(filtered)
        
        for scale in scales:
            if scale != 1.0:
                scaled = cv2.resize(filtered, None, fx=scale, fy=scale)
                scaled_canny = cv2.Canny(scaled, lower_threshold, upper_threshold)
                scaled_canny = cv2.resize(scaled_canny, (filtered.shape[1], filtered.shape[0]))
            else:
                scaled_canny = canny_edges
            multi_scale_edges = cv2.bitwise_or(multi_scale_edges, scaled_canny)
        
        # Combine all edge detection methods
        edges = cv2.addWeighted(canny_edges, 0.4, combined_gradient, 0.3, 0)
        edges = cv2.addWeighted(edges, 0.7, multi_scale_edges, 0.3, 0)
        
        # Threshold the combined edges (lowered from 50 to 20 for more sensitivity)
        _, edges = cv2.threshold(edges, 20, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations to connect broken lines before finding contours
        # Use elliptical kernel for better connection of curved lip edges
        # First: CLOSE with larger kernel to bridge gaps between broken lip segments
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        
        # Second: DILATE to thicken lines and ensure connectivity
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_DILATE, kernel_dilate, iterations=1)
        
        # Third: OPEN with small kernel to remove small noise while preserving connected edges
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_open, iterations=1)
        
        # Find contours - use tree hierarchy
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        return contours, edges
    
    def detect_lip_contours_color(self, mouth_roi):
        """
        Detect lip contours using color segmentation optimized for natural lips.
        Targets low-contrast pink/brownish colors that natural lips have.
        Uses HSV, LAB, and YCrCb color spaces.
        
        Args:
            mouth_roi: Mouth region image (BGR)
        
        Returns:
            Binary mask and contours
        """
        # Apply CLAHE first to enhance color contrast
        lab_prep = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2LAB)
        l_prep, a_prep, b_prep = cv2.split(lab_prep)
        clahe_prep = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_prep = clahe_prep.apply(l_prep)
        mouth_roi_enhanced = cv2.merge([l_prep, a_prep, b_prep])
        mouth_roi_enhanced = cv2.cvtColor(mouth_roi_enhanced, cv2.COLOR_LAB2BGR)
        
        # Method 1: HSV color space - adjusted for natural low-contrast pink/brownish lips
        hsv = cv2.cvtColor(mouth_roi_enhanced, cv2.COLOR_BGR2HSV)
        
        # Natural lips: low-contrast pink/brownish
        # Pink tones: H=0-20, lower saturation (30-100), moderate value (50-200)
        # Brownish tones: H=5-25, even lower saturation (20-80), lower value (40-150)
        # FIX 3: Refined Thresholding - Increased minimum saturation to avoid picking up skin
        # Increased from 20/15 to 40 minimum to be more selective
        # UPDATE: Relaxed back to 25 to catch pale old lips, but keeping upper bounds strict
        lower_pink1 = np.array([0, 25, 40])    # Reduced min saturation from 40 to 25
        upper_pink1 = np.array([25, 120, 220])  # Slightly wider Hue (0-25)
        
        lower_pink2 = np.array([160, 25, 40])   # Reduced min saturation from 40 to 25
        upper_pink2 = np.array([180, 120, 220])
        
        lower_brown = np.array([5, 20, 30])     # Reduced min saturation from 40 to 20
        upper_brown = np.array([30, 90, 160])   # Wider Hue (5-30)
        
        mask_pink1 = cv2.inRange(hsv, lower_pink1, upper_pink1)
        mask_pink2 = cv2.inRange(hsv, lower_pink2, upper_pink2)
        mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
        
        hsv_mask = cv2.bitwise_or(mask_pink1, mask_pink2)
        hsv_mask = cv2.bitwise_or(hsv_mask, mask_brown)
        
        # Method 2: LAB color space (better for skin/lip separation)
        # Use enhanced ROI for better contrast
        lab = cv2.cvtColor(mouth_roi_enhanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Natural lips have moderate 'a' channel values (red-green axis)
        # Apply CLAHE to 'a' channel to enhance contrast
        clahe_a = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        a_clahe = clahe_a.apply(a)
        
        # Use adaptive thresholding for natural low-contrast lips
        # Target moderate 'a' values (natural pink/brown range)
        mean_a = np.mean(a_clahe)
        std_a = np.std(a_clahe)
        
        # Lips typically have 'a' values above mean but not extreme
        lower_a = int(max(0, mean_a - 0.5 * std_a))
        upper_a = int(min(255, mean_a + 2.0 * std_a))
        
        _, a_thresh = cv2.threshold(a_clahe, lower_a, 255, cv2.THRESH_BINARY)
        
        # Also use Otsu for comparison
        _, a_otsu = cv2.threshold(a_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        lab_mask = cv2.bitwise_or(a_thresh, a_otsu)
        
        # Method 3: YCrCb color space (better for skin tone detection)
        ycrcb = cv2.cvtColor(mouth_roi_enhanced, cv2.COLOR_BGR2YCrCb)
        cr_channel = ycrcb[:, :, 1]
        
        # Apply CLAHE to Cr channel to enhance natural lip color
        clahe_cr = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        cr_clahe = clahe_cr.apply(cr_channel)
        
        # Natural lips have moderate Cr values (not too high, not too low)
        mean_cr = np.mean(cr_clahe)
        std_cr = np.std(cr_clahe)
        
        # Target moderate Cr values for natural lips
        lower_cr = int(max(0, mean_cr - 0.3 * std_cr))
        upper_cr = int(min(255, mean_cr + 1.5 * std_cr))
        
        _, cr_thresh = cv2.threshold(cr_clahe, lower_cr, 255, cv2.THRESH_BINARY)
        
        # Also use Otsu
        _, cr_otsu = cv2.threshold(cr_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        cr_thresh = cv2.bitwise_or(cr_thresh, cr_otsu)
        
        # Method 4: Grayscale adaptive threshold for dark mouth line
        # Use CLAHE-enhanced grayscale for better contrast
        gray = cv2.cvtColor(mouth_roi_enhanced, cv2.COLOR_BGR2GRAY)
        clahe_gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray_enhanced = clahe_gray.apply(gray)
        
        adaptive_thresh = cv2.adaptiveThreshold(
            gray_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Method 5: Otsu thresholding on CLAHE-enhanced grayscale
        _, otsu_thresh = cv2.threshold(gray_enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Combine all masks with weighted approach
        combined_mask = cv2.addWeighted(hsv_mask, 0.3, lab_mask, 0.4, 0)
        combined_mask = cv2.addWeighted(combined_mask, 0.7, cr_thresh, 0.3, 0)
        combined_mask = cv2.addWeighted(combined_mask, 0.8, adaptive_thresh, 0.2, 0)
        combined_mask = cv2.addWeighted(combined_mask, 0.9, otsu_thresh, 0.1, 0)
        
        # Threshold the combined mask
        _, combined_mask = cv2.threshold(combined_mask, 50, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations to connect broken lines before finding contours
        # Use elliptical kernel for better connection of curved lip boundaries
        # First: CLOSE with larger kernel to bridge gaps between broken lip segments
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        
        # Second: DILATE to thicken regions and ensure connectivity
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_DILATE, kernel_dilate, iterations=1)
        
        # Third: OPEN with small kernel to remove small noise specks while preserving connected regions
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
        
        # Additional refinement: Remove small noise
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined_mask, connectivity=8)
        min_area = (mouth_roi.shape[0] * mouth_roi.shape[1]) * 0.01  # 1% of ROI area
        refined_mask = np.zeros_like(combined_mask)
        
        for i in range(1, num_labels):  # Skip background (label 0)
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                refined_mask[labels == i] = 255
        
        combined_mask = refined_mask
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        return contours, combined_mask
    
    def calculate_curvature_score(self, contour):
        """
        Calculate curvature-based score for a contour.
        Lips typically have smooth, curved boundaries.
        
        Args:
            contour: Input contour
        
        Returns:
            Curvature score (higher = more lip-like)
        """
        if len(contour) < 3:
            return 0
        
        # Approximate contour to reduce noise
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        if len(approx) < 3:
            return 0
        
        # Calculate convexity defects (lips should have some concavity)
        hull = cv2.convexHull(contour, returnPoints=False)
        if len(hull) < 3:
            return 0
        
        defects = cv2.convexityDefects(contour, hull)
        if defects is None or len(defects) == 0:
            return 0
        
        # Calculate average defect depth (indicator of curvature)
        defect_depths = []
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            defect_depths.append(d / 256.0)  # Normalize
        
        avg_defect_depth = np.mean(defect_depths) if defect_depths else 0
        
        # Calculate circularity (lips are somewhat elliptical)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return 0
        
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        # Calculate extent (ratio of contour area to bounding box area)
        x, y, w, h = cv2.boundingRect(contour)
        extent = area / (w * h) if w * h > 0 else 0
        
        # Combined score (weights can be adjusted)
        score = (avg_defect_depth * 0.4 + circularity * 0.3 + extent * 0.3)
        
        return score
    
    def refine_contour(self, contour, roi_w, roi_h):
        """
        Refine a contour using smoothing and approximation.
        
        Args:
            contour: Input contour
            roi_w: Width of ROI
            roi_h: Height of ROI
        
        Returns:
            Refined contour
        """
        if len(contour) < 3:
            return contour
        
        # Smooth the contour using Gaussian blur on coordinates
        contour_points = contour.reshape(-1, 2).astype(np.float32)
        
        # Apply Gaussian smoothing (moving average)
        kernel_size = min(5, len(contour_points) // 4)
        if kernel_size % 2 == 0:
            kernel_size += 1
        if kernel_size >= 3:
            # Smooth x coordinates
            contour_points[:, 0] = cv2.GaussianBlur(
                contour_points[:, 0].reshape(-1, 1), (kernel_size, 1), 0
            ).flatten()
            # Smooth y coordinates
            contour_points[:, 1] = cv2.GaussianBlur(
                contour_points[:, 1].reshape(-1, 1), (kernel_size, 1), 0
            ).flatten()
        
        # Approximate contour (Douglas-Peucker algorithm)
        epsilon = 0.005 * cv2.arcLength(contour, True)
        refined = cv2.approxPolyDP(contour_points.astype(np.int32), epsilon, False)
        
        return refined.reshape(-1, 1, 2)
    
    def filter_lip_contours(self, contours, roi_w, roi_h):
        """
        Filter contours to find the most likely lip contours.
        Uses geometric constraints, curvature analysis, and contour quality.
        
        Args:
            contours: List of contours
            roi_w: Width of mouth ROI
            roi_h: Height of mouth ROI
        
        Returns:
            Filtered list of contours sorted by likelihood score
        """
        if not contours:
            return []
        
        filtered = []
        roi_area = roi_w * roi_h
        
        for contour in contours:
            # Calculate area
            area = cv2.contourArea(contour)
            
            # Filter by minimum area (relaxed to 0.1% of ROI for more sensitivity)
            min_area = roi_area * 0.001  # Reduced from 0.005 (0.5%) to 0.001 (0.1%)
            if area < min_area:
                continue
            
            # Filter by maximum area (increased to 85% of ROI)
            max_area = roi_area * 0.85  # Increased from 0.7 (70%) to 0.85 (85%)
            if area > max_area:
                continue
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Aspect ratio filter (more permissive - accepts wider range)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio < 0.5:  # Reduced from 0.8 to 0.5
                continue
            if aspect_ratio > 10.0:  # Increased from 6.0 to 10.0
                continue
            
            # Minimum size check (relaxed - smaller contours accepted)
            if w < 5 or h < 3:  # Reduced from w<10, h<5 to w<5, h<3
                continue
            
            # Position check: Lips must be roughly in the vertical center
            # Reject contours that are too low (chin) or too high (nose)
            cy = y + h // 2
            if cy < roi_h * 0.2: # Too high (top 20%)
                continue
            if cy > roi_h * 0.8: # Too low (bottom 20%)
                continue
            
            # Calculate additional quality metrics
            # 1. Solidity (ratio of contour area to convex hull area)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            # 2. Extent (ratio of contour area to bounding box area)
            extent = area / (w * h) if w * h > 0 else 0
            
            # 3. Circularity
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            # 4. Curvature score
            curvature_score = self.calculate_curvature_score(contour)
            
            # Combined likelihood score
            likelihood_score = (
                (area / roi_area) * 0.3 +  # Size importance
                extent * 0.2 +  # Compactness
                solidity * 0.2 +  # Shape regularity
                curvature_score * 0.2 +  # Curvature (lips are curved)
                min(circularity * 2, 1.0) * 0.1  # Some circularity
            )
            
            filtered.append({
                'contour': contour,
                'area': area,
                'aspect_ratio': aspect_ratio,
                'bbox': (x, y, w, h),
                'likelihood_score': likelihood_score,
                'curvature_score': curvature_score,
                'solidity': solidity
            })
        
        # Sort by likelihood score (not just area)
        filtered.sort(key=lambda x: x['likelihood_score'], reverse=True)
        
        return filtered
    
    def get_default_mouth_roi(self, frame_shape):
        """
        Get a default mouth ROI when face detection fails.
        Uses center-bottom region of the image as a fallback.
        
        Args:
            frame_shape: Shape of the frame (height, width, channels)
        
        Returns:
            Tuple (roi_x, roi_y, roi_w, roi_h)
        """
        h, w = frame_shape[:2]
        # Use center-bottom 30% of image
        roi_w = int(w * 0.4)
        roi_h = int(h * 0.3)
        roi_x = (w - roi_w) // 2
        roi_y = int(h * 0.5)  # Start from middle of image
        return (roi_x, roi_y, roi_w, roi_h)
    
    def create_lip_mask(self, mouth_roi, lip_contours, roi_w, roi_h):
        """
        Create a binary lip mask from detected lip contours.
        The mask is dilated slightly to exclude the lip area from wrinkle detection.
        
        Args:
            mouth_roi: Mouth region image (BGR)
            lip_contours: List of detected lip contours
            roi_w: Width of mouth ROI
            roi_h: Height of mouth ROI
        
        Returns:
            Binary mask (255 = lip area, 0 = non-lip area)
        """
        # Create empty mask
        lip_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        
        if lip_contours:
            # Draw all lip contours on the mask
            for contour in lip_contours:
                cv2.fillPoly(lip_mask, [contour], 255)
            
            # FIX 1: Switch Dilate to Erode - Make mask smaller than actual lips
            # Goal: Cover only the inner pink area, not the full lip boundary
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            # Reform: Switch Erode to Dilate - Make mask slightly larger to fully cover lips
            # Goal: Ensure lips are fully protected so they aren't detected as wrinkles
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            
            # UPDATE: Reduce Dilation to prevent masking wrinkles around lips
            # User reported mask is too "loose/wide"
            lip_mask = cv2.dilate(lip_mask, kernel, iterations=1) 
            
            # FIX 4: FORCED GEOMETRIC PROTECTION
            # Add a mandatory protection zone in the center of the mouth ROI
            # This covers the "lip gap" and inner lips even if detection fails
            
            # UPDATE: Shift center UPWARDS by 10% to better cover upper lip
            # The physical center of the ROI often falls on the lower lip/teeth line
            # Mask needs to be higher to protect the cupid's bow
            # UPDATE 2: User requested even more upward shift. Moving to 35%.
            # UPDATE 3: User requested shift "very slightly right" and "a bit up".
            # Shifting right by 2% of width.
            # Shifting up from 35% to 32% of height.
            center_x = roi_w // 2 + int(roi_w * 0.02)
            center_y = int(roi_h * 0.32)  # Was 0.35, now 0.32
            
            # FIX 5: REDUCED GEOMETRIC PROTECTION
            # The previous 25% was too small, but 33% was too big for "tight" requirements.
            # ROI is already centered on mouth.
            # Core Ellipse: Reduced to 50% width (0.25 radius) to avoid corners
            # Height reduced to 30% (0.15 radius) to avoid skin above/below
            core_w, core_h = int(roi_w * 0.25), int(roi_h * 0.15)  
            cv2.ellipse(lip_mask, (center_x, center_y), (core_w, core_h), 0, 0, 360, 255, -1)
            
            # FIX 2: Geometric Clamp - Force lip mask to stay in center
            # Create Safe Zone Mask (ellipse in VERY CENTER)
            # UPDATE: Tighter safe zone: 70% width (0.35 radius), 80% height (0.40 radius)
            safe_zone_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
            axes_x, axes_y = int(roi_w * 0.35), int(roi_h * 0.40)  # 70% width, 80% height
            cv2.ellipse(safe_zone_mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 255, -1)
            
            # Apply safe zone mask to physically prevent lip mask from reaching sides
            lip_mask = cv2.bitwise_and(lip_mask, safe_zone_mask)
        
        return lip_mask
    
    def detect_wrinkles(self, mouth_roi, lip_mask, debug=False):
        """
        Detect wrinkles using Adaptive Thresholding on a Blurred Image.
        This is the standard way to detect local shadows (shadow valleys).
        
        Corrected pipeline to avoid edge artifacts:
        1. Apply adaptive thresholding on full ROI (no masking yet)
        2. Apply focus mask AFTER thresholding (post-processing)
        3. Apply lip mask (post-processing)
        4. Clean up with morphological operations
        
        Args:
            mouth_roi: Mouth region image (BGR)
            lip_mask: Binary mask of lip area (255 = lip, 0 = non-lip)
            debug: If True, show intermediate processing steps
        
        Returns:
            Binary mask of detected wrinkles (255 = wrinkle, 0 = background)
        """
        # Get ROI dimensions
        roi_h, roi_w = mouth_roi.shape[:2]
        
        # DEBUG: Show original mouth ROI
        if debug:
            cv2.imshow("DEBUG - 0. Original Mouth ROI", mouth_roi)
            print("  [DEBUG] Showing Original Mouth ROI - Press any key to continue...")
            cv2.waitKey(0)
        
        # Step 1: Convert to grayscale (Do NOT mask it yet)
        gray = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2GRAY)
        
        if debug:
            cv2.imshow("DEBUG - 1. Grayscale ROI", gray)
            print("  [DEBUG] Showing Grayscale ROI - Press any key to continue...")
            cv2.waitKey(0)
        
        # Step 2: Blur
        # Apply Gaussian blur to kill pores and hair textures
        # We only want the "terrain" (the big folds)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        
        if debug:
            cv2.imshow("DEBUG - 2. Blurred Image (15x15)", blurred)
            print("  [DEBUG] Showing Blurred Image - Press any key to continue...")
            cv2.waitKey(0)
        
        # Step 3: Adaptive Thresholding (Wide Area)
        # Detects local shadows (shadow valleys) which are the wrinkles
        # Apply on FULL ROI (no masking yet) to avoid edge artifacts
        # THRESH_BINARY_INV: Dark valleys become white (we want dark areas)
        # Block size 51: Look at very large area to see the 'valley' of the fold
        block_size = 51  # Very large area (must be odd)
        C = 5  # Sensitivity constant
        
        wrinkle_mask = cv2.adaptiveThreshold(
            blurred, 
            255, 
            cv2.ADAPTIVE_THRESH_MEAN_C,  # Often better for gradients than Gaussian
            cv2.THRESH_BINARY_INV, 
            block_size, 
            C
        )
        
        if debug:
            print(f"  [DEBUG] Adaptive threshold applied - Block size: {block_size}, C: {C}")
            print(f"  [DEBUG] After adaptive threshold (raw): {np.sum(wrinkle_mask > 0)} pixels detected")
            cv2.imshow("DEBUG - 3. Adaptive Threshold (Raw)", wrinkle_mask)
            print("  [DEBUG] Showing Adaptive Threshold (Raw) - Press any key to continue...")
            cv2.waitKey(0)
        
        # Step 4: NOW Apply Masks (Post-Processing)
        # Apply masks AFTER thresholding to avoid edge artifacts
        
        # Step 4A: Create and apply Focus Mask
        # Create white ellipse mask to exclude borders (hair/cheeks)
        # WIDEN horizontally by 20% to ensure we don't cut off outer ends of smile lines
        focus_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        center_x, center_y = roi_w // 2, roi_h // 2
        # Increased horizontal axis by 20% (0.40 * 1.2 = 0.48) to capture outer smile lines
        axes_x, axes_y = int(roi_w * 0.48), int(roi_h * 0.45)
        cv2.ellipse(focus_mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 255, -1)
        
        # Apply focus mask to wrinkle mask (cuts off hair/cheeks after thresholding)
        wrinkle_mask = cv2.bitwise_and(wrinkle_mask, focus_mask)
        
        if debug:
            cv2.imshow("DEBUG - 4. Focus Mask (Elliptical)", focus_mask)
            print(f"  [DEBUG] After focus mask: {np.sum(wrinkle_mask > 0)} pixels detected")
        
        # Step 4B: Subtract lip mask from wrinkle mask (exclude lip area)
        # Invert lip mask: 0 = lip area (want to exclude), 255 = non-lip area (want to keep)
        lip_mask_inv = cv2.bitwise_not(lip_mask)
        wrinkle_mask = cv2.bitwise_and(wrinkle_mask, lip_mask_inv)
        
        if debug:
            print(f"  [DEBUG] After lip removal: {np.sum(wrinkle_mask > 0)} pixels detected")
        
        # Step 5: Clean Up - Safe Morphology
        # REMOVED MORPH_OPEN - it was deleting our thin lines!
        # Only use MORPH_CLOSE to connect broken segments
        
        # Morphological Closing - Connect broken segments
        # Use smaller kernel (5×5) to preserve thin lines
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        wrinkle_mask = cv2.morphologyEx(wrinkle_mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
        
        if debug:
            print(f"  [DEBUG] After morphological closing: {np.sum(wrinkle_mask > 0)} pixels detected")
        
        # DEBUG: Show final mask
        if debug:
            cv2.imshow("DEBUG - 5. Final Mask", wrinkle_mask)
            print("  [DEBUG] Showing Final Mask - Press any key to continue...")
            cv2.waitKey(0)
            # Also show lip mask for reference (should be small, neat ellipse in center)
            cv2.imshow("DEBUG - 6. Lip Mask (Minimal, Eroded, Clamped)", lip_mask)
            print("  [DEBUG] Showing Lip Mask - Should be small, neat ellipse in center - Press any key to continue...")
            cv2.waitKey(0)
        
        return wrinkle_mask
    
    def detect(self, frame, method='combined', use_fallback=True, refine_contours=True):
        """
        Main detection method. Detects face and mouth/lip contours.
        For 'advanced' method, also detects wrinkles and fine lines.
        
        Args:
            frame: Input frame (BGR image)
            method: Detection method - 'edge', 'color', 'combined', or 'advanced'
            use_fallback: If True, use default ROI when face detection fails
            refine_contours: If True, apply contour refinement (smoothing, approximation)
        
        Returns:
            Dictionary with detection results:
            {
                'faces': [(x, y, w, h), ...],
                'mouth_rois': [(x, y, w, h), ...],
                'lip_contours': [contours, ...],
                'mouth_corners': [(x, y), (x, y), ...],  # left and right corners
                'wrinkle_contours': [contours, ...],  # for 'advanced' method only
                'lip_mask': binary mask  # for 'advanced' method only
            }
        """
        results = {
            'faces': [],
            'mouth_rois': [],
            'lip_contours': [],
            'mouth_corners': [],
            'wrinkle_contours': [],
            'lip_mask': None
        }
        
        # Detect faces
        all_faces = self.detect_face(frame)
        using_fallback = False
        
        # Select only the largest face
        if len(all_faces) > 0:
            largest_face = self.get_largest_face(all_faces)
            results['faces'] = [largest_face]
            face_to_process = largest_face
        else:
            results['faces'] = []
            # If no faces detected and fallback enabled, use default ROI
            if use_fallback:
                default_roi = self.get_default_mouth_roi(frame.shape)
                face_to_process = default_roi  # Treat default ROI as a "face" for processing
                using_fallback = True
            else:
                return results
        
        # Process only the largest face (or default ROI if no faces detected)
        face = face_to_process
        
        # Get mouth ROI
        if using_fallback:
            # Using default ROI - it's already a mouth ROI
            mouth_roi_rect = face
        else:
            # Calculate mouth ROI from face rectangle
            mouth_roi_rect = self.get_mouth_roi(face, frame.shape)
            if mouth_roi_rect is None:
                return results
        
        roi_x, roi_y, roi_w, roi_h = mouth_roi_rect
        
        # Validate ROI size (relaxed - accept smaller ROIs)
        if roi_w < 10 or roi_h < 10:  # Reduced from 20 to 10
            return results
        
        results['mouth_rois'].append(mouth_roi_rect)
        
        # Extract mouth region
        mouth_roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
        
        if mouth_roi.size == 0:
            return results
        
        lip_contours = []
        initial_mask = None
        
        if method == 'edge' or method == 'combined' or method == 'advanced':
            # Edge-based detection
            enhanced_gray = self.enhance_mouth_region(mouth_roi)
            edge_contours, _ = self.detect_lip_contours_edge(enhanced_gray)
            lip_contours.extend(edge_contours)
        
        if method == 'color' or method == 'combined' or method == 'advanced':
            # Color-based detection
            color_contours, color_mask = self.detect_lip_contours_color(mouth_roi)
            lip_contours.extend(color_contours)
            if initial_mask is None:
                initial_mask = color_mask
        
        # Advanced method: Apply GrabCut refinement
        if method == 'advanced' and initial_mask is not None:
            try:
                refined_mask = self.refine_with_grabcut(mouth_roi, initial_mask)
                # Extract contours from refined mask
                refined_contours, _ = cv2.findContours(refined_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                lip_contours.extend(refined_contours)
            except:
                pass  # If GrabCut fails, continue with other methods
        
        # Filter and select best contours
        filtered = self.filter_lip_contours(lip_contours, roi_w, roi_h)
        
        best_contours_for_mask = []  # Store contours for mask creation (local coordinates)
        
        if filtered:
            # Get the best contour(s) - typically upper and lower lip
            best_contours = []
            max_contours = 5 if method == 'advanced' else 3
            
            for item in filtered[:max_contours]:
                contour = item['contour']
                
                # Refine contour if requested
                if refine_contours:
                    contour = self.refine_contour(contour, roi_w, roi_h)
                
                # Store for mask creation (local coordinates)
                best_contours_for_mask.append(contour)
                
                # Translate contour coordinates to global frame coordinates
                # OpenCV contours are shape (N, 1, 2), so we need to handle that
                contour_global = contour.copy()
                contour_global[:, :, 0] += roi_x  # Add x offset
                contour_global[:, :, 1] += roi_y  # Add y offset
                best_contours.append(contour_global)
            
            results['lip_contours'].append(best_contours)
            
            # Find mouth corners from the best contour (highest likelihood score)
            best_contour = filtered[0]['contour']
            
            # Refine if needed
            if refine_contours:
                best_contour = self.refine_contour(best_contour, roi_w, roi_h)
            
            # Extract x and y coordinates from contour (shape: N, 1, 2)
            xs = best_contour[:, 0, 0] + roi_x
            ys = best_contour[:, 0, 1] + roi_y
            
            left_idx = np.argmin(xs)
            right_idx = np.argmax(xs)
            
            left_corner = (int(xs[left_idx]), int(ys[left_idx]))
            right_corner = (int(xs[right_idx]), int(ys[right_idx]))
            
            results['mouth_corners'].append((left_corner, right_corner))
        
        # Advanced method: Detect wrinkles and fine lines
        if method == 'advanced':
            print("Advanced mode: Detecting wrinkles...")
            
            # Step 1: Create lip mask for exclusion
            lip_mask = self.create_lip_mask(mouth_roi, best_contours_for_mask, roi_w, roi_h)
            results['lip_mask'] = lip_mask
            print(f"  Created lip mask (area: {np.sum(lip_mask > 0)} pixels)")
            
            # Step 2-5: Detect wrinkles using Adaptive Thresholding
            wrinkle_mask = self.detect_wrinkles(mouth_roi, lip_mask, debug=False)
            print(f"  Detected wrinkle mask (area: {np.sum(wrinkle_mask > 0)} pixels)")
            
            # Extract wrinkle contours
            wrinkle_contours, _ = cv2.findContours(wrinkle_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            print(f"  Found {len(wrinkle_contours)} wrinkle contours (before filtering)")
            
            # FILTERING: Filter contours by area
            # Adaptive thresholding detects shadow valleys (wrinkles)
            # Filter out small noise while keeping detected wrinkle regions
            filtered_wrinkle_contours = []
            
            for contour in wrinkle_contours:
                # Calculate area
                area = cv2.contourArea(contour)
                
                # Filter: Keep contours with area > 200 pixels
                # This filters out small noise while keeping significant wrinkle regions
                if area > 200:
                    # Valid wrinkle contour - keep it
                    contour_global = contour.copy()
                    contour_global[:, :, 0] += roi_x
                    contour_global[:, :, 1] += roi_y
                    filtered_wrinkle_contours.append(contour_global)
                # ELSE: DISCARD (too small, likely noise)
            
            print(f"  Filtered to {len(filtered_wrinkle_contours)} wrinkle contours (after filtering)")
            print(f"  Filter criteria: area > 200 pixels")
            
            if filtered_wrinkle_contours:
                results['wrinkle_contours'].append(filtered_wrinkle_contours)
                print(f"  ✓ Wrinkles detected and added to results")
            else:
                print(f"  ✗ No wrinkles detected (all filtered out)")
        
        return results
    
    def remove_wrinkles(self, frame, results, method='combined', strength=0.7):
        """
        Remove/reduce wrinkles from the detected regions using traditional image processing.
        
        Available methods:
        - 'inpaint': Use OpenCV inpainting (TELEA or NS algorithm)
        - 'bilateral': Apply bilateral filtering to wrinkle areas
        - 'frequency': Frequency separation - reduce high frequency details
        - 'combined': Combine multiple methods for best results
        
        Args:
            frame: Original frame (BGR image)
            results: Results dictionary from detect() method with 'wrinkle_contours'
            method: Wrinkle removal method ('inpaint', 'bilateral', 'frequency', 'combined')
            strength: Strength of wrinkle removal (0.0 to 1.0)
        
        Returns:
            Frame with wrinkles removed/reduced
        """
        if not results.get('wrinkle_contours') or not results['wrinkle_contours']:
            print("  [Wrinkle Removal] No wrinkles detected to remove")
            return frame.copy()
        
        output = frame.copy()
        
        # Create wrinkle mask from detected contours
        wrinkle_mask = self._create_wrinkle_mask(frame.shape, results['wrinkle_contours'])
        
        print(f"  [Wrinkle Removal] Method: {method}, Strength: {strength}")
        print(f"  [Wrinkle Removal] Wrinkle mask area: {np.sum(wrinkle_mask > 0)} pixels")
        
        if method == 'inpaint':
            output = self._remove_wrinkles_inpaint(output, wrinkle_mask, strength)
        elif method == 'bilateral':
            output = self._remove_wrinkles_bilateral(output, wrinkle_mask, strength)
        elif method == 'frequency':
            output = self._remove_wrinkles_frequency(output, wrinkle_mask, strength)
        elif method == 'combined':
            output = self._remove_wrinkles_combined(output, wrinkle_mask, strength)
        else:
            print(f"  [Wrinkle Removal] Unknown method: {method}, using 'combined'")
            output = self._remove_wrinkles_combined(output, wrinkle_mask, strength)
        
        return output
    
    def _create_wrinkle_mask(self, frame_shape, wrinkle_contours):
        """
        Create a binary mask from wrinkle contours.
        Dilates the mask slightly to cover the full wrinkle area.
        
        Args:
            frame_shape: Shape of the frame (height, width, channels)
            wrinkle_contours: List of wrinkle contour groups
        
        Returns:
            Binary mask (255 = wrinkle area, 0 = background)
        """
        mask = np.zeros((frame_shape[0], frame_shape[1]), dtype=np.uint8)
        
        for wrinkle_group in wrinkle_contours:
            for contour in wrinkle_group:
                # Draw filled contour
                cv2.fillPoly(mask, [contour], 255)
        
        # Dilate the mask to ensure we cover the full wrinkle + surrounding area
        # This helps inpainting work better by providing more context
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        return mask
    
    def _remove_wrinkles_inpaint(self, frame, wrinkle_mask, strength=0.7):
        """
        Remove wrinkles using OpenCV inpainting.
        Fills wrinkle areas with surrounding texture using fluid dynamics simulation.
        
        Args:
            frame: Input frame (BGR)
            wrinkle_mask: Binary mask of wrinkle areas
            strength: Blending strength with original (0.0 to 1.0)
        
        Returns:
            Frame with wrinkles inpainted
        """
        # Inpainting radius - larger values look at more surrounding area
        inpaint_radius = 5
        
        # Use TELEA algorithm (Fast Marching Method) - good for texture
        inpainted_telea = cv2.inpaint(frame, wrinkle_mask, inpaint_radius, cv2.INPAINT_TELEA)
        
        # Use NS algorithm (Navier-Stokes) - good for smooth regions
        inpainted_ns = cv2.inpaint(frame, wrinkle_mask, inpaint_radius, cv2.INPAINT_NS)
        
        # Blend both inpainting results (TELEA for texture, NS for smoothness)
        inpainted = cv2.addWeighted(inpainted_telea, 0.6, inpainted_ns, 0.4, 0)
        
        # Blend with original based on strength
        # strength=1.0 means full removal, strength=0.0 means no change
        result = cv2.addWeighted(inpainted, strength, frame, 1 - strength, 0)
        
        print(f"  [Inpaint] Applied with radius={inpaint_radius}, strength={strength}")
        
        return result
    
    def _remove_wrinkles_bilateral(self, frame, wrinkle_mask, strength=0.7):
        """
        Remove wrinkles using bilateral filtering.
        Smooths skin texture while preserving edges (like eyes, lips).
        
        Args:
            frame: Input frame (BGR)
            wrinkle_mask: Binary mask of wrinkle areas
            strength: Blending strength with original (0.0 to 1.0)
        
        Returns:
            Frame with wrinkles smoothed
        """
        # Apply strong bilateral filter to entire frame
        # d=9: diameter of pixel neighborhood
        # sigmaColor=75: filter sigma in color space
        # sigmaSpace=75: filter sigma in coordinate space
        smoothed = cv2.bilateralFilter(frame, d=15, sigmaColor=100, sigmaSpace=100)
        
        # Apply additional bilateral passes for stronger smoothing
        smoothed = cv2.bilateralFilter(smoothed, d=15, sigmaColor=80, sigmaSpace=80)
        
        # Create soft mask for blending (feathered edges)
        soft_mask = cv2.GaussianBlur(wrinkle_mask, (21, 21), 0)
        soft_mask = soft_mask.astype(np.float32) / 255.0
        
        # Apply smoothing only in wrinkle areas (using mask)
        result = frame.copy().astype(np.float32)
        
        for c in range(3):  # For each color channel
            result[:, :, c] = (
                smoothed[:, :, c] * soft_mask * strength +
                frame[:, :, c] * (1 - soft_mask * strength)
            )
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        print(f"  [Bilateral] Applied d=15, sigmaColor=100, strength={strength}")
        
        return result
    
    def _remove_wrinkles_frequency(self, frame, wrinkle_mask, strength=0.7):
        """
        Remove wrinkles using frequency separation technique.
        Separates image into low frequency (base) and high frequency (details).
        Reduces high frequency details in wrinkle areas.
        
        Args:
            frame: Input frame (BGR)
            wrinkle_mask: Binary mask of wrinkle areas
            strength: How much to reduce high frequency details (0.0 to 1.0)
        
        Returns:
            Frame with wrinkle details reduced
        """
        # Convert to float for accurate calculations
        frame_float = frame.astype(np.float32)
        
        # Step 1: Create LOW FREQUENCY layer (smooth base)
        # Large Gaussian blur to get the "base" skin tone without fine details
        low_freq = cv2.GaussianBlur(frame_float, (31, 31), 0)
        
        # Step 2: Create HIGH FREQUENCY layer (fine details like wrinkles, pores)
        # high_freq = original - low_freq
        # We add 128 to keep values in visible range (like Photoshop's High Pass)
        high_freq = frame_float - low_freq + 128
        
        # Step 3: Reduce high frequency details in wrinkle areas
        # Create soft mask for smooth blending
        soft_mask = cv2.GaussianBlur(wrinkle_mask, (31, 31), 0)
        soft_mask = soft_mask.astype(np.float32) / 255.0
        
        # In wrinkle areas, reduce the high frequency details
        # strength=1.0 means completely remove details (just low freq)
        # strength=0.0 means keep all details
        reduced_high_freq = high_freq.copy()
        
        for c in range(3):
            # Reduce high freq toward neutral gray (128) in masked areas
            reduced_high_freq[:, :, c] = (
                high_freq[:, :, c] * (1 - soft_mask * strength) +
                128 * soft_mask * strength
            )
        
        # Step 4: Reconstruct image
        # result = low_freq + (reduced_high_freq - 128)
        result = low_freq + (reduced_high_freq - 128)
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        print(f"  [Frequency] Applied frequency separation, strength={strength}")
        
        return result
    
    def _remove_wrinkles_combined(self, frame, wrinkle_mask, strength=0.7):
        """
        Remove wrinkles using a combination of all methods.
        This provides the most natural-looking results.
        
        Pipeline:
        1. Inpainting - Fill deep wrinkles with surrounding texture
        2. Frequency separation - Reduce remaining fine details
        3. Bilateral filter - Final smoothing pass
        4. Blend with original for natural look
        
        Args:
            frame: Input frame (BGR)
            wrinkle_mask: Binary mask of wrinkle areas
            strength: Overall strength of wrinkle removal (0.0 to 1.0)
        
        Returns:
            Frame with wrinkles removed using combined approach
        """
        print(f"  [Combined] Starting multi-step wrinkle removal...")
        
        # Step 1: Inpainting for deep wrinkles (medium strength)
        step1 = self._remove_wrinkles_inpaint(frame, wrinkle_mask, strength * 0.6)
        print(f"  [Combined] Step 1: Inpainting complete")
        
        # Step 2: Frequency separation to reduce remaining details
        step2 = self._remove_wrinkles_frequency(step1, wrinkle_mask, strength * 0.5)
        print(f"  [Combined] Step 2: Frequency separation complete")
        
        # Step 3: Bilateral filtering for final smoothing
        step3 = self._remove_wrinkles_bilateral(step2, wrinkle_mask, strength * 0.4)
        print(f"  [Combined] Step 3: Bilateral smoothing complete")
        
        # Final blend with original for natural look
        # Areas outside wrinkle mask should remain unchanged
        soft_mask = cv2.GaussianBlur(wrinkle_mask, (21, 21), 0)
        soft_mask = soft_mask.astype(np.float32) / 255.0
        
        result = frame.copy().astype(np.float32)
        
        for c in range(3):
            result[:, :, c] = (
                step3[:, :, c] * soft_mask +
                frame[:, :, c] * (1 - soft_mask)
            )
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        print(f"  [Combined] Wrinkle removal complete!")
        
        return result
    
    def apply_skin_smoothing(self, frame, face_rect, strength=0.5):
        """
        Apply subtle skin smoothing to the face region.
        Uses bilateral filtering with edge preservation.
        
        Args:
            frame: Input frame (BGR)
            face_rect: Face rectangle (x, y, w, h)
            strength: Smoothing strength (0.0 to 1.0)
        
        Returns:
            Frame with smoothed skin in face region
        """
        if face_rect is None:
            return frame
        
        x, y, w, h = face_rect
        
        # Extract face region
        face_roi = frame[y:y+h, x:x+w].copy()
        
        # Apply bilateral filter (edge-preserving smoothing)
        smoothed = cv2.bilateralFilter(face_roi, d=9, sigmaColor=75, sigmaSpace=75)
        
        # Create elliptical mask for face (avoid hair/background)
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (int(w * 0.45), int(h * 0.48))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        
        # Feather the mask edges
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        mask_float = mask.astype(np.float32) / 255.0
        
        # Blend smoothed with original
        result_roi = face_roi.copy().astype(np.float32)
        
        for c in range(3):
            result_roi[:, :, c] = (
                smoothed[:, :, c] * mask_float * strength +
                face_roi[:, :, c] * (1 - mask_float * strength)
            )
        
        result_roi = np.clip(result_roi, 0, 255).astype(np.uint8)
        
        # Put back into frame
        result = frame.copy()
        result[y:y+h, x:x+w] = result_roi
        
        return result

    def draw_results(self, frame, results, show_face=True, show_roi=True, show_contours=True, show_corners=True, show_wrinkles=True):
        """
        Draw detection results on the frame.
        
        Args:
            frame: Frame to draw on
            results: Results dictionary from detect() method
            show_face: Whether to draw face rectangles
            show_roi: Whether to draw mouth ROI rectangles
            show_contours: Whether to draw lip contours
            show_corners: Whether to draw mouth corners
            show_wrinkles: Whether to draw wrinkles (for 'advanced' method)
        
        Returns:
            Frame with drawings
        """
        output_frame = frame.copy()
        
        # Draw faces
        if show_face:
            for (x, y, w, h) in results['faces']:
                cv2.rectangle(output_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Draw mouth ROIs
        if show_roi:
            for (x, y, w, h) in results['mouth_rois']:
                cv2.rectangle(output_frame, (x, y), (x+w, y+h), (255, 255, 0), 1)
        
        # Draw lip contours (in green) - but NOT in advanced mode (lips are only for masking)
        if show_contours:
            # Draw lips (GREEN)
            for contour_group in results['lip_contours']:
                for contour in contour_group:
                    cv2.drawContours(output_frame, [contour], -1, (0, 255, 0), 2)
        
        # Draw wrinkles using OVERLAY approach (filled contours with semi-transparent blending)
        # This makes wrinkles more visible than thin lines against skin texture
        if show_wrinkles and 'wrinkle_contours' in results and results['wrinkle_contours']:
            # Create overlay - copy of original frame
            overlay = output_frame.copy()
            
            # Use distinct color for wrinkles (Yellow or Cyan to contrast with skin)
            wrinkle_color = (0, 255, 255)  # Yellow in BGR (bright and visible on skin)
            
            # Fill all wrinkle contours with the color
            for wrinkle_group in results['wrinkle_contours']:
                for wrinkle_contour in wrinkle_group:
                    # Draw filled contours (thickness=-1 means filled)
                    cv2.drawContours(overlay, [wrinkle_contour], -1, wrinkle_color, cv2.FILLED)
            
            # Blend the overlay with the original frame (semi-transparent highlight)
            # alpha=0.4 means 40% overlay, 60% original (adjustable)
            alpha = 0.4  # Transparency level (0.0 = fully transparent, 1.0 = fully opaque)
            output_frame = cv2.addWeighted(overlay, alpha, output_frame, 1 - alpha, 0)
        
        # Draw mouth corners
        if show_corners:
            for left_corner, right_corner in results['mouth_corners']:
                cv2.circle(output_frame, left_corner, 5, (0, 255, 255), -1)
                cv2.circle(output_frame, right_corner, 5, (0, 255, 255), -1)
                cv2.line(output_frame, left_corner, right_corner, (255, 0, 255), 2)
        
        return output_frame


def main():
    """
    Main function to run the mouth/lip detector on webcam feed.
    """
    print("Initializing Mouth/Lip Detector...")
    detector = MouthLipDetector()
    
    print("Starting webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set camera resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'e' to switch to edge-only detection")
    print("  - Press 'c' to switch to color-only detection")
    print("  - Press 'b' to switch to combined detection")
    print("  - Press 'a' to switch to advanced detection (best accuracy)")
    
    method = 'combined'
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame")
        break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect face and mouth/lip contours
        results = detector.detect(frame, method=method)
        
        # Draw results
        output_frame = detector.draw_results(frame, results)
        
        # Add method indicator
        cv2.putText(output_frame, f"Method: {method}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow("Mouth/Lip Detector", output_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('e'):
            method = 'edge'
            print("Switched to edge-only detection")
        elif key == ord('c'):
            method = 'color'
            print("Switched to color-only detection")
        elif key == ord('b'):
            method = 'combined'
            print("Switched to combined detection")
        elif key == ord('a'):
            method = 'advanced'
            print("Switched to advanced detection (best accuracy)")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Detection finished.")


if __name__ == "__main__":
    main()
