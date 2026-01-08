"""
Forehead and Glabella Botox Module
Applies wrinkle smoothing to the forehead and glabella (between eyebrows) regions.

Rules:
- All functions receive image and landmarks as parameters
- All local variables use fh_ prefix
- Binary mask for region isolation
- No global variables
"""

import cv2
import numpy as np
import os


def fh_detect_face_and_eyes(fh_gray_image, fh_face_cascade, fh_eye_cascade):
    """
    Detect face and eyes in the image.
    
    Args:
        fh_gray_image: Grayscale input image
        fh_face_cascade: Haar cascade for face detection
        fh_eye_cascade: Haar cascade for eye detection
    
    Returns:
        Tuple of (face_rect, eyes_list) or (None, None) if no face found
    """
    fh_faces = fh_face_cascade.detectMultiScale(
        fh_gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
    )
    if len(fh_faces) == 0:
        return None, None
    
    fh_faces = sorted(fh_faces, key=lambda x: x[2] * x[3], reverse=True)
    (fh_fx, fh_fy, fh_fw, fh_fh) = fh_faces[0]
    fh_face_rect = (fh_fx, fh_fy, fh_fw, fh_fh)
    
    fh_roi_gray = fh_gray_image[fh_fy:fh_fy + fh_fh, fh_fx:fh_fx + fh_fw]
    fh_eyes = fh_eye_cascade.detectMultiScale(
        fh_roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(20, 20)
    )
    
    fh_global_eyes = []
    for (fh_ex, fh_ey, fh_ew, fh_eh) in fh_eyes:
        if fh_ey < fh_fh * 0.55:
            fh_global_eyes.append((fh_fx + fh_ex, fh_fy + fh_ey, fh_ew, fh_eh))
    
    fh_global_eyes.sort(key=lambda x: x[0])
    return fh_face_rect, fh_global_eyes


def fh_simulate_eyebrow_landmarks(fh_face_rect, fh_eyes):
    """
    Simulate eyebrow landmark positions based on face and eye detection.
    
    Args:
        fh_face_rect: Face rectangle (x, y, w, h)
        fh_eyes: List of eye rectangles
    
    Returns:
        List of eyebrow landmark points
    """
    (fh_fx, fh_fy, fh_fw, fh_fh) = fh_face_rect
    fh_left_eye_center = (fh_fx + int(fh_fw * 0.30), fh_fy + int(fh_fh * 0.40))
    fh_right_eye_center = (fh_fx + int(fh_fw * 0.70), fh_fy + int(fh_fh * 0.40))
    fh_eye_width_avg = int(fh_fw * 0.25)
    
    if len(fh_eyes) >= 2:
        fh_e1 = fh_eyes[0]
        fh_e2 = fh_eyes[-1]
        fh_left_eye_center = (fh_e1[0] + fh_e1[2] // 2, fh_e1[1] + fh_e1[3] // 2)
        fh_right_eye_center = (fh_e2[0] + fh_e2[2] // 2, fh_e2[1] + fh_e2[3] // 2)
        fh_eye_width_avg = (fh_e1[2] + fh_e2[2]) // 2
    elif len(fh_eyes) == 1:
        fh_e = fh_eyes[0]
        if fh_e[0] < fh_fx + fh_fw / 2:
            fh_left_eye_center = (fh_e[0] + fh_e[2] // 2, fh_e[1] + fh_e[3] // 2)
            fh_right_eye_center = (fh_fx + fh_fw - (fh_e[0] - fh_fx) - fh_e[2] // 2, fh_left_eye_center[1])
        else:
            fh_right_eye_center = (fh_e[0] + fh_e[2] // 2, fh_e[1] + fh_e[3] // 2)
            fh_left_eye_center = (fh_fx + (fh_fx + fh_fw - fh_e[0] - fh_e[2]), fh_right_eye_center[1])

    fh_brow_offset_y = int(fh_fh * 0.06)
    
    def fh_generate_brow_arc(fh_center, fh_width, fh_offset_y):
        fh_pts = []
        fh_start_x = fh_center[0] - fh_width // 2
        fh_step_x = fh_width // 4
        fh_pts.append([fh_start_x, fh_center[1] - fh_offset_y + 5])
        fh_pts.append([fh_start_x + fh_step_x, fh_center[1] - fh_offset_y - 2])
        fh_pts.append([fh_start_x + 2 * fh_step_x, fh_center[1] - fh_offset_y - 5])
        fh_pts.append([fh_start_x + 3 * fh_step_x, fh_center[1] - fh_offset_y - 2])
        fh_pts.append([fh_start_x + 4 * fh_step_x, fh_center[1] - fh_offset_y + 5])
        return fh_pts

    fh_left_brow = fh_generate_brow_arc(fh_left_eye_center, int(fh_eye_width_avg * 1.2), fh_brow_offset_y)
    fh_right_brow = fh_generate_brow_arc(fh_right_eye_center, int(fh_eye_width_avg * 1.2), fh_brow_offset_y)
    return fh_left_brow + fh_right_brow


def fh_get_forehead_polygon(fh_eyebrow_points, fh_image_shape, fh_face_height):
    """
    Calculate the forehead polygon based on eyebrow landmarks.
    
    Args:
        fh_eyebrow_points: List of eyebrow landmark points
        fh_image_shape: Shape of the image
        fh_face_height: Height of the detected face
    
    Returns:
        Numpy array of polygon points
    """
    fh_padding = int(fh_face_height * 0.06)
    fh_left_brow_raw = fh_eyebrow_points[:5]
    fh_right_brow_raw = fh_eyebrow_points[5:]
    
    fh_left_eyebrow_line = [[p[0], p[1] - fh_padding] for p in fh_left_brow_raw]
    fh_right_eyebrow_line = [[p[0], p[1] - fh_padding] for p in fh_right_brow_raw]
    
    fh_bridge_pt = [
        (fh_left_eyebrow_line[-1][0] + fh_right_eyebrow_line[0][0]) // 2,
        (fh_left_eyebrow_line[-1][1] + fh_right_eyebrow_line[0][1]) // 2
    ]
    
    fh_bottom_boundary = fh_left_eyebrow_line + [fh_bridge_pt] + fh_right_eyebrow_line
    fh_bottom_boundary = np.array(fh_bottom_boundary)
    
    fh_p_left_outer = fh_bottom_boundary[0]
    fh_p_right_outer = fh_bottom_boundary[-1]
    fh_width = fh_p_right_outer[0] - fh_p_left_outer[0]
    fh_center_x = (fh_p_left_outer[0] + fh_p_right_outer[0]) // 2
    fh_center_y = (fh_p_left_outer[1] + fh_p_right_outer[1]) // 2
    
    fh_axis_x = int(fh_width * 0.60)
    fh_axis_y = int(fh_width * 0.55)
    
    fh_ellipse_points = cv2.ellipse2Poly(
        (fh_center_x, fh_center_y), (fh_axis_x, fh_axis_y), 0, 180, 360, 5
    )
    
    fh_top_curve = []
    fh_min_y = min([p[1] for p in fh_bottom_boundary])
    for fh_pt in fh_ellipse_points:
        if fh_pt[1] < fh_min_y:
            fh_top_curve.append(fh_pt)
    
    fh_top_curve.sort(key=lambda x: x[0], reverse=True)
    fh_poly_points = list(fh_bottom_boundary) + fh_top_curve
    return np.array(fh_poly_points, dtype=np.int32)


def fh_get_glabella_polygon(fh_eyebrow_points, fh_face_rect):
    """
    Calculate the glabella (between eyebrows) polygon.
    
    Args:
        fh_eyebrow_points: List of eyebrow landmark points
        fh_face_rect: Face rectangle (x, y, w, h)
    
    Returns:
        Numpy array of polygon points
    """
    (fh_fx, fh_fy, fh_fw, fh_fh) = fh_face_rect
    
    fh_p_left_inner = fh_eyebrow_points[4]
    fh_p_right_inner = fh_eyebrow_points[5]
    
    fh_center_x = (fh_p_left_inner[0] + fh_p_right_inner[0]) // 2
    fh_center_y = (fh_p_left_inner[1] + fh_p_right_inner[1]) // 2
    
    fh_dist_x = abs(fh_p_right_inner[0] - fh_p_left_inner[0])
    fh_width = int(fh_dist_x * 0.9)
    
    fh_top_y = fh_center_y - int(fh_fh * 0.05)
    fh_bottom_y = fh_center_y + int(fh_fh * 0.15)
    
    fh_left_x = fh_center_x - fh_width // 2
    fh_right_x = fh_center_x + fh_width // 2
    
    fh_polygon = np.array([
        [fh_center_x, fh_top_y],
        [fh_right_x, fh_center_y - int(fh_fh * 0.02)],
        [fh_right_x, fh_center_y + int(fh_fh * 0.05)],
        [fh_center_x, fh_bottom_y],
        [fh_left_x, fh_center_y + int(fh_fh * 0.05)],
        [fh_left_x, fh_center_y - int(fh_fh * 0.02)]
    ], dtype=np.int32)
    
    return fh_polygon


def fh_apply_botox(fh_image, fh_polygon_points, fh_intensity=0.8):
    """
    Apply botox smoothing to a region defined by polygon points.
    
    Args:
        fh_image: Input image (BGR)
        fh_polygon_points: Polygon defining the region to process
        fh_intensity: Smoothing intensity (0.0 to 1.0)
    
    Returns:
        Tuple of (processed_image, binary_mask)
    """
    # Create binary mask for region isolation
    fh_full_mask = np.zeros(fh_image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(fh_full_mask, [fh_polygon_points], 255)
    
    # ROI Extraction
    fh_x, fh_y, fh_w, fh_h = cv2.boundingRect(fh_polygon_points)
    
    # Padding
    fh_pad = 10
    fh_x = max(0, fh_x - fh_pad)
    fh_y = max(0, fh_y - fh_pad)
    fh_w = min(fh_image.shape[1] - fh_x, fh_w + 2 * fh_pad)
    fh_h = min(fh_image.shape[0] - fh_y, fh_h + 2 * fh_pad)
    
    fh_roi_img = fh_image[fh_y:fh_y + fh_h, fh_x:fh_x + fh_w].copy()
    fh_roi_mask = fh_full_mask[fh_y:fh_y + fh_h, fh_x:fh_x + fh_w].copy()
    
    if fh_roi_img.size == 0:
        return fh_image, fh_full_mask

    # Filtering Pipeline - NATURAL VERSION (lighter smoothing)
    fh_roi_lab = cv2.cvtColor(fh_roi_img, cv2.COLOR_BGR2LAB)
    fh_l, fh_a, fh_b = cv2.split(fh_roi_lab)
    fh_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    fh_l_enhanced = fh_clahe.apply(fh_l)
    
    fh_roi_smoothed = fh_roi_img.copy()
    
    # Median Blur - medium kernel
    fh_roi_smoothed = cv2.medianBlur(fh_roi_smoothed, 7)
    
    # Bilateral Filters - 4 passes with medium-strong parameters
    fh_roi_smoothed = cv2.bilateralFilter(fh_roi_smoothed, d=13, sigmaColor=100, sigmaSpace=100)
    fh_roi_smoothed = cv2.bilateralFilter(fh_roi_smoothed, d=11, sigmaColor=85, sigmaSpace=85)
    fh_roi_smoothed = cv2.bilateralFilter(fh_roi_smoothed, d=9, sigmaColor=70, sigmaSpace=70)
    fh_roi_smoothed = cv2.bilateralFilter(fh_roi_smoothed, d=7, sigmaColor=55, sigmaSpace=55)
    
    # Edge Preserving - medium parameters
    fh_roi_smoothed = cv2.edgePreservingFilter(fh_roi_smoothed, flags=cv2.RECURS_FILTER, sigma_s=85, sigma_r=0.52)
    
    # Medium Gaussian Blend - stronger mix
    fh_gaussian_medium = cv2.GaussianBlur(fh_roi_smoothed, (0, 0), 5)
    fh_roi_smoothed = cv2.addWeighted(fh_roi_smoothed, 0.58, fh_gaussian_medium, 0.42, 0)
    
    # Detail Recovery
    fh_gaussian_low = cv2.GaussianBlur(fh_roi_img, (0, 0), 2)
    fh_detail = cv2.subtract(fh_roi_img, fh_gaussian_low)
    fh_detail_scaled = (fh_detail * 0.08).astype(np.uint8)
    fh_roi_smoothed = cv2.add(fh_roi_smoothed, fh_detail_scaled)
    
    # Unsharp Mask
    fh_gaussian = cv2.GaussianBlur(fh_roi_smoothed, (0, 0), 1.0)
    fh_unsharp_mask = cv2.addWeighted(fh_roi_smoothed, 1.22, fh_gaussian, -0.22, 0)
    fh_roi_smoothed = fh_unsharp_mask
    
    # Masking Logic
    fh_height, fh_width = fh_roi_mask.shape
    fh_center_mask = np.zeros((fh_height, fh_width), dtype=np.float32)
    
    fh_M = cv2.moments(fh_roi_mask)
    if fh_M["m00"] != 0:
        fh_cy = int(fh_M["m01"] / fh_M["m00"])
        fh_cx = int(fh_M["m10"] / fh_M["m00"])
    else:
        fh_cy = int(fh_height * 0.60)
        fh_cx = fh_width // 2
    fh_cy = int(fh_cy + fh_height * 0.08)
    
    for fh_i in range(fh_height):
        for fh_j in range(fh_width):
            fh_dist_y = abs(fh_i - fh_cy) / (fh_height / 2)
            fh_dist_x = abs(fh_j - fh_cx) / (fh_width / 2)
            fh_distance = np.sqrt(fh_dist_x ** 2 + fh_dist_y ** 2)
            
            if fh_distance < 1.0:
                fh_center_mask[fh_i, fh_j] = 1.0 - fh_distance
            else:
                fh_center_mask[fh_i, fh_j] = 0.0
    
    fh_center_mask = cv2.GaussianBlur(fh_center_mask, (51, 51), 20)
    
    fh_mask_float = fh_roi_mask.astype(np.float32) / 255.0
    fh_mask_blurred = cv2.GaussianBlur(fh_mask_float, (21, 21), 10)
    
    # BALANCED: medium intensity multipliers (0.85->1.05, 0.12->0.16)
    fh_final_mask = fh_mask_blurred * fh_center_mask * fh_intensity * 1.05
    fh_final_mask = np.clip(fh_final_mask, 0, 1.0)
    fh_final_mask = fh_final_mask + fh_mask_blurred * (1 - fh_center_mask) * fh_intensity * 0.16
    
    fh_mask_3ch = np.stack([fh_final_mask, fh_final_mask, fh_final_mask], axis=2)
    
    fh_blended_roi = (fh_roi_smoothed * fh_mask_3ch + fh_roi_img * (1 - fh_mask_3ch)).astype(np.uint8)
    
    # Color Correction
    try:
        fh_mean_src = cv2.mean(fh_roi_img, mask=fh_roi_mask)[:3]
        fh_mean_dst = cv2.mean(fh_blended_roi, mask=fh_roi_mask)[:3]
        fh_corrected_roi = fh_blended_roi.copy()
        for fh_i in range(3):
            if fh_mean_dst[fh_i] > 0:
                fh_scale = fh_mean_src[fh_i] / fh_mean_dst[fh_i]
                fh_corrected_roi[:, :, fh_i] = np.clip(fh_blended_roi[:, :, fh_i] * fh_scale, 0, 255)
        fh_blended_roi = fh_corrected_roi
    except:
        pass
    
    fh_result = fh_image.copy()
    fh_result[fh_y:fh_y + fh_h, fh_x:fh_x + fh_w] = fh_blended_roi
    return fh_result, fh_full_mask


def fh_process_forehead(fh_image, fh_intensity=0.8):
    """
    Main function to process forehead and glabella regions.
    
    Args:
        fh_image: Input image (BGR)
        fh_intensity: Smoothing intensity (0.0 to 1.0)
    
    Returns:
        Tuple of (processed_image, combined_binary_mask)
    """
    fh_gray = cv2.cvtColor(fh_image, cv2.COLOR_BGR2GRAY)
    
    fh_cascade_path = cv2.data.haarcascades
    fh_face_cascade = cv2.CascadeClassifier(
        os.path.join(fh_cascade_path, 'haarcascade_frontalface_default.xml')
    )
    fh_eye_cascade = cv2.CascadeClassifier(
        os.path.join(fh_cascade_path, 'haarcascade_eye.xml')
    )
    
    if fh_face_cascade.empty() or fh_eye_cascade.empty():
        print("Error: Haar cascade XML files not found.")
        return fh_image, np.zeros(fh_image.shape[:2], dtype=np.uint8)

    # Detection
    fh_face_rect, fh_eyes = fh_detect_face_and_eyes(fh_gray, fh_face_cascade, fh_eye_cascade)
    if fh_face_rect is None:
        print("No face found!")
        return fh_image, np.zeros(fh_image.shape[:2], dtype=np.uint8)

    (fh_fx, fh_fy, fh_fw, fh_fh) = fh_face_rect

    # Get Polygons
    fh_simulated_eyebrows = fh_simulate_eyebrow_landmarks(fh_face_rect, fh_eyes)
    fh_forehead_poly = fh_get_forehead_polygon(fh_simulated_eyebrows, fh_image.shape, fh_fh)
    fh_glabella_poly = fh_get_glabella_polygon(fh_simulated_eyebrows, fh_face_rect)

    # Apply FOREHEAD Botox - medium-strong effect
    fh_result, fh_forehead_mask = fh_apply_botox(fh_image, fh_forehead_poly, fh_intensity=fh_intensity * 0.95)
    
    # Apply GLABELLA Botox - balanced effect
    fh_result, fh_glabella_mask = fh_apply_botox(fh_result, fh_glabella_poly, fh_intensity=fh_intensity * 0.80)

    # Combine masks
    fh_combined_mask = cv2.bitwise_or(fh_forehead_mask, fh_glabella_mask)
    
    return fh_result, fh_combined_mask


if __name__ == "__main__":
    fh_input_image = "brad.jpg"
    fh_output_image = "output.jpg"
    
    fh_image = cv2.imread(fh_input_image)
    if fh_image is not None:
        fh_result, fh_mask = fh_process_forehead(fh_image, fh_intensity=0.8)
        cv2.imwrite(fh_output_image, fh_result)
        print(f"Process completed. Output: {fh_output_image}")
    else:
        print(f"Error: Could not load image: {fh_input_image}")