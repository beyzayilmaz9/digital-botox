"""
Eye Wrinkle Remover Module
Removes wrinkles around the eye area (crow's feet and under-eye).

This was honestly the trickiest part of the project. Crow's feet are
super hard to detect without picking up the hairline too.

Rules:
- All functions receive image and landmarks as parameters
- All local variables use eye_ prefix
- Binary mask for region isolation
- No global variables
"""

import cv2
import numpy as np
import os  # not really using this rn but might need it later


def eye_create_elliptical_mask(eye_height, eye_width, eye_feather_percent=0.5, eye_angle=0.0):
    """
    Create an elliptical mask for feathered blending.
    
    Args:
        eye_height: Height of the mask
        eye_width: Width of the mask
        eye_feather_percent: Percentage for feathering
        eye_angle: Rotation angle for the ellipse
    
    Returns:
        Float mask (0.0 to 1.0)
    """
    eye_center = (eye_width // 2, eye_height // 2)
    eye_axes = (eye_width // 2, eye_height // 2)

    # start with an empty mask, then draw filled ellipse
    eye_mask = np.zeros((eye_height, eye_width), dtype=np.float32)
    cv2.ellipse(eye_mask, eye_center, eye_axes, eye_angle, 0, 360, 1, -1)

    # feather size needs to be odd for GaussianBlur to work properly
    # took me a while to figure out why it was crashing with even numbers...
    eye_feather_size = int(min(eye_height, eye_width) * eye_feather_percent)
    if eye_feather_size % 2 == 0:
        eye_feather_size += 1
    eye_feather_size = max(eye_feather_size, 3)  # at least 3, otherwise blur does nothing

    # blur the edges so the blend looks natural
    eye_mask = cv2.GaussianBlur(eye_mask, (eye_feather_size, eye_feather_size), 0)
    
    # normalize to 0-1 range (important for blending later)
    eye_mask = eye_mask / eye_mask.max() if eye_mask.max() > 0 else eye_mask
    return eye_mask


def eye_detect_wrinkles(eye_zone_gray, eye_sensitivity=1.0, eye_kernel_size=(5, 5)):
    """
    Detect wrinkles using BlackHat morphology.
    
    Args:
        eye_zone_gray: Grayscale image of the zone
        eye_sensitivity: Detection sensitivity (higher = more wrinkles)
        eye_kernel_size: Kernel size for morphology
    
    Returns:
        Binary mask of detected wrinkles
    """
    # BlackHat is basically: closing(img) - img
    # it highlights dark thin regions on lighter background = perfect for wrinkles!
    eye_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, eye_kernel_size)
    eye_blackhat = cv2.morphologyEx(eye_zone_gray, cv2.MORPH_BLACKHAT, eye_kernel)
    
    # small blur to reduce noise before thresholding
    eye_blackhat = cv2.GaussianBlur(eye_blackhat, (3, 3), 0)
    
    # adaptive thresholding based on image stats
    # this works better than a fixed threshold since lighting varies a lot
    eye_mean, eye_std = cv2.meanStdDev(eye_blackhat)
    eye_k = max(0.1, 2.5 - eye_sensitivity)  # higher sensitivity = lower threshold
    eye_thresh_val = eye_mean[0][0] + eye_k * eye_std[0][0]
    
    _, eye_mask = cv2.threshold(eye_blackhat, eye_thresh_val, 255, cv2.THRESH_BINARY)
    
    # clean up the mask - close small gaps and expand slightly
    eye_kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eye_mask = cv2.morphologyEx(eye_mask, cv2.MORPH_CLOSE, eye_kernel_morph)
    eye_mask = cv2.dilate(eye_mask, eye_kernel_morph, iterations=1)
    
    # final blur so we dont get harsh edges when blending
    eye_mask = cv2.GaussianBlur(eye_mask, (15, 15), 0)
    
    return eye_mask


def eye_create_skin_mask(eye_target_roi, eye_reference_roi):
    """
    Create a skin mask to filter out hair regions.
    
    Args:
        eye_target_roi: Target region to mask
        eye_reference_roi: Reference skin region for color matching
    
    Returns:
        Binary skin mask
    """
    # YCrCb is way better than RGB/HSV for skin detection
    # Cr and Cb channels are pretty consistent across different skin tones
    eye_target_ycrcb = cv2.cvtColor(eye_target_roi, cv2.COLOR_BGR2YCrCb)
    eye_ref_ycrcb = cv2.cvtColor(eye_reference_roi, cv2.COLOR_BGR2YCrCb)
    
    # get color stats from the reference skin region
    eye_mean, eye_std = cv2.meanStdDev(eye_ref_ycrcb)
    
    eye_cr_mean, eye_cb_mean = eye_mean[1][0], eye_mean[2][0]
    # min 10 for std to avoid too narrow ranges when skin is very uniform
    eye_cr_std = max(eye_std[1][0], 10.0)
    eye_cb_std = max(eye_std[2][0], 10.0)
    
    # 4 std deviations is pretty wide but we need it to catch all skin
    # tried 2-3 first but it was missing too much
    eye_k = 4.0
    
    eye_lower = np.array([0, eye_cr_mean - eye_k * eye_cr_std, eye_cb_mean - eye_k * eye_cb_std], dtype=np.uint8)
    eye_upper = np.array([255, eye_cr_mean + eye_k * eye_cr_std, eye_cb_mean + eye_k * eye_cb_std], dtype=np.uint8)
    
    eye_skin_mask = cv2.inRange(eye_target_ycrcb, eye_lower, eye_upper)
    
    # also filter out dark regions (shadows, hair, eyebrows etc)
    eye_y_channel = eye_target_ycrcb[:, :, 0]
    eye_min_bright = eye_mean[0][0] * 0.4  # anything darker than 40% of ref is probably not skin
    eye_bright_mask = cv2.threshold(eye_y_channel, eye_min_bright, 255, cv2.THRESH_BINARY)[1]
    
    # combine both masks
    eye_final_mask = cv2.bitwise_and(eye_skin_mask, eye_bright_mask)
    
    # clean up small holes and smooth edges
    eye_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eye_final_mask = cv2.morphologyEx(eye_final_mask, cv2.MORPH_CLOSE, eye_kernel)
    eye_final_mask = cv2.GaussianBlur(eye_final_mask, (5, 5), 0)
    
    return eye_final_mask


def eye_remove_wrinkles(eye_image, eye_face_rect=None, eye_eyes=None):
    """
    Remove wrinkles around the eyes.
    
    Args:
        eye_image: Input image (BGR)
        eye_face_rect: Optional face rectangle (x, y, w, h)
        eye_eyes: Optional list of eye rectangles
    
    Returns:
        Tuple of (processed_image, combined_binary_mask)
    """
    eye_result = eye_image.copy()  # dont modify the original!
    eye_combined_mask = np.zeros(eye_image.shape[:2], dtype=np.uint8)
    eye_gray = cv2.cvtColor(eye_image, cv2.COLOR_BGR2GRAY)

    # haar cascades are old school but work fine for this
    # tried dlib first but it was way slower
    eye_face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )

    # use provided face rect if we have one, otherwise detect
    if eye_face_rect is None:
        eye_faces = eye_face_cascade.detectMultiScale(eye_gray, 1.3, 5)
        if len(eye_faces) == 0:
            print("No faces detected!")
            return eye_result, eye_combined_mask
    else:
        eye_faces = [eye_face_rect]

    for (eye_fx, eye_fy, eye_fw, eye_fh) in eye_faces:
        eye_roi_gray = eye_gray[eye_fy:eye_fy + eye_fh, eye_fx:eye_fx + eye_fw]

        if eye_eyes is None:
            eye_detected_eyes = eye_eye_cascade.detectMultiScale(
                eye_roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            if len(eye_detected_eyes) == 0:
                eye_detected_eyes = eye_eye_cascade.detectMultiScale(
                    eye_roi_gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20)
                )
        else:
            # Convert global eye coords to local face ROI coords
            eye_detected_eyes = []
            for (ex, ey, ew, eh) in eye_eyes:
                eye_local_x = ex - eye_fx
                eye_local_y = ey - eye_fy
                if eye_local_x >= 0 and eye_local_y >= 0:
                    eye_detected_eyes.append((eye_local_x, eye_local_y, ew, eh))
            eye_detected_eyes = np.array(eye_detected_eyes) if eye_detected_eyes else np.array([])

        if len(eye_detected_eyes) == 0:
            print("No eyes detected in face!")
            continue

        for (eye_ex, eye_ey, eye_ew, eye_eh) in eye_detected_eyes:
            # shrink the eye ROI a bit - the cascade tends to be too generous
            # these values were found through trial and error tbh
            eye_shrink_scale = 0.15
            eye_dx = int(eye_ew * eye_shrink_scale)
            eye_dy = int(eye_eh * eye_shrink_scale)
            
            eye_ex += eye_dx
            eye_ew -= (eye_dx * 2)
            eye_ey += eye_dy
            eye_eh -= (eye_dy * 2)

            # chop off the top 40% to exclude eyebrows
            # otherwise we end up smoothing the eyebrows too which looks weird
            eye_crop_top = int(eye_eh * 0.4)
            
            # convert to global image coordinates
            eye_x = eye_fx + eye_ex
            eye_y = eye_fy + eye_ey + eye_crop_top
            eye_ew_actual = eye_ew
            eye_eh_actual = eye_eh - eye_crop_top

            # === UNDER-EYE REGION ===
            # this catches the bags/dark circles area
            eye_below_margin = int(eye_eh_actual * 0.6)
            eye_side_margin = int(eye_ew_actual * 0.6)

            eye_wrinkle_below_x1 = max(0, eye_x - eye_side_margin)
            eye_wrinkle_below_y1 = eye_y + int(eye_eh_actual * 0.85)  # start below the actual eye
            eye_wrinkle_below_x2 = min(eye_image.shape[1], eye_x + eye_ew_actual + eye_side_margin)
            eye_wrinkle_below_y2 = min(eye_image.shape[0], eye_y + eye_eh_actual + eye_below_margin)

            # === CROW'S FEET REGION ===
            # these are the laugh lines on the outer corners of the eyes
            # they extend pretty far out so we use a big margin
            eye_crows_feet_margin = int(eye_ew_actual * 1.5)
            eye_vertical_extra = int(eye_eh_actual * 0.5)

            # calculate the side region boundaries
            eye_raw_side_y1 = max(0, eye_y - eye_vertical_extra)
            eye_raw_side_y2 = min(eye_image.shape[0], eye_y + eye_eh_actual + eye_vertical_extra)
            eye_side_h = eye_raw_side_y2 - eye_raw_side_y1
            
            # trim the top third to avoid catching the eyebrow area
            eye_trim_amount = eye_side_h // 3
            eye_side_y1 = eye_raw_side_y1 + eye_trim_amount
            eye_side_y2 = eye_raw_side_y2

            # small overlap with the eye so theres no gap in processing
            eye_overlap_pixels = int(eye_ew_actual * 0.15)
            
            # right side crow's feet box
            eye_wrinkle_right_x1 = eye_x + eye_ew_actual - eye_overlap_pixels
            eye_wrinkle_right_y1 = eye_side_y1
            eye_wrinkle_right_x2 = min(eye_image.shape[1], eye_x + eye_ew_actual + eye_crows_feet_margin)
            eye_wrinkle_right_y2 = eye_side_y2

            # left side crow's feet box
            eye_wrinkle_left_x1 = max(0, eye_x - eye_crows_feet_margin)
            eye_wrinkle_left_y1 = eye_side_y1
            eye_wrinkle_left_x2 = eye_x + eye_overlap_pixels
            eye_wrinkle_left_y2 = eye_side_y2

            # grab a small patch of skin just below the eye as reference
            # we use this to figure out what "skin" looks like for this person
            eye_ref_x1 = eye_x + eye_ew_actual // 4
            eye_ref_x2 = eye_x + (eye_ew_actual * 3) // 4
            eye_ref_y1 = eye_y + eye_eh_actual
            eye_ref_y2 = min(eye_ref_y1 + 10, eye_image.shape[0])  # just 10 pixels is enough
            eye_ref_x2 = min(eye_ref_x2, eye_image.shape[1])
            
            if eye_ref_y2 > eye_ref_y1 and eye_ref_x2 > eye_ref_x1:
                eye_skin_reference_roi = eye_image[eye_ref_y1:eye_ref_y2, eye_ref_x1:eye_ref_x2]
            else:
                eye_skin_reference_roi = None  # fallback if something went wrong with bounds

            # figure out which eye this is (left or right)
            # we only process the OUTER side for crow's feet
            # inner side is handled by the other eye's processing
            eye_center_x = eye_ex + eye_ew // 2
            eye_face_center_x = eye_fw // 2
            
            # build list of zones to process
            eye_wrinkle_zones = []
            eye_wrinkle_zones.append((eye_wrinkle_below_x1, eye_wrinkle_below_y1, 
                                      eye_wrinkle_below_x2, eye_wrinkle_below_y2, "below"))

            # only add the outer side crow's feet zone
            if eye_center_x < eye_face_center_x:
                # left eye -> process left side (outer)
                eye_wrinkle_zones.append((eye_wrinkle_left_x1, eye_wrinkle_left_y1,
                                          eye_wrinkle_left_x2, eye_wrinkle_left_y2, "left"))
            else:
                # right eye -> process right side (outer)
                eye_wrinkle_zones.append((eye_wrinkle_right_x1, eye_wrinkle_right_y1,
                                          eye_wrinkle_right_x2, eye_wrinkle_right_y2, "right"))

            for (eye_zx1, eye_zy1, eye_zx2, eye_zy2, eye_zone_name) in eye_wrinkle_zones:
                eye_zone_h = eye_zy2 - eye_zy1
                eye_zone_w = eye_zx2 - eye_zx1
                if eye_zone_w < 10 or eye_zone_h < 10:
                    continue

                eye_zone_roi = eye_result[eye_zy1:eye_zy2, eye_zx1:eye_zx2].copy()

                # convert to LAB color space
                # L channel = lightness, which is perfect for wrinkle detection
                # wrinkles show up as darker lines in the L channel
                eye_lab_roi = cv2.cvtColor(eye_zone_roi, cv2.COLOR_BGR2LAB)
                eye_l_channel, eye_a_channel, eye_b_channel = cv2.split(eye_lab_roi)
                eye_zone_gray_for_detection = eye_l_channel

                # different params for different zones
                # crow's feet need more aggressive detection + bigger kernels
                eye_mask_angle = 0.0
                if eye_zone_name in ["left", "right"]:
                    eye_sensitivity = 2.5  # more sensitive for fine lines
                    eye_k_size = (25, 25)  # bigger kernel catches wider wrinkles
                    # tilt the mask to match typical wrinkle angle
                    eye_mask_angle = 20 if eye_zone_name == "left" else -20
                else:
                    # under-eye area needs gentler treatment
                    eye_sensitivity = 2.0
                    eye_k_size = (15, 15)

                eye_wrinkle_mask = eye_detect_wrinkles(eye_zone_gray_for_detection, eye_sensitivity, 
                                                       eye_kernel_size=eye_k_size)

                # Apply skin mask for side zones
                if eye_zone_name in ["left", "right"] and eye_skin_reference_roi is not None:
                    eye_skin_region_mask = eye_create_skin_mask(eye_zone_roi, eye_skin_reference_roi)
                    eye_skin_mask_f = eye_skin_region_mask.astype(np.float32) / 255.0
                    if isinstance(eye_wrinkle_mask, np.ndarray) and eye_wrinkle_mask.dtype != np.float32:
                        eye_wrinkle_mask = eye_wrinkle_mask.astype(np.float32)
                    eye_wrinkle_mask = eye_wrinkle_mask * eye_skin_mask_f

                # Elliptical feather mask
                eye_ellipse_mask = eye_create_elliptical_mask(eye_zone_h, eye_zone_w,
                                                              eye_feather_percent=0.4,
                                                              eye_angle=eye_mask_angle)

                if isinstance(eye_wrinkle_mask, np.ndarray) and eye_wrinkle_mask.dtype != np.float32:
                    eye_wrinkle_mask = eye_wrinkle_mask.astype(np.float32)

                if eye_wrinkle_mask.max() > 1.0:
                    eye_wrinkle_mask = eye_wrinkle_mask / 255.0

                eye_wrinkle_mask_f = eye_wrinkle_mask * eye_ellipse_mask

                # bilateral filter params - this is the magic that smooths wrinkles
                # bigger values = more smoothing but also more blur
                # had to tune these a lot to find the sweet spot
                if eye_zone_name in ["left", "right"]:
                    eye_blur_d = 25  # crow's feet are deeper so need more smoothing
                    eye_blur_sigma = 150
                else:
                    eye_blur_d = 15  # under-eye is more delicate
                    eye_blur_sigma = 80

                # bilateral filter is great because it smooths while preserving edges
                # we only apply it to the L channel to keep the colors intact
                eye_l_smoothed = cv2.bilateralFilter(
                    eye_l_channel, d=eye_blur_d, sigmaColor=eye_blur_sigma, sigmaSpace=eye_blur_sigma
                )

                # convert to float for blending math
                eye_l_channel_f = eye_l_channel.astype(np.float32)
                eye_l_smoothed_f = eye_l_smoothed.astype(np.float32)

                # blend original and smoothed based on our wrinkle mask
                # where mask is high -> use smoothed, where low -> keep original
                eye_l_blended = eye_l_channel_f * (1.0 - eye_wrinkle_mask_f) + eye_l_smoothed_f * eye_wrinkle_mask_f
                eye_l_blended = np.clip(eye_l_blended, 0, 255).astype(np.uint8)

                # put it all back together and convert to BGR
                eye_merged_lab = cv2.merge([eye_l_blended, eye_a_channel, eye_b_channel])
                eye_final_bgr = cv2.cvtColor(eye_merged_lab, cv2.COLOR_LAB2BGR)
                eye_result[eye_zy1:eye_zy2, eye_zx1:eye_zx2] = eye_final_bgr

                # save the mask for visualization/debugging
                eye_zone_mask = np.zeros(eye_image.shape[:2], dtype=np.uint8)
                eye_zone_mask[eye_zy1:eye_zy2, eye_zx1:eye_zx2] = (eye_wrinkle_mask_f * 255).astype(np.uint8)
                eye_combined_mask = cv2.bitwise_or(eye_combined_mask, eye_zone_mask)

    return eye_result, eye_combined_mask


if __name__ == "__main__":
    import argparse
    eye_parser = argparse.ArgumentParser(description="Remove wrinkles around eyes.")
    eye_parser.add_argument("image_path", help="Path to the input image")
    eye_parser.add_argument("output_path", help="Path to save the output image")

    eye_args = eye_parser.parse_args()
    
    eye_image = cv2.imread(eye_args.image_path)
    if eye_image is not None:
        eye_result, eye_mask = eye_remove_wrinkles(eye_image)
        cv2.imwrite(eye_args.output_path, eye_result)
        print(f"Processed image saved to {eye_args.output_path}")
    else:
        print(f"Error: Could not load image from {eye_args.image_path}")
