import cv2
import numpy as np

def extract_signature_feature_engineering(crop_bgr, ocr_blocks=None, crop_origin=(0, 0)):
    h, w = crop_bgr.shape[:2]
    ox, oy = crop_origin
    
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B = crop_bgr[:, :, 0].astype(int)
    G = crop_bgr[:, :, 1].astype(int)
    R = crop_bgr[:, :, 2].astype(int)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    
    # -------------------------------------------------------------
    # 1. Chromaticity Feature Engineering: Detect Distinct Stamps & Seals
    # -------------------------------------------------------------
    # Purple / violet institutional seal (e.g. Indonesian seals)
    is_purple_seal = (
        ((H >= 126) & (H <= 168) & (S > 25) & (V > 75)) |
        (((R - G) > 16) & ((B - G) > 16) & (S > 25))
    )
    
    # Red company stamp / seal
    is_red_stamp = (
        ((H < 12) | (H > 168)) & (S > 35) & ((R - B) > 25) & ((R - G) > 15)
    )
    
    # Cyan / greenish-blue stamp (e.g. 'Standart' stamp in 4530019990)
    # Royal blue pen has H >= 102 and high saturation. Cyan stamp has H in [60, 98], G is high.
    is_cyan_stamp = (
        (H >= 55) & (H <= 98) & (S > 20) & (B - R > 15) & (V > 120)
    )
    
    colored_stamp_mask = (is_purple_seal | is_red_stamp | is_cyan_stamp).astype(np.uint8) * 255
    
    # -------------------------------------------------------------
    # 2. Geometric Feature Engineering: Remove Straight Form Box Lines
    # -------------------------------------------------------------
    line_mask = np.zeros((h, w), dtype=np.uint8)
    
    # Morphological straight line extraction
    min_line_len = max(35, int(min(h, w) * 0.12))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_len))
    
    _, dark_bin = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    h_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, v_kernel)
    
    # Also Hough lines for slightly tilted scan borders
    edges = cv2.Canny(gray, 40, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40, minLineLength=min_line_len, maxLineGap=8)
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 10.0 or angle > 170.0 or (80.0 < angle < 100.0):
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=7)
                
    line_mask = cv2.bitwise_or(line_mask, cv2.bitwise_or(h_lines, v_lines))
    # Dilate line mask 3px to fully cover line anti-aliased borders
    line_mask = cv2.dilate(line_mask, np.ones((5, 5), np.uint8))
    
    # -------------------------------------------------------------
    # 3. Printed Text Feature Engineering: Bounding Box & OCR Suppression
    # -------------------------------------------------------------
    printed_mask = np.zeros((h, w), dtype=np.uint8)
    if ocr_blocks:
        max_bh = max(48, int(h * 0.16))
        for blk in ocr_blocks:
            bx, by, bw, bh = blk.get("bbox", [0, 0, 0, 0])
            rx1 = max(0, bx - ox)
            ry1 = max(0, by - oy)
            rx2 = min(w, (bx + bw) - ox)
            ry2 = min(h, (by + bh) - oy)
            if rx2 > rx1 and ry2 > ry1 and bh < max_bh:
                printed_mask[ry1:ry2, rx1:rx2] = 255
                
    # -------------------------------------------------------------
    # 4. Stroke Feature Engineering: Separate Blue Pen vs Neutral Dark Pen
    # -------------------------------------------------------------
    # Royal blue pen ink: Hue in [100, 138], high B-R, excluding colored stamps
    blue_pen_bool = (
        (((H >= 100) & (H <= 138) & (S > 22) & (V < 246)) | (((B - R) > 15) & (V < 246)))
        & (~is_cyan_stamp) & (~is_purple_seal)
    )
    blue_pen_u8 = blue_pen_bool.astype(np.uint8) * 255
    
    # Neutral dark ink: Low saturation, low value (black pen, printed text)
    # Subtract straight box lines and colored stamps
    neutral_dark_bool = (V < 140) & (S < 65) & (~is_purple_seal) & (~is_red_stamp)
    neutral_dark_u8 = cv2.bitwise_and(neutral_dark_bool.astype(np.uint8) * 255, cv2.bitwise_not(line_mask))
    
    # Also strip thick solid stamp blocks from blue pen (e.g. bold blue stamp headers)
    if h >= 200 or w >= 400:
        dist_b = cv2.distanceTransform(blue_pen_u8, cv2.DIST_L2, 3)
        # Stamp logos have thick stroke radius (>= 5px)
        thick_stamp_cores = (dist_b >= 5.0).astype(np.uint8) * 255
        if cv2.countNonZero(thick_stamp_cores) > 150:
            thick_stamp_blocks = cv2.dilate(thick_stamp_cores, np.ones((13, 13), np.uint8))
            # Subtract thick stamp blocks from blue pen
            blue_pen_u8 = cv2.bitwise_and(blue_pen_u8, cv2.bitwise_not(thick_stamp_blocks))
            colored_stamp_mask = cv2.bitwise_or(colored_stamp_mask, thick_stamp_blocks)
            
    # -------------------------------------------------------------
    # 5. Connected Component Feature Engineering: Filter Cursive Signatures
    # -------------------------------------------------------------
    def filter_signature_components(binary_mask, is_neutral=False):
        num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        sig_mask = np.zeros((h, w), dtype=np.uint8)
        total_sig_area = 0
        max_sig_diag = 0.0
        
        for lbl in range(1, num_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx = int(stats[lbl, cv2.CC_STAT_LEFT])
            cy = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch_comp = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            
            if area < 15:
                continue
                
            # Filter thin border remnants
            if (cw <= 8 and ch_comp >= 35) or (ch_comp <= 8 and cw >= 45):
                continue
                
            fill_ratio = float(area) / float(max(1, cw * ch_comp))
            diag = float(np.hypot(cw, ch_comp))
            
            # Filter printed text letters by size and solidity
            # A printed letter has small size (cw < 45, ch < 45) and high solidity (fill > 0.35)
            if cw < 45 and ch_comp < 45 and fill_ratio > 0.32:
                continue
                
            # Filter OCR label overlap
            if np.any(printed_mask):
                comp_reg = (lbls[cy:cy + ch_comp, cx:cx + cw] == lbl)
                ov = printed_mask[cy:cy + ch_comp, cx:cx + cw][comp_reg] > 0
                if ov.size > 0 and float(np.mean(ov)) > 0.50 and ch_comp < max(45, int(h * 0.15)):
                    continue
                    
            # A signature stroke is:
            # - Large sweeping curve: diag >= 65px or (cw >= 70 and ch_comp >= 20)
            # - Sparse loop: fill_ratio < 0.40
            # - Or compact cursive loop: area >= 30, fill_ratio < 0.38
            is_large_stroke = (diag >= 65 and fill_ratio < 0.45) or (cw >= 80 and ch_comp >= 22)
            is_medium_stroke = (ch_comp >= 18 or cw >= 30) and area >= 35 and fill_ratio < 0.38
            
            if is_large_stroke or is_medium_stroke:
                sig_mask[lbls == lbl] = 255
                total_sig_area += area
                if diag > max_sig_diag:
                    max_sig_diag = diag
                    
        return sig_mask, total_sig_area, max_sig_diag

    blue_sig, blue_area, blue_diag = filter_signature_components(blue_pen_u8, is_neutral=False)
    dark_sig, dark_area, dark_diag = filter_signature_components(neutral_dark_u8, is_neutral=True)
    
    # -------------------------------------------------------------
    # 6. Channel Decision: Which is the true handwriting signature?
    # -------------------------------------------------------------
    # If vivid blue cursive signature is present:
    # On 4530019990: blue_area > 5000, blue_diag > 300 -> Blue signature!
    # On 4530022093: blue ink is stamp (filtered out or no blue cursive), dark_area = 3300, dark_diag = 315 -> Dark signature!
    # On black & white documents: blue_area = 0, dark_area > 500 -> Dark signature!
    
    if blue_area >= 300 and blue_diag >= 70:
        # Check if blue ink is cursive signature
        # Include any touching dark pen junctions
        dil_blue = cv2.dilate(blue_sig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        touching_dark = cv2.bitwise_and(dark_sig, dil_blue)
        final_sig_mask = cv2.bitwise_or(blue_sig, touching_dark)
        is_blue_result = True
        stamp_mask = cv2.bitwise_or(colored_stamp_mask, line_mask)
        leftover_blue = cv2.bitwise_and(blue_pen_u8, cv2.bitwise_not(final_sig_mask))
        stamp_mask = cv2.bitwise_or(stamp_mask, leftover_blue)
    elif dark_area >= 200 and dark_diag >= 60:
        final_sig_mask = dark_sig
        is_blue_result = False
        stamp_mask = cv2.bitwise_or(colored_stamp_mask, blue_pen_u8)
        stamp_mask = cv2.bitwise_or(stamp_mask, line_mask)
    else:
        final_sig_mask = cv2.bitwise_or(blue_sig, dark_sig)
        is_blue_result = (blue_area > dark_area)
        stamp_mask = cv2.bitwise_or(colored_stamp_mask, line_mask)
        
    # Crop tightly around signature
    ys, xs = np.where(final_sig_mask > 0)
    if len(ys) > 0:
        pad = 12
        y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
        x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    else:
        y1, y2, x1, x2 = 0, h, 0, w
        
    tight_sig = final_sig_mask[y1:y2, x1:x2]
    tight_stamp = stamp_mask[y1:y2, x1:x2]
    th, tw = tight_sig.shape
    
    # Render transparent PNG with natural ink color
    out_rgba = np.zeros((th, tw, 4), dtype=np.uint8)
    ink_color = [215, 65, 20] if is_blue_result else [45, 45, 45]
    out_rgba[:, :, :3] = ink_color
    alpha = cv2.GaussianBlur(tight_sig, (3, 3), 0.5)
    out_rgba[:, :, 3] = np.where(tight_sig > 0, np.maximum(alpha, 235), alpha)
    
    # Clean grayscale on pure white background
    out_gray = np.full((th, tw), 255, dtype=np.uint8)
    out_gray[tight_sig > 0] = 30
    
    return {
        "tw": tw, "th": th,
        "ink_pixels": cv2.countNonZero(tight_sig),
        "is_blue": is_blue_result,
        "isolated_rgba": out_rgba,
        "cleaned_gray": out_gray,
        "stamp_mask": tight_stamp
    }

if __name__ == "__main__":
    # Test 1: 4530019990.png
    c1 = cv2.imread("scratch_crop1_4530019990.png")
    r1 = extract_signature_feature_engineering(c1)
    cv2.imwrite("scratch_fe_result_4530019990.png", r1["isolated_rgba"])
    print("4530019990 Result:", f"{r1['tw']}x{r1['th']} px, ink={r1['ink_pixels']}, is_blue={r1['is_blue']}")

    # Test 2: 4530022093.png
    c2 = cv2.imread("scratch_crop2_4530022093.png")
    r2 = extract_signature_feature_engineering(c2)
    cv2.imwrite("scratch_fe_result_4530022093.png", r2["isolated_rgba"])
    print("4530022093 Result:", f"{r2['tw']}x{r2['th']} px, ink={r2['ink_pixels']}, is_blue={r2['is_blue']}")
