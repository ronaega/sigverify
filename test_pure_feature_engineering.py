import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()

LABEL_KEYWORDS = (
    "yetkili", "imza", "firma", "kaşe", "kase", "kaşesi", "kasesi",
    "tedarikçi", "tedarikci", "unvan", "sipariş", "siparis", "authorized",
    "signature", "company", "stamp", "satinalma", "kabul", "ederiz",
    "ketua", "penguji", "kepala", "sekolah", "nip", "pembina", "kasi"
)

STAMP_KEYWORDS = (
    "standart", "supplies", "ltd", "company", "ticaret", "sirket", "şirketi",
    "sirketi", "paz", "pazarlama", "anonim", "sanayi", "industrial", "corp",
    "inc", "v.d.", "vergi", "tel:", "fax", "sitesi", "guldemir", "malz"
)

def clean_signature_feature_engineering(crop_bgr):
    h, w = crop_bgr.shape[:2]
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B = crop_bgr[:, :, 0].astype(int)
    G = crop_bgr[:, :, 1].astype(int)
    R = crop_bgr[:, :, 2].astype(int)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    
    # -------------------------------------------------------------
    # Feature 1: Form Box Lines & Border Removal
    # -------------------------------------------------------------
    line_mask = np.zeros((h, w), dtype=np.uint8)
    min_line_len = max(35, int(min(h, w) * 0.12))
    
    # Morphological straight line filters
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_len))
    _, dark_bin = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    h_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, v_kernel)
    
    # Hough lines for tilted scanner borders
    edges = cv2.Canny(gray, 40, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40, minLineLength=min_line_len, maxLineGap=8)
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 10.0 or angle > 170.0 or (80.0 < angle < 100.0):
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=9)
                
    line_mask = cv2.bitwise_or(line_mask, cv2.bitwise_or(h_lines, v_lines))
    line_mask = cv2.dilate(line_mask, np.ones((5, 5), np.uint8))
    
    # -------------------------------------------------------------
    # Feature 2: Chromaticity Stamp & Seal Removal
    # -------------------------------------------------------------
    # Purple/violet seal
    is_purple_seal = (
        ((H >= 126) & (H <= 168) & (S > 25) & (V > 75)) |
        (((R - G) > 16) & ((B - G) > 16) & (S > 25))
    )
    # Red stamp
    is_red_stamp = (
        ((H < 12) | (H > 168)) & (S > 35) & ((R - B) > 25) & ((R - G) > 15)
    )
    # Cyan/teal stamp (e.g. Standart logo)
    is_cyan_stamp = (
        (H >= 55) & (H <= 98) & (S > 20) & (B - R > 15) & (V > 120)
    )
    chroma_stamp_mask = (is_purple_seal | is_red_stamp | is_cyan_stamp).astype(np.uint8) * 255
    
    # -------------------------------------------------------------
    # Feature 3: Printed Text & Corporate Stamp Mask via Crop OCR
    # -------------------------------------------------------------
    # Run OCR on crop to find text labels and stamp lines
    ocr_res, _ = ocr(crop_bgr)
    printed_stamp_mask = np.zeros((h, w), dtype=np.uint8)
    
    if ocr_res:
        for poly, text, score in ocr_res:
            txt_lower = text.lower()
            poly_arr = np.array(poly, dtype=np.int32)
            x_min, y_min = np.min(poly_arr, axis=0)
            x_max, y_max = np.max(poly_arr, axis=0)
            lh = y_max - y_min
            
            # If text matches form labels OR stamp corporate details:
            is_label = any(kw in txt_lower for kw in LABEL_KEYWORDS)
            is_stamp = any(kw in txt_lower for kw in STAMP_KEYWORDS)
            
            # Form labels and small text lines are printed content
            if is_label or is_stamp or (lh < 45 and y_min > int(h * 0.15)):
                # Fill polygon
                cv2.fillPoly(printed_stamp_mask, [poly_arr], 255)
                
    # Expand printed mask slightly (4px) to cover letter antialiasing
    printed_stamp_mask = cv2.dilate(printed_stamp_mask, np.ones((5, 5), np.uint8))
    
    # Combined non-signature mask (form lines + colored stamps + printed labels & stamp text)
    non_sig_mask = cv2.bitwise_or(line_mask, cv2.bitwise_or(chroma_stamp_mask, printed_stamp_mask))
    
    # -------------------------------------------------------------
    # Feature 4: Raw Ink Extraction (Blue Ballpoint vs Neutral Dark Pen)
    # -------------------------------------------------------------
    # Blue pen ink:
    blue_pen = (
        (((H >= 100) & (H <= 138) & (S > 22) & (V < 246)) | (((B - R) > 15) & (V < 246)))
        & (~is_cyan_stamp) & (~is_purple_seal)
    ).astype(np.uint8) * 255
    
    # Neutral dark ink (black pen):
    neutral_pen = ((V < 140) & (S < 65) & (~is_purple_seal) & (~is_red_stamp)).astype(np.uint8) * 255
    
    # Subtract non-signature mask (lines, stamps, printed text)
    clean_blue = cv2.bitwise_and(blue_pen, cv2.bitwise_not(non_sig_mask))
    clean_dark = cv2.bitwise_and(neutral_pen, cv2.bitwise_not(non_sig_mask))
    
    # -------------------------------------------------------------
    # Feature 5: Curvilinear Handwriting Morphological Filtering
    # -------------------------------------------------------------
    def filter_cursive_strokes(binary_mask):
        num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        sig_out = np.zeros((h, w), dtype=np.uint8)
        total_a = 0
        max_d = 0.0
        
        for lbl in range(1, num_l):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            cx = int(stats[lbl, cv2.CC_STAT_LEFT])
            cy = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            
            if a < 15:
                continue
            if (cw <= 8 and ch_c >= 35) or (ch_c <= 8 and cw >= 45):
                continue
                
            fill = float(a) / float(max(1, cw * ch_c))
            diag = float(np.hypot(cw, ch_c))
            
            # Reject small compact letters (w < 45, h < 45, fill > 0.35)
            if cw < 45 and ch_c < 45 and fill > 0.35:
                continue
                
            # Keep cursive signature strokes:
            # Sweeping curves, loops, or medium connected handwriting fragments
            is_large = (diag >= 60 and fill < 0.45) or (cw >= 70 and ch_c >= 20)
            is_med = (ch_c >= 18 or cw >= 30) and a >= 35 and fill < 0.38
            
            if is_large or is_med:
                sig_out[lbls == lbl] = 255
                total_a += a
                if diag > max_d:
                    max_d = diag
                    
        return sig_out, total_a, max_d

    blue_sig, blue_a, blue_d = filter_cursive_strokes(clean_blue)
    dark_sig, dark_a, dark_d = filter_cursive_strokes(clean_dark)
    
    # -------------------------------------------------------------
    # Feature 6: Channel Dominance Decision
    # -------------------------------------------------------------
    # If vivid blue handwriting exists (e.g. 4530019990):
    if blue_a >= 300 and blue_d >= 70:
        # Include touching dark junctions (where pen crossed dark lines)
        dil = cv2.dilate(blue_sig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        touching = cv2.bitwise_and(dark_sig, dil)
        final_sig = cv2.bitwise_or(blue_sig, touching)
        is_blue_ink = True
    elif dark_a >= 200 and dark_d >= 60:
        final_sig = dark_sig
        is_blue_ink = False
    else:
        final_sig = cv2.bitwise_or(blue_sig, dark_sig)
        is_blue_ink = (blue_a > dark_a)
        
    # Crop tightly around signature
    ys, xs = np.where(final_sig > 0)
    if len(ys) > 0:
        pad = 12
        y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
        x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    else:
        y1, y2, x1, x2 = 0, h, 0, w
        
    tight_sig = final_sig[y1:y2, x1:x2]
    th, tw = tight_sig.shape
    
    # Transparent PNG rendition
    out_rgba = np.zeros((th, tw, 4), dtype=np.uint8)
    ink_color = [215, 65, 20] if is_blue_ink else [45, 45, 45]
    out_rgba[:, :, :3] = ink_color
    alpha = cv2.GaussianBlur(tight_sig, (3, 3), 0.5)
    out_rgba[:, :, 3] = np.where(tight_sig > 0, np.maximum(alpha, 235), alpha)
    
    # Grayscale clean B&W
    out_gray = np.full((th, tw), 255, dtype=np.uint8)
    out_gray[tight_sig > 0] = 30
    
    return {
        "tw": tw, "th": th,
        "ink_pixels": cv2.countNonZero(tight_sig),
        "is_blue": is_blue_ink,
        "isolated_rgba": out_rgba,
        "cleaned_gray": out_gray
    }

if __name__ == "__main__":
    # Test 1: 4530019990.png
    c1 = cv2.imread("scratch_crop1_4530019990.png")
    r1 = clean_signature_feature_engineering(c1)
    cv2.imwrite("scratch_fe2_4530019990.png", r1["isolated_rgba"])
    print(f"4530019990: {r1['tw']}x{r1['th']} px, ink={r1['ink_pixels']}, blue={r1['is_blue']}")

    # Test 2: 4530022093.png
    c2 = cv2.imread("scratch_crop2_4530022093.png")
    r2 = clean_signature_feature_engineering(c2)
    cv2.imwrite("scratch_fe2_4530022093.png", r2["isolated_rgba"])
    print(f"4530022093: {r2['tw']}x{r2['th']} px, ink={r2['ink_pixels']}, blue={r2['is_blue']}")

    # Test 3: PO 4630006972.png
    po_img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\PO 4630006972.png")
    h3, w3 = po_img.shape[:2]
    c3 = po_img[int(h3*0.75):int(h3*0.95), int(w3*0.55):int(w3*0.95)]
    r3 = clean_signature_feature_engineering(c3)
    cv2.imwrite("scratch_fe2_PO4630006972.png", r3["isolated_rgba"])
    print(f"PO 4630006972: {r3['tw']}x{r3['th']} px, ink={r3['ink_pixels']}, blue={r3['is_blue']}")
