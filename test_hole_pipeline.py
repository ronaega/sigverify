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
    "inc", "v.d.", "vergi", "tel:", "fax", "sitesi", "guldemir", "malz", "yapi"
)

def test_feature_pipeline(crop_bgr, doc_name=""):
    h, w = crop_bgr.shape[:2]
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B = crop_bgr[:, :, 0].astype(int)
    G = crop_bgr[:, :, 1].astype(int)
    R = crop_bgr[:, :, 2].astype(int)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Straight Form Box Lines Removal
    line_mask = np.zeros((h, w), dtype=np.uint8)
    min_line_len = max(35, int(min(h, w) * 0.12))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_len))
    _, dark_bin = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    h_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, v_kernel)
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

    # 2. Chromatic Stamps (Purple seals, Red stamps, Cyan logos)
    is_purple = (((H >= 126) & (H <= 168) & (S > 25) & (V > 75)) | (((R - G) > 16) & ((B - G) > 16) & (S > 25)))
    is_red = (((H < 12) | (H > 168)) & (S > 35) & ((R - B) > 25) & ((R - G) > 15))
    is_cyan = ((H >= 55) & (H <= 98) & (S > 20) & (B - R > 15) & (V > 120))
    chroma_mask = (is_purple | is_red | is_cyan).astype(np.uint8) * 255

    # 3. Printed Labels & Corporate Stamp OCR Mask
    ocr_res, _ = ocr(crop_bgr)
    printed_stamp_mask = np.zeros((h, w), dtype=np.uint8)
    if ocr_res:
        for poly, text, score in ocr_res:
            txt_lower = text.lower()
            poly_arr = np.array(poly, dtype=np.int32)
            x_min, y_min = np.min(poly_arr, axis=0)
            x_max, y_max = np.max(poly_arr, axis=0)
            lh = y_max - y_min
            is_label = any(kw in txt_lower for kw in LABEL_KEYWORDS)
            is_stamp = any(kw in txt_lower for kw in STAMP_KEYWORDS)
            if is_label or is_stamp or (lh < 45 and y_min > int(h * 0.15)):
                cv2.fillPoly(printed_stamp_mask, [poly_arr], 255)

    printed_stamp_mask = cv2.dilate(printed_stamp_mask, np.ones((5, 5), np.uint8))
    non_sig = cv2.bitwise_or(line_mask, cv2.bitwise_or(chroma_mask, printed_stamp_mask))

    # 4. Raw Inks
    blue_pen = ((((H >= 100) & (H <= 138) & (S > 22) & (V < 246)) | (((B - R) > 15) & (V < 246))) & (~is_cyan) & (~is_purple)).astype(np.uint8) * 255
    neutral_pen = ((V < 140) & (S < 65) & (~is_purple) & (~is_red)).astype(np.uint8) * 255

    clean_blue = cv2.bitwise_and(blue_pen, cv2.bitwise_not(non_sig))
    clean_dark = cv2.bitwise_and(neutral_pen, cv2.bitwise_not(non_sig))

    # 5. Connected Component Filtering with Topology / Hole Count
    def filter_components(bin_img, name=""):
        num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
        sig_out = np.zeros((h, w), dtype=np.uint8)
        total_a = 0
        max_d = 0.0
        
        for lbl in range(1, num_l):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            cx = int(stats[lbl, cv2.CC_STAT_LEFT])
            cy = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if a < 20:
                continue
            if (cw <= 6 and ch_c >= 30) or (ch_c <= 6 and cw >= 35):
                continue
                
            fill = float(a) / float(max(1, cw * ch_c))
            diag = float(np.hypot(cw, ch_c))
            
            # Printed characters
            if cw < 45 and ch_c < 45 and fill > 0.32:
                continue
                
            # Count internal holes
            comp_crop = (lbls[cy:cy + ch_c, cx:cx + cw] == lbl).astype(np.uint8) * 255
            cnts, hier = cv2.findContours(comp_crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            holes = sum(1 for he in hier[0] if he[3] >= 0) if hier is not None else 0
            
            # Corporate stamps have many holes (> 15)
            if holes >= 15:
                continue
                
            is_large = (diag >= 55 and fill < 0.45) or (cw >= 65 and ch_c >= 18)
            is_med = (ch_c >= 18 or cw >= 28) and a >= 35 and fill < 0.38
            
            if is_large or is_med:
                sig_out[lbls == lbl] = 255
                total_a += a
                if diag > max_d:
                    max_d = diag
        return sig_out, total_a, max_d

    blue_sig, blue_a, blue_d = filter_components(clean_blue, "blue")
    dark_sig, dark_a, dark_d = filter_components(clean_dark, "dark")

    # 6. Channel Selection
    # A true signature stroke has large diagonal (>= 60) and area (>= 200)
    print(f"[{doc_name}] Blue sig area={blue_a}, diag={blue_d:.1f} | Dark sig area={dark_a}, diag={dark_d:.1f}")
    
    if blue_a >= 300 and blue_d >= 70:
        dil = cv2.dilate(blue_sig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        touching = cv2.bitwise_and(clean_dark, dil)
        final_sig = cv2.bitwise_or(blue_sig, touching)
        is_blue = True
    elif dark_a >= 150 and dark_d >= 50:
        final_sig = dark_sig
        is_blue = False
    elif blue_a >= 150:
        final_sig = blue_sig
        is_blue = True
    else:
        final_sig = cv2.bitwise_or(blue_sig, dark_sig)
        is_blue = (blue_a > dark_a)

    ys, xs = np.where(final_sig > 0)
    if len(ys) > 0:
        pad = 12
        y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
        x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    else:
        y1, y2, x1, x2 = 0, h, 0, w

    tight_sig = final_sig[y1:y2, x1:x2]
    th, tw = tight_sig.shape
    out_rgba = np.zeros((th, tw, 4), dtype=np.uint8)
    ink_color = [215, 65, 20] if is_blue else [45, 45, 45]
    out_rgba[:, :, :3] = ink_color
    alpha = cv2.GaussianBlur(tight_sig, (3, 3), 0.5)
    out_rgba[:, :, 3] = np.where(tight_sig > 0, np.maximum(alpha, 235), alpha)
    return out_rgba, is_blue, cv2.countNonZero(tight_sig), tw, th

# Test 1: 4530019990
c1 = cv2.imread("scratch_crop1_4530019990.png")
r1_img, r1_b, r1_px, r1_w, r1_h = test_feature_pipeline(c1, "4530019990")
cv2.imwrite("scratch_res_4530019990.png", r1_img)
print(f"  Result 4530019990: {r1_w}x{r1_h}, ink={r1_px}, is_blue={r1_b}")

# Test 2: 4530022093
c2 = cv2.imread("scratch_crop2_4530022093.png")
r2_img, r2_b, r2_px, r2_w, r2_h = test_feature_pipeline(c2, "4530022093")
cv2.imwrite("scratch_res_4530022093.png", r2_img)
print(f"  Result 4530022093: {r2_w}x{r2_h}, ink={r2_px}, is_blue={r2_b}")

# Test 3: PO 4630006972
po_img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\PO 4630006972.png")
h3, w3 = po_img.shape[:2]
c3 = po_img[int(h3*0.75):int(h3*0.95), int(w3*0.55):int(w3*0.95)]
r3_img, r3_b, r3_px, r3_w, r3_h = test_feature_pipeline(c3, "PO 4630006972")
cv2.imwrite("scratch_res_PO4630006972.png", r3_img)
print(f"  Result PO 4630006972: {r3_w}x{r3_h}, ink={r3_px}, is_blue={r3_b}")
