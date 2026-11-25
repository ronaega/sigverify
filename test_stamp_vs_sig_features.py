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
    "inc", "v.d.", "vergi", "tel:", "fax", "sitesi", "guldemir", "malz", "yapi",
    "tic.", "şti.", "sti.", "ltd.", "a.ş.", "a.s.", "şb", "merkez"
)

def analyze_crop_features(crop_bgr, name="crop"):
    h, w = crop_bgr.shape[:2]
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B = crop_bgr[:, :, 0].astype(int)
    G = crop_bgr[:, :, 1].astype(int)
    R = crop_bgr[:, :, 2].astype(int)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    print(f"\n==================== {name} ({w}x{h}) ====================")
    
    # 1. OCR text extraction
    ocr_res, _ = ocr(crop_bgr)
    stamp_text_boxes = []
    label_text_boxes = []
    if ocr_res:
        for poly, txt, score in ocr_res:
            poly_np = np.array(poly, dtype=np.int32)
            x_min, y_min = np.min(poly_np, axis=0)
            x_max, y_max = np.max(poly_np, axis=0)
            txt_lower = txt.lower()
            is_stamp = any(kw in txt_lower for kw in STAMP_KEYWORDS)
            is_label = any(kw in txt_lower for kw in LABEL_KEYWORDS)
            score_val = float(score) if score is not None else 0.0
            print(f"  OCR: '{txt}' [score={score_val:.2f}, stamp={is_stamp}, label={is_label}] at ({x_min},{y_min},{x_max-x_min},{y_max-y_min})")
            if is_stamp:
                stamp_text_boxes.append((x_min, y_min, x_max - x_min, y_max - y_min, poly_np))
            if is_label:
                label_text_boxes.append((x_min, y_min, x_max - x_min, y_max - y_min, poly_np))

    # 2. Straight form lines (Hough & Morphological)
    line_mask = np.zeros((h, w), dtype=np.uint8)
    min_line_len = max(35, int(min(h, w) * 0.12))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_len))
    _, dark_bin = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    h_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, v_kernel)
    line_mask = cv2.bitwise_or(h_lines, v_lines)
    edges = cv2.Canny(gray, 40, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40, minLineLength=min_line_len, maxLineGap=8)
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 10.0 or angle > 170.0 or (80.0 < angle < 100.0):
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=9)
    line_mask = cv2.dilate(line_mask, np.ones((5, 5), np.uint8))
    print(f"  Straight form line pixels: {cv2.countNonZero(line_mask)}")

    # 3. Separate Blue vs Dark ink channels
    # Cyan/teal stamp: H in [55, 98], S > 20, B - R > 15
    is_cyan = (H >= 55) & (H <= 98) & (S > 20) & (B - R > 15) & (V > 100)
    is_purple = ((H >= 126) & (H <= 168) & (S > 25) & (V > 75)) | (((R - G) > 16) & ((B - G) > 16) & (S > 25))
    is_red = ((H < 12) | (H > 168)) & (S > 35) & ((R - B) > 25) & ((R - G) > 15)

    blue_raw = (((H >= 95) & (H <= 138) & (S > 20) & (V < 246)) | (((B - R) > 15) & (V < 246))) & (~is_cyan) & (~is_purple)
    dark_raw = (V < 140) & (S < 65) & (~is_purple) & (~is_red)

    blue_ink = (blue_raw.astype(np.uint8) * 255)
    dark_ink = cv2.bitwise_and(dark_raw.astype(np.uint8) * 255, cv2.bitwise_not(line_mask))

    print(f"  Raw Blue ink px: {cv2.countNonZero(blue_ink)}, Raw Dark ink px: {cv2.countNonZero(dark_ink)}")

    # 4. Check stamp overlap with Blue vs Dark
    # How much of blue ink overlaps stamp text vs how much of dark ink overlaps stamp text?
    stamp_mask = np.zeros((h, w), dtype=np.uint8)
    for bx, by, bw, bh, poly_np in stamp_text_boxes:
        cv2.fillPoly(stamp_mask, [poly_np], 255)
    stamp_mask = cv2.dilate(stamp_mask, np.ones((9, 9), np.uint8))

    blue_in_stamp = cv2.countNonZero(cv2.bitwise_and(blue_ink, stamp_mask))
    dark_in_stamp = cv2.countNonZero(cv2.bitwise_and(dark_ink, stamp_mask))
    print(f"  Blue in stamp text: {blue_in_stamp}, Dark in stamp text: {dark_in_stamp}")

    # 5. Measure hole / loop counts in Blue vs Dark connected components
    def measure_ink_features(ink_mask, channel_name):
        num_lbls, lbls, stats, centroids = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
        print(f"  Channel [{channel_name}]: {num_lbls - 1} components")
        candidates = []
        for lbl in range(1, num_lbls):
            area = stats[lbl, cv2.CC_STAT_AREA]
            cw = stats[lbl, cv2.CC_STAT_WIDTH]
            ch_c = stats[lbl, cv2.CC_STAT_HEIGHT]
            cx = stats[lbl, cv2.CC_STAT_LEFT]
            cy = stats[lbl, cv2.CC_STAT_TOP]
            if area < 25:
                continue
            fill = area / max(1, cw * ch_c)
            diag = np.hypot(cw, ch_c)
            # Count internal holes inside this component using RETR_CCOMP
            comp_crop = (lbls[cy:cy + ch_c, cx:cx + cw] == lbl).astype(np.uint8) * 255
            contours, hier = cv2.findContours(comp_crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            hole_count = 0
            if hier is not None:
                # hier is [Next, Previous, First_Child, Parent]
                # A hole has a non-negative Parent
                for h_entry in hier[0]:
                    if h_entry[3] >= 0:
                        hole_count += 1
            candidates.append({
                "lbl": lbl, "area": area, "diag": diag, "fill": fill,
                "holes": hole_count, "cw": cw, "ch": ch_c, "cx": cx, "cy": cy
            })
        candidates.sort(key=lambda x: x["area"], reverse=True)
        for c in candidates[:5]:
            print(f"    Comp #{c['lbl']}: area={c['area']}, diag={c['diag']:.1f}, fill={c['fill']:.2f}, holes={c['holes']}, bbox=({c['cx']},{c['cy']},{c['cw']},{c['ch']})")
        return candidates

    blue_comps = measure_ink_features(blue_ink, "BLUE")
    dark_comps = measure_ink_features(dark_ink, "DARK")

analyze_crop_features(cv2.imread("scratch_crop1_4530019990.png"), "4530019990")
analyze_crop_features(cv2.imread("scratch_crop2_4530022093.png"), "4530022093")
po_img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\PO 4630006972.png")
h3, w3 = po_img.shape[:2]
c3 = po_img[int(h3*0.75):int(h3*0.95), int(w3*0.55):int(w3*0.95)]
analyze_crop_features(c3, "PO 4630006972")
