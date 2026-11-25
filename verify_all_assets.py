import cv2
import os
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()

LABEL_KEYWORDS = (
    "yetkili", "imza", "firma", "kaşe", "kase", "kaşesi", "kasesi",
    "tedarikçi", "tedarikci", "unvan", "sipariş", "siparis", "authorized",
    "signature", "company", "stamp", "satinalma", "kabul", "ederiz",
    "ketua", "penguji", "kepala", "sekolah", "nip", "pembina", "kasi",
    "direktur", "manager", "purchasing", "approved", "sign", "name"
)

STAMP_KEYWORDS = (
    "standart", "supplies", "ltd", "company", "ticaret", "sirket", "şirketi",
    "sirketi", "paz", "pazarlama", "anonim", "sanayi", "industrial", "corp",
    "inc", "v.d.", "vergi", "tel:", "fax", "sitesi", "guldemir", "malz", "yapi",
    "tic.", "şti.", "sti.", "ltd.", "a.ş.", "a.s.", "şb", "merkez", "dairesi"
)

def extract_signature_feature_engineered(crop_bgr, ocr_blocks=None, crop_origin=(0, 0), padding=12):
    if crop_bgr is None or crop_bgr.size == 0:
        empty = np.zeros((10, 10), dtype=np.uint8)
        return {
            "clean_mask": empty,
            "stamp_mask": empty,
            "cleaned_gray": np.full((10, 10), 255, dtype=np.uint8),
            "isolated_rgba": np.zeros((10, 10, 4), dtype=np.uint8),
            "typography_info": [],
            "is_blue": False
        }

    h, w = crop_bgr.shape[:2]
    ox, oy = crop_origin
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B = crop_bgr[:, :, 0].astype(int)
    G = crop_bgr[:, :, 1].astype(int)
    R = crop_bgr[:, :, 2].astype(int)

    # -------------------------------------------------------------
    # 1. Feature: Form Box Straight Border Lines Suppression
    # -------------------------------------------------------------
    line_mask = np.zeros((h, w), dtype=np.uint8)
    min_line_len = max(90, int(min(h, w) * 0.28))

    # Morphological long horizontal and vertical lines
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_len))
    _, dark_bin = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY_INV)
    h_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, v_kernel)

    # Hough lines for tilted scanner borders
    edges = cv2.Canny(gray, 40, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=min_line_len, maxLineGap=12)
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 8.0 or angle > 172.0 or (82.0 < angle < 98.0):
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=4)

    line_mask = cv2.bitwise_or(line_mask, cv2.bitwise_or(h_lines, v_lines))
    line_mask = cv2.dilate(line_mask, np.ones((3, 3), np.uint8))

    # -------------------------------------------------------------
    # 2. Feature: Chromaticity Stamp & Seal Suppression
    # -------------------------------------------------------------
    # Purple/violet institutional seals
    is_purple_seal = (
        ((H >= 126) & (H <= 168) & (S > 25) & (V > 70)) |
        (((R - G) > 15) & ((B - G) > 15) & (S > 25))
    )
    # Red company stamps/seals
    is_red_stamp = (
        ((H < 12) | (H > 168)) & (S > 35) & ((R - B) > 20) & ((R - G) > 12)
    )
    # Cyan/teal logos (e.g. 'Standart' stamp logo)
    is_cyan_stamp = (
        (H >= 55) & (H <= 98) & (S > 20) & (B - R > 15) & (V > 105)
    )

    chroma_stamp_mask = (is_purple_seal | is_red_stamp | is_cyan_stamp).astype(np.uint8) * 255

    # -------------------------------------------------------------
    # 3. Feature: Printed Text & Corporate Stamp Masking via OCR
    # -------------------------------------------------------------
    ocr_lines = []
    if ocr_blocks:
        for blk in ocr_blocks:
            bx, by, bw, bh = blk.get("bbox", [0, 0, 0, 0])
            rx1 = max(0, bx - ox)
            ry1 = max(0, by - oy)
            rx2 = min(w, (bx + bw) - ox)
            ry2 = min(h, (by + bh) - oy)
            if rx2 > rx1 and ry2 > ry1:
                poly = [[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]]
                ocr_lines.append((poly, blk.get("text", ""), blk.get("confidence", 0.9)))

    try:
        res_crop, _ = ocr(crop_bgr)
        if res_crop:
            ocr_lines.extend(res_crop)
    except Exception:
        pass

    printed_mask = np.zeros((h, w), dtype=np.uint8)
    corporate_stamp_mask = np.zeros((h, w), dtype=np.uint8)
    typography_info = []

    seen_boxes = set()
    for poly, txt, score in ocr_lines:
        poly_np = np.array(poly, dtype=np.int32)
        x_min, y_min = np.min(poly_np, axis=0)
        x_max, y_max = np.max(poly_np, axis=0)
        bw_t, bh_t = x_max - x_min, y_max - y_min
        b_key = (int(x_min // 8), int(y_min // 8), int(bw_t // 8), int(bh_t // 8))
        if b_key in seen_boxes:
            continue
        seen_boxes.add(b_key)

        txt_l = txt.lower()
        is_label = any(kw in txt_l for kw in LABEL_KEYWORDS)
        is_stamp = any(kw in txt_l for kw in STAMP_KEYWORDS)

        font_name = "Sans-serif Form Label" if is_label else ("Stamp Typography" if is_stamp else f"Printed Text ({bh_t}px)")
        typography_info.append({
            "text": txt,
            "font": font_name,
            "font_size_px": int(bh_t),
            "confidence": round(float(score) if score is not None else 0.85, 2),
            "bbox": [int(x_min), int(y_min), int(bw_t), int(bh_t)]
        })

        if is_stamp:
            cv2.fillPoly(corporate_stamp_mask, [poly_np], 255)
        elif is_label or (bh_t < 48 and y_min > int(h * 0.12)):
            cv2.fillPoly(printed_mask, [poly_np], 255)

    corporate_stamp_mask = cv2.dilate(corporate_stamp_mask, np.ones((7, 7), np.uint8))
    printed_mask = cv2.dilate(printed_mask, np.ones((5, 5), np.uint8))

    # -------------------------------------------------------------
    # 4. Feature: Separate Raw Inks (Blue Pen vs Dark Pen)
    # -------------------------------------------------------------
    blue_pen_raw = (
        (((H >= 95) & (H <= 138) & (S > 20) & (V < 246)) | (((B - R) > 15) & (V < 246)))
        & (~is_cyan_stamp) & (~is_purple_seal)
    ).astype(np.uint8) * 255

    neutral_pen_raw = (
        (V < 140) & (S < 65) & (~is_purple_seal) & (~is_red_stamp)
    ).astype(np.uint8) * 255

    # Check if blue ink is predominantly corporate stamp:
    # If blue ink heavily overlaps corporate stamp text, tag that blue component as stamp!
    blue_in_stamp = cv2.countNonZero(cv2.bitwise_and(blue_pen_raw, corporate_stamp_mask))
    blue_total = cv2.countNonZero(blue_pen_raw)
    is_blue_stamp = (blue_in_stamp > 350 and (blue_in_stamp / max(1, blue_total)) > 0.15)

    if is_blue_stamp:
        corporate_stamp_mask = cv2.bitwise_or(corporate_stamp_mask, cv2.bitwise_and(blue_pen_raw, cv2.dilate(corporate_stamp_mask, np.ones((15, 15), np.uint8))))

    # Combined non-signature mask
    non_sig = cv2.bitwise_or(line_mask, cv2.bitwise_or(chroma_stamp_mask, cv2.bitwise_or(printed_mask, corporate_stamp_mask)))

    clean_blue = cv2.bitwise_and(blue_pen_raw, cv2.bitwise_not(non_sig))
    clean_dark = cv2.bitwise_and(neutral_pen_raw, cv2.bitwise_not(non_sig))

    # -------------------------------------------------------------
    # 5. Feature: Cursive Handwriting Component Scorer
    # -------------------------------------------------------------
    def filter_cursive_strokes(bin_img):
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
            # Border remnants
            if (cw <= 5 and ch_c >= 35) or (ch_c <= 5 and cw >= 40):
                continue

            fill = float(a) / float(max(1, cw * ch_c))
            diag = float(np.hypot(cw, ch_c))

            # Small compact printed characters
            if cw < 45 and ch_c < 45 and fill > 0.32:
                continue

            # Internal hole count (Stamps have many enclosed character holes)
            comp_crop = (lbls[cy:cy + ch_c, cx:cx + cw] == lbl).astype(np.uint8) * 255
            cnts, hier = cv2.findContours(comp_crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            holes = sum(1 for he in hier[0] if he[3] >= 0) if hier is not None else 0
            if holes >= 15:
                continue

            # Cursive signature strokes:
            # Sweeping curves, loops, or medium handwriting fragments
            is_large = (diag >= 55 and fill < 0.45) or (cw >= 65 and ch_c >= 18)
            is_med = (ch_c >= 18 or cw >= 28) and a >= 35 and fill < 0.38

            if is_large or is_med:
                sig_out[lbls == lbl] = 255
                total_a += a
                if diag > max_d:
                    max_d = diag

        return sig_out, total_a, max_d

    blue_sig, blue_a, blue_d = filter_cursive_strokes(clean_blue)
    dark_sig, dark_a, dark_d = filter_cursive_strokes(clean_dark)

    # -------------------------------------------------------------
    # 6. Feature: Adaptive Handwriting Channel Decision
    # -------------------------------------------------------------
    blue_hw_score = blue_a * (blue_d / 100.0) if not is_blue_stamp else 0.0
    dark_hw_score = dark_a * (dark_d / 100.0)

    print(f"  Score: Blue={blue_hw_score:.1f} (a={blue_a}, d={blue_d:.1f}), Dark={dark_hw_score:.1f} (a={dark_a}, d={dark_d:.1f}), blue_stamp={is_blue_stamp}")

    if blue_hw_score >= 150 and blue_hw_score >= dark_hw_score:
        # Pen crossed dark lines: recapture touching junctions
        dil = cv2.dilate(blue_sig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        touching = cv2.bitwise_and(clean_dark, dil)
        final_sig = cv2.bitwise_or(blue_sig, touching)
        is_blue = True
    elif dark_hw_score >= 100 or dark_a >= 150:
        final_sig = dark_sig
        is_blue = False
    elif blue_a >= 150 and not is_blue_stamp:
        final_sig = blue_sig
        is_blue = True
    else:
        final_sig = cv2.bitwise_or(blue_sig, dark_sig)
        is_blue = (blue_a > dark_a)

    # Smooth junctions and restore stroke continuity
    final_sig = cv2.morphologyEx(final_sig, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # Crop tightly
    ys, xs = np.where(final_sig > 0)
    if len(ys) > 0:
        y1, y2 = max(0, int(ys.min()) - padding), min(h, int(ys.max()) + padding + 1)
        x1, x2 = max(0, int(xs.min()) - padding), min(w, int(xs.max()) + padding + 1)
    else:
        y1, y2, x1, x2 = 0, h, 0, w

    tight_sig = final_sig[y1:y2, x1:x2]
    tight_stamp = non_sig[y1:y2, x1:x2]
    th, tw = tight_sig.shape

    # Transparent PNG
    out_rgba = np.zeros((th, tw, 4), dtype=np.uint8)
    ink_color = [215, 65, 20] if is_blue else [45, 45, 45]
    out_rgba[:, :, :3] = ink_color
    alpha = cv2.GaussianBlur(tight_sig, (3, 3), 0.5)
    out_rgba[:, :, 3] = np.where(tight_sig > 0, np.maximum(alpha, 235), alpha)

    # Grayscale clean B&W
    out_gray = np.full((th, tw), 255, dtype=np.uint8)
    out_gray[tight_sig > 0] = 30

    return {
        "clean_mask": tight_sig,
        "stamp_mask": tight_stamp,
        "cleaned_gray": out_gray,
        "isolated_rgba": out_rgba,
        "typography_info": typography_info,
        "is_blue": is_blue,
        "ink_pixels": cv2.countNonZero(tight_sig),
        "tw": tw, "th": th
    }

if __name__ == "__main__":
    print("=== Testing 4530019990.png ===")
    c1 = cv2.imread("scratch_crop1_4530019990.png")
    r1 = extract_signature_feature_engineered(c1)
    cv2.imwrite("scratch_fe_verified_4530019990.png", r1["isolated_rgba"])
    print(f"4530019990: {r1['tw']}x{r1['th']}, ink={r1['ink_pixels']}, blue={r1['is_blue']}")

    print("\n=== Testing 4530022093.png ===")
    c2 = cv2.imread("scratch_crop2_4530022093.png")
    r2 = extract_signature_feature_engineered(c2)
    cv2.imwrite("scratch_fe_verified_4530022093.png", r2["isolated_rgba"])
    print(f"4530022093: {r2['tw']}x{r2['th']}, ink={r2['ink_pixels']}, blue={r2['is_blue']}")

    print("\n=== Testing PO 4630006972.png ===")
    po_img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\PO 4630006972.png")
    h3, w3 = po_img.shape[:2]
    c3 = po_img[int(h3*0.75):int(h3*0.95), int(w3*0.55):int(w3*0.95)]
    r3 = extract_signature_feature_engineered(c3)
    cv2.imwrite("scratch_fe_verified_PO4630006972.png", r3["isolated_rgba"])
    print(f"PO 4630006972: {r3['tw']}x{r3['th']}, ink={r3['ink_pixels']}, blue={r3['is_blue']}")
