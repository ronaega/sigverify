import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
c2 = cv2.imread("scratch_crop2_4530022093.png")
h, w = c2.shape[:2]

# Run OCR on c2
ocr_res, _ = ocr(c2)
stamp_text_mask = np.zeros((h, w), dtype=np.uint8)
for poly, txt, score in ocr_res:
    poly_np = np.array(poly, dtype=np.int32)
    # Check if text is stamp corporate info
    txt_l = txt.lower()
    print("OCR text:", txt)
    # Most text inside this crop is corporate stamp text!
    # "yetkili", "guldemir", "tic", "sti", "demiriler", "tel", "fax", "davutpasa", "4530022093"
    if not any(k in txt_l for k in ["imza"]): # don't mask if pure signature text
        cv2.fillPoly(stamp_text_mask, [poly_np], 255)

stamp_text_mask = cv2.dilate(stamp_text_mask, np.ones((7, 7), np.uint8))

# Also extract rectangular stamp frame lines / box lines
gray = cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY)
_, bin_dark = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)

h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
h_lines = cv2.morphologyEx(bin_dark, cv2.MORPH_OPEN, h_kernel)
v_lines = cv2.morphologyEx(bin_dark, cv2.MORPH_OPEN, v_kernel)
rect_lines = cv2.bitwise_or(h_lines, v_lines)
rect_lines = cv2.dilate(rect_lines, np.ones((5, 5), np.uint8))

# Combined stamp & frame mask
stamp_and_frame = cv2.bitwise_or(stamp_text_mask, rect_lines)

# Now subtract stamp_and_frame from all ink!
hsv = cv2.cvtColor(c2, cv2.COLOR_BGR2HSV)
all_ink = ((hsv[:, :, 2] < 220) & ((hsv[:, :, 1] > 15) | (hsv[:, :, 2] < 160))).astype(np.uint8) * 255
remaining_ink = cv2.bitwise_and(all_ink, cv2.bitwise_not(stamp_and_frame))

# Now let us find connected components in remaining_ink!
num_lbls, lbls, stats, _ = cv2.connectedComponentsWithStats(remaining_ink, connectivity=8)
print(f"Remaining components: {num_lbls}")
comps = []
for i in range(1, num_lbls):
    a = stats[i, cv2.CC_STAT_AREA]
    if a < 25:
        continue
    x = stats[i, cv2.CC_STAT_LEFT]
    y = stats[i, cv2.CC_STAT_TOP]
    cw = stats[i, cv2.CC_STAT_WIDTH]
    ch = stats[i, cv2.CC_STAT_HEIGHT]
    fill = a / max(1, cw * ch)
    diag = np.hypot(cw, ch)
    comps.append((i, a, x, y, cw, ch, diag, fill))

comps.sort(key=lambda c: c[1], reverse=True)
for c in comps[:10]:
    print(f"  Comp #{c[0]}: area={c[1]}, bbox=({c[2]},{c[3]},{c[4]},{c[5]}), diag={c[6]:.1f}, fill={c[7]:.2f}")

# Save the top cursive component
if comps:
    top_c = comps[0]
    top_mask = (lbls == top_c[0]).astype(np.uint8) * 255
    cv2.imwrite("scratch_c2_top_remaining.png", top_mask)
