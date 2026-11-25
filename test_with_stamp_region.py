import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

crop = cv2.imread("scratch_crop_4530019990.png")
h, w = crop.shape[:2]

# Step 1: Signature region (crop)
# Detected stamp region relative to crop:
# Crop origin was [1363, 2857]
# Stamp was [1810, 2990, 502, 320]
# Relative stamp:
sx = 1810 - 1363 # 447
sy = 2990 - 2857 # 133
sw = 502
sh = 320

# Step 2: Recreate stamp and all text with font/size
recreated_stamp = np.zeros((h, w), dtype=np.uint8)

# 2a. Run OCR on the high-res crop
ocr = RapidOCR()
crop_ocr, _ = ocr(crop)
if crop_ocr:
    for line in crop_ocr:
        poly, text, score = line
        poly = np.array(poly, dtype=np.int32)
        ymin = np.min(poly[:, 1])
        # Only mask text below the high cursive arch (Y > 160)
        if ymin >= 160 or any(k in text.lower() for k in ["kabul", "ederiz", "imza", "kase", "kaşe", "ticaret", "sirket", "şirket"]):
            cv2.fillPoly(recreated_stamp, [poly], 255)

# Dilate text mask by 4px to cover antialiased edges
recreated_stamp = cv2.dilate(recreated_stamp, np.ones((7, 7), np.uint8))

# 2b. The stamp region: in the stamp area [sy..sy+sh, sx..sx+sw],
# Recreate the stamp letters!
# In the stamp area, stamp letters are cyan/cerulean blue ink (B - R in [5..45], V < 235)
stamp_roi = crop[sy:sy+sh, sx:sx+sw]
s_hsv = cv2.cvtColor(stamp_roi, cv2.COLOR_BGR2HSV)
s_b = stamp_roi[:, :, 0].astype(int)
s_r = stamp_roi[:, :, 2].astype(int)
s_v = s_hsv[:, :, 2]
s_h = s_hsv[:, :, 0]
s_s = s_hsv[:, :, 1]

# In the stamp area, anything with stamp cyan/blue hue or low saturation is stamp ink:
is_stamp_ink = ((s_h < 95) | (s_s < 70) | ((s_b - s_r) < 40)) & (s_v < 235)
recreated_stamp[sy:sy+sh, sx:sx+sw] = cv2.bitwise_or(
    recreated_stamp[sy:sy+sh, sx:sx+sw],
    (is_stamp_ink.astype(np.uint8) * 255)
)

# 2c. Recreate form rectangular box straight borders
lines_mask = np.zeros((h, w), dtype=np.uint8)
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 40, 140)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=45, minLineLength=45, maxLineGap=8)
if lines is not None:
    for l in lines:
        x1, y1, x2, y2 = l[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 10.0 or angle > 170.0 or (80.0 < angle < 100.0):
            cv2.line(lines_mask, (x1, y1), (x2, y2), 255, thickness=9)

recreated_stamp = cv2.bitwise_or(recreated_stamp, lines_mask)
cv2.imwrite("scratch_step2_recreated.png", recreated_stamp)

# Step 3: Remove anything covered by recreated stamp
# Pure royal-blue ballpoint pen:
pen_bool = (((s_hsv := cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))[:,:,0] >= 95) & 
            (s_hsv[:,:,0] <= 135) & 
            (s_hsv[:,:,1] > 22) & 
            (s_hsv[:,:,2] < 245)) | \
           (((crop[:,:,0].astype(int) - crop[:,:,2].astype(int)) > 12) & (s_hsv[:,:,2] < 245))
pen_u8 = pen_bool.astype(np.uint8) * 255

uncovered_signature = cv2.bitwise_and(pen_u8, cv2.bitwise_not(recreated_stamp))
cv2.imwrite("scratch_step3_uncovered.png", uncovered_signature)

# Step 4: Following human behaviour, regenerate signature starting from one side so there is no hole / broken line
from test_enhanced_cleaner import EnhancedCropCleaner
cleaner = EnhancedCropCleaner()
regenerated = cleaner.regenerate_signature_continuous_trajectory(uncovered_signature, max_gap=65)

# Render on crisp transparent BGRA
ys, xs = np.where(regenerated > 0)
pad = 12
y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

tight_sig = regenerated[y1:y2, x1:x2]
tight_bgr = crop[y1:y2, x1:x2]
th, tw = tight_sig.shape

rgba = cv2.cvtColor(tight_bgr, cv2.COLOR_BGR2BGRA)
alpha = cv2.GaussianBlur(tight_sig, (3, 3), 0.5)
alpha = np.where(tight_sig > 0, np.maximum(alpha, 240), 0)
rgba[:, :, 3] = alpha
cv2.imwrite("scratch_step4_final_iso.png", rgba)

# Also render in solid royal blue
blue_vis = np.zeros((th, tw, 4), dtype=np.uint8)
blue_vis[tight_sig > 0] = [215, 60, 20, 255]
cv2.imwrite("scratch_step4_blue_iso.png", blue_vis)

print("Step 4 complete!")
