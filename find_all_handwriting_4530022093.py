import cv2
import numpy as np

img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\4530022093.png")
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
B = img[:, :, 0].astype(int)
G = img[:, :, 1].astype(int)
R = img[:, :, 2].astype(int)

# In 4530022093, where are there curved strokes?
# Let's remove all straight horizontal and vertical lines:
min_line = 60
h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line, 1))
v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line))
_, bin_dark = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
h_l = cv2.morphologyEx(bin_dark, cv2.MORPH_OPEN, h_k)
v_l = cv2.morphologyEx(bin_dark, cv2.MORPH_OPEN, v_k)
lines = cv2.dilate(cv2.bitwise_or(h_l, v_l), np.ones((5, 5), np.uint8))

non_line_ink = cv2.bitwise_and(bin_dark, cv2.bitwise_not(lines))

# Find connected components in non_line_ink
num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(non_line_ink, connectivity=8)
print(f"Total non-line components in full doc: {num_l}")

# Filter for handwriting characteristics:
# - diagonal >= 80px
# - not a tiny letter (w >= 50 or h >= 50)
# - fill ratio < 0.35
# - located in the lower half of document (y > h * 0.5)
candidates = []
for i in range(1, num_l):
    a = stats[i, cv2.CC_STAT_AREA]
    if a < 150:
        continue
    x = stats[i, cv2.CC_STAT_LEFT]
    y = stats[i, cv2.CC_STAT_TOP]
    cw = stats[i, cv2.CC_STAT_WIDTH]
    ch_c = stats[i, cv2.CC_STAT_HEIGHT]
    if y < h * 0.5: # only lower half
        continue
    diag = np.hypot(cw, ch_c)
    fill = a / max(1, cw * ch_c)
    if diag >= 70:
        # Check median color inside this component
        comp_mask = (lbls == i)
        med_b = np.median(B[comp_mask])
        med_g = np.median(G[comp_mask])
        med_r = np.median(R[comp_mask])
        med_s = np.median(S[comp_mask])
        candidates.append((i, a, x, y, cw, ch_c, diag, fill, (int(med_b), int(med_g), int(med_r)), int(med_s)))

candidates.sort(key=lambda c: c[1], reverse=True)
print(f"Candidates in lower half (found {len(candidates)}):")
for c in candidates[:15]:
    print(f"  Comp #{c[0]}: area={c[1]}, bbox=({c[2]},{c[3]},{c[4]},{c[5]}), diag={c[6]:.1f}, fill={c[7]:.2f}, BGR={c[8]}, S={c[9]}")
    # Save a crop of each candidate
    pad = 20
    cy1 = max(0, c[3] - pad)
    cy2 = min(h, c[3] + c[5] + pad)
    cx1 = max(0, c[2] - pad)
    cx2 = min(w, c[2] + c[4] + pad)
    crop_cand = img[cy1:cy2, cx1:cx2]
    cv2.imwrite(f"scratch_cand_{c[0]}.png", crop_cand)
