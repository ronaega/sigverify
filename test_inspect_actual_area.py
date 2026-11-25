import cv2
import numpy as np

roi = cv2.imread("scratch_actual_sig_area_4530022093.png")
h, w = roi.shape[:2]
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
B = roi[:, :, 0].astype(int)
R = roi[:, :, 2].astype(int)

# In this area:
# GULDEMIR YAPI MALZ. stamp is blue.
# Let's inspect the blue stamp:
is_blue_stamp = (S > 110) & (V > 60)
print("Blue stamp pixels:", np.sum(is_blue_stamp))

# What pixels are non-white and NOT blue stamp?
non_stamp_ink = (V < 220) & (~is_blue_stamp)
print("Non-stamp ink pixels:", np.sum(non_stamp_ink))

num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(non_stamp_ink.astype(np.uint8) * 255)
print("Non-stamp components:", num_l)
comps = []
for i in range(1, num_l):
    a = stats[i, cv2.CC_STAT_AREA]
    if a < 30:
        continue
    x = stats[i, cv2.CC_STAT_LEFT]
    y = stats[i, cv2.CC_STAT_TOP]
    cw = stats[i, cv2.CC_STAT_WIDTH]
    ch_c = stats[i, cv2.CC_STAT_HEIGHT]
    comps.append((i, a, x, y, cw, ch_c, np.hypot(cw, ch_c)))

comps.sort(key=lambda c: c[1], reverse=True)
for c in comps[:10]:
    print(f"  Comp #{c[0]}: area={c[1]}, bbox=({c[2]},{c[3]},{c[4]},{c[5]}), diag={c[6]:.1f}")
