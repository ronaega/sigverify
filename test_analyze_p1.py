import cv2
import numpy as np

p1 = cv2.imread("scratch_patch1_date.png")
hsv1 = cv2.cvtColor(p1, cv2.COLOR_BGR2HSV)
H, S, V = hsv1[:, :, 0], hsv1[:, :, 1], hsv1[:, :, 2]
B = p1[:, :, 0].astype(int)
R = p1[:, :, 2].astype(int)

non_bg = (V < 220)
print("Patch 1 non-bg pixels:", np.sum(non_bg))
diff_br = (B - R)[non_bg]
print("Patch 1 B - R min, median, max, mean:", np.min(diff_br), np.median(diff_br), np.max(diff_br), np.mean(diff_br))
v_vals = V[non_bg]
print("Patch 1 V min, median, max, mean:", np.min(v_vals), np.median(v_vals), np.max(v_vals), np.mean(v_vals))
s_vals = S[non_bg]
print("Patch 1 S min, median, max, mean:", np.min(s_vals), np.median(s_vals), np.max(s_vals), np.mean(s_vals))
