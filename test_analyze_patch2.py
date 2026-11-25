import cv2
import numpy as np

p1 = cv2.imread("scratch_patch1_date.png")
p2 = cv2.imread("scratch_patch2_stamp.png")

print("Patch 1 (Date): shape=", p1.shape)
print("Patch 2 (Stamp): shape=", p2.shape)

# Let's see all ink in patch 2
hsv2 = cv2.cvtColor(p2, cv2.COLOR_BGR2HSV)
H, S, V = hsv2[:, :, 0], hsv2[:, :, 1], hsv2[:, :, 2]
B = p2[:, :, 0].astype(int)
R = p2[:, :, 2].astype(int)

# In patch 2, there is a blue stamp. Is there also a pen signature inside patch 2?
# Let's check color variation in patch 2:
# What are the distinct color clusters or inks in patch 2?
non_bg = (V < 220)
print("Patch 2 non-bg pixels:", np.sum(non_bg))
# Check histogram of B - R:
diff_br = (B - R)[non_bg]
print("B - R min, median, max, mean:", np.min(diff_br), np.median(diff_br), np.max(diff_br), np.mean(diff_br))
# Check histogram of V:
v_vals = V[non_bg]
print("V min, median, max, mean:", np.min(v_vals), np.median(v_vals), np.max(v_vals), np.mean(v_vals))
