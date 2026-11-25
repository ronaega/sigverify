import cv2
import numpy as np

crop = cv2.imread("scratch_crop_4530019990.png")
hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
b, g, r = crop[:, :, 0].astype(int), crop[:, :, 1].astype(int), crop[:, :, 2].astype(int)

# In the top region (Y < 210), where there is NO stamp, only signature!
top_pen = (v < 235) & (s > 25) & (np.arange(crop.shape[0])[:, None] < 210) & ((b - r) > 15)
ys, xs = np.where(top_pen)
print("Top pen pixels found:", len(ys))
if len(ys) > 0:
    print("Pen H:", np.median(h[top_pen]), "min:", np.min(h[top_pen]), "max:", np.max(h[top_pen]))
    print("Pen S:", np.median(s[top_pen]), "Pen V:", np.median(v[top_pen]))
    print("Pen B-R:", np.median(b[top_pen] - r[top_pen]))
