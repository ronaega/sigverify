import cv2
import numpy as np

crop = cv2.imread("scratch_crop_4530019990.png")
# The word Standart is around Y: 240..290, X: 600..750
roi = crop[240:290, 600:750]
cv2.imwrite("scratch_standart_sample.png", roi)
b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

# Let's see ink pixels (not white paper where v > 240)
ink = v < 220
print("Mean B:", np.mean(b[ink]), "G:", np.mean(g[ink]), "R:", np.mean(r[ink]))
print("Mean H:", np.mean(h[ink]), "S:", np.mean(s[ink]), "V:", np.mean(v[ink]))
print("Min V:", np.min(v[ink]), "Max V:", np.max(v[ink]))
print("B - R:", np.mean(b[ink].astype(int) - r[ink].astype(int)))
