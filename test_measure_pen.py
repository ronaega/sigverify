import cv2
import numpy as np

crop = cv2.imread("scratch_crop_4530019990.png")
# Pen stroke arch
roi = crop[140:190, 450:550]
cv2.imwrite("scratch_pen_sample.png", roi)
b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
pen_ink = v < 220
print("PEN -> Mean B:", np.mean(b[pen_ink]), "G:", np.mean(g[pen_ink]), "R:", np.mean(r[pen_ink]))
print("PEN -> Mean H:", np.mean(h[pen_ink]), "S:", np.mean(s[pen_ink]), "V:", np.mean(v[pen_ink]))
print("PEN -> B - R:", np.mean(b[pen_ink].astype(int) - r[pen_ink].astype(int)))
