import cv2
import numpy as np

crop = cv2.imread("scratch_crop_4530019990.png")
hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
b, g, r = crop[:, :, 0].astype(int), crop[:, :, 1].astype(int), crop[:, :, 2].astype(int)

# 1. Pure blue ballpoint pen
blue_pen = (h >= 102) & (h <= 130) & (s >= 40) & ((b - r) >= 30) & (v < 245)
blue_pen_u8 = blue_pen.astype(np.uint8) * 255
cv2.imwrite("scratch_pure_blue_pen.png", blue_pen_u8)
print("Pure blue pen pixels:", int((blue_pen_u8 > 0).sum()))

# 2. Recreate stamp and printed text
# Stamp ink has H in [45, 98] or muted blue S in [20, 55] with (B - R) in [10, 35]
stamp_ink = (((h >= 45) & (h <= 98) & (s > 20)) | ((s < 55) & ((b - r) > 8) & ((b - r) < 38))) & (v < 235)
stamp_ink_u8 = stamp_ink.astype(np.uint8) * 255
cv2.imwrite("scratch_stamp_ink.png", stamp_ink_u8)

# 3. Printed form text & box lines: V < 135, S < 30
neutral_printed = (v < 135) & (s < 30)
printed_u8 = neutral_printed.astype(np.uint8) * 255
cv2.imwrite("scratch_printed_text_and_box.png", printed_u8)
