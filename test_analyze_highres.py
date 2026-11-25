import cv2
import numpy as np

date_img = cv2.imread("scratch_date_highres_4530022093.png")
stamp_img = cv2.imread("scratch_stamp_highres_4530022093.png")

print("Date img shape:", date_img.shape)
print("Stamp img shape:", stamp_img.shape)

# In date_img:
gray_d = cv2.cvtColor(date_img, cv2.COLOR_BGR2GRAY)
_, bin_d = cv2.threshold(gray_d, 200, 255, cv2.THRESH_BINARY_INV)
print("Date non-white pixels:", cv2.countNonZero(bin_d))

# In stamp_img:
hsv_s = cv2.cvtColor(stamp_img, cv2.COLOR_BGR2HSV)
gray_s = cv2.cvtColor(stamp_img, cv2.COLOR_BGR2GRAY)
_, bin_s = cv2.threshold(gray_s, 200, 255, cv2.THRESH_BINARY_INV)
print("Stamp median H, S, V:", np.median(hsv_s[bin_s > 0, 0]), np.median(hsv_s[bin_s > 0, 1]), np.median(hsv_s[bin_s > 0, 2]))

# What colors are in stamp_img?
# Check if there is pen ink with different color than the stamp:
b_ch = stamp_img[:, :, 0].astype(int)
g_ch = stamp_img[:, :, 1].astype(int)
r_ch = stamp_img[:, :, 2].astype(int)
non_bg = (hsv_s[:, :, 2] < 220)
print("Stamp non-bg pixels:", np.sum(non_bg))
print("Stamp B - R mean, median, std:", np.mean((b_ch - r_ch)[non_bg]), np.median((b_ch - r_ch)[non_bg]), np.std((b_ch - r_ch)[non_bg]))
print("Stamp S mean, median, std:", np.mean(hsv_s[non_bg, 1]), np.median(hsv_s[non_bg, 1]), np.std(hsv_s[non_bg, 1]))
