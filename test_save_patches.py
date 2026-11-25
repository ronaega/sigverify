import cv2
import numpy as np

roi = cv2.imread("scratch_4530022093_signature_area.png")
# Save patch 1: 07/05-2025 area
cv2.imwrite("scratch_patch1_date.png", roi[160:280, 500:980])

# Save patch 2: Stamp area
cv2.imwrite("scratch_patch2_stamp.png", roi[240:480, 360:1050])

# Check where the user signed:
# In documents of this type (purchase order acceptance):
# "Yetkili İmza" is under or next to the stamp, or signed directly over the stamp!
print("Saved patches 1 and 2.")
