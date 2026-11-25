import cv2
import numpy as np

img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\4530022093.png")
# Stamp area: X=[1600, 2200], Y=[2950, 3350]
stamp_roi = img[2950:3350, 1600:2200]
cv2.imwrite("scratch_stamp_highres_4530022093.png", stamp_roi)

# Also date area: X=[1650, 2150], Y=[2880, 2960]
date_roi = img[2880:2960, 1650:2150]
cv2.imwrite("scratch_date_highres_4530022093.png", date_roi)
print("Saved stamp and date highres!")
