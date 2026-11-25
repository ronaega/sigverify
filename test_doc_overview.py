import cv2
import numpy as np

img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\4530022093.png")
h, w = img.shape[:2]
print(f"Doc size: {w}x{h}")

# Save full document at 25% resolution for visual inspection
small = cv2.resize(img, (w // 4, h // 4))
cv2.imwrite("scratch_doc_overview_4530022093.png", small)

# Also check the bottom 30% of the document:
bottom = img[int(h*0.7):, :]
cv2.imwrite("scratch_doc_bottom_4530022093.png", bottom)
print("Saved overview and bottom!")
