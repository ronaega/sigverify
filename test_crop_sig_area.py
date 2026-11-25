import cv2

img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\4530022093.png")
# Crop around anchor
roi = img[2700:3400, 1200:2350]
cv2.imwrite("scratch_4530022093_signature_area.png", roi)
print("Saved scratch_4530022093_signature_area.png, shape:", roi.shape)
