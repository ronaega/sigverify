import cv2
import numpy as np
from src.pipeline.cleaner import CropCleaner

cleaner = CropCleaner()

# Test 1: 4530019990
c1 = cv2.imread("scratch_crop1_4530019990.png")
res1 = cleaner.isolate_signature_alone(c1)
cv2.imwrite("scratch_final_cleaner_4530019990.png", res1["isolated_rgba"])
print(f"4530019990: shape={res1['isolated_rgba'].shape}, ink_px={cv2.countNonZero(res1['clean_mask'])}, is_blue={res1['is_blue']}")

# Test 2: PO 4630006972
po = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\PO 4630006972.png")
h_po, w_po = po.shape[:2]
c_po = po[int(h_po*0.75):int(h_po*0.95), int(w_po*0.55):int(w_po*0.95)]
res_po = cleaner.isolate_signature_alone(c_po)
cv2.imwrite("scratch_final_cleaner_PO4630006972.png", res_po["isolated_rgba"])
print(f"PO 4630006972: shape={res_po['isolated_rgba'].shape}, ink_px={cv2.countNonZero(res_po['clean_mask'])}, is_blue={res_po['is_blue']}")

# Test 3: 4530022093
c2 = cv2.imread("scratch_crop2_4530022093.png")
res2 = cleaner.isolate_signature_alone(c2)
cv2.imwrite("scratch_final_cleaner_4530022093.png", res2["isolated_rgba"])
print(f"4530022093: shape={res2['isolated_rgba'].shape}, ink_px={cv2.countNonZero(res2['clean_mask'])}, is_blue={res2['is_blue']}")
