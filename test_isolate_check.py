import os, cv2, numpy as np
from src.pipeline.detector import DocumentLayoutDetector
from src.pipeline.cleaner import CropCleaner

img_path = r"C:\Users\ronae\Downloads\signature_assets\4530019990.png"
img = cv2.imread(img_path)
detector = DocumentLayoutDetector()
ocr_blocks = detector.run_ocr(img_path)
regions, _ = detector.detect_regions(img, ocr_blocks)

cleaner = CropCleaner()
reg = regions[3] # signature
crop = reg.raw_crop
bx, by, bw, bh = reg.bbox.to_list()
print("Signature bbox:", [bx, by, bw, bh])
cv2.imwrite("scratch_crop_4530019990.png", crop)

iso = cleaner.isolate_signature_alone(crop, ocr_blocks=ocr_blocks, crop_origin=(bx, by))
cv2.imwrite("scratch_isolated_4530019990.png", iso["isolated_rgba"])
cv2.imwrite("scratch_clean_mask_4530019990.png", iso["clean_mask"])
cv2.imwrite("scratch_stamp_mask_4530019990.png", iso["stamp_mask"])
print("Clean mask pixels:", int((iso["clean_mask"] > 0).sum()))
print("Stamp mask pixels:", int((iso["stamp_mask"] > 0).sum()))
