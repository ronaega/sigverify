import cv2
import numpy as np
from src.pipeline.detector import DocumentLayoutDetector
from src.pipeline.cleaner import CropCleaner

# Load 4530019990.png
img_path = r"C:\Users\ronae\Downloads\signature_assets\4530019990.png"
img = cv2.imread(img_path)
detector = DocumentLayoutDetector()
ocr_blocks = detector.run_ocr(img_path)
regions, _ = detector.detect_regions(img, ocr_blocks)

sig_reg = next(r for r in regions if r.cls == "signature")
crop = sig_reg.raw_crop
bx, by, bw, bh = sig_reg.bbox.to_list()

cleaner = CropCleaner()
iso = cleaner.isolate_signature_alone(crop, ocr_blocks=ocr_blocks, crop_origin=(bx, by))
cv2.imwrite("scratch_current_cleaner_iso.png", iso["isolated_rgba"])
print("Current cleaner run completed.")
