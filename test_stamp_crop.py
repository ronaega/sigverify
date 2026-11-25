import cv2
from src.pipeline.detector import DocumentLayoutDetector

img_path = r"C:\Users\ronae\Downloads\signature_assets\4530019990.png"
img = cv2.imread(img_path)
detector = DocumentLayoutDetector()
ocr_blocks = detector.run_ocr(img_path)
regions, _ = detector.detect_regions(img, ocr_blocks)

stamp_reg = regions[2]
print("Stamp bbox:", stamp_reg.bbox.to_list())
cv2.imwrite("scratch_stamp_raw_crop.png", stamp_reg.raw_crop)
