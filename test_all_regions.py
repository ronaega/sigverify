import cv2
from src.pipeline.detector import DocumentLayoutDetector

img_path = r"C:\Users\ronae\Downloads\signature_assets\4530019990.png"
img = cv2.imread(img_path)
detector = DocumentLayoutDetector()
ocr_blocks = detector.run_ocr(img_path)
regions, _ = detector.detect_regions(img, ocr_blocks)

for i, reg in enumerate(regions):
    print(f"Region {i}: cls={reg.cls} bbox={reg.bbox.to_list()} name={reg.signatory_name} role={reg.claimed_role}")
