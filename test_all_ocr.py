from src.pipeline.detector import DocumentLayoutDetector
import json

img_path = r"C:\Users\ronae\Downloads\signature_assets\4530019990.png"
detector = DocumentLayoutDetector()
ocr_blocks = detector.run_ocr(img_path)
for b in ocr_blocks:
    print(b["text"], b["bbox"])
