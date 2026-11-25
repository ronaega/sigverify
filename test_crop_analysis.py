import os, sys, cv2, numpy as np
from src.pipeline.detector import DocumentLayoutDetector
from src.pipeline.cleaner import CropCleaner

img_path = r"C:\Users\ronae\Downloads\signature_assets\4530019990.png"
img = cv2.imread(img_path)
print("Image loaded:", img.shape)

detector = DocumentLayoutDetector()
ocr_blocks = detector.run_ocr(img_path)
print("Total OCR blocks:", len(ocr_blocks))

# Find the signature region
regions, _ = detector.detect_regions(img, ocr_blocks)
print("Detected regions:", len(regions))

for i, reg in enumerate(regions):
    if reg.cls == "signature":
        print(f"\nRegion {i}: bbox={reg.bbox.to_list()} name={reg.signatory_name} role={reg.claimed_role}")
        crop = reg.raw_crop
        print("Crop shape:", crop.shape)
        # Find OCR blocks inside this crop
        bx, by, bw, bh = reg.bbox.to_list()
        crop_ocr = []
        for blk in ocr_blocks:
            ob = blk["bbox"]
            ox1, oy1, ow, oh = ob
            # check intersection
            ix1 = max(bx, ox1)
            iy1 = max(by, oy1)
            ix2 = min(bx + bw, ox1 + ow)
            iy2 = min(by + bh, oy1 + oh)
            if ix2 > ix1 and iy2 > iy1:
                crop_ocr.append({
                    "text": blk["text"],
                    "rel_bbox": [ox1 - bx, oy1 - by, ow, oh],
                    "score": blk.get("score", 0)
                })
        print("OCR inside crop:")
        for co in crop_ocr:
            print(f"  - text: '{co['text']}' bbox: {co['rel_bbox']}")
