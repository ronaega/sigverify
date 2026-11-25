import cv2
import os
import json
from src.pipeline.detector import DocumentLayoutDetector
from src.pipeline.cleaner import CropCleaner

det = DocumentLayoutDetector()
cleaner = CropCleaner()

for doc_name in ["4530019990.png", "4530022093.png"]:
    img_path = os.path.join(r"C:\Users\ronae\Downloads\signature_assets", doc_name)
    if not os.path.exists(img_path):
        print("Not found:", img_path)
        continue
    img = cv2.imread(img_path)
    ocr_blocks = det.run_ocr(img_path)
    print(f"\n--- Document: {doc_name} ---")
    print(f"OCR blocks: {len(ocr_blocks)}")
    
    regions, fields = det.detect_regions(img, ocr_blocks)
    print(f"Detected regions: {len(regions)}")
    for r in regions:
        print(f"  Region {r.region_id} ({r.cls}): bbox=({r.bbox.x}, {r.bbox.y}, {r.bbox.w}, {r.bbox.h})")
        if r.cls == "signature" and r.raw_crop is not None:
            iso = cleaner.isolate_signature_alone(
                r.raw_crop,
                ocr_blocks=ocr_blocks,
                crop_origin=(r.bbox.x, r.bbox.y)
            )
            ink_px = cv2.countNonZero(iso["clean_mask"])
            print(f"    Clean mask shape={iso['clean_mask'].shape}, ink_px={ink_px}")
            out_name = f"scratch_out_{doc_name}_{r.region_id}.png"
            cv2.imwrite(out_name, iso["isolated_rgba"])
            print(f"    Saved: {out_name}")
