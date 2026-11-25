import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\4530022093.png")
h, w = img.shape[:2]
print(f"Full 4530022093 size: {w}x{h}")

ocr_res, _ = ocr(img)
print(f"Full doc OCR lines: {len(ocr_res) if ocr_res else 0}")
for poly, txt, score in (ocr_res or []):
    poly_np = np.array(poly, dtype=np.int32)
    x_min, y_min = np.min(poly_np, axis=0)
    x_max, y_max = np.max(poly_np, axis=0)
    txt_l = txt.lower()
    if any(k in txt_l for k in ["imza", "kaşe", "kase", "guldemir", "yetkili", "firma", "kabul", "sipariş"]):
        print(f"  Anchor/Stamp: '{txt}' at X=[{x_min}, {x_max}], Y=[{y_min}, {y_max}]")
