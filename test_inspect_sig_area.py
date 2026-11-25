import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
roi = cv2.imread("scratch_4530022093_signature_area.png")
h, w = roi.shape[:2]

res, _ = ocr(roi)
print("OCR in signature area:")
for poly, txt, score in (res or []):
    poly_np = np.array(poly, dtype=np.int32)
    x_min, y_min = np.min(poly_np, axis=0)
    x_max, y_max = np.max(poly_np, axis=0)
    score_val = float(score) if score is not None else 0.0
    print(f"  '{txt}' (score={score_val:.2f}) at bbox=({x_min},{y_min},{x_max-x_min},{y_max-y_min})")
