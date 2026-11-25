import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
bot = cv2.imread("scratch_doc_bottom_4530022093.png")
bh, bw = bot.shape[:2]

res, _ = ocr(bot)
print("OCR in bottom 30%:")
for poly, txt, score in (res or []):
    poly_np = np.array(poly, dtype=np.int32)
    x_min, y_min = np.min(poly_np, axis=0)
    x_max, y_max = np.max(poly_np, axis=0)
    print(f"  '{txt}' at ({x_min},{y_min},{x_max-x_min},{y_max-y_min})")
