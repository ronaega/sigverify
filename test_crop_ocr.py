import cv2
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
crop = cv2.imread("scratch_crop_4530019990.png")
results, _ = ocr(crop)
print("Crop OCR results:")
if results:
    for line in results:
        poly, text, score = line
        print(f"Text: '{text}' score: {score} poly: {poly}")
else:
    print("No text found")
