import cv2
import numpy as np

po_img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\PO 4630006972.png")
h3, w3 = po_img.shape[:2]
c3 = po_img[int(h3*0.75):int(h3*0.95), int(w3*0.55):int(w3*0.95)]
h, w = c3.shape[:2]

hsv = cv2.cvtColor(c3, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
gray = cv2.cvtColor(c3, cv2.COLOR_BGR2GRAY)

# Dark pen ink:
dark_raw = ((V < 135) & (S < 70)).astype(np.uint8) * 255
print("Initial dark pixels in PO crop:", cv2.countNonZero(dark_raw))

# Remove long straight lines only (length >= 180px, strictly horizontal/vertical, thickness=3)
min_line_len = max(120, int(w * 0.30))
edges = cv2.Canny(gray, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60, minLineLength=min_line_len, maxLineGap=10)
line_mask = np.zeros((h, w), dtype=np.uint8)
if lines is not None:
    for l in lines:
        x1, y1, x2, y2 = l[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 8.0 or angle > 172.0 or (82.0 < angle < 98.0):
            cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=4)

clean_dark = cv2.bitwise_and(dark_raw, cv2.bitwise_not(line_mask))
print("Dark pixels after straight line removal:", cv2.countNonZero(clean_dark))

# Filter components
num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(clean_dark, connectivity=8)
print("Connected components in clean_dark:", num_l)
sizes = [(i, stats[i, cv2.CC_STAT_AREA], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, num_l) if stats[i, cv2.CC_STAT_AREA] > 100]
sizes.sort(key=lambda x: x[1], reverse=True)
for s in sizes[:5]:
    print("  ", s)
