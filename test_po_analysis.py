import cv2
import numpy as np

img = cv2.imread(r"C:\Users\ronae\Downloads\signature_assets\PO 4630006972.png")
h, w = img.shape[:2]
crop = img[int(h*0.75):int(h*0.95), int(w*0.55):int(w*0.95)]
hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
B = crop[:, :, 0].astype(int)
G = crop[:, :, 1].astype(int)
R = crop[:, :, 2].astype(int)

# Let's inspect saturation S and value V in this crop
print("Crop shape:", crop.shape)
non_bg = (V < 220)
print("Non bg pixels:", np.sum(non_bg))
print("S on non-bg: min=", np.min(S[non_bg]), "median=", np.median(S[non_bg]), "max=", np.max(S[non_bg]))
print("B - R on non-bg: min=", np.min((B - R)[non_bg]), "median=", np.median((B - R)[non_bg]), "max=", np.max((B - R)[non_bg]))

# Where is the handwritten signature in this crop?
# Let's check dark pen vs blue stamp
dark_pen = (V < 130) & (S < 70)
print("Dark pen count:", np.sum(dark_pen))
num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(dark_pen.astype(np.uint8) * 255)
sizes = [(i, stats[i, cv2.CC_STAT_AREA], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, num_l) if stats[i, cv2.CC_STAT_AREA] > 80]
sizes.sort(key=lambda x: x[1], reverse=True)
print("Dark pen components > 80px:")
for s in sizes[:10]:
    print(" ", s)
