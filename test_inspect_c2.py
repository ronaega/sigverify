import cv2
import numpy as np

c2 = cv2.imread("scratch_crop2_4530022093.png")
h, w = c2.shape[:2]
hsv = cv2.cvtColor(c2, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
B = c2[:, :, 0].astype(int)
G = c2[:, :, 1].astype(int)
R = c2[:, :, 2].astype(int)

# Check all non-white ink
non_white = (V < 220) & ((S > 15) | (V < 160))
num_lbls, lbls, stats, _ = cv2.connectedComponentsWithStats(non_white.astype(np.uint8) * 255, connectivity=8)
print(f"Total components in c2: {num_lbls}")

comps = []
for i in range(1, num_lbls):
    a = stats[i, cv2.CC_STAT_AREA]
    if a < 30:
        continue
    x = stats[i, cv2.CC_STAT_LEFT]
    y = stats[i, cv2.CC_STAT_TOP]
    cw = stats[i, cv2.CC_STAT_WIDTH]
    ch = stats[i, cv2.CC_STAT_HEIGHT]
    # Check median color inside component
    comp_mask = (lbls == i)
    med_b = np.median(B[comp_mask])
    med_g = np.median(G[comp_mask])
    med_r = np.median(R[comp_mask])
    med_s = np.median(S[comp_mask])
    med_v = np.median(V[comp_mask])
    
    # Internal holes
    comp_crop = (lbls[y:y+ch, x:x+cw] == i).astype(np.uint8) * 255
    contours, hier = cv2.findContours(comp_crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = sum(1 for h_entry in hier[0] if h_entry[3] >= 0) if hier is not None else 0
    
    comps.append({
        "id": i, "area": a, "x": x, "y": y, "w": cw, "h": ch,
        "diag": float(np.hypot(cw, ch)), "fill": float(a / max(1, cw * ch)),
        "holes": holes, "med_bgr": (int(med_b), int(med_g), int(med_r)),
        "med_sv": (int(med_s), int(med_v))
    })

comps.sort(key=lambda c: c["area"], reverse=True)
for c in comps[:15]:
    print(f"Comp #{c['id']}: area={c['area']}, bbox=({c['x']},{c['y']},{c['w']},{c['h']}), diag={c['diag']:.1f}, fill={c['fill']:.2f}, holes={c['holes']}, BGR={c['med_bgr']}, SV={c['med_sv']}")
