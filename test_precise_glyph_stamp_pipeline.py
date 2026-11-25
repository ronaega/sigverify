import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

crop = cv2.imread("scratch_crop_4530019990.png")
h, w = crop.shape[:2]

# STEP 1: Signature region (crop)
hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
B = crop[:, :, 0].astype(int)
G = crop[:, :, 1].astype(int)
R = crop[:, :, 2].astype(int)

# Raw blue pen ink:
# Royal-blue pen has high (B - R), specific blue hue, and saturation
blue_pen_raw = (((H >= 95) & (H <= 135) & (S > 22) & (V < 244)) | (((B - R) > 12) & (V < 244))).astype(np.uint8) * 255

# STEP 2: Find all text, indicate font/size, recreate stamp according to text and its font
recreated_stamp = np.zeros((h, w), dtype=np.uint8)

# 2a. High-res OCR text lines
ocr = RapidOCR()
ocr_res, _ = ocr(crop)

if ocr_res:
    for line in ocr_res:
        poly, text, score = line
        poly = np.array(poly, dtype=np.int32)
        x_min, y_min = np.min(poly, axis=0)
        x_max, y_max = np.max(poly, axis=0)
        line_h = y_max - y_min
        line_w = x_max - x_min
        print(f"Text: '{text}' font height={line_h}px")
        
        # Don't mask the high cursive pen loop above the box (Y < 180)
        if y_min < 180 and "satinalma" not in text.lower():
            continue
            
        # Recreate the exact text glyphs within the polygon
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly], 255)
        # In this text line area, printed characters are darker than background
        roi_v = V[max(0, y_min-2):min(h, y_max+2), max(0, x_min-2):min(w, x_max+2)]
        if roi_v.size > 0:
            _, roi_bin = cv2.threshold(roi_v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            # Dilate slightly (2px) to match full font stroke weight
            roi_bin = cv2.dilate(roi_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            recreated_stamp[max(0, y_min-2):min(h, y_max+2), max(0, x_min-2):min(w, x_max+2)] = cv2.bitwise_or(
                recreated_stamp[max(0, y_min-2):min(h, y_max+2), max(0, x_min-2):min(w, x_max+2)], roi_bin
            )

# 2b. Recreate the brand stamp logo text ('Standart')
# Standart has large font height ~55-65px, serif font, in Y: 215..320, X: 480..960
stamp_search_roi = crop[215:320, 480:960]
roi_hsv = cv2.cvtColor(stamp_search_roi, cv2.COLOR_BGR2HSV)
roi_h, roi_s, roi_v = roi_hsv[:, :, 0], roi_hsv[:, :, 1], roi_hsv[:, :, 2]
roi_b = stamp_search_roi[:, :, 0].astype(int)
roi_r = stamp_search_roi[:, :, 2].astype(int)

# Stamp ink: cyan/cerulean hue (H < 95 or S < 60) where it's printed ink (V < 220)
stamp_glyphs = ((roi_h < 95) | (roi_s < 60) | (roi_b - roi_r < 35)) & (roi_v < 220)
stamp_glyphs_u8 = stamp_glyphs.astype(np.uint8) * 255
# Keep printed character components (height 20-75px, width 12-80px)
num_sg, lbl_sg, stats_sg, _ = cv2.connectedComponentsWithStats(stamp_glyphs_u8, connectivity=8)
recreated_standart = np.zeros(stamp_glyphs_u8.shape, dtype=np.uint8)
for sgi in range(1, num_sg):
    sh_h = stats_sg[sgi, cv2.CC_STAT_HEIGHT]
    sw_w = stats_sg[sgi, cv2.CC_STAT_WIDTH]
    sa = stats_sg[sgi, cv2.CC_STAT_AREA]
    if 18 <= sh_h <= 85 and 10 <= sw_w <= 95 and sa >= 60:
        recreated_standart[lbl_sg == sgi] = 255

# Place recreated Standart font glyphs into crop recreated_stamp mask
recreated_stamp[215:320, 480:960] = cv2.bitwise_or(
    recreated_stamp[215:320, 480:960],
    cv2.dilate(recreated_standart, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
)

# 2c. Recreate form rectangular box straight borders
lines_mask = np.zeros((h, w), dtype=np.uint8)
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 40, 140)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=45, minLineLength=45, maxLineGap=8)
if lines is not None:
    for l in lines:
        x1, y1, x2, y2 = l[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 10.0 or angle > 170.0 or (80.0 < angle < 100.0):
            cv2.line(lines_mask, (x1, y1), (x2, y2), 255, thickness=9)

recreated_stamp = cv2.bitwise_or(recreated_stamp, lines_mask)
cv2.imwrite("scratch_exact_recreated_stamp.png", recreated_stamp)

# STEP 3: Remove anything covered by recreated stamp
signature_clean = cv2.bitwise_and(blue_pen_raw, cv2.bitwise_not(recreated_stamp))
cv2.imwrite("scratch_exact_step3_removed.png", signature_clean)

# STEP 4: Following human behaviour, regenerate signature starting from one side so there is no hole / broken line
def morphological_thinning(img_bin):
    try:
        return cv2.ximgproc.thinning(img_bin)
    except Exception:
        skel = np.zeros(img_bin.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        temp = img_bin.copy()
        while True:
            eroded = cv2.erode(temp, element)
            opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, element)
            subset = cv2.subtract(eroded, opened)
            skel = cv2.bitwise_or(skel, subset)
            temp = eroded.copy()
            if cv2.countNonZero(temp) == 0:
                break
        return skel

def get_skeleton_endpoints(skel):
    k = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    filtered = cv2.filter2D((skel > 0).astype(np.uint8), -1, k)
    ys, xs = np.where(filtered == 11)
    return list(zip(xs, ys))

def trace_endpoint_tangent(skel, ep, max_trace=12):
    x, y = ep
    sh, sw = skel.shape
    visited = {(x, y)}
    curr = (x, y)
    path = [curr]
    for _ in range(max_trace):
        cx, cy = curr
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0: continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < sw and 0 <= ny < sh and skel[ny, nx] > 0 and (nx, ny) not in visited:
                    nbrs.append((nx, ny))
        if not nbrs: break
        curr = nbrs[0]
        visited.add(curr)
        path.append(curr)
    if len(path) < 2: return np.array([0.0, 0.0])
    v = np.array([path[0][0] - path[-1][0], path[0][1] - path[-1][1]], dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-4 else np.array([0.0, 0.0])

# Keep genuine signature strokes (reject dust < 24 px)
num_sc, lbl_sc, stats_sc, _ = cv2.connectedComponentsWithStats(signature_clean, connectivity=8)
valid_strokes = np.zeros((h, w), dtype=np.uint8)
for sci in range(1, num_sc):
    if stats_sc[sci, cv2.CC_STAT_AREA] >= 24:
        valid_strokes[lbl_sc == sci] = 255

skel = morphological_thinning(valid_strokes)
bridged_skel = skel.copy()

# Multi-pass Bézier curve continuation for gaps <= 65px (where letters or box lines crossed)
for pass_idx in range(3):
    endpoints = get_skeleton_endpoints(bridged_skel)
    tangents = [trace_endpoint_tangent(bridged_skel, ep) for ep in endpoints]
    connected = set()
    bridges = 0
    
    for i in range(len(endpoints)):
        if i in connected: continue
        p1 = np.array(endpoints[i], dtype=np.float32)
        v1 = tangents[i]
        if np.linalg.norm(v1) < 0.3: continue
        
        best_j = -1
        best_score = -1.0
        
        for j in range(len(endpoints)):
            if i == j or j in connected: continue
            p2 = np.array(endpoints[j], dtype=np.float32)
            v2 = tangents[j]
            if np.linalg.norm(v2) < 0.3: continue
            
            disp = p2 - p1
            dist = np.linalg.norm(disp)
            if dist < 4 or dist > 65: continue
            
            u = disp / dist
            cos1 = np.dot(v1, u)
            cos2 = np.dot(v2, -u)
            cos_between = np.dot(v1, -v2)
            
            if cos1 > 0.2 and cos2 > 0.2:
                score = (cos1 + cos2 + cos_between * 0.5) / (dist ** 0.5)
                if score > best_score:
                    best_score = score
                    best_j = j
                    
        if best_j != -1:
            p2 = np.array(endpoints[best_j], dtype=np.float32)
            dist = np.linalg.norm(p2 - p1)
            ctrl1 = p1 + v1 * (dist * 0.35)
            ctrl2 = p2 + tangents[best_j] * (dist * 0.35)
            
            pts = []
            for t in np.linspace(0.0, 1.0, num=int(dist * 2) + 6):
                pt = (
                    ((1 - t) ** 3) * p1 +
                    3 * ((1 - t) ** 2) * t * ctrl1 +
                    3 * (1 - t) * (t ** 2) * ctrl2 +
                    (t ** 3) * p2
                )
                pts.append((int(round(pt[0])), int(round(pt[1]))))
                
            for k in range(len(pts) - 1):
                cv2.line(bridged_skel, pts[k], pts[k + 1], 255, thickness=1)
                
            connected.add(i)
            connected.add(best_j)
            bridges += 1
            
    print(f"Bézier Continuation Pass {pass_idx+1}: {bridges} bridges generated.")
    if bridges == 0:
        break

# Thicken bridged skeleton and combine with original strokes
brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
reconstructed = cv2.dilate(bridged_skel, brush)
final_mask = cv2.bitwise_or(valid_strokes, reconstructed)

# Smooth and close internal voids (holes inside ink intersections)
final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

# Crop tightly around isolated signature
ys, xs = np.where(final_mask > 0)
pad = 12
y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

tight_sig = final_mask[y1:y2, x1:x2]
th, tw = tight_sig.shape

# Natural royal blue transparent RGBA
tight_rgba = np.zeros((th, tw, 4), dtype=np.uint8)
tight_rgba[tight_sig > 0] = [215, 60, 20, 255] # royal blue BGR + 255 Alpha
cv2.imwrite("scratch_precise_signature_alone.png", tight_rgba)
print("Precise signature alone generated successfully!")
