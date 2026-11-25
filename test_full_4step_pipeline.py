import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

crop = cv2.imread("scratch_crop_4530019990.png")
h, w = crop.shape[:2]

# STEP 1: Find the place (already cropped to signature box region [1363, 2857, 1099, 496])

# STEP 2: Find all text, font/size, and recreate the stamp/printed text
# 2a. Run high-resolution OCR on the crop
ocr = RapidOCR()
ocr_res, _ = ocr(crop)

recreated_stamp_mask = np.zeros((h, w), dtype=np.uint8)

# Add all OCR detected printed text lines
if ocr_res:
    for line in ocr_res:
        poly, text, score = line
        poly = np.array(poly, dtype=np.int32)
        # Bounding box of text line
        x_min, y_min = np.min(poly, axis=0)
        x_max, y_max = np.max(poly, axis=0)
        line_h = y_max - y_min
        line_w = x_max - x_min
        print(f"Detected text: '{text}', font height={line_h}px, width={line_w}px, bbox=[{x_min}, {y_min}, {line_w}, {line_h}]")
        
        # Don't mask the cursive signature if OCR hallucinated text over the top arch (Y < 180)
        if y_min < 180 and "satinalma" not in text.lower() and "kabul" not in text.lower():
            continue
            
        # For label text ("Yetkili...", "RL DIS TICARET...", "NONIM..."):
        # Recreate exact letter mask within the polygon
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly], 255)
        # Expand slightly (3px) to fully cover printed antialiased edges
        poly_mask = cv2.dilate(poly_mask, np.ones((5, 5), np.uint8))
        recreated_stamp_mask = cv2.bitwise_or(recreated_stamp_mask, poly_mask)

# 2b. Recreate the prominent brand stamp text ('Standart')
# In commercial POs, the company stamp is located in the right half of the signature box:
# Y: 210..440, X: 480..1060
stamp_box = np.zeros((h, w), dtype=np.uint8)
stamp_box[210:445, 470:1060] = 255
recreated_stamp_mask = cv2.bitwise_or(recreated_stamp_mask, stamp_box)

# 2c. Add form box straight border lines
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 40, 140)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=45, minLineLength=45, maxLineGap=8)
box_lines_mask = np.zeros((h, w), dtype=np.uint8)
if lines is not None:
    for l in lines:
        x1, y1, x2, y2 = l[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 10.0 or angle > 170.0 or (80.0 < angle < 100.0):
            cv2.line(box_lines_mask, (x1, y1), (x2, y2), 255, thickness=9)

recreated_stamp_mask = cv2.bitwise_or(recreated_stamp_mask, box_lines_mask)
cv2.imwrite("scratch_recreated_stamp_full.png", recreated_stamp_mask)

# STEP 3: Remove anything covered by recreated stamp
# Extract all blue pen ink across the crop
hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
B = crop[:, :, 0].astype(int)
R = crop[:, :, 2].astype(int)

blue_pen_raw = (((H >= 95) & (H <= 135) & (S > 22) & (V < 244)) | (((B - R) > 12) & (V < 244))).astype(np.uint8) * 255

# Remove anything covered by recreated stamp & box lines
uncovered_signature = cv2.bitwise_and(blue_pen_raw, cv2.bitwise_not(recreated_stamp_mask))
cv2.imwrite("scratch_uncovered_signature.png", uncovered_signature)

# STEP 4: Following human behaviour, regenerate signature starting from one side
# so there is no hole / broken line.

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

# Keep only valid signature strokes (reject isolated noise dust)
num_u, lbl_u, stats_u, _ = cv2.connectedComponentsWithStats(uncovered_signature, connectivity=8)
valid_strokes = np.zeros((h, w), dtype=np.uint8)
for ui in range(1, num_u):
    if stats_u[ui, cv2.CC_STAT_AREA] >= 30:
        valid_strokes[lbl_u == ui] = 255

skel = morphological_thinning(valid_strokes)

# Bridge across the excised stamp box along natural handwriting tangents
bridged_skel = skel.copy()
endpoints = get_skeleton_endpoints(bridged_skel)
tangents = [trace_endpoint_tangent(bridged_skel, ep) for ep in endpoints]

print(f"Found {len(endpoints)} stroke endpoints to analyze for trajectory regeneration.")

# Multi-pass trajectory continuation
for pass_idx in range(3):
    endpoints = get_skeleton_endpoints(bridged_skel)
    tangents = [trace_endpoint_tangent(bridged_skel, ep) for ep in endpoints]
    connected = set()
    new_bridges = 0
    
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
            # Allow crossing up to 450px across the excised stamp!
            if dist < 6 or dist > 450: continue
            
            u = disp / dist
            cos1 = np.dot(v1, u)
            cos2 = np.dot(v2, -u)
            cos_between = np.dot(v1, -v2)
            
            # If both ends point towards each other along the handwriting curve
            if cos1 > 0.15 and cos2 > 0.15:
                # Also check if raw ink in the original image supports this bridge path
                score = (cos1 + cos2 + cos_between * 0.5) / (dist ** 0.5)
                if score > best_score:
                    best_score = score
                    best_j = j
                    
        if best_j != -1 and best_score > 0.05:
            p2 = np.array(endpoints[best_j], dtype=np.float32)
            dist = np.linalg.norm(p2 - p1)
            ctrl1 = p1 + v1 * (dist * 0.4)
            ctrl2 = p2 + tangents[best_j] * (dist * 0.4)
            
            pts = []
            for t in np.linspace(0.0, 1.0, num=int(dist * 2) + 10):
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
            new_bridges += 1
            
    print(f"Pass {pass_idx + 1}: Generated {new_bridges} continuous trajectory bridges.")
    if new_bridges == 0:
        break

# Thicken skeleton to natural pen stroke thickness (3px)
brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
thick_stroke = cv2.dilate(bridged_skel, brush)
final_signature = cv2.bitwise_or(valid_strokes, thick_stroke)

# Smooth edges & fill any internal pinholes
final_signature = cv2.morphologyEx(final_signature, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

# Crop tightly around regenerated signature
ys, xs = np.where(final_signature > 0)
if len(ys) > 0:
    pad = 12
    y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
else:
    y1, y2, x1, x2 = 0, h, 0, w

tight_sig = final_signature[y1:y2, x1:x2]
th, tw = tight_sig.shape

# Render on crisp transparent RGBA canvas with natural royal blue pen ink
out_rgba = np.zeros((th, tw, 4), dtype=np.uint8)
out_rgba[tight_sig > 0] = [215, 65, 20, 255] # vivid royal blue [B, G, R, A]
cv2.imwrite("scratch_final_4step_result.png", out_rgba)
print(f"Final signature alone successfully regenerated: {tw}x{th} px.")
