import cv2
import numpy as np

def morphological_thinning(img_bin):
    """Guo-Hall / Zhang-Suen or morphology thinning."""
    try:
        return cv2.ximgproc.thinning(img_bin)
    except Exception:
        # Fallback morphological skeletonization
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
    """Finds endpoints (pixels with exactly 1 neighbor in 8-connectivity)."""
    k = np.array([[1, 1, 1],
                  [1, 10, 1],
                  [1, 1, 1]], dtype=np.uint8)
    filtered = cv2.filter2D((skel > 0).astype(np.uint8), -1, k)
    # Endpoint has value 11 (10 for center + 1 for single neighbor)
    ys, xs = np.where(filtered == 11)
    return list(zip(xs, ys))

def trace_endpoint_tangent(skel, ep, max_trace=10):
    """Traces backwards from an endpoint along skeleton to get outward tangent vector."""
    x, y = ep
    h, w = skel.shape
    visited = {(x, y)}
    curr = (x, y)
    path = [curr]
    
    for _ in range(max_trace):
        cx, cy = curr
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and skel[ny, nx] > 0 and (nx, ny) not in visited:
                    nbrs.append((nx, ny))
        if not nbrs:
            break
        curr = nbrs[0]
        visited.add(curr)
        path.append(curr)
        
    if len(path) < 2:
        return np.array([0.0, 0.0])
    
    # Vector pointing OUTWARDS from path[-1] through endpoint (path[0])
    v = np.array([path[0][0] - path[-1][0], path[0][1] - path[-1][1]], dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-4 else np.array([0.0, 0.0])

def bridge_skeleton_gaps(skel, max_gap=45):
    """
    Connects stroke endpoints across gaps following natural handwriting trajectory.
    """
    endpoints = get_skeleton_endpoints(skel)
    if len(endpoints) < 2:
        return skel
    
    tangents = [trace_endpoint_tangent(skel, ep) for ep in endpoints]
    bridged = skel.copy()
    connected = set()
    
    for i in range(len(endpoints)):
        if i in connected:
            continue
        p1 = np.array(endpoints[i], dtype=np.float32)
        v1 = tangents[i]
        if np.linalg.norm(v1) < 0.5:
            continue
            
        best_j = -1
        best_score = -1.0
        
        for j in range(len(endpoints)):
            if i == j or j in connected:
                continue
            p2 = np.array(endpoints[j], dtype=np.float32)
            v2 = tangents[j]
            if np.linalg.norm(v2) < 0.5:
                continue
                
            disp = p2 - p1
            dist = np.linalg.norm(disp)
            if dist < 4 or dist > max_gap:
                continue
                
            u = disp / dist
            # Cosine of angle between tangent1 and displacement (should point forward)
            cos1 = np.dot(v1, u)
            # Cosine of angle between tangent2 and backward displacement (should point back toward p1)
            cos2 = np.dot(v2, -u)
            
            # Curvature alignment between both ends
            cos_between = np.dot(v1, -v2)
            
            if cos1 > 0.35 and cos2 > 0.35:
                # Score combines directional alignment and closeness
                score = (cos1 + cos2 + cos_between) / (dist + 5.0)
                if score > best_score:
                    best_score = score
                    best_j = j
                    
        if best_j != -1:
            p2 = np.array(endpoints[best_j], dtype=np.float32)
            # Draw cubic Bezier curve or Hermite spline between p1 and p2
            dist = np.linalg.norm(p2 - p1)
            ctrl1 = p1 + v1 * (dist * 0.35)
            ctrl2 = p2 + tangents[best_j] * (dist * 0.35)
            
            pts = []
            for t in np.linspace(0.0, 1.0, num=int(dist * 2) + 5):
                # Cubic Bezier: (1-t)^3 P0 + 3(1-t)^2 t P1 + 3(1-t) t^2 P2 + t^3 P3
                pt = (
                    ((1 - t) ** 3) * p1 +
                    3 * ((1 - t) ** 2) * t * ctrl1 +
                    3 * (1 - t) * (t ** 2) * ctrl2 +
                    (t ** 3) * p2
                )
                pts.append((int(round(pt[0])), int(round(pt[1]))))
                
            for k in range(len(pts) - 1):
                cv2.line(bridged, pts[k], pts[k + 1], 255, thickness=1)
                
            connected.add(i)
            connected.add(best_j)
            
    return bridged

print("Bridge algorithm defined.")

# Load assets
crop = cv2.imread("scratch_crop_4530019990.png")
mask = cv2.imread("scratch_clean_mask_4530019990.png", cv2.IMREAD_GRAYSCALE)
h, w = mask.shape

# 1. Measure stroke thickness of genuine signature
dist_map = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
radii = dist_map[mask > 0]
med_radius = float(np.median(radii)) if radii.size > 0 else 2.5
pen_thickness = max(3, int(round(med_radius * 2.2)))
print("Measured pen stroke thickness:", pen_thickness, "px")

# 2. Skeletonize
skel = morphological_thinning((mask > 0).astype(np.uint8) * 255)
cv2.imwrite("scratch_skel_before.png", skel)

# 3. Bridge gaps following human writing trajectory
bridged_skel = bridge_skeleton_gaps(skel, max_gap=50)
# Second pass for remaining gaps
bridged_skel = bridge_skeleton_gaps(bridged_skel, max_gap=40)
cv2.imwrite("scratch_skel_bridged.png", bridged_skel)

# 4. Reconstruct stroke mask from bridged skeleton + original ink mask
brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pen_thickness, pen_thickness))
reconstructed = cv2.dilate(bridged_skel, brush)
# Combine with original continuous mask to keep natural pen pressure variations
combined = cv2.bitwise_or(mask, reconstructed)

# 5. Fill any small enclosed internal voids/holes
inv_combined = cv2.bitwise_not(combined)
# Floodfill background from borders
flood = inv_combined.copy()
ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
cv2.floodFill(flood, ff_mask, (0, 0), 0)
# Holes are pixels that are white in inv_combined but not connected to border
internal_holes = (flood > 0).astype(np.uint8) * 255
# Only fill small holes (< 150 px)
num_h, lbls_h, stats_h, _ = cv2.connectedComponentsWithStats(internal_holes, connectivity=8)
fill_mask = np.zeros((h, w), dtype=np.uint8)
for hl in range(1, num_h):
    if stats_h[hl, cv2.CC_STAT_AREA] < 150:
        fill_mask[lbls_h == hl] = 255

solid_signature = cv2.bitwise_or(combined, fill_mask)

# Save results
cv2.imwrite("scratch_solid_signature.png", solid_signature)

# Generate RGBA transparent rendition on white canvas using blue pen color
vis_bgr = np.full((h, w, 3), 255, dtype=np.uint8)
vis_bgr[solid_signature > 0] = [190, 60, 20] # deep royal blue BGR
bgra = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2BGRA)
bgra[:, :, 3] = solid_signature
cv2.imwrite("scratch_regenerated_4530019990.png", bgra)
print("Regenerated signature saved successfully.")
