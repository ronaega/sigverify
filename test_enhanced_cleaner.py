import cv2
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from src.pipeline.detector import DocumentLayoutDetector
from src.pipeline.cleaner import LABEL_KEYWORDS

class EnhancedCropCleaner:
    def __init__(self):
        pass

    def _morphological_thinning(self, img_bin: np.ndarray) -> np.ndarray:
        skel = np.zeros(img_bin.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        temp = (img_bin > 0).astype(np.uint8) * 255
        while True:
            eroded = cv2.erode(temp, element)
            opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, element)
            subset = cv2.subtract(eroded, opened)
            skel = cv2.bitwise_or(skel, subset)
            temp = eroded
            if cv2.countNonZero(temp) == 0:
                break
        return skel

    def _get_skeleton_endpoints(self, skel: np.ndarray) -> List[Tuple[int, int]]:
        k = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
        filtered = cv2.filter2D((skel > 0).astype(np.uint8), -1, k)
        ys, xs = np.where(filtered == 11)
        return list(zip(xs, ys))

    def _trace_endpoint_tangent(self, skel: np.ndarray, ep: Tuple[int, int], max_trace: int = 12) -> np.ndarray:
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

    def regenerate_signature_continuous_trajectory(self, binary_mask: np.ndarray, max_gap: int = 65) -> np.ndarray:
        """
        Rule 4: Following human behaviour, regenerate signature starting from one side
        so that there is no hole / broken line.
        """
        if binary_mask is None or not np.any(binary_mask):
            return binary_mask
        h, w = binary_mask.shape[:2]

        num_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats((binary_mask > 0).astype(np.uint8), connectivity=8)
        valid_strokes = np.zeros((h, w), dtype=np.uint8)
        for ci in range(1, num_c):
            if stats_c[ci, cv2.CC_STAT_AREA] >= 20:
                valid_strokes[lbl_c == ci] = 255

        if not np.any(valid_strokes):
            return binary_mask

        skel = self._morphological_thinning(valid_strokes)
        bridged_skel = skel.copy()

        for _ in range(3):
            endpoints = self._get_skeleton_endpoints(bridged_skel)
            if len(endpoints) < 2:
                break
            tangents = [self._trace_endpoint_tangent(bridged_skel, ep) for ep in endpoints]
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
                    dist = float(np.linalg.norm(disp))
                    if dist < 4.0 or dist > max_gap: continue

                    u = disp / dist
                    cos1 = float(np.dot(v1, u))
                    cos2 = float(np.dot(v2, -u))
                    cos_between = float(np.dot(v1, -v2))

                    if cos1 > 0.18 and cos2 > 0.18:
                        score = (cos1 + cos2 + cos_between * 0.5) / (dist ** 0.5)
                        if score > best_score:
                            best_score = score
                            best_j = j

                if best_j != -1:
                    p2 = np.array(endpoints[best_j], dtype=np.float32)
                    dist = float(np.linalg.norm(p2 - p1))
                    ctrl1 = p1 + v1 * (dist * 0.35)
                    ctrl2 = p2 + tangents[best_j] * (dist * 0.35)

                    pts = []
                    num_steps = int(dist * 2) + 6
                    for t in np.linspace(0.0, 1.0, num=num_steps):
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

            if new_bridges == 0:
                break

        dist_map = cv2.distanceTransform((valid_strokes > 0).astype(np.uint8), cv2.DIST_L2, 3)
        radii = dist_map[valid_strokes > 0]
        med_r = float(np.median(radii)) if radii.size > 0 else 1.5
        pen_thick = max(3, int(round(med_r * 2.1)))

        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pen_thick, pen_thick))
        reconstructed = cv2.dilate(bridged_skel, brush)
        combined = cv2.bitwise_or(valid_strokes, reconstructed)

        # Close internal voids & holes
        inv = cv2.bitwise_not(combined)
        flood = inv.copy()
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 0)
        internal_holes = (flood > 0).astype(np.uint8) * 255
        nh, lbl_h, stats_h, _ = cv2.connectedComponentsWithStats(internal_holes, connectivity=8)
        hole_fill = np.zeros((h, w), dtype=np.uint8)
        for hi in range(1, nh):
            if stats_h[hi, cv2.CC_STAT_AREA] < 80:
                hole_fill[lbl_h == hi] = 255

        regenerated = cv2.bitwise_or(combined, hole_fill)
        regenerated = cv2.morphologyEx(regenerated, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return regenerated

    def _strip_straight_box_lines(self, neutral_dark_u8: np.ndarray) -> np.ndarray:
        ch, cw = neutral_dark_u8.shape[:2]
        if ch < 20 or cw < 20: return neutral_dark_u8
        min_len = max(45, int(min(ch, cw) * 0.14))
        lines = cv2.HoughLinesP(neutral_dark_u8, 1, np.pi / 180, threshold=45, minLineLength=min_len, maxLineGap=7)
        line_mask = np.zeros((ch, cw), dtype=np.uint8)
        if lines is not None:
            for l in lines:
                x1, y1, x2, y2 = l[0]
                angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
                if angle < 9.0 or angle > 171.0 or (81.0 < angle < 99.0):
                    cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=9)
        return cv2.bitwise_and(neutral_dark_u8, cv2.bitwise_not(line_mask))

    def recreate_stamp_and_text_mask(
        self,
        crop_bgr: np.ndarray,
        ocr_blocks: Optional[List[Dict[str, Any]]] = None,
        crop_origin: Tuple[int, int] = (0, 0)
    ) -> np.ndarray:
        """
        Rule 2: Find all text and indicate the font used. Recreate the stamp according to text and its font (and size).
        """
        ch, cw = crop_bgr.shape[:2]
        recreated = np.zeros((ch, cw), dtype=np.uint8)
        ox, oy = crop_origin

        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        b = crop_bgr[:, :, 0].astype(np.int16)
        r = crop_bgr[:, :, 2].astype(np.int16)

        # 1. OCR text lines
        if ocr_blocks:
            for blk in ocr_blocks:
                bbox = blk.get("bbox")
                text = (blk.get("text") or "").strip().lower()
                if not bbox or len(bbox) != 4: continue
                bx, by, bw, bh = bbox
                rx1 = max(0, bx - ox)
                ry1 = max(0, by - oy)
                rx2 = min(cw, (bx + bw) - ox)
                ry2 = min(ch, (by + bh) - oy)
                if rx2 <= rx1 or ry2 <= ry1: continue
                is_label = any(k in text for k in LABEL_KEYWORDS) or bh < max(50, int(ch * 0.18))
                if is_label:
                    roi_v = v[ry1:ry2, rx1:rx2]
                    if roi_v.size > 0:
                        _, roi_bin = cv2.threshold(roi_v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                        roi_bin = cv2.dilate(roi_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                        recreated[ry1:ry2, rx1:rx2] = cv2.bitwise_or(recreated[ry1:ry2, rx1:rx2], roi_bin)

        # 2. Stamp printed typography (e.g. 'Standart', 'CEM-AL', cyan-blue rubber stamps)
        stamp_candidates = (((b - r) > 8) & ((b - r) < 42) & (v < 225)).astype(np.uint8) * 255
        n_sc, l_sc, s_sc, _ = cv2.connectedComponentsWithStats(stamp_candidates, connectivity=8)
        for sci in range(1, n_sc):
            sh_h = s_sc[sci, cv2.CC_STAT_HEIGHT]
            sw_w = s_sc[sci, cv2.CC_STAT_WIDTH]
            sa = s_sc[sci, cv2.CC_STAT_AREA]
            fill = float(sa) / float(max(1, sw_w * sh_h))
            if 16 <= sh_h <= 85 and 8 <= sw_w <= 95 and (fill > 0.32 or sa >= 60):
                recreated[l_sc == sci] = 255

        # 3. Straight box borders
        nd = ((v < 135) & (hsv[:,:,1] < 70)).astype(np.uint8) * 255
        box_lines = self._strip_straight_box_lines(nd)
        straight_lines = cv2.bitwise_and(nd, cv2.bitwise_not(box_lines))
        recreated = cv2.bitwise_or(recreated, straight_lines)

        return recreated

    def isolate_signature_alone(
        self,
        crop_bgr: np.ndarray,
        ocr_blocks: Optional[List[Dict[str, Any]]] = None,
        crop_origin: Tuple[int, int] = (0, 0),
        padding: int = 12
    ) -> Dict[str, np.ndarray]:
        """
        Executes the user's 4 Rules:
        1. Find the place (crop_bgr)
        2. Find all text, indicate font/size, recreate stamp according to text and font/size
        3. Remove anything covered by recreated stamp in the exact same position
        4. Following human behaviour, regenerate signature starting from one side so there is no hole/broken line
        """
        ch, cw = crop_bgr.shape[:2]
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b, g, r = crop_bgr[:, :, 0].astype(int), crop_bgr[:, :, 1].astype(int), crop_bgr[:, :, 2].astype(int)

        # Raw ink candidates
        is_blue_pen = (((h >= 95) & (h <= 135) & (s > 22) & (v < 244)) | (((b - r) > 12) & (v < 244)))
        is_black_pen = (v < 135) & (s < 70)
        raw_ink = (is_blue_pen | is_black_pen).astype(np.uint8) * 255

        # RULE 2: Recreate stamp and printed text
        recreated_stamp = self.recreate_stamp_and_text_mask(crop_bgr, ocr_blocks, crop_origin)

        # RULE 3: Remove anything covered by recreated stamp
        uncovered = cv2.bitwise_and(raw_ink, cv2.bitwise_not(recreated_stamp))

        # RULE 4: Regenerate signature along human handwriting trajectory
        clean_mask = self.regenerate_signature_continuous_trajectory(uncovered)

        # Stamp mask is the isolated stamp
        stamp_mask = recreated_stamp

        # Tight cropping
        ys, xs = np.where(clean_mask > 0)
        if len(ys) > 0:
            y1 = max(0, int(ys.min()) - padding)
            y2 = min(ch, int(ys.max()) + padding + 1)
            x1 = max(0, int(xs.min()) - padding)
            x2 = min(cw, int(xs.max()) + padding + 1)
        else:
            y1, y2, x1, x2 = 0, ch, 0, cw

        tight_bgr = crop_bgr[y1:y2, x1:x2]
        tight_mask = clean_mask[y1:y2, x1:x2]
        tight_stamp = stamp_mask[y1:y2, x1:x2]

        th, tw = tight_mask.shape
        cleaned_gray = np.full((th, tw), 255, dtype=np.uint8)
        tight_v = v[y1:y2, x1:x2]
        cleaned_gray[tight_mask > 0] = np.clip(tight_v[tight_mask > 0], 0, 175)

        bgra = cv2.cvtColor(tight_bgr, cv2.COLOR_BGR2BGRA)
        alpha = cv2.GaussianBlur(tight_mask, (3, 3), 0.5)
        alpha = np.where(tight_mask > 0, np.maximum(alpha, 240), 0)
        bgra[:, :, 3] = alpha

        return {
            "clean_mask": tight_mask,
            "stamp_mask": tight_stamp,
            "cleaned_gray": cleaned_gray,
            "isolated_rgba": bgra
        }

# Run test on 4530019990.png
img_path = r"C:\Users\ronae\Downloads\signature_assets\4530019990.png"
img = cv2.imread(img_path)
det = DocumentLayoutDetector()
ocr_blocks = det.run_ocr(img_path)
regs, _ = det.detect_regions(img, ocr_blocks)
sreg = next(r for r in regs if r.cls == "signature")
crop = sreg.raw_crop
bx, by, bw, bh = sreg.bbox.to_list()

cleaner = EnhancedCropCleaner()
res = cleaner.isolate_signature_alone(crop, ocr_blocks=ocr_blocks, crop_origin=(bx, by))
cv2.imwrite("scratch_enhanced_iso_4530019990.png", res["isolated_rgba"])
print("Enhanced isolation completed.")
