"""
Signature & Stamp Separation v3 (Universal All-Document Dual-Mode OpenCV Pipeline)
Handles ALL real-world document overlap archetypes automatically with zero hallucination:
  0. Unsigned / Empty Signature Boxes & Blank Pages -> cleanly returns empty masks (no fake text splits)
  1. Multi-Hue Color (e.g., Blue Pen over Red/Magenta Stamp) -> Hue-channel + geometric assignment
  2. Colored Pen over Black/Gray Stamp (or Black Pen + Colored Logo over Black Stamp) ->
     Chromatic vs. Achromatic non-box separation guided by cursive stroke geometry
  3. Dual-Tone & Same-Hue Color (Blue-on-Blue, Violet-on-Cyan, Navy-on-Royal-Blue) ->
     Achromatic form-label removal + Beer-Lambert Optical Purity (`blue_purity`, `rg_purity`)
     + 3-Component GMM + Cursive-vs-Stamp cluster selection + fragment reassignment & gap healing
  4. Monochrome Grayscale (Black Pen over Circular/Rectangular Black Stamp) ->
     Fast 360-pt Polar Ring refinement + 10-deg angular gap preservation + DPI-scaled glyph & header removal
"""

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import cv2
import numpy as np
from sklearn.mixture import GaussianMixture


@dataclass
class SeparationConfig:
    """Tunable parameters (can be populated directly from Local LLM / Gemini Neon JSON output)."""
    roi_norm: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2) in [0, 1]
    mode: str = "auto"                   # "auto", "color", or "monochrome"
    color_ratio_threshold: float = 0.05  # Threshold to auto-route between Color and Monochrome
    remove_black_box: bool = True
    # Mode A (Color) parameters
    n_gmm_components: int = 3
    sig_is_lowest_purity: bool = True
    # Mode B (Monochrome) parameters
    stamp_shape: str = "auto"            # "auto", "circular", "rectangular"
    max_glyph_height: int = 10
    # Rendering parameters
    inpaint_intersections: bool = True
    # Explicit Target Scene Profile ("auto" = current default configuration)
    stamp_exists: str = "auto"           # "auto", "yes", or "no"
    stamp_has_text: str = "auto"         # "auto", "yes", or "no"
    has_outer_text: str = "auto"         # "auto", "yes", or "no"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SeparationConfig":
        cfg = cls()
        if not data or not isinstance(data, dict):
            return cfg
        for key, val in data.items():
            if val is None or not hasattr(cfg, key):
                continue
            if key == "roi_norm":
                if isinstance(val, (list, tuple)) and len(val) == 4:
                    try:
                        setattr(cfg, key, tuple(float(x) for x in val))
                    except Exception:
                        pass
            elif isinstance(getattr(cfg, key), bool):
                if isinstance(val, str):
                    setattr(cfg, key, val.strip().lower() in ("true", "1", "yes"))
                else:
                    setattr(cfg, key, bool(val))
            elif isinstance(getattr(cfg, key), int):
                try:
                    setattr(cfg, key, int(float(val)))
                except Exception:
                    pass
            elif isinstance(getattr(cfg, key), float):
                try:
                    setattr(cfg, key, float(val))
                except Exception:
                    pass
            elif isinstance(getattr(cfg, key), str):
                s = str(val).strip().lower()
                if key == "mode" and s in ("auto", "color", "monochrome"):
                    setattr(cfg, key, s)
                elif key == "stamp_shape" and s in ("auto", "circular", "rectangular"):
                    setattr(cfg, key, s)
                elif key in ("stamp_exists", "stamp_has_text", "has_outer_text") and s in ("auto", "yes", "no"):
                    setattr(cfg, key, s)
        cfg.n_gmm_components = max(2, min(5, int(cfg.n_gmm_components)))
        cfg.max_glyph_height = max(4, min(40, int(cfg.max_glyph_height)))
        cfg.color_ratio_threshold = max(0.005, min(0.50, float(cfg.color_ratio_threshold)))
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["roi_norm"] is not None:
            d["roi_norm"] = list(d["roi_norm"])
        return d


# ============================================================
# 1. SPATIAL-CLUSTERED AUTO-ROI (COLOR + HYBRID + MONOCHROME)
# ============================================================
def auto_detect_roi(image_bgr: np.ndarray, pad_ratio: float = 0.09) -> Tuple[int, int, int, int]:
    """
    Automatically locates the signature & stamp ROI across portrait, landscape, color,
    hybrid (colored pen + black stamp), monochrome, tight-cropped, and unsigned documents.
    """
    h, w = image_bgr.shape[:2]
    # Tight pre-cropped signature snippets (like desktop snips) should be processed in full
    if max(h, w) <= 650 and min(h, w) <= 450:
        return 0, 0, int(w), int(h)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    b_ch, g_ch, r_ch = [c.astype(np.int16) for c in cv2.split(image_bgr)]
    chroma_spread = np.maximum(np.maximum(b_ch, g_ch), r_ch) - np.minimum(np.minimum(b_ch, g_ch), r_ch)

    # Strong color check (ignores 1-2px ClearType fringes on monochrome black text)
    strong_mask = (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] <= 235) & (chroma_spread >= 50)
    strong_cnt = int(np.count_nonzero(strong_mask))

    # Secondary check for pale/faint genuine colored pen (e.g., KARPOWERSHIP) via high B-R coherence
    mod_mask = (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] <= 235) & (chroma_spread >= 26)
    mod_cnt = int(np.count_nonzero(mod_mask))
    has_coherent_mod = False
    if strong_cnt < 300 and mod_cnt >= 800:
        br_vals = (b_ch[mod_mask] - r_ch[mod_mask]).astype(np.float32)
        coherence = abs(float(br_vals.mean())) / max(float(np.abs(br_vals).mean()), 1e-5)
        has_coherent_mod = (coherence >= 0.82)

    if strong_cnt >= 300 or has_coherent_mod:
        seed_mask = (strong_mask if strong_cnt >= 300 else mod_mask).astype(np.uint8) * 255
        seed_mask = cv2.morphologyEx(seed_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        # Cluster colored ink spatially so stray top-of-page spots don't stretch the ROI across the full page
        dk = max(35, int(round(min(h, w) * 0.045)))
        if dk % 2 == 0:
            dk += 1
        merged = cv2.dilate(seed_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (dk, dk)))
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

        best_lbl = -1
        best_score = -1.0
        for i in range(1, num_l):
            bx, by, bw, bh = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])
            ink_cnt = int(np.count_nonzero(seed_mask[by:by + bh, bx:bx + bw]))
            if ink_cnt < 120:
                continue
            cy_norm = (by + bh * 0.5) / max(1, h)
            cx_norm = (bx + bw * 0.5) / max(1, w)
            # Slightly favor the standard signing quadrant without ignoring landscape right-side stamps
            pos_boost = 1.0 + 0.45 * cy_norm + 0.30 * cx_norm
            sc = ink_cnt * pos_boost
            if sc > best_score:
                best_score = sc
                best_lbl = i

        if best_lbl > 0:
            bx, by, bw, bh = int(stats[best_lbl, 0]), int(stats[best_lbl, 1]), int(stats[best_lbl, 2]), int(stats[best_lbl, 3])
            pad_search = max(40, int(min(h, w) * 0.03))
            sx1, sy1 = max(0, bx - pad_search), max(0, by - pad_search)
            sx2, sy2 = min(w, bx + bw + pad_search), min(h, by + bh + pad_search)

            sub_hsv = hsv[sy1:sy2, sx1:sx2]
            sub_sp = chroma_spread[sy1:sy2, sx1:sx2]
            sub_col = ((sub_hsv[:, :, 1] >= 35) & (sub_hsv[:, :, 2] <= 235) & (sub_sp >= 24)).astype(np.uint8) * 255
            ys, xs = np.where(sub_col > 0)
            if len(xs) >= 50:
                x1, x2 = sx1 + int(np.percentile(xs, 0.5)), sx1 + int(np.percentile(xs, 99.5))
                y1, y2 = sy1 + int(np.percentile(ys, 0.5)), sy1 + int(np.percentile(ys, 99.5))

                # Expand to include adjacent overlapping black stamp/signature ink (e.g., violet pen over black stamp)
                gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
                ex1, ey1 = max(0, x1 - int(w * 0.10)), max(0, y1 - int(h * 0.05))
                ex2, ey2 = min(w, x2 + int(w * 0.12)), min(h, y2 + int(h * 0.05))
                sub_g = gray[ey1:ey2, ex1:ex2]
                sub_dark = (sub_g < 185).astype(np.uint8) * 255
                # Strip straight box lines before expanding so we don't grab unrelated table borders
                hl = cv2.morphologyEx(sub_dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, (ex2 - ex1) // 3), 1)))
                vl = cv2.morphologyEx(sub_dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(35, (ey2 - ey1) // 2))))
                sub_dark = cv2.bitwise_and(sub_dark, cv2.bitwise_not(cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((5, 5), np.uint8))))
                d_merged = cv2.dilate(sub_dark, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31)))
                dn, _, dstats, _ = cv2.connectedComponentsWithStats(d_merged, connectivity=8)
                rx1, ry1, rx2, ry2 = x1 - ex1, y1 - ey1, x2 - ex1, y2 - ey1
                for di in range(1, dn):
                    dx, dy, dw, dh = int(dstats[di, 0]), int(dstats[di, 1]), int(dstats[di, 2]), int(dstats[di, 3])
                    if dx < rx2 and dx + dw > rx1 and dy < ry2 and dy + dh > ry1 and int(dstats[di, 4]) > 600:
                        x1 = min(x1, ex1 + dx)
                        y1 = min(y1, ey1 + dy)
                        x2 = max(x2, ex1 + dx + dw)
                        y2 = max(y2, ey1 + dy + dh)

                pad_x = max(22, int((x2 - x1) * pad_ratio))
                pad_y = max(22, int((y2 - y1) * pad_ratio))
                return int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y)), int(min(w, x2 + pad_x)), int(min(h, y2 + pad_y))

    # Monochrome fallback: search lower-right region (standard PO/contract signature zone)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    y_start, x_start = int(h * 0.65), int(w * 0.45)
    sub = gray[y_start:int(h * 0.96), x_start:int(w * 0.98)]
    dark = (sub < 190).astype(np.uint8) * 255

    k_size = max(25, int(round(min(h, w) * 0.014)))
    if k_size % 2 == 0:
        k_size += 1
    merged = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size)))
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    if num_l <= 1:
        return 0, 0, int(w), int(h)

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x1 = x_start + int(stats[largest, cv2.CC_STAT_LEFT])
    y1 = y_start + int(stats[largest, cv2.CC_STAT_TOP])
    x2 = x1 + int(stats[largest, cv2.CC_STAT_WIDTH])
    y2 = y1 + int(stats[largest, cv2.CC_STAT_HEIGHT])

    pad_x = max(20, int((x2 - x1) * pad_ratio))
    pad_y = max(20, int((y2 - y1) * pad_ratio))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    if (rx2 - rx1) < 25 or (ry2 - ry1) < 25:
        return 0, 0, int(w), int(h)
    return int(rx1), int(ry1), int(rx2), int(ry2)


# ============================================================
# 2. BOX LINES, PRINTED FORM LABELS & GEOMETRY SCORER
# ============================================================
def detect_box_lines(
    gray_u8: np.ndarray,
    protect_mask: Optional[np.ndarray] = None,
    h_len: int = 32,
    v_len: int = 24,
) -> np.ndarray:
    """Detects straight horizontal and vertical printed signature-box border lines."""
    dark = (gray_u8 < 200).astype(np.uint8) * 255
    if protect_mask is not None:
        dark[protect_mask > 0] = 0

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, h_len), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, v_len)))
    h_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, v_kernel)
    lines = cv2.bitwise_or(h_lines, v_lines)
    return cv2.dilate(lines, np.ones((3, 3), np.uint8))


def detect_form_header_labels(
    gray_u8: np.ndarray,
    box_lines: np.ndarray,
    protect_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Identifies printed monochrome form header/footer rows (e.g., 'Yetkili Imza / Firma Kasesi:',
    'Authorized Signature and Company Stamp', 'We hereby accept...') sitting directly along
    detected horizontal box borders so they never pollute signature or stamp layers.
    """
    rh, rw = gray_u8.shape[:2]
    label_mask = np.zeros((rh, rw), dtype=np.uint8)
    if np.count_nonzero(box_lines) < 50:
        return label_mask

    # Locate strong horizontal box borders by row density
    row_counts = np.sum(box_lines > 0, axis=1)
    h_rows = np.where(row_counts >= max(40, int(rw * 0.25)))[0]
    if len(h_rows) == 0:
        return label_mask

    # Group contiguous horizontal line rows into distinct border y-coordinates
    border_ys: List[int] = []
    start = int(h_rows[0])
    prev = int(h_rows[0])
    for y in h_rows[1:]:
        if int(y) - prev > 8:
            border_ys.append((start + prev) // 2)
            start = int(y)
        prev = int(y)
    border_ys.append((start + prev) // 2)

    dark = (gray_u8 < 195).astype(np.uint8) * 255
    dark = cv2.bitwise_and(dark, cv2.bitwise_not(box_lines))
    if protect_mask is not None:
        dark[protect_mask > 0] = 0

    # Band heights proportional to ROI scale (form header letters sit 4..65px below top/bottom box border)
    max_lh = max(24, int(round(rh * 0.14)))
    band_h = max(36, int(round(rh * 0.19)))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    for by in border_ys:
        # Check narrow horizontal text band immediately below each horizontal box border
        band_y1 = by + 2
        band_y2 = min(rh, by + band_h)
        band_comps = []
        for i in range(1, num_l):
            x_cc = int(stats[i, cv2.CC_STAT_LEFT])
            y_cc = int(stats[i, cv2.CC_STAT_TOP])
            w_cc = int(stats[i, cv2.CC_STAT_WIDTH])
            h_cc = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if y_cc >= band_y1 and (y_cc + h_cc) <= band_y2:
                # Single printed glyph / punctuation mark (NOT a sweeping signature loop!)
                if h_cc <= max_lh and w_cc <= int(max_lh * 1.45) and area <= int(max_lh * max_lh * 0.65):
                    band_comps.append((i, x_cc, y_cc, w_cc, h_cc))

        # Only classify as a printed form header line if >= 6 uniform-baseline glyphs align horizontally
        if len(band_comps) >= 6:
            hs = np.array([c[4] for c in band_comps], dtype=np.float32)
            ys_bot = np.array([c[2] + c[4] for c in band_comps], dtype=np.float32)
            med_bot = float(np.median(ys_bot))
            aligned = [c for c in band_comps if abs((c[2] + c[4]) - med_bot) <= max(10.0, float(np.median(hs)) * 0.55)]
            if len(aligned) >= 6:
                for comp_id, *_ in aligned:
                    label_mask[labels == comp_id] = 255

    return label_mask


def score_cursive_vs_stamp(mask: np.ndarray) -> Dict[str, float]:
    """
    Physics-based geometric classifier distinguishing handwritten cursive signatures
    (long sweeping low-density continuous arcs) from printed corporate stamps
    (dozens of small uniform glyphs or thick solid logo blocks).
    """
    rh, rw = mask.shape[:2]
    total_px = int(np.count_nonzero(mask))
    if total_px < 40:
        return {"score": -10.0, "sweeping_ratio": 0.0, "glyph_count": 0, "max_span_ratio": 0.0, "mean_radius": 0.0}

    diag = float(np.hypot(rw, rh))
    bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

    sweeping_px = 0
    glyph_count = 0
    glyph_px = 0
    max_span = 0.0
    max_comp_px = 0

    for i in range(1, num_l):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w_cc = int(stats[i, cv2.CC_STAT_WIDTH])
        h_cc = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 8:
            continue
        span = float(np.hypot(w_cc, h_cc))
        extent = area / float(max(1, w_cc * h_cc))
        max_span = max(max_span, span)
        max_comp_px = max(max_comp_px, area)

        if span >= max(42.0, diag * 0.13) and extent < 0.32:
            sweeping_px += area
        elif area < max(1200, int(diag * diag * 0.0025)) and span < diag * 0.11:
            glyph_count += 1
            glyph_px += area

    dist = cv2.distanceTransform((mask > 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
    nz_dist = dist[mask > 0]
    p90_rad = float(np.percentile(nz_dist, 90)) if nz_dist.size > 0 else 0.0

    sweeping_ratio = sweeping_px / float(max(1, total_px))
    glyph_ratio = glyph_px / float(max(1, total_px))
    max_span_ratio = max_span / max(1.0, diag)
    largest_frac = max_comp_px / float(max(1, total_px))

    # Higher score => more likely to be a handwritten cursive signature
    # Penalize many small disconnected glyphs & very thick solid logo blocks
    thickness_pen = max(0.0, (p90_rad / max(1.0, diag * 0.012)) - 1.0) * 0.8
    score = (
        2.4 * sweeping_ratio
        + 1.6 * max_span_ratio
        + 1.0 * largest_frac
        - 1.8 * glyph_ratio
        - 0.015 * min(glyph_count, 80)
        - thickness_pen
    )
    return {
        "score": float(score),
        "sweeping_ratio": float(sweeping_ratio),
        "glyph_count": int(glyph_count),
        "max_span_ratio": float(max_span_ratio),
        "mean_radius": float(p90_rad),
    }


def _refine_sig_and_stamp_masks(
    sig_mask: np.ndarray,
    stamp_mask: np.ndarray,
    box_lines: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Post-processing cleanup:
      1. Reassigns tiny compact stamp-edge speckles from sig_mask back to stamp_mask.
      2. Bridges tiny 1-3px breaks in sig_mask where it crossed box_lines or stamp_mask.
      3. Cleans tiny dust from stamp_mask.
    """
    rh, rw = sig_mask.shape[:2]
    diag = float(np.hypot(rw, rh))

    # Bridge 1-3px crossing breaks along continuous pen arcs
    sig_bridged = cv2.morphologyEx(sig_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(sig_bridged, connectivity=8)

    sig_clean = np.zeros_like(sig_mask)
    leaked_to_stamp = np.zeros_like(sig_mask)

    min_major_span = max(32.0, diag * 0.065)
    for i in range(1, num_l):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w_cc = int(stats[i, cv2.CC_STAT_WIDTH])
        h_cc = int(stats[i, cv2.CC_STAT_HEIGHT])
        span = float(np.hypot(w_cc, h_cc))
        extent = area / float(max(1, w_cc * h_cc))
        comp = (labels == i)
        on_border = float(np.mean(box_lines[comp] > 0)) if np.any(comp) else 0.0

        if on_border >= 0.65:
            continue
        # Keep genuine sweeping strokes, handwritten digits/dates (medium span + thin), or elongated arcs
        if span >= min_major_span or (area >= 35 and extent < 0.34 and span >= max(16.0, diag * 0.028)):
            # Preserve bridged pixels only where real ink or box crossing existed
            valid_bridge = (sig_mask > 0) | ((box_lines > 0) & (sig_bridged > 0))
            sig_clean[comp & valid_bridge] = 255
        elif area >= 10:
            leaked_to_stamp[comp & (sig_mask > 0)] = 255

    # Safety: if filtering was too strict and wiped a very short signature, fall back to area >= 25
    if np.count_nonzero(sig_clean) < 120 and np.count_nonzero(sig_mask) >= 150:
        for i in range(1, num_l):
            area = int(stats[i, cv2.CC_STAT_AREA])
            comp = (labels == i)
            on_border = float(np.mean(box_lines[comp] > 0)) if np.any(comp) else 0.0
            if area >= 25 and on_border < 0.65:
                sig_clean[comp & (sig_mask > 0)] = 255
        leaked_to_stamp[:] = 0

    # Return rejected tiny stamp-edge fragments to stamp_mask and clean dust
    stamp_merged = cv2.bitwise_or(stamp_mask, leaked_to_stamp)
    s_num, s_labels, s_stats, _ = cv2.connectedComponentsWithStats(stamp_merged, connectivity=8)
    stamp_clean = np.zeros_like(stamp_mask)
    for i in range(1, s_num):
        if int(s_stats[i, cv2.CC_STAT_AREA]) >= 6:
            stamp_clean[s_labels == i] = 255

    return sig_clean, stamp_clean


# ============================================================
# 3. STEP 0 MODE ROUTING & ARCHETYPE SOLVERS
# ============================================================
def route_separation_mode(roi_bgr: np.ndarray, cfg: SeparationConfig) -> Tuple[str, str, float]:
    """
    Step 0: Automatic Color vs. Monochrome Router.
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    b_ch, _, r_ch = cv2.split(roi_bgr)
    chroma_diff = np.abs(b_ch.astype(np.int16) - r_ch.astype(np.int16))
    dark_px = int(np.sum(gray < 200))
    colored_px = int(np.sum((gray < 200) & (chroma_diff > 18)))
    color_ratio = colored_px / max(dark_px, 1)

    selected_mode = cfg.mode
    if selected_mode == "auto":
        selected_mode = "color" if color_ratio >= cfg.color_ratio_threshold else "monochrome"

    mode_label = "MODE A: COLOR" if selected_mode == "color" else "MODE B: MONOCHROME"
    return selected_mode, mode_label, float(color_ratio)


def _separate_achromatic_cursive_vs_text(
    ink_no_box: np.ndarray,
    gray: np.ndarray,
    cfg: SeparationConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Separates sweeping black cursive signature strokes from black printed stamp text
    when both share identical monochrome grayscale intensity (non-circular stamps).
    """
    rh, rw = ink_no_box.shape[:2]
    diag = float(np.hypot(rw, rh))
    sig_mask = np.zeros_like(ink_no_box)
    stamp_mask = np.zeros_like(ink_no_box)
    debug_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # First try thin-stroke distance filtering + connected-component span/extent
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(ink_no_box, connectivity=8)
    for i in range(1, num_l):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w_cc = int(stats[i, cv2.CC_STAT_WIDTH])
        h_cc = int(stats[i, cv2.CC_STAT_HEIGHT])
        span = float(np.hypot(w_cc, h_cc))
        extent = area / float(max(1, w_cc * h_cc))
        # Sweeping cursive loops have large span and low bounding-box fill density
        if span >= max(45.0, diag * 0.16) and extent < 0.36:
            sig_mask[labels == i] = 255
        elif area >= 8:
            stamp_mask[labels == i] = 255

    debug_vis[sig_mask > 0] = (40, 40, 220)
    debug_vis[stamp_mask > 0] = (220, 110, 20)
    return sig_mask, stamp_mask, debug_vis


def separate_mode_a_color(
    roi_bgr: np.ndarray,
    cfg: SeparationConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Mode A (Color) covering ALL 3 color archetypes automatically:
      A1. Multi-Hue (e.g., Blue Pen + Red/Magenta Stamp)
      A2. Colored Pen over Black/Gray Stamp (or Black Pen + Colored Logo over Black Stamp)
      A3. Dual-Tone & Same-Hue Blue-on-Blue via Beer-Lambert Optical Purity + 3-Component GMM
          + Cursive-vs-Stamp cluster selection (immune to printed black text leakage!)
    """
    rh, rw = roi_bgr.shape[:2]
    gray_u8 = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32)
    b_ch, g_ch, r_ch = [c.astype(np.float32) for c in cv2.split(roi_bgr)]
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]

    chroma_spread = np.maximum(np.maximum(b_ch, g_ch), r_ch) - np.minimum(np.minimum(b_ch, g_ch), r_ch)
    absorption = np.maximum(255.0 - gray, 1.0)
    blue_purity = np.clip((b_ch - r_ch) / absorption, -2.0, 2.5)
    rg_purity = np.clip((r_ch - g_ch) / absorption, -2.0, 2.5)
    chroma_purity = np.sqrt(blue_purity ** 2 + rg_purity ** 2)

    # Strict chromatic mask that rejects neutral black box borders & 'Yetkili Imza / Firma Kasesi:' text
    strong_color = ((s_ch >= 34) & (chroma_spread >= 24) & (chroma_purity >= 0.23) & (gray < 215)).astype(np.uint8) * 255

    if cfg.remove_black_box:
        box_lines = detect_box_lines(gray_u8, protect_mask=strong_color, h_len=max(18, rw // 7), v_len=max(16, rh // 5))
        if cfg.has_outer_text != "no":
            form_labels = detect_form_header_labels(gray_u8, box_lines, protect_mask=strong_color)
        else:
            form_labels = np.zeros((rh, rw), dtype=np.uint8)
        pure_black = ((gray < 210) & ((s_ch < 32) | (chroma_spread < 22) | (chroma_purity < 0.21))).astype(np.uint8) * 255
        template_mask = cv2.bitwise_or(cv2.bitwise_or(box_lines, form_labels), pure_black)
    else:
        box_lines = np.zeros((rh, rw), dtype=np.uint8)
        if cfg.has_outer_text == "yes":
            form_labels = detect_form_header_labels(gray_u8, box_lines, protect_mask=strong_color)
            pure_black = ((gray < 210) & ((s_ch < 32) | (chroma_spread < 22) | (chroma_purity < 0.21))).astype(np.uint8) * 255
            template_mask = cv2.bitwise_or(form_labels, pure_black)
        else:
            form_labels = np.zeros((rh, rw), dtype=np.uint8)
            template_mask = np.zeros((rh, rw), dtype=np.uint8)

    # Explicit user setting: Stamp does NOT exist -> extract ALL colored signature pen strokes cleanly
    # without splitting the pen ink via GMM!
    if cfg.stamp_exists == "no":
        paper_gray = float(np.percentile(gray_u8, 80))
        dark_lim = min(225.0, paper_gray - 15.0)

        # Primary vivid colored pen strokes (strips achromatic black outer text & vertical borders cleanly)
        core = (
            (((b_ch - r_ch >= 18) & (chroma_spread >= 20) & (s_ch >= 36))
             | ((chroma_spread >= 28) & (s_ch >= 44)))
            & (gray < dark_lim)
        )
        # Fallback for darker navy/muted colored pen
        if int(np.count_nonzero(core)) < 40:
            core = (
                (((b_ch - r_ch >= 13) & (chroma_spread >= 14) & (s_ch >= 26))
                 | ((chroma_spread >= 22) & (s_ch >= 34)))
                & (gray < dark_lim)
            )

        core_u8 = core.astype(np.uint8) * 255
        # Smooth anti-aliased edge recovery only where chromatic pixels touch core pen strokes
        dil_core = cv2.dilate(core_u8, np.ones((3, 3), np.uint8)) > 0
        soft_edge = dil_core & (gray < min(234.0, paper_gray - 8.0)) & (chroma_spread >= 13) & (s_ch >= 24)
        sig_mask = (core | soft_edge).astype(np.uint8) * 255

        # Heal tiny 1-2px crossing notches where black outer text ('IMZA', headers) crossed a colored stroke
        if cfg.has_outer_text != "no":
            sig_mask = cv2.morphologyEx(sig_mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        else:
            # If user says there is NO outer text, also recover any dark pen crossing pixels directly touching colored ink
            touch_dark = dil_core & (gray < dark_lim) & (box_lines == 0)
            sig_mask = cv2.bitwise_or(sig_mask, touch_dark.astype(np.uint8) * 255)

        # Remove isolated tiny 1-3px speckles
        n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(sig_mask, connectivity=8)
        keep_lut = np.where(st_cc[:, cv2.CC_STAT_AREA] >= 4, np.uint8(255), np.uint8(0))
        keep_lut[0] = 0
        sig_mask = keep_lut[lbl_cc]

        stamp_empty = np.zeros((rh, rw), dtype=np.uint8)
        debug_vis = np.full((rh, rw, 3), 245, dtype=np.uint8)
        debug_vis[sig_mask > 0] = (40, 40, 220)
        debug_vis[template_mask > 0] = (175, 175, 175)
        lbl_tag = "NO STAMP: COLOR PEN (STRIP OUTER TEXT)" if cfg.has_outer_text != "no" else "NO STAMP: COLOR PEN ONLY"
        return sig_mask, stamp_empty, template_mask, debug_vis, lbl_tag

    # Non-box, non-header achromatic ink (detects gray/black stamps under colored pens!)
    non_box_black = ((gray < 192) & (strong_color == 0) & (box_lines == 0) & (form_labels == 0)).astype(np.uint8) * 255
    non_box_black = cv2.morphologyEx(non_box_black, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))

    # --------------------------------------------------------
    # ARCHETYPE A1: Multi-Hue (e.g., Blue Pen + Red/Magenta Stamp)
    # --------------------------------------------------------
    blue_ink = ((strong_color > 0) & (b_ch > r_ch + 16)).astype(np.uint8) * 255
    red_ink = ((strong_color > 0) & (r_ch > b_ch + 16)).astype(np.uint8) * 255
    blue_px = int(np.count_nonzero(blue_ink))
    red_px = int(np.count_nonzero(red_ink))

    if blue_px >= 900 and red_px >= 900 and (min(blue_px, red_px) / float(max(blue_px, red_px))) >= 0.08:
        sc_b = score_cursive_vs_stamp(blue_ink)["score"]
        sc_r = score_cursive_vs_stamp(red_ink)["score"]
        sig_is_blue = (sc_b >= sc_r)
        if not cfg.sig_is_lowest_purity:
            sig_is_blue = not sig_is_blue
        raw_sig = blue_ink if sig_is_blue else red_ink
        raw_stamp = red_ink if sig_is_blue else blue_ink
        sig_clean, stamp_clean = _refine_sig_and_stamp_masks(raw_sig, raw_stamp, box_lines)

        debug_vis = np.full((rh, rw, 3), 245, dtype=np.uint8)
        debug_vis[sig_clean > 0] = (40, 40, 220)
        debug_vis[stamp_clean > 0] = (220, 110, 20)
        return sig_clean, stamp_clean, template_mask, debug_vis, "MODE A1: MULTI-HUE COLOR"

    # --------------------------------------------------------
    # ARCHETYPE A2: Colored Pen over Black/Gray Stamp (OR Colored Logo + Black Stamp/Pen)
    # --------------------------------------------------------
    col_px = int(np.count_nonzero(strong_color))
    blk_px = int(np.count_nonzero(non_box_black))
    # Only trigger A2 when substantial non-box black stamp ink coexists with colored ink
    if col_px >= 1000 and blk_px >= 3200 and (blk_px / float(col_px + blk_px)) >= 0.34:
        # Distinguish compact solid colored logo (e.g., 4530024222 blue globe: top_fill=0.69)
        # vs. sweeping colored pen strokes (e.g., onay/KARPOWERSHIP/Scan0969: top_fill=0.12..0.18)
        sc_closed = cv2.morphologyEx(strong_color, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cn_l, _, c_st, _ = cv2.connectedComponentsWithStats(sc_closed, connectivity=8)
        is_compact_logo = False
        if cn_l > 1:
            top_i = 1 + int(np.argmax(c_st[1:, cv2.CC_STAT_AREA]))
            top_area = int(c_st[top_i, cv2.CC_STAT_AREA])
            top_fill = top_area / float(max(1, int(c_st[top_i, cv2.CC_STAT_WIDTH]) * int(c_st[top_i, cv2.CC_STAT_HEIGHT])))
            top_frac = top_area / float(max(1, col_px))
            is_compact_logo = (top_fill > 0.42 and top_frac > 0.35)

        # Case A2a: Colored ink is sweeping cursive pen (KARPOWERSHIP, Scan0969, onay_PO4530017512)
        if not is_compact_logo:
            # Hysteresis grow into slightly paler connected pen strokes (S >= 22, spread >= 14)
            soft_color = ((s_ch >= 22) & (chroma_spread >= 14) & (chroma_purity >= 0.14) & (gray < 218) & (box_lines == 0)).astype(np.uint8) * 255
            soft_bridged = cv2.morphologyEx(soft_color, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            sn, slbl, _, _ = cv2.connectedComponentsWithStats(soft_bridged, connectivity=8)
            grown_color = strong_color.copy()
            for si in range(1, sn):
                comp = (slbl == si)
                if np.any(strong_color[comp] > 0):
                    grown_color[comp & (soft_color > 0)] = 255
            rem_black = cv2.bitwise_and(non_box_black, cv2.bitwise_not(grown_color))

            raw_sig = grown_color if cfg.sig_is_lowest_purity else rem_black
            raw_stamp = rem_black if cfg.sig_is_lowest_purity else grown_color
            sig_clean, stamp_clean = _refine_sig_and_stamp_masks(raw_sig, raw_stamp, box_lines)

            debug_vis = np.full((rh, rw, 3), 245, dtype=np.uint8)
            debug_vis[sig_clean > 0] = (40, 40, 220)
            debug_vis[stamp_clean > 0] = (220, 110, 20)
            return sig_clean, stamp_clean, cv2.bitwise_or(box_lines, form_labels), debug_vis, "MODE A2: COLOR PEN + BLACK STAMP"

        # Case A2b: Colored ink is a compact logo (e.g., 4530024222 blue globe + black stamp + black pen)
        sig_blk, stamp_blk, debug_vis = _separate_achromatic_cursive_vs_text(non_box_black, gray_u8, cfg)
        stamp_all = cv2.bitwise_or(stamp_blk, strong_color)
        if not cfg.sig_is_lowest_purity:
            sig_blk, stamp_all = stamp_all, sig_blk
        sig_clean, stamp_clean = _refine_sig_and_stamp_masks(sig_blk, stamp_all, box_lines)
        debug_vis = np.full((rh, rw, 3), 245, dtype=np.uint8)
        debug_vis[sig_clean > 0] = (40, 40, 220)
        debug_vis[stamp_clean > 0] = (220, 110, 20)
        return sig_clean, stamp_clean, cv2.bitwise_or(box_lines, form_labels), debug_vis, "MODE A2: HYBRID LOGO + MONO PEN"

    # --------------------------------------------------------
    # ARCHETYPE A3: Dual-Tone & Same-Hue Color (Blue-on-Blue Beer-Lambert Optical Purity + 3-GMM)
    # --------------------------------------------------------
    colored_ink = (
        (gray < 218)
        & (s_ch >= 32)
        & (chroma_spread >= 22)
        & (chroma_purity >= 0.22)
        & ((box_lines == 0) | (chroma_purity >= 0.30))
    )
    core_mask = colored_ink & (gray < 196)

    cy, cx = np.where(core_mask)
    ay, ax = np.where(colored_ink)
    if len(cy) < 40 or len(ay) < 40:
        empty = np.zeros((rh, rw), dtype=np.uint8)
        return empty, empty, template_mask, roi_bgr.copy(), "MODE A: COLOR (EMPTY)"

    n_comp = min(cfg.n_gmm_components, max(2, len(cy) // 25))
    dark_norm = (255.0 - gray) / 255.0

    def _fit_and_score_gmm(use_darkness: bool):
        if use_darkness:
            fc = np.column_stack([blue_purity[cy, cx], rg_purity[cy, cx], 0.35 * dark_norm[cy, cx]])
            fa = np.column_stack([blue_purity[ay, ax], rg_purity[ay, ax], 0.35 * dark_norm[ay, ax]])
        else:
            fc = np.column_stack([blue_purity[cy, cx], rg_purity[cy, cx]])
            fa = np.column_stack([blue_purity[ay, ax], rg_purity[ay, ax]])
        mu = fc.mean(axis=0)
        sd = fc.std(axis=0) + 1e-6
        if len(cy) > 30000:
            rng = np.random.default_rng(42)
            sub_idx = rng.choice(len(cy), size=30000, replace=False)
            fit_x = (fc[sub_idx] - mu) / sd
        else:
            fit_x = (fc - mu) / sd
        gmm_m = GaussianMixture(n_components=n_comp, covariance_type="full", random_state=42, n_init=5)
        gmm_m.fit(fit_x)
        pr = gmm_m.predict((fa - mu) / sd)

        c_info = []
        for c in range(n_comp):
            idx = (pr == c)
            if not np.any(idx):
                continue
            cmask = np.zeros((rh, rw), dtype=np.uint8)
            cmask[ay[idx], ax[idx]] = 255
            geo = score_cursive_vs_stamp(cmask)
            c_info.append({
                "id": c,
                "bp_mean": float(np.mean(np.abs(blue_purity[ay[idx], ax[idx]]))),
                "rg_mean": float(np.mean(rg_purity[ay[idx], ax[idx]])),
                "geo_score": geo["score"],
                "swp": geo["sweeping_ratio"],
                "px": int(np.sum(idx)),
            })
        return pr, c_info

    # Primary: pure anti-aliasing invariant Beer-Lambert (blue_purity, rg_purity)
    preds, cluster_info = _fit_and_score_gmm(use_darkness=False)

    # Self-diagnostic fallback: if a tiny dark signature (< 5% of ink) was absorbed inside a large
    # bright stamp cluster (max sweeping_ratio < 0.12), re-cluster with mild darkness cue
    if cluster_info and max(ci["swp"] for ci in cluster_info) < 0.12:
        preds_d, cluster_info_d = _fit_and_score_gmm(use_darkness=True)
        if cluster_info_d and max(ci["swp"] for ci in cluster_info_d) > max(ci["swp"] for ci in cluster_info) + 0.05:
            preds, cluster_info = preds_d, cluster_info_d

    if not cluster_info:
        empty = np.zeros((rh, rw), dtype=np.uint8)
        return empty, empty, template_mask, roi_bgr.copy(), "MODE A: COLOR (EMPTY)"

    # Rank clusters: combine cursive geometry score + optical purity cue (lower |blue_purity| / higher violet rg_purity)
    bps = [ci["bp_mean"] for ci in cluster_info]
    bp_lo, bp_hi = min(bps), max(bps)
    rgs = [ci["rg_mean"] for ci in cluster_info]
    rg_lo, rg_hi = min(rgs), max(rgs)

    for ci in cluster_info:
        low_bp_bonus = (bp_hi - ci["bp_mean"]) / max(bp_hi - bp_lo, 0.08)
        violet_bonus = (ci["rg_mean"] - rg_lo) / max(rg_hi - rg_lo, 0.08)
        ci["combined_sig_score"] = ci["geo_score"] + 0.55 * low_bp_bonus + 0.45 * violet_bonus

    cluster_info.sort(key=lambda x: x["combined_sig_score"], reverse=True)
    sig_cluster = cluster_info[0]["id"] if cfg.sig_is_lowest_purity else cluster_info[-1]["id"]

    sig_mask = np.zeros((rh, rw), dtype=np.uint8)
    stamp_mask = np.zeros((rh, rw), dtype=np.uint8)
    sig_mask[ay[preds == sig_cluster], ax[preds == sig_cluster]] = 255
    stamp_mask[ay[preds != sig_cluster], ax[preds != sig_cluster]] = 255

    sig_clean, stamp_clean = _refine_sig_and_stamp_masks(sig_mask, stamp_mask, box_lines)

    # Apply explicit stamp_has_text guidance in Mode A Color when user specifies it:
    # If stamp_has_text == "yes", reassign small isolated printed-letter fragments from sig -> stamp
    if cfg.stamp_exists == "yes" and cfg.stamp_has_text == "yes":
        eff_h = max(12, int(round(rh * 0.085)))
        eff_w = max(14, int(round(rw * 0.065)))
        num_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(sig_clean, connectivity=8)
        if num_s > 2:
            near_stamp = cv2.dilate(stamp_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            move_lut = np.zeros(num_s, dtype=np.uint8)
            for si in range(1, num_s):
                sw_i = int(st_s[si, cv2.CC_STAT_WIDTH])
                sh_i = int(st_s[si, cv2.CC_STAT_HEIGHT])
                sa_i = int(st_s[si, cv2.CC_STAT_AREA])
                if sh_i <= eff_h and sw_i <= eff_w and sa_i < eff_h * eff_w * 0.65:
                    sx0, sy0 = int(st_s[si, cv2.CC_STAT_LEFT]), int(st_s[si, cv2.CC_STAT_TOP])
                    sub_ns = near_stamp[sy0:sy0 + sh_i, sx0:sx0 + sw_i]
                    sub_lb = lbl_s[sy0:sy0 + sh_i, sx0:sx0 + sw_i]
                    if np.count_nonzero(sub_ns[sub_lb == si]) > 0:
                        move_lut[si] = 255
            moved = move_lut[lbl_s]
            if np.count_nonzero(moved) > 0:
                sig_clean = cv2.subtract(sig_clean, moved)
                stamp_clean = cv2.bitwise_or(stamp_clean, moved)

    # Color-coded GMM cluster diagnostic
    debug_vis = np.full((rh, rw, 3), 245, dtype=np.uint8)
    palette = [(40, 40, 220), (220, 120, 30), (40, 170, 60), (180, 50, 180)]
    for rank, ci in enumerate(cluster_info):
        c_id = ci["id"]
        color = palette[0] if c_id == sig_cluster else palette[min(rank + 1, len(palette) - 1)]
        debug_vis[ay[preds == c_id], ax[preds == c_id]] = color

    return sig_clean, stamp_clean, template_mask, debug_vis, "MODE A: COLOR"


def separate_mode_b_monochrome(
    roi_bgr: np.ndarray,
    cfg: SeparationConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Mode B: Geometric & Polar Decomposition for Pure Grayscale / B&W Scans.
    Cleanly detects empty/unsigned boxes, removes straight box borders + printed form labels,
    detects circular stamp rings with angular gap preservation, and separates small inner glyphs.
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    rh, rw = gray.shape
    ink = (gray < 185).astype(np.uint8) * 255

    # 1. Strip printed signature box borders & printed outer text labels
    if cfg.remove_black_box:
        box_lines = detect_box_lines(gray, h_len=max(20, rw // 6), v_len=max(18, rh // 5))
        if cfg.has_outer_text != "no":
            form_labels = detect_form_header_labels(gray, box_lines)
        else:
            form_labels = np.zeros((rh, rw), dtype=np.uint8)
        template_mask = cv2.bitwise_or(box_lines, form_labels)
    else:
        box_lines = np.zeros((rh, rw), dtype=np.uint8)
        if cfg.has_outer_text == "yes":
            form_labels = detect_form_header_labels(gray, box_lines)
        else:
            form_labels = np.zeros((rh, rw), dtype=np.uint8)
        template_mask = form_labels.copy()

    ink_no_box = cv2.bitwise_and(ink, cv2.bitwise_not(template_mask))
    rem_px = int(np.count_nonzero(ink_no_box))

    # Explicit user setting: Stamp does NOT exist on monochrome scan -> keep signature cleanly without ring splitting!
    if cfg.stamp_exists == "no":
        if rem_px < 40:
            empty = np.zeros_like(ink)
            return empty, empty, template_mask, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "NO STAMP: MONO (EMPTY)"

        sig_mask = ink_no_box.copy()
        if cfg.has_outer_text != "no":
            # Strip small printed outer text letters & horizontal text lines outside the main cursive signature
            num_m, lbl_m, st_m, _ = cv2.connectedComponentsWithStats(sig_mask, connectivity=8)
            if num_m > 2:
                max_a = int(st_m[1:, cv2.CC_STAT_AREA].max())
                max_ch_h = max(14, int(round(rh * 0.16)))
                max_ch_w = max(14, int(round(rw * 0.12)))
                big_lut = np.zeros(num_m, dtype=np.uint8)
                small_lut = np.zeros(num_m, dtype=np.uint8)
                for i in range(1, num_m):
                    ar = int(st_m[i, cv2.CC_STAT_AREA])
                    cw_i = int(st_m[i, cv2.CC_STAT_WIDTH])
                    ch_i = int(st_m[i, cv2.CC_STAT_HEIGHT])
                    if ar >= max(35, int(max_a * 0.08)) or ch_i > max_ch_h:
                        big_lut[i] = 255
                    elif ch_i <= max_ch_h and cw_i <= max_ch_w and ar >= 5:
                        small_lut[i] = 255
                big_mask = big_lut[lbl_m]
                small_mask = small_lut[lbl_m]
                # Identify horizontal printed text lines formed by small characters
                text_lines = cv2.dilate(small_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, rw // 14), 3)))
                tn, tlbl, tst, _ = cv2.connectedComponentsWithStats(text_lines, connectivity=8)
                outer_txt_lut = np.zeros(tn, dtype=np.uint8)
                for ti in range(1, tn):
                    tw_i = int(tst[ti, cv2.CC_STAT_WIDTH])
                    th_i = int(tst[ti, cv2.CC_STAT_HEIGHT])
                    if th_i <= int(max_ch_h * 1.4) and tw_i >= max(24, int(rw * 0.14)) and (tw_i / float(max(1, th_i))) >= 2.0:
                        outer_txt_lut[ti] = 255
                outer_txt_mask = cv2.bitwise_and(small_mask, outer_txt_lut[tlbl])
                template_mask = cv2.bitwise_or(template_mask, outer_txt_mask)
                sig_mask = cv2.subtract(sig_mask, outer_txt_mask)

        stamp_empty = np.zeros_like(ink)
        debug_vis = np.full((rh, rw, 3), 245, dtype=np.uint8)
        debug_vis[sig_mask > 0] = (40, 40, 220)
        debug_vis[template_mask > 0] = (175, 175, 175)
        lbl_tag = "NO STAMP: MONO PEN (STRIP OUTER TEXT)" if cfg.has_outer_text != "no" else "NO STAMP: MONO PEN ONLY"
        return sig_mask, stamp_empty, template_mask, debug_vis, lbl_tag

    # Unsigned / Blank Box Detection (covers empty PO boxes & blank pages cleanly!)
    if rem_px < 450:
        empty = np.zeros_like(ink)
        debug_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return empty, empty, template_mask, debug_vis, "MODE B: UNSIGNED / EMPTY"

    stamp_mask = np.zeros_like(ink)
    sig_mask = np.zeros_like(ink)
    debug_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 2. Detect circular stamp via HoughCircles + fast 360-pt polar ring refinement
    circles = None
    if cfg.stamp_shape in ("auto", "circular"):
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(20, min(rh, rw) // 3),
            param1=100,
            param2=32,
            minRadius=max(10, int(min(rh, rw) * 0.22)),
            maxRadius=max(15, int(min(rh, rw) * 0.48)),
        )

    if circles is not None:
        cx0, cy0, r0 = [int(round(v)) for v in circles[0][0]]
        y_grid, x_grid = np.ogrid[:rh, :rw]
        ink_bool = (ink > 0)

        angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        def ring_hit_rate(tx: int, ty: int, tr: int) -> float:
            sx = np.rint(tx + tr * cos_a).astype(np.int32)
            sy = np.rint(ty + tr * sin_a).astype(np.int32)
            valid = (sx >= 0) & (sx < rw) & (sy >= 0) & (sy < rh)
            if not np.any(valid):
                return 0.0
            return float(np.mean(ink_bool[sy[valid], sx[valid]]))

        best = (-1.0, cx0, cy0, r0)
        for tx in range(max(0, cx0 - 6), min(rw, cx0 + 7)):
            for ty in range(max(0, cy0 - 6), min(rh, cy0 + 7)):
                for tr in range(max(12, r0 - 4), r0 + 5):
                    score = ring_hit_rate(tx, ty, tr)
                    if score > best[0]:
                        best = (score, tx, ty, tr)

        best_ring_score, cx, cy, r_out = best

        # Only accept detected circle if the perimeter actually holds real circular ring ink
        if best_ring_score >= 0.22:
            rr = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)

            r_in = int(round(r_out * 0.77))
            best_in = -1.0
            for tr in range(max(5, int(r_out * 0.65)), max(6, int(r_out * 0.86))):
                sc = ring_hit_rate(cx, cy, tr)
                if sc > best_in:
                    best_in, r_in = sc, tr

            dpi_scale = max(1.0, r_out / 75.0)
            ring_pad = max(2, int(round(2.0 * dpi_scale)))
            sector_tol = max(2.5, 2.5 * dpi_scale)
            base_glyph_h = cfg.max_glyph_height
            if cfg.stamp_has_text == "yes":
                base_glyph_h = max(base_glyph_h, 14)
            elif cfg.stamp_has_text == "no":
                base_glyph_h = min(base_glyph_h, 5)
            eff_glyph_h = int(round(base_glyph_h * dpi_scale))
            eff_glyph_w = int(round((base_glyph_h + 4) * dpi_scale))
            eff_glyph_area = int(round(65.0 * (dpi_scale ** 2)))

            theta = np.degrees(np.arctan2(y_grid - cy, x_grid - cx))
            ring_band = (rr >= r_in - ring_pad) & (rr <= r_out + ring_pad)

            gap_mask = np.zeros_like(ink, dtype=bool)
            for ang in range(-180, 180, 10):
                sector = (theta >= ang) & (theta < ang + 10) & (np.abs(rr - r_out) <= sector_tol)
                if np.any(sector) and float(np.mean(ink[sector] > 0)) < 0.15:
                    gap_mask |= (theta >= ang - 4) & (theta < ang + 14) & ring_band

            ring_stamp = ring_band & (~gap_mask) & (ink_no_box > 0)
            stamp_mask[ring_stamp] = 255

            rem_ink = cv2.bitwise_and(ink_no_box, cv2.bitwise_not(stamp_mask))

            # Exclude printed form header text sitting outside the upper-left of the stamp when outer text exists
            if cfg.has_outer_text != "no":
                far_left_header = (x_grid < cx - r_out - ring_pad) & (y_grid < cy - 5)
                rem_ink[far_left_header] = 0

            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(rem_ink, connectivity=8)
            for i in range(1, num_l):
                area = int(stats[i, cv2.CC_STAT_AREA])
                w_cc = int(stats[i, cv2.CC_STAT_WIDTH])
                h_cc = int(stats[i, cv2.CC_STAT_HEIGHT])
                y_cc = int(stats[i, cv2.CC_STAT_TOP])
                comp = (labels == i)

                is_small_glyph = (
                    cfg.stamp_has_text != "no"
                    and h_cc <= eff_glyph_h and w_cc <= eff_glyph_w and area < eff_glyph_area
                )
                is_lower_text = (
                    cfg.stamp_has_text != "no"
                    and (y_cc > cy + int(r_in * 0.20)) and (h_cc <= eff_glyph_h + int(round(2 * dpi_scale)))
                )
                is_top_crest = (y_cc + h_cc < cy - int(r_in * 0.18)) and (w_cc < r_in * 0.95)
                if is_small_glyph or is_lower_text or is_top_crest:
                    stamp_mask[comp] = 255
                elif area >= int(round(18 * dpi_scale)):
                    sig_mask[comp] = 255

            cv2.circle(debug_vis, (cx, cy), r_out, (220, 110, 20), 2)
            cv2.circle(debug_vis, (cx, cy), r_in, (40, 180, 60), 2)
            cv2.circle(debug_vis, (cx, cy), 3, (40, 40, 220), -1)
            return sig_mask, stamp_mask, template_mask, debug_vis, "MODE B: MONOCHROME CIRCULAR"

    # Non-circular monochrome fallback
    sig_mask, stamp_mask, debug_vis = _separate_achromatic_cursive_vs_text(ink_no_box, gray, cfg)
    return sig_mask, stamp_mask, template_mask, debug_vis, "MODE B: MONOCHROME"


def separate_layers(
    roi_bgr: np.ndarray,
    cfg: SeparationConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, float]:
    """
    Unified Entrypoint:
      1. Runs Step 0 Color vs. Monochrome routing (`color_ratio`).
      2. Dispatches to Mode A (Multi-Hue / Color-over-Black / Optical Purity 3-GMM)
         or Mode B (Unsigned check / Monochrome Polar Rings & Cursive-vs-Text).
    Returns: (sig_mask, stamp_mask, template_mask, debug_vis, mode_label, color_ratio)
    """
    selected_mode, _, color_ratio = route_separation_mode(roi_bgr, cfg)
    if selected_mode == "color":
        sig_mask, stamp_mask, template_mask, debug_vis, mode_label = separate_mode_a_color(roi_bgr, cfg)
    else:
        sig_mask, stamp_mask, template_mask, debug_vis, mode_label = separate_mode_b_monochrome(roi_bgr, cfg)
    return sig_mask, stamp_mask, template_mask, debug_vis, mode_label, color_ratio


def render_clean_layer(
    roi_bgr: np.ndarray,
    target_mask: np.ndarray,
    occluder_mask: Optional[np.ndarray] = None,
    inpaint_occlusions: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Renders anti-aliased white-background BGR and transparent BGRA PNG outputs."""
    soft_alpha = cv2.GaussianBlur(target_mask, (3, 3), 0.6).astype(np.float32) / 255.0
    white_bg = np.full_like(roi_bgr, 255, dtype=np.float32)

    alpha_3c = soft_alpha[:, :, None]
    clean_bgr = (roi_bgr.astype(np.float32) * alpha_3c + white_bg * (1.0 - alpha_3c)).astype(np.uint8)

    if inpaint_occlusions and occluder_mask is not None:
        dilated_target = cv2.dilate(target_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        crossing_zone = cv2.bitwise_and(occluder_mask, dilated_target)
        if np.count_nonzero(crossing_zone) > 0:
            clean_bgr = cv2.inpaint(clean_bgr, crossing_zone, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
            soft_alpha = np.maximum(
                soft_alpha,
                cv2.GaussianBlur(crossing_zone, (3, 3), 0.6).astype(np.float32) / 255.0,
            )

    bgra = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = np.clip(soft_alpha * 255, 0, 255).astype(np.uint8)
    return clean_bgr, bgra


def build_dashboard(
    roi_bgr: np.ndarray,
    sig_mask: np.ndarray,
    stamp_mask: np.ndarray,
    sig_bgr: np.ndarray,
    stamp_bgr: np.ndarray,
    debug_vis: np.ndarray,
    mode_label: str = "MODE A: COLOR",
) -> np.ndarray:
    """Generates a 2x2 visual diagnostic dashboard."""
    annotated = roi_bgr.copy()
    for mask, color, label in [
        (sig_mask, (40, 40, 210), "Signature"),
        (stamp_mask, (210, 90, 20), "Stamp"),
    ]:
        ys, xs = np.where(mask > 0)
        if xs.size > 0:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated, label, (x1, max(16, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA,
            )

    def add_header(img: np.ndarray, title: str, border_bgr: Tuple[int, int, int]) -> np.ndarray:
        h, w = img.shape[:2]
        header_h = 32
        canvas = np.full((h + header_h, w, 3), 245, dtype=np.uint8)
        canvas[header_h:, :] = img
        cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, 0), (w - 1, h + header_h - 1), border_bgr, 2)
        return canvas

    p1 = add_header(annotated, f"1. ORIGINAL ROI ({mode_label})", (80, 80, 80))
    p2 = add_header(debug_vis, "2. MODE DIAGNOSTICS (CLUSTERS / RINGS)", (80, 80, 80))
    p3 = add_header(sig_bgr, "3. EXTRACTED SIGNATURE", (40, 40, 210))
    p4 = add_header(stamp_bgr, "4. EXTRACTED STAMP", (210, 90, 20))

    return cv2.vconcat([cv2.hconcat([p1, p2]), cv2.hconcat([p3, p4])])


def main():
    parser = argparse.ArgumentParser(
        description="Universal Dual-Mode Signature & Stamp Separator (Color Optical Purity + Hybrid + Monochrome Polar)."
    )
    parser.add_argument("--input", "-i", required=True, help="Path to scanned document image or PDF.")
    parser.add_argument("--output", "-o", "--outdir", dest="output", default="output_separated", help="Output directory.")
    parser.add_argument("--page", type=int, default=None, help="1-based PDF page number (omit for automatic signature-page selection).")
    parser.add_argument("--dpi", type=int, default=250, help="PDF rasterization DPI (default: 250).")
    parser.add_argument("--config-json", type=str, default=None, help="Optional JSON config from your local LLM.")
    parser.add_argument("--mode", choices=["auto", "color", "monochrome"], default=None, help="Force routing mode.")
    parser.add_argument(
        "--roi", nargs=4, type=float, default=None, metavar=("X1", "Y1", "X2", "Y2"),
        help="Optional normalized ROI coordinates in [0, 1].",
    )
    args = parser.parse_args()

    from src.pdf_loader import load_document_image
    img, pdf_info = load_document_image(args.input, page_num=args.page, dpi=args.dpi)
    if img is None:
        raise FileNotFoundError(f"Could not read document: {args.input}")

    cfg = SeparationConfig()
    if args.config_json:
        with open(args.config_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = SeparationConfig.from_dict(data)

    if args.mode is not None:
        cfg.mode = args.mode
    if args.roi is not None:
        cfg.roi_norm = tuple(args.roi)

    h, w = img.shape[:2]
    if cfg.roi_norm is not None:
        x1, y1 = int(cfg.roi_norm[0] * w), int(cfg.roi_norm[1] * h)
        x2, y2 = int(cfg.roi_norm[2] * w), int(cfg.roi_norm[3] * h)
    else:
        x1, y1, x2, y2 = auto_detect_roi(img)

    roi_bgr = img[y1:y2, x1:x2]
    sig_mask, stamp_mask, template_mask, debug_vis, mode_label, color_ratio = separate_layers(roi_bgr, cfg)

    sig_bgr, sig_bgra = render_clean_layer(
        roi_bgr, sig_mask, occluder_mask=template_mask, inpaint_occlusions=False
    )
    stamp_bgr, stamp_bgra = render_clean_layer(
        roi_bgr, stamp_mask, occluder_mask=sig_mask, inpaint_occlusions=cfg.inpaint_intersections
    )
    dashboard = build_dashboard(roi_bgr, sig_mask, stamp_mask, sig_bgr, stamp_bgr, debug_vis, mode_label)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_dir / "signature_transparent.png"), sig_bgra)
    cv2.imwrite(str(out_dir / "stamp_transparent.png"), stamp_bgra)
    cv2.imwrite(str(out_dir / "signature_white_bg.png"), sig_bgr)
    cv2.imwrite(str(out_dir / "stamp_white_bg.png"), stamp_bgr)
    cv2.imwrite(str(out_dir / "comparison_dashboard.png"), dashboard)

    page_tag = f" [PDF Page {pdf_info['selected_page']}/{pdf_info['page_count']}]" if pdf_info.get("is_pdf") else ""
    print(f"[{Path(args.input).name}{page_tag}] Mode: {mode_label} (color_ratio={color_ratio:.2%})")
    print(f"ROI: ({x1}, {y1}) -> ({x2}, {y2}) | sig_px={np.count_nonzero(sig_mask)}, stamp_px={np.count_nonzero(stamp_mask)}")
    print(f"Saved results to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
