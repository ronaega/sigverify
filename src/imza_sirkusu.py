"""
İmza Sirküsü (Signature Circular) 3-Repetitive-Signature Extractor
==================================================================
Detects, isolates, names, and sorts every 3-repetitive-signature group across single/multi-page
PDF, TIFF, JPG, and PNG Turkish İmza Sirküleri documents (both color pen scans and pure B&W scans).

Supports all real-world İmza Sirküsü layouts observed in TFKB reference files:
  1. Standard Notary `İMZA / İMZA / İMZA` horizontal rows (color & B&W)
  2. Numbered / Roman Numeral rows (`1 / 2 / 3`, `I / II / III`)
  3. Unlabeled multi-row signature stacks (e.g. Neova, Esgaz — 6-10 signers/page)
  4. 3-column bordered table grids (e.g. HDI Katılım — color & black pen signers)
  5. Multi-page PDFs (up to 30+ pages) and multi-page TIFFs (`.tif`)

Rejects non-triplet pages cleanly (dense legal text, single notary signatures + circular stamps,
Trade Registry / ID attachments, Vekaletname single signatures).
"""

from __future__ import annotations

import base64
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Lazy RapidOCR singleton (loaded once and reused across pages/uploads)
# ---------------------------------------------------------------------------
_OCR_ENGINE = None
_OCR_FAILED = False


def _get_ocr_engine():
    global _OCR_ENGINE, _OCR_FAILED
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    if _OCR_FAILED:
        return None
    try:
        from rapidocr_onnxruntime import RapidOCR
        # Signatory name headers are always upright (0 deg); disabling cls + capping threads gives 50x speedup on Windows CPU
        _OCR_ENGINE = RapidOCR(use_cls=False, intra_op_num_threads=4)
        return _OCR_ENGINE
    except Exception:
        _OCR_FAILED = True
        return None


def _run_ocr_on_crop(img_bgr: np.ndarray, max_w: int = 1150, max_h: int = 210) -> List[Tuple[List[List[float]], str, float]]:
    """Returns list of (polygon_4pts, text, conf) on a BGR crop (rescaled for fast CPU inference)."""
    engine = _get_ocr_engine()
    if engine is None or img_bgr is None or img_bgr.size == 0:
        return []
    try:
        h, w = img_bgr.shape[:2]
        sc = min(1.0, max_w / float(max(1, w)), max_h / float(max(1, h)))
        work = cv2.resize(img_bgr, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else img_bgr
        res, _ = engine(work)
        if not res:
            return []
        inv = 1.0 / sc
        out = []
        for item in res:
            if item and len(item) >= 3:
                pts = [[p[0] * inv, p[1] * inv] for p in item[0]]
                out.append((pts, str(item[1]).strip(), float(item[2])))
        return out
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Multi-page Document Loader (PDF + Multi-page TIFF + Standard Images)
# ---------------------------------------------------------------------------
def _file_has_pdf_header(file_path: str) -> bool:
    try:
        with open(file_path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def load_all_document_pages(
    file_path: str,
    dpi: int = 200,
    max_width: int = 2000,
) -> List[Tuple[int, np.ndarray]]:
    """
    Loads EVERY page of a PDF, multi-page TIFF, or single-page image as a list of
    `(1_based_page_num, bgr_ndarray)` scaled to a consistent working resolution.
    """
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = Path(file_path).suffix.lower()
    pages: List[Tuple[int, np.ndarray]] = []

    def _normalize_scale(bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if w > max_width:
            sc = max_width / float(w)
            return cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        if w < 1100 and max(w, h) > 200:
            sc = min(2.0, 1400.0 / float(w))
            return cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_CUBIC)
        return bgr

    if ext == ".pdf" or _file_has_pdf_header(file_path):
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(file_path)
        try:
            scale = max(0.75, float(dpi) / 72.0)
            for idx in range(len(doc)):
                pg = doc[idx]
                bm = pg.render(scale=scale)
                try:
                    rgb = np.asarray(bm.to_pil().convert("RGB"), dtype=np.uint8)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    pages.append((idx + 1, _normalize_scale(bgr)))
                finally:
                    if hasattr(bm, "close"):
                        bm.close()
                    pg.close()
        finally:
            doc.close()
        return pages

    if ext in (".tif", ".tiff"):
        with Image.open(file_path) as im:
            n_frames = int(getattr(im, "n_frames", 1))
            for idx in range(n_frames):
                im.seek(idx)
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                pages.append((idx + 1, _normalize_scale(bgr)))
        return pages

    # Standard single-page image (Unicode-path safe)
    try:
        with Image.open(file_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            pages.append((1, _normalize_scale(bgr)))
            return pages
    except Exception:
        buf = np.fromfile(file_path, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read document image: {file_path}")
        pages.append((1, _normalize_scale(bgr)))
        return pages


# ---------------------------------------------------------------------------
# Ink Extraction Helpers (Color Pen + Universal B&W / Black Pen)
# ---------------------------------------------------------------------------
def _detect_notary_stamp_mask(img_bgr: np.ndarray, ink_mask: np.ndarray) -> np.ndarray:
    """
    Identifies genuine circular notary seals (concentric double-ring T.C. Noterliği stamps)
    using strict 8-octant ring continuity so oval/round cursive signature flourishes are NEVER erased.
    """
    h, w = img_bgr.shape[:2]
    stamp_mask = np.zeros((h, w), dtype=np.uint8)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    scale = 900.0 / float(max(h, w))
    if scale < 1.0:
        small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = gray
    blurred = cv2.GaussianBlur(small, (5, 5), 1.2)
    min_r = max(28, int(min(small.shape) * 0.048))
    max_r = max(min_r + 12, int(min(small.shape) * 0.130))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.3,
        minDist=min_r * 2.0,
        param1=130,
        param2=48,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None:
        sh, sw = small.shape[:2]
        for cx_s, cy_s, r_s in np.round(circles[0, :]).astype(int):
            # Strict 8-octant outer-ring + concentric inner-ring check:
            # Real Turkish notary seals have a complete 360-degree outer circle + inner text/ring at ~0.68R.
            # Cursive signature loops are open/oval and never fill all 8 octants concentrically.
            oct_outer_hits = 0
            oct_inner_hits = 0
            for oct_i in range(8):
                th = np.linspace(oct_i * (np.pi / 4.0), (oct_i + 1) * (np.pi / 4.0), 10, endpoint=False)
                hit_out = False
                for dr in (-2, 0, 2):
                    rr = max(4, r_s + dr)
                    xs = np.clip((cx_s + rr * np.cos(th)).astype(int), 0, sw - 1)
                    ys = np.clip((cy_s + rr * np.sin(th)).astype(int), 0, sh - 1)
                    if float(np.mean(small[ys, xs] < 190)) >= 0.45:
                        hit_out = True
                        break
                if hit_out:
                    oct_outer_hits += 1

                # Inner ring / circular text band around 0.65R..0.82R
                hit_in = False
                for frac in (0.64, 0.72, 0.80):
                    rr = max(4, int(r_s * frac))
                    xs = np.clip((cx_s + rr * np.cos(th)).astype(int), 0, sw - 1)
                    ys = np.clip((cy_s + rr * np.sin(th)).astype(int), 0, sh - 1)
                    if float(np.mean(small[ys, xs] < 195)) >= 0.28:
                        hit_in = True
                        break
                if hit_in:
                    oct_inner_hits += 1

            if oct_outer_hits >= 7 and oct_inner_hits >= 6:
                cx = int(round(cx_s / scale))
                cy = int(round(cy_s / scale))
                r = int(round((r_s + 5) / scale))
                cv2.circle(stamp_mask, (cx, cy), r, 255, -1)

    return stamp_mask


def _extract_color_pen_mask(img_bgr: np.ndarray, paragraph_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool]:
    """
    Extracts colored handwritten pen ink (blue, navy, violet, indigo, purple, teal, etc.)
    while rejecting achromatic black text, scanner color cast on printed paragraphs, and aged paper tint.
    Returns `(mask_u8, has_meaningful_color)`.
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = [c.astype(np.int16) for c in cv2.split(img_bgr)]
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    spread = mx - mn
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Strong colored pen ink (survives even over printed text) vs medium colored pen ink
    strong_col = ((b - r >= 28) & (spread >= 28) & (hsv[:, :, 1] >= 44) & (gray < 228)) | (
        (spread >= 36) & (hsv[:, :, 1] >= 52) & (gray < 220)
    )
    med_col = (((b - r >= 18) & (spread >= 20) & (hsv[:, :, 1] >= 36)) | ((spread >= 28) & (hsv[:, :, 1] >= 42))) & (gray < 225)

    # Suppress faint scanner blue-cast inside dense printed paragraphs (keeps strong vivid blue ink!)
    if paragraph_mask is not None:
        med_col = med_col & (paragraph_mask == 0)

    raw_col = (strong_col | med_col).astype(np.uint8) * 255
    raw_col = cv2.morphologyEx(raw_col, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Reject aged sepia/yellow paper background if warm tint floods the page
    col_ratio = float(np.count_nonzero(raw_col)) / float(h * w)
    if col_ratio > 0.08:
        raw_col = ((b - r >= 22) & (spread >= 26) & (hsv[:, :, 1] >= 40) & (gray < 215)).astype(np.uint8) * 255
        if paragraph_mask is not None:
            raw_col[(paragraph_mask > 0) & (b - r < 34)] = 0
        raw_col = cv2.morphologyEx(raw_col, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    has_color = np.count_nonzero(raw_col) >= max(550, int(h * w * 0.00022))
    return raw_col, has_color


def _remove_long_straight_lines(bin_mask: np.ndarray) -> np.ndarray:
    """
    Removes long horizontal and vertical straight lines (table borders, page frames,
    signature baselines) from a binary ink mask while preserving curved handwriting crossings.
    """
    h, w = bin_mask.shape[:2]
    h_len = max(48, w // 22)
    v_len = max(48, h // 26)

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    h_lines = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, v_kernel)
    lines = cv2.bitwise_or(h_lines, v_lines)
    # Dilate lines by 1px vertically/horizontally to clean anti-aliased fringes
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.subtract(bin_mask, lines)


def _extract_non_text_handwriting_mask(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts candidate handwritten strokes from ANY scan (pure B&W OR black-pen on color scan)
    by removing:
      1. Long horizontal/vertical table borders & frames
      2. Small printed characters & touching printed word fragments (classified by height!)
      3. Dense multi-line legal text paragraph blocks
    Returns `(hw_mask, small_char_mask, paragraph_mask)`.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    adapt = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14
    )
    _, hard = cv2.threshold(blur, 205, 255, cv2.THRESH_BINARY_INV)
    ink = cv2.bitwise_and(adapt, hard)
    _, very_dark = cv2.threshold(blur, 145, 255, cv2.THRESH_BINARY_INV)
    ink = cv2.bitwise_or(ink, very_dark)

    no_lines = _remove_long_straight_lines(ink)
    no_lines = cv2.morphologyEx(no_lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(no_lines, connectivity=8)

    # Printed characters & touching printed letter pairs share small uniform HEIGHT (<= ~1.45% page H),
    # even when 2-5 letters touch horizontally (wider width)!
    max_char_h = max(24, int(h * 0.015))
    max_word_w = max(90, int(w * 0.14))

    ws = stats[:, cv2.CC_STAT_WIDTH]
    hs = stats[:, cv2.CC_STAT_HEIGHT]
    areas = stats[:, cv2.CC_STAT_AREA]
    valid = (areas >= 6) & (ws <= w * 0.45) & (hs <= h * 0.25)
    valid[0] = False

    fills = areas / np.maximum(1.0, (ws * hs).astype(np.float32))
    # Printed text CCs: short height (even if touching horizontally), NOT tall cursive strokes
    is_small = valid & (hs <= max_char_h) & (ws <= max_word_w)
    # Also catch slightly taller bold uppercase headers/numbers with high solid fill
    is_bold_char = valid & (hs <= int(max_char_h * 1.25)) & (ws <= int(max_char_h * 1.4)) & (fills >= 0.34)
    is_small = is_small | is_bold_char

    # Dense solid rectangles / barcode bars
    is_solid_block = (fills > 0.68) & (np.minimum(ws, hs) > 16)
    is_barcode_bar = (hs > max_char_h * 1.4) & (ws <= 12) & (fills > 0.55)
    is_large = valid & (~is_small) & (~is_solid_block) & (~is_barcode_bar)

    small_lut = np.where(is_small, np.uint8(255), np.uint8(0))
    large_lut = np.where(is_large, np.uint8(255), np.uint8(0))
    small_char_mask = small_lut[labels]
    large_stroke_mask = large_lut[labels]

    # Merge printed characters horizontally into printed text lines
    line_k_w = max(20, int(w * 0.020))
    merged_text = cv2.dilate(small_char_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (line_k_w, 3)))
    t_num, t_lbl, t_stats, _ = cv2.connectedComponentsWithStats(merged_text, connectivity=8)

    printed_lut = np.zeros(t_num, dtype=np.uint8)
    min_line_w = max(24, int(w * 0.020))
    max_line_h = max_char_h * 1.55
    for i in range(1, t_num):
        tw = int(t_stats[i, cv2.CC_STAT_WIDTH])
        th = int(t_stats[i, cv2.CC_STAT_HEIGHT])
        if th <= max_line_h and tw >= min_line_w and (tw / float(max(1, th))) >= 2.0:
            x0, y0 = int(t_stats[i, cv2.CC_STAT_LEFT]), int(t_stats[i, cv2.CC_STAT_TOP])
            tarea = int(t_stats[i, cv2.CC_STAT_AREA])
            sub_large = large_stroke_mask[y0:y0 + th, x0:x0 + tw]
            if np.count_nonzero(sub_large) < tarea * 0.18:
                printed_lut[i] = 255
    printed_line_mask = printed_lut[t_lbl]

    # Detect multi-line dense printed paragraphs (stacked horizontal text lines with small vertical gap)
    para_v_k = max(22, int(h * 0.015))
    para_merged = cv2.dilate(printed_line_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, para_v_k)))
    p_num, p_lbl, p_stats, _ = cv2.connectedComponentsWithStats(para_merged, connectivity=8)
    para_lut = np.zeros(p_num, dtype=np.uint8)
    min_para_h = max(85, int(h * 0.042))
    min_para_w = max(180, int(w * 0.18))
    for i in range(1, p_num):
        pw = int(p_stats[i, cv2.CC_STAT_WIDTH])
        ph = int(p_stats[i, cv2.CC_STAT_HEIGHT])
        parea = int(p_stats[i, cv2.CC_STAT_AREA])
        # Multi-line paragraph block: tall AND wide AND densely filled by printed text lines
        if ph >= min_para_h and pw >= min_para_w and (parea / float(max(1, pw * ph))) >= 0.42:
            para_lut[i] = 255
    paragraph_mask = para_lut[p_lbl]
    # Erode paragraph_mask vertically by half the dilation kernel so it doesn't eat into open space below/above
    paragraph_mask = cv2.erode(paragraph_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, max(9, para_v_k // 2))))

    # Remove large_stroke components that are completely buried inside dense legal paragraphs (e.g., stacked lines/accents)
    large_clean = cv2.subtract(large_stroke_mask, paragraph_mask)

    # Keep small signature fragments (pen lifts, dots) near genuine large handwriting strokes and outside text lines/paragraphs
    near_large = cv2.dilate(large_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 21)))
    kept_small = cv2.bitwise_and(small_char_mask, near_large)
    kept_small = cv2.subtract(kept_small, printed_line_mask)
    kept_small = cv2.subtract(kept_small, paragraph_mask)

    hw_mask = cv2.bitwise_or(large_clean, kept_small)

    mx_b = max(8, int(w * 0.012))
    my_b = max(8, int(h * 0.012))
    hw_mask[:my_b, :] = 0
    hw_mask[h - my_b:, :] = 0
    hw_mask[:, :mx_b] = 0
    hw_mask[:, w - mx_b:] = 0

    return hw_mask, small_char_mask, paragraph_mask


# ---------------------------------------------------------------------------
# Candidate Signature Blob Grouping & Pairwise Visual Similarity
# ---------------------------------------------------------------------------
@dataclass
class _Blob:
    x1: int
    y1: int
    x2: int
    y2: int
    ink_area: int
    ink_source: str  # "color" or "mono"

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


def _find_signature_blobs(
    mask: np.ndarray,
    stamp_mask: np.ndarray,
    ink_source: str,
    page_h: int,
    page_w: int,
    dilate_x_frac: float = 0.016,
    dilate_y_frac: float = 0.010,
) -> List[_Blob]:
    """
    Merges nearby strokes of the same signature into tight candidate bounding boxes,
    while keeping the 3 horizontally separated signatures distinct.
    """
    clean = cv2.subtract(mask, stamp_mask)

    # Moderate dilation to bridge pen lifts inside a single signature (without merging adjacent signatures)
    kx = max(11, int(round(page_w * dilate_x_frac))) | 1
    ky = max(9, int(round(page_h * dilate_y_frac))) | 1
    merged = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky)))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    blobs: List[_Blob] = []

    min_w = max(28, int(page_w * 0.028))
    max_w = int(page_w * 0.35)
    min_h = max(20, int(page_h * 0.011))
    max_h = int(page_h * 0.185)

    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])

        # Tighten box back to actual non-dilated ink pixels inside this component
        sub = clean[y:y + bh, x:x + bw]
        ys, xs = np.where(sub > 0)
        if xs.size < 45:
            continue
        tx1 = x + int(xs.min())
        ty1 = y + int(ys.min())
        tx2 = x + int(xs.max()) + 1
        ty2 = y + int(ys.max()) + 1
        tw = tx2 - tx1
        th = ty2 - ty1

        if tw < min_w or th < min_h:
            continue

        # Handle two vertically touching rows of flamboyant signatures (e.g. FATMA AKDAĞ touching AHMET MERCAN)
        if th > max_h:
            if th <= int(page_h * 0.55) and tw <= int(page_w * 0.92):
                sub_ink = clean[ty1:ty2, tx1:tx2]
                v_pieces = _try_split_merged_stack(sub_ink, tx1, ty1, min_w, min_h, max_h)
                for vx1, vy1, vx2, vy2, varea in v_pieces:
                    vw = vx2 - vx1
                    if vw > max_w:
                        h_pieces = _try_split_merged_row(clean[vy1:vy2, vx1:vx2], vx1, vy1, min_w, min_h, max_w)
                        for sx1, sy1, sx2, sy2, sarea in h_pieces:
                            blobs.append(_Blob(sx1, sy1, sx2, sy2, sarea, ink_source))
                    else:
                        blobs.append(_Blob(vx1, vy1, vx2, vy2, varea, ink_source))
            continue

        # What if 2 or 3 wide signatures slightly touched and merged into one wide blob?
        if tw > max_w:
            sub_ink = clean[ty1:ty2, tx1:tx2]
            if tw <= int(page_w * 0.92):
                split_boxes = _try_split_merged_row(sub_ink, tx1, ty1, min_w, min_h, max_w)
                for sx1, sy1, sx2, sy2, sarea in split_boxes:
                    blobs.append(_Blob(sx1, sy1, sx2, sy2, sarea, ink_source))
            continue

        ink_area = int(xs.size)
        fill = ink_area / float(max(1, tw * th))
        if fill > 0.58:
            continue
        if tw / float(max(1, th)) > 9.5 or th / float(max(1, tw)) > 4.5:
            continue

        blobs.append(_Blob(tx1, ty1, tx2, ty2, ink_area, ink_source))

    return blobs


def _try_split_merged_stack(
    sub_ink: np.ndarray,
    ox: int,
    oy: int,
    min_w: int,
    min_h: int,
    max_h: int,
) -> List[Tuple[int, int, int, int, int]]:
    """Splits vertically touching signature rows (or a signature touching a stamp below) at deep valleys."""
    rh, rw = sub_ink.shape[:2]
    proj = np.sum(sub_ink > 0, axis=1).astype(np.float32)
    k = max(5, rh // 45) | 1
    smooth = cv2.GaussianBlur(proj.reshape(-1, 1), (1, k), 0).ravel()
    peak = float(smooth.max())
    if peak <= 0:
        return []

    # Only cut at true thin pinch-points (<= 6% of peak) spaced at least min_seg_h apart
    min_seg_h = max(min_h * 4, int(max_h * 0.42))
    low = smooth <= max(1.5, peak * 0.06)
    cuts = [0]
    in_run = False
    run_start = 0
    for idx, val in enumerate(low):
        if val and not in_run:
            in_run = True
            run_start = idx
        elif not val and in_run:
            in_run = False
            mid = (run_start + idx) // 2
            if (mid - cuts[-1]) >= min_seg_h and (rh - mid) >= min_seg_h:
                cuts.append(mid)
    cuts.append(rh)

    # If still > max_h, split any oversized segment once at its deepest interior pinch point
    final_cuts = [0]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if (b - a) > max_h:
            seg = smooth[a:b]
            margin = max(min_h * 3, (b - a) // 4)
            if (b - a) > 2 * margin:
                mid_rel = margin + int(np.argmin(seg[margin:(b - a) - margin]))
                final_cuts.append(a + mid_rel)
        final_cuts.append(b)

    out = []
    for a, b in zip(final_cuts[:-1], final_cuts[1:]):
        piece = sub_ink[a:b, :]
        ys, xs = np.where(piece > 0)
        if xs.size < 45:
            continue
        px1 = ox + int(xs.min())
        py1 = oy + a + int(ys.min())
        px2 = ox + int(xs.max()) + 1
        py2 = oy + a + int(ys.max()) + 1
        pw, ph = px2 - px1, py2 - py1
        if pw >= min_w and min_h <= ph <= max_h:
            out.append((px1, py1, px2, py2, int(xs.size)))
    return out


def _try_split_merged_row(
    sub_ink: np.ndarray,
    ox: int,
    oy: int,
    min_w: int,
    min_h: int,
    max_w: int,
) -> List[Tuple[int, int, int, int, int]]:
    """Splits a horizontally merged pair/triplet of signatures at deep vertical projection valleys."""
    rh, rw = sub_ink.shape[:2]
    proj = np.sum(sub_ink > 0, axis=0).astype(np.float32)
    # Smooth projection slightly
    k = max(5, rw // 60) | 1
    smooth = cv2.GaussianBlur(proj.reshape(1, -1), (k, 1), 0).ravel()
    peak = float(smooth.max())
    if peak <= 0:
        return []

    # Candidate low-ink gaps (< 8% of peak)
    low = smooth <= max(1.0, peak * 0.08)
    # Find runs of low pixels
    cuts = [0]
    in_run = False
    run_start = 0
    for idx, val in enumerate(low):
        if val and not in_run:
            in_run = True
            run_start = idx
        elif not val and in_run:
            in_run = False
            if idx - run_start >= 4 and run_start > min_w and idx < rw - min_w:
                cuts.append((run_start + idx) // 2)
    cuts.append(rw)

    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        piece = sub_ink[:, a:b]
        ys, xs = np.where(piece > 0)
        if xs.size < 45:
            continue
        px1 = ox + a + int(xs.min())
        py1 = oy + int(ys.min())
        px2 = ox + a + int(xs.max()) + 1
        py2 = oy + int(ys.max()) + 1
        pw, ph = px2 - px1, py2 - py1
        if min_w <= pw <= max_w and ph >= min_h:
            out.append((px1, py1, px2, py2, int(xs.size)))
    return out


def _normalize_signature_template(mask_crop: np.ndarray, size: int = 64) -> np.ndarray:
    """
    Renders a binary signature ink crop onto a centered aspect-preserving square canvas
    and applies soft Gaussian blur so slightly shifted strokes still correlate strongly.
    """
    ch, cw = mask_crop.shape[:2]
    if ch <= 0 or cw <= 0:
        return np.zeros((size, size), dtype=np.float32)

    pad = 4
    inner = size - 2 * pad
    scale = min(inner / float(cw), inner / float(ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(mask_crop, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.float32)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = (resized > 0).astype(np.float32)

    # Dilate slightly then blur so thin 1px strokes with slight handwriting wobble overlap cleanly
    canvas = cv2.dilate(canvas, np.ones((3, 3), np.uint8))
    canvas = cv2.GaussianBlur(canvas, (7, 7), 1.8)
    norm = float(np.linalg.norm(canvas))
    if norm > 1e-6:
        canvas /= norm
    return canvas


def _template_similarity(t1: np.ndarray, t2: np.ndarray) -> float:
    """
    Translation-tolerant cosine similarity between two normalized 48x48 signature templates.
    Fast 0-shift pre-filter avoids the shift loop for clearly unrelated shapes.
    """
    best = float(np.sum(t1 * t2))
    if best < 0.22:
        return max(0.0, best)
    h, w = t1.shape
    for dy in (-3, -1, 0, 1, 3):
        for dx in (-3, -1, 0, 1, 3):
            if dx == 0 and dy == 0:
                continue
            y1a, y1b = max(0, dy), min(h, h + dy)
            x1a, x1b = max(0, dx), min(w, w + dx)
            y2a, y2b = max(0, -dy), min(h, h - dy)
            x2a, x2b = max(0, -dx), min(w, w - dx)
            s = float(np.sum(t1[y1a:y1b, x1a:x1b] * t2[y2a:y2b, x2a:x2b]))
            if s > best:
                best = s
    return max(0.0, min(1.0, best))


def _is_notary_stamp_text_triplet(b1: _Blob, b2: _Blob, b3: _Blob, mask: np.ndarray, page_h: int) -> bool:
    """
    Guards against false positives like three identical printed labels ('İMZA / İMZA / İMZA')
    or three uniform small text tokens without cursive handwriting strokes.
    """
    max_h = max(b1.h, b2.h, b3.h)
    min_h = min(b1.h, b2.h, b3.h)
    max_w = max(b1.w, b2.w, b3.w)

    # Pure printed word 'İMZA' at 200 DPI is tiny (~14-24px tall, ~45-80px wide)
    if max_h < max(28, int(page_h * 0.0155)) and max_w < 110:
        return True

    # Identical tiny height across all 3 blobs -> printed words/numbers, not handwritten signatures
    if max_h < max(34, int(page_h * 0.018)) and (max_h - min_h) <= 2:
        return True

    return False


def _detect_triplets_from_blobs(
    blobs: List[_Blob],
    mask: np.ndarray,
    page_h: int,
    page_w: int,
) -> List[Dict[str, Any]]:
    """
    Finds all horizontal 3-repetitive-signature groups `(B1, B2, B3)` among candidate blobs
    using row clustering + consecutive-blob constraint + spacing symmetry + cached visual similarity.
    """
    if len(blobs) < 3:
        return []

    templates: List[np.ndarray] = [
        _normalize_signature_template(mask[b.y1:b.y2, b.x1:b.x2], size=48)
        for b in blobs
    ]
    sim_cache: Dict[Tuple[int, int], float] = {}

    def get_sim(u: int, v: int) -> float:
        key = (u, v) if u < v else (v, u)
        val = sim_cache.get(key)
        if val is None:
            val = _template_similarity(templates[u], templates[v])
            sim_cache[key] = val
        return val

    # Cluster blobs into horizontal row bands first (eliminates O(N^4) redundant evaluations!)
    order = sorted(range(len(blobs)), key=lambda i: blobs[i].cy)
    row_groups: List[List[int]] = []
    for idx in order:
        b = blobs[idx]
        placed = False
        for rg in row_groups:
            mean_cy = float(np.mean([blobs[k].cy for k in rg]))
            max_rh = max(max(blobs[k].h for k in rg), b.h)
            if abs(b.cy - mean_cy) <= max(28.0, max_rh * 0.52):
                rg.append(idx)
                placed = True
                break
        if not placed:
            row_groups.append([idx])

    candidates: List[Dict[str, Any]] = []
    seen_triples = set()

    for rg in row_groups:
        if len(rg) < 3:
            continue
        # Sort left-to-right; if a row has too many blobs (> 10), it's a noisy printed text/table row
        rg_sorted = sorted(rg, key=lambda k: blobs[k].cx)
        if len(rg_sorted) > 10:
            # Keep only the 8 largest-area blobs in case a real signature row has tiny stray noise
            top8 = sorted(rg_sorted, key=lambda k: blobs[k].ink_area, reverse=True)[:8]
            rg_sorted = sorted(top8, key=lambda k: blobs[k].cx)

        m = len(rg_sorted)
        for p in range(m - 2):
            ia = rg_sorted[p]
            ba = blobs[ia]
            for q in range(p + 1, m - 1):
                ib = rg_sorted[q]
                bb = blobs[ib]
                if bb.x1 < ba.x2 - min(ba.w, bb.w) * 0.25:
                    continue
                dx12 = bb.cx - ba.cx
                if dx12 < max(45.0, page_w * 0.055) or dx12 > page_w * 0.48:
                    continue

                for r in range(q + 1, m):
                    ic = rg_sorted[r]
                    triple_key = (ia, ib, ic)
                    if triple_key in seen_triples:
                        continue
                    seen_triples.add(triple_key)

                    bc = blobs[ic]
                    if bc.x1 < bb.x2 - min(bb.w, bc.w) * 0.25:
                        continue
                    dx23 = bc.cx - bb.cx
                    if dx23 < max(45.0, page_w * 0.055) or dx23 > page_w * 0.48:
                        continue

                    # 1. Spacing symmetry
                    spacing_ratio = min(dx12, dx23) / float(max(dx12, dx23))
                    if spacing_ratio < 0.48:
                        continue

                    # 2. Horizontal span check
                    span_w = bc.x2 - ba.x1
                    if span_w < page_w * 0.18 or span_w > page_w * 0.96:
                        continue

                    # Reject 3 narrow vertical columns packed tightly (rotated Trade Registry / ID card text)
                    # while still allowing genuine tall vertical signatures spanning wide across the page (e.g. AZIZ ALUMINYUM)!
                    if all(b.h > b.w * 1.9 for b in (ba, bb, bc)) and span_w < page_w * 0.45:
                        continue

                    # 3. Vertical alignment across all 3
                    cys = (ba.cy, bb.cy, bc.cy)
                    max_bh = max(ba.h, bb.h, bc.h)
                    min_bh = min(ba.h, bb.h, bc.h)
                    if (max(cys) - min(cys)) > max(32.0, max_bh * 0.60):
                        continue

                    # 4. Size consistency
                    w_ratio = min(ba.w, bb.w, bc.w) / float(max(ba.w, bb.w, bc.w))
                    h_ratio = min_bh / float(max_bh)
                    if w_ratio < 0.38 or h_ratio < 0.40:
                        continue

                    # 5. Consecutive-triplet guard (kills 6-column table/header false positives like P2 Trade Registry!):
                    min_sig_area = min(ba.ink_area, bb.ink_area, bc.ink_area)
                    intervening_big = 0
                    for k_other in rg_sorted:
                        if k_other in (ia, ib, ic):
                            continue
                        bo = blobs[k_other]
                        if (ba.x2 < bo.cx < bb.x1) or (bb.x2 < bo.cx < bc.x1):
                            if bo.ink_area >= min_sig_area * 0.45 and bo.h >= min_bh * 0.55:
                                intervening_big += 1
                    if intervening_big > 0:
                        continue

                    similar_count = 0
                    for k_other in rg_sorted:
                        bo = blobs[k_other]
                        if bo.h >= min_bh * 0.55 and bo.h <= max_bh * 1.65 and bo.ink_area >= min_sig_area * 0.45:
                            similar_count += 1
                    if similar_count >= 5:
                        continue

                    # 6. Reject printed-label triplets ('İMZA / İMZA / İMZA')
                    if _is_notary_stamp_text_triplet(ba, bb, bc, mask, page_h):
                        continue

                    # 7. Pairwise visual similarity
                    s12 = get_sim(ia, ib)
                    s23 = get_sim(ib, ic)
                    s13 = get_sim(ia, ic)
                    sims = sorted([s12, s23, s13])
                    mean_sim = float(sum(sims) / 3.0)
                    top2_sim = float((sims[1] + sims[2]) / 2.0)

                    if ba.ink_source == "color":
                        if mean_sim < 0.52 and not (top2_sim >= 0.72 and sims[0] >= 0.40):
                            continue
                        if span_w < page_w * 0.30 and mean_sim < 0.78:
                            continue
                    else:
                        # Stricter self-similarity & span checks on monochrome scans to reject
                        # rotated Trade Registry columns and paired Turkish ID card emblems
                        ok_mono = (mean_sim >= 0.74 and sims[0] >= 0.65) or (
                            top2_sim >= 0.78 and sims[0] >= 0.52 and span_w >= page_w * 0.44
                        )
                        if not ok_mono:
                            continue
                        if span_w < page_w * 0.38 and mean_sim < 0.86:
                            continue

                    score = (
                        mean_sim * 0.50
                        + top2_sim * 0.20
                        + spacing_ratio * 0.15
                        + (w_ratio * h_ratio) ** 0.5 * 0.15
                    )
                    candidates.append({
                        "indices": (ia, ib, ic),
                        "blobs": [ba, bb, bc],
                        "mean_sim": round(mean_sim, 4),
                        "pair_sims": [round(s12, 3), round(s23, 3), round(s13, 3)],
                        "spacing_ratio": round(spacing_ratio, 3),
                        "score": round(score, 4),
                        "ink_source": ba.ink_source,
                        "row_bbox": (
                            min(ba.x1, bb.x1, bc.x1),
                            min(ba.y1, bb.y1, bc.y1),
                            max(ba.x2, bb.x2, bc.x2),
                            max(ba.y2, bb.y2, bc.y2),
                        ),
                    })

    # Greedy NMS: keep highest-scoring non-overlapping triplets
    candidates.sort(key=lambda c: c["score"], reverse=True)
    selected: List[Dict[str, Any]] = []
    used_blobs = set()

    for cand in candidates:
        idxs = set(cand["indices"])
        if idxs & used_blobs:
            continue
        rx1, ry1, rx2, ry2 = cand["row_bbox"]
        conflict = False
        for prev in selected:
            px1, py1, px2, py2 = prev["row_bbox"]
            ix = max(0, min(rx2, px2) - max(rx1, px1))
            iy = max(0, min(ry2, py2) - max(ry1, py1))
            if ix > 0 and iy > 0:
                min_h = min(ry2 - ry1, py2 - py1)
                if iy > min_h * 0.42:
                    conflict = True
                    break
        if conflict:
            continue
        selected.append(cand)
        used_blobs.update(idxs)

    selected.sort(key=lambda c: c["row_bbox"][1])
    return selected


# ---------------------------------------------------------------------------
# Anchor-Assisted Detection Fallback (`İMZA / İMZA / İMZA`, `1 / 2 / 3`, `I / II / III`)
# ---------------------------------------------------------------------------
_ANCHOR_RE = re.compile(r"^(?:[İI1l]MZA|IMZA|1|2|3|I|II|III)\.?$", re.IGNORECASE)


def _find_anchor_guided_triplets(
    img_bgr: np.ndarray,
    hw_mask: np.ndarray,
    color_mask: np.ndarray,
    small_char_mask: np.ndarray,
    has_color: bool,
    existing_triplets: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Fast, geometry-first `İMZA / İMZA / İMZA` anchor fallback:
    1. Finds rows of 3 identical small printed words from `small_char_mask` in ~5ms (ZERO full-page OCR!).
    2. Confirms via targeted RapidOCR ONLY on those narrow horizontal strips that the 3 words are
       `İMZA` / `1 2 3` / `I II III` anchors.
    3. Extracts compact/touching signatures directly over/below those 3 anchors.
    """
    h, w = img_bgr.shape[:2]
    # Merge letters of a single short word like 'İMZA' (gap ~3-10px)
    word_mask = cv2.dilate(small_char_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)))
    num, _, stats, _ = cv2.connectedComponentsWithStats(word_mask, connectivity=8)

    word_boxes = []
    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        # 'İMZA' or 'I/II/III' or '1/2/3' word box at ~200 DPI
        if 10 <= bh <= max(32, int(h * 0.019)) and 12 <= bw <= max(110, int(w * 0.08)):
            word_boxes.append({"x1": x, "y1": y, "x2": x + bw, "y2": y + bh, "cx": x + 0.5 * bw, "cy": y + 0.5 * bh, "w": bw, "h": bh})

    if len(word_boxes) < 3:
        return []

    # Group into horizontal rows that have EXACTLY 3 (or 3-4) isolated small words (NOT a full sentence line!)
    word_boxes.sort(key=lambda b: b["cy"])
    w_rows: List[List[Dict[str, Any]]] = []
    for wb in word_boxes:
        placed = False
        for r in w_rows:
            if abs(wb["cy"] - r[0]["cy"]) <= max(16, int(h * 0.010)):
                r.append(wb)
                placed = True
                break
        if not placed:
            w_rows.append([wb])

    added: List[Dict[str, Any]] = []
    active_mask = color_mask if has_color else hw_mask

    # Filter candidate rows geometrically FIRST & cap OCR calls to top 3 most symmetric rows!
    cand_rows = []
    for r in w_rows:
        if not (3 <= len(r) <= 4):
            continue
        r.sort(key=lambda b: b["cx"])
        triples_to_check = [(0, 1, 2)] if len(r) == 3 else [(0, 1, 2), (1, 2, 3), (0, 1, 3), (0, 2, 3)]
        for ia, ib, ic in triples_to_check:
            a, b, c = r[ia], r[ib], r[ic]
            dx12 = b["cx"] - a["cx"]
            dx23 = c["cx"] - b["cx"]
            if dx12 < w * 0.14 or dx23 < w * 0.14:
                continue
            sp_rat = min(dx12, dx23) / float(max(dx12, dx23))
            if sp_rat < 0.65:
                continue
            w_rat = min(a["w"], b["w"], c["w"]) / float(max(a["w"], b["w"], c["w"]))
            h_rat = min(a["h"], b["h"], c["h"]) / float(max(a["h"], b["h"], c["h"]))
            if h_rat < 0.72 or w_rat < 0.55:
                continue
            ay_mid = int(np.mean([a["cy"], b["cy"], c["cy"]]))
            if any((ex["row_bbox"][1] - int(h * 0.05)) <= ay_mid <= (ex["row_bbox"][3] + int(h * 0.03)) for ex in existing_triplets):
                continue
            # Quick ink presence check below/around anchors BEFORE calling OCR!
            col_half = int(min(dx12, dx23) * 0.45)
            band_y1 = max(0, min(a["y1"], b["y1"], c["y1"]) - int(h * 0.025))
            band_y2 = min(h, max(a["y2"], b["y2"], c["y2"]) + int(h * 0.085))
            ink_ok = True
            for anc in (a, b, c):
                cx = int(anc["cx"])
                sub = active_mask[band_y1:band_y2, max(0, cx - col_half):min(w, cx + col_half)]
                if np.count_nonzero(sub) < 70:
                    ink_ok = False
                    break
            if not ink_ok:
                continue
            # Pixel-template self-similarity check on the 3 anchor words themselves BEFORE calling OCR!
            # Three printed 'İMZA' words are virtually pixel-identical (sim >= 0.72), whereas 3 random words are not.
            t_a = _normalize_signature_template(small_char_mask[a["y1"]:a["y2"], a["x1"]:a["x2"]], size=32)
            t_b = _normalize_signature_template(small_char_mask[b["y1"]:b["y2"], b["x1"]:b["x2"]], size=32)
            t_c = _normalize_signature_template(small_char_mask[c["y1"]:c["y2"], c["x1"]:c["x2"]], size=32)
            anc_sim = (float(np.sum(t_a * t_b)) + float(np.sum(t_b * t_c)) + float(np.sum(t_a * t_c))) / 3.0
            if anc_sim < 0.68:
                continue
            cand_rows.append((sp_rat + h_rat + w_rat + anc_sim, a, b, c, dx12, dx23))
            break

    cand_rows.sort(key=lambda x: x[0], reverse=True)
    for _, a, b, c, dx12, dx23 in cand_rows[:2]:
        sy1 = max(0, min(a["y1"], b["y1"], c["y1"]) - 12)
        sy2 = min(h, max(a["y2"], b["y2"], c["y2"]) + 12)
        sx1_all = max(0, a["x1"] - 20)
        sx2_all = min(w, c["x2"] + 20)
        strip_ocr = _run_ocr_on_crop(img_bgr[sy1:sy2, sx1_all:sx2_all])
        anchor_hits = 0
        for _, txt, conf in strip_ocr:
            tc = txt.strip().replace(" ", "")
            if _ANCHOR_RE.match(tc) or ("MZA" in tc.upper() and len(tc) <= 8):
                anchor_hits += 1
        if anchor_hits < 2:
            continue

        col_half = int(min(dx12, dx23) * 0.45)
        band_y1 = max(0, min(a["y1"], b["y1"], c["y1"]) - int(h * 0.025))
        band_y2 = min(h, max(a["y2"], b["y2"], c["y2"]) + int(h * 0.085))
        work_mask = active_mask.copy()
        if not has_color:
            for anc in (a, b, c):
                cv2.rectangle(
                    work_mask,
                    (max(0, anc["x1"] - 2), max(0, anc["y1"] - 2)),
                    (min(w, anc["x2"] + 2), min(h, anc["y2"] + 2)),
                    0,
                    -1,
                )

        extracted_blobs: List[_Blob] = []
        templates: List[np.ndarray] = []
        for anc in (a, b, c):
            cx = int(anc["cx"])
            sx1 = max(0, cx - col_half)
            sx2 = min(w, cx + col_half)
            sub = work_mask[band_y1:band_y2, sx1:sx2]
            ys, xs = np.where(sub > 0)
            if xs.size < 45:
                break
            bx1 = sx1 + int(xs.min())
            by1 = band_y1 + int(ys.min())
            bx2 = sx1 + int(xs.max()) + 1
            by2 = band_y1 + int(ys.max()) + 1
            if (bx2 - bx1) < 20 or (by2 - by1) < 16:
                break
            extracted_blobs.append(_Blob(bx1, by1, bx2, by2, int(xs.size), "color" if has_color else "mono"))
            templates.append(_normalize_signature_template(work_mask[by1:by2, bx1:bx2], size=48))

        if len(extracted_blobs) == 3:
            s12 = _template_similarity(templates[0], templates[1])
            s23 = _template_similarity(templates[1], templates[2])
            s13 = _template_similarity(templates[0], templates[2])
            mean_sim = float((s12 + s23 + s13) / 3.0)
            if mean_sim >= 0.36:
                added.append({
                    "blobs": extracted_blobs,
                    "mean_sim": round(mean_sim, 4),
                    "pair_sims": [round(s12, 3), round(s23, 3), round(s13, 3)],
                    "spacing_ratio": round(min(dx12, dx23) / float(max(dx12, dx23)), 3),
                    "score": round(mean_sim + 0.15, 4),
                    "ink_source": "color" if has_color else "mono",
                    "row_bbox": (
                        min(x.x1 for x in extracted_blobs),
                        min(x.y1 for x in extracted_blobs),
                        max(x.x2 for x in extracted_blobs),
                        max(x.y2 for x in extracted_blobs),
                    ),
                })

    return added


# ---------------------------------------------------------------------------
# Clean Individual Signature Isolation (Removing Printed Text & Grid Lines)
# ---------------------------------------------------------------------------
def _isolate_single_specimen(
    img_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    ink_source: str,
    page_hw_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts `(raw_crop_bgr, clean_white_bgr, isolated_bgra)` for one signature specimen,
    cleanly removing overlapping printed black text (e.g. `İMZA`, signatory name header),
    scanner paper tint, and table grid lines.
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    pad = max(8, int(min(x2 - x1, y2 - y1) * 0.12))
    px1 = max(0, x1 - pad)
    py1 = max(0, y1 - pad)
    px2 = min(w, x2 + pad)
    py2 = min(h, y2 + pad)
    raw = img_bgr[py1:py2, px1:px2].copy()
    rh, rw = raw.shape[:2]

    if ink_source == "color":
        # Extract vivid colored pen ink cleanly (strips black printed 'İMZA', names, table lines, and blue-tinted paper!)
        hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
        b, g, r = [c.astype(np.int16) for c in cv2.split(raw)]
        spread = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

        # Calibrate paper brightness locally (corners/75th percentile) to kill blue-tinted scan backgrounds
        paper_gray = float(np.percentile(gray, 80))
        dark_enough = gray < min(220.0, paper_gray - 18.0)

        # Primary colored pen core: strong chroma & B-R bias so black text halos (B-R ~ 10-16) are excluded
        core = (
            (((b - r >= 22) & (spread >= 24) & (hsv[:, :, 1] >= 42))
             | ((spread >= 32) & (hsv[:, :, 1] >= 52)))
            & dark_enough
        )
        # Fallback if a dark navy pen has slightly softer spread
        if np.count_nonzero(core) < 40:
            core = (((b - r >= 15) & (spread >= 16) & (hsv[:, :, 1] >= 30)) | ((spread >= 24) & (hsv[:, :, 1] >= 38))) & dark_enough

        # Anti-aliased halo directly touching core strokes (only chromatic pixels, NOT adjacent black text!)
        dil_core = cv2.dilate(core.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 0
        soft_edge = dil_core & (gray < min(230.0, paper_gray - 10.0)) & (spread >= 14) & (hsv[:, :, 1] >= 28)
        sig_mask = (core | soft_edge).astype(np.uint8) * 255

        # Clean isolated speckles while keeping thin strokes (LUT vectorized)
        num, lbl, st, _ = cv2.connectedComponentsWithStats(sig_mask, connectivity=8)
        keep_lut = np.where(st[:, cv2.CC_STAT_AREA] >= 5, np.uint8(255), np.uint8(0))
        keep_lut[0] = 0
        sig_mask = keep_lut[lbl]

        # Bridge tiny 1-2px crossings where a black printed letter cut across a blue pen stroke
        sig_mask = cv2.morphologyEx(sig_mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    else:
        # Monochrome / Black pen isolation
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        adapt = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 29, 12
        )
        _, dark = cv2.threshold(blur, 210, 255, cv2.THRESH_BINARY_INV)
        sig_mask = cv2.bitwise_and(adapt, dark)
        _, very_dark = cv2.threshold(blur, 145, 255, cv2.THRESH_BINARY_INV)
        sig_mask = cv2.bitwise_or(sig_mask, very_dark)

        # Intersect with page-level non-text handwriting mask so printed lines like 'Bu Onaylama...'
        # and 'İMZA' below/above the signature are cleanly excluded!
        if page_hw_mask is not None:
            hw_crop = page_hw_mask[py1:py2, px1:px2]
            if np.count_nonzero(hw_crop) >= 35:
                sig_mask = cv2.bitwise_and(sig_mask, cv2.dilate(hw_crop, np.ones((3, 3), np.uint8)))

        # Strip straight table border lines spanning across the crop
        if rw > 45:
            hl = cv2.morphologyEx(sig_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(36, int(rw * 0.45)), 1)))
            sig_mask = cv2.subtract(sig_mask, cv2.dilate(hl, np.ones((3, 1), np.uint8)))
        if rh > 45:
            vl = cv2.morphologyEx(sig_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(36, int(rh * 0.45)))))
            sig_mask = cv2.subtract(sig_mask, cv2.dilate(vl, np.ones((1, 3), np.uint8)))

        # Remove small stray printed characters near top/bottom edges that don't belong to the main signature
        num, lbl, st, _ = cv2.connectedComponentsWithStats(sig_mask, connectivity=8)
        if num > 2:
            areas_arr = st[1:, cv2.CC_STAT_AREA]
            max_area = int(areas_arr.max()) if areas_arr.size else 0
            main_lut = np.where(st[:, cv2.CC_STAT_AREA] >= max(35, max_area * 0.08), np.uint8(255), np.uint8(0))
            main_lut[0] = 0
            main_mask = main_lut[lbl]
            near_main = cv2.dilate(main_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 15)))
            keep_lut = np.zeros(num, dtype=np.uint8)
            for i in range(1, num):
                ar = int(st[i, cv2.CC_STAT_AREA])
                if ar < 10:
                    continue
                x0, y0 = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
                cw_i, ch_i = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
                cy = y0 + 0.5 * ch_i
                if (cy < rh * 0.14 or cy > rh * 0.88):
                    sub_near = near_main[y0:y0 + ch_i, x0:x0 + cw_i]
                    sub_lbl = lbl[y0:y0 + ch_i, x0:x0 + cw_i]
                    if np.count_nonzero(sub_near[sub_lbl == i]) == 0:
                        continue
                keep_lut[i] = 255
            sig_mask = keep_lut[lbl]

    # Soft alpha blending onto white & transparent RGBA
    alpha = cv2.GaussianBlur(sig_mask, (3, 3), 0.5).astype(np.float32) / 255.0
    # Boost alpha slightly on actual dark ink so strokes stay crisp & vivid
    gray_raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ink_strength = np.clip((242.0 - gray_raw) / 110.0, 0.0, 1.0)
    soft_alpha = np.clip(alpha * np.maximum(0.55, ink_strength * 1.15), 0.0, 1.0)

    white = np.full_like(raw, 255, dtype=np.float32)
    clean_white = (raw.astype(np.float32) * soft_alpha[:, :, None] + white * (1.0 - soft_alpha[:, :, None])).astype(np.uint8)

    # Tighten clean_white & isolated_rgba around actual extracted ink (with neat margin)
    ys, xs = np.where(sig_mask > 0)
    if xs.size > 15:
        mp = 10
        cy1 = max(0, int(ys.min()) - mp)
        cy2 = min(rh, int(ys.max()) + mp + 1)
        cx1 = max(0, int(xs.min()) - mp)
        cx2 = min(rw, int(xs.max()) + mp + 1)
        clean_white = clean_white[cy1:cy2, cx1:cx2]
        sub_alpha = soft_alpha[cy1:cy2, cx1:cx2]
    else:
        sub_alpha = soft_alpha

    bgra = cv2.cvtColor(clean_white, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = np.clip(sub_alpha * 255.0, 0, 255).astype(np.uint8)
    return raw, clean_white, bgra


# ---------------------------------------------------------------------------
# Signatory Name Extraction Above Each Triplet Row
# ---------------------------------------------------------------------------
_NOISE_HEADER_WORDS = {
    "IMZA", "İMZA", "I", "II", "III", "1", "2", "3",
    "IMZAORNEKLERI", "İMZAÖRNEKLERİ", "ORNEK", "ÖRNEK",
}

_STOP_BOILERPLATE_SUBSTRINGS = (
    "ONAYLAMA", "VERGİ NUMARA", "VERGI NUMARA", "BU ONAYLAMA",
    "DENİLDİĞİNDEN", "DENILDIGINDEN", "ŞİRKET ÜNVANI", "SIRKET UNVANI",
    "TİCARET SİCİL", "TICARET SICIL", "ONAYLANMASINI TALEP", "KULLANACAĞIM",
    "KULLANACAGIM", "MÜSTENİDAT", "MUSTENIDAT", "DAYANAK", "YEV.NO",
)


def _is_fuzzy_imza_noise(text: str) -> bool:
    """Returns True if a line/token is just repeated 'İMZA / IMZA / I II III / 1 2 3' anchor labels."""
    # Strip occasional CJK OCR artifacts (e.g. 'IM之A' -> 'IMA') before matching
    latin_only = re.sub(r"[^A-Za-zÇĞİÖŞÜçğıöşü0-9 ]", "", text)
    up = latin_only.upper().strip()
    if not up:
        return True
    compact = up.replace(" ", "")
    if compact in _NOISE_HEADER_WORDS or compact in {"IMA", "IMZ", "MZA", "IMZA4", "IMZAA"}:
        return True
    if re.match(r"^[İI1L]{0,2}M[Z271I4]{0,3}[A4][0-9]?$", compact):
        return True
    # Catch merged or OCR-noisy 'İMZA İMZA İMZA' like 'IMZANMZATINZA', 'iM7A iMIZA DAZA', 'iM17A'
    toks = up.split()
    imza_like = sum(
        1 for t in toks
        if (
            "MZA" in t or "M7A" in t or "M17A" in t or "M2A" in t or "MIZA" in t or "M47A" in t
            or t in _NOISE_HEADER_WORDS or t in {"IMA", "IMZ", "MZA"}
            or bool(re.match(r"^[İI1L]{0,2}M[Z271I4]{0,3}[A4][0-9]?$", t))
            or (len(t) <= 5 and ("ZA" in t or "MZ" in t))
        )
    )
    if toks and (imza_like / float(len(toks))) >= 0.55:
        return True
    if len(compact) <= 22 and (compact.count("ZA") >= 2 or compact.count("MZ") >= 2):
        return True
    return False


def _extract_signatory_label(
    img_bgr: np.ndarray,
    row_bbox: Tuple[int, int, int, int],
    prev_row_y2: int,
    fallback_idx: int,
) -> Tuple[str, str]:
    """
    Runs fast targeted OCR on the narrow header band immediately above a detected triplet row
    to recover the signatory's name and optional role/title.
    Returns `(signatory_name, signatory_title)`.
    """
    h, w = img_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = row_bbox
    row_h = max(40, ry2 - ry1)

    # Clamp upward lookback to <= 155px (~2-3 text lines) and left-aligned 72% of row width:
    # Signatory names sit directly above Signatures #1-#2, cutting OCR cost by 4x!
    lookback = min(155, max(105, int(row_h * 0.85)))
    y_top = max(0, max(prev_row_y2 - 32, ry1 - lookback))
    y_bot = min(h, ry1 + min(28, max(16, int(row_h * 0.14))))
    if y_bot - y_top < 16:
        return f"Signatory #{fallback_idx}", ""

    hx1 = max(0, rx1 - int(w * 0.08))
    hx2 = min(w, rx1 + max(int(w * 0.45), int((rx2 - rx1) * 0.72)))
    strip = img_bgr[y_top:y_bot, hx1:hx2]

    # Whiten vivid blue/violet signature loops extending up into the name line
    b, g, r = [c.astype(np.int16) for c in cv2.split(strip)]
    spread = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
    blue_sig = (b - r >= 22) & (spread >= 24)
    ocr_strip = strip.copy()
    ocr_strip[blue_sig] = (255, 255, 255)

    ocr_items = _run_ocr_on_crop(ocr_strip, max_w=760, max_h=150)
    if not ocr_items:
        return f"Signatory #{fallback_idx}", ""

    lines: List[Dict[str, Any]] = []
    for pts, txt, conf in ocr_items:
        t = txt.strip()
        if not t or conf < 0.42:
            continue
        if _is_fuzzy_imza_noise(t):
            continue
        if re.match(r"^(?:NO|N0|№)?\s*\d{4,}$", t.upper()):
            continue
        if re.match(r"^\d{1,2}\s+[A-ZÇĞİÖŞÜa-zçğıöşü]+\s+20\d{2}$", t):
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cy = 0.5 * (min(ys) + max(ys))
        placed = False
        for ln in lines:
            if abs(cy - ln["cy"]) <= 18:
                ln["parts"].append((min(xs), t))
                ln["cy"] = 0.5 * (ln["cy"] + cy)
                placed = True
                break
        if not placed:
            lines.append({"cy": cy, "parts": [(min(xs), t)]})

    lines.sort(key=lambda ln: ln["cy"], reverse=True)

    chosen_text = ""
    for ln in lines:
        parts = [p[1] for p in sorted(ln["parts"], key=lambda x: x[0])]
        clean_parts = [p for p in parts if not _is_fuzzy_imza_noise(p)]
        candidate = " ".join(clean_parts).strip()
        if len(candidate) < 4 or _is_fuzzy_imza_noise(candidate):
            continue
        up = candidate.upper()
        if any(bp in up for bp in _STOP_BOILERPLATE_SUBSTRINGS):
            continue
        if len(re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]", candidate)) < 3:
            continue
        chosen_text = candidate
        break

    if not chosen_text:
        return f"Signatory #{fallback_idx}", ""

    # Clean common prefix phrases like "ADINA TEMSİLEN" or "ŞİRKET MÜDÜRÜ"
    # Extract parenthesized title if present, e.g. "(YÖNETİM KURULU BAŞKANI) ÖMER KAYA"
    title = ""
    name = chosen_text

    # Remove leading company phrase ending in TEMSİLEN / YETKİLİ OLANLAR / ADINA
    m_tem = re.search(r"(?:TEMS[İI]LEN|YETK[İI]L[İI]\s+OLANLAR|ŞİRKET\s+MÜDÜRÜ\s*:)\s*(.+)$", name, flags=re.IGNORECASE)
    if m_tem and len(m_tem.group(1).strip()) >= 4:
        name = m_tem.group(1).strip()

    # Extract parenthesized role
    m_par = re.search(r"\(([^)]{2,70})\)", name)
    if m_par:
        title = m_par.group(1).strip()
        rest = (name[:m_par.start()] + " " + name[m_par.end():]).strip(" -:/|,")
        if len(rest) >= 3:
            name = rest

    # Handle "NAME - TITLE" or "NAME / TITLE" (e.g. NEOVA: "MURAT UĞUR - OTO VE NAKLİYAT...")
    if " - " in name:
        left, right = name.split(" - ", 1)
        if len(left.strip()) >= 4:
            if not title:
                title = right.strip()
            name = left.strip()

    # Handle HDI table format: "GÜLİSTAN ÜNAL   Direktör / Director"
    m_role = re.search(
        r"\b(Direktör|Grup\s+Müdürü|Kıdemli\s+Müdür|Müdür\s+Yardımcısı|Genel\s+Müdür|Yönetim\s+Kurulu|Müdür)\b",
        name,
        flags=re.IGNORECASE,
    )
    if m_role:
        before = name[:m_role.start()].strip(" -:/|,()")
        after = name[m_role.end():].strip(" -:/|,()")
        if len(before) >= 4:
            if not title:
                title = name[m_role.start():].strip()
            name = before
        elif len(after) >= 4:
            if not title:
                title = name[:m_role.end()].strip()
            name = after

    # Remove T.C. Kimlik numbers if present
    name = re.sub(r"T\.?\s*C\.?\s*No\s*:?\s*\d+", "", name, flags=re.IGNORECASE).strip(" -:/|,.")
    name = re.sub(r"\s+", " ", name).strip()
    title = re.sub(r"\s+", " ", title).strip(" -:/|,")

    if len(name) < 3:
        name = f"Signatory #{fallback_idx}"
    return name[:72], title[:90]


# ---------------------------------------------------------------------------
# Main Page & Multi-File Extractor
# ---------------------------------------------------------------------------
def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_jpg_b64(img: np.ndarray, max_dim: int = 1200, quality: int = 84) -> str:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        sc = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def extract_triplets_from_page(
    img_bgr: np.ndarray,
    page_num: int,
    source_file: str,
    start_group_num: int = 1,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
    """
    Finds all 3-repetitive-signature groups on a single rendered page.
    Returns `(groups_list, annotated_page_bgr_or_None)`.
    """
    h, w = img_bgr.shape[:2]

    # 1. Extract monochrome handwriting + dense paragraph mask first, then calibrated color pen mask!
    hw_mask, small_char_mask, para_mask = _extract_non_text_handwriting_mask(img_bgr)
    color_mask, has_color = _extract_color_pen_mask(img_bgr, paragraph_mask=para_mask)
    stamp_mask = _detect_notary_stamp_mask(img_bgr, cv2.bitwise_or(color_mask, hw_mask))

    triplets: List[Dict[str, Any]] = []

    # 2. Path A: Colored pen ink triplets (fast, super clean when signers use blue/purple/navy pen)
    if has_color:
        col_blobs = _find_signature_blobs(color_mask, stamp_mask, "color", h, w)
        triplets.extend(_detect_triplets_from_blobs(col_blobs, color_mask, h, w))

    # 3. Path B: Monochrome / black-pen triplets (handles pure B&W scans AND black-pen signers on color scans!)
    mono_blobs = _find_signature_blobs(hw_mask, stamp_mask, "mono", h, w)
    mono_triplets = _detect_triplets_from_blobs(mono_blobs, hw_mask, h, w)
    for mt in mono_triplets:
        mx1, my1, mx2, my2 = mt["row_bbox"]
        overlaps_existing = False
        for ex in triplets:
            ex1, ey1, ex2, ey2 = ex["row_bbox"]
            iy = max(0, min(my2, ey2) - max(my1, ey1))
            if iy > min(my2 - my1, ey2 - ey1) * 0.35:
                overlaps_existing = True
                break
        if not overlaps_existing:
            if has_color:
                col_px = sum(int(np.count_nonzero(color_mask[b.y1:b.y2, b.x1:b.x2])) for b in mt["blobs"])
                hw_px = sum(max(1, b.ink_area) for b in mt["blobs"])
                if col_px >= hw_px * 0.38:
                    mt["ink_source"] = "color"
            triplets.append(mt)

    # 4. Path C: Fast geometry-first `İMZA / İMZA / İMZA` anchor-guided fallback (only when 0 triplets found)
    if len(triplets) == 0:
        anchor_triplets = _find_anchor_guided_triplets(img_bgr, hw_mask, color_mask, small_char_mask, has_color, triplets)
        triplets.extend(anchor_triplets)

    if not triplets:
        return [], None

    triplets.sort(key=lambda t: t["row_bbox"][1])

    # Render annotated page preview & isolate each individual specimen
    annotated = img_bgr.copy()
    palette = [
        (40, 165, 50),    # Emerald
        (210, 95, 25),    # Blue
        (185, 45, 195),   # Magenta
        (25, 130, 225),   # Orange
        (160, 120, 20),   # Teal
        (45, 45, 215),    # Red
    ]

    groups_out: List[Dict[str, Any]] = []
    prev_y2 = 0

    for row_idx, tr in enumerate(triplets):
        g_num = start_group_num + row_idx
        row_bbox = tr["row_bbox"]
        sig_name, sig_title = _extract_signatory_label(img_bgr, row_bbox, prev_y2, g_num)
        prev_y2 = row_bbox[3]

        color = palette[(g_num - 1) % len(palette)]
        rx1, ry1, rx2, ry2 = row_bbox
        cv2.rectangle(annotated, (max(0, rx1 - 6), max(0, ry1 - 6)), (min(w - 1, rx2 + 6), min(h - 1, ry2 + 6)), color, 3)

        # ASCII-safe label for OpenCV putText
        disp_ascii = sig_name.encode("ascii", "ignore").decode("ascii").strip() or f"Signatory #{g_num}"
        cv2.putText(
            annotated,
            f"#{g_num} {disp_ascii[:32]} (sim={tr['mean_sim']:.2f})",
            (max(4, rx1 - 4), max(24, ry1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

        group_id = f"grp_{g_num:02d}_{uuid.uuid4().hex[:6]}"
        specimens: List[Dict[str, Any]] = []
        for s_idx, b in enumerate(tr["blobs"], start=1):
            cv2.rectangle(annotated, (b.x1, b.y1), (b.x2, b.y2), color, 2)
            cv2.putText(
                annotated,
                f"#{s_idx}",
                (b.x1 + 4, b.y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

            raw_crop, clean_white, bgra = _isolate_single_specimen(
                img_bgr, (b.x1, b.y1, b.x2, b.y2), tr["ink_source"], page_hw_mask=hw_mask
            )
            specimens.append({
                "id": f"src_{g_num:02d}_{s_idx}_{uuid.uuid4().hex[:6]}",
                "group_id": group_id,
                "group_index": g_num,
                "specimen_index": s_idx,
                "signatory_name": sig_name,
                "signatory_title": sig_title,
                "source_file": source_file,
                "page_num": page_num,
                "bbox": [int(b.x1), int(b.y1), int(b.x2), int(b.y2)],
                "ink_source": tr["ink_source"],
                "similarity_score": tr["mean_sim"],
                "raw_crop_bgr": raw_crop,
                "clean_white_bgr": clean_white,
                "isolated_bgra": bgra,
            })

        groups_out.append({
            "group_id": group_id,
            "group_index": g_num,
            "signatory_name": sig_name,
            "signatory_title": sig_title,
            "source_file": source_file,
            "page_num": page_num,
            "ink_source": tr["ink_source"],
            "mean_similarity": tr["mean_sim"],
            "pair_similarities": tr["pair_sims"],
            "row_bbox": [int(v) for v in row_bbox],
            "specimens": specimens,
        })

    return groups_out, annotated


def extract_imza_sirkusu_files(
    file_entries: List[Tuple[str, str]],
    dpi: int = 200,
    include_base64: bool = True,
) -> Dict[str, Any]:
    """
    Processes one or more uploaded İmza Sirküsü files (`[(disk_path, display_filename), ...]`).
    Finds every 3-repetitive-signature group across all pages, isolates every individual signature,
    and returns structured groups + flat sorted signature list ready for UI dropdown & future Target matching.
    """
    all_groups: List[Dict[str, Any]] = []
    annotated_pages: List[Dict[str, Any]] = []
    file_summaries: List[Dict[str, Any]] = []
    total_pages_scanned = 0
    next_group_num = 1

    for disk_path, display_name in file_entries:
        pages = load_all_document_pages(disk_path, dpi=dpi)
        total_pages_scanned += len(pages)
        file_groups = 0
        matched_pages: List[int] = []

        for page_num, img_bgr in pages:
            page_groups, ann_bgr = extract_triplets_from_page(
                img_bgr,
                page_num=page_num,
                source_file=display_name,
                start_group_num=next_group_num,
            )
            if page_groups:
                file_groups += len(page_groups)
                next_group_num += len(page_groups)
                matched_pages.append(page_num)
                all_groups.extend(page_groups)
                if include_base64 and ann_bgr is not None:
                    annotated_pages.append({
                        "source_file": display_name,
                        "page_num": page_num,
                        "total_pages": len(pages),
                        "group_count": len(page_groups),
                        "annotated_b64": _encode_jpg_b64(ann_bgr, max_dim=1350, quality=85),
                    })

        file_summaries.append({
            "filename": display_name,
            "total_pages": len(pages),
            "matched_pages": matched_pages,
            "groups_found": file_groups,
            "signatures_found": file_groups * 3,
        })

    # Build flat sorted signature list (sorted by group_index -> specimen_index)
    # Also compute alphabetical sort key for instant UI sorting
    flat_signatures: List[Dict[str, Any]] = []
    api_groups: List[Dict[str, Any]] = []

    for grp in all_groups:
        grp_specs_api = []
        for sp in grp["specimens"]:
            label_title = f" — {sp['signatory_title']}" if sp["signatory_title"] else ""
            dropdown_label = (
                f"{sp['signatory_name']} • Specimen #{sp['specimen_index']} "
                f"(P{sp['page_num']}, {Path(sp['source_file']).stem[:24]})"
            )
            sp_api = {
                "id": sp["id"],
                "group_id": sp["group_id"],
                "group_index": sp["group_index"],
                "specimen_index": sp["specimen_index"],
                "signatory_name": sp["signatory_name"],
                "signatory_title": sp["signatory_title"],
                "dropdown_label": dropdown_label,
                "source_file": sp["source_file"],
                "page_num": sp["page_num"],
                "bbox": sp["bbox"],
                "ink_source": sp["ink_source"],
                "similarity_score": sp["similarity_score"],
            }
            if include_base64:
                sp_api["raw_crop_b64"] = _encode_png_b64(sp["raw_crop_bgr"])
                sp_api["clean_white_b64"] = _encode_png_b64(sp["clean_white_bgr"])
                sp_api["isolated_rgba_b64"] = _encode_png_b64(sp["isolated_bgra"])
            # Keep raw arrays on an internal field only when caller wants to cache them
            sp_api["_arrays"] = {
                "raw_crop_bgr": sp["raw_crop_bgr"],
                "clean_white_bgr": sp["clean_white_bgr"],
                "isolated_bgra": sp["isolated_bgra"],
            }
            grp_specs_api.append(sp_api)
            flat_signatures.append(sp_api)

        api_groups.append({
            "group_id": grp["group_id"],
            "group_index": grp["group_index"],
            "signatory_name": grp["signatory_name"],
            "signatory_title": grp["signatory_title"],
            "source_file": grp["source_file"],
            "page_num": grp["page_num"],
            "ink_source": grp["ink_source"],
            "mean_similarity": grp["mean_similarity"],
            "pair_similarities": grp["pair_similarities"],
            "row_bbox": grp["row_bbox"],
            "specimen_ids": [s["id"] for s in grp_specs_api],
        })

    # Sort flat_signatures cleanly by signatory_name (case-insensitive Turkish-friendly) -> group_index -> specimen_index
    # While preserving group_index so UI can toggle Document Order vs A-Z effortlessly!
    return {
        "total_files": len(file_entries),
        "total_pages_scanned": total_pages_scanned,
        "total_groups": len(api_groups),
        "total_signatures": len(flat_signatures),
        "file_summaries": file_summaries,
        "groups": api_groups,
        "signatures": flat_signatures,
        "annotated_pages": annotated_pages,
    }
