"""
Unified Image & PDF Document Loader (`pypdfium2` + OpenCV)
Enables seamless single-page and multi-page PDF support across the Web App, Pipeline Orchestrator,
and standalone CLI tools (`separate_signature_stamp.py`, `train_and_separate_unet.py`).
"""

import os
from typing import Optional, Tuple, Dict, Any, Union

import cv2
import numpy as np


def is_pdf_file(path_or_name: Optional[str]) -> bool:
    if not path_or_name:
        return False
    return str(path_or_name).strip().lower().endswith(".pdf")


def _open_pdf(source: Union[str, bytes]):
    try:
        import pypdfium2 as pdfium
    except ImportError as e:
        raise ImportError("PDF support requires `pypdfium2` (pip install pypdfium2).") from e
    return pdfium.PdfDocument(source)


def _render_page_obj_bgr(page, dpi: int = 250) -> np.ndarray:
    scale = max(0.5, float(dpi) / 72.0)
    bitmap = page.render(scale=scale)
    try:
        pil_img = bitmap.to_pil()
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    finally:
        if hasattr(bitmap, "close"):
            bitmap.close()


def _score_page_for_signature_stamp(img_bgr: np.ndarray, page_idx: int, total_pages: int) -> float:
    """
    Fast heuristic scorer at low DPI to automatically pick the page of a multi-page PDF
    most likely to contain the signature & corporate stamp.
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    b_ch, g_ch, r_ch = [c.astype(np.int16) for c in cv2.split(img_bgr)]
    spread = np.maximum(np.maximum(b_ch, g_ch), r_ch) - np.minimum(np.minimum(b_ch, g_ch), r_ch)

    # Strong colored ink density (especially in lower half where PO signature boxes live)
    strong_col = (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] <= 235) & (spread >= 45)
    lower_col = strong_col[int(h * 0.50):, :]
    col_score = float(np.count_nonzero(strong_col)) + 1.5 * float(np.count_nonzero(lower_col))

    # Bottom-right dark signing-box / circular stamp density (for monochrome PDFs)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sub = gray[int(h * 0.65):int(h * 0.96), int(w * 0.45):int(w * 0.98)]
    dark_br = float(np.count_nonzero(sub < 185))

    # Slight preference for later pages (signatures on multi-page POs/contracts are usually on the last page)
    recency_bonus = 1.0 + 0.15 * ((page_idx + 1) / max(1, total_pages))
    return (col_score * 4.0 + dark_br * 0.25) * recency_bonus


def _file_has_pdf_header(file_path: str) -> bool:
    try:
        with open(file_path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def _imread_unicode_safe(file_path: str) -> Optional[np.ndarray]:
    img = cv2.imread(file_path)
    if img is not None:
        return img
    try:
        buf = np.fromfile(file_path, dtype=np.uint8)
        if buf.size > 0:
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        pass
    return None


def load_document_image(
    file_path: str,
    page_num: Optional[int] = None,
    dpi: int = 250,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Loads an image file OR renders a PDF page as a high-resolution OpenCV BGR array.
    - `page_num`: 1-based page number. If `None`, automatically selects the page most likely
      to contain the signature & stamp on multi-page PDFs (or page 1 on single-page PDFs).
    Returns: `(image_bgr, pdf_info)`
    """
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")

    if not (is_pdf_file(file_path) or _file_has_pdf_header(file_path)):
        img = _imread_unicode_safe(file_path)
        if img is None:
            raise ValueError(f"Could not read image at {file_path}")
        return img, {
            "is_pdf": False,
            "page_count": 1,
            "selected_page": 1,
            "auto_selected": False,
            "dpi": int(dpi),
        }

    doc = _open_pdf(file_path)
    try:
        total_pages = len(doc)
        if total_pages <= 0:
            raise ValueError(f"PDF has no pages: {file_path}")

        auto_selected = False
        if page_num is not None:
            chosen_1based = max(1, min(total_pages, int(page_num)))
        elif total_pages == 1:
            chosen_1based = 1
        else:
            # Auto-detect best page containing signature & stamp (check up to last 12 pages)
            best_idx = total_pages - 1
            best_score = -1.0
            start_idx = max(0, total_pages - 12)
            for idx in range(start_idx, total_pages):
                pg = doc[idx]
                try:
                    thumb = _render_page_obj_bgr(pg, dpi=96)
                finally:
                    pg.close()
                sc = _score_page_for_signature_stamp(thumb, idx, total_pages)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
            chosen_1based = best_idx + 1
            auto_selected = True

        target_page = doc[chosen_1based - 1]
        try:
            img_bgr = _render_page_obj_bgr(target_page, dpi=dpi)
        finally:
            target_page.close()

        return img_bgr, {
            "is_pdf": True,
            "page_count": int(total_pages),
            "selected_page": int(chosen_1based),
            "auto_selected": bool(auto_selected),
            "dpi": int(dpi),
        }
    finally:
        doc.close()


def decode_uploaded_bytes(
    raw_bytes: bytes,
    filename: str = "",
    page_num: Optional[int] = None,
    dpi: int = 250,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Decodes raw uploaded bytes for either image formats or PDF documents."""
    if not raw_bytes:
        return None, {"is_pdf": False, "page_count": 0, "selected_page": 0}

    looks_pdf = is_pdf_file(filename) or raw_bytes[:5] == b"%PDF-"
    if not looks_pdf:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img, {"is_pdf": False, "page_count": 1 if img is not None else 0, "selected_page": 1 if img is not None else 0}

    doc = _open_pdf(raw_bytes)
    try:
        total_pages = len(doc)
        if total_pages <= 0:
            return None, {"is_pdf": True, "page_count": 0, "selected_page": 0}
        chosen_1based = max(1, min(total_pages, int(page_num or 1)))
        page = doc[chosen_1based - 1]
        try:
            img_bgr = _render_page_obj_bgr(page, dpi=dpi)
        finally:
            page.close()
        return img_bgr, {"is_pdf": True, "page_count": int(total_pages), "selected_page": int(chosen_1based), "dpi": int(dpi)}
    finally:
        doc.close()
