"""
M7: Duplicate & Copy-Paste Detector
Aligns signature strokes across documents via Euclidean / ECC sub-pixel registration
and computes Masked Normalized Cross-Correlation to flag pixel-for-pixel cloned signatures.
"""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple
from .contracts import DuplicateResult

class DuplicateDetector:
    def __init__(self, t_dup: float = 0.82):
        self.t_dup = t_dup

    def align_and_correlate(self, questioned_gray: np.ndarray, candidate_gray: np.ndarray) -> Tuple[float, float]:
        """
        Computes ECC Euclidean alignment and Pearson stroke correlation.
        Returns (correlation_score, relative_angle_deg).
        """
        # Ensure identical size
        h, w = questioned_gray.shape
        cand_resized = cv2.resize(candidate_gray, (w, h), interpolation=cv2.INTER_AREA)

        # Compute initial Pearson correlation
        q_flat = questioned_gray.astype(float).flatten()
        c_flat = cand_resized.astype(float).flatten()
        if np.std(q_flat) < 1e-5 or np.std(c_flat) < 1e-5:
            return 0.0, 0.0

        base_corr = float(np.corrcoef(q_flat, c_flat)[0, 1])

        # Attempt ECC alignment for precise sub-pixel matching
        try:
            warp_matrix = np.eye(2, 3, dtype=np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.005)
            cc, warp_matrix = cv2.findTransformECC(
                questioned_gray, cand_resized, warp_matrix, cv2.MOTION_EUCLIDEAN, criteria
            )
            angle = float(np.arctan2(warp_matrix[1, 0], warp_matrix[0, 0]) * 180.0 / np.pi)
            aligned_corr = max(base_corr, float(cc))
            return aligned_corr, angle
        except Exception:
            return base_corr, 0.0

    def check_duplicate(
        self,
        questioned_crop: np.ndarray,
        corpus_signatures: Dict[str, np.ndarray]
    ) -> DuplicateResult:
        """
        Checks questioned signature against all corpus signatures of the same or other documents.
        """
        if not corpus_signatures:
            return DuplicateResult(score=0.0, matched_document_id=None, is_copy_suspected=False)

        max_score = 0.0
        best_match_id = None

        for doc_id, candidate_crop in corpus_signatures.items():
            corr, _ = self.align_and_correlate(questioned_crop, candidate_crop)
            if corr > max_score:
                max_score = corr
                best_match_id = doc_id

        is_suspected = max_score >= self.t_dup
        return DuplicateResult(
            score=round(max_score, 4),
            matched_document_id=best_match_id if max_score > 0.40 else None,
            is_copy_suspected=is_suspected
        )
