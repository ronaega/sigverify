"""
M5 & M6: Signature Embedder & Verification Scorer
Extracts writer-independent metric embeddings and computes calibrated similarity scores
against reference signatures in the database.
"""

import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from .contracts import VerificationResult

class DeepSignatureCNN(nn.Module):
    """
    Writer-Independent Siamese Metric Learning Backbone.
    Outputs L2-normalized 128-D embedding vectors.
    """
    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 x 128

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 x 64

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 x 32

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 8))
        )
        self.head = nn.Sequential(
            nn.Linear(256 * 4 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, emb_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        emb = self.head(feat)
        return F.normalize(emb, p=2, dim=1)

class SignatureVerificationEngine:
    def __init__(
        self,
        t_low: float = 0.55,
        t_high: float = 0.82,
        weights_path: Optional[str] = None
    ):
        self.t_low = t_low
        self.t_high = t_high
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

        # Check for a fine-tuned Siamese checkpoint
        candidate_weights = [
            weights_path,
            os.path.join(os.path.dirname(__file__), "..", "..", "models", "siamese_signature.pt"),
            "models/siamese_signature.pt"
        ]
        active_weights = next((p for p in candidate_weights if p and os.path.exists(p)), None)

        if active_weights:
            try:
                self.model = DeepSignatureCNN().to(self.device)
                state = torch.load(active_weights, map_location=self.device)
                self.model.load_state_dict(state)
                self.model.eval()
                self.backend = "siamese-cnn-finetuned"
            except Exception:
                self.model = None
                self.backend = "hog-spatial-pyramid-descriptor"
        else:
            self.backend = "hog-spatial-pyramid-descriptor"

        # HOG descriptor for 256x128 (W x H) normalized signature canvases
        self._hog = cv2.HOGDescriptor((256, 128), (32, 32), (16, 16), (16, 16), 9)

    def extract_embedding(self, normalized_canvas: np.ndarray) -> np.ndarray:
        """
        Takes (128, 256) float32 inverted ink array in [0, 1] and outputs L2-normalized embedding vector.
        Uses fine-tuned DeepSignatureCNN if weights exist, otherwise computes a discriminative
        multi-scale HOG + spatial ink grid + projection profile descriptor.
        """
        if self.model is not None:
            tensor = torch.from_numpy(normalized_canvas).unsqueeze(0).unsqueeze(0).to(self.device)
            with torch.no_grad():
                emb = self.model(tensor)
            return emb.cpu().squeeze(0).numpy()

        # 1. Oriented Stroke Gradient Descriptor (HOG)
        canvas_u8 = np.clip(normalized_canvas * 255.0, 0, 255).astype(np.uint8)
        hog_vec = self._hog.compute(canvas_u8).flatten().astype(np.float32)
        hog_vec /= (np.linalg.norm(hog_vec) + 1e-8)

        # 2. Spatial Ink Density Grid (16x8 cells)
        grid_vec = cv2.resize(normalized_canvas.astype(np.float32), (16, 8), interpolation=cv2.INTER_AREA).flatten()
        grid_vec /= (np.linalg.norm(grid_vec) + 1e-8)

        # 3. Horizontal & Vertical Ink Projection Profiles
        h_proj = normalized_canvas.mean(axis=0).astype(np.float32)
        v_proj = normalized_canvas.mean(axis=1).astype(np.float32)
        proj_vec = np.concatenate([h_proj, v_proj])
        proj_vec /= (np.linalg.norm(proj_vec) + 1e-8)

        combined = np.concatenate([0.65 * hog_vec, 0.25 * grid_vec, 0.10 * proj_vec]).astype(np.float32)
        combined /= (np.linalg.norm(combined) + 1e-8)
        return combined

    def calibrate_similarity(self, cosine_sim: float) -> float:
        """
        Maps raw cosine similarity to calibrated probability score S_ver in [0, 1].
        """
        if self.model is not None:
            calibrated = 1.0 / (1.0 + np.exp(-12.0 * (cosine_sim - 0.70)))
        else:
            # Calibrated for HOG + Spatial Grid descriptor:
            # Inter-person similarity (~0.40-0.49) -> <= 0.40 (FAIL)
            # Borderline / noisy (~0.53-0.66) -> 0.50-0.78 (REVIEW)
            # Genuine same-person (~0.72-0.95) -> >= 0.85 (PASS)
            calibrated = 1.0 / (1.0 + np.exp(-10.0 * (cosine_sim - 0.53)))
        return float(np.clip(calibrated, 0.0, 1.0))

    def build_visual_overlay(self, norm_q: np.ndarray, norm_ref: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Computes a visual forensic overlay comparing normalized questioned canvas (norm_q)
        against reference canvas (norm_ref) on a 128x256 white background:
          - Questioned-only strokes: Red
          - Reference-only strokes: Cyan/Blue
          - Overlapping matched strokes: Dark Navy/Black
        Also returns blurred tolerance IoU (within 3px dilation radius).
        """
        q_mask = (norm_q > 0.18).astype(np.uint8)
        r_mask = (norm_ref > 0.18).astype(np.uint8)

        # Dilate by 3x3 for stroke-tolerance IoU & visual overlap alignment
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        q_dil = cv2.dilate(q_mask, kernel)
        r_dil = cv2.dilate(r_mask, kernel)

        inter = int(np.sum((q_mask & r_dil) > 0) + np.sum((r_mask & q_dil) > 0))
        union = int(np.sum(q_mask > 0) + np.sum(r_mask > 0))
        soft_iou = float(inter / max(1, union))

        # Render BGR overlay on crisp white background
        h, w = norm_q.shape
        vis = np.full((h, w, 3), 255, dtype=np.uint8)
        both = (q_mask > 0) & (r_dil > 0)
        q_only = (q_mask > 0) & (~both)
        r_only = (r_mask > 0) & (~(q_dil > 0))

        vis[r_only] = (230, 160, 40)   # Cyan/Blue = Reference only
        vis[q_only] = (60, 60, 235)    # Red = Questioned only
        vis[both] = (30, 30, 60)       # Deep Navy = Matched Overlap

        return vis, round(soft_iou, 4)

    def _align_canvases(self, norm_q: np.ndarray, norm_ref: np.ndarray) -> np.ndarray:
        """
        Translation-aligns normalized questioned signature canvas to the reference canvas
        via Gaussian-smoothed template correlation so minor framing offsets do not penalize matches.
        """
        bq = cv2.GaussianBlur(norm_q.astype(np.float32), (9, 9), 2.5)
        br = cv2.GaussianBlur(norm_ref.astype(np.float32), (9, 9), 2.5)
        pad = 44
        br_padded = np.pad(br, pad, mode="constant", constant_values=0.0)
        res = cv2.matchTemplate(br_padded, bq, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(res)
        dx, dy = max_loc[0] - pad, max_loc[1] - pad
        warp_m = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned_q = cv2.warpAffine(norm_q.astype(np.float32), warp_m, (norm_ref.shape[1], norm_ref.shape[0]), borderValue=0.0)
        return aligned_q

    def compare_pair(
        self,
        questioned_norm: np.ndarray,
        reference_norm: np.ndarray,
        reference_id: str,
        reference_label: str
    ) -> Dict[str, Any]:
        """
        Performs full 1-to-1 comparison between an isolated questioned signature
        and a specific signature selected from the database.
        """
        aligned_q = self._align_canvases(questioned_norm, reference_norm)

        emb_q_raw = self.extract_embedding(questioned_norm)
        emb_q_aligned = self.extract_embedding(aligned_q)
        emb_r = self.extract_embedding(reference_norm)

        cos_raw = float(np.clip(np.dot(emb_q_raw, emb_r), -1.0, 1.0))
        cos_aligned = float(np.clip(np.dot(emb_q_aligned, emb_r), -1.0, 1.0))
        cos_sim = max(cos_raw, cos_aligned)

        cos_dist = float(max(0.0, 1.0 - cos_sim))
        score = self.calibrate_similarity(cos_sim)

        if score >= self.t_high:
            band = "PASS"
        elif score <= self.t_low:
            band = "FAIL"
        else:
            band = "REVIEW"

        vis_q = aligned_q if cos_aligned >= cos_raw else questioned_norm
        overlay_bgr, soft_iou = self.build_visual_overlay(vis_q, reference_norm)

        return {
            "reference_id": reference_id,
            "reference_label": reference_label,
            "score": round(score, 4),
            "band": band,
            "raw_cosine_similarity": round(cos_sim, 4),
            "cosine_distance": round(cos_dist, 4),
            "soft_stroke_iou": soft_iou,
            "overlay_bgr": overlay_bgr
        }

    def verify_against_references(
        self,
        questioned_emb: np.ndarray,
        reference_embeddings: Dict[str, np.ndarray]
    ) -> VerificationResult:
        """
        Compares questioned signature embedding to all available references for the claimed signatory.
        """
        if not reference_embeddings:
            return VerificationResult(
                score=0.0,
                band="REVIEW",
                references_used=0,
                nearest_reference_id="none",
                cosine_distance=1.0
            )

        similarities = []
        for ref_id, ref_emb in reference_embeddings.items():
            cos_sim = float(np.dot(questioned_emb, ref_emb))
            similarities.append((ref_id, cos_sim))

        # Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)
        nearest_id, max_sim = similarities[0]

        # Top-k average (k=min(3, len(similarities)))
        k = min(3, len(similarities))
        top_k_sim = float(np.mean([s[1] for s in similarities[:k]]))

        calibrated_score = self.calibrate_similarity(top_k_sim)

        if calibrated_score >= self.t_high:
            band = "PASS"
        elif calibrated_score <= self.t_low:
            band = "FAIL"
        else:
            band = "REVIEW"

        return VerificationResult(
            score=round(calibrated_score, 4),
            band=band,
            references_used=len(reference_embeddings),
            nearest_reference_id=nearest_id,
            cosine_distance=round(1.0 - max_sim, 4)
        )
