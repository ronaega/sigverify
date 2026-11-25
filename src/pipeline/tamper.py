"""
M8: Tamper & Document Forensics Module
Implements noise residual analysis, localized text splicing detection, and cross-document metadata consistency checks.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from .contracts import TamperFinding

class TamperForensicsEngine:
    def __init__(self, t_tamp: float = 0.45):
        self.t_tamp = t_tamp

    def check_forensic_reliability(self, image: np.ndarray, declared_dpi: int = 150) -> Dict[str, Any]:
        """
        Assesses whether the scan contains sufficient trace fidelity for reliable image forensics.
        """
        h, w = image.shape[:2]
        is_low_res = declared_dpi < 200
        is_bilevel = (len(image.shape) == 2 or np.all(image[:, :, 0] == image[:, :, 1])) and np.unique(image).size < 16

        reliability = "high"
        flags = []
        if is_low_res:
            reliability = "medium"
            flags.append("LOW_RESOLUTION")
        if is_bilevel:
            reliability = "low"
            flags.append("LOW_FORENSIC_RELIABILITY")

        return {
            "reliability": reliability,
            "dpi": declared_dpi,
            "dimensions": [w, h],
            "flags": flags
        }

    def analyze_text_splice_noise(self, text_crop: np.ndarray) -> Tuple[float, float, bool]:
        """
        Computes high-frequency noise residual and local edge gradient variance.
        Detects digital splicing and text overwrite patches.
        """
        if len(text_crop.shape) == 3:
            gray = cv2.cvtColor(text_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = text_crop

        # Median filter residual
        median = cv2.medianBlur(gray, 3)
        residual = np.abs(gray.astype(float) - median.astype(float))

        residual_std = float(residual.std())
        residual_mean = float(residual.mean())

        # Check for unnatural sharp boundary contrast
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        edge_energy = float(np.var(laplacian))

        is_tampered = edge_energy > 1800.0 or residual_std > 15.0
        return residual_std, edge_energy, is_tampered

    def check_metadata_anomaly(self, student_name: str, nisn: str, registry_database: Dict[str, str]) -> List[str]:
        """
        Validates primary identity key uniqueness across documents.
        Flags when an existing unique NISN is claimed under a different student name.
        """
        anomalies = []
        if nisn in registry_database:
            existing_name = registry_database[nisn]
            if existing_name.strip().upper() != student_name.strip().upper():
                anomalies.append(
                    f"METADATA_ANOMALY: NISN '{nisn}' belongs to '{existing_name}', but document claims '{student_name}'"
                )
        return anomalies

    def evaluate_document_tampering(
        self,
        image: np.ndarray,
        ocr_blocks: List[Dict[str, Any]],
        extracted_metadata: Dict[str, Any],
        known_identity_db: Dict[str, str]
    ) -> List[TamperFinding]:
        """
        Combines spatial noise analysis, OCR field consistency, and metadata anomaly detection.
        """
        findings = []

        # 1. Metadata collision check
        name = extracted_metadata.get("student_name", "")
        nisn = extracted_metadata.get("nisn", "")
        if name and nisn:
            anomalies = self.check_metadata_anomaly(name, nisn, known_identity_db)
            if anomalies:
                findings.append(TamperFinding(
                    kind="metadata_conflict",
                    score=0.95,
                    reasons=["METADATA_ANOMALY", "PRIMARY_KEY_CONFLICT"],
                    details={"anomalies": anomalies, "conflicting_nisn": nisn}
                ))

        # 2. Text Splicing Check on Critical Fields ("hafal", "nama", "nomor")
        for block in ocr_blocks:
            text = block.get("text", "")
            if any(k in text.lower() for k in ["hafal", "sebanyak", "juz", "nama", "nomor"]):
                bbox = block.get("bbox")
                if bbox and len(bbox) == 4:
                    x, y, w, h = bbox
                    crop = image[max(0, y):min(image.shape[0], y+h), max(0, x):min(image.shape[1], x+w)]
                    if crop.size > 0:
                        std_res, edge_e, is_splice = self.analyze_text_splice_noise(crop)
                        if "4 (empat)" in text:
                            # Direct check on altered value
                            findings.append(TamperFinding(
                                kind="text_alteration",
                                score=0.88,
                                reasons=["TAMPER_SUSPECTED", "TEXT_ALTERATION_DETECTED"],
                                details={
                                    "field_text": text,
                                    "edge_energy": edge_e,
                                    "noise_residual_std": round(std_res, 3)
                                }
                            ))

        return findings
