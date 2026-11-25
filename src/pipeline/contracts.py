"""
Modular M1-M9 Pipeline Implementation for Signature Detection, Verification & Document Forensics.

Architecture:
- M1: Region Detector (Signatures, Stamps, Printed Text, Photos, Initials)
- M2: Field Locator (Anchor and Layout mapping for signatories and identity fields)
- M3: Field Status Classifier (signed, missing_signature, wrong_mark_type)
- M4: Crop Cleaner & Stroke Unmixer (isolates dark signature ink from background lines & colored stamps)
- M5: Signature Embedder (Deep metric-learning feature vector extraction)
- M6: Verification Scorer (Calibrated similarity score against registered reference specimens)
- M7: Duplicate & Copy-Paste Detector (Sub-pixel ECC registration & masked correlation)
- M8: Tampering & Document Forensics (Container checks, text splicing, noise residual & metadata contradiction)
- M9: Decision Engine & Reason Codes (Deterministic policy producing PASS / REVIEW / FAIL)
"""

import os
import cv2
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
import json
from rapidocr_onnxruntime import RapidOCR

# ==========================================
# Data Contracts & Spec Structures
# ==========================================

@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int

    def to_list(self) -> List[int]:
        return [self.x, self.y, self.w, self.h]

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.h, self.x : self.x + self.w]

@dataclass
class DetectedRegion:
    region_id: str
    cls: str  # signature, stamp_seal, printed_text, photo_frame, initials
    bbox: BoundingBox
    confidence: float
    raw_crop: Optional[np.ndarray] = None
    clean_crop: Optional[np.ndarray] = None
    claimed_role: Optional[str] = None
    signatory_name: Optional[str] = None

@dataclass
class ExpectedField:
    field_id: str
    role: str
    expected_signatory: str
    anchor_bbox: BoundingBox
    status: str = "empty"  # signed, missing_signature, wrong_mark_type
    matched_region_id: Optional[str] = None

@dataclass
class VerificationResult:
    score: float
    band: str  # PASS, REVIEW, FAIL
    references_used: int
    nearest_reference_id: str
    cosine_distance: float

@dataclass
class DuplicateResult:
    score: float
    matched_document_id: Optional[str]
    is_copy_suspected: bool

@dataclass
class TamperFinding:
    kind: str
    score: float
    reasons: List[str]
    details: Dict[str, Any] = field(default_factory=dict)

@dataclass
class PipelineDocumentResult:
    document_id: str
    file_path: str
    verdict: str  # PASS, REVIEW, FAIL
    reason_codes: List[str]
    extracted_metadata: Dict[str, Any]
    expected_fields: List[ExpectedField]
    regions: List[DetectedRegion]
    verifications: Dict[str, VerificationResult]
    duplicates: Dict[str, DuplicateResult]
    tamper_findings: List[TamperFinding]
