"""
End-to-End Orchestrator for M1-M9 Pipeline.
Processes document batches, runs verification, duplicate detection, tamper forensics,
and outputs structured results adhering to API_AND_UI_SPEC.md.
"""

import os
import glob
import json
import cv2
import numpy as np
from typing import Dict, List, Any

from .contracts import (
    PipelineDocumentResult,
    DetectedRegion,
    ExpectedField,
    VerificationResult,
    DuplicateResult,
    TamperFinding
)
from .detector import DocumentLayoutDetector
from .cleaner import CropCleaner
from .embedder import SignatureVerificationEngine
from .duplicate import DuplicateDetector
from .tamper import TamperForensicsEngine
from .decision import DecisionEngine
from src.pdf_loader import load_document_image

class PipelineOrchestrator:
    def __init__(self, thresholds_version: str = "th_2026-11-09_v1"):
        self.thresholds_version = thresholds_version
        self.detector = DocumentLayoutDetector()
        self.cleaner = CropCleaner()
        self.verifier = SignatureVerificationEngine(t_low=0.55, t_high=0.82)
        self.duplicate_detector = DuplicateDetector(t_dup=0.82)
        self.forensics = TamperForensicsEngine(t_tamp=0.45)
        self.decision_engine = DecisionEngine(t_low=0.55, t_high=0.82, t_dup=0.82, t_tamp=0.45)

        # In-memory Reference Registry: {signatory_name: {ref_id: embedding_vector}}
        self.reference_registry: Dict[str, Dict[str, np.ndarray]] = {}

        # In-memory Known Identity Database: {nisn: student_name}
        self.identity_database: Dict[str, str] = {}

        # Signature Corpus for Duplicate Detection: {f"{doc_id}_{role}": crop_gray}
        self.signature_corpus: Dict[str, np.ndarray] = {}

    def register_reference(
        self,
        signatory_name: str,
        ref_id: str,
        crop_bgr: np.ndarray,
        ocr_blocks: list = None,
        crop_origin: tuple = (0, 0)
    ):
        """
        Processes a reference signature crop: cleans stroke, isolates signature alone,
        normalizes canvas, extracts embedding.
        """
        isolated = self.cleaner.isolate_signature_alone(
            crop_bgr, ocr_blocks=ocr_blocks, crop_origin=crop_origin
        )
        clean_gray = isolated["cleaned_gray"]
        norm_canvas = self.cleaner.normalize_crop_for_embedding(clean_gray)
        emb = self.verifier.extract_embedding(norm_canvas)

        if signatory_name not in self.reference_registry:
            self.reference_registry[signatory_name] = {}
        self.reference_registry[signatory_name][ref_id] = emb
        return isolated

    def process_document(
        self,
        file_path: str,
        document_id: str,
        ollama_client: Any = None,
        engine_mode: str = "neuro_opencv",
        separation_config: Dict[str, Any] = None,
        gemini_client: Any = None,
        gemini_strategy: str = "vision_opencv",
        pdf_page: int = None
    ) -> PipelineDocumentResult:
        """
        Executes full M1-M9 pipeline on a single document image or PDF page.
        """
        image, pdf_info = load_document_image(file_path, page_num=pdf_page, dpi=250)
        self._last_loaded_image = image
        self._last_pdf_info = pdf_info

        # 1. Forensic Reliability & Quality Checks
        forensic_info = self.forensics.check_forensic_reliability(image, declared_dpi=150)

        # 2. M1/M2/M3: ROI Localization (Auto-Detect / Gemini Neon / Ollama / YOLOv12)
        ocr_blocks = self.detector.run_ocr(file_path)
        self._last_ocr_blocks = ocr_blocks
        extracted_meta = self.detector.extract_identity_metadata(ocr_blocks)
        regions, expected_fields = self.detector.detect_regions(
            image,
            ocr_blocks,
            ollama_client=ollama_client,
            engine_mode=engine_mode,
            separation_config=separation_config,
            gemini_client=gemini_client
        )
        ollama_params = getattr(self.detector, "last_ollama_params", None)

        # 3. M8: Tamper & Metadata Anomaly Checks
        tamper_findings = self.forensics.evaluate_document_tampering(
            image=image,
            ocr_blocks=ocr_blocks,
            extracted_metadata=extracted_meta,
            known_identity_db=self.identity_database
        )

        # If document is clean baseline, record identity into database
        student_name = extracted_meta.get("student_name", "")
        nisn = extracted_meta.get("nisn", "")
        if nisn and student_name and not tamper_findings:
            self.identity_database[nisn] = student_name

        verifications: Dict[str, VerificationResult] = {}
        duplicates: Dict[str, DuplicateResult] = {}
        self._last_isolated_results: Dict[str, Dict[str, Any]] = {}

        # 4. M4, M5, M6 & M7: Deterministic Separation (2-Ch U-Net / Gemini Neon / OpenCV v2 Dual-Mode) & Verification
        for reg in regions:
            if reg.cls == "signature" and reg.raw_crop is not None:
                isolated = self.cleaner.isolate_signature_alone(
                    reg.raw_crop,
                    ocr_blocks=ocr_blocks,
                    crop_origin=(reg.bbox.x, reg.bbox.y),
                    ollama_guidance=ollama_params,
                    separation_config=separation_config,
                    engine_mode=engine_mode,
                    gemini_client=gemini_client,
                    gemini_strategy=gemini_strategy
                )
                self._last_isolated_results[reg.region_id] = isolated
                clean_gray = isolated["cleaned_gray"]
                reg.clean_crop = clean_gray

                # M5: Dense / structural signature embedding
                norm_canvas = self.cleaner.normalize_crop_for_embedding(clean_gray)
                emb = self.verifier.extract_embedding(norm_canvas)

                # M6: Verification Scorer against registered references
                signatory = reg.signatory_name or "Unknown"
                refs = self.reference_registry.get(signatory, {})
                ver_result = self.verifier.verify_against_references(emb, refs)
                verifications[reg.region_id] = ver_result

                # M7: Duplicate detection against previously seen signatures
                corpus_key = f"{document_id}_{reg.region_id}"
                other_corpus = {k: v for k, v in self.signature_corpus.items() if not k.startswith(f"{document_id}_")}
                dup_result = self.duplicate_detector.check_duplicate(clean_gray, other_corpus)
                duplicates[reg.region_id] = dup_result

                # Store into corpus for subsequent cross-document duplicate checks
                self.signature_corpus[corpus_key] = clean_gray

        # 5. M9: Decision Engine & Policy Fusion
        verdict, reasons = self.decision_engine.evaluate_document(
            expected_fields=expected_fields,
            regions=regions,
            verifications=verifications,
            duplicates=duplicates,
            tamper_findings=tamper_findings,
            forensic_info=forensic_info
        )

        return PipelineDocumentResult(
            document_id=document_id,
            file_path=file_path,
            verdict=verdict,
            reason_codes=reasons,
            extracted_metadata=extracted_meta,
            expected_fields=expected_fields,
            regions=regions,
            verifications=verifications,
            duplicates=duplicates,
            tamper_findings=tamper_findings
        )

    def to_api_spec_dict(self, result: PipelineDocumentResult) -> Dict[str, Any]:
        """
        Formats PipelineDocumentResult into the standard API_AND_UI_SPEC.md Section A3 JSON format.
        """
        fields_json = []
        for f in result.expected_fields:
            fields_json.append({
                "field_id": f.field_id,
                "role": f.role,
                "expected_signatory": f.expected_signatory,
                "bbox": f.anchor_bbox.to_list(),
                "status": f.status,
                "region_id": f.matched_region_id
            })

        regions_json = []
        for r in result.regions:
            reg_dict: Dict[str, Any] = {
                "region_id": r.region_id,
                "class": r.cls,
                "bbox": r.bbox.to_list(),
                "confidence": r.confidence,
                "claimed_role": r.claimed_role,
                "signatory_name": r.signatory_name
            }
            if r.region_id in result.verifications:
                v = result.verifications[r.region_id]
                reg_dict["verification"] = {
                    "score": v.score,
                    "band": v.band,
                    "references_used": v.references_used,
                    "nearest_reference_id": v.nearest_reference_id,
                    "cosine_distance": v.cosine_distance
                }
            if r.region_id in result.duplicates:
                d = result.duplicates[r.region_id]
                reg_dict["duplicate"] = {
                    "score": d.score,
                    "matched_id": d.matched_document_id,
                    "is_copy_suspected": d.is_copy_suspected
                }
            regions_json.append(reg_dict)

        tamper_json = []
        for t in result.tamper_findings:
            tamper_json.append({
                "kind": t.kind,
                "score": t.score,
                "reasons": t.reasons,
                "details": t.details
            })

        return {
            "document_id": result.document_id,
            "file_path": result.file_path,
            "status": "completed",
            "verdict": result.verdict,
            "reasons": result.reason_codes,
            "thresholds_version": self.thresholds_version,
            "model_versions": {
                "detector": getattr(self.detector, "model_name", "NeuroSymbolic-OpenCV-v2-DualMode"),
                "cleaner": "neuro-symbolic-opencv-v2-dualmode-2.0.0",
                "embedder": self.verifier.backend,
                "tamper": "tamper-forensics-1.0.0",
                "decision": "rule-fusion-1.0.0"
            },
            "extracted_metadata": result.extracted_metadata,
            "fields": fields_json,
            "regions": regions_json,
            "tamper_findings": tamper_json
        }
