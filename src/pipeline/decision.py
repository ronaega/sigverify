"""
M9: Deterministic Decision Engine & Policy Fusion
Enforces the audited, rule-based decision table specified in PRD.md Section 7 and API_AND_UI_SPEC.md.
Produces unambiguous verdicts (PASS, REVIEW, FAIL) accompanied by transparent reason codes.
"""

from typing import List, Dict, Any, Tuple, Optional
from .contracts import (
    ExpectedField,
    DetectedRegion,
    VerificationResult,
    DuplicateResult,
    TamperFinding
)

class DecisionEngine:
    def __init__(self, t_low: float = 0.55, t_high: float = 0.82, t_dup: float = 0.82, t_tamp: float = 0.45):
        self.t_low = t_low
        self.t_high = t_high
        self.t_dup = t_dup
        self.t_tamp = t_tamp

    def evaluate_signature_verdict(
        self,
        verification: Optional[VerificationResult],
        duplicate: Optional[DuplicateResult]
    ) -> Tuple[str, List[str]]:
        """
        Computes verdict and reason codes for an individual signature region.
        """
        reasons = []
        if verification is None or verification.references_used == 0:
            return "REVIEW", ["NO_REFERENCES"]

        if verification.references_used < 2:
            reasons.append("INSUFFICIENT_REFERENCES")

        # Duplicate / Copy check
        if duplicate and duplicate.is_copy_suspected:
            reasons.append("COPY_SUSPECTED")

        # Verification Score check
        s_ver = verification.score
        if s_ver <= self.t_low:
            reasons.append("LOW_SIMILARITY")
            verdict = "FAIL"
        elif s_ver < self.t_high:
            reasons.append("BORDERLINE_SIMILARITY")
            verdict = "REVIEW"
        else:
            verdict = "PASS"

        if reasons and verdict == "PASS":
            verdict = "REVIEW"

        return verdict, reasons

    def evaluate_document(
        self,
        expected_fields: List[ExpectedField],
        regions: List[DetectedRegion],
        verifications: Dict[str, VerificationResult],
        duplicates: Dict[str, DuplicateResult],
        tamper_findings: List[TamperFinding],
        forensic_info: Dict[str, Any]
    ) -> Tuple[str, List[str]]:
        """
        Fuses all component signals into the final document-level verdict.
        Rule: The document verdict is the most severe of all its sub-checks (FAIL > REVIEW > PASS).
        """
        document_reasons = []

        # 1. Expected Field Checks (Missing signature / wrong mark)
        for field in expected_fields:
            if field.status == "MISSING_SIGNATURE":
                document_reasons.append(f"MISSING_SIGNATURE_{field.field_id.upper()}")
            elif field.status == "WRONG_MARK_TYPE":
                document_reasons.append(f"WRONG_MARK_TYPE_{field.field_id.upper()}")

        # 2. Tampering & Metadata Anomalies
        for tf in tamper_findings:
            if tf.score >= self.t_tamp:
                for r in tf.reasons:
                    if r not in document_reasons:
                        document_reasons.append(r)

        # 3. Scan Quality Warnings
        for flag in forensic_info.get("flags", []):
            if flag not in document_reasons:
                document_reasons.append(flag)

        # 4. Signature Verification & Duplicate Checks
        signature_verdicts = []
        for reg_id, ver in verifications.items():
            dup = duplicates.get(reg_id)
            v_sig, r_sig = self.evaluate_signature_verdict(ver, dup)
            signature_verdicts.append(v_sig)
            for r in r_sig:
                if r not in document_reasons:
                    document_reasons.append(r)

        # Overall Document Severity Resolution
        if "FAIL" in signature_verdicts:
            final_verdict = "FAIL"
        elif any(r in document_reasons for r in [
            "TAMPER_SUSPECTED", "COPY_SUSPECTED", "METADATA_ANOMALY",
            "BORDERLINE_SIMILARITY", "LOW_RESOLUTION", "INSUFFICIENT_REFERENCES"
        ]) or any("MISSING_SIGNATURE" in r for r in document_reasons) or "REVIEW" in signature_verdicts:
            final_verdict = "REVIEW"
        else:
            final_verdict = "PASS"

        return final_verdict, document_reasons
