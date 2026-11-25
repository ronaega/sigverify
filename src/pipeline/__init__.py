# Package initializer
from .contracts import (
    BoundingBox,
    DetectedRegion,
    ExpectedField,
    VerificationResult,
    DuplicateResult,
    TamperFinding,
    PipelineDocumentResult
)
from .cleaner import CropCleaner
from .detector import DocumentLayoutDetector
from .embedder import SignatureVerificationEngine, DeepSignatureCNN
from .duplicate import DuplicateDetector
from .tamper import TamperForensicsEngine
from .decision import DecisionEngine
from .runner import PipelineOrchestrator

__all__ = [
    "BoundingBox",
    "DetectedRegion",
    "ExpectedField",
    "VerificationResult",
    "DuplicateResult",
    "TamperFinding",
    "PipelineDocumentResult",
    "CropCleaner",
    "DocumentLayoutDetector",
    "SignatureVerificationEngine",
    "DeepSignatureCNN",
    "DuplicateDetector",
    "TamperForensicsEngine",
    "DecisionEngine",
    "PipelineOrchestrator",
]
