"""
Neuro-Symbolic OpenCV, 2-Channel U-Net & YOLOv12 ROI Detector
Lazy-loads `ultralytics` and `supervision` only when `engine_mode == "yolo_segformer"`
so default startup completes in a few seconds instead of waiting on heavy cold imports.
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from .contracts import BoundingBox, DetectedRegion, ExpectedField
from .cleaner import CropCleaner
from separate_signature_stamp import auto_detect_roi


DEFAULT_YOLO_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "stamp_signature_yolo12s.pt")
)


class DocumentLayoutDetector:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or DEFAULT_YOLO_MODEL_PATH
        self.model = None
        self.model_name = "NeuroSymbolic-OpenCV-v2-DualMode"
        self.cleaner = CropCleaner()
        self.last_annotated_image: Optional[np.ndarray] = None
        self.last_ollama_status: str = ""
        self.last_ollama_params: Optional[Dict[str, Any]] = None
        self._sv = None
        self.box_annotator = None
        self.label_annotator = None

    def load_model(self):
        if self.model is not None:
            return self.model
        if not os.path.exists(self.model_path):
            return None
        try:
            from ultralytics import YOLO
            import supervision as sv
            self._sv = sv
            self.box_annotator = sv.BoxAnnotator()
            self.label_annotator = sv.LabelAnnotator()
            self.model = YOLO(self.model_path)
        except ImportError:
            return None
        return self.model

    def run_ocr(self, image_path: str) -> List[Dict[str, Any]]:
        return []

    def extract_identity_metadata(self, ocr_blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "document_number": "",
            "student_name": "",
            "nis": "",
            "nisn": "",
            "juz_memorized": "",
            "date": ""
        }

    def detect_regions(
        self,
        image: np.ndarray,
        ocr_blocks: Optional[List[Dict[str, Any]]] = None,
        ollama_client: Any = None,
        engine_mode: str = "neuro_opencv",
        separation_config: Optional[Dict[str, Any]] = None,
        gemini_client: Any = None
    ) -> Tuple[List[DetectedRegion], List[ExpectedField]]:
        """
        Locates the signature & stamp ROI using:
          - User/Gemini/Ollama `roi_norm` when provided, or v2 `auto_detect_roi(image)` (Color & Monochrome)
          - Or `YOLOv12` (`best.pt`) when `engine_mode == "yolo_segformer"`.
        """
        h, w = image.shape[:2]
        regions: List[DetectedRegion] = []
        expected_fields: List[ExpectedField] = []
        self.last_ollama_status = ""
        self.last_ollama_params = None

        # 1. If Gemini Neon or Ollama mode is active, request JSON parameterization / routing plan
        if engine_mode == "gemini_neon" and gemini_client is not None:
            llm_params = gemini_client.parameterize_separation_with_gemini(image)
            self.last_ollama_params = llm_params
            self.last_ollama_status = llm_params.get("reasoning") or llm_params.get("message") or ""
            self.model_name = f"Gemini-Neon-{llm_params.get('model', getattr(gemini_client, 'model', 'gemini-4-neon'))}"
        elif ollama_client is not None:
            self.model_name = f"Orchestrator-Ollama-{getattr(ollama_client, 'model', 'qwen3.8:27b')}"
            llm_params = ollama_client.parameterize_separation_with_ollama(image)
            self.last_ollama_params = llm_params
            self.last_ollama_status = llm_params.get("reasoning") or llm_params.get("notes") or llm_params.get("message") or ""
        elif engine_mode == "unet":
            self.model_name = "PyTorch-2Ch-UNet"
        elif engine_mode == "yolo_segformer":
            self.model_name = "YOLOv12s-ROI-v2DualMode"
        else:
            self.model_name = "NeuroSymbolic-OpenCV-v2-DualMode"

        # 2. If user explicitly selected YOLOv12 detector mode
        if engine_mode == "yolo_segformer" and ollama_client is None:
            self.load_model()
            if self.model is not None and self._sv is not None:
                sv = self._sv
                results = self.model(image, verbose=False)[0]
                detections = sv.Detections.from_ultralytics(results).with_nms()
                if len(detections.xyxy) == 0:
                    results = self.model(image, conf=0.05, verbose=False)[0]
                    detections = sv.Detections.from_ultralytics(results).with_nms()

                annotated_image = image.copy()
                annotated_image = self.box_annotator.annotate(scene=annotated_image, detections=detections)
                annotated_image = self.label_annotator.annotate(scene=annotated_image, detections=detections)
                self.last_annotated_image = annotated_image

                class_names = getattr(results, "names", {}) or {}
                for i, (x_min, y_min, x_max, y_max) in enumerate(detections.xyxy):
                    x1, y1 = max(0, int(x_min)), max(0, int(y_min))
                    x2, y2 = min(w, int(x_max)), min(h, int(y_max))
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 10 or bh < 10:
                        continue
                    conf = float(detections.confidence[i]) if detections.confidence is not None and len(detections.confidence) > i else 0.90
                    cls_id = int(detections.class_id[i]) if detections.class_id is not None and len(detections.class_id) > i else 0
                    cls_label = class_names.get(cls_id, "stamp_signature")
                    reg_id = f"object_{i}"
                    role = f"YOLO ROI #{i} ({cls_label})"
                    ab = BoundingBox(x=x1, y=y1, w=bw, h=bh)
                    expected_fields.append(ExpectedField(
                        field_id=reg_id,
                        role=role,
                        expected_signatory=f"object_{i}.png",
                        anchor_bbox=ab,
                        status="signed",
                        matched_region_id=reg_id
                    ))
                    regions.append(DetectedRegion(
                        region_id=reg_id,
                        cls="signature",
                        bbox=ab,
                        confidence=conf,
                        raw_crop=image[y1:y2, x1:x2],
                        claimed_role=role,
                        signatory_name=f"object_{i}.png"
                    ))
                if regions:
                    return regions, expected_fields

        # 3. Primary Guide Pipeline: user `roi_norm` > Ollama `roi_norm` > v2 `auto_detect_roi(image)`
        x1, y1, x2, y2 = None, None, None, None
        rn_candidate = None
        if separation_config and isinstance(separation_config.get("roi_norm"), (list, tuple)):
            rn_candidate = separation_config["roi_norm"]
        elif self.last_ollama_params and isinstance(self.last_ollama_params.get("roi_norm"), (list, tuple)):
            rn_candidate = self.last_ollama_params["roi_norm"]

        if rn_candidate is not None and len(rn_candidate) == 4:
            try:
                rx1, ry1, rx2, ry2 = [float(v) for v in rn_candidate]
                sc = 1.0 if max(rx1, ry1, rx2, ry2) <= 1.05 else 1000.0
                cx1 = max(0, min(w - 1, int((rx1 / sc) * w)))
                cy1 = max(0, min(h - 1, int((ry1 / sc) * h)))
                cx2 = max(cx1 + 20, min(w, int((rx2 / sc) * w)))
                cy2 = max(cy1 + 20, min(h, int((ry2 / sc) * h)))
                if (cx2 - cx1) >= 30 and (cy2 - cy1) >= 30:
                    x1, y1, x2, y2 = cx1, cy1, cx2, cy2
            except Exception:
                pass

        if x1 is None:
            x1, y1, x2, y2 = auto_detect_roi(image)

        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        roi_crop = image[y1:y2, x1:x2]
        ab = BoundingBox(x=x1, y=y1, w=bw, h=bh)

        annotated_image = image.copy()
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (16, 185, 129), 3)
        cv2.putText(
            annotated_image,
            f"Signature & Stamp ROI ({x1},{y1})->({x2},{y2})",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (16, 185, 129),
            2,
            cv2.LINE_AA
        )
        self.last_annotated_image = annotated_image

        reg_id = "roi_0"
        role = "Signature & Stamp ROI"
        expected_fields.append(ExpectedField(
            field_id=reg_id,
            role=role,
            expected_signatory=f"ROI ({x1}, {y1}) -> ({x2}, {y2})",
            anchor_bbox=ab,
            status="signed",
            matched_region_id=reg_id
        ))
        regions.append(DetectedRegion(
            region_id=reg_id,
            cls="signature",
            bbox=ab,
            confidence=0.98,
            raw_crop=roi_crop,
            claimed_role=role,
            signatory_name=f"ROI [{x1}, {y1}, {x2}, {y2}]"
        ))

        return regions, expected_fields
