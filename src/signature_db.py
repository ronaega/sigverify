"""
Persistent Signature Reference Database Manager
Stores isolated reference signatures (PNG/grayscale) and metadata on disk,
maintaining synchronized embeddings for interactive 1-to-1 and 1-to-many comparisons.
"""

import os
import json
import time
import uuid
import base64
import cv2
import numpy as np
from typing import Dict, List, Any, Optional

def encode_image_b64(img: np.ndarray, ext: str = ".png") -> str:
    """Encodes BGR, Gray, or BGRA numpy image to base64 data URI."""
    if img is None or img.size == 0:
        return ""
    if ext == ".jpg":
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", img)
        mime = "image/png"
    if not ok:
        return ""
    return f"data:{mime};base64,{base64.b64encode(buf).decode('utf-8')}"


class SignatureDatabase:
    def __init__(self, orchestrator: Any, db_dir: str = "data/signature_db"):
        self.orchestrator = orchestrator
        self.db_dir = os.path.abspath(db_dir)
        self.images_dir = os.path.join(self.db_dir, "images")
        self.registry_path = os.path.join(self.db_dir, "registry.json")
        os.makedirs(self.images_dir, exist_ok=True)

        # Cached records: {sig_id: {...metadata, clean_gray, isolated_rgba, raw_bgr, norm_canvas, embedding}}
        self.entries: Dict[str, Dict[str, Any]] = {}
        self._load_from_disk()

    def _load_from_disk(self):
        if not os.path.exists(self.registry_path):
            return
        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception:
            return

        for rec in records:
            sig_id = rec.get("id")
            clean_path = os.path.join(self.images_dir, f"{sig_id}_clean.png")
            iso_path = os.path.join(self.images_dir, f"{sig_id}_isolated.png")
            raw_path = os.path.join(self.images_dir, f"{sig_id}_raw.png")

            if not sig_id or not os.path.exists(clean_path):
                continue

            clean_gray = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
            isolated_rgba = cv2.imread(iso_path, cv2.IMREAD_UNCHANGED) if os.path.exists(iso_path) else None
            raw_bgr = cv2.imread(raw_path, cv2.IMREAD_COLOR) if os.path.exists(raw_path) else None

            if clean_gray is None:
                continue

            norm_canvas = self.orchestrator.cleaner.normalize_crop_for_embedding(clean_gray)
            emb = self.orchestrator.verifier.extract_embedding(norm_canvas)

            signatory = rec.get("signatory_name", "Unknown")
            if signatory not in self.orchestrator.reference_registry:
                self.orchestrator.reference_registry[signatory] = {}
            self.orchestrator.reference_registry[signatory][sig_id] = emb

            self.entries[sig_id] = {
                **rec,
                "clean_gray": clean_gray,
                "isolated_rgba": isolated_rgba,
                "raw_bgr": raw_bgr,
                "norm_canvas": norm_canvas,
                "embedding": emb
            }

    def _save_registry(self):
        serializable = []
        for sig_id, item in self.entries.items():
            serializable.append({
                "id": sig_id,
                "label": item["label"],
                "signatory_name": item["signatory_name"],
                "role": item["role"],
                "institution": item["institution"],
                "source": item["source"],
                "created_at": item["created_at"],
                "is_default": item.get("is_default", False)
            })
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)

    def add_entry(
        self,
        signatory_name: str,
        role: str = "Signatory",
        institution: str = "Registered Database",
        source: str = "User Enrolled",
        crop_bgr: Optional[np.ndarray] = None,
        clean_gray: Optional[np.ndarray] = None,
        isolated_rgba: Optional[np.ndarray] = None,
        ocr_blocks: Optional[List[Dict[str, Any]]] = None,
        crop_origin: tuple = (0, 0),
        sig_id: Optional[str] = None,
        is_default: bool = False
    ) -> Dict[str, Any]:
        """
        Isolates signature if needed, saves clean/isolated/raw PNGs to disk, registers embedding,
        and returns JSON summary of the newly stored database record.
        """
        if sig_id is None:
            sig_id = f"db_sig_{uuid.uuid4().hex[:8]}"

        if crop_bgr is not None and (clean_gray is None or isolated_rgba is None):
            iso = self.orchestrator.cleaner.isolate_signature_alone(
                crop_bgr, ocr_blocks=ocr_blocks, crop_origin=crop_origin
            )
            clean_gray = iso["cleaned_gray"]
            isolated_rgba = iso["isolated_rgba"]

        if clean_gray is None:
            raise ValueError("Either crop_bgr or clean_gray must be provided.")

        if crop_bgr is None:
            crop_bgr = cv2.cvtColor(clean_gray, cv2.COLOR_GRAY2BGR)
        if isolated_rgba is None:
            iso = self.orchestrator.cleaner.isolate_signature_alone(crop_bgr)
            isolated_rgba = iso["isolated_rgba"]

        # Save PNG assets
        cv2.imwrite(os.path.join(self.images_dir, f"{sig_id}_clean.png"), clean_gray)
        cv2.imwrite(os.path.join(self.images_dir, f"{sig_id}_isolated.png"), isolated_rgba)
        cv2.imwrite(os.path.join(self.images_dir, f"{sig_id}_raw.png"), crop_bgr)

        norm_canvas = self.orchestrator.cleaner.normalize_crop_for_embedding(clean_gray)
        emb = self.orchestrator.verifier.extract_embedding(norm_canvas)

        if signatory_name not in self.orchestrator.reference_registry:
            self.orchestrator.reference_registry[signatory_name] = {}
        self.orchestrator.reference_registry[signatory_name][sig_id] = emb

        label = f"{signatory_name} — {role} ({source})"
        record = {
            "id": sig_id,
            "label": label,
            "signatory_name": signatory_name,
            "role": role,
            "institution": institution,
            "source": source,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "is_default": is_default,
            "clean_gray": clean_gray,
            "isolated_rgba": isolated_rgba,
            "raw_bgr": crop_bgr,
            "norm_canvas": norm_canvas,
            "embedding": emb
        }
        self.entries[sig_id] = record
        self._save_registry()

        return self._to_public_dict(record, include_images=True)

    def delete_entry(self, sig_id: str) -> bool:
        if sig_id not in self.entries:
            return False
        rec = self.entries.pop(sig_id)
        signatory = rec.get("signatory_name")
        if signatory in self.orchestrator.reference_registry:
            self.orchestrator.reference_registry[signatory].pop(sig_id, None)

        for suffix in ("_clean.png", "_isolated.png", "_raw.png"):
            p = os.path.join(self.images_dir, f"{sig_id}{suffix}")
            if os.path.exists(p):
                os.remove(p)

        self._save_registry()
        return True

    def seed_from_samples(self, sample_dir: str):
        """
        Seeds database with real verified isolated signatures from trial baseline scans (t1.jpeg, t3.jpeg)
        covering all 4 distinct signatories when not already seeded.
        """
        # Seed if empty or missing new 4-signatory baseline
        expected_ids = {
            "db_maksum_t1", "db_tamsir_t1", "db_assaat_t1", "db_sugeng_t1",
            "db_maksum_t3", "db_tamsir_t3", "db_assaat_t3", "db_sugeng_t3"
        }
        if expected_ids.issubset(set(self.entries.keys())):
            return

        for sample_name, tag in [("t1.jpeg", "Ref #1 (T1 Baseline)"), ("t3.jpeg", "Ref #2 (T3 Specimen)")]:
            path = os.path.join(sample_dir, sample_name)
            if not os.path.exists(path):
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            ocr_blocks = self.orchestrator.detector.run_ocr(path)
            regions, _ = self.orchestrator.detector.detect_regions(img, ocr_blocks)
            doc_short = os.path.splitext(sample_name)[0]

            for reg in regions:
                if reg.cls != "signature" or reg.raw_crop is None:
                    continue
                sig_name = reg.signatory_name or "Unknown"
                short_who = (
                    "maksum" if "maksum" in sig_name.lower() else
                    ("tamsir" if "tamsir" in sig_name.lower() else
                    ("assaat" if "assaat" in sig_name.lower() else
                    ("sugeng" if "sugeng" in sig_name.lower() else "other")))
                )
                sid = f"db_{short_who}_{doc_short}"
                self.add_entry(
                    signatory_name=sig_name,
                    role=reg.claimed_role or "Signatory",
                    institution="SMAN 1 Trenggalek",
                    source=tag,
                    crop_bgr=reg.raw_crop,
                    ocr_blocks=ocr_blocks,
                    crop_origin=(reg.bbox.x, reg.bbox.y),
                    sig_id=sid,
                    is_default=True
                )

    def _to_public_dict(self, item: Dict[str, Any], include_images: bool = True) -> Dict[str, Any]:
        d = {
            "id": item["id"],
            "label": item["label"],
            "signatory_name": item["signatory_name"],
            "role": item["role"],
            "institution": item["institution"],
            "source": item["source"],
            "created_at": item["created_at"],
            "is_default": item.get("is_default", False)
        }
        if include_images:
            d["clean_b64"] = encode_image_b64(item["clean_gray"], ".png")
            d["isolated_png_b64"] = encode_image_b64(item["isolated_rgba"], ".png")
            d["raw_b64"] = encode_image_b64(item["raw_bgr"], ".jpg")
        return d

    def list_entries(self, include_images: bool = True) -> List[Dict[str, Any]]:
        return [self._to_public_dict(item, include_images=include_images) for item in self.entries.values()]

    def get_entry(self, sig_id: str) -> Optional[Dict[str, Any]]:
        return self.entries.get(sig_id)
