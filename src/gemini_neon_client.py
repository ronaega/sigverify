"""
Gemini Neon Client (`models/gemini-4-neon` + Gemini 3/Nano Banana fallback)
Connects to Google's Gemini API (`generativelanguage.googleapis.com/v1beta`) using an API key
loaded from `.env` (`GEMINI_NEON_API_KEY` / `GEMINI_API_KEY`) or provided per request.

Supports two execution strategies:
  1. `vision_opencv` (Default — Zero Hallucination):
     Sends the scanned document image to Gemini Neon to localize `roi_norm` and classify
     Dual-Mode v2 separation parameters (`mode`, `sig_is_lowest_purity`, `n_gmm_components`,
     `stamp_shape`, `max_glyph_height`, `remove_black_box`), then executes deterministic
     OpenCV v2 (`separate_signature_stamp.py`) for pixel-exact separation.
  2. `image_edit` (Native Image Editing via `responseModalities: ["TEXT", "IMAGE"]`):
     Crops the ROI and performs two native Gemini image-editing passes (signature only & stamp only)
     when using an image-generation capable model with active billing/quota.
"""

import os
import re
import json
import base64
import cv2
import numpy as np
import requests
from typing import Dict, Any, Optional, List, Tuple


DEFAULT_GEMINI_MODEL = "gemini-4-neon"
DEFAULT_FALLBACK_MODELS = ["gemini-3-flash-preview", "gemini-3.1-flash-lite"]
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

GEMINI_SEPARATION_PROMPT = """You are a deterministic Document Forensics & Computer Vision Engineer.
Analyze this scanned document containing an overlapping handwritten signature and company rubber stamp, and output ONLY a strict JSON object for our Dual-Mode OpenCV v2 separation pipeline.

FOLLOW THESE EXACT STEPS:
1. Localize the tight bounding box around the signature, rubber stamp, and enclosing signature box (with ~5% margin) as normalized coordinates `roi_norm`: [x_min, y_min, x_max, y_max] where each coordinate is a float between 0.0 and 1.0 (0.0 = left/top edge of page, 1.0 = right/bottom edge of page).
2. Classify `mode`:
   - "color" if the stamp and/or signature have visible blue, cyan, violet, red, or green ink.
   - "monochrome" if the scan is pure black-and-white / grayscale.
3. For color scans:
   - Set `n_gmm_components`: 3 (recommended when stamp has both solid logo/header and thinner text).
   - Set `sig_is_lowest_purity`: true if the pen ink is darker/navy/violet-black than a brighter cyan/royal-blue stamp; false if the pen is brighter blue than a faded stamp.
4. For monochrome scans:
   - Set `stamp_shape`: "circular" for round seals/rings, "rectangular" for boxy text stamps, or "auto".
   - Set `max_glyph_height`: 10 (typical printed inner text row height at standard DPI).
5. Set `remove_black_box`: true if a printed black rectangular border or form label crosses the region.

Return ONLY valid JSON matching this schema:
{
  "roi_norm": [0.55, 0.78, 0.95, 0.96],
  "mode": "color",
  "remove_black_box": true,
  "n_gmm_components": 3,
  "sig_is_lowest_purity": true,
  "stamp_shape": "auto",
  "max_glyph_height": 10,
  "inpaint_intersections": true,
  "reasoning": "Brief physical description of the ink colors, stamp geometry, and overlap."
}"""


def _load_dotenv_file(env_path: Optional[str] = None) -> Dict[str, str]:
    """Minimal zero-dependency .env loader."""
    vals: Dict[str, str] = {}
    if env_path is None:
        env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
    if not os.path.exists(env_path):
        return vals
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    vals[k] = v
    except Exception:
        pass
    return vals


def _encode_bgr_jpeg_b64(image_bgr: np.ndarray, max_side: int = 1280) -> str:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        resized = cv2.resize(image_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        resized = image_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 10:
        return "***"
    return f"{key[:6]}...{key[-4:]}"


class GeminiNeonClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        env_vals = _load_dotenv_file()
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_NEON_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or env_vals.get("GEMINI_NEON_API_KEY")
            or env_vals.get("GEMINI_API_KEY")
            or ""
        )
        resolved_model = (
            model
            or os.environ.get("GEMINI_NEON_MODEL")
            or env_vals.get("GEMINI_NEON_MODEL")
            or DEFAULT_GEMINI_MODEL
        )
        self.api_key = resolved_key.strip()
        self.model = resolved_model.strip()

    def configure(self, api_key: Optional[str] = None, model: Optional[str] = None):
        if api_key is not None and api_key.strip():
            self.api_key = api_key.strip()
        if model is not None and model.strip():
            self.model = model.strip()

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    def ping(self, timeout: float = 10.0) -> Dict[str, Any]:
        """Verifies API key via GET /v1beta/models and returns available Gemini Neon / Image / Flash models."""
        if not self.api_key:
            return {
                "ok": False,
                "has_key": False,
                "key_hint": "",
                "active_model": self.model,
                "models": [],
                "message": "No Gemini Neon API key configured. Paste an API key or set GEMINI_NEON_API_KEY in .env.",
            }
        try:
            resp = requests.get(
                f"{GEMINI_API_BASE}/models?pageSize=200",
                headers={"x-goog-api-key": self.api_key},
                timeout=(5.0, timeout),
            )
            if resp.status_code != 200:
                err_msg = resp.text[:180]
                try:
                    err_msg = resp.json().get("error", {}).get("message", err_msg)[:180]
                except Exception:
                    pass
                return {
                    "ok": False,
                    "has_key": True,
                    "key_hint": _mask_key(self.api_key),
                    "active_model": self.model,
                    "models": [],
                    "message": f"Gemini API returned HTTP {resp.status_code}: {err_msg}",
                }

            all_models = resp.json().get("models", [])
            relevant = []
            for m in all_models:
                raw_name = m.get("name", "").replace("models/", "")
                if any(k in raw_name.lower() for k in ["neon", "banana", "image", "gemini-3", "gemini-4"]):
                    if "generateContent" in (m.get("supportedGenerationMethods") or []):
                        relevant.append(raw_name)

            has_target = self.model in relevant
            note = f"Verified key ({_mask_key(self.api_key)}) — {len(relevant)} Gemini vision/image models visible"
            if has_target:
                note += f" (includes {self.model})"
            return {
                "ok": True,
                "has_key": True,
                "key_hint": _mask_key(self.api_key),
                "active_model": self.model,
                "models": relevant,
                "message": note,
            }
        except Exception as e:
            return {
                "ok": False,
                "has_key": bool(self.api_key),
                "key_hint": _mask_key(self.api_key),
                "active_model": self.model,
                "models": [],
                "message": f"Error reaching Gemini API: {str(e)[:140]}",
            }

    def _call_generate_content(
        self,
        model_name: str,
        parts: List[Dict[str, Any]],
        generation_config: Optional[Dict[str, Any]] = None,
        timeout: float = 45.0,
    ) -> Tuple[int, Optional[Dict[str, Any]], str]:
        url = f"{GEMINI_API_BASE}/models/{model_name}:generateContent"
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
        }
        if generation_config:
            payload["generationConfig"] = generation_config
        try:
            resp = requests.post(url, headers=self._headers(), json=payload, timeout=(6.0, timeout))
            if resp.status_code == 200:
                return 200, resp.json(), ""
            err_msg = resp.text[:220]
            try:
                err_msg = resp.json().get("error", {}).get("message", err_msg)[:220]
            except Exception:
                pass
            return resp.status_code, None, err_msg
        except Exception as e:
            return 0, None, str(e)[:180]

    def parameterize_separation_with_gemini(
        self,
        image_bgr: np.ndarray,
        allow_model_fallback: bool = True,
        timeout: float = 45.0,
    ) -> Dict[str, Any]:
        """
        Calls Gemini Neon (`gemini-4-neon`, with optional automatic fallback to `gemini-3-flash-preview`
        on Free-Tier HTTP 429/503) to localize `roi_norm` and classify Dual-Mode v2 parameters.
        """
        if not self.api_key:
            return {
                "status": "no_key",
                "fallback": True,
                "model": self.model,
                "requested_model": self.model,
                "reasoning": "No Gemini Neon API key configured; ran deterministic OpenCV v2 auto-routing.",
            }

        img_b64 = _encode_bgr_jpeg_b64(image_bgr, max_side=1280)
        if not img_b64:
            return {"status": "error", "fallback": True, "model": self.model, "reasoning": "Image encoding failed."}

        parts = [
            {"text": GEMINI_SEPARATION_PROMPT},
            {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
        ]
        gen_cfg = {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "maxOutputTokens": 1024,
        }

        candidates = [self.model]
        if allow_model_fallback:
            for fm in DEFAULT_FALLBACK_MODELS:
                if fm not in candidates:
                    candidates.append(fm)

        errors: List[str] = []
        for idx, m_name in enumerate(candidates):
            code, data, err = self._call_generate_content(m_name, parts, gen_cfg, timeout=timeout)
            if code == 200 and data:
                cands = data.get("candidates") or []
                text_chunks = []
                if cands:
                    for p in (cands[0].get("content", {}).get("parts") or []):
                        if isinstance(p, dict) and p.get("text"):
                            text_chunks.append(p["text"])
                raw_text = "\n".join(text_chunks).strip()
                parsed = _extract_json_dict(raw_text)
                if parsed:
                    parsed["status"] = "ok"
                    parsed["fallback"] = (idx > 0)
                    parsed["requested_model"] = self.model
                    parsed["model"] = m_name
                    if idx > 0 and errors:
                        prefix = f"[{self.model} unavailable: {errors[0]} -> executed live via {m_name}] "
                        parsed["reasoning"] = prefix + str(parsed.get("reasoning") or "")
                    return parsed
                errors.append(f"{m_name}: non-JSON output")
            else:
                short_err = err.split("\n")[0][:120]
                errors.append(f"{m_name} (HTTP {code}): {short_err}")
                if not allow_model_fallback:
                    break

        return {
            "status": "quota_or_error",
            "fallback": True,
            "requested_model": self.model,
            "model": self.model,
            "reasoning": f"Gemini Neon API error ({' | '.join(errors[:2])}). Executed local Dual-Mode OpenCV v2 fallback.",
        }

    def edit_separate_roi_with_gemini(
        self,
        roi_bgr: np.ndarray,
        timeout: float = 55.0,
    ) -> Dict[str, Any]:
        """
        Native Gemini Image-Editing separation (2 passes with `responseModalities: ["TEXT", "IMAGE"]`):
          - Pass 1: Extract handwritten signature only on pure white background.
          - Pass 2: Extract company rubber stamp only on pure white background.
        Returns `{"ok": True, "sig_bgr": ..., "stamp_bgr": ..., "model": ...}` or `{"ok": False, "error": ...}`.
        """
        if not self.api_key:
            return {"ok": False, "error": "No Gemini Neon API key configured."}

        rh, rw = roi_bgr.shape[:2]
        img_b64 = _encode_bgr_jpeg_b64(roi_bgr, max_side=1024)
        if not img_b64:
            return {"ok": False, "error": "Failed to encode ROI."}

        def run_pass(prompt_text: str) -> Tuple[Optional[np.ndarray], str]:
            parts = [
                {"text": prompt_text},
                {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
            ]
            code, data, err = self._call_generate_content(
                self.model,
                parts,
                generation_config={"responseModalities": ["TEXT", "IMAGE"], "temperature": 0.1},
                timeout=timeout,
            )
            if code != 200 or not data:
                return None, f"{self.model} HTTP {code}: {err.split(chr(10))[0][:140]}"
            for cand in (data.get("candidates") or []):
                for p in (cand.get("content", {}).get("parts") or []):
                    inl = p.get("inlineData") or p.get("inline_data")
                    if inl and inl.get("data"):
                        raw = base64.b64decode(inl["data"])
                        arr = np.frombuffer(raw, dtype=np.uint8)
                        dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if dec is not None:
                            if dec.shape[:2] != (rh, rw):
                                dec = cv2.resize(dec, (rw, rh), interpolation=cv2.INTER_AREA)
                            return dec, ""
            return None, f"{self.model} returned HTTP 200 without image bytes (try Vision + OpenCV mode or an image-output model)."

        sig_bgr, err1 = run_pass(
            "Remove the company rubber stamp, black box borders, and printed form text completely. "
            "Keep ONLY the exact original handwritten pen signature on a pure white (#FFFFFF) background "
            "preserving its exact strokes, ink color, and position."
        )
        if sig_bgr is None:
            return {"ok": False, "error": err1, "model": self.model}

        stamp_bgr, err2 = run_pass(
            "Remove the handwritten pen signature, black box borders, and form labels completely. "
            "Keep ONLY the exact original company rubber stamp on a pure white (#FFFFFF) background "
            "without altering any letters, logos, or numbers."
        )
        if stamp_bgr is None:
            return {"ok": False, "error": err2, "model": self.model}

        return {"ok": True, "sig_bgr": sig_bgr, "stamp_bgr": stamp_bgr, "model": self.model}
