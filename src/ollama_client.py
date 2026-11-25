"""
Ollama Local/Remote LLM Orchestrator Client implementing Section 5 of
`signature_and_stamp_separation_complete_guide.md` (and compatible with Dual-Mode OpenCV v2):
  - Routes each document to the right Python engine ("unet" | "opencv" | "diffusion"),
    estimates `roi_norm` and `scan_mode` ("color" | "monochrome" | "auto"), and provides
    optional OpenCV v2 parameters.
"""

import os
import re
import json
import base64
import cv2
import numpy as np
import requests
from typing import List, Dict, Any, Optional


def _load_env_value(key: str, default: str = "") -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == key:
                        return v.strip().strip('"').strip("'")
        except Exception:
            pass
    return default


DEFAULT_HOST = _load_env_value("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_TOKEN = _load_env_value("OLLAMA_TOKEN", "")
DEFAULT_MODEL = _load_env_value("OLLAMA_MODEL", "qwen3.8:27b")

NEURO_SYMBOLIC_SYSTEM_PROMPT = """You are a Document Forensics Pipeline Orchestrator.
NEVER attempt to redraw signatures or stamps yourself, and NEVER rely on raw HSV thresholds alone for overlapping blue-on-blue or monochrome scans.

Given a document description or cropped preview, output ONLY a JSON routing plan:
1. Estimate "roi_norm": [x1, y1, x2, y2] in [0.0, 1.0].
2. Select "engine":
   - "unet": Default for production accuracy, especially monochrome black-on-black overlaps or heavy stroke crossings where both layers must remain intact with zero text hallucination.
   - "opencv": Fast CPU path when signature and stamp have clear chromatic separation (blue vs. red, or distinct optical purity blue-on-blue).
   - "diffusion": ONLY when the user explicitly requests visual mockup cleanup and accepts the risk of altered text or strokes.
3. Return strict JSON:
{
  "engine": "unet",
  "roi_norm": [0.56, 0.78, 0.92, 0.92],
  "scan_mode": "monochrome",
  "mode": "auto",
  "remove_black_box": true,
  "n_gmm_components": 3,
  "sig_is_lowest_purity": true,
  "stamp_shape": "auto",
  "max_glyph_height": 10,
  "inpaint_intersections": true,
  "notes": "Concise reasoning for engine selection, scan_mode, and ROI bounds."
}"""


def _encode_bgr_to_raw_b64(image_bgr: np.ndarray, max_side: int = 1024) -> str:
    """Resizes image if larger than max_side and returns raw base64 JPEG string for Ollama `images` array."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        resized = cv2.resize(image_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        resized = image_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """Extracts JSON object from LLM text response."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


class OllamaForensicsClient:
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        token: str = DEFAULT_TOKEN,
        model: str = DEFAULT_MODEL
    ):
        self.configure(host=host, token=token, model=model)

    def configure(self, host: Optional[str] = None, token: Optional[str] = None, model: Optional[str] = None):
        if host:
            self.host = host.strip().rstrip("/")
        elif not hasattr(self, "host"):
            self.host = DEFAULT_HOST
        if token is not None and token.strip():
            self.token = token.strip()
        elif not hasattr(self, "token"):
            self.token = _load_env_value("OLLAMA_TOKEN", DEFAULT_TOKEN)
        if model:
            self.model = model.strip()
        elif not hasattr(self, "model"):
            self.model = DEFAULT_MODEL
        self.chat_url = f"{self.host}/api/chat"

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def ping(self, connect_timeout: float = 3.5) -> Dict[str, Any]:
        """Fast reachability & model list check against `{self.host}/api/tags`."""
        tags_url = f"{self.host}/api/tags"
        try:
            resp = requests.get(tags_url, headers=self._headers(), timeout=(connect_timeout, 6.0))
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name") for m in data.get("models", []) if m.get("name")]
                return {
                    "ok": True,
                    "host": self.host,
                    "active_model": self.model,
                    "models": models,
                    "message": f"Connected to {self.host} ({len(models)} models available)"
                }
            return {
                "ok": False,
                "host": self.host,
                "active_model": self.model,
                "models": [],
                "message": f"Ollama server responded with HTTP {resp.status_code}: {resp.text[:120]}"
            }
        except requests.exceptions.ConnectTimeout:
            return {
                "ok": False,
                "host": self.host,
                "active_model": self.model,
                "models": [],
                "message": f"Connection timed out reaching {self.host}. Check if the remote Ollama server is running or if its dynamic IP changed."
            }
        except requests.exceptions.ConnectionError:
            return {
                "ok": False,
                "host": self.host,
                "active_model": self.model,
                "models": [],
                "message": f"Connection refused by {self.host}. Ensure Ollama is running (`ollama serve`) and port 11434 is open."
            }
        except Exception as e:
            return {
                "ok": False,
                "host": self.host,
                "active_model": self.model,
                "models": [],
                "message": f"Could not reach {self.host}: {str(e)[:120]}"
            }

    def parameterize_separation_with_ollama(
        self,
        image_bgr: np.ndarray,
        timeout: int = 35
    ) -> Dict[str, Any]:
        """
        Implements Section 5 of `signature_and_stamp_separation_complete_guide.md`:
        Sends the scanned document to Ollama using the Pipeline Orchestrator prompt and returns
        the routing plan (`engine`, `roi_norm`, `scan_mode`, `notes`) + OpenCV v2 config keys.
        """
        ping_res = self.ping(connect_timeout=3.5)
        self._last_ping_ok = ping_res["ok"]
        if not ping_res["ok"]:
            return {
                "status": "offline",
                "fallback": True,
                "engine": "opencv",
                "model": self.model,
                "message": ping_res["message"],
                "reasoning": f"{ping_res['message']} Executed local separation pipeline with automatic routing."
            }

        img_b64 = _encode_bgr_to_raw_b64(image_bgr, max_side=1024)
        if not img_b64:
            return {"status": "error", "fallback": True, "engine": "opencv", "reasoning": "Failed to encode image for Ollama."}

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": NEURO_SYMBOLIC_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Inspect this scanned document, estimate roi_norm around the overlapping signature and stamp, choose the best engine ('unet' vs 'opencv'), and return the strict JSON routing plan.",
                    "images": [img_b64]
                }
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,
                "num_predict": 600
            }
        }

        try:
            resp = requests.post(self.chat_url, headers=self._headers(), json=payload, timeout=(4.0, float(timeout)))
            if resp.status_code != 200:
                return {
                    "status": "fallback",
                    "fallback": True,
                    "engine": "opencv",
                    "model": self.model,
                    "reasoning": f"Ollama returned HTTP {resp.status_code}. Used local Dual-Mode OpenCV v2 defaults."
                }
            content = resp.json().get("message", {}).get("content", "")
            parsed = _extract_json_dict(content)
            if not parsed:
                return {
                    "status": "fallback",
                    "fallback": True,
                    "engine": "opencv",
                    "model": self.model,
                    "reasoning": "Ollama output was not valid JSON; used local Dual-Mode OpenCV v2 defaults."
                }
            # Harmonize scan_mode -> mode and notes -> reasoning
            if parsed.get("scan_mode") in ("color", "monochrome", "auto") and not parsed.get("mode"):
                parsed["mode"] = parsed["scan_mode"]
            if parsed.get("notes") and not parsed.get("reasoning"):
                parsed["reasoning"] = parsed["notes"]
            parsed["status"] = "ok"
            parsed["fallback"] = False
            parsed["model"] = self.model
            return parsed
        except Exception as e:
            self._last_ping_ok = False
            return {
                "status": "offline",
                "fallback": True,
                "engine": "opencv",
                "model": self.model,
                "reasoning": f"Ollama host {self.host} error ({str(e)[:90]}). Executed local separation pipeline with automatic routing."
            }

    def chat(
        self,
        user_message: str,
        document_context: Optional[Dict[str, Any]] = None,
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """Interactive chat using the Document Forensics Pipeline Orchestrator prompt."""
        system_content = NEURO_SYMBOLIC_SYSTEM_PROMPT
        if document_context:
            system_content += f"\n\nCURRENT DOCUMENT CONTEXT:\n{json.dumps(document_context, indent=2, default=str)[:3000]}"

        messages = [{"role": "system", "content": system_content}]
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": user_message})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_ctx": 8192,
                "num_predict": 1024,
                "temperature": 0.3
            }
        }

        try:
            response = requests.post(self.chat_url, headers=self._headers(), json=payload, timeout=(4.0, 90.0))
            if response.status_code == 200:
                return response.json().get("message", {}).get("content", "No response generated by model.")
            return f"Error contacting Ollama API ({response.status_code}): {response.text}"
        except Exception as e:
            return f"Error communicating with Ollama model ({self.host}): {str(e)}"
