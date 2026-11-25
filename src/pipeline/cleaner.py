"""
Unified Signature & Stamp Separation Cleaner
Supports all local engines from `signature_and_stamp_separation_complete_guide.md`:
  - Option 1: 2-Channel PyTorch U-Net (`train_and_separate_unet.py` — independent dual-sigmoid channels
    preserving overlapping strokes on BOTH signature and stamp simultaneously with zero hallucination).
  - Option 3 (Fast CPU Baseline): Dual-Mode OpenCV v2 (`separate_signature_stamp.py` — Mode A
    Beer-Lambert Optical Purity + 3-Component GMM, and Mode B Monochrome Geometric Polar Rings).
"""

import os
import cv2
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

from separate_signature_stamp import (
    SeparationConfig,
    separate_layers,
    render_clean_layer,
    build_dashboard,
)

DEFAULT_UNET_WEIGHTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "sig_stamp_unet.pt")
)


class CropCleaner:
    """
    Executes either:
      - Option 1: 2-Channel PyTorch U-Net (`engine_mode == "unet"` or Ollama-routed `"unet"`), OR
      - Option 3: Dual-Mode OpenCV v2 (`separate_signature_stamp.py`).
    """

    def __init__(self, unet_weights_path: Optional[str] = None):
        self.default_config = SeparationConfig()
        self.unet_weights_path = unet_weights_path or DEFAULT_UNET_WEIGHTS
        self._unet_model = None
        self._unet_device = "cpu"
        self._unet_base = 32
        self._unet_mtime: Optional[float] = None

    def get_unet_status(self) -> Dict[str, Any]:
        exists = os.path.exists(self.unet_weights_path)
        size_mb = round(os.path.getsize(self.unet_weights_path) / (1024 * 1024), 2) if exists else 0.0
        return {
            "available": exists,
            "weights_path": self.unet_weights_path,
            "size_mb": size_mb,
            "base_channels": self._unet_base,
            "loaded": self._unet_model is not None,
        }

    def _load_unet(self):
        if not os.path.exists(self.unet_weights_path):
            return None
        mtime = os.path.getmtime(self.unet_weights_path)
        if self._unet_model is not None and self._unet_mtime == mtime:
            return self._unet_model

        import torch
        from train_and_separate_unet import SigStampUNet

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(self.unet_weights_path, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            base = int(ckpt.get("base", 32))
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
            # Infer `base` automatically from first conv weight shape
            first_w = state_dict.get("enc1.net.0.weight")
            base = int(first_w.shape[0]) if first_w is not None else 32

        model = SigStampUNet(base=base).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        self._unet_model = model
        self._unet_device = device
        self._unet_base = base
        self._unet_mtime = mtime
        return self._unet_model

    def isolate_signature_alone(
        self,
        crop_bgr: np.ndarray,
        ocr_blocks: Optional[List[Dict[str, Any]]] = None,
        crop_origin: Tuple[int, int] = (0, 0),
        padding: int = 12,
        ollama_guidance: Optional[Dict[str, Any]] = None,
        separation_config: Optional[Dict[str, Any]] = None,
        engine_mode: str = "neuro_opencv",
        gemini_client: Any = None,
        gemini_strategy: str = "vision_opencv"
    ) -> Dict[str, Any]:
        """
        Runs Option 1 (2-Channel PyTorch U-Net), Gemini Neon (Vision+OpenCV or Image Edit),
        or Option 3 (Dual-Mode OpenCV v2).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            empty = np.zeros((10, 10), dtype=np.uint8)
            empty_bgr = np.full((10, 10, 3), 255, dtype=np.uint8)
            empty_bgra = np.zeros((10, 10, 4), dtype=np.uint8)
            return {
                "clean_mask": empty,
                "stamp_mask": empty,
                "black_mask": empty,
                "cleaned_gray": np.full((10, 10), 255, dtype=np.uint8),
                "isolated_rgba": empty_bgra,
                "sig_white_bgr": empty_bgr,
                "overlay_bgr": empty_bgr,
                "cleaned_stamp_bgr": empty_bgr,
                "stamp_transparent_bgra": empty_bgra,
                "stamp_white_bgr": empty_bgr,
                "stamp_alpha_blend_bgr": empty_bgr,
                "probability_heatmap_bgr": empty_bgr,
                "dashboard_bgr": empty_bgr,
                "mode_label": "MODE A: COLOR",
                "color_ratio": 0.0,
                "overlap_px": 0,
                "engine_used": "opencv",
                "config_used": self.default_config.to_dict(),
                "ollama_guidance": ollama_guidance,
            }

        # Build v2 SeparationConfig from LLM JSON output and/or user overrides
        merged_cfg_dict: Dict[str, Any] = {}
        if ollama_guidance and isinstance(ollama_guidance, dict):
            merged_cfg_dict.update(ollama_guidance)
        if separation_config and isinstance(separation_config, dict):
            merged_cfg_dict.update(separation_config)

        cfg = SeparationConfig.from_dict(merged_cfg_dict)
        unet_threshold = float(merged_cfg_dict.get("unet_threshold", 0.50))
        unet_threshold = max(0.10, min(0.90, unet_threshold))

        # Determine whether to run 2-Channel PyTorch U-Net (Option 1)
        want_unet = (engine_mode == "unet") or (
            engine_mode == "ollama"
            and isinstance(ollama_guidance, dict)
            and str(ollama_guidance.get("engine", "")).strip().lower() == "unet"
        )

        unet_note = ""
        if want_unet:
            model = self._load_unet()
            if model is not None:
                from train_and_separate_unet import separate_roi_bgr
                # Compute color_ratio for diagnostic reporting
                gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                b_ch, _, r_ch = cv2.split(crop_bgr)
                chroma_diff = np.abs(b_ch.astype(np.int16) - r_ch.astype(np.int16))
                color_ratio = int(np.sum((gray < 200) & (chroma_diff > 18))) / max(int(np.sum(gray < 200)), 1)

                u_res = separate_roi_bgr(crop_bgr, model, device=self._unet_device, threshold=unet_threshold)
                sig_mask = u_res["sig_mask"]
                stamp_mask = u_res["stamp_mask"]
                template_mask = u_res["template_mask"]
                sig_bgr = u_res["sig_white"]
                sig_bgra = u_res["sig_rgba"]
                stamp_bgr = u_res["stamp_white"]
                stamp_bgra = u_res["stamp_rgba"]
                debug_vis = u_res["debug_vis"]
                overlap_px = int(u_res["overlap_px"])
                mode_label = f"OPTION 1: 2-CH U-NET (base={self._unet_base})"

                dashboard_bgr = build_dashboard(
                    crop_bgr, sig_mask, stamp_mask, sig_bgr, stamp_bgr, debug_vis, mode_label
                )
                annotated_bgr = self._draw_roi_boxes(crop_bgr, sig_mask, stamp_mask)
                cleaned_gray = cv2.cvtColor(sig_bgr, cv2.COLOR_BGR2GRAY)

                cfg_out = cfg.to_dict()
                cfg_out["unet_threshold"] = round(unet_threshold, 2)
                cfg_out["unet_base"] = self._unet_base

                return {
                    "clean_mask": sig_mask,
                    "stamp_mask": stamp_mask,
                    "black_mask": template_mask,
                    "cleaned_gray": cleaned_gray,
                    "isolated_rgba": sig_bgra,
                    "sig_white_bgr": sig_bgr,
                    "overlay_bgr": annotated_bgr,
                    "cleaned_stamp_bgr": stamp_bgr,
                    "stamp_transparent_bgra": stamp_bgra,
                    "stamp_white_bgr": stamp_bgr,
                    "stamp_alpha_blend_bgr": stamp_bgr,
                    "probability_heatmap_bgr": debug_vis,
                    "dashboard_bgr": dashboard_bgr,
                    "mode_label": mode_label,
                    "color_ratio": round(float(color_ratio), 4),
                    "overlap_px": overlap_px,
                    "engine_used": "unet",
                    "config_used": cfg_out,
                    "ollama_guidance": ollama_guidance,
                }
            else:
                unet_note = " (U-Net weights not found at models/sig_stamp_unet.pt; ran OpenCV v2 fallback)"

        # Gemini Neon Native Image-Edit path (when explicitly requested)
        gemini_edit_note = ""
        if engine_mode == "gemini_neon" and gemini_strategy == "image_edit" and gemini_client is not None:
            g_res = gemini_client.edit_separate_roi_with_gemini(crop_bgr)
            if g_res.get("ok"):
                sig_bgr = g_res["sig_bgr"]
                stamp_bgr = g_res["stamp_bgr"]
                sig_gray = cv2.cvtColor(sig_bgr, cv2.COLOR_BGR2GRAY)
                stamp_gray = cv2.cvtColor(stamp_bgr, cv2.COLOR_BGR2GRAY)
                sig_mask = (sig_gray < 238).astype(np.uint8) * 255
                stamp_mask = (stamp_gray < 238).astype(np.uint8) * 255
                template_mask = np.zeros(crop_bgr.shape[:2], dtype=np.uint8)

                sig_alpha = np.clip((255.0 - sig_gray.astype(np.float32)) * 2.2, 0, 255).astype(np.uint8)
                stamp_alpha = np.clip((255.0 - stamp_gray.astype(np.float32)) * 2.2, 0, 255).astype(np.uint8)
                sig_bgra = cv2.cvtColor(sig_bgr, cv2.COLOR_BGR2BGRA)
                sig_bgra[:, :, 3] = sig_alpha
                stamp_bgra = cv2.cvtColor(stamp_bgr, cv2.COLOR_BGR2BGRA)
                stamp_bgra[:, :, 3] = stamp_alpha

                rh, rw = crop_bgr.shape[:2]
                debug_vis = np.full((rh, rw, 3), 245, dtype=np.uint8)
                debug_vis[(sig_mask > 0) & (stamp_mask == 0)] = (40, 40, 220)
                debug_vis[(stamp_mask > 0) & (sig_mask == 0)] = (220, 110, 20)
                both = (sig_mask > 0) & (stamp_mask > 0)
                debug_vis[both] = (210, 40, 210)

                mode_label = f"GEMINI NEON IMAGE-EDIT ({g_res.get('model', 'gemini-4-neon')})"
                dashboard_bgr = build_dashboard(crop_bgr, sig_mask, stamp_mask, sig_bgr, stamp_bgr, debug_vis, mode_label)
                annotated_bgr = self._draw_roi_boxes(crop_bgr, sig_mask, stamp_mask)

                return {
                    "clean_mask": sig_mask,
                    "stamp_mask": stamp_mask,
                    "black_mask": template_mask,
                    "cleaned_gray": sig_gray,
                    "isolated_rgba": sig_bgra,
                    "sig_white_bgr": sig_bgr,
                    "overlay_bgr": annotated_bgr,
                    "cleaned_stamp_bgr": stamp_bgr,
                    "stamp_transparent_bgra": stamp_bgra,
                    "stamp_white_bgr": stamp_bgr,
                    "stamp_alpha_blend_bgr": stamp_bgr,
                    "probability_heatmap_bgr": debug_vis,
                    "dashboard_bgr": dashboard_bgr,
                    "mode_label": mode_label,
                    "color_ratio": 0.0,
                    "overlap_px": int(np.count_nonzero(both)),
                    "engine_used": "gemini_neon_edit",
                    "config_used": cfg.to_dict(),
                    "ollama_guidance": {
                        **(ollama_guidance or {}),
                        "model": g_res.get("model", "gemini-4-neon"),
                        "strategy": "image_edit",
                        "reasoning": f"Native 2-pass image editing completed via {g_res.get('model', 'gemini-4-neon')}.",
                    },
                }
            else:
                gemini_edit_note = f"Image-Edit fallback ({g_res.get('error', 'unavailable')})"
                if isinstance(ollama_guidance, dict):
                    ollama_guidance = dict(ollama_guidance)
                    ollama_guidance["reasoning"] = f"{gemini_edit_note}. " + str(ollama_guidance.get("reasoning") or "")
                else:
                    ollama_guidance = {"model": getattr(gemini_client, "model", "gemini-4-neon"), "reasoning": gemini_edit_note}

        # Option 3 (Fast CPU Baseline): Dual-Mode OpenCV v2 (also driven by Gemini Neon Vision parameters)
        sig_mask, stamp_mask, template_mask, debug_vis, mode_label, color_ratio = separate_layers(crop_bgr, cfg)
        if unet_note:
            mode_label = f"{mode_label}{unet_note}"
        elif engine_mode == "gemini_neon":
            active_g_model = (ollama_guidance or {}).get("model") or getattr(gemini_client, "model", "gemini-4-neon")
            mode_label = f"GEMINI NEON ({active_g_model}) + {mode_label}"

        sig_bgr, sig_bgra = render_clean_layer(
            crop_bgr, sig_mask, occluder_mask=template_mask, inpaint_occlusions=False
        )
        stamp_bgr, stamp_bgra = render_clean_layer(
            crop_bgr, stamp_mask, occluder_mask=sig_mask, inpaint_occlusions=cfg.inpaint_intersections
        )

        dashboard_bgr = build_dashboard(crop_bgr, sig_mask, stamp_mask, sig_bgr, stamp_bgr, debug_vis, mode_label)
        annotated_bgr = self._draw_roi_boxes(crop_bgr, sig_mask, stamp_mask)

        # When Stamp Exists = No, tight-crop the isolated signature around actual strokes
        # so downloaded transparent PNGs match clean isolated specimens (no dead outer-text margins).
        out_sig_bgr = sig_bgr
        out_sig_bgra = sig_bgra
        if cfg.stamp_exists == "no":
            ys_s, xs_s = np.where(sig_mask > 0)
            if xs_s.size >= 20:
                sh, sw = sig_mask.shape[:2]
                mp = 6
                ty1 = max(0, int(ys_s.min()) - mp)
                ty2 = min(sh, int(ys_s.max()) + mp + 1)
                tx1 = max(0, int(xs_s.min()) - mp)
                tx2 = min(sw, int(xs_s.max()) + mp + 1)
                out_sig_bgr = sig_bgr[ty1:ty2, tx1:tx2]
                out_sig_bgra = sig_bgra[ty1:ty2, tx1:tx2]

        cleaned_gray = cv2.cvtColor(out_sig_bgr, cv2.COLOR_BGR2GRAY)

        return {
            "clean_mask": sig_mask,
            "stamp_mask": stamp_mask,
            "black_mask": template_mask,
            "cleaned_gray": cleaned_gray,
            "isolated_rgba": out_sig_bgra,
            "sig_white_bgr": out_sig_bgr,
            "overlay_bgr": annotated_bgr,
            "cleaned_stamp_bgr": stamp_bgr,
            "stamp_transparent_bgra": stamp_bgra,
            "stamp_white_bgr": stamp_bgr,
            "stamp_alpha_blend_bgr": stamp_bgr,
            "probability_heatmap_bgr": debug_vis,
            "dashboard_bgr": dashboard_bgr,
            "mode_label": mode_label,
            "color_ratio": round(float(color_ratio), 4),
            "overlap_px": 0,
            "engine_used": "gemini_neon" if engine_mode == "gemini_neon" else "opencv",
            "config_used": cfg.to_dict(),
            "ollama_guidance": ollama_guidance,
        }

    @staticmethod
    def _draw_roi_boxes(crop_bgr: np.ndarray, sig_mask: np.ndarray, stamp_mask: np.ndarray) -> np.ndarray:
        annotated_bgr = crop_bgr.copy()
        for mask, color, label in [
            (sig_mask, (40, 40, 210), "Signature"),
            (stamp_mask, (210, 90, 20), "Stamp"),
        ]:
            ys, xs = np.where(mask > 0)
            if xs.size > 0:
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated_bgr, label, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
                )
        return annotated_bgr

    def separate_stamp_and_ink(
        self,
        crop_bgr: np.ndarray,
        ocr_blocks: Optional[List[Dict[str, Any]]] = None,
        crop_origin: Tuple[int, int] = (0, 0),
        run_crop_ocr: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compatibility wrapper returning (sig_mask, stamp_mask, cleaned_gray)."""
        res = self.isolate_signature_alone(crop_bgr)
        return res["clean_mask"], res["stamp_mask"], res["cleaned_gray"]

    def normalize_crop_for_embedding(self, cleaned_gray: np.ndarray, target_size: Tuple[int, int] = (128, 256)) -> np.ndarray:
        """Normalizes extracted signature to fixed aspect ratio (128, 256)."""
        h, w = cleaned_gray.shape
        target_h, target_w = target_size

        ink_ys, ink_xs = np.where(cleaned_gray < 240)
        if len(ink_ys) > 0:
            y1, y2 = max(0, int(ink_ys.min()) - 4), min(h, int(ink_ys.max()) + 5)
            x1, x2 = max(0, int(ink_xs.min()) - 4), min(w, int(ink_xs.max()) + 5)
            tight_crop = cleaned_gray[y1:y2, x1:x2]
        else:
            tight_crop = cleaned_gray

        th, tw = tight_crop.shape
        scale = min((target_h - 16) / max(1, th), (target_w - 16) / max(1, tw))
        nh, nw = max(1, int(th * scale)), max(1, int(tw * scale))
        resized = cv2.resize(tight_crop, (nw, nh), interpolation=cv2.INTER_AREA)

        canvas = np.full(target_size, 255, dtype=np.uint8)
        start_y = (target_h - nh) // 2
        start_x = (target_w - nw) // 2
        canvas[start_y : start_y + nh, start_x : start_x + nw] = resized

        norm_inverted = (255 - canvas).astype(np.float32) / 255.0
        return norm_inverted
