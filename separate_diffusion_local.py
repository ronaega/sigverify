"""
Option 2: Local Diffusion Image-Editing Signature & Stamp Separator (`Qwen/Qwen-Image-Edit`)
Exact implementation of Section 3 of `signature_and_stamp_separation_complete_guide.md`.

Hardware Requirement: 16-28 GB VRAM GPU + `diffusers`, `transformers`, `accelerate`, `pillow`.
Important Warning: Diffusion editors regenerate pixels through a latent bottleneck.
Do NOT use Option 2 for legal signature verification or reading small tax/phone numbers.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image


def load_pipeline(low_vram: bool = False):
    try:
        from diffusers import QwenImageEditPipeline
    except ImportError as e:
        raise ImportError(
            "Option 2 requires HuggingFace diffusers with QwenImageEditPipeline:\n"
            "  pip install torch pillow transformers accelerate\n"
            '  pip install "git+https://github.com/huggingface/diffusers"'
        ) from e

    pipe = QwenImageEditPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit",
        torch_dtype=torch.bfloat16,
    )
    if low_vram:
        # Offloads modules to CPU between steps to fit on 16-24 GB GPUs
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")
    return pipe


def run_generative_separation(
    image_path: str,
    roi_norm: tuple,
    out_dir: str,
    steps: int = 40,
    seed: int = 42,
    low_vram: bool = False,
    page_num=None,
    dpi: int = 250,
):
    pipe = load_pipeline(low_vram=low_vram)

    from src.pdf_loader import load_document_image
    img_bgr, _pdf_info = load_document_image(image_path, page_num=page_num, dpi=dpi)
    doc = Image.fromarray(img_bgr[:, :, ::-1]).convert("RGB")
    w, h = doc.size
    roi = doc.crop((
        int(w * roi_norm[0]),
        int(h * roi_norm[1]),
        int(w * roi_norm[2]),
        int(h * roi_norm[3]),
    ))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    roi.save(out / "original_roi.png")

    # Pass 1: Extract handwritten signature only
    sig_img = pipe(
        image=roi,
        prompt=(
            "Remove the company rubber stamp, black box borders, and printed text completely. "
            "Keep only the exact original handwritten pen signature on a pure white background "
            "without altering any stroke."
        ),
        generator=torch.manual_seed(seed),
        true_cfg_scale=4.0,
        num_inference_steps=steps,
    ).images[0]
    sig_img.save(out / "gen_signature.png")

    # Pass 2: Extract corporate stamp only
    stamp_img = pipe(
        image=roi,
        prompt=(
            "Remove the handwritten pen signature, black box borders, and form labels completely. "
            "Keep only the exact original company rubber stamp on a pure white background "
            "without changing any letters or numbers."
        ),
        generator=torch.manual_seed(seed),
        true_cfg_scale=4.0,
        num_inference_steps=steps,
    ).images[0]
    stamp_img.save(out / "gen_stamp.png")

    print(f"Saved generative edits to: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Diffusion Image-Edit Signature/Stamp Separator.")
    parser.add_argument("--input", "-i", required=True, help="Path to scanned document image or PDF.")
    parser.add_argument("--page", type=int, default=None, help="1-based PDF page number (omit for auto-detection).")
    parser.add_argument("--dpi", type=int, default=250, help="PDF rasterization DPI (default: 250).")
    parser.add_argument("--roi", nargs=4, type=float, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--output", "-o", default="diffusers_out")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--low-vram", action="store_true", help="Enable CPU offload for 16-24 GB GPUs.")
    args = parser.parse_args()

    run_generative_separation(
        image_path=args.input,
        roi_norm=tuple(args.roi),
        out_dir=args.output,
        steps=args.steps,
        low_vram=args.low_vram,
        page_num=args.page,
        dpi=args.dpi,
    )
