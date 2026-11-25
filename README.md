# SigVerify AI

End-to-end signature extraction, stamp separation, and forensic verification workstation built with Flask, OpenCV, PyTorch, and RapidOCR.

## Workflow (3 Stages)

1. **Input 1: Source (Imza Sirkusu)**
   - Upload one or more Imza Sirkusu files (`PDF`, multi-page `TIFF`, `JPEG`, `PNG`).
   - Automatically detects every signatory with 3 repetitive signatures across all pages (both color and monochrome scans), removes printed text and borders, and sorts all extracted specimens in a dropdown.
2. **Input 2: Target Document**
   - Upload the target document (`JPEG`, `PNG`, `TIFF`, `PDF`) and isolate its signature using Dual-Mode OpenCV v2, 2-Channel PyTorch U-Net, Gemini Neon, Ollama Orchestrator, or YOLOv12 ROI.
   - Includes explicit Target Signature Configuration controls (`Current Configuration` or custom `Stamp Exists`, `Stamp Consists of Text`, and `Outer Text Around Signature`).
3. **Section 3: Comparison (Highest Match)**
   - Compares the isolated Target signature against every extracted Source signature from Imza Sirkusu and automatically displays the highest-similarity match side by side.
   - Calibrated 3-band verdict scale:
     - `0% - 70%`: **Fraud**
     - `70% - 99%`: **Ideal Genuine Match**
     - `99% - 100%`: **Copy-Pasted / Clone Suspected**

## Quick Start

```bash
cp .env.example .env
# Optional: fill in GEMINI_API_KEY and/or OLLAMA_* values inside .env
python web_app.py
```

Open `http://localhost:5000` in your browser.

## Standalone CLIs

```bash
# Dual-Mode OpenCV v2 separation (supports images and PDFs)
python separate_signature_stamp.py -i document.pdf -o out_dir
python separate_signature_stamp.py -i document.pdf --page 2 -o out_dir

# 2-Channel PyTorch U-Net inference / training
python train_and_separate_unet.py -i document.pdf -o unet_out
```
