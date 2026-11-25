"""
Web Application for Signature Detection, Isolation, Database Comparison & Document Forensics
Flask backend powering the 3-step workflow UI and AI Forensics Copilot (Ollama qwen3.8:27b).
"""

import os
import sys

# Ensure UTF-8 output and immediately flushable prints on Windows
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import glob
import json
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# Ensure local package import
sys.path.insert(0, os.path.abspath("."))
from src.pipeline.runner import PipelineOrchestrator
from src.signature_db import SignatureDatabase, encode_image_b64
from src.ollama_client import OllamaForensicsClient
from src.gemini_neon_client import GeminiNeonClient
from src.pdf_loader import load_document_image, decode_uploaded_bytes
from src.imza_sirkusu import extract_imza_sirkusu_files
from src.signature_comparator import compare_target_and_source

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["UPLOAD_FOLDER"] = os.path.abspath("uploads")
app.config["SOURCE_UPLOAD_FOLDER"] = os.path.abspath(os.path.join("uploads", "source_sirkusu"))
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024  # 128 MB max (supports multi-file / multi-page PDFs & TIFFs)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["SOURCE_UPLOAD_FOLDER"], exist_ok=True)

# Cache for Input 1 (Source — İmza Sirküsü 3-repetitive signature extraction)
source_sirkusu_state = {
    "result": None,
    "arrays": {},
}

# Initialize Pipeline & Persistent Signature Database
orchestrator = PipelineOrchestrator()
sig_db = SignatureDatabase(orchestrator=orchestrator, db_dir="data/signature_db")
SAMPLE_DIR = r"C:\Users\ronae\Downloads\sertif"

# Cache isolated signatures from analyzed documents for instant Step 3 comparison & DB saving
# Key: f"{document_id}::{region_id}"
extracted_sig_cache = {}

def init_references():
    # Seed persistent signature database with real isolated signatures from baseline scans
    sig_db.seed_from_samples(SAMPLE_DIR)
    # Seed identity database with baseline genuine record
    orchestrator.identity_database["0022378820"] = "LIDYA AYU SUKAMAWANDIRA"
    print(f"Loaded {len(sig_db.entries)} reference signatures into Signature Database.", flush=True)

init_references()

# Initialize Ollama & Gemini Neon Clients
ai_client = OllamaForensicsClient()
gemini_client = GeminiNeonClient()

def encode_image_base64(image_bgr_or_gray: np.ndarray) -> str:
    """Encodes an OpenCV image to base64 JPEG string."""
    return encode_image_b64(image_bgr_or_gray, ext=".jpg")

def encode_png_base64(image_arr: np.ndarray) -> str:
    """Encodes an OpenCV image (including BGRA transparent PNG) to base64 PNG string."""
    return encode_image_b64(image_arr, ext=".png")

def decode_base64_image(data_uri: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Decodes base64 data URI back into an OpenCV numpy array."""
    if not data_uri:
        return None
    if "," in data_uri:
        data_uri = data_uri.split(",", 1)[1]
    raw_bytes = base64.b64decode(data_uri)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, flags)

def render_annotated_page(image: np.ndarray, regions: list, tamper_findings: list) -> str:
    """Draws color-coded bounding boxes on a display rendition of the document."""
    vis = image.copy()

    for reg in regions:
        bx, by, bw, bh = reg.bbox.to_list()
        if reg.cls == "signature":
            color = (0, 190, 60)  # Bright green
            label = f"SIG: {reg.claimed_role or reg.signatory_name or 'Signature'}"
        elif reg.cls == "stamp_seal":
            color = (220, 50, 180)  # Magenta / Purple
            label = "SEAL: Stamp"
        else:
            color = (255, 180, 0)
            label = reg.cls.upper()

        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, 3)
        cv2.putText(vis, label, (bx, max(25, by - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)

    for tf in tamper_findings:
        if tf.kind == "text_alteration":
            tx1, ty1, tx2, ty2 = int(vis.shape[1] * 0.10), int(vis.shape[0] * 0.51), int(vis.shape[1] * 0.90), int(vis.shape[0] * 0.56)
            cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 0, 255), 3)
            cv2.putText(vis, "TAMPER / SPLICE ALERT", (tx1, ty1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

    return encode_image_base64(vis)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/samples", methods=["GET"])
def get_samples():
    """Lists available trial certificate samples."""
    samples = []
    if os.path.exists(SAMPLE_DIR):
        files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "t*.jpeg")))
        for f in files:
            name = os.path.basename(f)
            doc_id = os.path.splitext(name)[0]
            label = f"{name} - (Golden Baseline)" if doc_id == "t1" else (f"{name} - (4 Juz Alteration)" if doc_id == "t2" else f"{name} - (Test Sample)")
            samples.append({"id": doc_id, "name": name, "label": label})
    return jsonify({"samples": samples})

@app.route("/api/signatures/db", methods=["GET"])
def list_database_signatures():
    """Lists all reference signatures stored in our database for the comparison dropdown."""
    return jsonify({
        "signatures": sig_db.list_entries(include_images=True),
        "total": len(sig_db.entries)
    })

@app.route("/api/signatures/db", methods=["POST"])
def add_database_signature():
    """
    Saves either:
      (A) an extracted signature from the current document workflow (document_id + region_id), OR
      (B) a newly uploaded standalone signature file
    directly into the persistent signature database.
    """
    if request.is_json:
        data = request.json or {}
        doc_id = data.get("document_id")
        region_id = data.get("region_id")
        signatory_name = (data.get("signatory_name") or "").strip()
        role = (data.get("role") or "Signatory").strip()
        institution = (data.get("institution") or "Registered Reference").strip()

        if not signatory_name:
            return jsonify({"error": "Signatory name is required"}), 400

        cache_key = f"{doc_id}::{region_id}"
        cached = extracted_sig_cache.get(cache_key)
        if not cached:
            return jsonify({"error": "Extracted signature not found in session cache. Re-analyze document first."}), 404

        entry = sig_db.add_entry(
            signatory_name=signatory_name,
            role=role,
            institution=institution,
            source=f"Extracted from {doc_id}",
            crop_bgr=cached["raw_bgr"],
            clean_gray=cached["clean_gray"],
            isolated_rgba=cached["isolated_rgba"]
        )
        return jsonify({"entry": entry, "signatures": sig_db.list_entries(include_images=True)}), 201

    # Multipart upload of a standalone signature image
    file = request.files.get("file")
    signatory_name = (request.form.get("signatory_name") or "").strip()
    role = (request.form.get("role") or "Uploaded Reference").strip()
    institution = (request.form.get("institution") or "Registered Database").strip()

    if not file or not file.filename:
        return jsonify({"error": "Signature image file is required"}), 400
    if not signatory_name:
        signatory_name = os.path.splitext(secure_filename(file.filename))[0]

    crop_bgr, _ = decode_uploaded_bytes(file.read(), filename=file.filename or "")
    if crop_bgr is None:
        return jsonify({"error": "Invalid image or PDF format"}), 400

    entry = sig_db.add_entry(
        signatory_name=signatory_name,
        role=role,
        institution=institution,
        source=f"Uploaded ({secure_filename(file.filename)})",
        crop_bgr=crop_bgr
    )
    return jsonify({"entry": entry, "signatures": sig_db.list_entries(include_images=True)}), 201

@app.route("/api/signatures/db/<sig_id>", methods=["DELETE"])
def delete_database_signature(sig_id: str):
    """Deletes a custom signature entry from the database."""
    entry = sig_db.get_entry(sig_id)
    if not entry:
        return jsonify({"error": "Signature not found"}), 404
    if entry.get("is_default"):
        return jsonify({"error": "Built-in baseline database references cannot be deleted"}), 400
    sig_db.delete_entry(sig_id)
    return jsonify({"deleted": sig_id, "signatures": sig_db.list_entries(include_images=True)})

@app.route("/api/signatures/compare", methods=["POST"])
def compare_signature_with_db():
    """
    Step 3 of Workflow: Compare an isolated questioned signature against a chosen signature
    from the database dropdown (or rank against ALL signatures in the database).
    """
    data = request.json or {}
    doc_id = data.get("document_id")
    region_id = data.get("region_id")
    target_db_id = data.get("database_signature_id")

    # Resolve questioned isolated signature
    cache_key = f"{doc_id}::{region_id}"
    cached = extracted_sig_cache.get(cache_key)
    if cached:
        q_clean_gray = cached["clean_gray"]
        q_norm = cached["norm_canvas"]
        q_isolated_b64 = encode_png_base64(cached["isolated_rgba"])
        q_clean_b64 = encode_png_base64(cached["clean_gray"])
    elif data.get("clean_crop_b64"):
        q_clean_gray = decode_base64_image(data["clean_crop_b64"], cv2.IMREAD_GRAYSCALE)
        if q_clean_gray is None:
            return jsonify({"error": "Failed to decode questioned signature image"}), 400
        q_norm = orchestrator.cleaner.normalize_crop_for_embedding(q_clean_gray)
        q_isolated_b64 = data.get("isolated_png_b64") or data["clean_crop_b64"]
        q_clean_b64 = data["clean_crop_b64"]
    else:
        return jsonify({"error": "Questioned signature missing. Analyze a document and select a signature first."}), 404

    if not sig_db.entries:
        return jsonify({"error": "Signature database is empty"}), 400

    def evaluate_against(db_entry: dict) -> dict:
        cmp_res = orchestrator.verifier.compare_pair(
            questioned_norm=q_norm,
            reference_norm=db_entry["norm_canvas"],
            reference_id=db_entry["id"],
            reference_label=db_entry["label"]
        )
        # Also compute M7 sub-pixel ECC correlation between questioned and DB reference
        dup_corr, rel_angle = orchestrator.duplicate_detector.align_and_correlate(
            q_clean_gray, db_entry["clean_gray"]
        )
        overlay_bgr = cmp_res.pop("overlay_bgr")
        cmp_res["overlay_b64"] = encode_png_base64(overlay_bgr)
        cmp_res["reference_signatory"] = db_entry["signatory_name"]
        cmp_res["reference_role"] = db_entry["role"]
        cmp_res["reference_source"] = db_entry["source"]
        cmp_res["reference_clean_b64"] = encode_png_base64(db_entry["clean_gray"])
        cmp_res["reference_isolated_b64"] = encode_png_base64(db_entry["isolated_rgba"])
        cmp_res["duplicate_correlation"] = round(float(dup_corr), 4)
        cmp_res["relative_tilt_deg"] = round(float(rel_angle), 3)
        cmp_res["is_copy_suspected"] = bool(dup_corr >= orchestrator.duplicate_detector.t_dup)
        return cmp_res

    if target_db_id == "ALL" or not target_db_id:
        all_matches = [evaluate_against(entry) for entry in sig_db.entries.values()]
        all_matches.sort(key=lambda m: m["score"], reverse=True)
        return jsonify({
            "mode": "all_database_rank",
            "questioned": {
                "document_id": doc_id,
                "region_id": region_id,
                "clean_b64": q_clean_b64,
                "isolated_png_b64": q_isolated_b64
            },
            "best_match": all_matches[0],
            "matches": all_matches
        })

    db_entry = sig_db.get_entry(target_db_id)
    if not db_entry:
        return jsonify({"error": f"Database signature '{target_db_id}' not found"}), 404

    single_result = evaluate_against(db_entry)
    return jsonify({
        "mode": "single_comparison",
        "questioned": {
            "document_id": doc_id,
            "region_id": region_id,
            "clean_b64": q_clean_b64,
            "isolated_png_b64": q_isolated_b64
        },
        "comparison": single_result
    })

@app.route("/api/analyze", methods=["POST"])
def analyze_document():
    """Handles file upload or sample selection and executes OpenCV v2 / 2-Ch U-Net / Gemini Neon / Ollama / YOLOv12 separation."""
    sample_id = request.form.get("sample_id")
    file = request.files.get("file")
    engine_mode = request.form.get("engine_mode", "neuro_opencv").strip().lower()
    ollama_host = request.form.get("ollama_host", "").strip()
    ollama_model = request.form.get("ollama_model", "").strip()
    ollama_token = request.form.get("ollama_token", None)
    gemini_api_key = request.form.get("gemini_api_key", "").strip()
    gemini_model = request.form.get("gemini_model", "").strip()
    gemini_strategy = request.form.get("gemini_strategy", "vision_opencv").strip().lower()
    raw_pdf_page = request.form.get("pdf_page", "").strip()
    pdf_page = int(raw_pdf_page) if raw_pdf_page.isdigit() and int(raw_pdf_page) >= 1 else None

    separation_config = None
    raw_sep_cfg = request.form.get("separation_config", "").strip()
    if raw_sep_cfg:
        try:
            separation_config = json.loads(raw_sep_cfg)
        except Exception:
            separation_config = None

    if ollama_host or ollama_model or ollama_token is not None:
        ai_client.configure(
            host=ollama_host or None,
            token=ollama_token if ollama_token is not None else None,
            model=ollama_model or None
        )

    if gemini_api_key or gemini_model:
        gemini_client.configure(
            api_key=gemini_api_key or None,
            model=gemini_model or None
        )

    use_ollama = (engine_mode == "ollama")
    use_gemini = (engine_mode == "gemini_neon")

    target_path = None
    doc_id = None

    if sample_id:
        target_path = os.path.join(SAMPLE_DIR, f"{sample_id}.jpeg")
        if not os.path.exists(target_path):
            return jsonify({"error": f"Sample not found: {sample_id}"}), 404
        doc_id = sample_id
    elif file and file.filename:
        orig_ext = os.path.splitext(file.filename)[1].lower()
        filename = secure_filename(file.filename)
        if not filename or ("." not in filename and orig_ext):
            filename = f"uploaded_doc{orig_ext or '.bin'}"
        doc_id = os.path.splitext(filename)[0] or "uploaded_doc"
        target_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(target_path)
    else:
        return jsonify({"error": "No file uploaded or sample selected"}), 400

    try:
        result = orchestrator.process_document(
            target_path,
            doc_id,
            ollama_client=ai_client if use_ollama else None,
            engine_mode=engine_mode,
            separation_config=separation_config,
            gemini_client=gemini_client if use_gemini else None,
            gemini_strategy=gemini_strategy,
            pdf_page=pdf_page
        )
        api_data = orchestrator.to_api_spec_dict(result)
        api_data["engine_mode"] = engine_mode
        api_data["ollama_status"] = getattr(orchestrator.detector, "last_ollama_status", "")
        api_data["pdf_info"] = getattr(orchestrator, "_last_pdf_info", {"is_pdf": False, "page_count": 1, "selected_page": 1})
        ocr_blocks = getattr(orchestrator, "_last_ocr_blocks", [])
        ollama_params = getattr(orchestrator.detector, "last_ollama_params", None)

        raw_img = getattr(orchestrator, "_last_loaded_image", None)
        if raw_img is None:
            raw_img, _ = load_document_image(target_path, page_num=pdf_page, dpi=250)
        sv_annotated = getattr(orchestrator.detector, "last_annotated_image", None)
        annotated_b64 = encode_image_base64(sv_annotated) if sv_annotated is not None else render_annotated_page(raw_img, result.regions, result.tamper_findings)
        original_b64 = encode_image_base64(raw_img)

        cached_iso = getattr(orchestrator, "_last_isolated_results", {})
        crops_data = {}
        for r in result.regions:
            if r.cls == "signature" and r.raw_crop is not None:
                iso = cached_iso.get(r.region_id)
                if iso is None:
                    iso = orchestrator.cleaner.isolate_signature_alone(
                        r.raw_crop,
                        ocr_blocks=ocr_blocks,
                        crop_origin=(r.bbox.x, r.bbox.y),
                        ollama_guidance=ollama_params,
                        separation_config=separation_config,
                        engine_mode=engine_mode,
                        gemini_client=gemini_client if use_gemini else None,
                        gemini_strategy=gemini_strategy
                    )

                clean_gray = iso["cleaned_gray"]
                isolated_rgba = iso["isolated_rgba"]
                sig_white_bgr = iso.get("sig_white_bgr", r.raw_crop)
                stamp_mask = iso["stamp_mask"]
                black_mask = iso.get("black_mask", np.zeros(r.raw_crop.shape[:2], dtype=np.uint8))
                overlay_bgr = iso.get("overlay_bgr", r.raw_crop)
                cleaned_stamp_bgr = iso.get("cleaned_stamp_bgr", r.raw_crop)
                stamp_transparent_bgra = iso.get("stamp_transparent_bgra", isolated_rgba)
                heatmap_bgr = iso.get("probability_heatmap_bgr", r.raw_crop)
                dashboard_bgr = iso.get("dashboard_bgr", r.raw_crop)
                norm_canvas = orchestrator.cleaner.normalize_crop_for_embedding(clean_gray)

                # Cache for Step 3 interactive comparison & Save-to-DB
                extracted_sig_cache[f"{doc_id}::{r.region_id}"] = {
                    "raw_bgr": r.raw_crop,
                    "clean_gray": clean_gray,
                    "isolated_rgba": isolated_rgba,
                    "cleaned_stamp_bgr": cleaned_stamp_bgr,
                    "norm_canvas": norm_canvas
                }

                # Find matching default DB id for auto-selecting in dropdown
                best_db_id = None
                for entry in sig_db.entries.values():
                    if r.signatory_name and entry["signatory_name"].lower() == r.signatory_name.lower():
                        best_db_id = entry["id"]
                        break

                crops_data[r.region_id] = {
                    "raw_crop_b64": encode_image_base64(r.raw_crop),
                    "clean_crop_b64": encode_png_base64(clean_gray),
                    "isolated_png_b64": encode_png_base64(isolated_rgba),
                    "sig_white_b64": encode_png_base64(sig_white_bgr),
                    "overlay_b64": encode_png_base64(overlay_bgr),
                    "stamp_crop_b64": encode_png_base64(stamp_mask),
                    "black_mask_b64": encode_png_base64(black_mask),
                    "clean_stamp_b64": encode_png_base64(cleaned_stamp_bgr),
                    "stamp_transparent_b64": encode_png_base64(stamp_transparent_bgra),
                    "heatmap_b64": encode_png_base64(heatmap_bgr),
                    "dashboard_b64": encode_png_base64(dashboard_bgr),
                    "suggested_db_id": best_db_id,
                    "engine_mode": engine_mode,
                    "engine_used": iso.get("engine_used", "opencv"),
                    "mode_label": iso.get("mode_label", "MODE A: COLOR"),
                    "color_ratio": iso.get("color_ratio", 0.0),
                    "overlap_px": iso.get("overlap_px", 0),
                    "config_used": iso.get("config_used", {}),
                    "ollama_guidance": iso.get("ollama_guidance")
                }

        response_payload = {
            "analysis": api_data,
            "images": {
                "original_b64": original_b64,
                "annotated_b64": annotated_b64,
                "crops": crops_data
            },
            "database_signatures": sig_db.list_entries(include_images=True)
        }
        return jsonify(response_payload)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

@app.route("/api/source/analyze", methods=["POST"])
def analyze_source_sirkusu():
    """
    Input 1 (Source — İmza Sirküsü):
    Accepts 1 or more uploaded İmza Sirküsü files (PDF, multi-page TIFF, JPG, PNG),
    detects every 3-repetitive-signature group across all pages, isolates every individual
    signature, caches them for Target comparison, and returns a sorted list for the UI dropdown.
    """
    import uuid

    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        single = request.files.get("file")
        if single and single.filename:
            uploaded_files = [single]

    valid_files = [f for f in uploaded_files if f and f.filename]
    if not valid_files:
        return jsonify({"error": "No Source (İmza Sirküsü) files uploaded"}), 400

    file_entries = []
    for f in valid_files:
        display_name = os.path.basename(f.filename)
        orig_ext = os.path.splitext(display_name)[1].lower()
        safe_base = secure_filename(display_name)
        if not safe_base or ("." not in safe_base and orig_ext):
            safe_base = f"source_doc{orig_ext or '.pdf'}"
        disk_name = f"{uuid.uuid4().hex[:8]}_{safe_base}"
        disk_path = os.path.join(app.config["SOURCE_UPLOAD_FOLDER"], disk_name)
        f.save(disk_path)
        file_entries.append((disk_path, display_name))

    try:
        raw_res = extract_imza_sirkusu_files(file_entries, dpi=200, include_base64=True)
        arrays_cache = {}
        clean_sigs = []
        for sp in raw_res.get("signatures", []):
            arrs = sp.pop("_arrays", None)
            if arrs is not None:
                arrays_cache[sp["id"]] = arrs
            clean_sigs.append(sp)

        raw_res["signatures"] = clean_sigs
        source_sirkusu_state["result"] = raw_res
        source_sirkusu_state["arrays"] = arrays_cache
        return jsonify(raw_res)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Source İmza Sirküsü extraction failed: {str(e)}"}), 500


@app.route("/api/source/signatures", methods=["GET"])
def get_source_signatures():
    """Returns the currently extracted Source (İmza Sirküsü) signatures."""
    if source_sirkusu_state["result"] is None:
        return jsonify({
            "total_files": 0,
            "total_pages_scanned": 0,
            "total_groups": 0,
            "total_signatures": 0,
            "file_summaries": [],
            "groups": [],
            "signatures": [],
            "annotated_pages": [],
        })
    return jsonify(source_sirkusu_state["result"])


@app.route("/api/source/clear", methods=["POST"])
def clear_source_signatures():
    """Clears the current Source (İmza Sirküsü) session state."""
    source_sirkusu_state["result"] = None
    source_sirkusu_state["arrays"] = {}
    return jsonify({"cleared": True})


@app.route("/api/compare/source-target", methods=["POST"])
def compare_source_and_target():
    """
    Input 3 (Comparison): Compares the isolated Target signature (Left) against a selected
    Extracted Source Signature from Input 1 İmza Sirküsü (Right), or ranks against ALL
    extracted Source signatures when `source_signature_id == 'ALL'`.
    Bands:
      - 0%  – 70%   : FRAUD
      - 70% – 99%   : IDEAL_MATCH (Genuine)
      - 99% – 100%  : COPY_PASTED
    """
    data = request.json or {}
    target_doc_id = data.get("target_document_id")
    target_region_id = data.get("target_region_id")
    source_sig_id = data.get("source_signature_id")

    # 1. Resolve isolated Target signature image
    target_img = None
    if target_doc_id and target_region_id:
        cached = extracted_sig_cache.get(f"{target_doc_id}::{target_region_id}")
        if cached:
            target_img = cached.get("isolated_rgba")
            if target_img is None:
                target_img = cached.get("clean_gray")

    if target_img is None and data.get("target_isolated_b64"):
        target_img = decode_base64_image(data["target_isolated_b64"], cv2.IMREAD_UNCHANGED)
    if target_img is None and data.get("target_white_b64"):
        target_img = decode_base64_image(data["target_white_b64"], cv2.IMREAD_COLOR)

    if target_img is None:
        return jsonify({"error": "Target signature not available. Please upload and analyze a Target document first."}), 400

    # 2. Resolve extracted Source signatures from Input 1
    src_res = source_sirkusu_state.get("result")
    src_arrays = source_sirkusu_state.get("arrays", {})
    if not src_res or not src_res.get("signatures"):
        return jsonify({"error": "No Source (İmza Sirküsü) signatures loaded. Please upload an İmza Sirküsü in Input 1 first."}), 400

    sigs_by_id = {s["id"]: s for s in src_res["signatures"]}

    def _run_one(sig_obj: dict) -> dict:
        arr_entry = src_arrays.get(sig_obj["id"], {})
        src_img = arr_entry.get("isolated_bgra")
        if src_img is None:
            src_img = arr_entry.get("clean_white_bgr")
        if src_img is None and sig_obj.get("isolated_rgba_b64"):
            src_img = decode_base64_image(sig_obj["isolated_rgba_b64"], cv2.IMREAD_UNCHANGED)
        meta = {
            "id": sig_obj["id"],
            "group_id": sig_obj["group_id"],
            "signatory_name": sig_obj.get("signatory_name", ""),
            "signatory_title": sig_obj.get("signatory_title", ""),
            "specimen_index": sig_obj.get("specimen_index", 1),
            "source_file": sig_obj.get("source_file", ""),
            "page_num": sig_obj.get("page_num", 1),
            "ink_source": sig_obj.get("ink_source", "color"),
        }
        out = compare_target_and_source(target_img, src_img, source_meta=meta)
        out["source_signature_id"] = sig_obj["id"]
        return out

    if not source_sig_id or source_sig_id == "ALL":
        matches = [_run_one(s) for s in src_res["signatures"]]
        matches.sort(key=lambda m: m["similarity_pct"], reverse=True)
        return jsonify({
            "mode": "all",
            "best_match": matches[0],
            "matches": matches,
        })

    sig_obj = sigs_by_id.get(source_sig_id)
    if not sig_obj:
        return jsonify({"error": f"Source signature '{source_sig_id}' not found."}), 404

    result = _run_one(sig_obj)
    return jsonify({
        "mode": "single",
        "comparison": result,
    })


@app.route("/api/unet/status", methods=["GET"])
def unet_status():
    """Returns availability and metadata of the trained 2-channel PyTorch U-Net weights."""
    return jsonify(orchestrator.cleaner.get_unet_status())


@app.route("/api/gemini/ping", methods=["POST", "GET"])
def ping_gemini():
    """Verifies Gemini Neon API key and lists available Gemini Neon / Image / Flash models."""
    data = (request.json if request.is_json else request.form) or {}
    api_key = (data.get("gemini_api_key") or "").strip()
    model = (data.get("gemini_model") or "").strip()
    if api_key or model:
        gemini_client.configure(api_key=api_key or None, model=model or None)
    return jsonify(gemini_client.ping())


@app.route("/api/ollama/ping", methods=["POST", "GET"])
def ping_ollama():
    """Tests reachability of the configured Ollama server and returns available models."""
    data = (request.json if request.is_json else request.form) or {}
    host = (data.get("ollama_host") or "").strip()
    model = (data.get("ollama_model") or "").strip()
    token = data.get("ollama_token", None)
    if host or model or token is not None:
        ai_client.configure(
            host=host or None,
            token=token if token is not None else None,
            model=model or None
        )
    return jsonify(ai_client.ping(connect_timeout=3.5))

@app.route("/api/chat", methods=["POST"])
def chat_with_copilot():
    """AI Forensic Chatbot endpoint powered by Ollama."""
    data = request.json or {}
    user_message = data.get("message", "").strip()
    doc_context = data.get("context", None)
    history = data.get("history", [])

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    reply = ai_client.chat(
        user_message=user_message,
        document_context=doc_context,
        chat_history=history
    )
    return jsonify({"reply": reply})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("\n=================================================================", flush=True)
    print("[*] Document Signature Detection & Forensics Web Server Active", flush=True)
    print(f"[*] Access the Web UI at: http://localhost:{port}", flush=True)
    print(f"[*] Signature Database Loaded: {len(sig_db.entries)} stored specimens", flush=True)
    print(f"[*] Connected to Ollama at: {ai_client.host} (Model: {ai_client.model})", flush=True)
    print("=================================================================\n", flush=True)
    app.run(host="0.0.0.0", port=port, debug=False)
