"""
Trial Runner for Signature Detection, Verification & Tampering Detection Pipeline.
Executes M1-M9 on C:\\Users\\ronae\\Downloads\\sertif (t1.jpeg - t7.jpeg)
and writes the structured evaluation report to trial_results.json.
"""

import os
import sys
import glob
import json
import cv2
from typing import Dict, Any

# Ensure local package import
sys.path.insert(0, os.path.abspath("."))
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
from src.pipeline.runner import PipelineOrchestrator

def main():
    sertif_dir = r"C:\Users\ronae\Downloads\sertif"
    if not os.path.exists(sertif_dir):
        print(f"Error: Directory not found: {sertif_dir}")
        sys.exit(1)

    image_files = sorted(glob.glob(os.path.join(sertif_dir, "t*.jpeg")))
    if not image_files:
        print(f"Error: No trial images found in {sertif_dir}")
        sys.exit(1)

    print(f"Found {len(image_files)} trial certificate images.")
    orchestrator = PipelineOrchestrator(thresholds_version="th_2026-11-09_v1")

    # Step 1: Initialize Reference Registry from golden baseline (t1.jpeg)
    baseline_img_path = os.path.join(sertif_dir, "t1.jpeg")
    baseline_img = cv2.imread(baseline_img_path)
    bh, bw = baseline_img.shape[:2]

    # Crop reference signatures for the two official signatories
    # Left: Assaat Handayono (Ketua TIM Penguji)
    crop_assaat = baseline_img[int(bh * 0.77) : int(bh * 0.91), int(bw * 0.10) : int(bw * 0.45)]
    orchestrator.register_reference("Assaat Handayono", "ref_assaat_gold_01", crop_assaat)

    # Right: Drs. SUGENG RIYONO, M.Pd. (Kepala Sekolah)
    crop_sugeng = baseline_img[int(bh * 0.77) : int(bh * 0.91), int(bw * 0.58) : int(bw * 0.93)]
    orchestrator.register_reference("Drs. SUGENG RIYONO, M.Pd.", "ref_sugeng_gold_01", crop_sugeng)

    print("Reference signatures registered for: 'Assaat Handayono' and 'Drs. SUGENG RIYONO, M.Pd.'\n")

    all_results: Dict[str, Any] = {
        "batch_id": "trial_sertif_batch_01",
        "total_documents": len(image_files),
        "documents": []
    }

    print("=" * 115)
    print(f"{'Doc ID':<8} | {'Student Name':<24} | {'Hafal':<10} | {'Ver Penguji':<12} | {'Ver Kepsek':<12} | {'S_dup':<7} | {'Verdict':<8} | {'Reason Codes'}")
    print("=" * 115)

    for img_path in image_files:
        doc_name = os.path.basename(img_path)
        doc_id = os.path.splitext(doc_name)[0]

        result = orchestrator.process_document(img_path, doc_id)
        api_dict = orchestrator.to_api_spec_dict(result)
        all_results["documents"].append(api_dict)

        # Extract values for table display
        meta = result.extracted_metadata
        student = meta.get("student_name", "Unknown")[:24]
        hafal = "1 Juz" if "1" in meta.get("juz_memorized", "") else ("4 Juz" if "4" in meta.get("juz_memorized", "") else "-")

        v_penguji = result.verifications.get("sig_fld_ketua_penguji")
        s_penguji = f"{v_penguji.score:.2f} ({v_penguji.band})" if v_penguji else "N/A"

        v_kepsek = result.verifications.get("sig_fld_kepala_sekolah")
        s_kepsek = f"{v_kepsek.score:.2f} ({v_kepsek.band})" if v_kepsek else "N/A"

        d_kepsek = result.duplicates.get("sig_fld_kepala_sekolah")
        s_dup = f"{d_kepsek.score:.2f}" if d_kepsek else "-"

        reasons_str = ", ".join(result.reason_codes) if result.reason_codes else "None"
        print(f"{doc_id:<8} | {student:<24} | {hafal:<10} | {s_penguji:<12} | {s_kepsek:<12} | {s_dup:<7} | {result.verdict:<8} | {reasons_str}")

    print("=" * 115)

    # Save to trial_results.json
    out_file = "trial_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\nDetailed API-compliant evaluation results exported to: {os.path.abspath(out_file)}")

if __name__ == "__main__":
    main()
