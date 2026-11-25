# ML Pipeline Specification
## Detection, Verification & Tampering Models

| Field | Value |
|---|---|
| Status | Draft v0.1 |
| Date | 2026-11-05 |
| Related docs | `PRD.md`, `SYSTEM_DESIGN.md`, `API_AND_UI_SPEC.md`, `ROADMAP_AND_TEST_PLAN.md` |

> Model and dataset names are starting points from general knowledge. Verify current availability, licenses and fit for your documents before relying on them. Targets are *(proposed)*.

---

## 1. Model inventory

| # | Model / module | Input | Output |
|---|---|---|---|
| M1 | Region detector | Page image (tiled) | Boxes with class (`signature`, `stamp_seal`, `initials`, `handwritten_note`, `printed_text`) + confidence |
| M2 | Field locator | Page image + OCR/layout | Expected signature fields with boxes (or template match) |
| M3 | Empty-field / mark-type classifier | Cleaned field crop | `empty` / `signature` / `other_mark` |
| M4 | Crop cleaner | Raw crop | Cleaned crop (printed lines removed, stamp separated) |
| M5 | Signature embedder | Cleaned crop | Embedding vector (writer-independent) |
| M6 | Verification scorer | Questioned embedding + reference embeddings | `S_ver` in [0, 1], calibrated |
| M7 | Duplicate detector | Signature crop + prior signatures | `S_dup` in [0, 1] |
| M8 | Tamper modules | Page, crop, container metadata | `S_tamp`, heatmap, reasons, forensic reliability |
| M9 | Decision engine | All scores + quality flags | Verdict + reason codes (rule-based, not learned) |

## 2. Data

### 2.1 Sources
- **Internal (most important):** real scanned documents from the target scanners, signature circulars and registered samples.
- **Public, for pretraining and benchmarking** (check licenses): signature verification sets such as CEDAR, GPDS, MCYT, BHSig260; document-signature detection such as Tobacco-800; document tampering sets such as DocTamper; general image forensics sets (e.g. CASIA v2, Columbia, CoMoFoD) for pretraining only.
- **Synthetic:** pasted, cloned and edited documents generated and then pushed through the **real print/scan/compression pipeline** (see 2.4).

### 2.2 Labeling schema
- **Region detection:** box + class for every signature, stamp/seal, initials, handwritten note; printed text blocks near signature fields.
- **Fields:** expected signature field boxes with a field key, and `signed` / `empty` / `other_mark` status.
- **Verification:** signature crops labeled with person id and `genuine` / `forgery` (with forgery type: random, simple, skilled).
- **Tampering:** pixel masks for pasted or edited regions; page-level `tampered` / `clean`; tamper kind.
- **Metadata per page:** scanner/source, DPI, codec, bit depth.

Tools: CVAT or Label Studio. Write annotation guidelines with examples and edge cases (overlapping stamp, partial signatures, initials vs short signatures) and measure inter-annotator agreement.

### 2.3 Splits (avoid leakage)
- Verification: split **by person** (writer-independent test set), never by image.
- Detection and tamper: split **by document and by source/scanner**, so the test set measures generalization to unseen layouts and scanners.
- Keep a frozen **golden test set** that is never used for tuning; add a separate calibration set for thresholds.

### 2.4 Synthetic tamper generation
- Paste signatures from other documents (with and without edge blending, resizing, rotation, brightness matching).
- Clone regions within a page (copy-move); duplicate a signature within a document.
- Edit text fields (replace digits and names), add whiteout and overwrite.
- Run every sample through printing/scanning simulation or real print-scan, plus the production compression (including JBIG2/CCITT/JPEG where they occur) so the training data matches production traces.
- Also generate **clean hard negatives**: clean scans with stamps overlapping signatures, stains, folds and printed lines.

## 3. Region detection (M1)

- **Architecture options:** YOLO-family or RT-DETR style detectors; check license terms (e.g. some YOLO implementations are AGPL; alternatives include YOLOX, torchvision detectors, RT-DETR).
- **Input handling:** tile large pages with overlap; merge boxes in original coordinates; keep native resolution for small signatures.
- **Augmentation:** rotation, scale, blur, noise, contrast, JPEG/JBIG2-like artifacts, random stamp overlays, line/fold artifacts.
- **Metrics:** mAP@0.5 and mAP@0.5:0.95 per class; confusion matrix between `signature`, `stamp_seal`, `initials`, `handwritten_note`.
- **Targets *(proposed)*:** signature mAP@0.5 ≥ 0.90; stamp/initials mistaken for signature < 3%.
- **Confidence handling:** low detector confidence adds `LOW_DETECTOR_CONFIDENCE`; it never auto-passes.

## 4. Field location and missing-signature check (M2, M3)

1. **Field location:** OCR anchors ("Signature", "Authorized by", names), layout models (e.g. LayoutLMv3-class) or fixed templates for standardized forms. Use templates where forms are stable; they are the most reliable.
2. **Cleaning (M4):** remove printed lines and labels by morphological filtering or a learned model; separate colored stamps by color channels, with a segmentation model for hard cases.
3. **Classification (M3):** classify the cleaned field crop as `empty` / `signature` / `other_mark`. A learned classifier is preferred to raw ink density, which is sensitive to stains and borders.
4. **Metrics:** precision/recall for `empty` field detection; target recall ≥ 98% at precision ≥ 90% *(proposed)*. Break down by form type and scan quality.

## 5. Signature verification (M5, M6)

### 5.1 Preprocessing
Grayscale, background normalization, crop to the ink bounding box, pad to fixed aspect ratio and resize, optional stroke thinning/binarization. Use the same preprocessing for references and questioned signatures.

### 5.2 Embedding model (M5)
- Writer-independent metric-learning model (Siamese with contrastive loss or triplet loss; CNN or small ViT backbone).
- Train with genuine/genuine positives and genuine/forgery negatives (including skilled forgeries where available).
- Pretrain on public datasets, then fine-tune on internal references and signatures.

### 5.3 Scoring (M6)
1. Embed the questioned signature and all of the person's references.
2. Compute similarities to each reference; aggregate (default: mean of the top-k similarities, k = min(3, number of references)); keep the nearest reference for explanation.
3. **Calibrate** the aggregate to a score in [0, 1] with Platt scaling or isotonic regression on the calibration set, so a given score means the same thing across models and over time.
4. Reference quality: compute a per-reference quality score (resolution, ink contrast, completeness, noise); down-weight or exclude poor references; require a minimum count (default 3).

### 5.4 Thresholds (`T_low`, `T_high`)
- Choose on a **validation set with realistic forgeries**, not random pairs only.
- `T_high`: set for a target false accept rate on skilled forgeries (e.g. ≤ 0.5% *(proposed)*).
- `T_low`: set so that rejects are almost always real mismatches, with the remaining band going to review.
- Report EER, FAR/FRR curves and **review rate** for the chosen thresholds, per forgery type and per scan quality tier.
- Thresholds are versioned in the database and changed only through an audited action.

## 6. Duplicate and copy detection (M7)

Genuine handwriting varies each time; an almost identical signature across documents is a warning sign.

1. **Candidates:** the same person's earlier signatures (and optionally other persons' signatures), plus other signatures in the same document. Use the vector index to retrieve candidates.
2. **Alignment:** align crops (ECC or keypoint-based) to remove translation, rotation and scale.
3. **Similarity:** normalized cross-correlation on aligned binary/gray crops, combined with embedding distance, into `S_dup`.
4. **Threshold `T_dup`:** estimate from the distribution of similarity between genuine repeated signatures of the same person; set `T_dup` above its upper tail (e.g. a high percentile *(proposed)*) so natural repetition is not flagged. Validate with injected pasted copies.
5. **Output:** `S_dup`, matched signature id, `COPY_SUSPECTED` when `S_dup ≥ T_dup`.

## 7. Tamper detection (M8)

Scanned pages mean image forensics plus a few PDF-structure checks. Output scores, heatmaps and reasons, never a standalone "forged" verdict.

### 7.1 PDF container checks (scanned PDFs)
- Extra image objects, annotations or overlays over the page scan.
- Incremental updates and modification dates later than creation; producer/software strings that do not match known scanners.
- Hidden OCR text layer vs the visible image.
- Record the image codec (JPEG, JBIG2, CCITT, JPEG2000).

### 7.2 Signature-level checks
- **Paste artifacts:** edge halos, background color/texture mismatch against the surrounding paper, different noise level or resolution, unnaturally uniform stroke width, missing pen-pressure variation, implausible interaction with printed lines.
- **Ink/toner cues:** useful when a pasted signature was printed and rescanned, since digital traces are mostly gone.

### 7.3 Page-level checks
- **Copy-move:** keypoint matching (SIFT/ORB) or block-based matching to find cloned regions.
- **Splicing/edit localization:** deep forensic models (ManTra-Net, MVSS-Net, TruFor, CAT-Net-style); mostly trained on natural images, so **fine-tune on document data**.
- **Noise and compression consistency:** noise residual maps, double-compression traces (JPEG sources). ELA alone is unreliable.
- **Scanner fingerprint:** build per-source profiles of noise, streaks, dust and color from known-good scans; flag regions or pages that deviate (needs per-source baselines).
- **Text alteration (configured fields):** font/glyph and baseline inconsistencies, whiteout patches, ink color differences, OCR confidence dips.

### 7.4 Forensic reliability indicator
Per page, from codec, DPI, bit depth and compression history (e.g. 1-bit CCITT/JBIG2 scans and heavily recompressed images get **low** reliability). Low reliability reduces confidence of image-forensic findings and is shown to reviewers; it must not produce a false all-clear.

**Note:** lossy JBIG2 can substitute similar-looking characters during scanning, which looks like tampering. Lower the confidence of text-alteration flags on JBIG2 pages.

### 7.5 Metrics
Pixel-level F1/IoU on heatmaps, page-level detection rate on injected tampering, and the **false alarm rate on clean documents**. Report by tamper kind, codec and DPI.

## 8. Score fusion and decision policy (M9)

Rule-based and fully deterministic (see `PRD.md` section 7). Inputs: detector class and confidence, field status, `S_ver`, `S_dup`, `S_tamp`, reference quality, scan-quality indicators. Outputs: verdict (`PASS` / `REVIEW` / `FAIL`) and all reason codes.

Why rule-based: transparent to reviewers and auditors, easy to change by configuration, no hidden interaction between models. Revisit a learned fusion model only after enough reviewed data exists.

## 9. Evaluation protocol

1. Evaluate every model on the frozen golden test set and on scanner-held-out subsets.
2. Verification: report per forgery type (random, simple, skilled), per scan quality tier, and per number of references.
3. Report confidence intervals and the number of samples behind each number.
4. End-to-end evaluation: run the full pipeline on documents with known outcomes; report PASS/REVIEW/FAIL distribution, false accepts inside PASS, review rate, and reviewer-confirmed outcomes.
5. Error analysis after each iteration: top false accepts, top false rejects, clustering by scanner, form type and overlap with stamps.
6. **Shadow mode** in the pilot: the system scores, humans decide independently; compare disagreement and tune thresholds before any reliance.

## 10. MLOps

- Experiment tracking (e.g. MLflow) and dataset versioning (e.g. DVC or equivalent); every model record links to its data version, code commit and metrics.
- Model registry with staged promotion (dev → staging → production) and one-click rollback.
- Regression suite: new models must not degrade metrics on the golden set beyond agreed tolerances.
- Drift monitoring and retraining triggers: new scanner/form version, shift in score distributions, rise in reviewer overrides.
- **Feedback loop:** reviewer decisions can become labels, but review sampling and reviewer bias must be handled (e.g. periodically label random samples, including PASS results).

## 11. ML risks

| Risk | Mitigation |
|---|---|
| Public-data models do not transfer to real scans | Fine-tune on internal data; synthetic data through the real pipeline |
| Thresholds tuned on random forgeries only | Include simple and skilled forgeries; report per type |
| Copy-paste passes verification because similarity is high | Dedicated `S_dup` check and `COPY_SUSPECTED` rule |
| Forensic models over-trigger on clean scans | Calibrate on clean documents; reliability indicator; REVIEW rather than FAIL |
| Label noise in forgery categories | Guidelines, double annotation on samples, agreement metrics |
| Feedback loop reinforces model biases | Random QA sampling, periodic relabeling |
