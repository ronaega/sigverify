# Product Requirements Document (PRD)
## Signature Detection, Verification & Tampering Detection

| Field | Value |
|---|---|
| Status | Draft v0.1 |
| Date | 2026-11-05 |
| Owner | TBD |
| Related docs | `SYSTEM_DESIGN.md`, `ML_PIPELINE_SPEC.md`, `API_AND_UI_SPEC.md`, `ROADMAP_AND_TEST_PLAN.md` |

> Numbers marked *(proposed)* are starting points to agree with stakeholders and calibrate on real data. They are not measured results.

---

## 1. Background and problem

Organizations that process scanned paper documents (forms, circulars, agreements) must confirm that required signatures are present, that they belong to the claimed person, and that the document has not been altered. Today this is done by people comparing signatures by eye, which is slow, inconsistent and hard to audit.

This product automates the first pass and routes uncertain cases to human reviewers, with a web interface and a full audit trail.

## 2. Goals and non-goals

### Goals
1. **Signature detection:** find signature regions on scanned pages and crop them; separate real signatures from stamps/seals, initials, handwritten notes and printed text; flag signature fields that are empty.
2. **Signature verification:** compare a signature with the claimed person's reference signatures and return a **similarity score** (not a yes/no). Above the pass threshold → pass; borderline → manual review.
3. **Copy-paste / tampering detection:** detect pasted or duplicated signatures and signs of alteration on the page, and report them as scored risk indicators with reasons.
4. **Web interface** for upload, results, manual review, reference management and administration.
5. Every decision is **explainable and auditable**.

### Non-goals (v1)
- Making a legally binding determination of authenticity (the system supports reviewers; it does not replace them).
- Online/dynamic signatures captured on tablets (pen pressure and timing data).
- Validating cryptographic digital signatures or certificates (inputs are scanned pages).
- Reading the textual content of handwriting, or general identity-document verification.
- Real-time capture at the point of signing.

## 3. Users and personas

| Persona | Needs |
|---|---|
| **Document Reviewer** | Quickly see flagged items, compare signatures side by side, record a decision with a reason. |
| **Supervisor / QA Lead** | Monitor queue size and decision quality, handle escalations, sample-check auto-passed items. |
| **Administrator** | Manage users and roles, thresholds, retention, model versions; read the audit log. |
| **Integrator (API consumer)** | Submit documents programmatically and receive structured results. |

## 4. Scope and inputs

- **Input formats:** TIFF (multi-page), PDF, JPG, PNG.
- **Document type:** **scanned pages** (image content). PDFs are expected to be image-based scans.
- **Reference sources:** signature circulars and registered samples, loaded into a reference registry per person.

## 5. Functional requirements

### 5.1 Ingestion (ING)
| ID | Requirement |
|---|---|
| ING-1 | Accept TIFF, PDF, JPG, PNG through the web UI and API; support multi-page files. |
| ING-2 | Validate file type by content (not extension); enforce size and page limits; reject corrupt or encrypted files with a clear message. |
| ING-3 | For scanned PDFs, extract embedded page images at native resolution; record codec, DPI, bit depth and color mode per page. |
| ING-4 | Normalize orientation and deskew while keeping an exact mapping back to original page coordinates. |
| ING-5 | Flag pages below a configurable minimum resolution as low-confidence (target ≈ 300 DPI *(proposed)*). |
| ING-6 | Keep the original file immutable; derived artifacts must be reproducible from it. |

### 5.2 Signature detection (DET)
| ID | Requirement |
|---|---|
| DET-1 | Detect and localize regions with class `signature`, `stamp_seal`, `initials`, `handwritten_note`, `printed_text`, each with bounding box and confidence. |
| DET-2 | Crop each signature region; store the raw crop and a cleaned crop (printed lines removed, stamp overlap separated where possible). |
| DET-3 | Identify expected signature fields (anchors, templates or layout analysis) and associate detected regions to fields. |
| DET-4 | Flag a field with no signature as `MISSING_SIGNATURE`, and a field containing a non-signature mark as `WRONG_MARK_TYPE`. |
| DET-5 | Handle several signatures per page and per document. |

### 5.3 Signature verification (VER)
| ID | Requirement |
|---|---|
| VER-1 | Given a claimed person, compare the questioned signature with all of that person's reference signatures and return a calibrated score in [0, 1]. |
| VER-2 | Apply two configurable, versioned thresholds: score ≥ `T_high` → **PASS**; score ≤ `T_low` → **FAIL**; in between → **REVIEW**. |
| VER-3 | Reference registry: add, version, retire and quality-score references; enforce a minimum number per person (default 3 *(proposed)*). |
| VER-4 | The claimed identity comes from user input, an API parameter, or fields extracted from the document. *(Source to be confirmed, see Open Questions.)* |
| VER-5 | Missing or insufficient references → **REVIEW** with a reason code, never an automatic pass. |
| VER-6 | Show the explanation: score, references used, nearest reference, quality warnings. |

### 5.4 Copy-paste / tampering detection (TAMP)
| ID | Requirement |
|---|---|
| TAMP-1 | PDF container checks for scanned PDFs: extra image objects or annotations over the scan, incremental updates, metadata anomalies, text-layer vs image mismatch. |
| TAMP-2 | **Duplicate-signature detection:** compare a signature with other signatures of the same person and within the same document; near-identical matches (score ≥ `T_dup`) are flagged `COPY_SUSPECTED`. |
| TAMP-3 | Local paste/splice analysis on the signature crop and its surrounding context (noise, resolution, edge and background consistency). |
| TAMP-4 | Page-level copy-move and splicing localization with a heatmap. |
| TAMP-5 | Text-alteration indicators for configured key fields (amounts, dates, names). |
| TAMP-6 | Report a **forensic reliability** indicator per page (codec, DPI, bit depth) so low-trace inputs are not given a false all-clear. |
| TAMP-7 | Report tamper findings as scores with reasons; never present a standalone "forged" verdict. |

### 5.5 Decision (DEC)
| ID | Requirement |
|---|---|
| DEC-1 | Combine detection, verification, duplicate and tamper outputs into a per-signature verdict (`PASS` / `REVIEW` / `FAIL`) using the policy in section 7. |
| DEC-2 | The document verdict is the most severe of its signature and field verdicts. |
| DEC-3 | Every verdict carries all applicable reason codes (see `API_AND_UI_SPEC.md`). |

### 5.6 Manual review (REV)
| ID | Requirement |
|---|---|
| REV-1 | Prioritized review queue with filters and assignment. |
| REV-2 | Side-by-side, overlay and flicker comparison of the questioned signature with references; zoom and pan. |
| REV-3 | Decisions: accept, reject, escalate; a reason is required for any override of the system verdict. |
| REV-4 | Escalation to a second reviewer or supervisor. |
| REV-5 | Decisions are logged; they can optionally be exported as labeled feedback for model improvement. |

### 5.7 Web UI (UI) and Administration (ADM)
| ID | Requirement |
|---|---|
| UI-1 | Upload (single and batch), processing status, results list sorted by risk. |
| UI-2 | Page viewer with region overlays colored by class, field flags and a tamper heatmap toggle. |
| UI-3 | Export a document report (PDF/CSV/JSON). |
| ADM-1 | Manage users and roles (SSO/OIDC preferred). |
| ADM-2 | Edit thresholds with versioning; every change is audited. |
| ADM-3 | View model versions, queue health and audit events; configure retention. |

## 6. Non-functional requirements

| Area | Requirement |
|---|---|
| Performance | p95 processing ≤ 30 s per page, asynchronous *(proposed)*; UI interactions < 1 s for cached data. |
| Accuracy | See section 8. |
| Security | Role-based access, encryption in transit and at rest, hardened uploads, sandboxed file parsing, audit log. |
| Privacy | Signatures are sensitive personal data: data minimization, configurable retention, deletion on request. |
| Auditability | Every result is reproducible: store input hash, model versions, thresholds version, intermediate scores. |
| Reliability | Idempotent jobs with retries; availability ≥ 99.5% *(proposed)*; graceful degradation (see `SYSTEM_DESIGN.md`). |
| Explainability | Never show only a verdict: always show score, reasons and evidence. |
| Deployability | Containerized; on-prem or cloud (to be decided). |
| Accessibility | Keyboard-operable review screens; status not conveyed by color alone. |

## 7. Decision policy (default, configurable)

Per signature region the system produces: `S_ver` (similarity, higher = more similar), `S_dup` (duplicate score, higher = more identical to a previous signature), `S_tamp` (tamper score) and a scan-quality indicator.

| Condition | Verdict | Reason code |
|---|---|---|
| Expected field has no signature | REVIEW | `MISSING_SIGNATURE` |
| Field contains stamp/initials/note instead of a signature | REVIEW | `WRONG_MARK_TYPE` |
| No or too few references; low-quality references | REVIEW | `NO_REFERENCES` / `INSUFFICIENT_REFERENCES` / `REFERENCE_QUALITY_LOW` |
| `S_dup ≥ T_dup` | REVIEW | `COPY_SUSPECTED` |
| `S_tamp ≥ T_tamp` | REVIEW | `TAMPER_SUSPECTED` |
| Low resolution or low forensic reliability | REVIEW (or lower confidence on the affected check) | `LOW_RESOLUTION` / `LOW_FORENSIC_RELIABILITY` |
| `S_ver ≤ T_low` | FAIL | `LOW_SIMILARITY` |
| `T_low < S_ver < T_high` | REVIEW | `BORDERLINE_SIMILARITY` |
| `S_ver ≥ T_high` and no flags above | PASS | none |

Phase 1 policy: **FAIL results are also confirmed by a human** before any business action. Automatic action on FAIL is a later, explicit decision.

## 8. Success metrics *(proposed targets, to be agreed and calibrated)*

| Metric | Target |
|---|---|
| Signature detection mAP@0.5 | ≥ 0.90 |
| Stamp/initials mistaken for signature | < 3% |
| Missing-signature recall at ≥ 90% precision | ≥ 98% |
| False accept rate inside the PASS band (skilled forgeries) | ≤ 0.5% |
| Share of cases sent to manual review | ≤ 20% |
| Duplicate-signature detection recall on injected pasted copies | ≥ 95% |
| Reviewer time per reviewed case | reduced vs. baseline (baseline to measure in pilot) |

Verification metrics are reported separately for random, simple and skilled forgeries.

## 9. Assumptions and dependencies

- Scanned pages are available at usable resolution; scanner and codec details can be obtained.
- Reference signatures exist for the people being verified, or can be collected.
- Labeled data (or time to label it) is available; see `ML_PIPELINE_SPEC.md`.
- GPU capacity for inference (and training) is available.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Poor or too few reference signatures | Reference quality scoring, minimum count, route to REVIEW |
| Skilled forgeries pass automatically | Conservative `T_high`, shadow-mode pilot, QA sampling of PASS results |
| Scan traces destroyed (low DPI, bilevel, lossy codecs such as JBIG2) | Forensic reliability indicator, content-based checks, lower confidence flags |
| False alarms overwhelm reviewers | Calibrate on clean documents, track review rate, tune bands |
| Domain gap between public datasets and real documents | Fine-tune on internal data, synthetic data through the real scan pipeline |
| Privacy and compliance of signature data | RBAC, encryption, retention policy, audit |
| Reviewer over-trust in model scores | Show evidence, require reasons for overrides, QA sampling |

## 11. Open questions

1. How is the claimed identity provided (typed, API field, extracted from the document)?
2. Volume: pages per day, peak load, number of reviewers.
3. Scanner models, codecs (watch for lossy JBIG2) and typical DPI.
4. Where do references come from, and how many per person, of what quality?
5. Deployment: on-prem or cloud; any data-residency or regulatory constraints.
6. Languages and scripts of the signatures and form text.
7. Retention periods for documents, crops and decisions.
8. Should FAIL ever trigger automatic action, and who signs off on that?
