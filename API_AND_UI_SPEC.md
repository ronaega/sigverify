# API & UI Specification
## Signature Detection, Verification & Tampering Detection

| Field | Value |
|---|---|
| Status | Draft v0.1 |
| Date | 2026-11-05 |
| Related docs | `PRD.md`, `SYSTEM_DESIGN.md`, `ML_PIPELINE_SPEC.md`, `ROADMAP_AND_TEST_PLAN.md` |

---

## Part A: REST API

### A1. Conventions
- Base path `/v1`, JSON over HTTPS, UTF-8.
- Authentication: OIDC bearer tokens for UI users; scoped API keys for integrators.
- Processing is **asynchronous**: uploads return `202 Accepted` with a document id; clients poll or receive a webhook.
- **Idempotency:** `POST /v1/documents` accepts an `Idempotency-Key` header; the same key and file hash returns the existing document.
- IDs are opaque strings with a type prefix (`doc_`, `reg_`, `per_`, `ref_`, `rev_`).
- Coordinates are **pixels in the original page image**: `bbox = [x, y, width, height]`, origin top-left.
- Pagination: `?limit=` and `?cursor=`. Timestamps are ISO 8601 UTC.

### A2. Endpoints

| Method | Path | Purpose | Roles |
|---|---|---|---|
| POST | `/v1/documents` | Upload a TIFF/PDF/JPG/PNG (multipart). Optional fields: `claimed_person_id`, `form_template_id`, `callback_url`. | Reviewer, Integrator |
| GET | `/v1/documents` | List/search documents (filters: status, verdict, date, person). | Reviewer, Supervisor, Admin |
| GET | `/v1/documents/{id}` | Status and summary. | Reviewer, Supervisor, Admin, Integrator |
| GET | `/v1/documents/{id}/results` | Full structured result (see A3). | same |
| GET | `/v1/documents/{id}/pages/{n}/image` | Display rendition (supports tiles/zoom). | Reviewer, Supervisor, Admin |
| GET | `/v1/documents/{id}/pages/{n}/heatmap` | Tamper heatmap overlay. | Reviewer, Supervisor, Admin |
| GET | `/v1/regions/{id}/crop?variant=raw\|clean` | Signature crop. | Reviewer, Supervisor, Admin |
| GET | `/v1/documents/{id}/report?format=pdf\|csv\|json` | Exportable report. | Reviewer, Supervisor, Admin |
| POST | `/v1/persons` | Create a person. | Admin, Supervisor |
| GET | `/v1/persons/{id}` | Person with reference summary. | Reviewer, Supervisor, Admin |
| POST | `/v1/persons/{id}/references` | Add a reference signature (image upload). | Admin, Supervisor |
| PATCH | `/v1/persons/{id}/references/{ref_id}` | Retire or update status. | Admin, Supervisor |
| GET | `/v1/review-queue` | Review items (filters: status, priority, assignee, reason). | Reviewer, Supervisor |
| POST | `/v1/review-queue/{item_id}/claim` | Assign an item to myself. | Reviewer |
| POST | `/v1/review-queue/{item_id}/decision` | Submit decision: `accept`, `reject`, `escalate`, with `reason`. | Reviewer, Supervisor |
| GET | `/v1/admin/thresholds` | Current and historical thresholds. | Supervisor, Admin |
| PUT | `/v1/admin/thresholds` | Create a new threshold version (audited). | Admin |
| GET | `/v1/admin/models` | Active model versions and metrics. | Admin |
| GET | `/v1/audit-events` | Audit log (filters: actor, object, time). | Admin |
| GET | `/v1/health` | Service health. | internal |

### A3. Result object (`GET /v1/documents/{id}/results`)

```json
{
  "document_id": "doc_01H8X...",
  "status": "completed",
  "verdict": "REVIEW",
  "reasons": ["BORDERLINE_SIMILARITY"],
  "thresholds_version": "th_2026-11-05_1",
  "model_versions": {
    "detector": "det-1.2.0",
    "embedder": "sigemb-0.9.1",
    "tamper": "tamper-0.5.0"
  },
  "pages": [
    {
      "page": 1,
      "width_px": 2480,
      "height_px": 3508,
      "dpi": 300,
      "source": { "format": "pdf", "codec": "jbig2", "bit_depth": 1 },
      "forensic_reliability": "low",
      "tamper": { "score": 0.12, "reasons": [], "heatmap_url": "/v1/documents/doc_01H8X.../pages/1/heatmap" },
      "fields": [
        { "field_id": "fld_customer_signature", "bbox": [310, 2900, 700, 220], "status": "signed", "region_id": "reg_01" },
        { "field_id": "fld_officer_signature",  "bbox": [1500, 2900, 700, 220], "status": "MISSING_SIGNATURE", "region_id": null }
      ],
      "regions": [
        {
          "region_id": "reg_01",
          "class": "signature",
          "bbox": [322, 2915, 668, 190],
          "detector_confidence": 0.97,
          "claimed_person_id": "per_0042",
          "verification": {
            "score": 0.78,
            "band": "REVIEW",
            "references_used": 5,
            "nearest_reference_id": "ref_0042_3"
          },
          "duplicate": { "score": 0.31, "matched_id": null },
          "tamper": { "score": 0.08 },
          "verdict": "REVIEW",
          "reasons": ["BORDERLINE_SIMILARITY"]
        }
      ]
    }
  ]
}
```

### A4. Reason codes

| Code | Meaning |
|---|---|
| `MISSING_SIGNATURE` | Expected field is empty |
| `WRONG_MARK_TYPE` | Field contains a stamp, initials or note instead of a signature |
| `LOW_SIMILARITY` | `S_ver ≤ T_low` |
| `BORDERLINE_SIMILARITY` | `T_low < S_ver < T_high` |
| `COPY_SUSPECTED` | `S_dup ≥ T_dup` |
| `TAMPER_SUSPECTED` | `S_tamp ≥ T_tamp` |
| `NO_REFERENCES` / `INSUFFICIENT_REFERENCES` | Missing or too few references |
| `REFERENCE_QUALITY_LOW` | References too poor to rely on |
| `LOW_RESOLUTION` | Page below minimum DPI |
| `LOW_FORENSIC_RELIABILITY` | Source traces too weak for reliable forensics |
| `LOW_DETECTOR_CONFIDENCE` | Detection uncertain |

### A5. Errors
Standard HTTP codes with a JSON body `{ "error": { "code": "...", "message": "...", "details": {} } }`.
Examples: `400 invalid_file`, `401 unauthenticated`, `403 forbidden`, `404 not_found`, `409 idempotency_conflict`, `413 file_too_large`, `415 unsupported_format`, `422 encrypted_or_corrupt_file`, `429 rate_limited`.

### A6. Webhooks (optional)
`POST` to `callback_url` on `document.completed`, `document.failed`, `review.decided`; signed with an HMAC header; retried with backoff.

---

## Part B: Web UI

### B1. Principles
1. **Evidence over verdicts:** always show score, reasons and the images behind them.
2. **Make the common review fast:** keyboard shortcuts, default focus on the next item, minimal clicks.
3. **Uncertainty is visible:** low forensic reliability, low resolution and weak references are shown plainly, not hidden.
4. **Every action is attributable** and logged.
5. Status is never conveyed by color alone (add icons/labels).

### B2. Screens

| # | Screen | Contents |
|---|---|---|
| 1 | **Sign in** | SSO. |
| 2 | **Dashboard** | Queue size, oldest waiting item, review rate, PASS/REVIEW/FAIL shares, ingestion errors. |
| 3 | **Upload** | Drag-and-drop for single and batch; optional claimed person and form template; per-file validation and status. |
| 4 | **Documents list** | Table with status, verdict, reasons, person, date; filters and search; sort by risk. |
| 5 | **Document viewer** | Page image with zoom/pan; overlays by class (signature, stamp, initials, note); field flags (missing / wrong mark); tamper heatmap toggle; page source info (DPI, codec, forensic reliability); verdict and reason chips; export report. |
| 6 | **Review workspace** | See B3. |
| 7 | **Reference manager** | Search person; reference gallery with quality scores; add/retire references; warnings for too few or low-quality references; history of changes. |
| 8 | **Admin: thresholds & models** | Current `T_low`, `T_high`, `T_dup`, `T_tamp`, min DPI, min references; history and diff; model versions and metrics. |
| 9 | **Admin: users & roles** | Role assignment. |
| 10 | **Audit log** | Filterable events with actor, object, time and details. |

### B3. Review workspace (wireframe)

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Doc doc_01H8X · p.1 · Field: customer_signature · Person: per_0042       │
│ Verdict: REVIEW  [BORDERLINE_SIMILARITY]   Score 0.78  (T_low .55 / T_high .85)
├───────────────────────────────┬──────────────────────────────────────────┤
│ QUESTIONED (zoomable)         │ REFERENCES (5)   [nearest ★]             │
│ ┌───────────────────────────┐ │ ┌────────┐ ┌────────┐ ┌────────┐         │
│ │        signature          │ │ │ ref 1  │ │ ref 2  │ │ ref 3★ │ ...     │
│ └───────────────────────────┘ │ └────────┘ └────────┘ └────────┘         │
│ View: [Side-by-side][Overlay][Flicker]  Raw/Clean toggle                  │
├───────────────────────────────┴──────────────────────────────────────────┤
│ Flags: Duplicate score 0.31 (ok) · Tamper 0.08 (ok) · Page reliability: LOW (1-bit scan)
│ Context: [show page with region highlighted]                              │
├──────────────────────────────────────────────────────────────────────────┤
│ Decision: [A] Accept   [R] Reject   [E] Escalate    Reason: [__________▾] │
│ Notes: [____________________________]                  [Submit & next ▶] │
└──────────────────────────────────────────────────────────────────────────┘
```

Interaction details:
- Shortcuts: `A` accept, `R` reject, `E` escalate, `N`/`P` next/previous item, `O` overlay, `F` flicker, `H` heatmap, `[`/`]` previous/next reference.
- Submitting a decision that **overrides** the system verdict requires a reason from a configurable list plus optional notes.
- Escalation sends the item to the supervisor queue with the reviewer's note.
- Show reviewer time per item for QA statistics (not as a performance ranking tool by default).
- Show warnings prominently: `NO_REFERENCES`, `REFERENCE_QUALITY_LOW`, `LOW_RESOLUTION`, `LOW_FORENSIC_RELIABILITY`.

### B4. Roles and permissions

| Capability | Reviewer | Supervisor | Admin | Integrator (API) |
|---|---|---|---|---|
| Upload documents | ✔ | ✔ | ✔ | ✔ |
| View results and images | ✔ | ✔ | ✔ | results only |
| Decide review items | ✔ | ✔ | – | – |
| Handle escalations | – | ✔ | – | – |
| Manage references | – | ✔ | ✔ | – |
| Edit thresholds | – | – | ✔ | – |
| Manage users/roles, view audit log | – | – | ✔ | – |
| Export reports | ✔ | ✔ | ✔ | ✔ (JSON) |

Principle of least privilege; reference signature access is logged.

### B5. Non-functional UI requirements
- Large TIFF/PDF pages load via tiled/deep-zoom rendering; first tile < 2 s *(proposed)*.
- Keyboard operable review workflow; visible focus; labels in addition to color.
- Responsive for desktop-class screens; tablets supported for viewing, not required for review.
- Internationalization-ready strings; date/time shown in the user's time zone.
- Session timeout and re-authentication aligned with security policy.
