# System Design
## Signature Detection, Verification & Tampering Detection

| Field | Value |
|---|---|
| Status | Draft v0.1 |
| Date | 2026-11-05 |
| Related docs | `PRD.md`, `ML_PIPELINE_SPEC.md`, `API_AND_UI_SPEC.md`, `ROADMAP_AND_TEST_PLAN.md` |

> Technology choices below are proposals. Check licenses and fit before committing.

---

## 1. Design goals

1. Correct and **explainable** results, with every decision reproducible.
2. Asynchronous processing that scales with document volume.
3. Strict separation of **original data** (immutable) from **derived data** (reproducible).
4. Safe handling of untrusted uploads and sensitive personal data.
5. Models and thresholds are **versioned and swappable** without redeploying the whole system.

## 2. Architecture overview

```
┌──────────────┐   HTTPS    ┌──────────────────────┐      ┌──────────────┐
│ Web UI (SPA) │ ─────────► │ API / Backend (REST) │ ───► │ Auth (OIDC)  │
└──────────────┘            └──────────┬───────────┘      └──────────────┘
                                       │ enqueue jobs
                                ┌──────▼───────┐
                                │  Job queue   │
                                └──────┬───────┘
        ┌──────────────────────────────┼───────────────────────────────┐
 ┌──────▼──────┐   ┌─────────────┐  ┌──▼───────────┐  ┌────────────────▼─┐
 │ Ingestion   │   │ Vision / ML │  │ Tamper       │  │ Decision engine  │
 │ workers     │   │ workers GPU │  │ workers      │  │ (policy + fusion)│
 └──────┬──────┘   └──────┬──────┘  └──────┬───────┘  └────────┬─────────┘
        └─────────────────┴────────────────┴───────────────────┘
                     │                               │
          ┌──────────▼──────────┐          ┌─────────▼─────────┐
          │ Object storage      │          │ PostgreSQL        │
          │ originals, pages,   │          │ (+ vector index)  │
          │ crops, heatmaps     │          │ metadata, results │
          └─────────────────────┘          └───────────────────┘
```

## 3. Components

| Component | Responsibility | Proposed tech |
|---|---|---|
| **Web UI** | Upload, results, review workspace, reference manager, admin | React + TypeScript; deep-zoom image viewer (e.g. OpenSeadragon) |
| **API / Backend** | REST API, authz, job submission, result assembly | Python + FastAPI |
| **Auth** | SSO, roles | OIDC provider (e.g. Keycloak or the organization's IdP) |
| **Job queue / orchestrator** | Reliable async execution, retries, priorities | Celery + Redis/RabbitMQ, or Temporal for durable workflows |
| **Ingestion workers** | Validate, extract page images, normalize, record source metadata | pikepdf / PyMuPDF, tifffile, Pillow, OpenCV |
| **Vision/ML workers** | Region detection, field location, cleaning, embeddings | PyTorch → ONNX Runtime / Triton on GPU |
| **Tamper workers** | Container checks, duplicate search, local and page-level forensics | Python + OpenCV + PyTorch |
| **Decision engine** | Fuse scores, apply thresholds, produce verdict and reason codes | Pure Python library, deterministic and unit-tested |
| **Reference registry** | Per-person reference signatures, quality scores, versions | PostgreSQL + object storage (+ vector index) |
| **Storage** | Originals, page images, crops, heatmaps; metadata and results | S3-compatible store (e.g. MinIO); PostgreSQL |
| **Observability** | Logs, metrics, traces, drift monitoring | OpenTelemetry, Prometheus, Grafana |

## 4. Processing pipeline

Each stage reads and writes through storage so stages can be retried independently.

1. **Ingest:** validate by content type, enforce limits, hash the file, store the immutable original. Reject corrupt or encrypted files.
2. **Extract pages:** for scanned PDFs, extract embedded images at native resolution rather than re-rendering; split multi-page TIFFs. Record per page: format, codec, DPI, bit depth, color mode.
3. **Normalize:** apply orientation, auto-rotate, deskew, convert to a standard working representation. Keep the transform so every coordinate maps back to the original page.
4. **Page-level container checks (PDF):** extra image objects or annotations over the scan, incremental updates, metadata anomalies, text-layer vs image mismatch.
5. **Layout and field location:** find expected signature fields (OCR anchors, layout model or templates).
6. **Region detection and classification:** signature / stamp_seal / initials / handwritten_note / printed_text with boxes and confidence.
7. **Crop and clean:** raw crop plus cleaned crop (remove printed lines, separate overlapping stamps by color or segmentation); normalize size and padding.
8. **Missing-signature and wrong-mark checks** per expected field.
9. **Verification:** embed the cleaned crop, compare against the claimed person's references, aggregate and calibrate to `S_ver`.
10. **Duplicate search:** compare with the person's other signatures and with other signatures in the same document to get `S_dup`.
11. **Tamper analysis:** local paste/splice analysis on the crop and context, page-level copy-move and splicing heatmap, optional text-alteration checks, forensic reliability indicator → `S_tamp`.
12. **Decision:** fuse scores per the policy in `PRD.md` section 7; produce verdicts and reason codes.
13. **Review (if needed):** create review items; reviewer decisions are stored and audited.

## 5. Coordinate system and image rules

- All stored coordinates are **pixels in the original extracted page image**, as `[x, y, width, height]`, origin top-left.
- Any resize, rotation or deskew is recorded as an affine transform stored with the page so crops and overlays can be mapped both ways.
- Never re-encode the original page image lossily for analysis. Forensic stages read the original pixels; only the viewer gets display renditions (tiled or downscaled).
- Large pages are processed in tiles for detection; results are merged in original coordinates.

## 6. Data model (core tables)

```sql
documents(id, original_object_key, sha256, format, uploaded_by, uploaded_at,
          status, verdict, thresholds_version, retention_until)

pages(id, document_id, page_no, width_px, height_px, dpi, bit_depth, color_mode,
      codec, forensic_reliability, transform_json, image_object_key)

fields(id, page_id, field_key, bbox, status)               -- expected signature fields

regions(id, page_id, field_id NULL, class, bbox, detector_confidence,
        raw_crop_key, clean_crop_key)

persons(id, external_ref, display_name)

reference_signatures(id, person_id, image_key, quality_score, version,
                     status, source, added_by, added_at)

verifications(id, region_id, person_id, s_ver, band, references_used_json,
              nearest_reference_id, model_version)

duplicates(id, region_id, s_dup, matched_region_or_ref_id, model_version)

tamper_findings(id, page_id, region_id NULL, kind, score, heatmap_key,
                reasons_json, model_version)

verdicts(id, region_id NULL, field_id NULL, document_id, verdict,
         reason_codes_json, thresholds_version, created_at)

reviews(id, verdict_id, reviewer_id, decision, reason, escalated_to NULL, decided_at)

thresholds(version, t_low, t_high, t_dup, t_tamp, min_dpi, min_references,
           changed_by, changed_at, note)

model_versions(id, kind, name, version, artifact_key, metrics_json, activated_at)

audit_events(id, actor_id, action, object_type, object_id, details_json, at)
```

Notes:
- `verdicts` keep the exact `thresholds_version` and model versions used, so results are reproducible and comparable across threshold changes.
- Embeddings for references and signatures can live in PostgreSQL with a vector index (e.g. pgvector) or a dedicated vector store if volume demands.

## 7. Security and privacy

| Area | Design |
|---|---|
| Upload hardening | Validate by magic bytes, size and page limits, decompression-bomb guards, reject encrypted/password-protected files, scan for malware if policy requires |
| Sandboxing | Parse PDFs and TIFFs in isolated, resource-limited worker containers with no outbound network |
| Authentication | OIDC/SSO; short-lived tokens; API keys for integrators, scoped and rotatable |
| Authorization | Role-based access (Reviewer, Supervisor, Admin, Integrator); reference signatures editable only by authorized roles |
| Encryption | TLS in transit; encryption at rest for object storage and database |
| Audit | Immutable audit log of uploads, views of references, decisions, threshold and role changes |
| Privacy | Signatures are sensitive personal data: minimize copies, configurable retention, deletion workflow, access logging |
| Secrets | Secret manager, no secrets in images or repos |
| Model supply chain | Models from a controlled registry, checksummed, license-checked |

## 8. Scalability and performance

- Stateless API; scale horizontally behind a load balancer.
- GPU workers batch crops for embedding and detection; autoscale on queue depth.
- Jobs are **idempotent** (keyed by document id + stage + model version) with retries and dead-letter handling.
- Backpressure: queue limits and per-user rate limits; large batches get lower priority than interactive uploads.
- Cache display renditions and tiles for the viewer.

## 9. Observability and monitoring

- Structured logs with a correlation id per document.
- Metrics: stage latency, queue depth, failure rate, review rate, band distribution of `S_ver`, proportion of low-reliability pages.
- **Drift monitoring:** track score distributions, detector confidence and band shares by scanner/source over time; alert on shifts (new scanner, new form version, codec change).
- Quality monitoring: sample PASS results for QA review; track reviewer overrides against system verdicts.

## 10. Deployment

- Docker images per service; Kubernetes (or equivalent) for orchestration; on-prem or cloud to be decided.
- Environments: dev, staging, production; staging holds a de-identified or synthetic dataset.
- CI/CD with unit, integration and model-regression tests (see `ROADMAP_AND_TEST_PLAN.md`).
- Model registry with versioned artifacts and metrics; activation of a model or threshold set is an explicit, audited action with rollback.
- Infrastructure as code; backup and restore tested for database and object storage.

## 11. Failure modes and graceful degradation

| Situation | Behavior |
|---|---|
| Unreadable or corrupt file | Reject at ingest with a clear error |
| Low resolution or bilevel scan | Process, mark `LOW_RESOLUTION` / low forensic reliability, lower confidence of affected checks, route to REVIEW when it matters |
| Lossy codec (e.g. JBIG2) suspected | Record codec; reduce confidence of text-alteration flags |
| No expected fields known for the form | Detect regions only; skip missing-signature check and say so in the result |
| No or insufficient references | REVIEW with `NO_REFERENCES` / `INSUFFICIENT_REFERENCES` |
| Model worker unavailable | Retry with backoff; document stays `processing`; never emit a partial PASS |
| Model or threshold change mid-batch | Results carry their version; re-run is explicit |

## 12. Key decisions and alternatives

| Decision | Chosen | Alternative | Reason |
|---|---|---|---|
| Verification output | Calibrated similarity score with two thresholds | Binary classifier | Matches requirement; supports a human-review band |
| Verification model | Writer-independent embedding (Siamese/triplet) | Per-person classifiers | Works for people not seen in training; no retrain per person |
| Duplicate check | Explicit `S_dup` against prior signatures | Rely on `S_ver` only | A pasted copy scores *high* similarity; it needs its own check |
| Tamper output | Scores + heatmap + reasons | Binary "forged" flag | Forensic evidence is probabilistic and input-dependent |
| Processing | Asynchronous queue | Synchronous API | Variable latency, GPU batching, retries |
| Originals | Immutable | Overwrite after normalization | Reproducibility and forensics |
