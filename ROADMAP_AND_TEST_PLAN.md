# Roadmap & Test Plan
## Signature Detection, Verification & Tampering Detection

| Field | Value |
|---|---|
| Status | Draft v0.1 |
| Date | 2026-11-05 |
| Related docs | `PRD.md`, `SYSTEM_DESIGN.md`, `ML_PIPELINE_SPEC.md`, `API_AND_UI_SPEC.md` |

> Durations are indicative for a small team (about 2 ML engineers, 1-2 backend engineers, 1 frontend engineer, 1 product/QA) and depend heavily on data availability.

---

## 1. Milestones

| Milestone | Indicative timing | Focus | Exit criteria |
|---|---|---|---|
| **M0: Discovery & data** | Weeks 1-3 | Answer open questions, collect sample scans and reference circulars, define labeling schema and guidelines, set up labeling tool, baseline experiments | Open questions in `PRD.md` answered or decided; ≥ first labeled batch; initial data inventory per scanner/codec/DPI |
| **M1: Foundations & detection** | Weeks 3-8 | Ingestion (TIFF/PDF/JPG/PNG), storage, queue, auth skeleton, document viewer, region detector v0, field location, missing-signature check v0 | End-to-end upload → detected regions in viewer; detection metrics reported on golden set; ingestion handles all four formats and rejects bad files |
| **M2: Verification MVP** | Weeks 7-13 | Reference registry, embedder, scoring + calibration, thresholds service, review queue and workspace, audit log | Score and band per signature; reviewers can decide items; thresholds versioned; verification metrics per forgery type reported |
| **M3: Tamper detection & fusion** | Weeks 12-18 | PDF container checks, duplicate detector, signature-level paste checks, page-level copy-move/splicing, forensic reliability indicator, decision engine with all reason codes | Injected-tamper test set results reported; false alarms on clean documents within agreed bound; full decision policy implemented |
| **M4: Hardening & shadow pilot** | Weeks 18-24 | Security review, performance and load tests, monitoring and drift alerts, shadow-mode pilot with real reviewers, threshold tuning | Pilot report: disagreement analysis, review rate, false-accept estimate; go/no-go decision |
| **M5: Production rollout** | After M4 | Gradual rollout, runbooks, training for reviewers and supervisors, retraining cadence | Production SLOs met; support and on-call in place |

## 2. Backlog by epic (high level)

**E1: Ingestion & storage**
- Upload validation by content type, size/page limits, encrypted file handling
- Page extraction (multi-page TIFF, embedded images from scanned PDFs at native resolution)
- Source metadata capture (codec, DPI, bit depth) and low-resolution flag
- Orientation/deskew with coordinate transform storage

**E2: Detection**
- Labeling schema, tool and guidelines; initial dataset
- Region detector (5 classes), tiling for large pages
- Field locator (templates first, then OCR/layout-based)
- Crop cleaner (line removal, stamp separation)
- Empty-field / wrong-mark classifier

**E3: Verification**
- Reference registry with quality scoring and versioning
- Embedding model training and evaluation (writer-independent)
- Aggregation, calibration and threshold selection tooling
- Verification explanation payload (nearest reference, references used)

**E4: Tamper detection**
- PDF container checks
- Duplicate-signature detector with candidate retrieval and alignment
- Signature-level paste artifact checks
- Page-level copy-move and splicing models, heatmaps
- Scanner fingerprint profiles (per source)
- Synthetic tamper data generation through the real scan pipeline

**E5: Decision & review**
- Deterministic decision engine and reason codes
- Review queue, workspace, escalation, override reasons
- Feedback export for model improvement

**E6: Web UI & API**
- Upload, documents list, viewer with overlays and heatmap toggle
- Reference manager, admin thresholds/models/users, audit log
- Report export (PDF/CSV/JSON), webhooks

**E7: Platform & MLOps**
- CI/CD, environments, infrastructure as code
- Model registry, experiment tracking, dataset versioning
- Observability and drift monitoring
- Backups, restore drills, runbooks

**E8: Security & compliance**
- Threat model and upload hardening review
- RBAC, encryption, secret management
- Retention and deletion workflow; privacy review of signature data

## 3. Test strategy

| Level | What is tested | Examples | Gate |
|---|---|---|---|
| **Unit** | Pure logic | Decision engine rules for every row of the policy table; coordinate transforms; threshold band assignment; reason code assembly | Required to merge |
| **Component** | Individual services | Ingestion on all four formats including malformed/encrypted/oversized files; crop cleaner on synthetic lines/stamps; duplicate detector on injected copies | Required to merge |
| **Model regression** | Metrics on the frozen golden set | mAP per class; verification EER and FAR/FRR per forgery type; tamper F1 and false alarm rate on clean docs | Must not degrade beyond agreed tolerance to promote a model |
| **Integration** | Services together | Upload → results with a known document set; queue retries and idempotency; threshold version recorded on verdicts | Required before release |
| **End-to-end / UI** | Full workflows | Upload, view overlays, review and decide, escalate, edit thresholds (audited), export report | Required before release |
| **Performance & load** | Latency and throughput | p95 per page, GPU batching efficiency, queue behavior under load, large multi-page TIFF | Meets targets in `PRD.md` section 6 |
| **Security** | Hardening | Fuzzing of file parsers, decompression bomb tests, authz tests per role, injection tests, dependency/image scans | No open high-severity findings |
| **Usability / UAT** | With real reviewers | Time per case, error rate, clarity of reasons, workspace ergonomics | Reviewer sign-off at M4 |
| **Shadow pilot** | Real-world accuracy | System vs human decisions side by side without influencing outcomes | Pilot report accepted |

### Test data sets
- **Golden set (frozen):** labeled real scans, split by person and by scanner; never used for tuning.
- **Calibration/validation set:** for thresholds and calibration only.
- **Injected-tamper set:** pasted, cloned and edited documents passed through the real scan/compression pipeline.
- **Clean hard negatives:** stamps overlapping signatures, stains, folds, printed lines, low-quality scans.
- **Edge-case pack:** rotated pages, multi-page TIFFs, 1-bit scans, JBIG2/CCITT/JPEG2000 PDFs, very large pages, empty pages, pages with several signatures.

## 4. Acceptance criteria (summary)

| Area | Criteria *(proposed, confirm before M2)* |
|---|---|
| Detection | Signature mAP@0.5 ≥ 0.90; stamp/initials mistaken for signature < 3% |
| Missing signatures | Recall ≥ 98% at precision ≥ 90% |
| Verification | False accept rate inside PASS band ≤ 0.5% on skilled forgeries; review rate ≤ 20%; metrics reported per forgery type |
| Duplicates | Recall ≥ 95% on injected pasted copies at agreed false-alarm rate |
| Tampering | Page-level detection rate and clean-document false alarm rate meet agreed bounds, reported per codec/DPI |
| Auditability | 100% of verdicts store model versions, thresholds version and intermediate scores |
| Performance | p95 ≤ 30 s per page (async) |
| Security | Pen-test and review passed; RBAC verified per role |

## 5. Definition of done (per feature)

1. Code reviewed and merged with unit and component tests.
2. Documented in the relevant spec file; API changes reflected in `API_AND_UI_SPEC.md`.
3. For model changes: metrics on golden set recorded in the registry, regression gate passed.
4. Observability added (logs, metrics, alerts where relevant).
5. Security and privacy impact considered; audit events emitted for sensitive actions.
6. Demoed to a reviewer or product owner for UI-facing features.

## 6. Shadow pilot and rollout plan

1. **Shadow mode:** the system scores every document but human reviewers decide independently as today.
2. **Compare:** disagreements, review rate at candidate thresholds, estimated false accepts (via independent re-review of a sample of PASS cases).
3. **Tune:** adjust `T_low`, `T_high`, `T_dup`, `T_tamp` and per-source settings; fix top error clusters.
4. **Assisted mode:** reviewers see system output and decide; PASS cases are still sampled for QA.
5. **Selective automation (optional, later):** automatic PASS for low-risk document types only, with continued sampling; automatic action on FAIL only with explicit sign-off.
6. **Rollback:** thresholds and models can be rolled back instantly; keep manual process as fallback.

## 7. Risk register

| # | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Insufficient labeled data or references | High | High | Start labeling in M0; synthetic data; prioritize highest-volume forms | ML lead |
| R2 | Scan traces too weak for forensic checks (bilevel, lossy codecs) | Medium | High | Forensic reliability indicator; content-based checks; request better scan settings | ML lead / Ops |
| R3 | Skilled forgeries accepted | Medium | High | Conservative `T_high`; skilled forgeries in evaluation; QA sampling of PASS | Product / ML |
| R4 | Review volume too high | Medium | Medium | Calibrate on clean docs; tune bands; improve hard-negative training | Product / ML |
| R5 | Domain shift (new scanner/form) | High | Medium | Drift monitoring; per-source baselines; retraining trigger | ML / Platform |
| R6 | Privacy or compliance gaps for signature data | Medium | High | Early privacy review; RBAC, encryption, retention policy | Security |
| R7 | Reviewer over-trust or under-trust | Medium | Medium | Evidence-first UI; override reasons; training; QA sampling | Product |
| R8 | Scope creep (extra document types, automatic actions) | Medium | Medium | Phase gates; explicit decisions recorded | Product |
| R9 | License constraints on models/datasets | Medium | Medium | License review before adoption; prefer permissive alternatives | Tech lead |
| R10 | Infrastructure cost (GPU) | Medium | Medium | Batching, ONNX/TensorRT optimization, autoscaling | Platform |

## 8. Decisions needed before M2

1. How the claimed identity is provided (typed, API, extracted from document).
2. Deployment target (on-prem or cloud) and data-residency requirements.
3. Reference sources, minimum references per person, and who maintains them.
4. Retention periods for documents, crops, decisions and audit data.
5. Review team structure and escalation path.
6. Whether any automatic action on PASS/FAIL is ever allowed, and who approves it.
7. Scanner/codec standards for new scans (target DPI, avoid lossy bilevel codecs where possible).
