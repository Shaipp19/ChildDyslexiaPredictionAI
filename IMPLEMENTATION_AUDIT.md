# ChildHandwritingAI Implementation Audit

- **Audit date:** 2026-12-12
- **Target:** KADYSNET Personalized Handwriting Assessment prototype
**Scope:** Read-only review of the existing application. No application code or
completed functionality was changed. The only requested deliverable from this
audit is this document.

## Executive summary

ChildHandwritingAI is an existing local full-stack application: FastAPI serves
image/OCR APIs and a static HTML/CSS/JavaScript workbench. It already provides
image upload, quality checks, preprocessing comparisons, line segmentation and
manual correction, a lazy-loaded CPU TrOCR model, page/line transcription,
manual ground-truth annotations, writer-level data splits, and OCR evaluation
reports.

It does **not** yet implement an assessment domain. There are no assessment
prompts, task types, participant profiles, assessment sessions, repeated
assessment history, reference-versus-observed assessment results, review
queue, model disagreement analysis, or participant/assessment reports. OCR
supports one configured model, and the current annotation/evaluation stores do
not implement append-only review decisions or approval-gated test ground truth.

Persistence is filesystem JSON, not a database. The current writer-independent
split service and raw OCR/ground-truth services are useful integration points,
but their existing data contracts should not be mistaken for participant,
assessment, reviewer, or approval models.

## Existing project structure

The Git-tracked project contains 66 files: 34 Python files, 13 Python test
modules plus one image fixture, and seven web assets.

```text
ChildHandwritingAI/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── pytest.ini
├── data/
│   ├── annotations/          # JSON OCR records and ground-truth annotations
│   ├── line_crops/           # Generated line crops
│   ├── processed_images/     # Variants, overlays, and deskewed pages
│   └── raw_images/           # Uploaded source images
├── models/
│   └── checkpoints/          # Local Hugging Face model cache
├── reports/
│   └── experiments/          # Generated OCR evaluation reports
├── src/childhandwritingai/
│   ├── api/
│   │   ├── app.py            # FastAPI app factory, router wiring, static UI
│   │   └── routes/           # Health, images, segmentation, OCR, annotations, evaluation
│   ├── core/                 # Settings, application exceptions, logging
│   ├── models/               # TrOCR engine and lazy model manager
│   └── services/
│       ├── imaging/          # Ingestion, preprocessing, quality, segmentation
│       └── ocr/              # Recognition, JSON stores, metrics, splits, reports
├── tests/
│   ├── fixtures/             # Fox and Grapes handwriting sample
│   └── test_*.py             # 13 test modules
└── web/
    ├── index.html            # Upload, image review, OCR, annotation workbench
    ├── history.html          # Saved OCR history
    ├── evaluation.html       # Writer splits and OCR evaluation
    ├── css/styles.css
    └── js/                   # Workbench, history, and evaluation behavior
```

### Entry points and technology

- `src/childhandwritingai/main.py` exposes the ASGI application.
- `src/childhandwritingai/api/app.py` builds the FastAPI app, registers routers,
  configures exception handling and logging, and mounts `web/` at `/ui`.
- The frontend is static HTML, CSS, and vanilla JavaScript; there is no separate
  frontend build or package manifest.
- `src/childhandwritingai/core/config.py` defines `CHAI_`-prefixed,
  project-relative settings and `.env` loading.
- `requirements.txt` declares FastAPI, Uvicorn, Pydantic Settings, Pillow,
  OpenCV, NumPy, PyTorch, Transformers, SentencePiece, HTTPX, and Pytest with
  version ranges. The README targets Windows and Python 3.11.
- No SQL database, ORM, migration framework, or persisted database entity
  models were found. Pydantic `BaseModel` classes are request validation
  schemas; persistence is handled by JSON files under `data/annotations/` and
  `reports/experiments/`.

## Existing functionality and files

| Area | Existing implementation | Current behavior |
|---|---|---|
| Upload and ingestion | `api/routes/images.py`, `services/imaging/ingestion.py` | Validates image format and a 10 MB limit; stores uploaded images with generated IDs. |
| Image quality | `api/routes/quality.py`, `services/imaging/quality_assessment.py` | Reports dimensions, brightness, contrast, sharpness, and advisory issues. These are heuristics, not assessment scores. |
| Preprocessing | `api/routes/preprocessing.py`, `services/imaging/preprocessing.py` | Saves original, grayscale, Gaussian-denoised, CLAHE, adaptive-threshold, and Otsu variants; also exposes median filtering, deskewing, shadow reduction, aspect-preserving resize, and optional ruled-line removal. |
| Line segmentation | `api/routes/segmentation.py`, `services/imaging/line_segmentation.py` | Deskews pages, removes ruled-line structures for component analysis, groups connected components into lines, pads and saves crops, retains unresolved marks with warnings, and supports manual boundary replacement. |
| OCR | `models/trocr_engine.py`, `models/manager.py`, `services/ocr/recognition_service.py` | One configured `microsoft/trocr-base-handwritten` TrOCR model; lazy loading, CPU inference, raw decoded text, model name, and processing time. No confidence score is returned. |
| OCR persistence | `services/ocr/transcription_store.py` | Saves current page/line raw OCR plus an editable transcription and verification flag. A subsequent recognition run updates the per-image raw record. |
| Ground truth | `api/routes/annotations.py`, `services/ocr/annotation_store.py` | Accepts page- and line-level text, `writer_id`, image/line IDs, timestamps, and a snapshot of available raw OCR and model name. Supports `⟦?⟧` for uncertain characters and `⟦illegible⟧` for an illegible word. |
| OCR evaluation | `api/routes/evaluation.py`, `services/ocr/evaluation.py`, `services/ocr/evaluation_reporting.py` | Computes CER, WER, exact-word accuracy, character accuracy, and confusion counts; writes JSON, per-annotation CSV, and confusion CSV reports. |
| Dataset splits | `services/ocr/dataset_splitting.py` | Deterministically assigns writers—not images—to train, validation, and test, and exposes a train-only annotation manifest. At least three writers are required. |
| Workbench | `web/index.html`, `web/js/app.js` | Uploads an image, shows quality and preprocessing views, segmentation overlay/crops, manual boundary editing, OCR output, editable text, downloads, and page/line ground-truth entry. |
| OCR history | `web/history.html`, `web/js/history.js` | Lists saved per-image OCR results and their raw/edited text. |
| Evaluation screen | `web/evaluation.html`, `web/js/evaluation.js` | Creates writer splits, requests evaluation reports, displays metrics/confusions, and links report downloads. |

### Existing API surface

`api/app.py` registers these route groups:

- `GET /health`
- `POST /images/upload`
- `GET /images/{filename}/quality`
- `POST /images/{filename}/preprocess`; `GET /images/{filename}/variants`,
  `/original`, and `/variants/{variant_name}`
- `POST /images/{filename}/segment`; `GET` and `PUT
  /images/{filename}/lines`; `GET` for the deskewed page, overlay, and each
  saved line crop
- `POST /images/{filename}/recognize` and
  `/images/{filename}/lines/{line_number}/recognize`
- `GET` and `PUT /images/{filename}/transcription`, plus TXT and JSON downloads
- `GET /ocr/history`
- `POST` and `GET /annotations`; `GET /annotations/images/{image_id}` and
  `/annotations/training-manifest`
- `POST` and `GET /evaluation/splits`; `POST /evaluation/report`; JSON, CSV,
  and confusion CSV report downloads

The OCR line endpoint consumes a crop already generated/stored by segmentation;
there is no separate upload API for externally prepared line crops.

## Working components and verification

The full existing test suite was run from the project virtual environment:

```text
40 passed, 1 warning
```

The warning is a third-party Starlette/AnyIO deprecation warning. The suite
covers:

- Health, static UI delivery, valid image upload, and invalid image rejection.
- Quality reporting on the supplied handwriting fixture and a low-quality
  synthetic image.
- Real-image preprocessing variants and operations, API persistence/retrieval,
  and a thin-stroke preservation check.
- Ruled and unruled pages, skew, irregular spacing, paragraph gaps, the supplied
  six-line Fox and Grapes image, and retention of isolated marks for review.
- Segmentation API crop/overlay persistence and manual boundary correction.
- Lazy/reused model-manager construction and OCR endpoint validation for missing
  crops/segmentation and invalid token limits.
- Separate raw and edited transcription persistence, annotation API behavior,
  writer-disjoint splits, train-only manifest behavior, metrics, and report
  downloads.

**Test limitation:** OCR API tests deliberately avoid downloading or loading
real TrOCR weights. The test suite verifies model-manager laziness and route
preconditions, not a live inference round-trip. Evaluation API tests use
constructed OCR result records. The Pytest suite serves the frontend pages but
does not provide an automated browser end-to-end test of the JavaScript flows.

## Incomplete components and current constraints

1. **OCR model coverage is single-model.** `ModelManager` creates one configured
   TrOCR engine. There is no model registry, independent candidate-run record,
   model-to-model comparison, or model version/hash capture.
2. **No genuine confidence signal exists.** TrOCR output currently includes no
   calibrated confidence. Agreement between models cannot be used as evidence
   of correctness or as an automatic approval condition.
3. **Annotation storage is not an audit history.** `DatasetAnnotationStore`
   updates the existing record for the same image, writer, and scope/line key.
   It retains `created_at` and updates `updated_at`, but does not append each
   edit or approval event.
4. **No reviewer identity or approval state exists on ground-truth
   annotations.** The current `writer_id` identifies the handwriting author,
   not the reviewer. OCR `is_verified` applies to the edited OCR transcription;
   it is not a review status on a ground-truth annotation and is not an
   authenticated reviewer identity.
5. **Current evaluation is not approval-gated.** `evaluation_reporting.py`
   evaluates annotations returned by `annotation_store.list_all()` and has no
   status filter. For the requested workflow, evaluation must be restricted to
   approved/verified ground truth, especially for test reporting.
6. **Current JSON records are latest-state, not longitudinal assessment
   records.** OCR history is one mutable current record per image. Ground-truth
   edits are not append-only. There is no participant, assessment-session,
   prompt-version, task-attempt, or repeated-measure relationship.
7. **Current splits/manifests are not an approved dataset export.** Splits are
   writer-independent, but the manifest includes annotations without approval
   state and does not package image/line-crop assets into a training dataset.
8. **Uncertainty is text markup, not structured character annotation.** The
   evaluator excludes any whole reference word containing `⟦?⟧` or
   `⟦illegible⟧`; there is no explicit per-character region/status record.
   `⟦illegible⟧` currently denotes an illegible word, not a dedicated
   illegible-character marker.
9. **Assessment comparison and reporting are absent.** Preprocessing compares
   image variants; it does not compare a prompt/reference response with the
   participant's observed writing or provide task/participant-level trends.
10. **No authentication or authorization layer is present.** A reviewer ID
    supplied by a browser would not by itself establish reviewer identity.

## Missing KADYSNET prototype functionality

- Assessment prompt/task catalog, versioning, and management.
- Word, sentence, and paragraph task definitions and ordering.
- Participant-specific pseudonymous profiles and links to assessment attempts.
- Assessment sessions, timestamps, repeat visits, and longitudinal tracking.
- Association of a reference prompt with the observed page/line crop and
  assessment attempt.
- Multiple independent OCR candidate outputs persisted separately by model and
  version; word/character alignment, disagreement regions, and uncertainty
  summaries.
- A review queue that shows the source crop beside raw candidate outputs and
  lets a reviewer edit/approve exact spelling without dictionary correction.
- Reviewer identity, approval state, append-only decision history, and
  re-review/reopen workflow.
- Random sampling/audit of high-confidence items. This depends on a valid
  confidence definition; model agreement alone must not qualify as correctness.
- A hard verified-ground-truth gate for CER/WER and test-set reports.
- Training-ready export of approved text plus image/crop references, with
  participant/writer-independent train/validation/test assignment.
- Participant/assessment-level reports and repeated-assessment comparisons.

## Recommended integration points

- Reuse the upload, image-quality, preprocessing, segmentation, and correction
  APIs rather than create a second image pipeline:
  `api/routes/images.py`, `quality.py`, `preprocessing.py`, and
  `segmentation.py`.
- Reuse saved line crops and reading-order metadata as the assessment's
  observed-response assets. Add an explicit association to participant,
  session, prompt, and task IDs rather than duplicating crops.
- Keep TrOCR behind its existing engine/service boundary. Extend recognition
  with a provider registry or adapter interface so independent models can be
  run and their unmodified outputs stored separately; do not turn one engine's
  output into another model's input or normalize spelling.
- Add a candidate comparison layer that aligns raw outputs at word and
  character level and marks disagreements for review. Treat agreement only as
  a prioritization signal; never use it to auto-approve text.
- Introduce a separate assessment/review domain and append-only review events.
  Do not overload `writer_id` as reviewer identity or treat the existing OCR
  `is_verified` flag as assessment approval.
- Gate CER/WER, test reports, and dataset export on an explicit approved
  ground-truth status. Keep unreviewed candidates/pseudo-labels in a separate
  state and exclude them from test ground truth.
- Preserve `dataset_splitting.py`'s writer-grouped design, but apply it to
  eligible approved assessment records and export the associated assets and
  prompt/session metadata.
- Decide persistence before implementing longitudinal profiles and audit
  history. Current JSON stores suit the single-user prototype; relational
  participant/session/task/history queries may justify SQLite or another
  database. No database choice is implemented or assumed by this audit.
- Use pseudonymous participant identifiers and avoid exposing child identity in
  filenames or public report URLs.

## Files likely to modify

These are integration points, not approval to edit them during this audit:

- `src/childhandwritingai/api/app.py` — register new assessment routers.
- `src/childhandwritingai/core/config.py` — configure any selected persistence
  location and model-provider settings.
- `src/childhandwritingai/models/manager.py` and
  `src/childhandwritingai/services/ocr/recognition_service.py` — support
  multiple independent OCR providers while retaining the current TrOCR path.
- `src/childhandwritingai/api/routes/ocr.py` and
  `src/childhandwritingai/services/ocr/transcription_store.py` — keep existing
  single-model OCR behavior stable; link it to candidate-run records only if
  needed.
- `src/childhandwritingai/services/ocr/annotation_store.py` and
  `src/childhandwritingai/api/routes/annotations.py` — add the new review flow
  separately or migrate carefully; the current upsert behavior cannot provide
  complete audit history.
- `src/childhandwritingai/services/ocr/evaluation_reporting.py` and
  `dataset_splitting.py` — filter on approved ground truth and preserve
  writer-independent splits.
- `web/index.html`, `web/js/app.js`, and `web/css/styles.css` — add navigation
  and integrate assessment actions by calling existing APIs, not by
  duplicating image/OCR logic.
- `README.md` — document the assessment workflow after it is implemented.

## New files recommended

- `src/childhandwritingai/domain/assessment.py` — participant, prompt/task,
  assessment attempt, candidate, review, and approval data contracts.
- `src/childhandwritingai/models/ocr_providers.py` — provider protocol/registry
  and model-version metadata, keeping `trocr_engine.py` as the existing
  TrOCR-specific adapter.
- `src/childhandwritingai/services/assessment/`:
  - `prompt_catalog.py` — versioned word/sentence/paragraph prompts.
  - `assessment_service.py` — participant/session/task orchestration.
  - `candidate_service.py` — independent model runs and raw-output storage.
  - `disagreement_analysis.py` — word/character alignment and review regions.
  - `annotation_queue.py` — pending work and randomized audit selection.
  - `review_history.py` — append-only reviewer decisions and status changes.
  - `assessment_reporting.py` — verified-only assessment and repeated-session
    reports.
  - `dataset_export.py` — approved-only exports with writer-independent split
    metadata and image/crop references.
- `src/childhandwritingai/api/routes/assessments.py`,
  `participants.py`, and `annotation_queue.py` — prompt/session/profile
  operations, candidate retrieval, review decisions, and reports.
- `web/assessment.html` and `web/js/assessment.js` — prompt selection,
  participant session, word/sentence/paragraph task flow.
- `web/annotation-queue.html` and `web/js/annotation-queue.js` — side-by-side
  crop/candidate review, edits, approval, uncertainty, and audit actions.
- `web/participant-history.html` and `web/js/participant-history.js` — repeat
  sessions and assessment-level reports.
- Focused tests for prompt/task APIs, independent candidate persistence,
  disagreement alignment, reviewer/audit history, confidence sampling,
  verified-only metrics, writer-independent export, and UI/API integration.

The persistence implementation files depend on the storage decision above;
do not introduce ORM models or a database migration without first selecting
that persistence design.

## Concise implementation plan

1. Define the assessment/task and approval data contracts, pseudonymous
   participant identity, and persistence/audit-history strategy.
2. Add versioned prompts and assessment sessions that reference the existing
   upload, segmentation, and crop APIs.
3. Add independent OCR candidate providers and immutable raw candidate
   records; derive disagreement regions without correcting text or
   auto-approving agreement.
4. Add a reviewer queue with append-only decisions and randomized audit
   sampling. Require explicit human approval for uncertain and high-confidence
   audited items.
5. Update evaluation and export to consume approved annotations only; preserve
   writer-independent splits and never use unverified pseudo-labels as test
   ground truth.
6. Add assessment and participant-history screens by composing existing
   frontend/API services, then verify the complete flow with focused tests and
   browser integration coverage.
