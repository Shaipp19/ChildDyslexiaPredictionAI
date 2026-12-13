# ChildHandwritingAI

ChildHandwritingAI is a modular foundation for a children's handwritten English
text recognition system. It includes a FastAPI health endpoint, image uploads,
OpenCV preprocessing and line-segmentation operations, and web comparison
views. Phase 5 adds raw OCR using Microsoft's pretrained TrOCR handwritten
model. Phase 6 adds quality reporting, editable and separately persisted
transcriptions, downloads, and OCR history. Phase 7 adds verbatim ground-truth
annotations, writer-independent dataset splits, and OCR evaluation reports.
Model training is not implemented.

## Requirements

- Windows 11
- Python 3.11

## Install (PowerShell)

From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell prevents environment activation, either allow it for the current
terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` or
run the venv interpreter directly, for example
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## Run the application

```powershell
python -m uvicorn childhandwritingai.main:app --app-dir src --host 127.0.0.1 --port 8000 --reload --reload-dir src --reload-dir web
```

The reload directories exclude generated model-cache files so model downloads
and cache updates do not restart the running server.

The health endpoint is at <http://127.0.0.1:8000/health>; the status page is at
<http://127.0.0.1:8000/ui/>; OCR history is at
<http://127.0.0.1:8000/ui/history.html>, and the annotation and evaluation
screen is at <http://127.0.0.1:8000/ui/evaluation.html>. The workbench accepts PNG, JPEG, BMP,
TIFF, and WEBP image uploads up to
10 MB. Uploaded files are validated and saved under the configured
`raw_images_dir` with generated filenames. After upload, the page creates and displays six preprocessing views side by
side: original, grayscale, Gaussian-denoised, CLAHE-enhanced,
adaptive-thresholded, and Otsu-thresholded. It also detects handwriting lines,
shows the original page beside a boundary overlay and line crops, and allows
manual correction of each crop rectangle. The image-quality panel displays
resolution, brightness, contrast, and a sharpness indicator with advisory
issues. These measurements are heuristics, not an OCR accuracy score.

Select **Extract text** to run OCR on all segmented lines. The raw output and
per-line results are displayed separately from the editable transcription.
Select **Save verified transcription** to persist manual changes without
altering the original model output. TXT and JSON downloads are provided; the
JSON includes model, timing, line results, verification status, and timestamps.
The history page lists saved results by image ID. The first recognition request
downloads model files from Hugging Face into the configured local cache.

## Unified documents and master reference booklets

The workbench also supports typed free text and multi-page PDFs. PDF pages are
rendered in order and digitally embedded text is extracted directly. Pages
without embedded text use the configured OCR fallback; scanned general
documents use the existing handwritten TrOCR model, while scanned master
reference booklets use the separately configured printed-text model. Scanned
PDF recognition can therefore require a first-time Hugging Face download.
OCR output is uncorrected and has no calibrated confidence score.

The document API preserves uploaded originals under `documents_dir`, stores
page metadata and status as JSON, and returns image/page URLs without changing
the existing `/images/*` API. Image uploads are validated and placed in the
existing raw-image store; the workbench continues to use the current quality,
preprocessing, segmentation, recognition, and transcription services. The
document-level recognize and transcription endpoints delegate to those same
existing OCR routes and stores.

- `POST /documents/text` accepts `{"text":"..."}` and preserves typed text
  exactly.
- `POST /documents/upload` accepts one supported image or PDF file. The
  configured default limit is 50 MB per document, PDFs are limited to 100
  pages, and the existing 10 MB image limit remains in effect.
- `GET /documents` and `GET /documents/{document_id}` list and retrieve
  processing records.
- `GET /documents/{document_id}/original` serves the preserved source file;
  `GET /documents/{document_id}/pages/{page_number}/image` serves a rendered
  PDF page.
- `POST /documents/{document_id}/recognize` runs the existing OCR pipeline
  for an image after its line crops have been created.
- `PUT /documents/{document_id}/transcription` stores a manual transcription
  separately from raw OCR.

PDF classification is conservative: only a unique exact text match (after
Unicode compatibility and whitespace normalization) to a prompt in an active
verified catalogue can set an assessment prompt/task. It performs no fuzzy
matching and does not infer answer coordinates. PDFs without an active
catalogue remain general PDFs; mixed embedded-text/scanned files are identified
as mixed-content PDFs. Each page reports extraction source, processing status,
reference match, image URL, and extracted text.

Upload a blank master assessment booklet at
<http://127.0.0.1:8000/ui/references.html>. PDF text blocks become draft
candidates, not trusted prompts. A researcher can inspect rendered source
pages and edit task type, expected text, page number, and sequence. Answer
regions remain unset unless a reviewer explicitly supplies calibrated
metadata. A reviewer ID and explicit verification decision are required
before activation. Catalogues are versioned JSON files under
`reference_catalogues_dir`; originals and rendered pages are kept under
`reference_documents_dir`.

Reference API:

- `POST /references/upload` accepts a `reference_key` and master PDF; returns
  an unverified, versioned draft.
- `GET /references` lists catalogue versions; `GET /references/{reference_id}`
  retrieves a draft or verified version.
- `PUT /references/{reference_id}/catalogue` saves reviewer-edited prompt
  entries and resets the verification state.
- `POST /references/{reference_id}/verify` records reviewer ID, timestamp,
  and approval/rejection.
- `POST /references/{reference_id}/activate` activates only a verified
  catalogue; `GET /references/active` returns the current one.
- `GET /references/{reference_id}/pages/{page_number}/image` serves source
  pages for review.

The prototype has no authentication or role-based authorization yet; the
reviewer ID is an audit field, not an authenticated identity. Candidate
extraction and task-type suggestions must be checked by a human before use.

Preprocessing is available through `POST /images/{filename}/preprocess`;
`GET /images/{filename}/variants` returns the comparison image URLs, and the
individual image URLs can be fetched directly. The preprocessing module also
provides independent median filtering, deskewing, shadow reduction,
aspect-ratio-preserving resizing, and optional ruled-line removal functions.
Only the selected comparison variants are generated by default; optional
transformations are not applied automatically because ruled-line removal and
aggressive filtering can affect handwriting details.

Line segmentation uses connected components after deskewing and ruling
suppression. Crops are saved under `line_crops/<image_id>/line_NNN.png`, and
the deskewed page, boundary overlay, and segmentation metadata are saved under
the configured processed-image directory. Isolated components that cannot be
confidently assigned are included in warnings and highlighted for review
rather than silently dropped.

- `POST /images/{filename}/segment` detects lines and saves the crops.
- `GET /images/{filename}/lines` retrieves saved boundaries and crop URLs.
- `PUT /images/{filename}/lines` replaces the boundaries with user corrections.

## OCR recognition

The OCR backend uses `microsoft/trocr-base-handwritten` with Hugging Face
Transformers and PyTorch CPU inference. The model and processor load lazily on
the first OCR request and are reused for later requests. Model files are cached
under `models/checkpoints/huggingface` by default; set
`CHAI_MODEL_CACHE_DIR` to change this path. The default generation limit is 128
new tokens and can be changed with `CHAI_OCR_MAX_NEW_TOKENS` (1–512).
On Windows, SafeTensors weights are read through NumPy and copied into the
existing CPU model to avoid a native memory-mapped tensor crash in some
PyTorch/SafeTensors combinations. This loader uses additional transient RAM
while each tensor is copied; single-file and indexed/sharded checkpoints are
supported.

The OCR output is returned exactly as decoded by the model: the application
does not correct spelling or grammar, and it does not fabricate confidence
scores.

- `POST /images/{filename}/lines/{line_number}/recognize` recognizes one saved
  line crop.
- `POST /images/{filename}/recognize` recognizes all saved line crops in
  ascending line-number order and joins their raw text with newline separators.
- Add `?max_new_tokens=64` to either request to override the configured token
  limit for that request.

Both endpoints return `raw_transcription`, `model_name`, and
`processing_time_seconds`. The page-level endpoint additionally returns these
fields per line and saves the raw result to `data/annotations/<image_id>_ocr.json`.
Model loading/download errors are reported as service unavailable; inference
failures are reported explicitly.

## Quality, editing, downloads, and history

- `GET /images/{filename}/quality` returns heuristic resolution, brightness,
  contrast, and sharpness measurements with advisory issues.
- `GET /images/{filename}/transcription` retrieves saved raw and edited text.
- `PUT /images/{filename}/transcription` saves a manually verified version in
  a separate field; it never replaces `raw_transcription`.
- `GET /images/{filename}/transcription.txt` downloads the edited text.
- `GET /images/{filename}/result.json` downloads OCR text and metadata.
- `GET /ocr/history` lists saved OCR results for the history page.

Saved OCR history uses the configured `annotations_dir`. If recognition is
run again for an image, the raw output is updated while an existing verified
transcription remains intact.

## Ground truth and OCR evaluation

After OCR, the workbench lets a reviewer compare the original image, line crops,
and raw model text while entering what the child actually wrote. Save either a
page-level annotation or a line-level annotation. Annotations store the image
ID, writer ID, line ID when applicable, exact reviewer transcription, and a
separate snapshot of the raw OCR text and model name. OCR output is never
rewritten by annotation or evaluation.

Use `⟦?⟧` to mark an uncertain character and `⟦illegible⟧` for an illegible
word. A reference word containing either marker is omitted from all metrics;
the surrounding words remain scoreable.

The Evaluation page is available at
<http://127.0.0.1:8000/ui/evaluation.html>. It creates deterministic,
writer-independent train/validation/test splits (default 80/10/10, seed 42).
At least three distinct writer IDs are required, and each writer is assigned to
exactly one split. The train manifest endpoint returns training annotations
only; no model training code is included. Adding a new writer makes the saved
manifest stale, so regenerate splits before training or evaluation.

Evaluation defaults to the held-out test split. It compares each annotation
against its saved raw OCR snapshot and writes JSON, per-annotation CSV, and
character-confusion CSV files beneath the configured `experiment_reports_dir`.
Metrics normalize Unicode to NFC and collapse whitespace, but preserve case and
punctuation:

- **CER** = (character substitutions + deletions + insertions) / known
  reference characters.
- **WER** = (word substitutions + deletions + insertions) / known reference
  words.
- **Exact-word accuracy** = exactly matched known words / known reference
  words.
- **Character accuracy** = (known reference characters − substitutions −
  deletions) / known reference characters. Insertions do not lower this metric.

If a reference has no scoreable characters or words, the corresponding metric
is reported as `null` (shown as N/A in the UI). Confusion counts report
substitutions and explicit `<DELETE>` / `<INSERT>` events.

Evaluation API:

- `POST /annotations` saves a page or line annotation. The request contains
  `filename`, `writer_id`, `scope` (`page` or `line`), `transcription`, and
  `line_number` for line scope.
- `GET /annotations` and `GET /annotations/images/{image_id}` list annotations.
- `POST /evaluation/splits` creates or refreshes the writer split manifest;
  `GET /evaluation/splits` retrieves it.
- `GET /annotations/training-manifest` returns train-writer annotations only.
- `POST /evaluation/report` accepts `{"split":"test"}` (also `train`,
  `validation`, or `all`) and returns aggregate and per-annotation metrics,
  character confusions, and download URLs.
- `GET /evaluation/reports/{report_id}/json`,
  `GET /evaluation/reports/{report_id}/csv`, and
  `GET /evaluation/reports/{report_id}/confusions.csv` download the generated
  reports.

## Single-image handwriting demonstration

Open <http://127.0.0.1:8000/ui/single-assessment.html> to upload one PNG, JPG,
or JPEG handwriting-only image. The original is preserved under
`single_assessments_dir`. Existing grayscale conversion, denoising, CLAHE
enhancement, deskew, line segmentation, and TrOCR components are reused.

An optional expected/reference text enables evidence-based character
comparison. Without reference text, substitution and omission markers remain
`Needs review` and are not confirmed. The six displayed markers are exploratory
image observations; they are not dyslexia markers or diagnoses.

The API endpoint `POST /single-assessment/analyze` accepts multipart fields
`file` and optional `reference_text`. Reports are available at
`GET /single-assessment/{assessment_id}`, and JSON and evidence URLs are returned
by the upload response. PDFs and substantial printed booklet pages are excluded
from this mode. Printed-text presence may require manual verification.

No approved risk/rubric aggregation is configured. The report explicitly
states that overall risk score is unavailable and OCR confidence is not used as
a dyslexia score.

## KADYSNET assessment intake (Phase 1)

Open <http://127.0.0.1:8000/ui/assessment.html> to upload a completed
assessment PDF with a pseudonymous participant ID and an explicit real/demo
data class. The service preserves the original PDF under a generated
assessment ID in `data/assessments/real/` or `data/assessments/demo/`.
Participant IDs are not used in file names.

The current booklet mapping recognizes task headings for Parts 1–6. Consent,
administration-guide, and researcher data pages are excluded from task reports.
If a verified reference catalogue is active, it is matched by task part and
normalized task title; copying prompts are extracted from that catalogue's
reviewed page text. Unknown or unmatched pages are not force-matched.

Assessment PDFs are processed one page at a time, limited to physical PDF pages
1–6. Pages 7 and later are not rendered or sent to OCR. The assessment renderer
defaults to 120 DPI (`CHAI_ASSESSMENT_RENDER_DPI`), separately from the general
document renderer. Original PDFs are streamed to disk in bounded chunks rather
than copied into one application-memory buffer. The existing TrOCR model remains
lazy-loaded and shared; scanned-page headings and calibrated answer regions are
recognized sequentially on CPU. Page image buffers and line-crop arrays are
released before the next page is rendered.

Handwriting OCR requires explicit answer-region calibration on the verified
reference catalogue prompt. A region uses normalized page coordinates, for
example:
`{"coordinate_system":"normalized","x":0.1,"y":0.3,"width":0.6,"height":0.2}`.
Scanned pages use OCR only on the printed heading band to identify supported
KADYSNET Part/task combinations. If no verified catalogue calibration exists,
the fixed page layout in `config/kadysnet_roi_templates.json` is used for
handwriting-only regions. This template is derived from `Final_Assessment.pdf`
and normalized to page coordinates. The system then excludes printed prompts,
instructions and page numbers and sends only identified answer crops to TrOCR.
Low-ink or layout-ambiguous crops are flagged for manual review and are not sent
to OCR. It never guesses answer coordinates outside the fixed part templates.
Each page result is saved as it finishes. A failed page is retained in the report
and may be retried without reprocessing completed pages:

- `POST /assessments/{assessment_id}/pages/{page_number}/retry`

The assessment screen shows page processing status and a retry action for failed
task pages. `page_progress` in each assessment report lists completed pages,
failed pages, and the current page. Partial reports remain available even if a
page fails.

- `POST /assessments/upload` accepts multipart fields `participant_id`,
  `record_type` (`real` or `demo`), and a PDF `file`.
- `GET /assessments/{assessment_id}` returns the report.
- `GET /assessments/{assessment_id}/report.json` downloads report JSON.
- `GET /assessments/{assessment_id}/original` serves the preserved source PDF.
- `GET /assessments/{assessment_id}/pages/{page_number}/image` serves an
  identified task page, and the `/lines/{line_number}` route serves its saved
  OCR line crop.

Scanned task headings are read sequentially from the page's printed header band
using the existing shared TrOCR model. A scanned page is assigned only when OCR
finds a supported Part number and task type; page number alone is never used to
force a reference match. Handwriting OCR runs only on explicitly calibrated
answer regions. OCR output remains raw and unverified, and visual template
alignment is not implemented. Unreadable or ambiguous headings remain
unassigned rather than being inferred.
Digital PDF fixtures validate embedded-text extraction and task identification
only; they are not handwriting OCR or handwriting-feature evidence.

No compatible trained KADYSNET risk classifier was found. TrOCR is a
handwriting recognizer, not a risk model. The report therefore returns no risk
percentage or category: the research notes specify threshold bands but do not
define criterion scales, weights, aggregation, missing-task handling, or
rounding. The configurable threshold helper only classifies an externally
supplied rubric score; it does not calculate one. This research prototype is
not clinically validated and cannot produce a diagnosis.

Real and demo assessment records use separate storage directories. Demo
uploads must have IDs containing `DEMO`; demo records are not included in the
existing ground-truth, train/validation/test, or OCR evaluation stores.
This local prototype does not authenticate users or enforce role-based access;
do not expose assessment records over an untrusted network.

## KADYSNET dashboard demo

Open <http://127.0.0.1:8000/ui/dashboard.html> for the dashboard. It shows the
fixed synthetic IDs `KDY-DEMO-001` through `KDY-DEMO-050`, real persisted
assessment counts, uploaded demo reports, and separate category summaries.
The seeded demo values cycle through illustrative scores 82, 63, and 38 and
use the configured threshold mapping only to label those placeholders.
Every row is marked SIMULATED / DEMO; these values are not OCR results, trained
model predictions, participant outcomes, or clinical estimates. The seeded
rows are generated in memory and never enter assessment storage or evaluation
datasets. Their detail panel explicitly shows that no image, PDF, or OCR
evidence is attached.

- `GET /assessments/dashboard` returns the 50 seeded records and separate
  real/demo counts and distributions.
- `GET /assessments/dashboard/demo/{participant_id}` returns one placeholder
  record without fabricating handwriting or OCR evidence.

## Run tests

```powershell
python -m pytest
```

## Project structure

```text
ChildHandwritingAI/
├── data/
│   ├── annotations/          # OCR history, ground truth, writer split manifest
│   ├── line_crops/           # Segmented line images
│   ├── processed_images/     # Preprocessed images
│   ├── raw_images/           # Original input images
│   ├── documents/            # Original PDFs/images and document metadata
│   ├── assessments/          # Separated real/demo assessment PDFs and reports
│   ├── reference_documents/  # Master PDFs and rendered source pages
│   └── reference_catalogues/ # Versioned, verified prompt catalogues
├── models/
│   └── checkpoints/          # Hugging Face model cache and local checkpoints
├── reports/
│   └── experiments/          # Evaluation reports (training not implemented)
├── src/childhandwritingai/
│   ├── api/                  # Documents, references, images, annotations, evaluation, and OCR routes
│   ├── core/                 # Settings, errors, and logging
│   ├── models/               # Lazy model manager and replaceable TrOCR engine
│   └── services/
│       ├── imaging/          # Ingestion, quality, preprocessing, segmentation
│       ├── documents/        # PDF extraction, classification, OCR fallback, JSON stores
│       ├── assessment/       # Assessment processing, real/demo storage, dashboard summaries
│       └── ocr/              # Recognition, annotations, metrics, splits, and reports
├── tests/
│   ├── fixtures/             # Real Fox and Grapes handwriting image
│   └── ...                   # Pytest suite
└── web/                      # OCR workbench, history, evaluation, references, assessment and dashboard pages
```

All configured data, checkpoint, report, cache, and web paths are resolved
relative to the project root unless configured as absolute paths. Override
settings with the `CHAI_` environment-variable prefix; `.env.example` lists
the available settings. The model manager keeps the model backend replaceable
without coupling inference code to the API.

## Compare the Fox and Grapes image

1. Start the server using the command above and open <http://127.0.0.1:8000/ui/>.
2. Select your Fox and Grapes handwriting image in the file picker.
3. Click **Upload image**. The app validates and stores the original, generates
   the six comparison variants, and displays them side by side.
4. Review the detected line overlay and individual crops below the variants.
   Edit any `left`, `top`, `right`, or `bottom` coordinates and choose
   **Apply corrections** to regenerate the affected crops.
5. Review the quality report and preprocessing comparison. Select **Extract
   text** to load the model if needed and display the raw and per-line output.
6. Edit the verified transcription separately and choose **Save verified
   transcription**. Download TXT or JSON, or open
   <http://127.0.0.1:8000/ui/history.html> to review saved results. First-time
   model download and CPU inference may take several minutes.
7. After recognition, enter the writer ID and exact ground truth in the
   annotation section. For line-level work, choose a line and review its crop.
   Open the Evaluation page after annotating at least three distinct writers
   to create writer-independent splits and evaluate the test set.

For API clients, upload the image to `POST /images/upload`, then send the
returned `filename` to `POST /images/{filename}/preprocess`. Retrieve the
variant metadata with `GET /images/{filename}/variants`. Line segmentation
runs automatically in the UI; the API client can run it explicitly with
`POST /images/{filename}/segment`. After segmentation, call
`POST /images/{filename}/recognize` for page-level OCR or
`POST /images/{filename}/lines/1/recognize` for an individual crop. No OCR
request is made automatically on upload.

