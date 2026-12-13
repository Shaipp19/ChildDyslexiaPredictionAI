# ChildHandwritingAI and KADYSNET Implementation Overview

## Purpose

This prototype demonstrates handwriting-based research workflows for a single
image and a fixed six-page KADYSNET booklet. It does not provide a diagnosis,
clinical probability, or clinically validated dyslexia assessment.

## Application Architecture

- FastAPI application factory: `src/childhandwritingai/api/app.py`
- Static frontend: `web/`
- Shared configuration: `src/childhandwritingai/core/config.py`
- Existing handwriting pipeline:
  - Image ingestion
  - Quality assessment
  - Grayscale, denoising and contrast enhancement
  - Deskewing
  - Line segmentation
  - TrOCR recognition
  - OCR history and transcription review
- KADYSNET assessment pipeline:
  - PDF page processing
  - Page/task classification
  - Reference catalogue integration
  - Fixed ROI extraction
  - Sequential handwriting OCR
  - Assessment report and dashboard
- Single-image pipeline:
  - `POST /single-assessment/analyze`
  - One-image preprocessing and line segmentation
  - Raw OCR extraction
  - Optional reference-text alignment
  - Six exploratory marker cards
  - JSON report and evidence image downloads

## Single-Image Workflow

### 1. Input

The single-image page accepts PNG, JPG and JPEG files up to 10 MB. PDFs and
substantially printed documents are not accepted in this mode. The original
uploaded image is preserved in `data/single_assessments/{assessment_id}/`.

### 2. Processing

The service:

1. Converts the image to grayscale.
2. Applies noise reduction.
3. Generates an enhanced contrast image.
4. Estimates deskew and creates a deskewed page.
5. Segments handwriting lines using the existing line-segmentation module.
6. Runs the existing TrOCR engine once per detected line.
7. Saves line crops and a segmentation overlay.

Processing is sequential for the one uploaded image. The model remains a lazy,
shared local CPU resource through `ModelManager`.

### 3. Raw OCR and text fields

The single-image report maintains separate fields:

- `raw_ocr_text`: exact direct output returned by TrOCR.
- `normalized_text`: currently an unchanged copy of `raw_ocr_text`.
- `reference_text`: optional expected text supplied by the reviewer.

The application does not perform spelling correction, word replacement,
lowercase normalization, or language-model rewriting. `raw_ocr_text` is never
overwritten by reference text or the optional normalized field.

TrOCR itself may produce a plausible but incorrect recognition. For example,
it may recognize handwritten `2ubject` as `subject`, or `dab` as `bad`. That
result is an OCR model output and cannot be distinguished from a real
handwriting error without visual review.

### 4. Character and word comparison

When reference text exists, the service performs direct character and word
alignment against `raw_ocr_text`. It identifies:

- Character substitution
- Character insertion
- Character omission
- Letter transposition
- Possible b/d or p/q reversal
- Word substitution
- Word insertion
- Word omission
- Word-segmentation differences

This comparison is evidence for human review. It is not a confirmed
dyslexia marker and is not converted into a clinical probability.

### 5. OCR confidence

The implementation may return character-level probabilities derived from TrOCR
token score distributions. These values are approximate, not calibrated
recognition or clinical confidence. If the engine does not expose usable scores,
the UI displays no calibrated score.

Alternative recognition candidates are retained when available. Beam candidates
are not used in the low-memory CPU path by default because they increase memory
and inference cost.

### 6. Marker generation

The report contains six marker categories:

1. Letter reversal
2. Letter substitution
3. Letter omission
4. Spacing irregularity
5. Alignment irregularity
6. Letter formation and readability

Each marker includes:

- Observed text
- Reference text
- Marker category
- Evidence crop URL
- OCR confidence, where available
- `visual_verification: pending`
- Human-readable explanation

Candidate visual verification must remain pending until an authorised reviewer
compares the crop with the OCR result. OCR mismatches are not silently converted
into confirmed handwriting errors.

## Single-Image UI

The page is available at:

`http://127.0.0.1:8002/ui/single-assessment.html`

It shows:

- Original image
- Deskewed image and line-segmentation overlay
- Extracted raw text
- Three-column comparison:
  - Original/evidence crop
  - Raw OCR transcription
  - Reference text
- Character and word differences
- Six marker cards
- Marker status and confidence
- Overall-score limitation
- Research disclaimer and verification notes

The report JSON and original image can be downloaded through the API.

## KADYSNET PDF Workflow

The assessment UI remains available at:

`http://127.0.0.1:8000/ui/assessment.html`

It:

- Accepts completed six-task assessment PDFs.
- Processes physical pages 1–6 sequentially.
- Excludes pages 7–9.
- Uses embedded text when available.
- OCRs scanned page headings to identify supported task sections.
- Uses fixed normalized Part 1–6 page templates when a verified catalogue is
  absent.
- Crops only configured handwriting response regions.
- Flags low-confidence or uncertain regions for manual review.
- Saves completed page results and original PDFs incrementally.

Calibrated catalogue regions take priority over fixed ROI templates. The fixed
ROI configuration is stored in `config/kadysnet_roi_templates.json`.

Page-level JSON, crop files, debug overlays and retry support are retained.
The PDF retry endpoint is:

- `POST /assessments/{assessment_id}/pages/{page_number}/retry`

## Dashboard

The dashboard is available at:

`http://127.0.0.1:8000/ui/dashboard.html`

For prototype presentation it contains 35 clearly labelled
`PROTOTYPE WIREFRAME / SIMULATED / DEMO` profiles. Sub-50 placeholder values are
fixed at 2%. Moderate and normal illustrative values are varied. These records
are not participants, real study evidence, model predictions or clinical
outcomes.

Real uploaded assessment records are stored separately and are the only records
that appear in the real participant tables and real-record statistics. Synthetic
records must never enter training, evaluation or clinical performance reports.

The dashboard includes:

- Cohort summary cards
- Category distribution
- Score-range distribution
- Individual 35-profile score chart
- Real-versus-simulated coverage
- Search and category/status filters
- Individual record detail
- Uploaded demo and real assessment tables

## Scoring and Clinical Interpretation

No approved dyslexia scoring methodology or compatible trained KADYSNET risk
model has been confirmed. The prototype therefore displays:

`Overall score unavailable – scoring methodology requires validation.`

OCR confidence is not used as a dyslexia score. OCR errors are not automatically
treated as clinical markers. No diagnosis is generated.

## Preservation and Privacy

- Original uploaded images and PDFs are preserved.
- Raw OCR text remains separate from manually verified text.
- Evidence crops and reports are saved locally.
- Participant IDs are pseudonymous.
- Synthetic and real records are stored separately.
- Child names are not used in generated filenames.

## Known Limitations

- TrOCR may hallucinate or normalize visually ambiguous handwriting.
- Character confidence is not calibrated for clinical use.
- Scanned document OCR may require a reviewable reference catalogue.
- Fixed ROI templates require the same booklet layout and A4 orientation.
- Letter reversal and substitution require manual visual verification.
- No clinically validated rubric or trained KADYSNET risk model is active.
- The 35 prototype dashboard profiles are simulated and must not be presented
  as data from real children.

## Validation

The project uses pytest for service, API, OCR-pipeline and dashboard tests.
The intended validation commands are:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
```
