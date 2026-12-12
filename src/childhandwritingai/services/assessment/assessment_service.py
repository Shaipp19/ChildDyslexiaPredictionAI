"""KADYSNET task-page extraction with explicit non-scoring observations."""

import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image

from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.models.trocr_engine import OCRTranscription
from childhandwritingai.services.documents.pdf_processor import (
    PDFProcessingResult,
    process_pdf,
)
from childhandwritingai.services.imaging.line_segmentation import segment_lines
from childhandwritingai.services.ocr.recognition_service import (
    RecognitionService,
    recognition_service,
)
from childhandwritingai.services.assessment.risk_scoring import (
    unavailable_risk_estimate,
)

logger = logging.getLogger(__name__)
TASK_PARTS = tuple(range(1, 7))
_PART_HEADER = re.compile(
    r"(?im)^\s*Part\s+(?P<number>\d+)\s*[\u2010-\u2015-]\s*"
    r"(?P<title>[^\r\n]+)"
)
_SENTENCE_PROMPT = re.compile(
    r"Sentence\s+\d+\s*:\s*(.*?)(?=\s+Sentence\s+\d+\s*:|\s+KADYSNET|$)",
    re.IGNORECASE | re.DOTALL,
)
_PARAGRAPH_PROMPT = re.compile(
    r"Paragraph\s+\d+\s*:\s*(.*?)(?=\s+Paragraph\s+\d+\s*:|\s+KADYSNET|$)",
    re.IGNORECASE | re.DOTALL,
)


def parse_task_heading(text: str) -> tuple[int, str] | None:
    """Extract a printed ``Part N – title`` marker without guessing page order."""
    match = _PART_HEADER.search(text)
    if match is None:
        return None
    return int(match.group("number")), match.group("title").strip()


def task_kind(title: str) -> str:
    """Map a task title to its broad activity using the title's own wording."""
    normalized = title.casefold()
    content = next(
        (name for name in ("word", "sentence", "paragraph") if name in normalized),
        None,
    )
    if "independent" in normalized:
        return "independent_writing"
    if "dictation" in normalized:
        return f"{content}_dictation" if content else "dictation"
    if "copying" in normalized:
        return f"{content}_copying" if content else "copying"
    return "unknown"


def extract_reference_prompts(
    page_text: str, title: str
) -> list[str]:
    """Extract copy prompts from reviewed master-page text, not from answers."""
    kind = task_kind(title)
    if kind == "word_copying":
        table = re.search(
            r"Copy\s+this\s+word\s+Your\s+writing\s+Copy\s+this\s+word\s+"
            r"Your\s+writing(.*?)(?:KADYSNET|$)",
            page_text,
            re.IGNORECASE | re.DOTALL,
        )
        return (
            re.findall(r"\b[A-Za-z]+\b", table.group(1))
            if table is not None
            else []
        )
    if kind == "sentence_copying":
        return _clean_prompt_matches(_SENTENCE_PROMPT.finditer(page_text))
    if kind == "paragraph_copying":
        return _clean_prompt_matches(_PARAGRAPH_PROMPT.finditer(page_text))
    return []


def process_assessment_pdf(
    *,
    pdf_path: Path,
    assessment_dir: Path,
    assessment_id: str,
    participant_id: str,
    record_type: str,
    active_catalogue: dict[str, Any] | None,
    reference_store_active: bool,
) -> dict[str, Any]:
    """Render a booklet, find task pages, OCR their image content, and report."""
    started = perf_counter()
    rendered_pages = process_pdf(
        pdf_path,
        assessment_dir / "pages",
        ocr_page_numbers=(),
    )
    task_page_numbers = tuple(
        page.page_number
        for page in rendered_pages.pages
        if (heading := parse_task_heading(page.extracted_text)) is not None
        and heading[0] in TASK_PARTS
    )
    if not task_page_numbers:
        task_page_numbers = tuple(
            page.page_number
            for page in rendered_pages.pages[: len(TASK_PARTS)]
        )

    recognizer = AssessmentPageRecognizer(assessment_dir)
    result = process_pdf(
        pdf_path,
        assessment_dir / "pages",
        ocr_page_with_number=recognizer,
        ocr_page_numbers=task_page_numbers,
    )
    report = build_assessment_report(
        result=result,
        assessment_id=assessment_id,
        participant_id=participant_id,
        record_type=record_type,
        active_catalogue=active_catalogue,
        reference_store_active=reference_store_active,
        ocr_results=recognizer.results,
        processing_time_seconds=perf_counter() - started,
    )
    return report


def build_assessment_report(
    *,
    result: PDFProcessingResult,
    assessment_id: str,
    participant_id: str,
    record_type: str,
    active_catalogue: dict[str, Any] | None,
    reference_store_active: bool,
    ocr_results: dict[int, dict[str, Any]],
    processing_time_seconds: float,
) -> dict[str, Any]:
    """Build a task report without treating full-page OCR as verified handwriting."""
    tasks: list[dict[str, Any]] = []
    excluded_pages: list[dict[str, Any]] = []
    seen_parts: dict[int, int] = {}
    source_by_part = _reference_pages_by_part(active_catalogue)

    for page in result.pages:
        heading = parse_task_heading(page.extracted_text)
        if heading is None or heading[0] not in TASK_PARTS:
            excluded_pages.append(
                {
                    "page_number": page.page_number,
                    "reason": _excluded_page_reason(page.extracted_text),
                }
            )
            continue

        part_number, title = heading
        seen_parts[part_number] = seen_parts.get(part_number, 0) + 1
        reference_page = source_by_part.get(part_number)
        reference_heading = (
            parse_task_heading(str(reference_page.get("extracted_text", "")))
            if reference_page is not None
            else None
        )
        reference_matches = (
            reference_heading is not None
            and _normalize_title(reference_heading[1]) == _normalize_title(title)
        )
        reference_status = (
            "matched"
            if reference_matches
            else "unmatched"
            if reference_store_active
            else "no_active_reference"
        )
        reference_text = (
            str(reference_page.get("extracted_text", ""))
            if reference_matches and reference_page is not None
            else ""
        )
        expected_prompts = (
            extract_reference_prompts(reference_text, title)
            if reference_matches
            else None
        )
        ocr_result = ocr_results.get(page.page_number)
        page_source = (
            ocr_result
            if ocr_result is not None
            else {
                "raw_ocr_text": None,
                "model_name": None,
                "processing_time_seconds": None,
                "page_skew_degrees": None,
                "segmentation_warnings": [],
                "lines": [],
            }
        )
        task = {
            "part_number": part_number,
            "task_id": f"part-{part_number:02}",
            "task_title": title,
            "task_type": task_kind(title),
            "page_number": page.page_number,
            "page_image_url": (
                f"/assessments/{assessment_id}/pages/{page.page_number}/image"
            ),
            "text_source": page.text_source,
            "text_scope": _text_scope(page.text_source),
            "extracted_page_text": page.extracted_text,
            "raw_ocr_text": page_source["raw_ocr_text"],
            "ocr_model_name": page_source["model_name"],
            "ocr_processing_time_seconds": page_source["processing_time_seconds"],
            "ocr_lines": _line_responses(assessment_id, page.page_number, page_source),
            "segmentation_warnings": page_source["segmentation_warnings"],
            "page_skew_degrees": page_source["page_skew_degrees"],
            "reference_match_status": reference_status,
            "reference_page_number": (
                reference_page.get("page_number")
                if reference_matches and reference_page is not None
                else None
            ),
            "reference_text": (
                "\n".join(expected_prompts)
                if expected_prompts is not None and expected_prompts
                else None
            ),
            "reference_prompts": expected_prompts,
            "answer_region_status": "not_calibrated",
            "response_status": "not_assessed",
            "observations": _handwriting_observations(
                page_source["page_skew_degrees"],
                is_scanned=page.is_scanned,
            ),
        }
        if seen_parts[part_number] > 1:
            task["reference_match_status"] = "ambiguous_duplicate_task"
            task["response_status"] = "not_assessed"
        tasks.append(task)

    detected_parts = sorted(seen_parts)
    missing_parts = sorted(set(TASK_PARTS) - set(detected_parts))
    duplicate_parts = sorted(
        part_number
        for part_number, count in seen_parts.items()
        if count > 1
    )
    all_embedded = all(page.text_source == "embedded" for page in result.pages)
    return {
        "assessment_id": assessment_id,
        "participant_id": participant_id,
        "record_type": record_type,
        "assessment_date": datetime.now(UTC).date().isoformat(),
        "created_at": datetime.now(UTC).isoformat(),
        "processing_status": "processed",
        "review_status": "pending_human_review",
        "page_count": result.page_count,
        "tasks": tasks,
        "excluded_pages": excluded_pages,
        "assessment_completeness": {
            "expected_task_parts": list(TASK_PARTS),
            "task_pages_expected": len(TASK_PARTS),
            "task_pages_detected": len(detected_parts),
            "detected_task_parts": detected_parts,
            "missing_task_parts": missing_parts,
            "duplicate_task_parts": duplicate_parts,
            "response_status": "not_assessed",
            "response_completion_count": None,
            "answer_regions_calibrated": False,
            "status": (
                "incomplete_task_page_set"
                if missing_parts or duplicate_parts
                else "pages_identified_responses_unassessed"
            ),
        },
        "reference": {
            "reference_id": (
                active_catalogue.get("reference_id")
                if active_catalogue is not None
                else None
            ),
            "version": (
                active_catalogue.get("version")
                if active_catalogue is not None
                else None
            ),
            "status": "active_verified" if reference_store_active else "not_active",
        },
        "risk_estimate": unavailable_risk_estimate(),
        "limitations": [
            "Answer regions are not calibrated; OCR is not isolated to handwriting responses.",
            "Raw page OCR may include printed prompts and instructions and is not verified ground truth.",
            (
                "Image-only task-page identification depends on TrOCR reading "
                "the printed Part heading; visual template alignment is not implemented."
            ),
            "Accuracy, spacing, and readability rubric observations are unavailable until response crops and a reproducible rubric are provided.",
            "The available TrOCR model performs handwriting recognition; it is not a trained risk classifier.",
            "This is a research prototype output, not a clinical diagnosis.",
        ],
        "validation_scope": (
            "digital_pdf_text_extraction_only"
            if record_type == "demo" and all_embedded
            else "assessment_processing_not_clinically_validated"
        ),
        "processing_time_seconds": round(processing_time_seconds, 4),
    }


class AssessmentPageRecognizer:
    """Segment and recognize page lines for OCR-eligible task pages only."""

    def __init__(
        self,
        assessment_dir: Path,
        service: RecognitionService = recognition_service,
    ) -> None:
        self._assessment_dir = assessment_dir
        self._service = service
        self.results: dict[int, dict[str, Any]] = {}

    def __call__(self, image: Image.Image, page_number: int) -> str:
        """Return newline-joined raw page-line OCR without prompt correction."""
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        segmentation = segment_lines(
            bgr,
            image_id=f"assessment_page_{page_number:03}",
        )
        page_line_dir = (
            self._assessment_dir
            / "ocr_lines"
            / f"page_{page_number:03}"
        )
        try:
            page_line_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logger.exception(
                "Could not create assessment OCR crop directory for page %s.",
                page_number,
            )
            raise ApplicationError("Assessment OCR crops could not be saved.") from error

        records: list[dict[str, Any]] = []
        crops = (
            [(line.line_number, line.image, "page_text_line") for line in segmentation.lines]
            if segmentation.lines
            else [(1, bgr, "full_page_fallback")]
        )
        for line_number, crop_bgr, crop_kind in crops:
            crop_path = page_line_dir / f"line_{line_number:03}.png"
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            try:
                Image.fromarray(crop_rgb).save(crop_path, format="PNG")
            except OSError as error:
                logger.exception(
                    "Could not save assessment OCR crop for page %s line %s.",
                    page_number,
                    line_number,
                )
                raise ApplicationError("Assessment OCR crops could not be saved.") from error
            transcription = self._service.recognize_image(
                Image.fromarray(crop_rgb)
            )
            records.append(
                _line_record(line_number, crop_kind, crop_path, transcription)
            )

        raw_text = "\n".join(
            line["raw_transcription"] for line in records
        )
        total_time = sum(
            float(line["processing_time_seconds"]) for line in records
        )
        self.results[page_number] = {
            "raw_ocr_text": raw_text,
            "model_name": records[0]["model_name"] if records else None,
            "processing_time_seconds": total_time,
            "page_skew_degrees": round(segmentation.skew_angle, 2),
            "segmentation_warnings": list(segmentation.warnings),
            "lines": records,
        }
        return raw_text


def _line_record(
    line_number: int,
    crop_kind: str,
    crop_path: Path,
    transcription: OCRTranscription,
) -> dict[str, Any]:
    return {
        "line_number": line_number,
        "crop_kind": crop_kind,
        "crop_path": str(crop_path),
        "raw_transcription": transcription.raw_transcription,
        "model_name": transcription.model_name,
        "processing_time_seconds": transcription.processing_time_seconds,
    }


def _line_responses(
    assessment_id: str,
    page_number: int,
    page_result: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "line_number": line["line_number"],
            "crop_kind": line["crop_kind"],
            "crop_url": (
                f"/assessments/{assessment_id}/pages/{page_number}/"
                f"lines/{line['line_number']}"
            ),
            "raw_transcription": line["raw_transcription"],
            "model_name": line["model_name"],
            "processing_time_seconds": line["processing_time_seconds"],
        }
        for line in page_result["lines"]
    ]


def _clean_prompt_matches(matches: Any) -> list[str]:
    return [
        re.sub(r"\s+", " ", match.group(1)).strip()
        for match in matches
        if match.group(1).strip()
    ]


def _reference_pages_by_part(
    catalogue: dict[str, Any] | None,
) -> dict[int, dict[str, Any]]:
    if catalogue is None:
        return {}
    source_pages = catalogue.get("source_pages")
    if not isinstance(source_pages, list):
        return {}
    pages: dict[int, dict[str, Any]] = {}
    for page in source_pages:
        if not isinstance(page, dict):
            continue
        heading = parse_task_heading(str(page.get("extracted_text", "")))
        if heading is not None and heading[0] in TASK_PARTS:
            pages[heading[0]] = page
    return pages


def _handwriting_observations(
    page_skew_degrees: float | None,
    *,
    is_scanned: bool,
) -> dict[str, dict[str, Any]]:
    alignment: dict[str, Any] = {
        "status": "not_measured",
        "value": None,
        "unit": None,
        "note": (
            "Handwriting baseline and word alignment are not measured by this prototype."
        ),
    }
    if is_scanned and page_skew_degrees is not None:
        alignment = {
            "status": "descriptive_proxy_only",
            "value": page_skew_degrees,
            "unit": "degrees",
            "note": (
                "Whole-page skew estimate only; it is not handwriting baseline "
                "alignment or a rubric score."
            ),
        }
    return {
        "accuracy": {
            "status": "not_assessed",
            "value": None,
            "unit": None,
            "note": (
                "Requires an isolated response region and human-verified "
                "transcription; raw OCR is not treated as ground truth."
            ),
        },
        "spacing": {
            "status": "not_measured",
            "value": None,
            "unit": None,
            "note": "No calibrated handwriting word/character spacing analyzer is implemented.",
        },
        "alignment": alignment,
        "readability": {
            "status": "not_measured",
            "value": None,
            "unit": None,
            "note": "No reproducible readability rubric or validated measure is configured.",
        },
    }


def _excluded_page_reason(text: str) -> str:
    normalized = text.casefold()
    if "consent" in normalized or "parent / guardian" in normalized:
        return "consent_page_excluded_from_assessment"
    if "administration guide" in normalized:
        return "researcher_guide_excluded_from_assessment"
    if "data record" in normalized:
        return "researcher_data_form_excluded_from_assessment"
    return "no_supported_task_heading"


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()


def _text_scope(text_source: str) -> str:
    if text_source == "embedded":
        return "full_digital_pdf_page_not_isolated_handwriting"
    if text_source == "ocr":
        return "full_task_page_lines_include_printed_content"
    return "not_extracted"
