"""KADYSNET task-page extraction with explicit non-scoring observations."""

import logging
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError, ModelLoadError
from childhandwritingai.models.trocr_engine import OCRTranscription
from childhandwritingai.services.documents.pdf_processor import (
    PDFPage,
    PDFPageFailure,
    PDFProcessingError,
    PDFProcessingResult,
    RenderedPDFPage,
    iter_pdf_pages,
)
from childhandwritingai.services.imaging.line_segmentation import segment_lines
from childhandwritingai.services.ocr.recognition_service import (
    RecognitionService,
    recognition_service,
)
from childhandwritingai.services.assessment.risk_scoring import (
    unavailable_risk_estimate,
)
from childhandwritingai.services.assessment.roi_extraction import (
    ROIExtractionService,
)

logger = logging.getLogger(__name__)
TASK_PARTS = tuple(range(1, 7))
ASSESSMENT_PAGE_LIMIT = 6
AssessmentProgressCallback = Callable[[dict[str, Any]], None]
roi_extraction_service = ROIExtractionService()
_PART_HEADER = re.compile(
    r"(?im)^\s*Part\s+(?P<number>\d+)"
    r"(?:\s*[\u2010-\u2015-:.]\s*|\s+)"
    r"(?P<title>[^\r\n]+)"
)
_OCR_PART_SIX_HEADER = re.compile(
    r"(?im)^\s*Part\s+G\s*[.:]?\s*"
    r"(?P<title>Independent\s+Writing)\s*[.:]?\s*$"
)
_EXPECTED_KADYSNET_TASK_KINDS = {
    1: "word_copying",
    2: "word_dictation",
    3: "sentence_copying",
    4: "sentence_dictation",
    5: "paragraph_copying",
    6: "independent_writing",
}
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
        ocr_match = _OCR_PART_SIX_HEADER.search(text)
        if ocr_match is not None:
            return 6, ocr_match.group("title").strip()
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
    progress_callback: AssessmentProgressCallback | None = None,
) -> dict[str, Any]:
    """Render and process up to six assessment pages sequentially."""
    started = perf_counter()
    recognizer = AssessmentPageRecognizer(assessment_dir)
    pages: list[PDFPage] = []
    ocr_results: dict[int, dict[str, Any]] = {}
    completed_pages: list[int] = []
    failed_pages: list[int] = []
    page_errors: dict[int, str] = {}
    page_count = 0

    def publish_progress(current_page: int | None = None) -> None:
        if progress_callback is None:
            return
        report = build_assessment_report(
            result=PDFProcessingResult(
                page_count=page_count,
                pages=tuple(pages),
                has_mixed_content=False,
            ),
            assessment_id=assessment_id,
            participant_id=participant_id,
            record_type=record_type,
            active_catalogue=active_catalogue,
            reference_store_active=reference_store_active,
            ocr_results=ocr_results,
            processing_time_seconds=perf_counter() - started,
        )
        report["processing_status"] = (
            "partial" if failed_pages else "processing"
        )
        report["page_progress"] = {
            "total_pages": min(page_count, ASSESSMENT_PAGE_LIMIT),
            "completed_pages": list(completed_pages),
            "failed_pages": list(failed_pages),
            "current_page": current_page,
        }
        report["page_errors"] = [
            {"page_number": number, "message": message}
            for number, message in sorted(page_errors.items())
        ]
        progress_callback(report)

    def on_document_open(total_pages: int) -> None:
        nonlocal page_count
        page_count = total_pages
        publish_progress(current_page=1)

    for item in iter_pdf_pages(
        pdf_path,
        assessment_dir / "pages",
        max_rendered_pages=ASSESSMENT_PAGE_LIMIT,
        render_dpi=settings.assessment_render_dpi,
        on_document_open=on_document_open,
    ):
        page_number = (
            item.page.page_number
            if isinstance(item, RenderedPDFPage)
            else item.page_number
        )
        if isinstance(item, PDFPageFailure):
            page = _page_from_render_failure(item, assessment_dir)
            ocr_results[page_number] = _page_error_result(item.error)
            failed_pages.append(page_number)
            page_errors[page_number] = item.error
            logger.error(
                "Assessment page %s could not be rendered: %s",
                page_number,
                item.error,
            )
        else:
            page = item.page
            answer_region_status = "not_processed"
            roi_extraction: dict[str, Any] | None = None
            try:
                if page.is_scanned:
                    heading_text = _recognize_scanned_task_heading(item.image)
                    if heading_text is not None:
                        page = replace(
                            page,
                            extracted_text=heading_text,
                            text_blocks=(heading_text,),
                            text_source="ocr",
                        )
                regions, answer_region_status = _answer_regions_for_page(
                    page,
                    active_catalogue,
                )
                if not regions and page.is_scanned:
                    heading = _task_heading_for_page(page)
                    if heading is not None:
                        roi_extraction = _extract_automatic_answer_regions(
                            image=item.image,
                            page=page,
                            assessment_dir=assessment_dir,
                            heading=heading,
                        )
                        regions = [
                            {
                                "prompt_id": roi["prompt_id"],
                                "question_id": roi["question_id"],
                                "expected_text": roi["expected_text"],
                                "x": roi["x"],
                                "y": roi["y"],
                                "width": roi["width"],
                                "height": roi["height"],
                                "confidence": roi["confidence"],
                                "uncertain": roi["uncertain"],
                                "manual_review_status": roi["manual_review_status"],
                            }
                            for roi in roi_extraction["rois"]
                        ]
                        answer_region_status = roi_extraction[
                            "answer_region_status"
                        ]
                page_result = recognizer.recognize_page(
                    item.image,
                    page_number,
                    regions,
                    answer_region_status=answer_region_status,
                )
                if roi_extraction is not None:
                    roi_extraction["debug_image_url"] = (
                        f"/assessments/{assessment_id}/pages/"
                        f"{page_number}/roi-debug/image"
                    )
                    roi_extraction["debug_json_url"] = (
                        f"/assessments/{assessment_id}/pages/"
                        f"{page_number}/roi-debug/json"
                    )
                    page_result["roi_extraction"] = roi_extraction
                ocr_results[page_number] = page_result
                completed_pages.append(page_number)
                page_errors.pop(page_number, None)
            except (
                ApplicationError,
                cv2.error,
                MemoryError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                message = str(error) or "Assessment OCR failed for this page."
                ocr_results[page_number] = _page_error_result(
                    message,
                    answer_region_status=answer_region_status,
                )
                failed_pages.append(page_number)
                page_errors[page_number] = message
                logger.exception(
                    "Assessment OCR failed for page %s; later pages will continue.",
                    page_number,
                )
        pages.append(page)
        if isinstance(item, RenderedPDFPage):
            item.image.close()
        del item
        publish_progress(
            current_page=(
                page_number + 1
                if page_number < min(page_count, ASSESSMENT_PAGE_LIMIT)
                else None
            )
        )

    report = build_assessment_report(
        result=PDFProcessingResult(
            page_count=page_count,
            pages=tuple(pages),
            has_mixed_content=False,
        ),
        assessment_id=assessment_id,
        participant_id=participant_id,
        record_type=record_type,
        active_catalogue=active_catalogue,
        reference_store_active=reference_store_active,
        ocr_results=ocr_results,
        processing_time_seconds=perf_counter() - started,
    )
    report["processing_status"] = "partial" if failed_pages else "processed"
    report["page_progress"] = {
        "total_pages": min(page_count, ASSESSMENT_PAGE_LIMIT),
        "completed_pages": list(completed_pages),
        "failed_pages": list(failed_pages),
        "current_page": None,
    }
    report["page_errors"] = [
        {"page_number": number, "message": message}
        for number, message in sorted(page_errors.items())
    ]
    return report


def retry_assessment_page(
    *,
    report: dict[str, Any],
    pdf_path: Path,
    assessment_dir: Path,
    active_catalogue: dict[str, Any] | None,
    page_number: int,
) -> dict[str, Any]:
    """Retry one failed task page and retain results from all other pages."""
    if page_number < 1 or page_number > ASSESSMENT_PAGE_LIMIT:
        raise ValueError("Only assessment pages 1 through 6 can be retried.")
    task = next(
        (
            candidate
            for candidate in report.get("tasks", [])
            if candidate.get("page_number") == page_number
        ),
        None,
    )
    failed_pages = set(report.get("page_progress", {}).get("failed_pages", []))
    if page_number not in failed_pages:
        raise ValueError("Only a previously failed task page can be retried.")

    started = perf_counter()
    recognizer = AssessmentPageRecognizer(assessment_dir)
    iterator = iter_pdf_pages(
        pdf_path,
        assessment_dir / "pages",
        page_numbers=[page_number],
        render_dpi=settings.assessment_render_dpi,
    )
    try:
        item = next(iterator)
    except StopIteration as error:
        iterator.close()
        raise PDFProcessingError(
            f"Assessment page {page_number} could not be rendered."
        ) from error
    page_result: dict[str, Any]
    if isinstance(item, PDFPageFailure):
        page = _page_from_render_failure(item, assessment_dir)
        page_result = _page_error_result(item.error)
    else:
        page = item.page
        answer_region_status = "not_processed"
        roi_extraction: dict[str, Any] | None = None
        try:
            if page.is_scanned:
                heading_text = _recognize_scanned_task_heading(item.image)
                if heading_text is not None:
                    page = replace(
                        page,
                        extracted_text=heading_text,
                        text_blocks=(heading_text,),
                        text_source="ocr",
                    )
            regions, answer_region_status = _answer_regions_for_page(
                page,
                active_catalogue,
            )
            if not regions and page.is_scanned:
                heading = _task_heading_for_page(page)
                if heading is not None:
                    roi_extraction = _extract_automatic_answer_regions(
                        image=item.image,
                        page=page,
                        assessment_dir=assessment_dir,
                        heading=heading,
                    )
                    regions = [
                        {
                            "prompt_id": roi["prompt_id"],
                            "question_id": roi["question_id"],
                            "expected_text": roi["expected_text"],
                            "x": roi["x"],
                            "y": roi["y"],
                            "width": roi["width"],
                            "height": roi["height"],
                            "confidence": roi["confidence"],
                            "uncertain": roi["uncertain"],
                            "manual_review_status": roi["manual_review_status"],
                        }
                        for roi in roi_extraction["rois"]
                    ]
                    answer_region_status = roi_extraction["answer_region_status"]
            page_result = recognizer.recognize_page(
                item.image,
                page_number,
                regions,
                answer_region_status=answer_region_status,
            )
            if roi_extraction is not None:
                roi_extraction["debug_image_url"] = (
                    f"/assessments/{report['assessment_id']}/pages/"
                    f"{page_number}/roi-debug/image"
                )
                roi_extraction["debug_json_url"] = (
                    f"/assessments/{report['assessment_id']}/pages/"
                    f"{page_number}/roi-debug/json"
                )
                page_result["roi_extraction"] = roi_extraction
        except (
            ApplicationError,
            cv2.error,
            MemoryError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            page_result = _page_error_result(
                str(error) or "Assessment OCR failed for this page.",
                answer_region_status=answer_region_status,
            )
            logger.exception("Retry failed for assessment page %s.", page_number)
        finally:
            iterator.close()
            del item
    iterator.close()

    single_page_report = build_assessment_report(
        result=PDFProcessingResult(
            page_count=int(report.get("page_count", page_number)),
            pages=(page,),
            has_mixed_content=False,
        ),
        assessment_id=str(report["assessment_id"]),
        participant_id=str(report["participant_id"]),
        record_type=str(report["record_type"]),
        active_catalogue=active_catalogue,
        reference_store_active=active_catalogue is not None,
        ocr_results={page_number: page_result},
        processing_time_seconds=perf_counter() - started,
    )
    replacement = next(
        (
            candidate
            for candidate in single_page_report["tasks"]
            if candidate.get("page_number") == page_number
        ),
        None,
    )
    if replacement is not None and task is not None:
        task.update(replacement)

    progress = report.setdefault(
        "page_progress",
        {
            "total_pages": min(
                int(report.get("page_count", ASSESSMENT_PAGE_LIMIT)),
                ASSESSMENT_PAGE_LIMIT,
            ),
            "completed_pages": [],
            "failed_pages": [],
            "current_page": None,
        },
    )
    failed_pages = set(progress.get("failed_pages", []))
    completed_pages = set(progress.get("completed_pages", []))
    if page_result["processing_status"] == "failed":
        failed_pages.add(page_number)
        completed_pages.discard(page_number)
    else:
        failed_pages.discard(page_number)
        completed_pages.add(page_number)
    progress["failed_pages"] = sorted(failed_pages)
    progress["completed_pages"] = sorted(completed_pages)
    progress["current_page"] = None
    page_errors = [
        entry
        for entry in report.get("page_errors", [])
        if entry.get("page_number") != page_number
    ]
    if page_result["processing_status"] == "failed":
        page_errors.append(
            {
                "page_number": page_number,
                "message": page_result.get(
                    "processing_error",
                    "Assessment page processing failed.",
                ),
            }
        )
    report["page_errors"] = sorted(
        page_errors,
        key=lambda entry: entry["page_number"],
    )
    report["processing_status"] = "partial" if failed_pages else "processed"
    report["processing_time_seconds"] = round(
        float(report.get("processing_time_seconds", 0))
        + perf_counter() - started,
        4,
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
    """Build a task report without treating raw OCR as verified handwriting."""
    tasks: list[dict[str, Any]] = []
    excluded_pages: list[dict[str, Any]] = []
    seen_parts: dict[int, int] = {}
    source_by_part = _reference_pages_by_part(active_catalogue)

    for page in result.pages:
        heading = _task_heading_for_page(page)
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
                "answer_region_status": "not_calibrated",
                "processing_status": "not_attempted",
                "roi_extraction": None,
            }
        )
        page_image_exists = page.page_image_path.is_file()
        task = {
            "part_number": part_number,
            "task_id": f"part-{part_number:02}",
            "task_title": title,
            "task_type": task_kind(title),
            "page_number": page.page_number,
            "page_image_url": (
                f"/assessments/{assessment_id}/pages/{page.page_number}/image"
                if page_image_exists
                else None
            ),
            "text_source": page.text_source,
            "text_scope": _text_scope(page.text_source),
            "extracted_page_text": page.extracted_text,
            "raw_ocr_text": page_source["raw_ocr_text"],
            "normalized_text": None,
            "reference_text": (
                "\n".join(expected_prompts)
                if expected_prompts is not None and expected_prompts
                else None
            ),
            "ocr_model_name": page_source["model_name"],
            "ocr_processing_time_seconds": page_source["processing_time_seconds"],
            "ocr_lines": _line_responses(assessment_id, page.page_number, page_source),
            "segmentation_warnings": page_source["segmentation_warnings"],
            "page_skew_degrees": page_source["page_skew_degrees"],
            "processing_status": page_source.get(
                "processing_status", "not_attempted"
            ),
            "processing_error": page_source.get("processing_error"),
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
            "answer_region_status": page_source.get(
                "answer_region_status", "not_calibrated"
            ),
            "roi_extraction": page_source.get("roi_extraction"),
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

    excluded_page_numbers = {page["page_number"] for page in excluded_pages}
    for page_number in range(ASSESSMENT_PAGE_LIMIT + 1, result.page_count + 1):
        if page_number not in excluded_page_numbers:
            excluded_pages.append(
                {
                    "page_number": page_number,
                    "reason": "outside_six_page_assessment_scope",
                }
            )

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
            (
                "OCR runs only inside explicitly calibrated answer regions; "
                "pages without calibrated regions are not sent to OCR."
            ),
            (
                "Image-only task-page identification requires an active reference "
                "catalogue with task-page metadata."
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
    """Recognize sequential lines inside reviewed answer-region coordinates."""

    def __init__(
        self,
        assessment_dir: Path,
        service: RecognitionService = recognition_service,
    ) -> None:
        self._assessment_dir = assessment_dir
        self._service = service
        self.results: dict[int, dict[str, Any]] = {}
        self._model_error: ModelLoadError | None = None

    def recognize_page(
        self,
        image: Image.Image,
        page_number: int,
        regions: list[dict[str, Any]],
        *,
        answer_region_status: str,
    ) -> dict[str, Any]:
        """OCR calibrated answer boxes only, one region and one line at a time."""
        if not regions:
            return {
                "raw_ocr_text": None,
                "model_name": None,
                "processing_time_seconds": None,
                "page_skew_degrees": None,
                "segmentation_warnings": [],
                "lines": [],
                "answer_region_status": answer_region_status,
                "processing_status": "skipped_uncalibrated",
            }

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
        warnings: list[str] = []
        skew_angles: list[float] = []
        line_number = 0
        image_width, image_height = image.size
        for region in regions:
            left = int(region["x"] * image_width)
            top = int(region["y"] * image_height)
            right = min(image_width, int(np.ceil((region["x"] + region["width"]) * image_width)))
            bottom = min(image_height, int(np.ceil((region["y"] + region["height"]) * image_height)))
            with image.crop((left, top, right, bottom)).convert("RGB") as answer_crop:
                if region.get("uncertain") is True:
                    line_number += 1
                    crop_path = page_line_dir / f"line_{line_number:03}.png"
                    try:
                        answer_crop.save(crop_path, format="PNG")
                    except OSError as error:
                        logger.exception(
                            "Could not save uncertain ROI crop for page %s line %s.",
                            page_number,
                            line_number,
                        )
                        raise ApplicationError(
                            "Assessment OCR crops could not be saved."
                        ) from error
                    records.append(
                        _line_record(
                            line_number,
                            "template_answer_manual_review",
                            crop_path,
                            None,
                            prompt_id=str(region["prompt_id"]),
                        )
                    )
                    warnings.append(
                        "Template crop was not OCRed because its ink/layout confidence "
                        "requires manual review."
                    )
                    continue

                answer_rgb = np.asarray(answer_crop)
                answer_bgr = cv2.cvtColor(answer_rgb, cv2.COLOR_RGB2BGR)
                segmentation = segment_lines(
                    answer_bgr,
                    image_id=(
                        f"assessment_page_{page_number:03}_"
                        f"region_{region['prompt_id']}"
                    ),
                )
                skew_angles.append(float(segmentation.skew_angle))
                warnings.extend(segmentation.warnings)
                candidates = (
                    [
                        (line.image, "calibrated_answer_line")
                        for line in segmentation.lines
                    ]
                    if segmentation.lines
                    else [(answer_bgr, "calibrated_answer_region")]
                )
                for crop_bgr, crop_kind in candidates:
                    line_number += 1
                    crop_path = page_line_dir / f"line_{line_number:03}.png"
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    crop_image = Image.fromarray(crop_rgb)
                    try:
                        crop_image.save(crop_path, format="PNG")
                        transcription = self._recognize(crop_image)
                    except OSError as error:
                        logger.exception(
                            "Could not save assessment answer crop for page %s line %s.",
                            page_number,
                            line_number,
                        )
                        raise ApplicationError(
                            "Assessment OCR crops could not be saved."
                        ) from error
                    finally:
                        crop_image.close()
                    record = _line_record(
                        line_number,
                        crop_kind,
                        crop_path,
                        transcription,
                        prompt_id=str(region["prompt_id"]),
                    )
                    records.append(record)
                    del crop_rgb, crop_bgr, crop_image, transcription, record
                del answer_rgb, answer_bgr, segmentation, candidates

        raw_text = "\n".join(
            line["raw_transcription"]
            for line in records
            if line["raw_transcription"] is not None
        )
        total_time = sum(
            float(line["processing_time_seconds"])
            for line in records
            if line["processing_time_seconds"] is not None
        )
        return {
            "raw_ocr_text": raw_text,
            "model_name": records[0]["model_name"] if records else None,
            "processing_time_seconds": total_time,
            "page_skew_degrees": (
                round(sum(skew_angles) / len(skew_angles), 2)
                if skew_angles
                else None
            ),
            "segmentation_warnings": warnings,
            "lines": records,
            "answer_region_status": answer_region_status,
            "processing_status": (
                "completed_with_manual_review"
                if any(
                    line["crop_kind"] == "template_answer_manual_review"
                    for line in records
                )
                else "completed"
            ),
        }

    def _recognize(self, image: Image.Image) -> OCRTranscription:
        if self._model_error is not None:
            raise ModelLoadError(str(self._model_error)) from self._model_error
        try:
            return self._service.recognize_image(image)
        except ModelLoadError as error:
            self._model_error = error
            raise


def _line_record(
    line_number: int,
    crop_kind: str,
    crop_path: Path,
    transcription: OCRTranscription | None,
    *,
    prompt_id: str,
) -> dict[str, Any]:
    return {
        "line_number": line_number,
        "crop_kind": crop_kind,
        "crop_path": str(crop_path),
        "prompt_id": prompt_id,
        "alternatives": (
            list(transcription.alternatives)
            if transcription is not None
            else []
        ),
        "character_confidence": (
            list(transcription.character_confidence)
            if transcription is not None
            else []
        ),
        "confidence_available": (
            transcription.confidence_available
            if transcription is not None
            else False
        ),
        "raw_transcription": (
            transcription.raw_transcription if transcription is not None else None
        ),
        "model_name": transcription.model_name if transcription is not None else None,
        "processing_time_seconds": (
            transcription.processing_time_seconds if transcription is not None else None
        ),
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
            "prompt_id": line["prompt_id"],
            "crop_url": (
                f"/assessments/{assessment_id}/pages/{page_number}/"
                f"lines/{line['line_number']}"
            ),
            "raw_transcription": line["raw_transcription"],
            "model_name": line["model_name"],
            "processing_time_seconds": line["processing_time_seconds"],
            "alternatives": line.get("alternatives", []),
            "character_confidence": line.get("character_confidence", []),
            "confidence_available": line.get("confidence_available", False),
        }
        for line in page_result["lines"]
    ]


def _task_heading_for_page(
    page: PDFPage,
) -> tuple[int, str] | None:
    """Use text extracted from this page, never a page-number-only template guess."""
    return parse_task_heading(page.extracted_text)


def _recognize_scanned_task_heading(image: Image.Image) -> str | None:
    """OCR only the printed header band of a scan using the shared lazy OCR model."""
    header_height = max(1, int(image.height * 0.42))
    with image.crop((0, 0, image.width, header_height)) as header:
        rgb = np.asarray(header.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    segmentation = segment_lines(bgr, image_id="assessment-heading")

    if not segmentation.lines:
        candidate_images = (bgr,)
    else:
        candidate_images = tuple(line.image for line in segmentation.lines)

    for candidate in candidate_images:
        rgb_candidate = cv2.cvtColor(candidate, cv2.COLOR_BGR2RGB)
        with Image.fromarray(rgb_candidate) as line_image:
            transcription = recognition_service.recognize_image(
                line_image
            ).raw_transcription.strip()
        heading = parse_task_heading(transcription)
        if (
            heading is not None
            and _EXPECTED_KADYSNET_TASK_KINDS.get(heading[0])
            == task_kind(heading[1])
        ):
            return transcription
    return None


def _answer_regions_for_page(
    page: PDFPage,
    catalogue: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], str]:
    """Resolve only explicitly calibrated normalized answer boxes for this task."""
    heading = _task_heading_for_page(page)
    if heading is None:
        return [], "not_calibrated"
    if catalogue is None:
        return [], "not_calibrated"

    reference_page = _reference_pages_by_part(catalogue).get(heading[0])
    if reference_page is None:
        return [], "not_calibrated"
    reference_heading = parse_task_heading(
        str(reference_page.get("extracted_text", ""))
    )
    if (
        reference_heading is None
        or _normalize_title(reference_heading[1]) != _normalize_title(heading[1])
    ):
        return [], "reference_unmatched"

    reference_page_number = reference_page.get("page_number")
    prompts = catalogue.get("prompts", [])
    if not isinstance(prompts, list):
        return [], "invalid_calibration"
    regions: list[dict[str, Any]] = []
    invalid_regions = False
    for prompt in prompts:
        if (
            not isinstance(prompt, dict)
            or prompt.get("page_number") != reference_page_number
        ):
            continue
        raw_region = prompt.get("answer_region")
        if raw_region is None:
            continue
        region = _normalized_answer_region(raw_region)
        if region is None:
            invalid_regions = True
            continue
        regions.append(
            {
                **region,
                "prompt_id": str(prompt.get("prompt_id", "unidentified")),
            }
        )
    if regions and invalid_regions:
        return regions, "partially_calibrated"
    if regions:
        return regions, "calibrated"
    return [], "invalid_calibration" if invalid_regions else "not_calibrated"


def _extract_automatic_answer_regions(
    *,
    image: Image.Image,
    page: PDFPage,
    assessment_dir: Path,
    heading: tuple[int, str],
) -> dict[str, Any]:
    """Extract fixed-page handwriting ROIs only after a page heading is supported."""
    part_number, title = heading
    result = roi_extraction_service.extract(
        image=image,
        page_number=page.page_number,
        part_number=part_number,
        output_dir=assessment_dir,
        section_title=title,
    )
    return result.as_dict()


def _normalized_answer_region(value: Any) -> dict[str, float] | None:
    """Validate a reviewer-supplied normalized box without guessing units."""
    if not isinstance(value, dict) or value.get("coordinate_system") != "normalized":
        return None
    coordinates = ("x", "y", "width", "height")
    if any(
        isinstance(value.get(name), bool)
        or not isinstance(value.get(name), (float, int))
        for name in coordinates
    ):
        return None
    x, y, width, height = (float(value[name]) for name in coordinates)
    if (
        not all(isfinite(number) for number in (x, y, width, height))
        or x < 0
        or y < 0
        or width <= 0
        or height <= 0
        or x + width > 1
        or y + height > 1
    ):
        return None
    return {"x": x, "y": y, "width": width, "height": height}


def _page_from_render_failure(
    failure: PDFPageFailure,
    assessment_dir: Path,
) -> PDFPage:
    return PDFPage(
        page_number=failure.page_number,
        embedded_text=failure.embedded_text,
        extracted_text=failure.embedded_text,
        text_blocks=failure.text_blocks,
        text_source="embedded" if failure.embedded_text else "none",
        page_image_path=assessment_dir / "pages" / f"page_{failure.page_number:03}.png",
        width=0,
        height=0,
        rotation=failure.rotation,
        is_scanned=not bool(failure.embedded_text),
    )


def _page_error_result(
    message: str,
    *,
    answer_region_status: str = "not_processed",
) -> dict[str, Any]:
    return {
        "raw_ocr_text": None,
        "model_name": None,
        "processing_time_seconds": None,
        "page_skew_degrees": None,
        "segmentation_warnings": [],
        "lines": [],
        "answer_region_status": answer_region_status,
        "processing_status": "failed",
        "processing_error": message,
    }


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
