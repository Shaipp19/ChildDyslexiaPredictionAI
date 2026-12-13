"""One-image KADYSNET handwriting research demonstration API."""

from __future__ import annotations

import json
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import cv2
import numpy as np
from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError, ModelLoadError
from childhandwritingai.services.assessment.single_image_analysis import (
    analyze_handwriting_markers,
    calculate_prototype_score,
)
from childhandwritingai.services.imaging.preprocessing import (
    deskew_image,
    enhance_contrast,
    gaussian_denoise,
    load_image,
    to_grayscale,
)
from childhandwritingai.services.imaging.line_segmentation import (
    create_segmentation_overlay,
    segment_lines,
)
from childhandwritingai.services.ocr.recognition_service import recognition_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/single-assessment", tags=["single-image assessment"])
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ASSESSMENT_ID = re.compile(r"[0-9a-f]{32}\Z")


@router.post("/analyze", status_code=status.HTTP_201_CREATED)
async def analyze_single_handwriting_image(
    file: UploadFile = File(...),
    reference_text: Annotated[str | None, Form(max_length=100_000)] = None,
) -> dict[str, Any]:
    """Analyze one handwriting-only image and preserve all evidence outputs."""
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Handwriting image exceeds the 10 MB upload limit.",
        )

    image_format, original_suffix = _validate_image(content)
    assessment_id = uuid4().hex
    assessment_dir = (
        settings.resolve_path(settings.single_assessments_dir)
        / assessment_id
    )
    original_path = assessment_dir / f"original.{original_suffix}"
    try:
        assessment_dir.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(content)
    except OSError as error:
        logger.exception("Could not preserve single-image assessment %s", assessment_id)
        raise ApplicationError("The handwriting image could not be saved.") from error

    try:
        image_array = load_image(original_path)
        report = _analyze_image(
            assessment_id=assessment_id,
            assessment_dir=assessment_dir,
            image_array=image_array,
            original_format=image_format,
            reference_text=(
                reference_text.strip()
                if isinstance(reference_text, str) and reference_text.strip()
                else None
            ),
        )
    except ModelLoadError as error:
        logger.warning(
            "TrOCR unavailable for single-image assessment %s: %s",
            assessment_id,
            error,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "OCR model unavailable due to insufficient memory. "
                "Close other applications and retry the upload."
            ),
        ) from error
    except Exception as error:
        logger.exception("Single-image assessment failed for %s", assessment_id)
        if isinstance(error, HTTPException):
            raise
        raise ApplicationError(
            "The handwriting image could not be analyzed."
        ) from error

    report_path = assessment_dir / "report.json"
    try:
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as error:
        logger.exception("Could not save single-image report %s", assessment_id)
        raise ApplicationError("The assessment report could not be saved.") from error

    return report


@router.get("/{assessment_id}")
def get_single_assessment(assessment_id: str) -> dict[str, Any]:
    """Return a saved one-image assessment report."""
    report = _load_report(assessment_id)
    return report


@router.get("/{assessment_id}/report.json")
def download_single_assessment(assessment_id: str) -> JSONResponse:
    """Download the structured single-image assessment JSON."""
    return JSONResponse(
        content=_load_report(assessment_id),
        headers={
            "Content-Disposition": (
                f'attachment; filename="{assessment_id}_single_assessment.json"'
            )
        },
    )


@router.put("/{assessment_id}/review")
def save_reviewed_text(
    assessment_id: str,
    payload: dict[str, Any] = Body(...),
) -> dict[str, Any]:
    """Save a human-edited OCR paragraph without replacing raw OCR."""
    reviewed_text = payload.get("reviewed_text")
    if not isinstance(reviewed_text, str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="reviewed_text must be a string.",
        )
    report = _load_report(assessment_id)
    report["reviewed_text"] = reviewed_text
    metrics = [
        {
            "line_number": line["line_number"],
            "component_width_variation": line.get(
                "component_width_variation",
                0.0,
            ),
            "letter_gap_variation": line.get("letter_gap_variation", 0.0),
            "baseline_y": line.get("baseline_y", 0.0),
        }
        for line in report["segmentation"]["lines"]
    ]
    analysis = analyze_handwriting_markers(
        raw_text=reviewed_text,
        reference_text=report.get("reference_text"),
        line_metrics=metrics,
        character_confidence=report.get("ocr_confidence"),
    )
    prototype = calculate_prototype_score(
        raw_text=reviewed_text,
        reference_text=report.get("reference_text"),
        line_metrics=metrics,
        character_confidence=report.get("ocr_confidence"),
    )
    report["text_comparison"] = analysis["text_comparison"]
    report["accuracy_evaluation"] = analysis["accuracy_evaluation"]
    report["prototype_score"] = prototype
    report["ocr_accuracy"] = prototype["ocr_accuracy"]
    report["overall_score"] = prototype["overall_score"]
    report["threshold_category"] = prototype["category"]
    report_path = _assessment_dir(assessment_id) / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


@router.get("/{assessment_id}/original")
def get_single_assessment_original(assessment_id: str) -> FileResponse:
    """Serve the preserved original uploaded handwriting image."""
    assessment_dir = _assessment_dir(assessment_id)
    candidates = sorted(
        assessment_dir.glob("original.*"),
        key=lambda path: path.name,
    )
    if not candidates:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original handwriting image was not found.",
        )
    return FileResponse(candidates[0])


@router.get("/{assessment_id}/evidence/{filename}")
def get_single_assessment_evidence(
    assessment_id: str,
    filename: str,
) -> FileResponse:
    """Serve a saved evidence crop or processed page image."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence image was not found.",
        )
    path = _assessment_dir(assessment_id) / "evidence" / filename
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence image was not found.",
        )
    return FileResponse(path, media_type="image/png")


def _validate_image(content: bytes) -> tuple[str, str]:
    if content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PNG, JPG, and JPEG handwriting images are supported.",
        )
    try:
        with Image.open(BytesIO(content)) as image:
            image_format = str(image.format or "")
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is not a valid image.",
        ) from error
    allowed = {"PNG": "png", "JPEG": "jpg"}
    suffix = allowed.get(image_format)
    if suffix is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PNG, JPG, and JPEG handwriting images are supported.",
        )
    return image_format, suffix


def _analyze_image(
    *,
    assessment_id: str,
    assessment_dir: Path,
    image_array: np.ndarray,
    original_format: str,
    reference_text: str | None,
) -> dict[str, Any]:
    del original_format
    height, width = image_array.shape[:2]
    evidence_dir = assessment_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    grayscale = to_grayscale(image_array)
    denoised = gaussian_denoise(grayscale)
    enhanced = enhance_contrast(denoised)
    deskewed = deskew_image(denoised)

    enhanced_path = evidence_dir / "enhanced.png"
    deskewed_path = evidence_dir / "deskewed.png"
    cv2.imwrite(str(enhanced_path), enhanced)
    cv2.imwrite(str(deskewed_path), deskewed)

    segmentation = segment_lines(deskewed, image_id=assessment_id)
    overlay_path = evidence_dir / "segmentation-overlay.png"
    cv2.imwrite(
        str(overlay_path),
        create_segmentation_overlay(
            deskewed,
            segmentation.lines,
            segmentation.unresolved_components,
        ),
    )

    line_records: list[dict[str, Any]] = []
    line_metrics: list[dict[str, Any]] = []
    raw_parts: list[str] = []
    model_name: str | None = None
    total_inference_time = 0.0

    for line in segmentation.lines:
        crop_path = evidence_dir / f"line_{line.line_number:03}.png"
        cv2.imwrite(str(crop_path), line.image)
        pil_crop = Image.fromarray(cv2.cvtColor(line.image, cv2.COLOR_BGR2RGB))
        try:
            transcription = recognition_service.recognize_image(pil_crop)
        finally:
            pil_crop.close()
        raw_parts.append(transcription.raw_transcription)
        model_name = transcription.model_name
        total_inference_time += transcription.processing_time_seconds

        component_width_variation, gap_variation = _line_layout_metrics(line.image)
        baseline_y = (
            float(line.bounds.top + line.bounds.bottom) / 2.0
        )
        line_metrics.append(
            {
                "line_number": line.line_number,
                "component_width_variation": component_width_variation,
                "letter_gap_variation": gap_variation,
                "baseline_y": baseline_y,
            }
        )
        line_records.append(
            {
                "line_number": line.line_number,
                "raw_transcription": transcription.raw_transcription,
                "component_width_variation": component_width_variation,
                "letter_gap_variation": gap_variation,
                "baseline_y": baseline_y,
                "character_confidence": list(
                    getattr(transcription, "character_confidence", ())
                ),
                "confidence_available": bool(
                    getattr(transcription, "confidence_available", False)
                ),
                "alternatives": list(getattr(transcription, "alternatives", ())),
                "crop_url": (
                    f"/single-assessment/{assessment_id}/evidence/"
                    f"line_{line.line_number:03}.png"
                ),
                "bounds": {
                    "left": line.bounds.left,
                    "top": line.bounds.top,
                    "right": line.bounds.right,
                    "bottom": line.bounds.bottom,
                },
            }
        )

    if not line_records:
        crop_path = evidence_dir / "line_001.png"
        cv2.imwrite(str(crop_path), deskewed)
        pil_full = Image.fromarray(cv2.cvtColor(deskewed, cv2.COLOR_BGR2RGB))
        try:
            transcription = recognition_service.recognize_image(pil_full)
        finally:
            pil_full.close()
        raw_parts.append(transcription.raw_transcription)
        model_name = transcription.model_name
        total_inference_time += transcription.processing_time_seconds
        line_records.append(
            {
                "line_number": 1,
                "raw_transcription": transcription.raw_transcription,
                "component_width_variation": 0.0,
                "letter_gap_variation": 0.0,
                "baseline_y": float(height) / 2.0,
                "character_confidence": list(
                    getattr(transcription, "character_confidence", ())
                ),
                "confidence_available": bool(
                    getattr(transcription, "confidence_available", False)
                ),
                "alternatives": list(getattr(transcription, "alternatives", ())),
                "crop_url": (
                    f"/single-assessment/{assessment_id}/evidence/line_001.png"
                ),
                "bounds": {
                    "left": 0,
                    "top": 0,
                    "right": width,
                    "bottom": height,
                },
            }
        )
        line_metrics.append(
            {
                "line_number": 1,
                "component_width_variation": 0.0,
                "letter_gap_variation": 0.0,
                "baseline_y": float(height) / 2.0,
            }
        )

    raw_text = "\n".join(raw_parts)
    confidence_values = [
        value
        for line in line_records
        for value in line["character_confidence"]
    ]
    ocr_confidence = (
        round(sum(confidence_values) / len(confidence_values), 4)
        if confidence_values
        else None
    )
    marker_result = analyze_handwriting_markers(
        raw_text=raw_text,
        reference_text=reference_text,
        line_metrics=line_metrics,
        character_confidence=ocr_confidence,
    )
    marker_colors = (
        (220, 38, 38),
        (37, 99, 235),
        (147, 51, 234),
        (234, 88, 12),
        (8, 145, 178),
        (16, 185, 129),
    )
    annotated = cv2.cvtColor(
        cv2.cvtColor(deskewed, cv2.COLOR_BGR2RGB),
        cv2.COLOR_RGB2BGR,
    )
    for marker_index, marker in enumerate(marker_result["markers"], start=1):
        matching_lines = [
            line
            for line in line_records
            if any(
                operation.get("observed_text")
                and operation["observed_text"].casefold()
                in str(line["raw_transcription"]).casefold()
                for operation in (
                    marker_result["text_comparison"].get("character_operations", [])
                    + marker_result["text_comparison"].get("word_operations", [])
                )
            )
        ]
        evidence_lines = matching_lines or line_records
        marker["evidence"] = [
            {
                "type": "image_crop",
                "crop_url": (
                    f"/single-assessment/{assessment_id}/evidence/"
                    f"line_{line['line_number']:03}.png"
                ),
                "line_number": line["line_number"],
                "bounds": line["bounds"],
            }
            for line in evidence_lines
        ]
        evidence_crop = (
            marker["evidence"][0]["crop_url"]
            if marker["evidence"]
            else None
        )
        marker["observed_text"] = raw_text
        marker["reference_text"] = reference_text
        marker["evidence_crop"] = evidence_crop
        marker["ocr_confidence"] = ocr_confidence
        marker["review_status"] = "Candidate – Requires Review"
        marker["detection_method"] = (
            "Reference/OCR text alignment"
            if reference_text and marker["marker_id"] in {
                "letter_reversal",
                "letter_substitution",
                "letter_omission",
            }
            else "Geometry and line-layout image analysis"
        )
        marker["bounding_boxes"] = [
            evidence["bounds"]
            for evidence in marker["evidence"]
        ]
        all_differences = (
            marker_result["text_comparison"].get("character_operations", [])
            + marker_result["text_comparison"].get("word_operations", [])
        )
        marker["differences"] = [
            operation
            for operation in all_differences
            if (
                marker["marker_id"] == "letter_reversal"
                and operation["operation"] in {
                    "letter_transposition",
                    "character_substitution",
                }
            )
            or (
                marker["marker_id"] == "letter_substitution"
                and operation["operation"] in {
                    "character_substitution",
                    "word_substitution",
                }
            )
            or (
                marker["marker_id"] == "letter_omission"
                and operation["operation"] in {
                    "character_omission",
                    "word_omission",
                }
            )
        ]
        marker["visual_verification"] = (
            "automated_image_evidence"
            if marker["status"] in {"Observed", "Needs reference"}
            else "not_applicable"
        )
        marker["explanation"] = " ".join(marker["observations"])
        if marker["status"] not in {"Not observed", "Needs evidence"}:
            for evidence in marker["evidence"]:
                bounds = evidence["bounds"]
                color = marker_colors[(marker_index - 1) % len(marker_colors)]
                cv2.rectangle(
                    annotated,
                    (int(bounds["left"]), int(bounds["top"])),
                    (int(bounds["right"]), int(bounds["bottom"])),
                    color,
                    max(2, round(min(deskewed.shape[:2]) * 0.004)),
                )
                label = str(marker_index)
                cv2.putText(
                    annotated,
                    label,
                    (int(bounds["left"]) + 4, max(18, int(bounds["top"]) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, deskewed.shape[1] / 1400),
                    color,
                    2,
                    cv2.LINE_AA,
                )

    annotated_path = evidence_dir / "annotated.png"
    cv2.imwrite(str(annotated_path), annotated)
    del annotated

    return {
        "assessment_id": assessment_id,
        "input_type": "handwritten_image",
        "participant_id": None,
        "processing_status": "processed",
        "image": {
            "width": width,
            "height": height,
            "original_url": (
                f"/single-assessment/{assessment_id}/original"
            ),
            "deskewed_url": (
                f"/single-assessment/{assessment_id}/evidence/deskewed.png"
            ),
            "enhanced_url": (
                f"/single-assessment/{assessment_id}/evidence/enhanced.png"
            ),
            "segmentation_overlay_url": (
                f"/single-assessment/{assessment_id}/evidence/"
                "segmentation-overlay.png"
            ),
            "annotated_url": (
                f"/single-assessment/{assessment_id}/evidence/annotated.png"
            ),
        },
        "extracted_text": raw_text,
        "raw_ocr_text": raw_text,
        "reviewed_text": raw_text,
        "normalized_text": marker_result["normalized_text"],
        "reference_text": reference_text,
        "text_comparison": marker_result["text_comparison"],
        "ocr_model_name": model_name,
        "ocr_confidence": ocr_confidence,
        "ocr_processing_time_seconds": round(total_inference_time, 4),
        "segmentation": {
            "line_count": len(line_records),
            "warnings": list(segmentation.warnings),
            "lines": line_records,
        },
        "accuracy_evaluation": marker_result["accuracy_evaluation"],
        "ocr_accuracy": marker_result["prototype_score"]["ocr_accuracy"],
        "markers": marker_result["markers"],
        "prototype_score": marker_result["prototype_score"],
        "overall_score": marker_result["prototype_score"]["overall_score"],
        "threshold_category": marker_result["prototype_score"]["category"],
        "printed_text_warning": marker_result["printed_text_warning"],
        "interpretation": (
            "This result identifies possible exploratory image patterns only "
            "and does not establish dyslexia or clinical risk."
        ),
        "limitations": marker_result["limitations"],
        "disclaimer": (
            "Research demonstration only. Not a diagnosis and not a substitute "
            "for independent professional assessment."
        ),
        "reference_text": reference_text,
    }


def _line_layout_metrics(line_image: np.ndarray) -> tuple[float, float]:
    gray = to_grayscale(line_image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    components = [
        (int(stats[index, cv2.CC_STAT_LEFT]),
         int(stats[index, cv2.CC_STAT_WIDTH]),
         int(stats[index, cv2.CC_STAT_HEIGHT]),
         int(stats[index, cv2.CC_STAT_AREA]))
        for index in range(1, component_count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= 4
    ]
    if len(components) < 2:
        return 0.0, 0.0

    widths = [float(width) for _, width, _, _ in components]
    width_cv = _coefficient_of_variation(widths)
    ordered = sorted(components, key=lambda item: item[0])
    gaps = [
        max(
            0,
            ordered[index][0]
            - (ordered[index - 1][0] + ordered[index - 1][1]),
        )
        for index in range(1, len(ordered))
    ]
    gap_cv = _coefficient_of_variation([float(gap) for gap in gaps])
    return round(min(width_cv, 2.0), 4), round(min(gap_cv, 2.0), 4)


def _coefficient_of_variation(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return (variance ** 0.5) / abs(mean)


def _assessment_dir(assessment_id: str) -> Path:
    if not ASSESSMENT_ID.fullmatch(assessment_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Single-image assessment was not found.",
        )
    path = (
        settings.resolve_path(settings.single_assessments_dir)
        / assessment_id
    )
    if not path.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Single-image assessment was not found.",
        )
    return path


def _load_report(assessment_id: str) -> dict[str, Any]:
    path = _assessment_dir(assessment_id) / "report.json"
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Single-image assessment report was not found.",
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.exception("Could not read single-image report %s", assessment_id)
        raise ApplicationError("Single-image assessment report could not be read.") from error
    if not isinstance(report, dict):
        raise ApplicationError("Single-image assessment report is invalid.")
    return report
