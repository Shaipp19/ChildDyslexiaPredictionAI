"""KADYSNET research assessment PDF intake and report endpoints."""

import logging
import json
import re
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.services.assessment.assessment_service import (
    TASK_PARTS,
    process_assessment_pdf,
    retry_assessment_page,
)
from childhandwritingai.services.assessment.assessment_store import (
    AssessmentRecordType,
    assessment_store,
)
from childhandwritingai.services.assessment.dashboard_service import (
    build_dashboard,
    get_demo_record,
)
from childhandwritingai.services.documents.pdf_processor import PDFProcessingError
from childhandwritingai.services.documents.reference_store import reference_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/assessments", tags=["assessments"])
_PARTICIPANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_ASSESSMENT_ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_PARTICIPANT_ID_LENGTH = 64


@router.get("/dashboard")
def get_assessment_dashboard() -> dict[str, Any]:
    """Return separated real records and explicitly illustrative demo records."""
    return build_dashboard()


@router.get("/dashboard/demo/{participant_id}")
def get_dashboard_demo_record(participant_id: str) -> dict[str, Any]:
    """Return details for one of the dashboard-only synthetic placeholders."""
    record = get_demo_record(participant_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Synthetic demo record was not found.",
        )
    return record


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_assessment_pdf(
    participant_id: str = Form(..., max_length=MAX_PARTICIPANT_ID_LENGTH),
    record_type: Literal["real", "demo"] = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Preserve and process a PDF, keeping demo and real records separate."""
    if not _PARTICIPANT_ID.fullmatch(participant_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Use a pseudonymous participant ID containing letters, digits, _ or -.",
        )
    if record_type == "demo" and "demo" not in participant_id.casefold():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Synthetic demonstration IDs must visibly include DEMO.",
        )
    if record_type == "real" and "demo" in participant_id.casefold():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="DEMO participant IDs must be stored as demo records.",
        )

    max_bytes = settings.max_document_upload_bytes
    assessment_id = assessment_store.create_id()
    assessment_dir = assessment_store.assessment_dir(assessment_id, record_type)
    original_path = assessment_dir / "original.pdf"
    header = bytearray()
    total_bytes = 0
    try:
        original_path.parent.mkdir(parents=True, exist_ok=True)
        with original_path.open("wb") as uploaded_pdf:
            while chunk := await file.read(64 * 1024):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            "Assessment PDF exceeds the "
                            f"{max_bytes}-byte upload limit."
                        ),
                    )
                if len(header) < 5:
                    header.extend(chunk[: 5 - len(header)])
                uploaded_pdf.write(chunk)
    except HTTPException:
        _remove_partial_original(original_path)
        raise
    except OSError as error:
        _remove_partial_original(original_path)
        logger.exception("Could not preserve assessment PDF %s", assessment_id)
        raise ApplicationError("The assessment PDF could not be saved.") from error

    if (
        not bytes(header).startswith(b"%PDF-")
        and Path(file.filename or "").suffix.casefold() != ".pdf"
        and file.content_type != "application/pdf"
    ):
        _remove_partial_original(original_path)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload an assessment PDF.",
        )

    def save_progress(report: dict[str, Any]) -> None:
        report["original_pdf_url"] = f"/assessments/{assessment_id}/original"
        report["expected_task_count"] = len(TASK_PARTS)
        assessment_store.save_report(report)

    try:
        active_catalogue = reference_store.get_active()
        report = process_assessment_pdf(
            pdf_path=original_path,
            assessment_dir=assessment_dir,
            assessment_id=assessment_id,
            participant_id=participant_id,
            record_type=record_type,
            active_catalogue=active_catalogue,
            reference_store_active=active_catalogue is not None,
            progress_callback=save_progress,
        )
    except PDFProcessingError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    save_progress(report)
    logger.info(
        "Processed %s KADYSNET assessment %s for participant %s",
        record_type,
        assessment_id,
        participant_id,
    )
    return report


@router.post("/{assessment_id}/pages/{page_number}/retry")
def retry_assessment_page_endpoint(
    assessment_id: str,
    page_number: int,
) -> dict[str, Any]:
    """Retry one failed page without rerunning completed assessment pages."""
    record = _get_assessment_or_404(assessment_id)
    if page_number < 1 or page_number > 6:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Only assessment pages 1 through 6 can be retried.",
        )
    active_catalogue = None
    reference_id = record.get("reference", {}).get("reference_id")
    if isinstance(reference_id, str):
        active_catalogue = reference_store.get(reference_id)
    try:
        updated = retry_assessment_page(
            report=record,
            pdf_path=_assessment_directory(record) / "original.pdf",
            assessment_dir=_assessment_directory(record),
            active_catalogue=active_catalogue,
            page_number=page_number,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except PDFProcessingError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    assessment_store.save_report(updated)
    return updated


def _remove_partial_original(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove incomplete assessment upload %s", path)


@router.get("/{assessment_id}")
def get_assessment(assessment_id: str) -> dict[str, Any]:
    """Return one assessment report without exposing non-task page content."""
    return _get_assessment_or_404(assessment_id)


@router.get("/{assessment_id}/report.json")
def download_assessment_report(assessment_id: str) -> JSONResponse:
    """Download the structured research assessment report."""
    record = _get_assessment_or_404(assessment_id)
    return JSONResponse(
        content=record,
        headers={
            "Content-Disposition": (
                f'attachment; filename="{assessment_id}_assessment_report.json"'
            )
        },
    )


@router.get("/{assessment_id}/original")
def get_original_assessment(assessment_id: str) -> FileResponse:
    """Serve the preserved PDF for an authorized local research review."""
    record = _get_assessment_or_404(assessment_id)
    path = _assessment_directory(record) / "original.pdf"
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original assessment PDF was not found.",
        )
    return FileResponse(path, media_type="application/pdf")


@router.get("/{assessment_id}/pages/{page_number}/image")
def get_assessment_page_image(
    assessment_id: str, page_number: int
) -> FileResponse:
    """Serve only pages identified as one of the six handwriting tasks."""
    record = _get_assessment_or_404(assessment_id)
    if not any(
        task.get("page_number") == page_number for task in record.get("tasks", [])
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Page is not part of a supported handwriting task.",
        )
    path = (
        _assessment_directory(record)
        / "pages"
        / f"page_{page_number:03}.png"
    )
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Rendered assessment page was not found.",
        )
    return FileResponse(path, media_type="image/png")


@router.get("/{assessment_id}/pages/{page_number}/lines/{line_number}")
def get_assessment_ocr_line(
    assessment_id: str,
    page_number: int,
    line_number: int,
) -> FileResponse:
    """Serve an OCR line crop, labelled as full-page content until calibrated."""
    record = _get_assessment_or_404(assessment_id)
    task = next(
        (
            item
            for item in record.get("tasks", [])
            if item.get("page_number") == page_number
        ),
        None,
    )
    if (
        task is None
        or line_number < 1
        or not any(
            line.get("line_number") == line_number
            for line in task.get("ocr_lines", [])
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment OCR line crop was not found.",
        )
    path = (
        _assessment_directory(record)
        / "ocr_lines"
        / f"page_{page_number:03}"
        / f"line_{line_number:03}.png"
    )
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment OCR line crop was not found.",
        )
    return FileResponse(path, media_type="image/png")


@router.get("/{assessment_id}/pages/{page_number}/roi-debug/image")
def get_assessment_roi_debug_image(
    assessment_id: str,
    page_number: int,
) -> FileResponse:
    """Serve the detected rectangle overlay for one assessment task page."""
    record = _get_assessment_or_404(assessment_id)
    if not any(
        task.get("page_number") == page_number
        for task in record.get("tasks", [])
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="ROI debug output is not available for this task page.",
        )
    path = (
        _assessment_directory(record)
        / "roi_debug"
        / f"page_{page_number:03}"
        / "roi_debug.png"
    )
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="ROI debug image was not found.",
        )
    return FileResponse(path, media_type="image/png")


@router.get("/{assessment_id}/pages/{page_number}/roi-debug/json")
def get_assessment_roi_debug_json(
    assessment_id: str,
    page_number: int,
) -> JSONResponse:
    """Serve structured ROI boxes, confidence and manual-review metadata."""
    record = _get_assessment_or_404(assessment_id)
    if not any(
        task.get("page_number") == page_number
        for task in record.get("tasks", [])
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="ROI debug data is not available for this task page.",
        )
    path = (
        _assessment_directory(record)
        / "roi_debug"
        / f"page_{page_number:03}"
        / "rois.json"
    )
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="ROI debug JSON was not found.",
        )
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ApplicationError("ROI debug JSON could not be read.") from error
    return JSONResponse(content=content)


def _get_assessment_or_404(assessment_id: str) -> dict[str, Any]:
    if not _ASSESSMENT_ID.fullmatch(assessment_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment was not found.",
        )
    record = assessment_store.get(assessment_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment was not found.",
        )
    return record


def _assessment_directory(record: dict[str, Any]) -> Path:
    record_type = record.get("record_type")
    if record_type == "real":
        validated_record_type: AssessmentRecordType = "real"
    elif record_type == "demo":
        validated_record_type = "demo"
    else:
        raise ApplicationError("Assessment record has an invalid data class.")
    return assessment_store.assessment_dir(
        str(record.get("assessment_id", "")),
        validated_record_type,
    )
