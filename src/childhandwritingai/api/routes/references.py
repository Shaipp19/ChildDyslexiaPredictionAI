"""Master-reference PDF upload, review, verification, and activation APIs."""

import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.services.documents.ocr_fallback import (
    recognize_printed_reference_page,
)
from childhandwritingai.services.documents.pdf_processor import (
    PDFProcessingError,
    PDFProcessingResult,
    process_pdf,
)
from childhandwritingai.services.documents.reference_store import reference_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/references", tags=["reference catalogues"])
_REFERENCE_ID = re.compile(r"[0-9a-f]{32}\Z")


class ReferencePrompt(BaseModel):
    """Reviewer-editable prompt candidate from a master PDF page."""

    prompt_id: str = Field(min_length=1, max_length=128)
    page_number: int = Field(ge=1)
    task_type: Literal["word", "sentence", "paragraph", "unknown"]
    expected_text: str = Field(min_length=1, max_length=10_000)
    prompt_sequence: int = Field(ge=1)
    answer_region: dict[str, Any] | None = None


class CatalogueUpdate(BaseModel):
    """Reviewed catalogue prompt data supplied by a researcher."""

    prompts: list[ReferencePrompt] = Field(min_length=1, max_length=5000)


class VerificationRequest(BaseModel):
    """Reviewer decision required before a catalogue can be activated."""

    reviewer_id: str = Field(min_length=1, max_length=128)
    approved: bool


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_reference_pdf(
    reference_key: str = Form(
        ...,
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$",
    ),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Extract prompt candidates from a master PDF and save an unverified draft."""
    max_bytes = settings.max_document_upload_bytes
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Reference PDF exceeds the {max_bytes}-byte upload limit.",
        )

    reference_id = reference_store.create_id()
    if not content.startswith(b"%PDF-") and file.content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a PDF master reference document.",
        )

    reference_dir = (
        settings.resolve_path(settings.reference_documents_dir) / reference_id
    )
    original_path = reference_dir / "original.pdf"
    try:
        reference_dir.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(content)
        result = process_pdf(
            original_path,
            reference_dir / "pages",
            ocr_page=recognize_printed_reference_page,
        )
    except PDFProcessingError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    except OSError as error:
        logger.exception("Could not preserve reference PDF %s", reference_key)
        raise ApplicationError("The reference PDF could not be saved.") from error

    catalogue = _build_catalogue(
        reference_id=reference_id,
        reference_key=reference_key,
        original_filename=Path(file.filename or "reference.pdf").name,
        result=result,
    )
    return reference_store.create_draft(catalogue)


@router.get("")
def list_reference_catalogues() -> dict[str, list[dict[str, Any]]]:
    """List available catalogue versions."""
    return {"catalogues": reference_store.list()}


@router.get("/active")
def get_active_reference() -> dict[str, Any]:
    """Return the active, verified catalogue or an explicit inactive state."""
    active = reference_store.get_active()
    return active if active is not None else {"active": False}


@router.get("/{reference_id}")
def get_reference_catalogue(reference_id: str) -> dict[str, Any]:
    """Retrieve one reference catalogue version."""
    record = _get_reference_or_404(reference_id)
    return record


@router.put("/{reference_id}/catalogue")
def update_reference_catalogue(
    reference_id: str, update: CatalogueUpdate
) -> dict[str, Any]:
    """Save reviewer-corrected prompt candidates as an unverified draft."""
    existing = _get_reference_or_404(reference_id)
    if existing.get("status") == "active":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Create a new catalogue version before editing an active reference.",
        )
    record = reference_store.update_prompts(
        reference_id, [prompt.model_dump() for prompt in update.prompts]
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reference catalogue was not found.",
        )
    return record


@router.post("/{reference_id}/verify")
def verify_reference_catalogue(
    reference_id: str, request: VerificationRequest
) -> dict[str, Any]:
    """Record an explicit reviewer decision on extracted and edited prompts."""
    record = _get_reference_or_404(reference_id)
    if record.get("status") == "active":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Create a new catalogue version before changing an active reference.",
        )
    prompts = record.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A catalogue must contain reviewed prompt entries before verification.",
        )
    record["verification_status"] = (
        "verified" if request.approved else "rejected"
    )
    record["status"] = "draft"
    record["verified_by"] = request.reviewer_id
    record["verified_at"] = datetime.now(UTC).isoformat()
    return reference_store.save(record)


@router.post("/{reference_id}/activate")
def activate_reference_catalogue(reference_id: str) -> dict[str, Any]:
    """Activate a catalogue only after explicit reviewer verification."""
    record = _get_reference_or_404(reference_id)
    if record.get("verification_status") != "verified":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Verify the reference catalogue before activating it.",
        )
    activated = reference_store.activate(reference_id)
    if activated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reference catalogue was not found.",
        )
    return activated


@router.get("/{reference_id}/pages/{page_number}/image")
def get_reference_page_image(reference_id: str, page_number: int) -> FileResponse:
    """Serve one rendered master-reference page for reviewer verification."""
    record = _get_reference_or_404(reference_id)
    source_pages = record.get("source_pages")
    if not isinstance(source_pages, list) or not any(
        isinstance(page, dict) and page.get("page_number") == page_number
        for page in source_pages
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reference page was not found.",
        )
    path = (
        settings.resolve_path(settings.reference_documents_dir)
        / reference_id
        / "pages"
        / f"page_{page_number:03}.png"
    )
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Rendered reference page image was not found.",
        )
    return FileResponse(path, media_type="image/png")


@router.get("/{reference_id}/original")
def get_original_reference_pdf(reference_id: str) -> FileResponse:
    """Serve the exact uploaded master-reference PDF."""
    _get_reference_or_404(reference_id)
    path = (
        settings.resolve_path(settings.reference_documents_dir)
        / reference_id
        / "original.pdf"
    )
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original reference PDF was not found.",
        )
    return FileResponse(path, media_type="application/pdf")


def _build_catalogue(
    *,
    reference_id: str,
    reference_key: str,
    original_filename: str,
    result: PDFProcessingResult,
) -> dict[str, Any]:
    """Create reviewable candidates without inventing answer coordinates."""
    prompts: list[dict[str, Any]] = []
    source_pages: list[dict[str, Any]] = []
    sequence = 0
    for page in result.pages:
        source_pages.append(
            {
                "page_number": page.page_number,
                "text_source": page.text_source,
                "extracted_text": page.extracted_text,
                "image_url": (
                    f"/references/{reference_id}/pages/{page.page_number}/image"
                ),
            }
        )
        for text in page.text_blocks:
            candidate_text = text.strip()
            if not candidate_text:
                continue
            sequence += 1
            prompts.append(
                {
                    "prompt_id": f"p{page.page_number:03}-t{sequence:04}",
                    "page_number": page.page_number,
                    "task_type": _infer_task_type(candidate_text),
                    "expected_text": candidate_text,
                    "prompt_sequence": sequence,
                    "answer_region": None,
                    "source_text": candidate_text,
                    "review_status": "pending",
                }
            )
    return {
        "reference_id": reference_id,
        "reference_key": reference_key,
        "original_filename": original_filename,
        "original_file_url": f"/references/{reference_id}/original",
        "source_pages": source_pages,
        "prompts": prompts,
        "created_at": datetime.now(UTC).isoformat(),
    }


def _infer_task_type(text: str) -> str:
    """Suggest a task category for reviewer confirmation; do not alter text."""
    words = text.split()
    if len(words) <= 1:
        return "word"
    if len(words) > 20 or len(re.findall(r"[.!?](?:\s|$)", text)) > 1:
        return "paragraph"
    if re.search(r"[.!?]$", text.strip()):
        return "sentence"
    return "unknown"


def _get_reference_or_404(reference_id: str) -> dict[str, Any]:
    if not _REFERENCE_ID.fullmatch(reference_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reference catalogue was not found.",
        )
    record = reference_store.get(reference_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reference catalogue was not found.",
        )
    return record
