"""Unified typed-text, handwritten-image, and PDF document endpoints."""

import logging
import mimetypes
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from childhandwritingai.api.routes.images import MAX_UPLOAD_BYTES, store_image_content
from childhandwritingai.api.routes.ocr import (
    EditedTranscriptionUpdate,
    recognize_page,
    save_edited_transcription,
)
from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.services.documents.document_classifier import (
    classify_pdf_document,
)
from childhandwritingai.services.documents.document_store import document_store
from childhandwritingai.services.documents.ocr_fallback import (
    recognize_general_pdf_page,
)
from childhandwritingai.services.documents.pdf_processor import (
    PDFProcessingError,
    process_pdf,
)
from childhandwritingai.services.documents.reference_store import reference_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])
_DOCUMENT_ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_FREE_TEXT_CHARS = settings.max_free_text_chars
SUPPORTED_IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


class FreeTextInput(BaseModel):
    """Free text submitted as a one-page document."""

    text: str = Field(min_length=1, max_length=MAX_FREE_TEXT_CHARS)


class VerifiedTranscriptionInput(BaseModel):
    """Manually verified text stored separately from raw OCR output."""

    edited_transcription: str = Field(max_length=MAX_FREE_TEXT_CHARS)


@router.post("/text", status_code=status.HTTP_201_CREATED)
def create_text_document(request: FreeTextInput) -> dict[str, Any]:
    """Store typed text without OCR or spelling normalization."""
    document_id = document_store.create_id()
    now = datetime.now(UTC).isoformat()
    record: dict[str, Any] = {
        "document_id": document_id,
        "input_type": "free_text",
        "original_filename": None,
        "image_filename": None,
        "original_file_url": None,
        "created_at": now,
        "page_count": 1,
        "processing_status": "processed",
        "reference_match_status": "not_applicable",
        "raw_ocr": None,
        "verified_transcription": None,
        "pages": [
            {
                "page_number": 1,
                "task_type": None,
                "prompt_id": None,
                "reference_text": None,
                "extracted_text": request.text,
                "text_source": "user_text",
                "processing_status": "processed",
                "reference_match_status": "not_applicable",
                "image_url": None,
                "crop_urls": [],
            }
        ],
    }
    document_store.save_metadata(record)
    return record


@router.put("/{document_id}/transcription")
def save_document_transcription(
    document_id: str, request: VerifiedTranscriptionInput
) -> dict[str, object]:
    """Reuse the existing transcription store and mirror its verified text."""
    record = _get_document_or_404(document_id)
    if record.get("input_type") != "handwritten_image":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Verified OCR transcription is available for uploaded images.",
        )
    filename = record.get("image_filename")
    if not isinstance(filename, str):
        raise ApplicationError("The uploaded image record is missing its image ID.")
    transcription = save_edited_transcription(
        filename,
        EditedTranscriptionUpdate(
            edited_transcription=request.edited_transcription
        ),
    )
    record["verified_transcription"] = transcription["edited_transcription"]
    document_store.save_metadata(record)
    return {**record, "verified_at": transcription["verified_at"]}


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate, preserve, and process an uploaded image or PDF."""
    max_bytes = settings.max_document_upload_bytes
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Document exceeds the {max_bytes}-byte upload limit.",
        )

    original_filename = Path(file.filename or "upload").name
    suffix = Path(original_filename).suffix.lower()
    is_pdf = (
        content.startswith(b"%PDF-")
        or suffix == ".pdf"
        or file.content_type == "application/pdf"
    )
    if is_pdf:
        return _process_pdf_upload(original_filename, content)

    if len(content) > min(MAX_UPLOAD_BYTES, max_bytes):
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Image exceeds the 10 MB image upload limit.",
        )
    if suffix and suffix not in SUPPORTED_IMAGE_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a supported image or PDF file.",
        )

    image_filename = store_image_content(content)
    document_id = document_store.create_id()
    raw_image = settings.resolve_path(settings.raw_images_dir) / image_filename
    original_path = document_store.document_dir(document_id) / (
        f"original{Path(image_filename).suffix}"
    )
    try:
        original_path.parent.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(content)
    except OSError as error:
        logger.exception("Could not preserve uploaded image for document %s", document_id)
        raise ApplicationError("The original image could not be saved.") from error

    record: dict[str, Any] = {
        "document_id": document_id,
        "input_type": "handwritten_image",
        "original_filename": original_filename,
        "image_filename": image_filename,
        "original_file_url": f"/documents/{document_id}/original",
        "created_at": datetime.now(UTC).isoformat(),
        "page_count": 1,
        "processing_status": "uploaded",
        "reference_match_status": "not_applicable",
        "raw_ocr": None,
        "verified_transcription": None,
        "pages": [
            {
                "page_number": 1,
                "task_type": None,
                "prompt_id": None,
                "reference_text": None,
                "extracted_text": None,
                "text_source": "pending_ocr",
                "processing_status": "uploaded",
                "reference_match_status": "not_applicable",
                "image_url": f"/images/{image_filename}/original",
                "crop_urls": [],
            }
        ],
    }
    document_store.save_metadata(record)
    logger.info(
        "Created handwritten-image document %s from %s at %s",
        document_id,
        original_filename,
        raw_image,
    )
    return record


@router.get("")
def list_documents() -> dict[str, list[dict[str, object]]]:
    """List saved document metadata newest-first."""
    return {"documents": document_store.list()}


@router.get("/{document_id}")
def get_document(document_id: str) -> dict[str, object]:
    """Retrieve saved document status and page-level processing results."""
    record = _get_document_or_404(document_id)
    return record


@router.post("/{document_id}/recognize")
def recognize_document_image(document_id: str) -> dict[str, object]:
    """Run the existing image OCR route and persist its raw output on the document."""
    record = _get_document_or_404(document_id)
    if record.get("input_type") != "handwritten_image":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Recognition through this route is available for uploaded images.",
        )
    filename = record.get("image_filename")
    if not isinstance(filename, str):
        raise ApplicationError("The uploaded image record is missing its image ID.")

    result = recognize_page(filename)
    pages = record.get("pages")
    if not isinstance(pages, list) or not pages or not isinstance(pages[0], dict):
        raise ApplicationError("The uploaded image record has invalid page metadata.")
    pages[0]["extracted_text"] = result["raw_transcription"]
    pages[0]["text_source"] = "trocr"
    pages[0]["processing_status"] = "processed"
    record["processing_status"] = "processed"
    record["raw_ocr"] = {
        "raw_transcription": result["raw_transcription"],
        "model_name": result["model_name"],
        "processing_time_seconds": result["processing_time_seconds"],
        "lines": result["lines"],
    }
    document_store.save_metadata(record)
    return {**record, **result}


@router.get("/{document_id}/original")
def get_original_document(document_id: str) -> FileResponse:
    """Serve the exact original file preserved for an uploaded document."""
    record = _get_document_or_404(document_id)
    path = document_store.document_dir(document_id) / _stored_original_name(record)
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The original document was not found.",
        )
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)


@router.get("/{document_id}/pages/{page_number}/image")
def get_document_page_image(document_id: str, page_number: int) -> FileResponse:
    """Serve the rendered image for one ordered PDF page."""
    record = _get_document_or_404(document_id)
    pages = record.get("pages")
    if not isinstance(pages, list) or not any(
        isinstance(page, dict) and page.get("page_number") == page_number
        for page in pages
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The requested document page was not found.",
        )
    path = document_store.document_dir(document_id) / "pages" / f"page_{page_number:03}.png"
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The rendered page image was not found.",
        )
    return FileResponse(path, media_type="image/png")


def _process_pdf_upload(original_filename: str, content: bytes) -> dict[str, Any]:
    document_id = document_store.create_id()
    try:
        original_path = document_store.save_original(
            document_id, "original.pdf", content
        )
        result = process_pdf(
            original_path,
            document_store.document_dir(document_id) / "pages",
            ocr_page=recognize_general_pdf_page,
        )
    except PDFProcessingError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    active_catalogue = reference_store.get_active()
    classification = classify_pdf_document(
        result.pages,
        active_catalogue,
        has_mixed_content=result.has_mixed_content,
    )
    pages: list[dict[str, object]] = []
    for page, page_match in zip(result.pages, classification.pages, strict=True):
        pages.append(
            {
                "page_number": page.page_number,
                "task_type": page_match.task_type,
                "prompt_id": page_match.prompt_id,
                "reference_text": page_match.reference_text,
                "extracted_text": page.extracted_text,
                "text_source": page.text_source,
                "processing_status": "processed",
                "reference_match_status": page_match.reference_match_status,
                "image_url": (
                    f"/documents/{document_id}/pages/{page.page_number}/image"
                ),
                "crop_urls": [],
                "width": page.width,
                "height": page.height,
                "rotation": page.rotation,
            }
        )
    record: dict[str, Any] = {
        "document_id": document_id,
        "input_type": classification.input_type,
        "original_filename": original_filename,
        "image_filename": None,
        "original_file_url": f"/documents/{document_id}/original",
        "created_at": datetime.now(UTC).isoformat(),
        "page_count": result.page_count,
        "processing_status": "processed",
        "reference_match_status": classification.reference_match_status,
        "raw_ocr": None,
        "verified_transcription": None,
        "pages": pages,
    }
    document_store.save_metadata(record)
    return record


def _get_document_or_404(document_id: str) -> dict[str, object]:
    if not _DOCUMENT_ID.fullmatch(document_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document was not found.",
        )
    record = document_store.get(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document was not found.",
        )
    return record


def _stored_original_name(record: dict[str, object]) -> str:
    if record.get("input_type") in {
        "general_pdf",
        "assessment_pdf",
        "mixed_content_pdf",
    }:
        return "original.pdf"
    filename = record.get("original_filename")
    suffix = Path(filename).suffix.lower() if isinstance(filename, str) else ".txt"
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".bin"
    return f"original{suffix}"
