"""TrOCR recognition endpoints for segmented handwriting line crops."""

import json
import logging
import re
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.services.ocr.recognition_service import recognition_service
from childhandwritingai.services.ocr.transcription_store import transcription_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/images", tags=["OCR recognition"])
history_router = APIRouter(prefix="/ocr", tags=["OCR history"])
_IMAGE_FILENAME = re.compile(r"[0-9a-f]{32}\.(?:jpg|png|bmp|tiff|webp)\Z")


class EditedTranscriptionUpdate(BaseModel):
    """User-verified text saved separately from the model's raw output."""

    edited_transcription: str = Field(max_length=100_000)


@router.post("/{filename}/lines/{line_number}/recognize")
def recognize_line(
    filename: str,
    line_number: int,
    max_new_tokens: Annotated[int | None, Query(ge=1, le=512)] = None,
) -> dict[str, object]:
    """Recognize one saved line crop and return unmodified model output."""
    crop_path = _line_crop_path(filename, line_number)
    result = recognition_service.recognize_file(crop_path, max_new_tokens)
    return {
        "filename": filename,
        "line_number": line_number,
        "raw_transcription": result.raw_transcription,
        "model_name": result.model_name,
        "processing_time_seconds": result.processing_time_seconds,
        "alternatives": list(result.alternatives),
        "character_confidence": list(result.character_confidence),
        "confidence_available": result.confidence_available,
    }


@router.post("/{filename}/recognize")
def recognize_page(
    filename: str,
    max_new_tokens: Annotated[int | None, Query(ge=1, le=512)] = None,
) -> dict[str, object]:
    """Recognize every saved line crop in reading order."""
    line_files = _segmented_line_files(filename)
    result = recognition_service.recognize_files(line_files, max_new_tokens)
    record = transcription_store.save_recognition(filename, result)
    return {
        "filename": filename,
        "original_url": f"/images/{filename}/original",
        "raw_transcription": result.raw_transcription,
        "edited_transcription": record["edited_transcription"],
        "is_verified": record["is_verified"],
        "model_name": result.model_name,
        "processing_time_seconds": result.processing_time_seconds,
        "lines": [
            {
                "line_number": line.line_number,
                "raw_transcription": line.raw_transcription,
                "processing_time_seconds": line.processing_time_seconds,
                "alternatives": list(line.alternatives),
                "character_confidence": list(line.character_confidence),
                "confidence_available": line.confidence_available,
            }
            for line in result.lines
        ],
    }


@router.get("/{filename}/transcription")
def get_transcription(filename: str) -> dict[str, Any]:
    """Return saved raw OCR output and the separately editable transcription."""
    _image_stem(filename)
    record = transcription_store.get(filename)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OCR has not been run for this image.",
        )
    return record


@router.put("/{filename}/transcription")
def save_edited_transcription(
    filename: str,
    update: EditedTranscriptionUpdate,
) -> dict[str, Any]:
    """Save a user-verified transcription without changing raw model output."""
    _image_stem(filename)
    try:
        return transcription_store.save_edited_transcription(
            filename, update.edited_transcription
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OCR has not been run for this image.",
        ) from error


@router.get("/{filename}/transcription.txt")
def download_transcription(filename: str) -> Response:
    """Download the manually editable transcription as UTF-8 plain text."""
    record = _get_saved_record(filename)
    return Response(
        content=record["edited_transcription"],
        media_type="text/plain",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{Path(filename).stem}_transcription.txt"'
            )
        },
    )


@router.get("/{filename}/result.json")
def download_ocr_result(filename: str) -> JSONResponse:
    """Download raw OCR, edited text, line results, and processing metadata."""
    record = _get_saved_record(filename)
    return JSONResponse(
        content=record,
        headers={
            "Content-Disposition": (
                f'attachment; filename="{Path(filename).stem}_ocr_result.json"'
            )
        },
    )


@history_router.get("/history")
def get_ocr_history() -> dict[str, object]:
    """List saved OCR results for the history page."""
    return {"results": transcription_store.list_history()}


def _image_stem(filename: str) -> str:
    if not _IMAGE_FILENAME.fullmatch(filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    return Path(filename).stem


def _get_saved_record(filename: str) -> dict[str, Any]:
    _image_stem(filename)
    record = transcription_store.get(filename)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OCR has not been run for this image.",
        )
    return record


def _line_crop_path(filename: str, line_number: int) -> Path:
    stem = _image_stem(filename)
    crop_path = (
        settings.resolve_path(settings.line_crops_dir)
        / stem
        / f"line_{line_number:03}.png"
    )
    if line_number < 1 or not crop_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Line crop was not found. Run line segmentation first.",
        )
    return crop_path


def _segmented_line_files(filename: str) -> list[tuple[int, Path]]:
    stem = _image_stem(filename)
    line_directory = settings.resolve_path(settings.line_crops_dir) / stem
    metadata_path = line_directory / "segmentation.json"
    if not metadata_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Line segmentation has not been run for this image.",
        )
    try:
        metadata: Any = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.exception("Could not read line segmentation metadata for %s.", filename)
        raise ApplicationError("Line segmentation data could not be read.") from error

    lines = metadata.get("lines") if isinstance(metadata, dict) else None
    if not isinstance(lines, list):
        raise ApplicationError("Line segmentation metadata has an invalid format.")

    line_files: list[tuple[int, Path]] = []
    for line in lines:
        if not isinstance(line, dict):
            raise ApplicationError("Line segmentation metadata has an invalid format.")
        line_number = line.get("line_number")
        if not isinstance(line_number, int) or line_number < 1:
            raise ApplicationError("Line segmentation metadata has an invalid line number.")
        crop_path = line_directory / f"line_{line_number:03}.png"
        if not crop_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Line crop {line_number} was not found.",
            )
        line_files.append((line_number, crop_path))

    if not line_files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No handwriting lines are available to recognize.",
        )
    return sorted(line_files, key=lambda item: item[0])
