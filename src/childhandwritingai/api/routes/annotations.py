"""Ground-truth annotation and train-only dataset manifest endpoints."""

import re
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, model_validator

from childhandwritingai.core.config import settings
from childhandwritingai.services.ocr.annotation_store import annotation_store
from childhandwritingai.services.ocr.dataset_splitting import split_store
from childhandwritingai.services.ocr.transcription_store import transcription_store

router = APIRouter(prefix="/annotations", tags=["ground-truth annotations"])
_IMAGE_FILENAME = re.compile(r"[0-9a-f]{32}\.(?:jpg|png|bmp|tiff|webp)\Z")
_IMAGE_ID = re.compile(r"[0-9a-f]{32}\Z")


class AnnotationSubmission(BaseModel):
    """Reviewer-authored page or line transcription for an uploaded image."""

    filename: str
    writer_id: str = Field(min_length=1, max_length=128)
    scope: Literal["page", "line"]
    line_number: int | None = Field(default=None, ge=1)
    transcription: str = Field(max_length=100_000)

    @model_validator(mode="after")
    def validate_line_scope(self) -> "AnnotationSubmission":
        if not self.writer_id.strip():
            raise ValueError("writer_id must contain a non-whitespace character.")
        if self.scope == "line" and self.line_number is None:
            raise ValueError("line_number is required for line-level annotations.")
        if self.scope == "page" and self.line_number is not None:
            raise ValueError("line_number must be omitted for page-level annotations.")
        return self


@router.post("")
def save_annotation(submission: AnnotationSubmission) -> dict[str, Any]:
    """Store an exact manual transcription and snapshot available raw OCR."""
    if not _IMAGE_FILENAME.fullmatch(submission.filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    source_path = settings.resolve_path(settings.raw_images_dir) / submission.filename
    if not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )

    line_number = submission.line_number
    if submission.scope == "line":
        crop_path = (
            settings.resolve_path(settings.line_crops_dir)
            / Path(submission.filename).stem
            / f"line_{line_number:03}.png"
        )
        if not crop_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Segmented line crop was not found.",
            )

    raw_ocr_transcription, raw_ocr_model_name = _ocr_for_scope(
        submission.filename,
        submission.scope,
        line_number,
    )
    annotation = annotation_store.save(
        filename=submission.filename,
        writer_id=submission.writer_id.strip(),
        scope=submission.scope,
        line_number=line_number,
        transcription=submission.transcription,
        raw_ocr_transcription=raw_ocr_transcription,
        raw_ocr_model_name=raw_ocr_model_name,
    )
    return {"annotation": annotation}


@router.get("")
def list_annotations() -> dict[str, object]:
    """List saved ground-truth annotations."""
    return {"annotations": annotation_store.list_all()}


@router.get("/images/{image_id}")
def get_image_annotations(image_id: str) -> dict[str, object]:
    """Return all page-level and line-level annotations for one image."""
    if not _IMAGE_ID.fullmatch(image_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image ID was not found.",
        )
    return {
        "image_id": image_id,
        "annotations": annotation_store.get_for_image(image_id),
    }


@router.get("/training-manifest")
def get_training_manifest() -> dict[str, object]:
    """Return annotations from train writers only, never validation or test."""
    annotations = annotation_store.list_all()
    try:
        training_annotations = split_store.training_annotations(annotations)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    return {
        "split": "train",
        "writer_independent": True,
        "annotations": training_annotations,
    }


def _ocr_for_scope(
    filename: str,
    scope: Literal["page", "line"],
    line_number: int | None,
) -> tuple[str | None, str | None]:
    record = transcription_store.get(filename)
    if record is None:
        return None, None
    if scope == "page":
        return str(record["raw_transcription"]), str(record["model_name"])
    for line in record.get("lines", []):
        if line.get("line_number") == line_number:
            return str(line["raw_transcription"]), str(record["model_name"])
    return None, None
