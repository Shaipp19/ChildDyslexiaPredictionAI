"""Writer-independent split and OCR evaluation report endpoints."""

from typing import Literal

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from childhandwritingai.services.ocr.annotation_store import annotation_store
from childhandwritingai.services.ocr.dataset_splitting import (
    DEFAULT_RATIOS,
    split_store,
)
from childhandwritingai.services.ocr.evaluation_reporting import (
    EvaluationPreparationError,
    create_evaluation_report,
    get_report_path,
)

router = APIRouter(prefix="/evaluation", tags=["OCR evaluation"])


class SplitRequest(BaseModel):
    """Writer-level split proportions and deterministic shuffle seed."""

    train_ratio: float = Field(default=DEFAULT_RATIOS["train"], gt=0, lt=1)
    validation_ratio: float = Field(default=DEFAULT_RATIOS["validation"], gt=0, lt=1)
    test_ratio: float = Field(default=DEFAULT_RATIOS["test"], gt=0, lt=1)
    seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def validate_ratios(self) -> "SplitRequest":
        if abs(self.train_ratio + self.validation_ratio + self.test_ratio - 1.0) > 1e-8:
            raise ValueError("Train, validation, and test ratios must sum to 1.")
        return self

    def ratios(self) -> dict[str, float]:
        """Return named ratios for the split service."""
        return {
            "train": self.train_ratio,
            "validation": self.validation_ratio,
            "test": self.test_ratio,
        }


class EvaluationRequest(BaseModel):
    """Requested dataset partition for an OCR evaluation report."""

    split: Literal["train", "validation", "test", "all"] = "test"


@router.post("/splits")
def create_writer_independent_splits(
    request: SplitRequest,
) -> dict[str, object]:
    """Assign every writer wholly to one of train, validation, or test."""
    annotations = annotation_store.list_all()
    if not annotations:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Save ground-truth annotations before creating dataset splits.",
        )
    try:
        manifest = split_store.create(
            annotations,
            ratios=request.ratios(),
            seed=request.seed,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    return manifest


@router.get("/splits")
def get_writer_independent_splits() -> dict[str, object]:
    """Return the saved writer-to-split manifest."""
    manifest = split_store.get()
    if manifest is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset splits have not been created.",
        )
    return manifest


@router.post("/report")
def generate_ocr_evaluation(
    request: EvaluationRequest,
) -> dict[str, object]:
    """Generate machine-readable metrics and confusion reports for a split."""
    try:
        return create_evaluation_report(request.split)
    except EvaluationPreparationError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error


@router.get("/reports/{report_id}/json")
def download_evaluation_json(report_id: str) -> FileResponse:
    """Download a generated aggregate and per-annotation JSON evaluation."""
    return _report_file(report_id, "json", "application/json")


@router.get("/reports/{report_id}/csv")
def download_evaluation_csv(report_id: str) -> FileResponse:
    """Download per-annotation evaluation metrics as a CSV."""
    return _report_file(report_id, "csv", "text/csv")


@router.get("/reports/{report_id}/confusions.csv")
def download_character_confusions(report_id: str) -> FileResponse:
    """Download the character confusion counts as CSV."""
    return _report_file(report_id, "confusions", "text/csv")


def _report_file(report_id: str, kind: str, media_type: str) -> FileResponse:
    try:
        path = get_report_path(report_id, kind)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation report was not found.",
        ) from error
    return FileResponse(path, media_type=media_type, filename=path.name)
