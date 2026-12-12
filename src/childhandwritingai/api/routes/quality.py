"""Image-quality report endpoint."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import InvalidImageError
from childhandwritingai.services.imaging.ingestion import load_image
from childhandwritingai.services.imaging.quality_assessment import (
    assess_image_quality,
)

router = APIRouter(prefix="/images", tags=["image quality"])
_IMAGE_FILENAME = re.compile(r"[0-9a-f]{32}\.(?:jpg|png|bmp|tiff|webp)\Z")


@router.get("/{filename}/quality")
def get_image_quality(filename: str) -> dict[str, object]:
    """Return heuristic quality measurements for one uploaded image."""
    if not _IMAGE_FILENAME.fullmatch(filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    source_path = settings.resolve_path(settings.raw_images_dir) / filename
    if not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    try:
        report = assess_image_quality(load_image(source_path))
    except InvalidImageError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded image could not be decoded.",
        ) from error

    return {
        "filename": filename,
        "width": report.width,
        "height": report.height,
        "is_suitable": report.is_suitable,
        "issues": list(report.issues),
        "metrics": {
            "mean_brightness": report.mean_brightness,
            "contrast_stddev": report.contrast_stddev,
            "sharpness_variance": report.sharpness_variance,
        },
        "assessment_note": "Heuristic image indicators; not a prediction of OCR accuracy.",
    }
