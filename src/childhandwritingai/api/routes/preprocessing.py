"""Image preprocessing and variant retrieval endpoints."""

import logging
import re
from pathlib import Path

import cv2
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError, InvalidImageError
from childhandwritingai.services.imaging.preprocessing import (
    generate_preprocessing_variants,
    load_image,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/images", tags=["preprocessing"])
VARIANT_LABELS = {
    "original": "Original",
    "grayscale": "Grayscale",
    "denoised": "Denoised (Gaussian)",
    "contrast-enhanced": "Contrast enhanced (CLAHE)",
    "adaptive-threshold": "Adaptive threshold",
    "otsu-threshold": "Otsu threshold",
}
_IMAGE_FILENAME = re.compile(r"[0-9a-f]{32}\.(?:jpg|png|bmp|tiff|webp)\Z")


@router.post("/{filename}/preprocess")
def preprocess_uploaded_image(filename: str) -> dict[str, object]:
    """Generate and save all comparison variants for an uploaded image."""
    source_path = _source_path(filename)
    if not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )

    try:
        image = load_image(source_path)
    except InvalidImageError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded image could not be decoded.",
        ) from error

    variants = generate_preprocessing_variants(image)
    output_directory = _variant_directory(filename)
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        for variant_name, variant_image in variants.items():
            success, encoded = cv2.imencode(".png", variant_image)
            if not success:
                raise ApplicationError(
                    f"Could not encode the {variant_name} image variant."
                )
            (output_directory / f"{variant_name}.png").write_bytes(encoded.tobytes())
    except OSError as error:
        logger.exception("Could not save preprocessing variants for %s", filename)
        raise ApplicationError("Preprocessing variants could not be saved.") from error

    logger.info("Generated %d preprocessing variants for %s", len(variants), filename)
    return _variant_response(filename, image.shape[1], image.shape[0])


@router.get("/{filename}/variants")
def get_preprocessing_variants(filename: str) -> dict[str, object]:
    """Return URLs and dimensions for previously generated variants."""
    source_path = _source_path(filename)
    output_directory = _variant_directory(filename)
    if not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    if not all(
        (output_directory / f"{variant_name}.png").is_file()
        for variant_name in VARIANT_LABELS
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Preprocessing variants have not been generated.",
        )

    try:
        image = load_image(source_path)
    except InvalidImageError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded image could not be decoded.",
        ) from error
    return _variant_response(filename, image.shape[1], image.shape[0])


@router.get("/{filename}/original")
def get_original_image(filename: str) -> FileResponse:
    """Return the originally uploaded image for the comparison view."""
    source_path = _source_path(filename)
    if not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    return FileResponse(source_path)


@router.get("/{filename}/variants/{variant_name}")
def get_variant_image(filename: str, variant_name: str) -> FileResponse:
    """Return one generated preprocessing variant as a PNG."""
    if variant_name not in VARIANT_LABELS or variant_name == "original":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Preprocessing variant was not found.",
        )
    variant_path = _variant_directory(filename) / f"{variant_name}.png"
    if not variant_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Preprocessing variant was not found.",
        )
    return FileResponse(variant_path, media_type="image/png")


def _source_path(filename: str) -> Path:
    if not _IMAGE_FILENAME.fullmatch(filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    return settings.resolve_path(settings.raw_images_dir) / filename


def _variant_directory(filename: str) -> Path:
    _source_path(filename)
    return settings.resolve_path(settings.processed_images_dir) / Path(filename).stem


def _variant_response(filename: str, width: int, height: int) -> dict[str, object]:
    variants = [
        {
            "name": variant_name,
            "label": label,
            "url": (
                f"/images/{filename}/original"
                if variant_name == "original"
                else f"/images/{filename}/variants/{variant_name}"
            ),
            "width": width,
            "height": height,
        }
        for variant_name, label in VARIANT_LABELS.items()
    ]
    return {"filename": filename, "variants": variants}
