"""Handwriting line segmentation and manual boundary correction endpoints."""

import json
import logging
import re
from pathlib import Path

import cv2
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError, InvalidImageError
from childhandwritingai.services.imaging.line_segmentation import (
    LineBounds,
    LineSegmentationResult,
    apply_manual_boundaries,
    create_segmentation_overlay,
    segment_lines,
)
from childhandwritingai.services.imaging.preprocessing import ImageArray, load_image

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/images", tags=["line segmentation"])
_IMAGE_FILENAME = re.compile(r"[0-9a-f]{32}\.(?:jpg|png|bmp|tiff|webp)\Z")


class ManualLineBoundary(BaseModel):
    """A user-edited line rectangle in deskewed page coordinates."""

    left: int = Field(ge=0)
    top: int = Field(ge=0)
    right: int = Field(ge=1)
    bottom: int = Field(ge=1)


class ManualBoundaryUpdate(BaseModel):
    """User-provided line rectangles replacing automatic detections."""

    lines: list[ManualLineBoundary] = Field(min_length=1, max_length=100)


@router.post("/{filename}/segment")
def segment_uploaded_page(filename: str) -> dict[str, object]:
    """Detect text lines and save the page overlay and individual line crops."""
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

    result = segment_lines(image, image_id=Path(filename).stem)
    _save_result(filename, result)
    return _result_response(filename, result)


@router.get("/{filename}/lines")
def get_segmented_lines(filename: str) -> dict[str, object]:
    """Return saved line boundaries, crops, overlay URL, and warnings."""
    metadata_path = _metadata_path(filename)
    if not metadata_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Line segmentation has not been run for this image.",
        )
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.exception("Could not read line segmentation metadata for %s", filename)
        raise ApplicationError("Line segmentation data could not be read.") from error


@router.put("/{filename}/lines")
def correct_line_boundaries(
    filename: str, correction: ManualBoundaryUpdate
) -> dict[str, object]:
    """Replace detected line rectangles with manually corrected boundaries."""
    page_path = _page_path(filename)
    if not page_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run line segmentation before correcting boundaries.",
        )
    metadata_path = _metadata_path(filename)
    if not metadata_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run line segmentation before correcting boundaries.",
        )
    try:
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        unresolved = tuple(
            LineBounds(**bounds)
            for bounds in previous_metadata.get("unresolved_components", [])
        )
        page = load_image(page_path)
        bounds = [
            LineBounds(
                left=line.left,
                top=line.top,
                right=line.right,
                bottom=line.bottom,
            )
            for line in correction.lines
        ]
        result = apply_manual_boundaries(
            page,
            image_id=Path(filename).stem,
            boundaries=bounds,
            unresolved_components=unresolved,
        )
    except InvalidImageError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The deskewed page could not be decoded.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    except (OSError, json.JSONDecodeError, TypeError) as error:
        logger.exception("Could not load line segmentation data for %s", filename)
        raise ApplicationError("Line segmentation data could not be read.") from error

    _save_result(filename, result)
    return _result_response(filename, result)


@router.get("/{filename}/segmentation/page")
def get_deskewed_page(filename: str) -> FileResponse:
    """Return the deskewed page used for boundary visualization and corrections."""
    path = _page_path(filename)
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Line segmentation has not been run for this image.",
        )
    return FileResponse(path, media_type="image/png")


@router.get("/{filename}/segmentation/overlay")
def get_segmentation_overlay(filename: str) -> FileResponse:
    """Return the deskewed page with line rectangles and unresolved marks."""
    path = _overlay_path(filename)
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Line segmentation has not been run for this image.",
        )
    return FileResponse(path, media_type="image/png")


@router.get("/{filename}/lines/{line_number}")
def get_line_crop(filename: str, line_number: int) -> FileResponse:
    """Return one saved line crop."""
    path = _line_directory(filename) / f"line_{line_number:03}.png"
    if line_number < 1 or not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Line crop was not found.",
        )
    return FileResponse(path, media_type="image/png")


def _source_path(filename: str) -> Path:
    if not _IMAGE_FILENAME.fullmatch(filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded image was not found.",
        )
    return settings.resolve_path(settings.raw_images_dir) / filename


def _line_directory(filename: str) -> Path:
    _source_path(filename)
    return settings.resolve_path(settings.line_crops_dir) / Path(filename).stem


def _metadata_path(filename: str) -> Path:
    return _line_directory(filename) / "segmentation.json"


def _page_path(filename: str) -> Path:
    _source_path(filename)
    return (
        settings.resolve_path(settings.processed_images_dir)
        / Path(filename).stem
        / "segmentation"
        / "deskewed-page.png"
    )


def _overlay_path(filename: str) -> Path:
    return _page_path(filename).with_name("segmentation-overlay.png")


def _save_result(filename: str, result: LineSegmentationResult) -> None:
    line_directory = _line_directory(filename)
    page_path = _page_path(filename)
    overlay_path = _overlay_path(filename)
    try:
        line_directory.mkdir(parents=True, exist_ok=True)
        page_path.parent.mkdir(parents=True, exist_ok=True)
        _write_png(page_path, result.deskewed_page)
        _write_png(
            overlay_path,
            create_segmentation_overlay(
                result.deskewed_page,
                result.lines,
                result.unresolved_components,
            ),
        )
        for line in result.lines:
            _write_png(
                line_directory / f"line_{line.line_number:03}.png",
                line.image,
            )
        current_crops = {
            f"line_{line.line_number:03}.png" for line in result.lines
        }
        for existing_crop in line_directory.iterdir():
            if (
                existing_crop.is_file()
                and existing_crop.name.startswith("line_")
                and existing_crop.suffix == ".png"
                and existing_crop.name not in current_crops
            ):
                existing_crop.unlink()

        metadata = _result_response(filename, result)
        temporary_path = _metadata_path(filename).with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(_metadata_path(filename))
    except OSError as error:
        logger.exception("Could not save line segmentation for %s", filename)
        raise ApplicationError("Line segmentation results could not be saved.") from error


def _write_png(path: Path, image: ImageArray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ApplicationError(f"Could not encode generated image {path.name}.")
    path.write_bytes(encoded.tobytes())


def _result_response(
    filename: str, result: LineSegmentationResult
) -> dict[str, object]:
    return {
        "image_id": result.image_id,
        "filename": filename,
        "page_width": result.deskewed_page.shape[1],
        "page_height": result.deskewed_page.shape[0],
        "skew_angle": round(result.skew_angle, 2),
        "original_url": f"/images/{filename}/original",
        "page_url": f"/images/{filename}/segmentation/page",
        "overlay_url": f"/images/{filename}/segmentation/overlay",
        "line_count": len(result.lines),
        "lines": [
            {
                "line_number": line.line_number,
                "bounds": {
                    "left": line.bounds.left,
                    "top": line.bounds.top,
                    "right": line.bounds.right,
                    "bottom": line.bounds.bottom,
                },
                "component_count": line.component_count,
                "manually_corrected": line.manually_corrected,
                "crop_url": f"/images/{filename}/lines/{line.line_number}",
            }
            for line in result.lines
        ],
        "unresolved_components": [
            {
                "left": bounds.left,
                "top": bounds.top,
                "right": bounds.right,
                "bottom": bounds.bottom,
            }
            for bounds in result.unresolved_components
        ],
        "warnings": list(result.warnings),
    }
