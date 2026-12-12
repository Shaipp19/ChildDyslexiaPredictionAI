"""Image upload endpoint."""

import logging
from io import BytesIO
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/images", tags=["images"])
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_FORMATS = {
    "BMP": ".bmp",
    "JPEG": ".jpg",
    "PNG": ".png",
    "TIFF": ".tiff",
    "WEBP": ".webp",
}


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_image(file: UploadFile = File(...)) -> dict[str, str]:
    """Validate an uploaded image and store it in the configured raw-image folder."""
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Image exceeds the 10 MB upload limit.",
        )

    filename = store_image_content(content)
    return {"filename": filename, "message": "Image uploaded successfully."}


def store_image_content(content: bytes) -> str:
    """Validate image bytes and store them for the existing image workflow."""
    try:
        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is not a valid image.",
        ) from error

    if image_format not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Supported image formats are PNG, JPEG, BMP, TIFF, and WEBP.",
        )

    filename = f"{uuid4().hex}{SUPPORTED_FORMATS[image_format]}"
    destination = settings.resolve_path(settings.raw_images_dir) / filename
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    except OSError as error:
        logger.exception("Could not save uploaded image")
        raise ApplicationError("The uploaded image could not be saved.") from error

    logger.info("Saved uploaded image as %s", destination)
    return filename
