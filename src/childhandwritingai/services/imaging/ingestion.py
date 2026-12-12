"""Image file ingestion utilities."""

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from childhandwritingai.core.exceptions import InvalidImageError


def load_image(path: str | Path) -> Image.Image:
    """Load an image from disk and return an independent in-memory copy."""
    image_path = Path(path)
    try:
        with Image.open(image_path) as image:
            image.load()
            return image.copy()
    except (OSError, UnidentifiedImageError) as error:
        raise InvalidImageError(f"Unable to read a valid image from {image_path}") from error

