"""OpenCV image preprocessing operations for handwriting images."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from childhandwritingai.core.exceptions import InvalidImageError

ImageArray = NDArray[np.uint8]


def load_image(path: str | Path) -> ImageArray:
    """Load an image as an 8-bit BGR array, including paths with Unicode chars."""
    image_path = Path(path)
    try:
        image_bytes = np.fromfile(image_path, dtype=np.uint8)
    except OSError as error:
        raise InvalidImageError(f"Unable to read image from {image_path}") from error

    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError(f"Unable to decode image from {image_path}")
    return image


def to_grayscale(image: ImageArray) -> ImageArray:
    """Convert a grayscale, BGR, or BGRA image to grayscale."""
    _validate_image(image)
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("Image must have 1, 3, or 4 channels.")


def gaussian_denoise(
    image: ImageArray, kernel_size: int = 3, sigma: float = 0.6
) -> ImageArray:
    """Apply a conservative Gaussian filter that retains fine handwriting strokes."""
    _validate_kernel_size(kernel_size)
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma)


def median_denoise(image: ImageArray, kernel_size: int = 3) -> ImageArray:
    """Apply a median filter; larger kernels can erase fine pen strokes."""
    _validate_kernel_size(kernel_size)
    return cv2.medianBlur(image, kernel_size)


def enhance_contrast(
    image: ImageArray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> ImageArray:
    """Enhance local grayscale contrast using CLAHE."""
    grayscale = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(grayscale)


def adaptive_threshold(
    image: ImageArray, block_size: int = 31, constant: float = 10
) -> ImageArray:
    """Create a binary image using local Gaussian adaptive thresholding."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer of at least 3.")
    grayscale = to_grayscale(image)
    return cv2.adaptiveThreshold(
        grayscale,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        constant,
    )


def otsu_threshold(image: ImageArray) -> ImageArray:
    """Create a binary image using Otsu's global threshold selection."""
    grayscale = to_grayscale(image)
    _, thresholded = cv2.threshold(
        grayscale, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    return thresholded


def deskew_image(image: ImageArray) -> ImageArray:
    """Rotate a page to correct its dominant text-line angle."""
    _validate_image(image)
    grayscale = to_grayscale(image)
    _, foreground = cv2.threshold(
        grayscale, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    coordinates = cv2.findNonZero(foreground)
    if coordinates is None or len(coordinates) < 10:
        return image.copy()

    angle = cv2.minAreaRect(coordinates)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) < 0.1:
        return image.copy()

    height, width = grayscale.shape
    center = (width / 2, height / 2)
    transform = cv2.getRotationMatrix2D(center, angle, 1.0)
    border = 255 if image.ndim == 2 else tuple([255] * image.shape[2])
    return cv2.warpAffine(
        image,
        transform,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def reduce_background_shadows(image: ImageArray) -> ImageArray:
    """Normalize slow background illumination while retaining dark pen strokes."""
    grayscale = to_grayscale(image)
    sigma = max(15.0, min(grayscale.shape) / 20)
    background = cv2.GaussianBlur(grayscale, (0, 0), sigmaX=sigma).astype(
        np.float32
    )
    target_brightness = float(np.median(background))
    corrected = grayscale.astype(np.float32) * target_brightness / np.maximum(
        background, 1
    )
    return np.clip(corrected, 0, 255).astype(np.uint8)


def resize_preserving_aspect_ratio(
    image: ImageArray,
    max_width: int,
    max_height: int,
    allow_upscale: bool = False,
) -> ImageArray:
    """Fit an image within the requested dimensions without distorting it."""
    _validate_image(image)
    if max_width < 1 or max_height < 1:
        raise ValueError("Maximum width and height must be positive.")

    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    if not allow_upscale:
        scale = min(scale, 1.0)
    if scale == 1.0:
        return image.copy()

    dimensions = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, dimensions, interpolation=interpolation)


def remove_ruled_lines(image: ImageArray) -> ImageArray:
    """Optionally remove long horizontal rules; overlapping strokes may be affected."""
    grayscale = to_grayscale(image)
    width = grayscale.shape[1]
    kernel_width = min(width, max(3, width // 30))
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_width, 1)
    )
    ink = cv2.threshold(
        grayscale, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )[1]
    line_mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horizontal_kernel)
    if not np.any(line_mask):
        return grayscale.copy()
    return cv2.inpaint(grayscale, line_mask, 2, cv2.INPAINT_TELEA)


def generate_preprocessing_variants(image: ImageArray) -> dict[str, ImageArray]:
    """Generate independent comparison variants without resizing or OCR."""
    _validate_image(image)
    grayscale = to_grayscale(image)
    return {
        "original": image.copy(),
        "grayscale": grayscale,
        "denoised": gaussian_denoise(grayscale),
        "contrast-enhanced": enhance_contrast(grayscale),
        "adaptive-threshold": adaptive_threshold(grayscale),
        "otsu-threshold": otsu_threshold(grayscale),
    }


def _validate_image(image: ImageArray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image must be a non-empty NumPy array.")
    if image.dtype != np.uint8:
        raise ValueError("Image must use 8-bit unsigned integer values.")
    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or have color channels.")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Color images must have 3 or 4 channels.")


def _validate_kernel_size(kernel_size: int) -> None:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")

