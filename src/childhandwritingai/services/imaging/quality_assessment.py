"""Heuristic quality measurements for uploaded handwriting images."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageQualityReport:
    """Image dimensions and measurable indicators that can affect OCR quality."""

    width: int
    height: int
    is_suitable: bool
    issues: tuple[str, ...]
    mean_brightness: float
    contrast_stddev: float
    sharpness_variance: float


def assess_image_quality(image: Image.Image) -> ImageQualityReport:
    """Report low resolution, low contrast, dark, or potentially blurry inputs.

    The checks are advisory image heuristics, not an OCR accuracy prediction.
    """
    rgb_image = image.convert("RGB")
    gray = cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    mean_brightness = float(np.mean(gray))
    contrast_stddev = float(np.std(gray))
    sharpness_variance = (
        float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if min(gray.shape) >= 3
        else 0.0
    )
    issues: list[str] = []

    if width < 400 or height < 250:
        issues.append("The image resolution is low; use a larger image if possible.")
    if mean_brightness < 45:
        issues.append("The image is very dark; improve the lighting and try again.")
    if contrast_stddev < 15:
        issues.append("The image has low contrast; handwriting may be hard to distinguish.")
    if sharpness_variance < 20:
        issues.append("The image may be blurry; retake it with the page in focus.")

    return ImageQualityReport(
        width=width,
        height=height,
        is_suitable=not issues,
        issues=tuple(issues),
        mean_brightness=round(mean_brightness, 2),
        contrast_stddev=round(contrast_stddev, 2),
        sharpness_variance=round(sharpness_variance, 2),
    )
