"""Tests for quality reporting on handwriting images."""

from pathlib import Path

from PIL import Image

from childhandwritingai.services.imaging.ingestion import load_image
from childhandwritingai.services.imaging.quality_assessment import (
    assess_image_quality,
)

FOX_AND_GRAPES = Path(__file__).parent / "fixtures" / "fox_and_grapes.png"


def test_quality_report_measures_the_real_handwriting_fixture() -> None:
    """The report includes source dimensions and finite image measurements."""
    image = load_image(FOX_AND_GRAPES)

    report = assess_image_quality(image)

    assert (report.width, report.height) == image.size
    assert report.mean_brightness >= 0
    assert report.contrast_stddev >= 0
    assert report.sharpness_variance >= 0


def test_quality_report_flags_small_low_contrast_image() -> None:
    """Clearly unusable dimensions and contrast are surfaced to the user."""
    image = Image.new("RGB", (80, 80), color=(220, 220, 220))

    report = assess_image_quality(image)

    assert report.is_suitable is False
    assert any("resolution is low" in issue for issue in report.issues)
    assert any("low contrast" in issue for issue in report.issues)
