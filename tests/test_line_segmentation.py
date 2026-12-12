"""Tests for handwriting line segmentation across page layouts."""

from pathlib import Path

import cv2
import numpy as np

from childhandwritingai.services.imaging.line_segmentation import segment_lines
from childhandwritingai.services.imaging.preprocessing import load_image

FOX_AND_GRAPES = Path(__file__).parent / "fixtures" / "fox_and_grapes.png"


def _make_page(
    baselines: list[int],
    *,
    ruled: bool = False,
    rotation: float = 0,
    height: int = 700,
    width: int = 1000,
) -> np.ndarray:
    """Create predictable text-page layouts for geometric segmentation tests."""
    page = np.full((height, width, 3), 255, dtype=np.uint8)
    if ruled:
        for line_y in range(70, height - 20, 55):
            cv2.line(page, (30, line_y), (width - 30, line_y), (190, 190, 190), 1)

    for line_number, baseline in enumerate(baselines, start=1):
        cv2.putText(
            page,
            f"Line {line_number}: Fox and grapes, any way.",
            (70, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.15,
            (20, 30, 50),
            2,
            cv2.LINE_AA,
        )

    if rotation:
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), rotation, 1)
        page = cv2.warpAffine(
            page,
            transform,
            (width, height),
            borderValue=(255, 255, 255),
        )
    return page


def test_segments_text_independently_of_notebook_ruling() -> None:
    """Long horizontal notebook rules do not become handwriting lines."""
    page = _make_page([100, 220, 380, 550], ruled=True)

    result = segment_lines(page, image_id="ruled-page")

    assert len(result.lines) == 4
    assert all(line.image.shape[0] < 100 for line in result.lines)
    assert all(line.component_count > 0 for line in result.lines)


def test_segments_unruled_page() -> None:
    """Text lines are detected on a plain page without ruling."""
    result = segment_lines(_make_page([100, 250, 400]), image_id="plain-page")

    assert len(result.lines) == 3
    assert [line.line_number for line in result.lines] == [1, 2, 3]


def test_deskews_slightly_slanted_handwriting() -> None:
    """A rotated text page is deskewed before its line crops are made."""
    result = segment_lines(
        _make_page([100, 250, 400], rotation=4),
        image_id="slanted-page",
    )

    assert len(result.lines) == 3
    assert result.skew_angle == -4.0
    centers = [(line.bounds.top + line.bounds.bottom) / 2 for line in result.lines]
    assert centers == sorted(centers)


def test_handles_irregular_line_spacing() -> None:
    """Line grouping is based on text components rather than fixed row intervals."""
    result = segment_lines(
        _make_page([100, 160, 360, 500], ruled=True),
        image_id="irregular-spacing",
    )

    assert len(result.lines) == 4
    gaps = [
        result.lines[index + 1].bounds.top - result.lines[index].bounds.bottom
        for index in range(len(result.lines) - 1)
    ]
    assert max(gaps) - min(gaps) > 100


def test_preserves_multiple_paragraphs() -> None:
    """A larger paragraph gap does not merge or hide adjacent text lines."""
    result = segment_lines(
        _make_page([100, 155, 210, 390, 445]),
        image_id="paragraphs",
    )

    assert len(result.lines) == 5


def test_segments_supplied_fox_and_grapes_handwriting() -> None:
    """All six handwritten lines in the supplied sample produce non-empty crops."""
    image = load_image(FOX_AND_GRAPES)

    result = segment_lines(image, image_id="fox-and-grapes")

    assert result.image_id == "fox-and-grapes"
    assert len(result.lines) == 6
    assert all(line.image.size for line in result.lines)
    assert all(line.component_count > 0 for line in result.lines)
    final_line = result.lines[-1].bounds
    assert final_line.right > image.shape[1] * 0.85
    assert final_line.top < image.shape[0] * 0.82
    assert final_line.bottom > image.shape[0] * 0.9


def test_isolated_mark_is_reported_for_manual_review() -> None:
    """A detached mark is not silently discarded when no line can claim it."""
    page = _make_page([100, 250, 400])
    cv2.circle(page, (900, 650), 3, (0, 0, 0), -1)

    result = segment_lines(page, image_id="isolated-punctuation")

    assert result.unresolved_components
    assert any("retained for review" in warning for warning in result.warnings)
