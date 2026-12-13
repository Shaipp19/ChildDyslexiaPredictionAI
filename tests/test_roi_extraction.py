"""Unit tests for handwriting-first KADYSNET ROI extraction."""

from io import BytesIO

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw

from childhandwritingai.services.assessment.page_classifier import (
    PageClassifier,
)
from childhandwritingai.services.assessment.roi_extraction import (
    ROIExtractionService,
)


def _assessment_page(image: Image.Image, heading: str) -> Image.Image:
    """Create a small image-only page with printed heading and handwriting."""
    canvas = Image.new("RGB", (400, 566), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 35), heading, fill="black")
    draw.rectangle((40, 120, 360, 470), outline="black", width=2)
    draw.text((55, 160), "bed", fill="black")
    draw.text((250, 160), "bed handwritten", fill="black")
    draw.text((55, 220), "bat", fill="black")
    draw.text((250, 220), "bat handwritten", fill="black")
    return canvas


def test_page_classifier_uses_embedded_text_before_page_number() -> None:
    classifier = PageClassifier()

    classified = classifier.classify(
        page_number=1,
        embedded_text="Part 3 – Sentence Copying",
    )

    assert classified.part_number == 3
    assert classified.task_type == "sentence_copying"
    assert classified.confidence == 1.0


def test_page_classifier_does_not_infer_unknown_scanned_page() -> None:
    classifier = PageClassifier()

    classified = classifier.classify(
        page_number=1,
        embedded_text="",
        ocr_heading="A personal note",
    )

    assert classified.part_number is None
    assert classified.is_unknown is True


def test_fixed_roi_templates_cover_expected_responses() -> None:
    service = ROIExtractionService()
    expected_counts = {1: 14, 2: 8, 3: 5, 4: 2, 5: 2, 6: 1}

    for part, expected in expected_counts.items():
        rois = service.templates_for_part(part)
        assert len(rois) == expected
        assert all(roi.normalized_box.valid for roi in rois)


def test_page_one_templates_target_only_two_handwriting_columns() -> None:
    """Part 1 keeps the printed reference columns outside every crop."""
    rois = ROIExtractionService().templates_for_part(1)

    left = [roi.normalized_box for roi in rois[:7]]
    right = [roi.normalized_box for roi in rois[7:]]

    assert all(box.x < 0.30 and box.x + box.width < 0.55 for box in left)
    assert all(box.x > 0.65 and box.x + box.width < 0.95 for box in right)


def test_roi_extraction_crops_only_template_answers_and_saves_debug(
    tmp_path,
) -> None:
    page = _assessment_page(Image.new("RGB", (400, 566), "white"), "Part 1 – Word Copying")
    service = ROIExtractionService()

    result = service.extract(
        image=page,
        page_number=1,
        part_number=1,
        output_dir=tmp_path,
        section_title="Word Copying",
    )

    assert len(result.rois) == 14
    assert all(roi.question_id for roi in result.rois)
    assert all(roi.crop_path.is_file() for roi in result.rois)
    assert result.debug_image_path.is_file()
    assert result.debug_json_path.is_file()
    assert result.orientation in ("portrait", "landscape")
    assert result.normalized_width > 0

    page.close()


def test_supplied_scanned_pdf_pages_render_and_extract_roi_counts(tmp_path) -> None:
    """Smoke test against the supplied six-page image-only PDF, when available."""
    pdf_path = (
        __import__("pathlib").Path(
            r"C:\Users\HP\Pictures\Defence preperation\Scanned\Scanned file 1.pdf"
        )
    )
    if not pdf_path.is_file():
        return

    document = fitz.open(pdf_path)
    service = ROIExtractionService()
    counts: dict[int, int] = {}
    try:
        for part in range(1, 7):
            page = document.load_page(part - 1)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(120 / 72, 120 / 72), alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            result = service.extract(
                image=image,
                page_number=part,
                part_number=part,
                output_dir=tmp_path,
                section_title=f"KADYSNET Part {part}",
            )
            counts[part] = len(result.rois)
            image.close()
            pixmap = None
    finally:
        document.close()

    assert counts == {1: 14, 2: 8, 3: 5, 4: 2, 5: 2, 6: 1}
