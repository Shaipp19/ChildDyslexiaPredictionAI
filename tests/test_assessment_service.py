"""Assessment PDF task-page selection tests."""

from io import BytesIO

import pymupdf as fitz
from PIL import Image, ImageDraw

from childhandwritingai.services.assessment.assessment_service import (
    process_assessment_pdf,
)


def _image_bytes() -> bytes:
    image = Image.new("RGB", (240, 100), "white")
    ImageDraw.Draw(image).text((12, 24), "simulated answer", fill="black")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _assessment_pdf(path) -> None:
    document = fitz.open()
    cover = document.new_page(width=420, height=300)
    cover.insert_image(cover.rect, stream=_image_bytes())
    for part in range(1, 7):
        page = document.new_page(width=420, height=300)
        page.insert_text((32, 44), f"Part {part} - Task {part}")
        page.insert_image(
            fitz.Rect(32, 80, 320, 220),
            stream=_image_bytes(),
        )
    document.save(path)
    document.close()


def test_process_assessment_ocr_uses_detected_task_pages_not_pdf_indexes(
    tmp_path, monkeypatch
) -> None:
    """A cover page does not shift task OCR away from the sixth task."""
    pdf_path = tmp_path / "synthetic-assessment.pdf"
    _assessment_pdf(pdf_path)
    recognized_pages: list[int] = []

    class FakeRecognizer:
        def __init__(self, assessment_dir) -> None:
            self.results = {}

        def __call__(self, image: Image.Image, page_number: int) -> str:
            recognized_pages.append(page_number)
            self.results[page_number] = {
                "raw_ocr_text": f"raw output for page {page_number}",
                "model_name": "test-recognizer",
                "processing_time_seconds": 0.01,
                "page_skew_degrees": 0.0,
                "segmentation_warnings": [],
                "lines": [],
            }
            return self.results[page_number]["raw_ocr_text"]

    monkeypatch.setattr(
        "childhandwritingai.services.assessment.assessment_service.AssessmentPageRecognizer",
        FakeRecognizer,
    )
    report = process_assessment_pdf(
        pdf_path=pdf_path,
        assessment_dir=tmp_path / "assessment",
        assessment_id="a" * 32,
        participant_id="KDY-DEMO-TEST",
        record_type="demo",
        active_catalogue=None,
        reference_store_active=False,
    )

    assert recognized_pages == [2, 3, 4, 5, 6, 7]
    assert [task["page_number"] for task in report["tasks"]] == [2, 3, 4, 5, 6, 7]
    assert [task["part_number"] for task in report["tasks"]] == [1, 2, 3, 4, 5, 6]
    assert all(task["raw_ocr_text"] for task in report["tasks"])
