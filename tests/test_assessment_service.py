"""Assessment page sequencing, calibrated cropping, and retry behavior tests."""

from io import BytesIO

import pymupdf as fitz
from PIL import Image, ImageDraw

from childhandwritingai.models.trocr_engine import OCRTranscription
from childhandwritingai.services.assessment import assessment_service
from childhandwritingai.services.assessment.assessment_service import (
    AssessmentPageRecognizer,
    parse_task_heading,
    process_assessment_pdf,
    retry_assessment_page,
)


def _image_bytes() -> bytes:
    image = Image.new("RGB", (240, 100), "white")
    ImageDraw.Draw(image).text((12, 24), "simulated answer", fill="black")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _assessment_pdf(path) -> None:
    document = fitz.open()
    for part in range(1, 7):
        page = document.new_page(width=420, height=300)
        page.insert_text((32, 44), f"Part {part} - Task {part}")
        page.insert_image(
            fitz.Rect(32, 80, 320, 220),
            stream=_image_bytes(),
        )
    for text in (
        "Parent / Guardian Information and Consent",
        "Researcher-Only Administration Guide",
        "Researcher-Only Data Record",
    ):
        page = document.new_page(width=420, height=300)
        page.insert_text((32, 44), text)
    document.save(path)
    document.close()


def _scanned_page_pdf(path, heading: str) -> None:
    """Create one image-only PDF page with a printed task heading."""
    image = Image.new("RGB", (900, 1200), "white")
    ImageDraw.Draw(image).text((80, 120), heading, fill="black")
    output = BytesIO()
    image.save(output, format="PNG")

    document = fitz.open()
    page = document.new_page(width=450, height=600)
    page.insert_image(page.rect, stream=output.getvalue())
    document.save(path)
    document.close()


def _catalogue() -> dict[str, object]:
    source_pages = [
        {
            "page_number": part,
            "extracted_text": f"Part {part} - Task {part}",
        }
        for part in range(1, 7)
    ]
    prompts = [
        {
            "prompt_id": f"prompt-{part}",
            "page_number": part,
            "task_type": "word",
            "expected_text": f"word{part}",
            "prompt_sequence": 1,
            "answer_region": {
                "coordinate_system": "normalized",
                "x": 0.1,
                "y": 0.3,
                "width": 0.6,
                "height": 0.4,
            },
        }
        for part in range(1, 7)
    ]
    return {
        "reference_id": "b" * 32,
        "version": 1,
        "source_pages": source_pages,
        "prompts": prompts,
    }


def test_processes_only_first_six_pages_and_persists_each_before_next(
    tmp_path, monkeypatch
) -> None:
    """Task pages are sequential and pages 7–9 never enter the render flow."""
    pdf_path = tmp_path / "synthetic-assessment.pdf"
    _assessment_pdf(pdf_path)
    recognized_pages: list[int] = []
    saved_reports: list[dict] = []

    class FakeRecognizer:
        def __init__(self, assessment_dir) -> None:
            pass

        def recognize_page(
            self, image, page_number, regions, *, answer_region_status
        ) -> dict:
            if page_number > 1:
                previous = saved_reports[-1]["page_progress"]["completed_pages"]
                assert page_number - 1 in previous
            assert regions[0]["prompt_id"] == f"prompt-{page_number}"
            recognized_pages.append(page_number)
            return {
                "raw_ocr_text": f"raw output for page {page_number}",
                "model_name": "test-recognizer",
                "processing_time_seconds": 0.01,
                "page_skew_degrees": 0.0,
                "segmentation_warnings": [],
                "answer_region_status": answer_region_status,
                "processing_status": "completed",
                "lines": [],
            }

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
        active_catalogue=_catalogue(),
        reference_store_active=True,
        progress_callback=lambda value: saved_reports.append(value.copy()),
    )

    assert recognized_pages == [1, 2, 3, 4, 5, 6]
    assert [task["page_number"] for task in report["tasks"]] == [1, 2, 3, 4, 5, 6]
    assert [task["part_number"] for task in report["tasks"]] == [1, 2, 3, 4, 5, 6]
    assert [page["page_number"] for page in report["excluded_pages"]] == [7, 8, 9]
    assert report["processing_status"] == "processed"
    assert report["page_progress"]["completed_pages"] == [1, 2, 3, 4, 5, 6]
    assert report["tasks"][0]["answer_region_status"] == "calibrated"
    page_dir = tmp_path / "assessment" / "pages"
    assert (page_dir / "page_006.png").is_file()
    assert not (page_dir / "page_007.png").exists()
    assert saved_reports[-1]["page_progress"]["completed_pages"] == [1, 2, 3, 4, 5, 6]


def test_failed_page_keeps_prior_results_and_can_be_retried(
    tmp_path, monkeypatch
) -> None:
    """A page-local OCR failure is persisted and retry does not rerun other pages."""
    pdf_path = tmp_path / "synthetic-assessment.pdf"
    _assessment_pdf(pdf_path)
    recognized_pages: list[int] = []
    failures_remaining = {2}
    saved_reports: list[dict] = []

    class FakeRecognizer:
        def __init__(self, assessment_dir) -> None:
            pass

        def recognize_page(
            self, image, page_number, regions, *, answer_region_status
        ) -> dict:
            recognized_pages.append(page_number)
            if page_number in failures_remaining:
                failures_remaining.remove(page_number)
                raise RuntimeError("temporary inference failure")
            return {
                "raw_ocr_text": f"raw output for page {page_number}",
                "model_name": "test-recognizer",
                "processing_time_seconds": 0.01,
                "page_skew_degrees": 0.0,
                "segmentation_warnings": [],
                "answer_region_status": answer_region_status,
                "processing_status": "completed",
                "lines": [],
            }

    monkeypatch.setattr(
        "childhandwritingai.services.assessment.assessment_service.AssessmentPageRecognizer",
        FakeRecognizer,
    )
    report = process_assessment_pdf(
        pdf_path=pdf_path,
        assessment_dir=tmp_path / "assessment",
        assessment_id="c" * 32,
        participant_id="KDY-DEMO-RETRY",
        record_type="demo",
        active_catalogue=_catalogue(),
        reference_store_active=True,
        progress_callback=lambda value: saved_reports.append(value.copy()),
    )
    assert report["processing_status"] == "partial"
    assert report["page_progress"]["failed_pages"] == [2]
    assert saved_reports[-1]["tasks"][0]["raw_ocr_text"] == "raw output for page 1"
    assert saved_reports[-1]["page_progress"]["completed_pages"] == [1, 3, 4, 5, 6]
    assert report["tasks"][0]["raw_ocr_text"] == "raw output for page 1"
    assert report["tasks"][1]["processing_status"] == "failed"

    updated = retry_assessment_page(
        report=report,
        pdf_path=pdf_path,
        assessment_dir=tmp_path / "assessment",
        active_catalogue=_catalogue(),
        page_number=2,
    )

    assert recognized_pages == [1, 2, 3, 4, 5, 6, 2]
    assert updated["processing_status"] == "processed"
    assert updated["page_progress"]["failed_pages"] == []
    assert updated["tasks"][0]["raw_ocr_text"] == "raw output for page 1"
    assert updated["tasks"][1]["raw_ocr_text"] == "raw output for page 2"


def test_recognizer_crops_only_a_calibrated_answer_region(tmp_path) -> None:
    """OCR input dimensions match the explicitly normalized answer box."""
    received_sizes: list[tuple[int, int]] = []

    class FakeRecognitionService:
        def recognize_image(self, image: Image.Image) -> OCRTranscription:
            received_sizes.append(image.size)
            return OCRTranscription("verbatim", "test-model", 0.01)

    recognizer = AssessmentPageRecognizer(
        tmp_path,
        service=FakeRecognitionService(),
    )
    page = Image.new("RGB", (400, 200), "white")
    result = recognizer.recognize_page(
        page,
        1,
        [
            {
                "prompt_id": "answer-1",
                "x": 0.25,
                "y": 0.25,
                "width": 0.5,
                "height": 0.5,
            }
        ],
        answer_region_status="calibrated",
    )

    assert received_sizes == [(200, 100)]
    assert result["raw_ocr_text"] == "verbatim"
    assert result["processing_status"] == "completed"
    page.close()


def test_scanned_kadysnet_heading_is_ocr_classified_without_reference(
    tmp_path, monkeypatch
) -> None:
    """Supported printed headings identify scanned pages without PDF text."""
    pdf_path = tmp_path / "scanned-task.pdf"
    _scanned_page_pdf(pdf_path, "Part 1 - Word Copying")

    monkeypatch.setattr(
        assessment_service.recognition_service,
        "recognize_image",
        lambda image: OCRTranscription(
            "Part 1 - Word Copying",
            "test-ocr",
            0.01,
        ),
    )

    report = process_assessment_pdf(
        pdf_path=pdf_path,
        assessment_dir=tmp_path / "assessment",
        assessment_id="d" * 32,
        participant_id="KDY-SCAN-TEST",
        record_type="real",
        active_catalogue=None,
        reference_store_active=False,
    )

    assert len(report["tasks"]) == 1
    task = report["tasks"][0]
    assert task["part_number"] == 1
    assert task["task_type"] == "word_copying"
    assert task["text_source"] == "ocr"
    assert task["reference_match_status"] == "no_active_reference"
    assert task["answer_region_status"] in {
        "template_automatic",
        "template_manual_review",
    }
    assert task["roi_extraction"] is not None
    assert report["excluded_pages"] == []


def test_scanned_unknown_pdf_is_not_matched_from_page_number(
    tmp_path, monkeypatch
) -> None:
    """An unrelated scan stays excluded even when a reference catalogue exists."""
    pdf_path = tmp_path / "scanned-unknown.pdf"
    _scanned_page_pdf(pdf_path, "A personal note")

    monkeypatch.setattr(
        assessment_service.recognition_service,
        "recognize_image",
        lambda image: OCRTranscription(
            "A personal note",
            "test-ocr",
            0.01,
        ),
    )

    report = process_assessment_pdf(
        pdf_path=pdf_path,
        assessment_dir=tmp_path / "assessment",
        assessment_id="e" * 32,
        participant_id="KDY-UNKNOWN-TEST",
        record_type="real",
        active_catalogue=_catalogue(),
        reference_store_active=True,
    )

    assert report["tasks"] == []
    assert report["excluded_pages"] == [
        {"page_number": 1, "reason": "no_supported_task_heading"}
    ]


def test_heading_parser_handles_ocr_confusing_part_six_for_letter_g() -> None:
    """Correct the observed OCR confusion only for the known Part 6 title."""
    assert parse_task_heading("Part G.Independent Writing") == (
        6,
        "Independent Writing",
    )
    assert parse_task_heading("Part G.Word Copying") is None
