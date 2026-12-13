"""Assessment PDF API tests; digital-text tests do not claim OCR performance."""

import pymupdf as fitz
from fastapi.testclient import TestClient

from childhandwritingai.api import app as app_module
from childhandwritingai.core.config import settings
from childhandwritingai.main import app

client = TestClient(app)


def _digital_pdf(page_texts: list[str]) -> bytes:
    """Create a digital PDF fixture for page text and task-heading tests."""
    document = fitz.open()
    for text in page_texts:
        page = document.new_page(width=595, height=842)
        page.insert_text((48, 72), text)
    content = document.tobytes()
    document.close()
    return content


def _configure_storage(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "assessments_dir", tmp_path / "assessments")


def _task_pages() -> list[str]:
    return [
        "Part 1 - Word Copying\nbed fed bat tab",
        "Part 2 - Word Dictation\n1. 2. 3.",
        "Part 3 - Sentence Copying\nSentence 1: Copy the sentence.",
        "Part 4 - Sentence Dictation\nSentence 1",
        "Part 5 - Paragraph Copying\nParagraph 1: Copy the paragraph.",
        "Part 6 - Independent Writing\nWrite your own ideas.",
        "Parent / Guardian Information and Consent",
        "Researcher-Only Administration Guide",
        "Researcher-Only Data Record",
    ]


def _active_reference() -> dict[str, object]:
    """Provide an explicitly active reference fixture extracted from a booklet."""
    pages = _task_pages()
    pages[0] = (
        "Part 1 - Word Copying\n"
        "Copy this word Your writing Copy this word Your writing\n"
        "bed fed bat tab\nKADYSNET"
    )
    pages[2] = (
        "Part 3 - Sentence Copying\n"
        "Sentence 1: Copy the sentence.\nKADYSNET"
    )
    return {
        "reference_id": "a" * 32,
        "version": 1,
        "source_pages": [
            {"page_number": index + 1, "extracted_text": text}
            for index, text in enumerate(pages[:6])
        ],
    }


def test_assessment_upload_identifies_six_tasks_and_excludes_admin_pages(
    tmp_path, monkeypatch
) -> None:
    """A demo PDF is isolated and only its six task pages enter the report."""
    _configure_storage(tmp_path, monkeypatch)
    monkeypatch.setattr(
        app_module.assessments.reference_store,
        "get_active",
        lambda: None,
    )
    response = client.post(
        "/assessments/upload",
        data={"participant_id": "KDY-DEMO-001", "record_type": "demo"},
        files={
            "file": (
                "synthetic.pdf",
                _digital_pdf(_task_pages()),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201, response.text
    report = response.json()
    assert report["record_type"] == "demo"
    assert report["participant_id"] == "KDY-DEMO-001"
    assert report["page_count"] == 9
    assert [task["part_number"] for task in report["tasks"]] == [1, 2, 3, 4, 5, 6]
    assert [page["page_number"] for page in report["excluded_pages"]] == [7, 8, 9]
    assert report["assessment_completeness"]["task_pages_detected"] == 6
    assert report["assessment_completeness"]["response_status"] == "not_assessed"
    assert report["reference"]["status"] == "not_active"
    assert report["risk_estimate"]["score_percent"] is None
    assert report["risk_estimate"]["category"] is None
    assert all(
        task["text_source"] == "embedded"
        and task["raw_ocr_text"] is None
        and task["answer_region_status"] == "not_calibrated"
        and task["processing_status"] == "skipped_uncalibrated"
        for task in report["tasks"]
    )

    assessment_dir = (
        settings.resolve_path(settings.assessments_dir)
        / "demo"
        / report["assessment_id"]
    )
    assert (assessment_dir / "original.pdf").is_file()
    assert (assessment_dir / "report.json").is_file()
    assert not (
        settings.resolve_path(settings.assessments_dir)
        / "real"
        / report["assessment_id"]
    ).exists()


def test_active_reference_matches_tasks_and_extracts_copy_prompts(
    tmp_path, monkeypatch
) -> None:
    """Only a verified active reference supplies page-matched prompt text."""
    _configure_storage(tmp_path, monkeypatch)
    monkeypatch.setattr(
        app_module.assessments.reference_store,
        "get_active",
        _active_reference,
    )
    response = client.post(
        "/assessments/upload",
        data={"participant_id": "KDY-DEMO-004", "record_type": "demo"},
        files={
            "file": (
                "synthetic.pdf",
                _digital_pdf(_task_pages()),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201, response.text
    tasks = response.json()["tasks"]
    assert tasks[0]["reference_match_status"] == "matched"
    assert tasks[0]["reference_prompts"] == ["bed", "fed", "bat", "tab"]
    assert tasks[1]["reference_prompts"] == []
    assert tasks[2]["reference_prompts"] == ["Copy the sentence."]


def test_assessment_upload_reports_missing_task_page_without_guessing(
    tmp_path, monkeypatch
) -> None:
    """Missing task pages remain visible as missing rather than inferred."""
    _configure_storage(tmp_path, monkeypatch)
    monkeypatch.setattr(
        app_module.assessments.reference_store,
        "get_active",
        lambda: None,
    )
    pages = _task_pages()
    del pages[2]
    response = client.post(
        "/assessments/upload",
        data={"participant_id": "KDY-DEMO-002", "record_type": "demo"},
        files={
            "file": (
                "missing-task.pdf",
                _digital_pdf(pages),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201, response.text
    completeness = response.json()["assessment_completeness"]
    assert completeness["missing_task_parts"] == [3]
    assert completeness["response_status"] == "not_assessed"


def test_assessment_upload_rejects_non_pdf_and_non_pseudonymous_ids(
    tmp_path, monkeypatch
) -> None:
    """Invalid inputs are rejected before creating assessment records."""
    _configure_storage(tmp_path, monkeypatch)
    not_pdf = client.post(
        "/assessments/upload",
        data={"participant_id": "KDY-001", "record_type": "real"},
        files={"file": ("sample.pdf", b"not a pdf", "application/pdf")},
    )
    invalid_id = client.post(
        "/assessments/upload",
        data={"participant_id": "child name", "record_type": "real"},
        files={
            "file": (
                "sample.pdf",
                _digital_pdf(["Part 1 - Word Copying"]),
                "application/pdf",
            )
        },
    )

    assert not_pdf.status_code == 400
    assert invalid_id.status_code == 422


def test_assessment_report_and_page_images_are_retrievable(
    tmp_path, monkeypatch
) -> None:
    """Saved reports and task-page images remain available by assessment ID."""
    _configure_storage(tmp_path, monkeypatch)
    monkeypatch.setattr(
        app_module.assessments.reference_store,
        "get_active",
        lambda: None,
    )
    uploaded = client.post(
        "/assessments/upload",
        data={"participant_id": "KDY-DEMO-003", "record_type": "demo"},
        files={
            "file": (
                "one-task.pdf",
                _digital_pdf(["Part 1 - Word Copying\nbed fed"]),
                "application/pdf",
            )
        },
    )
    assessment_id = uploaded.json()["assessment_id"]

    report = client.get(f"/assessments/{assessment_id}/report.json")
    page_image = client.get(f"/assessments/{assessment_id}/pages/1/image")
    excluded_image = client.get(f"/assessments/{assessment_id}/pages/7/image")

    assert report.status_code == 200
    assert report.json()["assessment_id"] == assessment_id
    assert page_image.status_code == 200
    assert page_image.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert excluded_image.status_code == 404


def test_failed_task_page_can_be_retried_without_replacing_other_page_results(
    tmp_path, monkeypatch
) -> None:
    """The retry API persists one page update and rejects non-failed pages."""
    _configure_storage(tmp_path, monkeypatch)
    monkeypatch.setattr(
        app_module.assessments.reference_store,
        "get_active",
        lambda: None,
    )
    uploaded = client.post(
        "/assessments/upload",
        data={"participant_id": "KDY-DEMO-RETRY", "record_type": "demo"},
        files={
            "file": (
                "retry.pdf",
                _digital_pdf(_task_pages()),
                "application/pdf",
            )
        },
    )
    assert uploaded.status_code == 201
    report = uploaded.json()
    report["tasks"][1]["processing_status"] = "failed"
    report["tasks"][1]["processing_error"] = "Temporary inference error."
    report["processing_status"] = "partial"
    report["page_progress"]["failed_pages"] = [2]
    assessment_store = app_module.assessments.assessment_store
    assessment_store.save_report(report)

    def retry_one_page(**kwargs):
        stored = kwargs["report"]
        requested_page = kwargs["page_number"]
        task = next(
            item
            for item in stored["tasks"]
            if item["page_number"] == requested_page
        )
        if task["processing_status"] != "failed":
            raise ValueError("Only a previously failed task page can be retried.")
        task["processing_status"] = "completed"
        task["processing_error"] = None
        task["raw_ocr_text"] = "Retried text"
        stored["processing_status"] = "processed"
        stored["page_progress"]["failed_pages"] = []
        return stored

    monkeypatch.setattr(
        app_module.assessments,
        "retry_assessment_page",
        retry_one_page,
    )
    retry = client.post(
        f"/assessments/{report['assessment_id']}/pages/2/retry"
    )
    non_failed = client.post(
        f"/assessments/{report['assessment_id']}/pages/1/retry"
    )
    excluded = client.post(
        f"/assessments/{report['assessment_id']}/pages/7/retry"
    )
    saved = client.get(f"/assessments/{report['assessment_id']}").json()

    assert retry.status_code == 200
    assert retry.json()["tasks"][1]["raw_ocr_text"] == "Retried text"
    assert retry.json()["tasks"][0]["raw_ocr_text"] == report["tasks"][0]["raw_ocr_text"]
    assert non_failed.status_code == 409
    assert excluded.status_code == 404
    assert saved["tasks"][1]["raw_ocr_text"] == "Retried text"
