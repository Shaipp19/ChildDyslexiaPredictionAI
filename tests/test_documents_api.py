"""API coverage for unified text, image, and PDF inputs."""

from io import BytesIO
import json
from pathlib import Path

import pymupdf as fitz
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from childhandwritingai.api import app as app_module
from childhandwritingai.core.config import settings
from childhandwritingai.main import app
from childhandwritingai.services.ocr.recognition_service import (
    RecognizedLine,
    RecognizedPage,
)

client = TestClient(app)


def _make_pdf(*pages: tuple[str, bool]) -> bytes:
    """Create digital or image-only PDF pages."""
    document = fitz.open()
    for text, scanned in pages:
        page = document.new_page(width=400, height=300)
        if scanned:
            image = Image.new("RGB", (800, 600), "white")
            ImageDraw.Draw(image).text((50, 70), "Scanned writing", fill="black")
            encoded = BytesIO()
            image.save(encoded, format="PNG")
            page.insert_image(page.rect, stream=encoded.getvalue())
        else:
            page.insert_text((50, 70), text)
    result = document.tobytes()
    document.close()
    return result


def _use_temp_storage(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "documents_dir", tmp_path / "documents")
    monkeypatch.setattr(settings, "raw_images_dir", tmp_path / "raw")
    monkeypatch.setattr(settings, "processed_images_dir", tmp_path / "processed")
    monkeypatch.setattr(settings, "line_crops_dir", tmp_path / "crops")
    monkeypatch.setattr(settings, "annotations_dir", tmp_path / "annotations")
    monkeypatch.setattr(settings, "reference_catalogues_dir", tmp_path / "catalogues")


def test_plain_text_creates_a_processed_document(tmp_path, monkeypatch) -> None:
    """Free text is preserved exactly and returned in the common page shape."""
    _use_temp_storage(tmp_path, monkeypatch)
    text = "The child wrote graps.\nA second line."

    response = client.post("/documents/text", json={"text": text})

    assert response.status_code == 201
    document = response.json()
    assert document["document_id"]
    assert document["input_type"] == "free_text"
    assert document["processing_status"] == "processed"
    assert document["page_count"] == 1
    assert document["pages"][0]["extracted_text"] == text
    assert client.get(f"/documents/{document['document_id']}").json() == document


def test_image_upload_preserves_original_and_links_existing_image_workflow(
    tmp_path, monkeypatch
) -> None:
    """The unified endpoint stores the document and keeps the image API usable."""
    _use_temp_storage(tmp_path, monkeypatch)
    encoded = BytesIO()
    Image.new("RGB", (80, 60), "white").save(encoded, format="PNG")

    response = client.post(
        "/documents/upload",
        files={"file": ("handwriting.png", encoded.getvalue(), "image/png")},
    )

    assert response.status_code == 201
    document = response.json()
    assert document["input_type"] == "handwritten_image"
    assert document["page_count"] == 1
    assert document["pages"][0]["extracted_text"] is None
    original_path = (
        settings.resolve_path(settings.documents_dir)
        / document["document_id"]
        / "original.png"
    )
    assert original_path.read_bytes() == encoded.getvalue()
    original_response = client.get(document["original_file_url"])
    assert original_response.status_code == 200
    assert original_response.content == encoded.getvalue()
    health = client.get("/health")
    assert health.status_code == 200
    assert document["image_filename"]


def test_image_document_recognition_reuses_existing_ocr_route(
    tmp_path, monkeypatch
) -> None:
    """Document metadata stores raw results from the existing OCR service route."""
    _use_temp_storage(tmp_path, monkeypatch)
    encoded = BytesIO()
    Image.new("RGB", (80, 60), "white").save(encoded, format="PNG")
    upload = client.post(
        "/documents/upload",
        files={"file": ("handwriting.png", encoded.getvalue(), "image/png")},
    )
    document = upload.json()
    filename = document["image_filename"]
    line_directory = settings.resolve_path(settings.line_crops_dir) / Path(
        filename
    ).stem
    line_directory.mkdir(parents=True)
    (line_directory / "line_001.png").write_bytes(encoded.getvalue())
    (line_directory / "segmentation.json").write_text(
        json.dumps({"lines": [{"line_number": 1}]}),
        encoding="utf-8",
    )

    def recognize_files(
        line_files: list[tuple[int, Path]],
        max_new_tokens: int | None = None,
    ) -> RecognizedPage:
        assert len(line_files) == 1
        assert max_new_tokens is None
        return RecognizedPage(
            raw_transcription="child wrote graps",
            model_name="existing-test-model",
            processing_time_seconds=0.1,
            lines=(
                RecognizedLine(
                    line_number=1,
                    raw_transcription="child wrote graps",
                    model_name="existing-test-model",
                    processing_time_seconds=0.1,
                ),
            ),
        )

    monkeypatch.setattr(
        app_module.ocr.recognition_service,
        "recognize_files",
        recognize_files,
    )
    response = client.post(f"/documents/{document['document_id']}/recognize")

    assert response.status_code == 200
    result = response.json()
    assert result["pages"][0]["extracted_text"] == "child wrote graps"
    assert result["pages"][0]["text_source"] == "trocr"
    assert result["raw_ocr"]["model_name"] == "existing-test-model"
    assert result["verified_transcription"] is None


def test_digitally_generated_and_multi_page_pdf_upload(tmp_path, monkeypatch) -> None:
    """Text PDFs are extracted in order without requiring model inference."""
    _use_temp_storage(tmp_path, monkeypatch)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "multi.pdf",
                _make_pdf(("First page.", False), ("Second page.", False)),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    document = response.json()
    assert document["input_type"] == "general_pdf"
    assert document["page_count"] == 2
    assert [page["page_number"] for page in document["pages"]] == [1, 2]
    assert [page["extracted_text"] for page in document["pages"]] == [
        "First page.",
        "Second page.",
    ]
    for page in document["pages"]:
        image_response = client.get(page["image_url"])
        assert image_response.status_code == 200
        assert image_response.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_scanned_and_mixed_pdfs_use_page_specific_fallback(
    tmp_path, monkeypatch
) -> None:
    """OCR runs only for scanned pages in a mixed-content PDF."""
    _use_temp_storage(tmp_path, monkeypatch)
    calls: list[int] = []

    def recognize(image: Image.Image) -> str:
        calls.append(image.width)
        return "Scanned page text"

    monkeypatch.setattr(app_module.documents, "recognize_general_pdf_page", recognize)
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "mixed.pdf",
                _make_pdf(("Digital text.", False), ("", True)),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    document = response.json()
    assert document["input_type"] == "mixed_content_pdf"
    assert [page["extracted_text"] for page in document["pages"]] == [
        "Digital text.",
        "Scanned page text",
    ]
    assert [page["text_source"] for page in document["pages"]] == [
        "embedded",
        "ocr",
    ]
    assert len(calls) == 1


def test_invalid_pdf_and_unknown_pdf_are_not_forced_to_assessment(
    tmp_path, monkeypatch
) -> None:
    """Invalid files are rejected and unmatched pages stay general documents."""
    _use_temp_storage(tmp_path, monkeypatch)
    invalid = client.post(
        "/documents/upload",
        files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
    )
    assert invalid.status_code == 400

    unknown = client.post(
        "/documents/upload",
        files={
            "file": (
                "unknown.pdf",
                _make_pdf(("A general note with no booklet prompt.", False)),
                "application/pdf",
            )
        },
    )
    assert unknown.status_code == 201
    result = unknown.json()
    assert result["input_type"] == "general_pdf"
    assert result["reference_match_status"] == "no_active_reference"
    assert result["pages"][0]["prompt_id"] is None
    assert result["pages"][0]["reference_text"] is None


def test_document_upload_enforces_configured_file_size(tmp_path, monkeypatch) -> None:
    """The unified document endpoint applies its configured byte limit."""
    _use_temp_storage(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "max_document_upload_bytes", 8)

    response = client.post(
        "/documents/upload",
        files={"file": ("large.pdf", b"%PDF-1.7 too large", "application/pdf")},
    )

    assert response.status_code == 413
