"""Tests for the API health endpoint."""

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from childhandwritingai.core.config import settings
from childhandwritingai.main import app

client = TestClient(app)


def test_health_endpoint_reports_api_status() -> None:
    """The health endpoint responds successfully without requiring a model."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_web_ui_is_served() -> None:
    """The OCR workbench is available from the API."""
    response = client.get("/ui/")

    assert response.status_code == 200
    assert "ChildHandwritingAI" in response.text
    assert "Upload and analyze" in response.text
    assert "Extract text" in response.text


def test_ocr_history_page_is_served() -> None:
    """The saved OCR history page is available from the API."""
    response = client.get("/ui/history.html")

    assert response.status_code == 200
    assert "OCR history" in response.text


def test_evaluation_page_is_served() -> None:
    """The annotation evaluation interface is available from the API."""
    response = client.get("/ui/evaluation.html")

    assert response.status_code == 200
    assert "Ground truth and OCR evaluation" in response.text


def test_image_upload_saves_valid_image(tmp_path, monkeypatch) -> None:
    """A valid image is saved under a generated name in the configured raw folder."""
    image_buffer = BytesIO()
    Image.new("RGB", (8, 8), color="white").save(image_buffer, format="PNG")
    monkeypatch.setattr(settings, "raw_images_dir", tmp_path / "raw")

    response = client.post(
        "/images/upload",
        files={"file": ("../../unsafe.png", image_buffer.getvalue(), "image/png")},
    )

    assert response.status_code == 201
    saved_file = tmp_path / "raw" / response.json()["filename"]
    assert saved_file.is_file()
    assert saved_file.name != "../../unsafe.png"


def test_image_upload_rejects_non_image(tmp_path, monkeypatch) -> None:
    """Invalid image contents are rejected and do not create a stored file."""
    monkeypatch.setattr(settings, "raw_images_dir", tmp_path / "raw")

    response = client.post(
        "/images/upload",
        files={"file": ("notes.png", b"not an image", "image/png")},
    )

    assert response.status_code == 400
    assert not (tmp_path / "raw").exists()

