"""API tests that do not download or load pretrained model weights."""

from fastapi.testclient import TestClient

from childhandwritingai.core.config import settings
from childhandwritingai.main import app

client = TestClient(app)


def test_recognize_line_requires_an_existing_segmented_crop(tmp_path, monkeypatch) -> None:
    """Recognition reports a missing crop without loading the model."""
    monkeypatch.setattr(settings, "line_crops_dir", tmp_path / "line-crops")

    response = client.post(f"/images/{'a' * 32}.png/lines/1/recognize")

    assert response.status_code == 404
    assert response.json()["detail"].startswith("Line crop was not found")


def test_recognize_page_requires_segmentation_metadata(tmp_path, monkeypatch) -> None:
    """Page recognition requires line segmentation before model initialization."""
    monkeypatch.setattr(settings, "line_crops_dir", tmp_path / "line-crops")

    response = client.post(f"/images/{'b' * 32}.png/recognize")

    assert response.status_code == 404
    assert "segmentation has not been run" in response.json()["detail"]


def test_recognize_line_rejects_invalid_token_limit() -> None:
    """The optional generation limit is validated before inference."""
    response = client.post(
        f"/images/{'c' * 32}.png/lines/1/recognize?max_new_tokens=0"
    )

    assert response.status_code == 422
