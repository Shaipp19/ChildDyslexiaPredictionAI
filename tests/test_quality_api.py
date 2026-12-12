"""API tests for image quality reports."""

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from childhandwritingai.core.config import settings
from childhandwritingai.main import app

client = TestClient(app)
FOX_AND_GRAPES = Path(__file__).parent / "fixtures" / "fox_and_grapes.png"


def test_quality_endpoint_reports_uploaded_image_dimensions(
    tmp_path, monkeypatch
) -> None:
    """Quality reporting uses the existing uploaded image, not a duplicate."""
    filename = "e" * 32 + ".png"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    shutil.copyfile(FOX_AND_GRAPES, raw_dir / filename)
    monkeypatch.setattr(settings, "raw_images_dir", raw_dir)

    response = client.get(f"/images/{filename}/quality")

    assert response.status_code == 200
    report = response.json()
    assert report["filename"] == filename
    assert report["width"] > 0
    assert report["height"] > 0
    assert set(report["metrics"]) == {
        "mean_brightness",
        "contrast_stddev",
        "sharpness_variance",
    }
