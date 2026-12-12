"""API tests for saved line crops and manual boundary correction."""

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from childhandwritingai.core.config import settings
from childhandwritingai.main import app

FOX_AND_GRAPES = Path(__file__).parent / "fixtures" / "fox_and_grapes.png"
client = TestClient(app)


def test_segment_endpoint_saves_page_overlay_and_line_crops(
    tmp_path, monkeypatch
) -> None:
    """The supplied handwriting page is segmented and all line crops are retrievable."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    filename = "c" * 32 + ".png"
    shutil.copyfile(FOX_AND_GRAPES, raw_dir / filename)
    line_crops_dir = tmp_path / "line-crops"
    processed_dir = tmp_path / "processed"
    monkeypatch.setattr(settings, "raw_images_dir", raw_dir)
    monkeypatch.setattr(settings, "line_crops_dir", line_crops_dir)
    monkeypatch.setattr(settings, "processed_images_dir", processed_dir)

    response = client.post(f"/images/{filename}/segment")

    assert response.status_code == 200
    result = response.json()
    assert result["image_id"] == Path(filename).stem
    assert result["line_count"] == 6
    assert len(result["lines"]) == 6

    saved = client.get(f"/images/{filename}/lines")
    assert saved.status_code == 200
    assert saved.json() == result
    assert client.get(result["original_url"]).status_code == 200
    assert client.get(result["page_url"]).status_code == 200
    assert client.get(result["overlay_url"]).status_code == 200
    for line in result["lines"]:
        crop = client.get(line["crop_url"])
        assert crop.status_code == 200
        assert crop.content.startswith(b"\x89PNG\r\n\x1a\n")
        crop_path = (
            line_crops_dir
            / Path(filename).stem
            / f"line_{line['line_number']:03}.png"
        )
        assert crop_path.is_file()


def test_manual_line_boundary_correction_updates_saved_crop(
    tmp_path, monkeypatch
) -> None:
    """Users can adjust a detected rectangle and retrieve the corrected crop."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    filename = "d" * 32 + ".png"
    shutil.copyfile(FOX_AND_GRAPES, raw_dir / filename)
    monkeypatch.setattr(settings, "raw_images_dir", raw_dir)
    monkeypatch.setattr(settings, "line_crops_dir", tmp_path / "line-crops")
    monkeypatch.setattr(settings, "processed_images_dir", tmp_path / "processed")
    detected = client.post(f"/images/{filename}/segment").json()
    first_bounds = detected["lines"][0]["bounds"]
    corrected_top = first_bounds["top"] + 2

    response = client.put(
        f"/images/{filename}/lines",
        json={
            "lines": [
                {
                    **line["bounds"],
                    **(
                        {"top": corrected_top}
                        if line["line_number"] == 1
                        else {}
                    ),
                }
                for line in detected["lines"]
            ]
        },
    )

    assert response.status_code == 200
    corrected = response.json()["lines"][0]
    assert corrected["manually_corrected"] is True
    assert corrected["bounds"]["top"] == corrected_top
    assert client.get(corrected["crop_url"]).status_code == 200


def test_manual_boundary_outside_page_is_rejected(tmp_path, monkeypatch) -> None:
    """Manual correction cannot request a crop outside the deskewed page."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    filename = "e" * 32 + ".png"
    shutil.copyfile(FOX_AND_GRAPES, raw_dir / filename)
    monkeypatch.setattr(settings, "raw_images_dir", raw_dir)
    monkeypatch.setattr(settings, "line_crops_dir", tmp_path / "line-crops")
    monkeypatch.setattr(settings, "processed_images_dir", tmp_path / "processed")
    client.post(f"/images/{filename}/segment")

    response = client.put(
        f"/images/{filename}/lines",
        json={"lines": [{"left": 0, "top": 0, "right": 99999, "bottom": 20}]},
    )

    assert response.status_code == 422
    assert "within the page" in response.json()["detail"]
