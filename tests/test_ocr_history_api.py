"""API tests for OCR result persistence, history, and downloads."""

from fastapi.testclient import TestClient

from childhandwritingai.core.config import settings
from childhandwritingai.main import app
from childhandwritingai.services.ocr.recognition_service import (
    RecognizedLine,
    RecognizedPage,
)
from childhandwritingai.services.ocr.transcription_store import transcription_store

client = TestClient(app)


def test_edit_download_and_history_keep_raw_text_separate(
    tmp_path, monkeypatch
) -> None:
    """The editor and exports retain both original and manually edited text."""
    monkeypatch.setattr(settings, "annotations_dir", tmp_path / "annotations")
    filename = "f" * 32 + ".png"
    line = RecognizedLine(
        line_number=1,
        raw_transcription="raw model text",
        model_name="microsoft/trocr-base-handwritten",
        processing_time_seconds=1.2,
    )
    transcription_store.save_recognition(
        filename,
        RecognizedPage(
            raw_transcription="raw model text",
            model_name="microsoft/trocr-base-handwritten",
            processing_time_seconds=1.4,
            lines=(line,),
        ),
    )

    edited = client.put(
        f"/images/{filename}/transcription",
        json={"edited_transcription": "manually verified text"},
    )
    assert edited.status_code == 200
    assert edited.json()["raw_transcription"] == "raw model text"
    assert edited.json()["edited_transcription"] == "manually verified text"

    saved = client.get(f"/images/{filename}/transcription")
    assert saved.status_code == 200
    assert saved.json()["is_verified"] is True

    text_download = client.get(f"/images/{filename}/transcription.txt")
    assert text_download.status_code == 200
    assert text_download.text == "manually verified text"
    assert "attachment" in text_download.headers["content-disposition"]

    json_download = client.get(f"/images/{filename}/result.json")
    assert json_download.status_code == 200
    assert json_download.json()["raw_transcription"] == "raw model text"
    assert json_download.json()["edited_transcription"] == "manually verified text"
    assert "attachment" in json_download.headers["content-disposition"]

    history = client.get("/ocr/history")
    assert history.status_code == 200
    assert history.json()["results"][0]["filename"] == filename
