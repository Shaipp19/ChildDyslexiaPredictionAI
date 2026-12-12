"""Tests for separate persistence of raw and manually verified text."""

from childhandwritingai.core.config import settings
from childhandwritingai.services.ocr.recognition_service import (
    RecognizedLine,
    RecognizedPage,
)
from childhandwritingai.services.ocr.transcription_store import OCRTranscriptionStore


def _page_result(raw_transcription: str) -> RecognizedPage:
    line = RecognizedLine(
        line_number=1,
        raw_transcription=raw_transcription,
        model_name="test-model",
        processing_time_seconds=0.25,
    )
    return RecognizedPage(
        raw_transcription=raw_transcription,
        model_name="test-model",
        processing_time_seconds=0.3,
        lines=(line,),
    )


def test_raw_and_verified_transcriptions_are_persisted_separately(
    tmp_path, monkeypatch
) -> None:
    """Saving edits never mutates raw model output, even after re-recognition."""
    monkeypatch.setattr(settings, "annotations_dir", tmp_path)
    store = OCRTranscriptionStore()
    filename = "d" * 32 + ".png"

    initial = store.save_recognition(filename, _page_result("raw text"))
    assert initial["raw_transcription"] == "raw text"
    assert initial["edited_transcription"] == "raw text"
    assert initial["is_verified"] is False

    verified = store.save_edited_transcription(filename, "manually checked text")
    assert verified["raw_transcription"] == "raw text"
    assert verified["edited_transcription"] == "manually checked text"
    assert verified["is_verified"] is True

    updated = store.save_recognition(filename, _page_result("new raw output"))
    assert updated["raw_transcription"] == "new raw output"
    assert updated["edited_transcription"] == "manually checked text"
    assert updated["is_verified"] is True
    assert store.list_history()[0]["filename"] == filename
