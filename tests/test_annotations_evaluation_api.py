"""API tests for ground-truth annotations and generated OCR evaluation reports."""

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from childhandwritingai.core.config import settings
from childhandwritingai.main import app
from childhandwritingai.services.ocr.annotation_store import annotation_store
from childhandwritingai.services.ocr.recognition_service import (
    RecognizedLine,
    RecognizedPage,
)
from childhandwritingai.services.ocr.transcription_store import transcription_store

client = TestClient(app)
FOX_AND_GRAPES = Path(__file__).parent / "fixtures" / "fox_and_grapes.png"


def _recognized_page(
    page_text: str,
    line_text: str,
    model_name: str = "test-ocr-model",
) -> RecognizedPage:
    return RecognizedPage(
        raw_transcription=page_text,
        model_name=model_name,
        processing_time_seconds=0.5,
        lines=(
            RecognizedLine(
                line_number=1,
                raw_transcription=line_text,
                model_name=model_name,
                processing_time_seconds=0.25,
            ),
        ),
    )


def test_annotation_api_stores_page_and_line_ground_truth(tmp_path, monkeypatch) -> None:
    """Annotations retain exact text and a separate raw OCR snapshot."""
    filename = "a" * 32 + ".png"
    raw_dir = tmp_path / "raw"
    line_dir = tmp_path / "lines" / Path(filename).stem
    annotations_dir = tmp_path / "annotations"
    raw_dir.mkdir()
    line_dir.mkdir(parents=True)
    shutil.copyfile(FOX_AND_GRAPES, raw_dir / filename)
    shutil.copyfile(FOX_AND_GRAPES, line_dir / "line_001.png")
    monkeypatch.setattr(settings, "raw_images_dir", raw_dir)
    monkeypatch.setattr(settings, "line_crops_dir", tmp_path / "lines")
    monkeypatch.setattr(settings, "annotations_dir", annotations_dir)
    transcription_store.save_recognition(
        filename,
        _recognized_page("raw page text", "raw line text"),
    )

    page_response = client.post(
        "/annotations",
        json={
            "filename": filename,
            "writer_id": "child-001",
            "scope": "page",
            "transcription": "The fox wrote gr⟦?⟧pes.",
        },
    )
    line_response = client.post(
        "/annotations",
        json={
            "filename": filename,
            "writer_id": "child-001",
            "scope": "line",
            "line_number": 1,
            "transcription": "raw line as written",
        },
    )

    assert page_response.status_code == 200
    assert page_response.json()["annotation"]["raw_ocr_transcription"] == "raw page text"
    assert page_response.json()["annotation"]["transcription"] == "The fox wrote gr⟦?⟧pes."
    assert line_response.status_code == 200
    assert line_response.json()["annotation"]["line_id"] == (
        f"{Path(filename).stem}:line:001"
    )
    assert line_response.json()["annotation"]["raw_ocr_transcription"] == "raw line text"
    assert line_response.json()["annotation"]["raw_ocr_model_name"] == "test-ocr-model"

    saved = client.get(f"/annotations/images/{Path(filename).stem}")
    assert saved.status_code == 200
    assert len(saved.json()["annotations"]) == 2


def test_writer_splits_and_evaluation_report_are_downloadable(
    tmp_path, monkeypatch
) -> None:
    """Evaluation uses raw outputs and produces JSON, metrics CSV, and confusions."""
    annotations_dir = tmp_path / "annotations"
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(settings, "annotations_dir", annotations_dir)
    monkeypatch.setattr(settings, "experiment_reports_dir", reports_dir)

    references_and_predictions = [
        ("cat sat", "cat sat"),
        ("cat sat", "cat set"),
        ("hello", "hello!"),
    ]
    for index, (reference, prediction) in enumerate(references_and_predictions):
        image_id = f"{index + 1:032x}"
        filename = f"{image_id}.png"
        writer_id = f"writer-{index}"
        transcription_store.save_recognition(
            filename,
            _recognized_page(prediction, prediction),
        )
        original_model_name = "test-ocr-model"
        annotation_store.save(
            filename=filename,
            writer_id=writer_id,
            scope="page",
            line_number=None,
            transcription=reference,
            raw_ocr_transcription=prediction,
            raw_ocr_model_name=original_model_name,
        )
        if index == 0:
            transcription_store.save_recognition(
                filename,
                _recognized_page(
                    "later OCR run",
                    "later OCR run",
                    model_name="later-ocr-model",
                ),
            )

    split_response = client.post(
        "/evaluation/splits",
        json={
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
            "seed": 42,
        },
    )
    assert split_response.status_code == 200
    manifest = split_response.json()
    assert manifest["writer_independent"] is True
    split_writers = [
        set(manifest["splits"][name]["writer_ids"])
        for name in ("train", "validation", "test")
    ]
    assert all(split_writers)
    assert all(
        not (split_writers[first] & split_writers[second])
        for first in range(3)
        for second in range(first + 1, 3)
    )

    training = client.get("/annotations/training-manifest")
    assert training.status_code == 200
    assert {
        record["writer_id"] for record in training.json()["annotations"]
    } == set(manifest["splits"]["train"]["writer_ids"])

    report_response = client.post("/evaluation/report", json={"split": "all"})
    assert report_response.status_code == 200
    report = report_response.json()
    assert report["annotation_count"] == 3
    assert report["metrics"]["character_error_rate"] > 0
    assert report["metrics"]["word_error_rate"] > 0
    assert {
        sample["raw_ocr_transcription"] for sample in report["samples"]
    } == {prediction for _, prediction in references_and_predictions}
    assert report["model_names"] == ["test-ocr-model"]
    assert report["character_confusions"]
    assert (reports_dir / f"ocr_evaluation_{report['report_id']}.json").is_file()
    assert (reports_dir / f"ocr_evaluation_{report['report_id']}.csv").is_file()
    assert (
        reports_dir
        / f"ocr_evaluation_{report['report_id']}_confusions.csv"
    ).is_file()
    assert client.get(report["json_report_url"]).status_code == 200
    assert client.get(report["csv_report_url"]).status_code == 200
    assert client.get(report["confusion_report_url"]).status_code == 200
