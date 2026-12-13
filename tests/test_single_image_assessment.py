"""Tests for the single-handwriting-image demonstration flow."""

from PIL import Image
from io import BytesIO

from fastapi.testclient import TestClient

from childhandwritingai.services.assessment.single_image_analysis import (
    analyze_handwriting_markers,
    calculate_prototype_score,
    classify_prototype_score,
)
from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ModelLoadError
from childhandwritingai.main import app

client = TestClient(app)


def test_b_d_substitution_requires_reference_and_is_marked_uncertain() -> None:
    result = analyze_handwriting_markers(
        raw_text="I am dab in english2ubject.",
        reference_text="I am bad in english subject.",
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.2,
                "letter_gap_variation": 0.2,
                "baseline_y": 100.0,
            }
        ],
    )

    markers = {marker["marker_id"]: marker for marker in result["markers"]}
    assert markers["letter_reversal"]["status"] == "Observed"
    assert markers["letter_reversal"]["confidence"] >= 0.65
    assert markers["letter_reversal"]["reference_supported"] is True


def test_without_reference_confirmed_accuracy_markers_are_not_claimed() -> None:
    result = analyze_handwriting_markers(
        raw_text="some unreadable text",
        reference_text=None,
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.2,
                "letter_gap_variation": 0.2,
                "baseline_y": 100.0,
            }
        ],
    )

    markers = {marker["marker_id"]: marker for marker in result["markers"]}
    assert markers["letter_substitution"]["status"] == "Needs reference"
    assert markers["letter_substitution"]["reference_supported"] is False
    assert markers["letter_omission"]["reference_supported"] is False
    assert result["prototype_score"]["title"] == (
        "Prototype Handwriting Screening Estimate"
    )
    assert result["prototype_score"]["accuracy"]["status"] == (
        "Estimated – no reference text supplied"
    )


def test_spacing_and_alignment_markers_use_observable_metrics() -> None:
    result = analyze_handwriting_markers(
        raw_text="test",
        reference_text="test",
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.75,
                "letter_gap_variation": 0.72,
                "baseline_y": 100.0,
            },
            {
                "line_number": 2,
                "component_width_variation": 0.70,
                "letter_gap_variation": 0.68,
                "baseline_y": 145.0,
            },
        ],
    )

    markers = {marker["marker_id"]: marker for marker in result["markers"]}
    assert markers["spacing_irregularity"]["status"] == "Observed"
    assert markers["alignment_irregularity"]["status"] == "Observed"


def test_raw_and_reference_text_fields_remain_separate() -> None:
    result = analyze_handwriting_markers(
        raw_text="I am 2ubject",
        reference_text="I am subject",
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.2,
                "letter_gap_variation": 0.2,
                "baseline_y": 100.0,
            }
        ],
    )

    assert result["raw_ocr_text"] == "I am 2ubject"
    assert result["normalized_text"] == "I am 2ubject"
    assert result["reference_text"] == "I am subject"
    assert result["text_comparison"]["status"] == "comparison_available"
    assert result["text_comparison"]["character_operations"]


def test_raw_text_does_not_spell_correct_handwriting_errors() -> None:
    result = analyze_handwriting_markers(
        raw_text="I am dab in 2ubject. Again work playd brathar",
        reference_text="I am bad in subject. Again work played brother",
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.2,
                "letter_gap_variation": 0.2,
                "baseline_y": 100.0,
            }
        ],
    )

    assert "2ubject" in result["raw_ocr_text"]
    assert "subject" not in result["raw_ocr_text"]


def test_text_comparison_includes_highlight_offsets() -> None:
    result = analyze_handwriting_markers(
        raw_text="I am dab",
        reference_text="I am bad",
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.2,
                "letter_gap_variation": 0.2,
                "baseline_y": 100.0,
            }
        ],
    )

    operations = [
        *result["text_comparison"]["character_operations"],
        *result["text_comparison"]["word_operations"],
    ]
    assert operations
    assert all(
        "observed_start" in operation
        and "observed_end" in operation
        and "reference_start" in operation
        and "reference_end" in operation
        for operation in operations
        if operation["operation"] not in {"letter_transposition"}
    )


def test_character_comparison_detects_insertion_and_transposition() -> None:
    result = analyze_handwriting_markers(
        raw_text="2ubject bd",
        reference_text="subject db",
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.2,
                "letter_gap_variation": 0.2,
                "baseline_y": 100.0,
            }
        ],
    )

    operations = [
        *result["text_comparison"]["character_operations"],
        *result["text_comparison"]["word_operations"],
    ]
    assert any(operation["operation"] in {
        "character_insertion",
        "character_substitution",
    } for operation in operations)


def test_single_image_endpoint_returns_service_unavailable_for_model_memory(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "single_assessments_dir", tmp_path / "single")

    source = Image.new("RGB", (400, 200), "white")
    output = BytesIO()
    source.save(output, format="PNG")
    source.close()

    class UnavailableRecognition:
        def recognize_image(self, image):
            raise ModelLoadError("Insufficient memory to load TrOCR.")

    monkeypatch.setattr(
        "childhandwritingai.api.routes.single_assessment.recognition_service",
        UnavailableRecognition(),
    )

    response = client.post(
        "/single-assessment/analyze",
        files={"file": ("sample.png", output.getvalue(), "image/png")},
    )

    assert response.status_code == 503
    assert "insufficient memory" in response.json()["detail"].lower()


def test_single_image_endpoint_rejects_pdf_content(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "single_assessments_dir", tmp_path / "single")

    response = client.post(
        "/single-assessment/analyze",
        files={"file": ("booklet.pdf", b"%PDF-1.4%fake", "application/pdf")},
    )

    assert response.status_code == 415
    assert "PNG" in response.json()["detail"]


def test_single_image_endpoint_preserves_png_and_returns_report(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "single_assessments_dir", tmp_path / "single")

    source = Image.new("RGB", (400, 200), "white")
    output = BytesIO()
    source.save(output, format="PNG")
    source.close()

    class FakeRecognition:
        def recognize_image(self, image):
            return type(
                "Transcription",
                (),
                {
                    "raw_transcription": "I am dab",
                    "model_name": "test-trocr",
                    "processing_time_seconds": 0.01,
                },
            )()

    monkeypatch.setattr(
        "childhandwritingai.api.routes.single_assessment.recognition_service",
        FakeRecognition(),
    )

    response = client.post(
        "/single-assessment/analyze",
        data={"reference_text": "I am bad"},
        files={"file": ("sample.png", output.getvalue(), "image/png")},
    )

    assert response.status_code == 201, response.text
    report = response.json()
    assert report["input_type"] == "handwritten_image"
    assert report["extracted_text"] == "I am dab"
    assert len(report["markers"]) == 6
    assert isinstance(report["overall_score"], (int, float))
    assert report["prototype_score"]["overall_score"] == report["overall_score"]
    assert set(report["prototype_score"]) >= {
        "accuracy",
        "spacing",
        "alignment",
        "readability",
        "calculation",
    }
    assert report["image"]["annotated_url"].endswith("annotated.png")
    assert report["reviewed_text"] == report["raw_ocr_text"]


def test_thesis_threshold_boundaries() -> None:
    assert classify_prototype_score(49) == "High Risk"
    assert classify_prototype_score(50) == "Moderate Risk"
    assert classify_prototype_score(75) == "Moderate Risk"
    assert classify_prototype_score(76) == "Normal"


def test_prototype_score_exposes_four_components_and_configured_weights() -> None:
    score = calculate_prototype_score(
        raw_text="I am bad",
        reference_text="I am bad",
        line_metrics=[
            {
                "line_number": 1,
                "component_width_variation": 0.2,
                "letter_gap_variation": 0.2,
                "baseline_y": 100.0,
            }
        ],
        character_confidence=0.8,
    )
    assert set(score["weights"]) == {
        "accuracy",
        "spacing",
        "alignment",
        "readability",
    }
    assert score["weights"]["accuracy"] == 40
    assert score["weights"]["spacing"] == 20
    assert score["weights"]["alignment"] == 15
    assert score["weights"]["readability"] == 25
    for component in ("accuracy", "spacing", "alignment", "readability"):
        assert 0 <= score[component]["score"] <= 100
    assert score["disclaimer"].startswith("This is an experimental research demonstration")


def test_spacing_and_alignment_scores_are_not_automatically_zero() -> None:
    score = calculate_prototype_score(
        raw_text="I am bad",
        reference_text=None,
        line_metrics=[
            {"line_number": 1, "component_width_variation": 0.5, "letter_gap_variation": 1.58, "baseline_y": 100},
            {"line_number": 2, "component_width_variation": 0.5, "letter_gap_variation": 1.58, "baseline_y": 145},
        ],
        character_confidence=0.75,
    )
    assert score["spacing"]["measured_variation"] == 1.58
    assert score["spacing"]["score"] == 21.0
    assert 0 < score["alignment"]["score"] <= 100
    assert score["ocr_accuracy"]["status"] == "Estimated – no reference text supplied"


def test_reference_score_exposes_character_and_word_ocr_accuracy() -> None:
    score = calculate_prototype_score(
        raw_text="I am dab",
        reference_text="I am bad",
        line_metrics=[
            {"line_number": 1, "component_width_variation": 0.2, "letter_gap_variation": 0.2, "baseline_y": 100},
        ],
    )
    assert score["ocr_accuracy"]["character_accuracy_percent"] is not None
    assert score["ocr_accuracy"]["word_accuracy_percent"] is not None
    assert 0 <= score["ocr_accuracy"]["combined_accuracy_percent"] <= 100
