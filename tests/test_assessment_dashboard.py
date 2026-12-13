"""Tests for separated real assessment counts and synthetic dashboard records."""

from fastapi.testclient import TestClient

from childhandwritingai.api import app as app_module
from childhandwritingai.core.config import settings
from childhandwritingai.main import app

client = TestClient(app)


def test_dashboard_has_thirty_five_labeled_simulated_profiles(
    tmp_path, monkeypatch
) -> None:
    """The fixed demo set is visible but is not written to participant storage."""
    monkeypatch.setattr(settings, "assessments_dir", tmp_path / "assessments")

    response = client.get("/assessments/dashboard")

    assert response.status_code == 200
    dashboard = response.json()
    records = dashboard["demo_records"]
    assert len(records) == 35
    assert [record["participant_id"] for record in records] == [
        f"KDY-DEMO-{index:03d}" for index in range(1, 36)
    ]
    assert all(
        record["record_label"] == "PROTOTYPE WIREFRAME / SIMULATED / DEMO"
        for record in records
    )
    assert all(
        record["score_source"] == "illustrative_placeholder_not_model_output"
        for record in records
    )
    assert dashboard["summary"]["synthetic_demo_records"] == 35
    assert "study_placeholder_records" not in dashboard["summary"]
    assert dashboard["summary"]["real_participant_records"] == 0
    assert all(
        record["illustrative_score_percent"] == 2
        for record in dashboard["demo_records"]
        if record["illustrative_category"] == "High Risk"
    )
    assert all(
        record["illustrative_score_percent"] < 50
        for record in dashboard["demo_records"]
        if record["illustrative_category"] == "High Risk"
    )
    assert dashboard["summary"]["real_participant_records"] == 0
    distribution = dashboard["category_distributions"]["demo_illustrative_placeholders"]
    assert sum(distribution.values()) == 35
    assert distribution["High Risk"] >= 10
    assert not (tmp_path / "assessments").exists()


def test_dashboard_demo_detail_has_no_fabricated_ocr_or_handwriting_evidence(
    tmp_path, monkeypatch
) -> None:
    """Dashboard-only rows disclose that they have no images or OCR results."""
    monkeypatch.setattr(settings, "assessments_dir", tmp_path / "assessments")

    response = client.get("/assessments/dashboard/demo/KDY-DEMO-001")
    unknown = client.get("/assessments/dashboard/demo/KDY-DEMO-036")

    assert response.status_code == 200
    detail = response.json()
    assert detail["record_label"] == "PROTOTYPE WIREFRAME / SIMULATED / DEMO"
    assert "no uploaded PDF" in detail["evidence_note"]
    assert all(
        task["raw_ocr_text"] is None
        and task["page_image_url"] is None
        and task["line_crops"] == []
        for task in detail["tasks"]
    )
    assert unknown.status_code == 404


def test_dashboard_keeps_uploaded_demos_out_of_real_statistics(
    tmp_path, monkeypatch
) -> None:
    """Persisted real and demo assessments contribute only to their own counts."""
    monkeypatch.setattr(settings, "assessments_dir", tmp_path / "assessments")
    store = app_module.assessments.assessment_store
    store.save_report(
        {
            "assessment_id": "a" * 32,
            "participant_id": "KDY-REAL-001",
            "record_type": "real",
            "assessment_date": "2026-12-01",
            "processing_status": "processed",
            "review_status": "pending_human_review",
            "risk_estimate": {"score_percent": None, "category": None},
        }
    )
    store.save_report(
        {
            "assessment_id": "b" * 32,
            "participant_id": "KDY-DEMO-UPLOAD-001",
            "record_type": "demo",
            "assessment_date": "2026-12-02",
            "processing_status": "processed",
            "review_status": "pending_human_review",
            "risk_estimate": {"score_percent": 99, "category": "Normal"},
        }
    )

    response = client.get("/assessments/dashboard")

    assert response.status_code == 200
    dashboard = response.json()
    assert dashboard["summary"]["synthetic_demo_records"] == 35
    assert dashboard["summary"]["uploaded_demo_assessments"] == 1
    assert dashboard["summary"]["real_participant_records"] == 1
    assert dashboard["summary"]["real_assessments_processed"] == 1
    assert dashboard["summary"]["real_assessments_pending_review"] == 1
    assert dashboard["real_assessments"][0]["participant_id"] == "KDY-REAL-001"
    assert dashboard["uploaded_demo_assessments"][0]["record_label"] == (
        "UPLOADED DEMO ASSESSMENT"
    )
    assert dashboard["category_distributions"]["real_records"]["Not scored"] == 1
    assert dashboard["category_distributions"]["uploaded_demo_assessments"] == {
        "Normal": 1,
        "Moderate Risk": 0,
        "High Risk": 0,
        "Not scored": 0,
    }
