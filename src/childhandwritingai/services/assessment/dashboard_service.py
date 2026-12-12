"""Separate illustrative dashboard data from persisted research assessments."""

from datetime import date, timedelta
from typing import Any

from childhandwritingai.services.assessment.assessment_store import assessment_store
from childhandwritingai.services.assessment.risk_scoring import (
    DEFAULT_THRESHOLDS,
)

DEMO_RECORD_COUNT = 50
_ILLUSTRATIVE_SCORES = (82.0, 63.0, 38.0)
_DEMO_START_DATE = date(2026, 1, 1)


def build_dashboard() -> dict[str, Any]:
    """Return fixed demo placeholders and real persisted counts separately."""
    demo_records = generate_demo_records()
    uploaded_demo_reports = assessment_store.list_records("demo")
    real_reports = assessment_store.list_records("real")
    real_records = [_real_record_summary(report) for report in real_reports]

    demo_distribution = _category_counts(
        [record["illustrative_category"] for record in demo_records]
    )
    uploaded_demo_distribution = _category_counts(
        [_actual_category(report) for report in uploaded_demo_reports]
    )
    real_distribution = _category_counts(
        [_actual_category(report) for report in real_reports]
    )
    real_participants = {
        str(report.get("participant_id"))
        for report in real_reports
        if report.get("participant_id")
    }

    return {
        "generated_at": date.today().isoformat(),
        "demo_data_notice": (
            "The 50 seeded records are SIMULATED / DEMO. Their scores and "
            "categories are illustrative placeholders, not OCR output, model "
            "predictions, clinical outcomes, or participant data."
        ),
        "summary": {
            "synthetic_demo_records": len(demo_records),
            "uploaded_demo_assessments": len(uploaded_demo_reports),
            "real_participant_records": len(real_participants),
            "real_assessments_processed": sum(
                report.get("processing_status") == "processed"
                for report in real_reports
            ),
            "real_assessments_pending_review": sum(
                report.get("review_status") == "pending_human_review"
                for report in real_reports
            ),
        },
        "category_distributions": {
            "demo_illustrative_placeholders": demo_distribution,
            "uploaded_demo_assessments": uploaded_demo_distribution,
            "real_records": real_distribution,
        },
        "demo_records": demo_records,
        "uploaded_demo_assessments": [
            _persisted_record_summary(
                report,
                record_type="demo",
                label="UPLOADED DEMO ASSESSMENT",
            )
            for report in uploaded_demo_reports
        ],
        "real_assessments": real_records,
    }


def generate_demo_records() -> list[dict[str, Any]]:
    """Create the required stable IDs without persisting them as research data."""
    records: list[dict[str, Any]] = []
    for index in range(1, DEMO_RECORD_COUNT + 1):
        score = _ILLUSTRATIVE_SCORES[(index - 1) % len(_ILLUSTRATIVE_SCORES)]
        category = DEFAULT_THRESHOLDS.classify(score)
        is_pending = index % 5 == 0
        records.append(
            {
                "participant_id": f"KDY-DEMO-{index:03d}",
                "record_label": "SIMULATED / DEMO",
                "record_type": "demo",
                "is_synthetic": True,
                "assessment_date": (
                    _DEMO_START_DATE + timedelta(days=(index - 1) * 2)
                ).isoformat(),
                "assessment_status": (
                    "simulated_pending_review" if is_pending else "simulated_completed"
                ),
                "tasks_completed": 4 if is_pending else 6,
                "task_count": 6,
                "illustrative_score_percent": score,
                "illustrative_category": category.value if category else None,
                "score_source": "illustrative_placeholder_not_model_output",
            }
        )
    return records


def get_demo_record(participant_id: str) -> dict[str, Any] | None:
    """Return one placeholder record and explicitly empty evidence fields."""
    record = next(
        (
            item
            for item in generate_demo_records()
            if item["participant_id"] == participant_id
        ),
        None,
    )
    if record is None:
        return None
    return {
        **record,
        "tasks": [
            {
                "part_number": part_number,
                "status": "simulated_placeholder",
                "raw_ocr_text": None,
                "verified_transcription": None,
                "reference_text": None,
                "page_image_url": None,
                "line_crops": [],
            }
            for part_number in range(1, 7)
        ],
        "evidence_note": (
            "This dashboard-only placeholder has no uploaded PDF, handwriting "
            "image, OCR result, verified transcription, or clinical assessment."
        ),
    }


def _real_record_summary(report: dict[str, Any]) -> dict[str, Any]:
    return _persisted_record_summary(
        report,
        record_type="real",
        label="REAL RESEARCH RECORD",
    )


def _persisted_record_summary(
    report: dict[str, Any],
    *,
    record_type: str,
    label: str,
) -> dict[str, Any]:
    risk_estimate = report.get("risk_estimate")
    risk_estimate = risk_estimate if isinstance(risk_estimate, dict) else {}
    return {
        "assessment_id": report.get("assessment_id"),
        "participant_id": report.get("participant_id"),
        "record_label": label,
        "record_type": record_type,
        "assessment_date": report.get("assessment_date"),
        "assessment_status": report.get("processing_status", "unknown"),
        "review_status": report.get("review_status", "unknown"),
        "score_percent": risk_estimate.get("score_percent"),
        "category": risk_estimate.get("category") or "Not scored",
        "report_url": (
            f"/assessments/{report.get('assessment_id')}"
            if report.get("assessment_id")
            else None
        ),
    }


def _actual_category(report: dict[str, Any]) -> str:
    risk_estimate = report.get("risk_estimate")
    if isinstance(risk_estimate, dict) and risk_estimate.get("category"):
        return str(risk_estimate["category"])
    return "Not scored"


def _category_counts(categories: list[str]) -> dict[str, int]:
    labels = ("Normal", "Moderate Risk", "High Risk", "Not scored")
    counts = {label: 0 for label in labels}
    for category in categories:
        counts[category if category in counts else "Not scored"] += 1
    return counts
