"""Build and persist model evaluation reports from annotations and raw OCR."""

import csv
import json
import logging
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.services.ocr.annotation_store import annotation_store
from childhandwritingai.services.ocr.dataset_splitting import SPLIT_NAMES, split_store
from childhandwritingai.services.ocr.evaluation import evaluate_transcriptions
from childhandwritingai.services.ocr.transcription_store import transcription_store

logger = logging.getLogger(__name__)
EvaluationSplit = Literal["train", "validation", "test", "all"]
_REPORT_ID = re.compile(r"[0-9a-f]{32}\Z")


class EvaluationPreparationError(ValueError):
    """Raised when annotations, OCR output, or splits are insufficient to evaluate."""


def create_evaluation_report(split: EvaluationSplit = "test") -> dict[str, Any]:
    """Evaluate saved raw OCR against annotations and write CSV/JSON reports."""
    annotations = annotation_store.list_all()
    if not annotations:
        raise EvaluationPreparationError("No ground-truth annotations have been saved.")

    manifest = split_store.get()
    if manifest is None:
        raise EvaluationPreparationError(
            "Create writer-independent dataset splits before evaluation."
        )
    writer_splits = manifest["writer_splits"]
    current_writers = {str(record["writer_id"]) for record in annotations}
    if current_writers != set(writer_splits):
        raise EvaluationPreparationError(
            "The annotated writer set changed. Regenerate dataset splits first."
        )
    if split not in (*SPLIT_NAMES, "all"):
        raise ValueError(f"Unsupported evaluation split: {split}")

    selected = [
        annotation
        for annotation in annotations
        if split == "all" or writer_splits[str(annotation["writer_id"])] == split
    ]
    if not selected:
        raise EvaluationPreparationError(
            f"No annotations are available in the {split} split."
        )

    references: list[str] = []
    predictions: list[str] = []
    samples: list[dict[str, Any]] = []
    model_names: set[str] = set()
    for annotation in selected:
        ocr_record = transcription_store.get(str(annotation["filename"]))
        saved_prediction = annotation.get("raw_ocr_transcription")
        if ocr_record is None and saved_prediction is None:
            raise EvaluationPreparationError(
                f"OCR has not been run for image {annotation['image_id']}."
            )
        prediction = _prediction_for_annotation(annotation, ocr_record or {})
        reference = str(annotation["transcription"])
        metrics = evaluate_transcriptions([reference], [prediction])
        references.append(reference)
        predictions.append(prediction)
        model_name = annotation.get("raw_ocr_model_name")
        if model_name is None and ocr_record is not None:
            model_name = ocr_record["model_name"]
        model_names.add(str(model_name or "unknown"))
        samples.append(
            {
                "annotation_id": annotation["annotation_id"],
                "image_id": annotation["image_id"],
                "filename": annotation["filename"],
                "writer_id": annotation["writer_id"],
                "scope": annotation["scope"],
                "line_id": annotation["line_id"],
                "line_number": annotation["line_number"],
                "split": writer_splits[str(annotation["writer_id"])],
                "raw_ocr_transcription": prediction,
                "ground_truth_transcription": reference,
                "metrics": _metrics_dict(metrics, include_confusions=False),
            }
        )

    aggregate = evaluate_transcriptions(references, predictions)
    report_id = uuid4().hex
    report: dict[str, Any] = {
        "report_id": report_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": split,
        "model_names": sorted(model_names),
        "writer_independent_split": True,
        "writer_count": len({str(sample["writer_id"]) for sample in samples}),
        "annotation_count": len(samples),
        "metrics": _metrics_dict(aggregate, include_confusions=False),
        "character_confusions": [
            asdict(confusion) for confusion in aggregate.character_confusions
        ],
        "uncertainty_convention": {
            "uncertain_character": "⟦?⟧",
            "illegible_word": "⟦illegible⟧",
            "scoring": "Words containing either marker are excluded from metrics.",
        },
        "normalization": (
            "Unicode NFC; consecutive whitespace is collapsed; case and punctuation "
            "are preserved."
        ),
        "samples": samples,
    }

    report_directory = settings.resolve_path(settings.experiment_reports_dir)
    json_path = report_directory / f"ocr_evaluation_{report_id}.json"
    csv_path = report_directory / f"ocr_evaluation_{report_id}.csv"
    confusion_path = report_directory / f"ocr_evaluation_{report_id}_confusions.csv"
    _write_json(json_path, report)
    _write_csv(csv_path, samples)
    _write_confusions_csv(confusion_path, aggregate.character_confusions)

    report["json_report_url"] = f"/evaluation/reports/{report_id}/json"
    report["csv_report_url"] = f"/evaluation/reports/{report_id}/csv"
    report["confusion_report_url"] = f"/evaluation/reports/{report_id}/confusions.csv"
    return report


def get_report_path(report_id: str, kind: str) -> Path:
    """Resolve a generated report download by validated ID and file kind."""
    if not _REPORT_ID.fullmatch(report_id):
        raise FileNotFoundError("Evaluation report was not found.")
    suffixes = {
        "json": f"ocr_evaluation_{report_id}.json",
        "csv": f"ocr_evaluation_{report_id}.csv",
        "confusions": f"ocr_evaluation_{report_id}_confusions.csv",
    }
    if kind not in suffixes:
        raise FileNotFoundError("Evaluation report was not found.")
    path = settings.resolve_path(settings.experiment_reports_dir) / suffixes[kind]
    if not path.is_file():
        raise FileNotFoundError("Evaluation report was not found.")
    return path


def _prediction_for_annotation(
    annotation: dict[str, Any], ocr_record: dict[str, Any]
) -> str:
    saved_prediction = annotation.get("raw_ocr_transcription")
    if saved_prediction is not None:
        return str(saved_prediction)
    if annotation["scope"] == "page":
        return str(ocr_record["raw_transcription"])
    line_number = annotation.get("line_number")
    for line in ocr_record.get("lines", []):
        if line.get("line_number") == line_number:
            return str(line["raw_transcription"])
    raise EvaluationPreparationError(
        f"Raw OCR line {line_number} is missing for image {annotation['image_id']}."
    )


def _metrics_dict(metrics: Any, *, include_confusions: bool) -> dict[str, Any]:
    values = asdict(metrics)
    confusions = values.pop("character_confusions")
    if include_confusions:
        values["character_confusions"] = confusions
    return values


def _write_json(path: Path, report: dict[str, Any]) -> None:
    _write_text(path, json.dumps(report, ensure_ascii=False, indent=2))


def _write_csv(path: Path, samples: list[dict[str, Any]]) -> None:
    columns = [
        "annotation_id",
        "image_id",
        "filename",
        "writer_id",
        "scope",
        "line_id",
        "line_number",
        "split",
        "character_error_rate",
        "word_error_rate",
        "exact_word_accuracy",
        "character_accuracy",
        "reference_character_count",
        "reference_word_count",
        "character_substitutions",
        "character_deletions",
        "character_insertions",
        "word_substitutions",
        "word_deletions",
        "word_insertions",
        "ground_truth_transcription",
        "raw_ocr_transcription",
    ]
    temporary_path = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for sample in samples:
                writer.writerow(
                    {
                        **{key: sample.get(key) for key in columns if key != "split"},
                        "split": sample["split"],
                        **sample["metrics"],
                    }
                )
        temporary_path.replace(path)
    except OSError as error:
        logger.exception("Could not save evaluation CSV %s.", path)
        raise ApplicationError("Evaluation CSV report could not be saved.") from error


def _write_confusions_csv(path: Path, confusions: tuple[Any, ...]) -> None:
    temporary_path = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["reference_character", "predicted_character", "count"],
            )
            writer.writeheader()
            for confusion in confusions:
                writer.writerow(asdict(confusion))
        temporary_path.replace(path)
    except OSError as error:
        logger.exception("Could not save character confusion report %s.", path)
        raise ApplicationError(
            "Character confusion report could not be saved."
        ) from error


def _write_text(path: Path, content: str) -> None:
    temporary_path = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(path)
    except OSError as error:
        logger.exception("Could not save evaluation report %s.", path)
        raise ApplicationError("Evaluation JSON report could not be saved.") from error
