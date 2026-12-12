"""Persistence for page-level and line-level ground-truth annotations."""

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.services.ocr.evaluation import (
    ILLEGIBLE_WORD_MARKER,
    UNCERTAIN_CHARACTER_MARKER,
)

logger = logging.getLogger(__name__)
_IMAGE_ID = re.compile(r"[0-9a-f]{32}\Z")


class DatasetAnnotationStore:
    """Store reviewer-authored ground truth in one JSON file per image."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def save(
        self,
        *,
        filename: str,
        writer_id: str,
        scope: str,
        line_number: int | None,
        transcription: str,
        raw_ocr_transcription: str | None,
        raw_ocr_model_name: str | None = None,
    ) -> dict[str, Any]:
        """Create or update an annotation while preserving exact reviewer text."""
        image_id = Path(filename).stem
        path = self._path(image_id)
        line_id = (
            f"{image_id}:line:{line_number:03}"
            if scope == "line" and line_number is not None
            else None
        )
        key = (scope, writer_id, line_id)
        with self._lock:
            records = self._read(path) if path.is_file() else []
            now = _utc_timestamp()
            existing = next(
                (
                    record
                    for record in records
                    if (
                        record.get("scope"),
                        record.get("writer_id"),
                        record.get("line_id"),
                    )
                    == key
                ),
                None,
            )
            annotation = {
                "annotation_id": (
                    existing["annotation_id"] if existing else uuid4().hex
                ),
                "image_id": image_id,
                "filename": filename,
                "writer_id": writer_id,
                "scope": scope,
                "line_id": line_id,
                "line_number": line_number,
                "transcription": transcription,
                "raw_ocr_transcription": raw_ocr_transcription,
                "raw_ocr_model_name": raw_ocr_model_name,
                "uncertainty_convention": {
                    "uncertain_character": UNCERTAIN_CHARACTER_MARKER,
                    "illegible_word": ILLEGIBLE_WORD_MARKER,
                },
                "created_at": existing.get("created_at", now) if existing else now,
                "updated_at": now,
            }
            if existing:
                records[records.index(existing)] = annotation
            else:
                records.append(annotation)
            self._write(path, records)
            return annotation

    def get_for_image(self, image_id: str) -> list[dict[str, Any]]:
        """Return all page and line annotations for an image ID."""
        path = self._path(image_id)
        with self._lock:
            return self._read(path) if path.is_file() else []

    def list_all(self) -> list[dict[str, Any]]:
        """Return all saved annotations in stable image/line order."""
        annotations_dir = settings.resolve_path(settings.annotations_dir)
        with self._lock:
            if not annotations_dir.is_dir():
                return []
            records: list[dict[str, Any]] = []
            for path in sorted(annotations_dir.glob("*_annotations.json")):
                records.extend(self._read(path))
        return sorted(
            records,
            key=lambda record: (
                str(record.get("image_id", "")),
                str(record.get("scope", "")),
                str(record.get("line_id") or ""),
                str(record.get("writer_id", "")),
            ),
        )

    @staticmethod
    def _path(image_id: str) -> Path:
        if not _IMAGE_ID.fullmatch(image_id):
            raise ValueError("Invalid image ID for dataset annotation.")
        return (
            settings.resolve_path(settings.annotations_dir)
            / f"{image_id}_annotations.json"
        )

    @staticmethod
    def _read(path: Path) -> list[dict[str, Any]]:
        try:
            records: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.exception("Could not read dataset annotations from %s.", path)
            raise ApplicationError("Dataset annotations could not be read.") from error
        if not isinstance(records, list) or not all(
            isinstance(record, dict) for record in records
        ):
            raise ApplicationError("Dataset annotation data has an invalid format.")
        return records

    @staticmethod
    def _write(path: Path, records: list[dict[str, Any]]) -> None:
        temporary_path = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(records, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except OSError as error:
            logger.exception("Could not save dataset annotations to %s.", path)
            raise ApplicationError("Dataset annotation could not be saved.") from error


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


annotation_store = DatasetAnnotationStore()
