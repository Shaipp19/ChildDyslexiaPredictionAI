"""Persistence for raw OCR output and separately edited transcriptions."""

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.services.ocr.recognition_service import RecognizedPage

logger = logging.getLogger(__name__)
_IMAGE_FILENAME = re.compile(r"[0-9a-f]{32}\.(?:jpg|png|bmp|tiff|webp)\Z")


class OCRTranscriptionStore:
    """Store OCR history as atomic, per-image JSON annotation files."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def save_recognition(
        self, filename: str, result: RecognizedPage
    ) -> dict[str, Any]:
        """Persist fresh raw output without overwriting a user's verified edit."""
        path = self._record_path(filename)
        with self._lock:
            previous = self._read(path) if path.is_file() else {}
            now = _utc_timestamp()
            record: dict[str, Any] = {
                "schema_version": 1,
                "image_id": Path(filename).stem,
                "filename": filename,
                "original_image_url": f"/images/{filename}/original",
                "created_at": previous.get("created_at", now),
                "updated_at": now,
                "model_name": result.model_name,
                "processing_time_seconds": result.processing_time_seconds,
                "raw_transcription": result.raw_transcription,
                "edited_transcription": previous.get(
                    "edited_transcription", result.raw_transcription
                ),
                "is_verified": previous.get("is_verified", False),
                "verified_at": previous.get("verified_at"),
                "lines": [
                    {
                        "line_number": line.line_number,
                        "raw_transcription": line.raw_transcription,
                        "processing_time_seconds": line.processing_time_seconds,
                        "alternatives": list(line.alternatives),
                        "character_confidence": list(line.character_confidence),
                        "confidence_available": line.confidence_available,
                    }
                    for line in result.lines
                ],
            }
            self._write(path, record)
            return record

    def save_edited_transcription(
        self, filename: str, edited_transcription: str
    ) -> dict[str, Any]:
        """Save manual verification separately from immutable raw OCR text."""
        path = self._record_path(filename)
        with self._lock:
            if not path.is_file():
                raise FileNotFoundError(f"No OCR result exists for {filename}.")
            record = self._read(path)
            record["edited_transcription"] = edited_transcription
            record["is_verified"] = True
            record["verified_at"] = _utc_timestamp()
            record["updated_at"] = record["verified_at"]
            self._write(path, record)
            return record

    def get(self, filename: str) -> dict[str, Any] | None:
        """Return one OCR result record, or None when recognition has not run."""
        path = self._record_path(filename)
        with self._lock:
            return self._read(path) if path.is_file() else None

    def list_history(self) -> list[dict[str, Any]]:
        """Return saved OCR records, newest update first."""
        annotations_dir = settings.resolve_path(settings.annotations_dir)
        with self._lock:
            if not annotations_dir.is_dir():
                return []
            records = [
                self._read(path)
                for path in annotations_dir.glob("*_ocr.json")
                if path.is_file()
            ]
        return sorted(
            records,
            key=lambda record: str(record.get("updated_at", "")),
            reverse=True,
        )

    @staticmethod
    def _record_path(filename: str) -> Path:
        if not _IMAGE_FILENAME.fullmatch(filename):
            raise ValueError("Invalid image filename for OCR history.")
        return (
            settings.resolve_path(settings.annotations_dir)
            / f"{Path(filename).stem}_ocr.json"
        )

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        try:
            record: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.exception("Could not read OCR result record %s.", path)
            raise ApplicationError("An OCR result record could not be read.") from error
        if not isinstance(record, dict):
            raise ApplicationError("An OCR result record has an invalid format.")
        return record

    @staticmethod
    def _write(path: Path, record: dict[str, Any]) -> None:
        temporary_path = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except OSError as error:
            logger.exception("Could not save OCR result record %s.", path)
            raise ApplicationError("The OCR result could not be saved.") from error


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


transcription_store = OCRTranscriptionStore()
