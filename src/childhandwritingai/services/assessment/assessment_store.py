"""Pseudonymous filesystem storage for real and synthetic assessment records."""

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)
AssessmentRecordType = Literal["real", "demo"]
_ASSESSMENT_ID = re.compile(r"[0-9a-f]{32}\Z")
_RECORD_TYPES = ("real", "demo")


class AssessmentStore:
    """Keep uploaded PDFs and reports separated by real/demo data class."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def create_id(self) -> str:
        """Create a path-safe assessment ID unrelated to participant identity."""
        return uuid4().hex

    def assessment_dir(
        self, assessment_id: str, record_type: AssessmentRecordType
    ) -> Path:
        """Resolve an assessment directory after validating all path components."""
        if not _ASSESSMENT_ID.fullmatch(assessment_id):
            raise ValueError("Invalid assessment ID.")
        if record_type not in _RECORD_TYPES:
            raise ValueError("Invalid assessment record type.")
        return (
            settings.resolve_path(settings.assessments_dir)
            / record_type
            / assessment_id
        )

    def save_original(
        self,
        assessment_id: str,
        record_type: AssessmentRecordType,
        content: bytes,
    ) -> Path:
        """Preserve the exact PDF under a generated ID, never its original name."""
        path = self.assessment_dir(assessment_id, record_type) / "original.pdf"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        except OSError as error:
            logger.exception("Could not preserve assessment PDF %s", assessment_id)
            raise ApplicationError("The assessment PDF could not be saved.") from error
        return path

    def save_report(self, record: dict[str, Any]) -> None:
        """Atomically persist one assessment report in its record-type directory."""
        assessment_id = str(record.get("assessment_id", ""))
        record_type = record.get("record_type")
        if record_type not in _RECORD_TYPES:
            raise ValueError("Invalid assessment record type.")
        path = self.assessment_dir(assessment_id, record_type) / "report.json"
        temporary_path = path.with_suffix(".json.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except (OSError, TypeError, ValueError) as error:
            logger.exception("Could not save assessment report %s", assessment_id)
            raise ApplicationError("The assessment report could not be saved.") from error

    def get(self, assessment_id: str) -> dict[str, Any] | None:
        """Load a report from either data class without mixing the directories."""
        if not _ASSESSMENT_ID.fullmatch(assessment_id):
            raise ValueError("Invalid assessment ID.")
        with self._lock:
            for record_type in _RECORD_TYPES:
                report_path = (
                    settings.resolve_path(settings.assessments_dir)
                    / record_type
                    / assessment_id
                    / "report.json"
                )
                if report_path.is_file():
                    return self._read_report(report_path)
        return None

    def list_records(self, record_type: AssessmentRecordType) -> list[dict[str, Any]]:
        """List persisted reports from exactly one data class."""
        if record_type not in _RECORD_TYPES:
            raise ValueError("Invalid assessment record type.")
        root = settings.resolve_path(settings.assessments_dir) / record_type
        if not root.is_dir():
            return []

        records: list[dict[str, Any]] = []
        with self._lock:
            for record_dir in sorted(root.iterdir()):
                report_path = record_dir / "report.json"
                if not record_dir.is_dir() or not report_path.is_file():
                    continue
                record = self._read_report(report_path)
                if record.get("record_type") != record_type:
                    raise ApplicationError(
                        f"Assessment report in the {record_type} store has a mismatched data class."
                    )
                records.append(record)
        return records

    @staticmethod
    def _read_report(path: Path) -> dict[str, Any]:
        try:
            record: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.exception("Could not read assessment report %s", path)
            raise ApplicationError("The assessment report could not be read.") from error
        if not isinstance(record, dict):
            raise ApplicationError("The assessment report has an invalid format.")
        return record


assessment_store = AssessmentStore()
