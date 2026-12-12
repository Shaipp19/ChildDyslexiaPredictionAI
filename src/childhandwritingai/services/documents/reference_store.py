"""Versioned JSON persistence for reviewed master-reference catalogues."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)
_REFERENCE_ID = re.compile(r"[0-9a-f]{32}\Z")
_REFERENCE_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}\Z")


class ReferenceStore:
    """Manage immutable catalogue versions and a single active-version pointer."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def create_id(self) -> str:
        """Return a path-safe identifier for a reference document."""
        return uuid4().hex

    def create_draft(self, record: dict[str, Any]) -> dict[str, Any]:
        """Assign an ID/version and save an unverified catalogue draft."""
        reference_key = str(record["reference_key"])
        if not _REFERENCE_KEY.fullmatch(reference_key):
            raise ValueError("Reference key must contain only letters, digits, dot, _ or -.")
        with self._lock:
            existing = [
                catalogue
                for catalogue in self.list()
                if catalogue.get("reference_key") == reference_key
            ]
            if "reference_id" not in record:
                record["reference_id"] = self.create_id()
            record["version"] = max(
                (int(catalogue.get("version", 0)) for catalogue in existing),
                default=0,
            ) + 1
            record["status"] = "draft"
            record["verification_status"] = "pending"
            return self.save(record)

    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        """Atomically persist a catalogue under its stable ID."""
        reference_id = str(record.get("reference_id", ""))
        if not _REFERENCE_ID.fullmatch(reference_id):
            raise ValueError("Invalid reference ID.")
        path = self._catalogue_path(reference_id)
        temporary_path = path.with_suffix(".json.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except (OSError, TypeError, ValueError) as error:
            logger.exception("Could not save reference catalogue %s", reference_id)
            raise ApplicationError("Reference catalogue could not be saved.") from error
        return record

    def get(self, reference_id: str) -> dict[str, Any] | None:
        """Read one catalogue version by ID."""
        path = self._catalogue_path(reference_id)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.exception("Could not read reference catalogue %s", reference_id)
            raise ApplicationError("Reference catalogue could not be read.") from error
        if not isinstance(record, dict):
            raise ApplicationError("Reference catalogue has an invalid format.")
        return record

    def list(self) -> list[dict[str, Any]]:
        """Return all versioned catalogues newest-version first."""
        root = settings.resolve_path(settings.reference_catalogues_dir)
        if not root.is_dir():
            return []
        records: list[dict[str, Any]] = []
        for path in root.glob("ref-*.json"):
            record = self.get(path.stem.removeprefix("ref-"))
            if record is not None:
                records.append(record)
        return sorted(
            records,
            key=lambda record: (
                str(record.get("reference_key", "")),
                -int(record.get("version", 0)),
            ),
        )

    def update_prompts(
        self, reference_id: str, prompts: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Replace draft prompt data and clear any previous reviewer decision."""
        with self._lock:
            record = self.get(reference_id)
            if record is None:
                return None
            record["prompts"] = prompts
            record["status"] = "draft"
            record["verification_status"] = "pending"
            record.pop("verified_by", None)
            record.pop("verified_at", None)
            return self.save(record)

    def activate(self, reference_id: str) -> dict[str, Any] | None:
        """Activate a verified catalogue and deactivate the previously active one."""
        with self._lock:
            record = self.get(reference_id)
            if record is None:
                return None
            active = self.get_active()
            if active is not None and active["reference_id"] != reference_id:
                active["status"] = "inactive"
                self.save(active)
            record["status"] = "active"
            self.save(record)
            self._write_active_reference(reference_id)
            return record

    def get_active(self) -> dict[str, Any] | None:
        """Return the active catalogue only when its saved verification is valid."""
        pointer = settings.resolve_path(settings.reference_catalogues_dir) / "active.json"
        if not pointer.is_file():
            return None
        try:
            active = json.loads(pointer.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.exception("Could not read active reference pointer")
            raise ApplicationError("Active reference catalogue could not be read.") from error
        reference_id = active.get("reference_id") if isinstance(active, dict) else None
        if not isinstance(reference_id, str):
            raise ApplicationError("Active reference pointer has an invalid format.")
        record = self.get(reference_id)
        if (
            record is None
            or record.get("status") != "active"
            or record.get("verification_status") != "verified"
        ):
            raise ApplicationError("Active reference catalogue failed verification checks.")
        return record

    def _catalogue_path(self, reference_id: str) -> Path:
        if not _REFERENCE_ID.fullmatch(reference_id):
            raise ValueError("Invalid reference ID.")
        return (
            settings.resolve_path(settings.reference_catalogues_dir)
            / f"ref-{reference_id}.json"
        )

    def _write_active_reference(self, reference_id: str) -> None:
        path = settings.resolve_path(settings.reference_catalogues_dir) / "active.json"
        temporary_path = path.with_suffix(".json.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps({"reference_id": reference_id}, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except OSError as error:
            logger.exception("Could not activate reference catalogue %s", reference_id)
            raise ApplicationError("Reference catalogue could not be activated.") from error


reference_store = ReferenceStore()
