"""Filesystem persistence for original documents and processing metadata."""

import json
import logging
import re
from pathlib import Path
from uuid import uuid4

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)
_DOCUMENT_ID = re.compile(r"[0-9a-f]{32}\Z")


class DocumentStore:
    """Persist each input document and its derived metadata in a separate folder."""

    def create_id(self) -> str:
        """Return a globally unique, path-safe document ID."""
        return uuid4().hex

    def document_dir(self, document_id: str) -> Path:
        """Resolve a validated document ID under the configured storage root."""
        if not _DOCUMENT_ID.fullmatch(document_id):
            raise ValueError("Invalid document ID.")
        return settings.resolve_path(settings.documents_dir) / document_id

    def save_original(
        self, document_id: str, filename: str, content: bytes
    ) -> Path:
        """Write original uploaded bytes to the document-specific directory."""
        safe_suffix = Path(filename).suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,8}", safe_suffix):
            safe_suffix = ".bin"
        destination = self.document_dir(document_id) / f"original{safe_suffix}"
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
        except OSError as error:
            logger.exception("Could not preserve original document %s", document_id)
            raise ApplicationError("The original document could not be saved.") from error
        return destination

    def save_metadata(self, record: dict[str, object]) -> None:
        """Atomically persist one document's metadata."""
        path = self.document_dir(str(record["document_id"])) / "metadata.json"
        temporary_path = path.with_suffix(".json.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except (OSError, TypeError, ValueError) as error:
            logger.exception("Could not save document metadata %s", path)
            raise ApplicationError("Document metadata could not be saved.") from error

    def get(self, document_id: str) -> dict[str, object] | None:
        """Load a persisted document record, returning ``None`` if it is absent."""
        path = self.document_dir(document_id) / "metadata.json"
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.exception("Could not read document metadata %s", path)
            raise ApplicationError("Document metadata could not be read.") from error
        if not isinstance(record, dict):
            raise ApplicationError("Document metadata has an invalid format.")
        return record

    def list(self) -> list[dict[str, object]]:
        """Return saved document records newest-first."""
        root = settings.resolve_path(settings.documents_dir)
        if not root.is_dir():
            return []
        records: list[dict[str, object]] = []
        for directory in root.iterdir():
            if directory.is_dir() and _DOCUMENT_ID.fullmatch(directory.name):
                record = self.get(directory.name)
                if record is not None:
                    records.append(record)
        return sorted(
            records,
            key=lambda record: str(record.get("created_at", "")),
            reverse=True,
        )


document_store = DocumentStore()
