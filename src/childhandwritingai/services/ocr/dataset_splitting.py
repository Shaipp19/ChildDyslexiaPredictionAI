"""Deterministic writer-independent dataset split assignment."""

import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)
SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def assign_writers_to_splits(
    writer_ids: set[str],
    *,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, str]:
    """Assign each writer to exactly one split using a reproducible shuffle."""
    split_ratios = ratios or DEFAULT_RATIOS
    if set(split_ratios) != set(SPLIT_NAMES):
        raise ValueError("ratios must define train, validation, and test.")
    if any(value <= 0 for value in split_ratios.values()):
        raise ValueError("Every split ratio must be greater than zero.")
    if abs(sum(split_ratios.values()) - 1.0) > 1e-8:
        raise ValueError("Split ratios must sum to 1.")
    if len(writer_ids) < len(SPLIT_NAMES):
        raise ValueError("At least three distinct writers are required for three splits.")

    writers = sorted(writer_ids)
    random.Random(seed).shuffle(writers)
    counts = {split: 1 for split in SPLIT_NAMES}
    for _ in range(len(writers) - len(SPLIT_NAMES)):
        next_split = max(
            SPLIT_NAMES,
            key=lambda split: (
                len(writers) * split_ratios[split] - counts[split],
                -SPLIT_NAMES.index(split),
            ),
        )
        counts[next_split] += 1

    assignments: dict[str, str] = {}
    offset = 0
    for split in SPLIT_NAMES:
        for writer_id in writers[offset : offset + counts[split]]:
            assignments[writer_id] = split
        offset += counts[split]
    return assignments


class DatasetSplitStore:
    """Persist split assignments and guard against newly added writers."""

    @property
    def _path(self) -> Path:
        return (
            settings.resolve_path(settings.annotations_dir)
            / "dataset_splits.json"
        )

    def create(
        self,
        annotations: list[dict[str, Any]],
        *,
        ratios: dict[str, float] | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Create a split manifest containing writer-level, not image-level, groups."""
        writer_ids = {str(record["writer_id"]) for record in annotations}
        assignments = assign_writers_to_splits(
            writer_ids,
            ratios=ratios,
            seed=seed,
        )
        groups: dict[str, dict[str, set[str]]] = {
            split: {"writer_ids": set(), "image_ids": set()}
            for split in SPLIT_NAMES
        }
        for record in annotations:
            split = assignments[str(record["writer_id"])]
            groups[split]["writer_ids"].add(str(record["writer_id"]))
            groups[split]["image_ids"].add(str(record["image_id"]))

        manifest: dict[str, Any] = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "ratios": ratios or DEFAULT_RATIOS,
            "writer_independent": True,
            "writer_splits": assignments,
            "splits": {
                split: {
                    "writer_ids": sorted(groups[split]["writer_ids"]),
                    "image_ids": sorted(groups[split]["image_ids"]),
                    "annotation_count": sum(
                        assignments[str(record["writer_id"])] == split
                        for record in annotations
                    ),
                }
                for split in SPLIT_NAMES
            },
        }
        self._write(manifest)
        return manifest

    def get(self) -> dict[str, Any] | None:
        """Load the last saved split manifest, if it exists."""
        if not self._path.is_file():
            return None
        try:
            manifest: Any = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.exception("Could not read dataset split manifest %s.", self._path)
            raise ApplicationError("Dataset split manifest could not be read.") from error
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("writer_splits"), dict
        ):
            raise ApplicationError("Dataset split manifest has an invalid format.")
        return manifest

    def training_annotations(
        self, annotations: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Return train-only annotations and reject stale writer assignments."""
        manifest = self.get()
        if manifest is None:
            raise FileNotFoundError("Create writer-independent splits before training.")
        current_writers = {str(record["writer_id"]) for record in annotations}
        assigned_writers = set(manifest["writer_splits"])
        if current_writers != assigned_writers:
            raise RuntimeError(
                "The annotation writer set changed. Regenerate dataset splits first."
            )
        return [
            record
            for record in annotations
            if manifest["writer_splits"][str(record["writer_id"])] == "train"
        ]

    def _write(self, manifest: dict[str, Any]) -> None:
        temporary_path = self._path.with_suffix(".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(self._path)
        except OSError as error:
            logger.exception("Could not save dataset splits to %s.", self._path)
            raise ApplicationError("Dataset splits could not be saved.") from error


split_store = DatasetSplitStore()
