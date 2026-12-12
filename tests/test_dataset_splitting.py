"""Tests for deterministic writer-independent dataset splits."""

import pytest

from childhandwritingai.core.config import settings
from childhandwritingai.services.ocr.dataset_splitting import DatasetSplitStore


def test_split_manifest_keeps_every_writer_in_one_split(tmp_path, monkeypatch) -> None:
    """Images and line records from one writer cannot cross partitions."""
    monkeypatch.setattr(settings, "annotations_dir", tmp_path)
    annotations = [
        {
            "annotation_id": f"{writer}-{image}",
            "writer_id": writer,
            "image_id": f"image-{image}",
        }
        for writer in [f"writer-{number}" for number in range(8)]
        for image in range(2)
    ]
    store = DatasetSplitStore()

    manifest = store.create(annotations, seed=13)

    writer_sets = [
        set(manifest["splits"][name]["writer_ids"])
        for name in ("train", "validation", "test")
    ]
    assert all(writer_sets)
    assert not (writer_sets[0] & writer_sets[1])
    assert not (writer_sets[0] & writer_sets[2])
    assert not (writer_sets[1] & writer_sets[2])
    assert set.union(*writer_sets) == {record["writer_id"] for record in annotations}

    train_records = store.training_annotations(annotations)
    assert all(manifest["writer_splits"][item["writer_id"]] == "train" for item in train_records)
    assert len(train_records) == manifest["splits"]["train"]["annotation_count"]


def test_split_generation_requires_three_distinct_writers() -> None:
    """Train, validation, and test each require at least one separate writer."""
    with pytest.raises(ValueError, match="three distinct writers"):
        DatasetSplitStore().create(
            [{"writer_id": "only-writer", "image_id": "image"}]
        )


def test_training_manifest_rejects_stale_writer_assignments(tmp_path, monkeypatch) -> None:
    """Adding a writer requires regenerating the split manifest."""
    monkeypatch.setattr(settings, "annotations_dir", tmp_path)
    annotations = [
        {"writer_id": f"writer-{number}", "image_id": f"image-{number}"}
        for number in range(3)
    ]
    store = DatasetSplitStore()
    store.create(annotations)

    with pytest.raises(RuntimeError, match="writer set changed"):
        store.training_annotations(
            annotations + [{"writer_id": "new-writer", "image_id": "new-image"}]
        )
