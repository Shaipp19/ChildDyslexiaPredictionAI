"""Tests for Windows-safe tensor loading from SafeTensors checkpoints."""

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

import childhandwritingai.models.trocr_engine as trocr_engine
from childhandwritingai.core.exceptions import ModelLoadError
from childhandwritingai.models.trocr_engine import (
    TrOCREngine,
    _find_model_snapshot,
    _load_safetensors_into_model,
    _safetensors_files,
)


def test_loads_checkpoint_tensors_through_numpy_without_missing_weights(
    tmp_path,
) -> None:
    """The loader copies NumPy-decoded weights into ordinary CPU tensors."""
    weight = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    bias = np.asarray([5.0, 6.0], dtype=np.float32)
    checkpoint_path = tmp_path / "model.safetensors"
    save_file({"weight": weight, "bias": bias}, str(checkpoint_path))
    model = torch.nn.Linear(2, 2)

    missing, unexpected = _load_safetensors_into_model(
        model, (checkpoint_path,)
    )

    assert missing == set()
    assert unexpected == set()
    assert torch.equal(model.weight, torch.from_numpy(weight))
    assert torch.equal(model.bias, torch.from_numpy(bias))


def test_finds_weight_shards_from_hugging_face_index(tmp_path) -> None:
    """Indexed checkpoint shards are returned once in stable order."""
    first = tmp_path / "model-00001-of-00002.safetensors"
    second = tmp_path / "model-00002-of-00002.safetensors"
    save_file({"weight": np.ones((2, 2), dtype=np.float32)}, str(first))
    save_file({"bias": np.ones((2,), dtype=np.float32)}, str(second))
    (tmp_path / "model.safetensors.index.json").write_text(
        (
            '{"weight_map":{"weight":"model-00001-of-00002.safetensors",'
            '"bias":"model-00002-of-00002.safetensors"}}'
        ),
        encoding="utf-8",
    )

    assert _safetensors_files(tmp_path) == (first, second)


def test_uses_cached_weights_without_starting_a_duplicate_download(
    tmp_path, monkeypatch
) -> None:
    """Cached weight files resolve locally and never trigger another download."""
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    weight_path = snapshot / "model.safetensors"
    weight_path.write_bytes(b"checkpoint")

    def cached_path(repo_id: str, filename: str, cache_dir: str) -> str | None:
        return str(weight_path) if filename == "model.safetensors" else None

    def unexpected_download(*args, **kwargs) -> str:
        raise AssertionError("A cached checkpoint should not be downloaded again.")

    monkeypatch.setattr(trocr_engine, "try_to_load_from_cache", cached_path)
    monkeypatch.setattr(trocr_engine, "snapshot_download", unexpected_download)

    assert _find_model_snapshot("microsoft/test-model", tmp_path) == snapshot


def test_rejects_checkpoint_tensor_shape_mismatch(tmp_path) -> None:
    """A malformed tensor shape fails explicitly rather than loading partial weights."""
    checkpoint_path = tmp_path / "model.safetensors"
    save_file(
        {"weight": np.ones((3, 3), dtype=np.float32)},
        str(checkpoint_path),
    )

    with pytest.raises(ModelLoadError, match="expected"):
        _load_safetensors_into_model(
            torch.nn.Linear(2, 2), (checkpoint_path,)
        )


def test_reports_insufficient_memory_when_model_initialization_fails(
    tmp_path, monkeypatch
) -> None:
    """Model load errors distinguish RAM exhaustion from cache/network failures."""
    monkeypatch.setattr(
        trocr_engine.TrOCRProcessor,
        "from_pretrained",
        lambda *args, **kwargs: object(),
    )

    def fail_model_load(*args, **kwargs):
        raise RuntimeError("DefaultCPUAllocator: not enough memory")

    monkeypatch.setattr(trocr_engine, "_load_windows_model", fail_model_load)

    with pytest.raises(ModelLoadError, match="Insufficient available system memory"):
        TrOCREngine(cache_dir=tmp_path)
