"""Tests for preprocessing real handwritten English text."""

import shutil
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from childhandwritingai.core.config import settings
from childhandwritingai.main import app
from childhandwritingai.services.imaging.preprocessing import (
    adaptive_threshold,
    deskew_image,
    enhance_contrast,
    gaussian_denoise,
    generate_preprocessing_variants,
    load_image,
    median_denoise,
    otsu_threshold,
    reduce_background_shadows,
    remove_ruled_lines,
    resize_preserving_aspect_ratio,
    to_grayscale,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "fox_and_grapes.png"
client = TestClient(app)


def test_real_handwriting_generates_distinct_full_size_variants() -> None:
    """The actual Fox and Grapes handwriting image yields all requested variants."""
    image = load_image(FIXTURE_PATH)
    variants = generate_preprocessing_variants(image)

    assert set(variants) == {
        "original",
        "grayscale",
        "denoised",
        "contrast-enhanced",
        "adaptive-threshold",
        "otsu-threshold",
    }
    for variant in variants.values():
        assert variant.shape[:2] == image.shape[:2]
        assert variant.dtype == np.uint8

    assert variants["grayscale"].ndim == 2
    for name in ("adaptive-threshold", "otsu-threshold"):
        assert set(np.unique(variants[name])).issubset({0, 255})


def test_preprocessing_operations_work_on_real_handwriting() -> None:
    """Optional operations return usable images without changing page geometry."""
    image = load_image(FIXTURE_PATH)
    grayscale = to_grayscale(image)

    outputs = (
        gaussian_denoise(grayscale),
        median_denoise(grayscale),
        enhance_contrast(grayscale),
        adaptive_threshold(grayscale),
        otsu_threshold(grayscale),
        deskew_image(image),
        reduce_background_shadows(image),
        remove_ruled_lines(image),
    )
    assert all(output.shape[:2] == image.shape[:2] for output in outputs)
    assert all(output.dtype == np.uint8 for output in outputs)

    resized = resize_preserving_aspect_ratio(image, max_width=800, max_height=600)
    assert resized.shape[1] <= 800
    assert resized.shape[0] <= 600
    assert abs(resized.shape[1] / resized.shape[0] - image.shape[1] / image.shape[0]) < 0.01


def test_gaussian_denoising_retains_thin_pen_stroke() -> None:
    """The conservative default filter does not erase a one-pixel pen stroke."""
    thin_stroke = np.full((17, 17), 255, dtype=np.uint8)
    thin_stroke[:, 8] = 0

    denoised = gaussian_denoise(thin_stroke)

    assert np.min(denoised[:, 8]) < 128


def test_preprocessing_api_saves_and_serves_all_variants(tmp_path, monkeypatch) -> None:
    """The API persists variants from the real handwriting fixture and serves them."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    filename = "a" * 32 + ".png"
    shutil.copyfile(FIXTURE_PATH, raw_dir / filename)
    monkeypatch.setattr(settings, "raw_images_dir", raw_dir)
    monkeypatch.setattr(settings, "processed_images_dir", processed_dir)

    generated = client.post(f"/images/{filename}/preprocess")
    assert generated.status_code == 200
    variants = generated.json()["variants"]
    assert len(variants) == 6
    assert [variant["label"] for variant in variants] == [
        "Original",
        "Grayscale",
        "Denoised (Gaussian)",
        "Contrast enhanced (CLAHE)",
        "Adaptive threshold",
        "Otsu threshold",
    ]

    listed = client.get(f"/images/{filename}/variants")
    assert listed.status_code == 200
    assert listed.json() == generated.json()
    for variant in variants:
        response = client.get(variant["url"])
        assert response.status_code == 200
        decoded = cv2.imdecode(
            np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        assert decoded is not None
        assert decoded.shape[:2] == (variant["height"], variant["width"])


def test_variants_endpoint_reports_not_generated(tmp_path, monkeypatch) -> None:
    """Variant retrieval reports a clear not-found response before processing."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    filename = "b" * 32 + ".png"
    shutil.copyfile(FIXTURE_PATH, raw_dir / filename)
    monkeypatch.setattr(settings, "raw_images_dir", raw_dir)
    monkeypatch.setattr(settings, "processed_images_dir", tmp_path / "processed")

    response = client.get(f"/images/{filename}/variants")

    assert response.status_code == 404
    assert response.json()["detail"] == "Preprocessing variants have not been generated."
