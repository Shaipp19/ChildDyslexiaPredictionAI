"""Compatibility interface for recognizing a sequence of handwriting line images."""

from collections.abc import Sequence

from PIL import Image

from childhandwritingai.services.ocr.recognition_service import recognition_service


def recognize_lines(
    line_images: Sequence[Image.Image],
    max_new_tokens: int | None = None,
) -> list[str]:
    """Recognize each supplied image and return the model's unmodified text."""
    return [
        recognition_service.recognize_image(image, max_new_tokens).raw_transcription
        for image in line_images
    ]

