"""Lazy adapters for OCR of scanned document and reference pages."""

import logging

import cv2
import numpy as np
from PIL import Image

from childhandwritingai.core.config import settings
from childhandwritingai.models.manager import ModelManager, model_manager
from childhandwritingai.models.trocr_engine import TrOCREngine
from childhandwritingai.services.ocr.recognition_service import RecognitionService

logger = logging.getLogger(__name__)
_printed_model_manager = ModelManager(
    lambda: TrOCREngine(
        model_name=settings.trocr_printed_model_name,
        cache_dir=settings.resolve_path(settings.model_cache_dir),
    )
)
_handwriting_ocr = RecognitionService(model_manager)
_printed_ocr = RecognitionService(_printed_model_manager)


def recognize_general_pdf_page(image: Image.Image) -> str:
    """Use the existing handwritten TrOCR model for generic scanned documents."""
    return _recognize_page(image, _handwriting_ocr)


def recognize_printed_reference_page(image: Image.Image) -> str:
    """Use a separate lazy printed-text TrOCR model for booklet references."""
    return _recognize_page(image, _printed_ocr)


def _recognize_page(image: Image.Image, service: RecognitionService) -> str:
    """Segment page lines using existing imaging code and return raw OCR text."""
    rgb = np.asarray(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    from childhandwritingai.services.imaging.line_segmentation import segment_lines

    segmentation = segment_lines(bgr)
    if not segmentation.lines:
        logger.info("No text lines detected in scanned PDF page; recognizing full page.")
        return service.recognize_image(image).raw_transcription

    return "\n".join(
        service.recognize_image(
            Image.fromarray(cv2.cvtColor(line.image, cv2.COLOR_BGR2RGB))
        ).raw_transcription
        for line in segmentation.lines
    )
