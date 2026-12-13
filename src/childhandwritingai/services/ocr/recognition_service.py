"""Application service for single-line and page-level OCR recognition."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from PIL import Image

from childhandwritingai.models.manager import ModelManager, model_manager
from childhandwritingai.models.trocr_engine import OCRTranscription
from childhandwritingai.services.imaging.ingestion import load_image


@dataclass(frozen=True)
class RecognizedLine:
    """Raw transcription and measured inference time for one segmented line."""

    line_number: int
    raw_transcription: str
    model_name: str
    processing_time_seconds: float
    alternatives: tuple[str, ...] = ()
    character_confidence: tuple[float, ...] = ()
    confidence_available: bool = False


@dataclass(frozen=True)
class RecognizedPage:
    """Line-ordered transcription results for one handwriting page."""

    raw_transcription: str
    model_name: str
    processing_time_seconds: float
    lines: tuple[RecognizedLine, ...]


class RecognitionService:
    """Coordinate model inference for saved crops or in-memory line images."""

    def __init__(self, manager: ModelManager = model_manager) -> None:
        self._manager = manager

    def recognize_image(
        self,
        image: Image.Image,
        max_new_tokens: int | None = None,
    ) -> OCRTranscription:
        """Recognize one image without modifying the model's decoded text."""
        return self._manager.get_engine().recognize(image, max_new_tokens)

    def recognize_file(
        self,
        image_path: Path,
        max_new_tokens: int | None = None,
    ) -> OCRTranscription:
        """Load and recognize one saved handwriting line crop."""
        return self.recognize_image(load_image(image_path), max_new_tokens)

    def recognize_files(
        self,
        line_files: Sequence[tuple[int, Path]],
        max_new_tokens: int | None = None,
    ) -> RecognizedPage:
        """Recognize line crops in reading order and join their raw text by line."""
        ordered_files = sorted(line_files, key=lambda item: item[0])
        engine = self._manager.get_engine()
        lines: list[RecognizedLine] = []
        started = perf_counter()

        for line_number, image_path in ordered_files:
            result = engine.recognize(load_image(image_path), max_new_tokens)
            lines.append(_recognized_line(line_number, result))

        return RecognizedPage(
            raw_transcription="\n".join(
                line.raw_transcription for line in lines
            ),
            model_name=engine.model_name,
            processing_time_seconds=perf_counter() - started,
            lines=tuple(lines),
        )


def _recognized_line(line_number: int, result: OCRTranscription) -> RecognizedLine:
    return RecognizedLine(
        line_number=line_number,
        raw_transcription=result.raw_transcription,
        model_name=result.model_name,
        processing_time_seconds=result.processing_time_seconds,
        alternatives=result.alternatives,
        character_confidence=result.character_confidence,
        confidence_available=result.confidence_available,
    )


recognition_service = RecognitionService()
