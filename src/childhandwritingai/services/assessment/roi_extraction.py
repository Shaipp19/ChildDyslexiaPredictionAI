"""Handwriting-first ROI extraction for the fixed KADYSNET booklet."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from childhandwritingai.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[4]
TEMPLATE_PATH = PROJECT_ROOT / "config" / "kadysnet_roi_templates.json"


@dataclass(frozen=True)
class NormalizedBox:
    """One normalized, validated answer-region rectangle."""

    x: float
    y: float
    width: float
    height: float

    @property
    def valid(self) -> bool:
        """Return whether the rectangle remains inside a normalized page."""
        return (
            0 <= self.x
            and 0 <= self.y
            and self.width > 0
            and self.height > 0
            and self.x + self.width <= 1
            and self.y + self.height <= 1
        )


@dataclass(frozen=True)
class ROITemplate:
    """One fixed page-specific student response template."""

    prompt_id: str
    question_id: str
    expected_text: str | None
    normalized_box: NormalizedBox


@dataclass(frozen=True)
class ExtractedROI:
    """A saved crop and its extraction confidence metadata."""

    prompt_id: str
    question_id: str
    expected_text: str | None
    normalized_box: NormalizedBox
    crop_path: Path
    confidence: float
    uncertain: bool
    manual_review_status: str
    ink_ratio: float
    component_count: int


@dataclass(frozen=True)
class ROIExtractionResult:
    """Per-page ROI extraction output and review/debug locations."""

    page_number: int
    part_number: int
    section_title: str
    normalized_width: int
    normalized_height: int
    orientation: str
    skew_degrees: float
    rois: tuple[ExtractedROI, ...]
    debug_image_path: Path
    debug_json_path: Path

    def as_dict(self) -> dict[str, Any]:
        """Serialize structured result data without model probability values."""
        return {
            "page_number": self.page_number,
            "part_number": self.part_number,
            "section_title": self.section_title,
            "normalized_width": self.normalized_width,
            "normalized_height": self.normalized_height,
            "orientation": self.orientation,
            "skew_degrees": self.skew_degrees,
            "debug_image_url": None,
            "debug_json_url": None,
            "answer_region_status": (
                "template_manual_review"
                if any(roi.uncertain for roi in self.rois)
                else "template_automatic"
            ),
            "rois": [
                {
                    "prompt_id": roi.prompt_id,
                    "question_id": roi.question_id,
                    "expected_text": roi.expected_text,
                    "coordinate_system": "normalized",
                    "x": roi.normalized_box.x,
                    "y": roi.normalized_box.y,
                    "width": roi.normalized_box.width,
                    "height": roi.normalized_box.height,
                    "crop_path": str(roi.crop_path),
                    "confidence": roi.confidence,
                    "uncertain": roi.uncertain,
                    "manual_review_status": roi.manual_review_status,
                    "ink_ratio": roi.ink_ratio,
                    "component_count": roi.component_count,
                }
                for roi in self.rois
            ],
        }


class ROIExtractionService:
    """Apply and validate fixed KADYSNET page response templates."""

    def __init__(self, template_path: Path | None = None) -> None:
        self.template_path = template_path or TEMPLATE_PATH
        self._templates = self._load_templates()

    def templates_for_part(self, part_number: int) -> tuple[ROITemplate, ...]:
        """Return validated normalized templates for one KADYSNET section."""
        templates = self._templates.get(part_number)
        if templates is None:
            raise ValueError(f"No KADYSNET ROI template exists for Part {part_number}.")
        return templates

    def extract(
        self,
        *,
        image: Image.Image,
        page_number: int,
        part_number: int,
        output_dir: Path,
        section_title: str,
    ) -> ROIExtractionResult:
        """Normalize a page, crop fixed student-response regions, and save debug output."""
        normalized, orientation, skew = _normalize_orientation(image)
        normalized_width, normalized_height = normalized.size
        templates = self.templates_for_part(part_number)

        page_dir = Path(output_dir) / "roi_debug" / f"page_{page_number:03}"
        crop_dir = page_dir / "crops"
        try:
            crop_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logger.exception("Could not create ROI crop directory for page %s", page_number)
            raise ApplicationError("Handwriting ROI crops could not be saved.") from error

        extracted: list[ExtractedROI] = []
        debug = normalized.copy()
        draw = cv2.cvtColor(
            np.asarray(debug),
            cv2.COLOR_RGB2BGR,
        )

        for template in templates:
            box = template.normalized_box
            left = max(0, int(box.x * normalized_width))
            top = max(0, int(box.y * normalized_height))
            right = min(normalized_width, int(np.ceil((box.x + box.width) * normalized_width)))
            bottom = min(normalized_height, int(np.ceil((box.y + box.height) * normalized_height)))
            if right <= left or bottom <= top:
                continue

            crop_path = crop_dir / f"{template.question_id}.png"
            with normalized.crop((left, top, right, bottom)).convert("RGB") as crop:
                crop.save(crop_path, format="PNG")
                confidence, uncertain, ink_ratio, component_count = _roi_confidence(crop)

            extracted.append(
                ExtractedROI(
                    prompt_id=template.prompt_id,
                    question_id=template.question_id,
                    expected_text=template.expected_text,
                    normalized_box=box,
                    crop_path=crop_path,
                    confidence=confidence,
                    uncertain=uncertain,
                    manual_review_status="manual_review_required" if uncertain else "accepted",
                    ink_ratio=ink_ratio,
                    component_count=component_count,
                )
            )

            color = (42, 180, 120) if not uncertain else (42, 96, 220)
            cv2.rectangle(draw, (left, top), (right - 1, bottom - 1), color, 2)
            cv2.putText(
                draw,
                template.question_id,
                (left + 4, max(14, top + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )

        debug_image_path = page_dir / "roi_debug.png"
        debug_rgb = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
        Image.fromarray(debug_rgb).save(debug_image_path, format="PNG")

        result = ROIExtractionResult(
            page_number=page_number,
            part_number=part_number,
            section_title=section_title,
            normalized_width=normalized_width,
            normalized_height=normalized_height,
            orientation=orientation,
            skew_degrees=skew,
            rois=tuple(extracted),
            debug_image_path=debug_image_path,
            debug_json_path=page_dir / "rois.json",
        )
        try:
            result.debug_json_path.write_text(
                json.dumps(result.as_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as error:
            logger.exception("Could not save ROI JSON for page %s", page_number)
            raise ApplicationError("Handwriting ROI metadata could not be saved.") from error

        normalized.close()
        return result

    def _load_templates(self) -> dict[int, tuple[ROITemplate, ...]]:
        try:
            raw = json.loads(self.template_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ApplicationError(
                f"Could not load KADYSNET ROI templates from {self.template_path}."
            ) from error

        parts = raw.get("parts")
        if not isinstance(parts, dict):
            raise ApplicationError("KADYSNET ROI template configuration is invalid.")

        loaded: dict[int, tuple[ROITemplate, ...]] = {}
        for part_text, entries in parts.items():
            part_number = int(part_text)
            if not isinstance(entries, list):
                raise ApplicationError("KADYSNET ROI template entries must be lists.")
            templates: list[ROITemplate] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ApplicationError("KADYSNET ROI template entry is invalid.")
                box = NormalizedBox(
                    x=float(entry["x"]),
                    y=float(entry["y"]),
                    width=float(entry["width"]),
                    height=float(entry["height"]),
                )
                if not box.valid:
                    raise ApplicationError("A KADYSNET ROI template is outside the page.")
                templates.append(
                    ROITemplate(
                        prompt_id=str(entry["prompt_id"]),
                        question_id=str(entry["question_id"]),
                        expected_text=(
                            str(entry["expected_text"])
                            if entry.get("expected_text") is not None
                            else None
                        ),
                        normalized_box=box,
                    )
                )
            loaded[part_number] = tuple(templates)
        return loaded


def _normalize_orientation(image: Image.Image) -> tuple[Image.Image, str, float]:
    """Convert a page to RGB, rotate a landscape scan, and remove small deskew."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    orientation = "landscape" if width > height else "portrait"

    if orientation == "landscape" and height / width < 0.82:
        rgb = rgb.rotate(90, expand=True, fillcolor="white")
        width, height = rgb.size
        orientation = "portrait"

    array = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    skew = _estimate_page_skew(array)
    if abs(skew) >= 0.15:
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, skew, 1.0)
        deskewed = cv2.warpAffine(
            array,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        array = deskewed

    normalized = Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
    rgb.close()
    return normalized, orientation, round(float(skew), 2)


def _estimate_page_skew(image: np.ndarray) -> float:
    """Estimate small horizontal-page skew from line and table edges."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(80, int(min(image.shape[:2]) * 0.12)),
        minLineLength=max(40, int(min(image.shape[:2]) * 0.20)),
        maxLineGap=20,
    )
    if lines is None:
        return 0.0

    angles: list[float] = []
    for points in lines[:, 0]:
        x1, y1, x2, y2 = (int(value) for value in points)
        if x2 == x1:
            continue
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if abs(angle) <= 12:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def _roi_confidence(
    crop: Image.Image,
) -> tuple[float, bool, float, int]:
    """Estimate whether a fixed response crop contains enough ink for OCR."""
    array = cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    block_size = max(15, (min(gray.shape) // 12) | 1)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block_size,
        C=12,
    )

    height, width = binary.shape
    margin_x = max(3, int(width * 0.03))
    margin_y = max(3, int(height * 0.10))
    binary[:margin_y, :] = 0
    binary[max(0, height - margin_y):, :] = 0
    binary[:, :margin_x] = 0
    binary[:, max(0, width - margin_x):] = 0
    ink_pixels = int(np.count_nonzero(binary))
    total_pixels = max(1, binary.shape[0] * binary.shape[1])
    ink_ratio = ink_pixels / total_pixels

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    component_count = max(0, component_count - 1)

    if ink_ratio < 0.0015:
        confidence = 0.20
        uncertain = True
    elif ink_ratio > 0.42:
        confidence = 0.35
        uncertain = True
    elif component_count < 2:
        confidence = 0.45
        uncertain = True
    else:
        confidence = min(0.95, 0.55 + min(ink_ratio * 2.5, 0.25))
        uncertain = False
    return float(round(confidence, 3)), uncertain, float(round(ink_ratio, 6)), component_count
