"""Page classification for the fixed six-section KADYSNET booklet."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassifiedPage:
    """A reviewed or OCR-derived page section classification."""

    part_number: int | None
    task_type: str | None
    task_title: str | None
    confidence: float
    source: str

    @property
    def is_unknown(self) -> bool:
        """Return whether no supported section was identified."""
        return self.part_number is None


_PART_HEADER = re.compile(
    r"(?im)\bpart\s*(?P<part>\d+)\s*[.\-\u2010-\u2015:]\s*"
    r"(?P<title>[^\r\n]+)",
)
_OCR_PART_SIX = re.compile(
    r"(?im)\bpart\s*(?:6|g)\b[\s.:-]*(?P<title>independent\s+writing)",
)
_SECTION_TYPES = {
    "word copying": "word_copying",
    "word dictation": "word_dictation",
    "sentence copying": "sentence_copying",
    "sentence dictation": "sentence_dictation",
    "paragraph copying": "paragraph_copying",
    "independent writing": "independent_writing",
}
_SECTION_TITLES = {
    1: "Word Copying",
    2: "Word Dictation",
    3: "Sentence Copying",
    4: "Sentence Dictation",
    5: "Paragraph Copying",
    6: "Independent Writing",
}


class PageClassifier:
    """Classify a page only from extracted text or an observed printed heading."""

    def classify(
        self,
        *,
        page_number: int,
        embedded_text: str = "",
        ocr_heading: str = "",
    ) -> ClassifiedPage:
        """Identify Parts 1–6 without inferring from a scan's page number."""
        del page_number
        for text, source, confidence in (
            (embedded_text, "embedded_text", 1.0),
            (ocr_heading, "heading_ocr", 0.85),
        ):
            classified = self._parse(text, source, confidence)
            if classified is not None:
                return classified
        return ClassifiedPage(
            part_number=None,
            task_type=None,
            task_title=None,
            confidence=0.0,
            source="unknown",
        )

    @staticmethod
    def _parse(
        text: str,
        source: str,
        confidence: float,
    ) -> ClassifiedPage | None:
        if not text.strip():
            return None

        match = _PART_HEADER.search(text)
        if match is None:
            match = _OCR_PART_SIX.search(text)
            if match is not None:
                part_number = 6
                title = "Independent Writing"
            else:
                return None
        else:
            part_number = int(match.group("part"))
            title = match.group("title").strip()

        if part_number not in _SECTION_TITLES:
            return None
        normalized_title = re.sub(r"\s+", " ", title.casefold()).strip()
        normalized_title = normalized_title.rstrip(".,:")
        task_type = _SECTION_TYPES.get(normalized_title)
        if task_type is None:
            expected = _SECTION_TITLES[part_number].casefold()
            if normalized_title not in {expected, expected.replace(" ", "")}:
                return None
            task_type = _SECTION_TYPES[expected]
        return ClassifiedPage(
            part_number=part_number,
            task_type=task_type,
            task_title=_SECTION_TITLES[part_number],
            confidence=confidence,
            source=source,
        )
