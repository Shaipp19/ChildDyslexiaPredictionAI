"""Conservative document classification and exact reference-prompt matching."""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from childhandwritingai.services.documents.pdf_processor import PDFPage


@dataclass(frozen=True)
class PageClassification:
    """Reference match details for a single processed PDF page."""

    page_number: int
    task_type: str | None
    prompt_id: str | None
    reference_text: str | None
    reference_match_status: str


@dataclass(frozen=True)
class PDFClassification:
    """Overall PDF type plus page-specific reference matches."""

    input_type: str
    reference_match_status: str
    pages: tuple[PageClassification, ...]


def classify_pdf_document(
    pages: Sequence[PDFPage],
    active_catalogue: Mapping[str, object] | None,
    *,
    has_mixed_content: bool,
) -> PDFClassification:
    """Classify a PDF without fuzzy or implicit assessment-template matching."""
    prompts = (
        active_catalogue.get("prompts", [])
        if active_catalogue is not None
        else []
    )
    classifications: list[PageClassification] = []
    for page in pages:
        if active_catalogue is None:
            classifications.append(
                PageClassification(
                    page_number=page.page_number,
                    task_type=None,
                    prompt_id=None,
                    reference_text=None,
                    reference_match_status="no_active_reference",
                )
            )
            continue

        matching_prompts = _matching_prompts(page, prompts)
        if len(matching_prompts) == 1:
            prompt = matching_prompts[0]
            classifications.append(
                PageClassification(
                    page_number=page.page_number,
                    task_type=str(prompt["task_type"]),
                    prompt_id=str(prompt["prompt_id"]),
                    reference_text=str(prompt["expected_text"]),
                    reference_match_status="matched",
                )
            )
        else:
            classifications.append(
                PageClassification(
                    page_number=page.page_number,
                    task_type=None,
                    prompt_id=None,
                    reference_text=None,
                    reference_match_status=(
                        "ambiguous" if len(matching_prompts) > 1 else "unmatched"
                    ),
                )
            )

    if has_mixed_content:
        input_type = "mixed_content_pdf"
    elif any(page.reference_match_status == "matched" for page in classifications):
        input_type = "assessment_pdf"
    else:
        input_type = "general_pdf"

    if active_catalogue is None:
        overall_match = "no_active_reference"
    elif any(page.reference_match_status == "matched" for page in classifications):
        overall_match = "matched"
    elif any(page.reference_match_status == "ambiguous" for page in classifications):
        overall_match = "ambiguous"
    else:
        overall_match = "unmatched"

    return PDFClassification(
        input_type=input_type,
        reference_match_status=overall_match,
        pages=tuple(classifications),
    )


def _matching_prompts(
    page: PDFPage, prompts: object
) -> list[Mapping[str, object]]:
    """Select only prompts whose full normalized text equals extracted text."""
    if not isinstance(prompts, list):
        return []
    page_texts = {_normalize(page.extracted_text)}
    page_texts.update(_normalize(block) for block in page.text_blocks)
    page_texts.discard("")
    matches: list[Mapping[str, object]] = []
    for prompt in prompts:
        if not isinstance(prompt, Mapping):
            continue
        expected = prompt.get("expected_text")
        if (
            isinstance(expected, str)
            and _normalize(expected) in page_texts
            and isinstance(prompt.get("prompt_id"), str)
            and isinstance(prompt.get("task_type"), str)
        ):
            matches.append(prompt)
    return matches


def _normalize(text: str) -> str:
    """Normalize whitespace and Unicode for exact textual comparison only."""
    compatible = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", compatible).strip()
