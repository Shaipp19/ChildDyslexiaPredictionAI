"""Evidence-conservative analysis for one uploaded handwriting image."""

from __future__ import annotations

import re
import json
from pathlib import Path
from difflib import SequenceMatcher
from itertools import zip_longest
from typing import Any


SCORING_CONFIG_PATH = Path(__file__).resolve().parents[4] / "config" / "kadysnet_scoring.json"


def _load_scoring_config() -> dict[str, Any]:
    if not SCORING_CONFIG_PATH.is_file():
        return {
            "weights": {"accuracy": 40, "spacing": 20, "alignment": 15, "readability": 25},
            "thresholds": {"normal_min_inclusive": 75, "moderate_min_inclusive": 50},
        }
    with SCORING_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


REVERSAL_PAIRS = (
    ("b", "d"),
    ("d", "b"),
    ("p", "q"),
    ("q", "p"),
)


def analyze_handwriting_markers(
    *,
    raw_text: str,
    reference_text: str | None,
    line_metrics: list[dict[str, Any]],
    character_confidence: float | None = None,
) -> dict[str, Any]:
    """Build six conservative marker results from OCR/reference and image metrics."""
    reference = _normalize(reference_text)
    recognized = _normalize(raw_text)

    reference_operations = (
        list(SequenceMatcher(None, reference, recognized, autojunk=False).get_opcodes())
        if reference is not None
        else []
    )

    substitutions: list[dict[str, str]] = []
    insertions: list[dict[str, str]] = []
    deletions: list[dict[str, str]] = []
    reversal_candidates: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in reference_operations:
        expected = reference[i1:i2] if reference is not None else ""
        actual = recognized[j1:j2] if recognized is not None else ""
        if tag == "replace":
            substitutions.append({"expected": expected, "recognized": actual})
            if len(expected) == len(actual) == 1:
                if (expected.casefold(), actual.casefold()) in REVERSAL_PAIRS:
                    reversal_candidates.append(
                        {"expected": expected, "recognized": actual}
                    )
        elif tag == "insert":
            insertions.append({"recognized": actual})
        elif tag == "delete":
            deletions.append({"expected": expected})

    if reference is not None and recognized is not None:
        reference_words = reference.split()
        recognized_words = recognized.split()
        for expected_word, actual_word in zip_longest(
            reference_words,
            recognized_words,
            fillvalue="",
        ):
            if not expected_word or not actual_word:
                continue
            if (
                len(expected_word) == len(actual_word)
                and sorted(expected_word.casefold())
                == sorted(actual_word.casefold())
            ):
                differing = [
                    (expected_char, actual_char)
                    for expected_char, actual_char in zip(
                        expected_word.casefold(),
                        actual_word.casefold(),
                    )
                    if expected_char != actual_char
                ]
                for expected_char, actual_char in differing:
                    if (expected_char, actual_char) in REVERSAL_PAIRS:
                        reversal_candidates.append(
                            {
                                "expected": expected_char,
                                "recognized": actual_char,
                            }
                        )
            for word_tag, wi1, wi2, aj1, aj2 in SequenceMatcher(
                None,
                expected_word,
                actual_word,
                autojunk=False,
            ).get_opcodes():
                if word_tag != "replace":
                    continue
                expected_chars = expected_word[wi1:wi2]
                actual_chars = actual_word[aj1:aj2]
                substitutions.append(
                    {"expected": expected_chars, "recognized": actual_chars}
                )
                if len(expected_chars) == len(actual_chars) == 1:
                    if (expected_chars.casefold(), actual_chars.casefold()) in REVERSAL_PAIRS:
                        reversal_candidates.append(
                            {
                                "expected": expected_chars,
                                "recognized": actual_chars,
                            }
                        )

    letter_reversal = _reversal_marker(reference is not None, reversal_candidates)
    letter_substitution = _substitution_marker(
        reference is not None,
        substitutions,
    )
    letter_omission = _omission_marker(reference is not None, deletions)
    spacing = _spacing_marker(line_metrics)
    alignment = _alignment_marker(line_metrics)
    formation = _formation_marker(line_metrics)

    markers = [
        letter_reversal,
        letter_substitution,
        letter_omission,
        spacing,
        alignment,
        formation,
    ]
    return {
        "markers": markers,
        "reference_text": reference_text,
        "raw_extracted_text": raw_text,
        "raw_ocr_text": raw_text,
        "normalized_text": raw_text,
        "text_comparison": _character_word_comparison(
            raw_text,
            reference_text,
        ),
        "accuracy_evaluation": _accuracy_evaluation(
            reference is not None,
            reference,
            recognized,
        ),
        "prototype_score": calculate_prototype_score(
            raw_text=raw_text,
            reference_text=reference_text,
            line_metrics=line_metrics,
            character_confidence=character_confidence,
        ),
        "printed_text_warning": (
            "This input is being analyzed as handwriting. Printed or heavily "
            "printed content may affect segmentation and OCR; inspect the "
            "original image and evidence crops before interpretation."
        ),
        "limitations": [
            "No clinically validated marker detection or dyslexia diagnosis is claimed.",
            "TrOCR output is uncorrected and does not establish visual letter orientation.",
            "OCR/reference mismatches are highlighted but visual-letter confirmation requires evidence review.",
            "Spacing and alignment indicators are image-layout heuristics, not clinical measures.",
            "No approved rubric, weights, aggregation formula, or dyslexia probability is configured.",
        ],
    }


def _normalize(text: str | None) -> str | None:
    if text is None:
        return None
    normalized = " ".join(text.strip().lower().split())
    return normalized or None


def _reversal_marker(
    reference_supported: bool,
    candidates: list[dict[str, str]],
) -> dict[str, Any]:
    if not reference_supported:
        return {
            "marker_id": "letter_reversal",
            "title": "Letter reversal",
            "status": "Needs reference",
            "confidence": 0.35,
            "reference_supported": False,
            "observations": [
                "A reference text is unavailable, so possible b/d or p/q confusion cannot be verified."
            ],
        }
    if candidates:
        candidate_text = ", ".join(
            f"{item['expected']}→{item['recognized']}" for item in candidates
        )
        return {
            "marker_id": "letter_reversal",
            "title": "Letter reversal",
            "status": "Observed",
            "confidence": 0.68,
            "reference_supported": True,
            "observations": [
                f"Possible orientation confusion identified in reference/OCR alignment: {candidate_text}.",
                "This requires visual evidence review; OCR text alone is not sufficient.",
            ],
        }
    return {
        "marker_id": "letter_reversal",
        "title": "Letter reversal",
        "status": "Not observed",
        "confidence": 0.60,
        "reference_supported": True,
        "observations": [
            "No b/d or p/q reference/OCR reversal pattern was detected."
        ],
    }


def _substitution_marker(
    reference_supported: bool,
    substitutions: list[dict[str, str]],
) -> dict[str, Any]:
    if not reference_supported:
        return {
            "marker_id": "letter_substitution",
            "title": "Letter substitution",
            "status": "Needs reference",
            "confidence": 0.30,
            "reference_supported": False,
            "observations": [
                "Character substitutions cannot be confirmed without reference text."
            ],
        }
    if substitutions:
        sample = ", ".join(
            f"{item['expected']}→{item['recognized']}" for item in substitutions[:5]
        )
        return {
            "marker_id": "letter_substitution",
            "title": "Letter substitution",
            "status": "Observed",
            "confidence": 0.70,
            "reference_supported": True,
            "observations": [
                f"Reference/OCR character differences were found: {sample}.",
                "Inspect the corresponding handwriting crop before interpreting a substitution.",
            ],
        }
    return {
        "marker_id": "letter_substitution",
        "title": "Letter substitution",
        "status": "Not observed",
        "confidence": 0.60,
        "reference_supported": True,
        "observations": ["No reference/OCR substitution differences were detected."],
    }


def _omission_marker(
    reference_supported: bool,
    deletions: list[dict[str, str]],
) -> dict[str, Any]:
    if not reference_supported:
        return {
            "marker_id": "letter_omission",
            "title": "Letter omission",
            "status": "Needs reference",
            "confidence": 0.30,
            "reference_supported": False,
            "observations": [
                "Missing characters cannot be confirmed without reference text."
            ],
        }
    if deletions:
        sample = ", ".join(item["expected"] for item in deletions[:5])
        return {
            "marker_id": "letter_omission",
            "title": "Letter omission",
            "status": "Observed",
            "confidence": 0.65,
            "reference_supported": True,
            "observations": [
                f"Reference text contains text absent from the OCR alignment: {sample}.",
                "OCR omission and handwritten omission are not equivalent; visual review is required.",
            ],
        }
    return {
        "marker_id": "letter_omission",
        "title": "Letter omission",
        "status": "Not observed",
        "confidence": 0.60,
        "reference_supported": True,
        "observations": ["No reference-to-OCR deletion pattern was detected."],
    }


def _spacing_marker(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    variation = _mean_metric(metrics, "letter_gap_variation")
    if variation >= 0.55:
        return {
            "marker_id": "spacing_irregularity",
            "title": "Spacing irregularity",
            "status": "Observed",
            "confidence": min(0.85, 0.55 + variation * 0.25),
            "reference_supported": None,
            "observations": [
                f"Measured letter-gap variation across lines was {variation:.2f}.",
                "This is an image-layout observation, not a spelling error.",
            ],
        }
    if variation >= 0.35:
        return {
            "marker_id": "spacing_irregularity",
            "title": "Spacing irregularity",
            "status": "Needs evidence",
            "confidence": 0.45,
            "reference_supported": None,
            "observations": [
                "Letter-gap variation is moderate and requires visual confirmation."
            ],
        }
    return {
        "marker_id": "spacing_irregularity",
        "title": "Spacing irregularity",
        "status": "Not observed",
        "confidence": 0.55,
        "reference_supported": None,
        "observations": ["Measured letter-gap variation was within the configured heuristic range."],
    }


def _alignment_marker(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    baselines = [
        float(item["baseline_y"])
        for item in metrics
        if isinstance(item.get("baseline_y"), (float, int))
    ]
    if len(baselines) < 2:
        variation = 0.0
    else:
        variation = _coefficient_of_variation(baselines)
    if variation >= 0.18:
        return {
            "marker_id": "alignment_irregularity",
            "title": "Alignment irregularity",
            "status": "Observed",
            "confidence": min(0.85, 0.55 + variation),
            "reference_supported": None,
            "observations": [
                "Adjacent detected baselines showed irregular vertical progression."
            ],
        }
    if variation >= 0.08:
        return {
            "marker_id": "alignment_irregularity",
            "title": "Alignment irregularity",
            "status": "Needs evidence",
            "confidence": 0.45,
            "reference_supported": None,
            "observations": ["Baseline progression is moderately irregular; review the overlay."],
        }
    return {
        "marker_id": "alignment_irregularity",
        "title": "Alignment irregularity",
        "status": "Not observed",
        "confidence": 0.55,
        "reference_supported": None,
        "observations": ["Detected baselines were within the configured heuristic range."],
    }


def _formation_marker(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    variation = _mean_metric(metrics, "component_width_variation")
    if variation >= 0.55:
        return {
            "marker_id": "letter_formation",
            "title": "Letter formation and readability",
            "status": "Needs evidence",
            "confidence": min(0.80, 0.50 + variation * 0.25),
            "reference_supported": None,
            "observations": [
                f"Component-width variation was {variation:.2f}; legibility needs human review."
            ],
        }
    return {
        "marker_id": "letter_formation",
        "title": "Letter formation and readability",
        "status": "Not observed",
        "confidence": 0.55,
        "reference_supported": None,
        "observations": [
            "No high component-width variation was detected by the reproducible image heuristic."
        ],
    }


def _character_word_comparison(
    raw_text: str,
    reference_text: str | None,
) -> dict[str, Any]:
    """Align raw OCR and reference text without correcting or overwriting either."""
    if reference_text is None:
        return {
            "status": "reference_unavailable",
            "character_operations": [],
            "word_operations": [],
            "note": "No reference text was supplied; differences remain unverified.",
        }

    raw = raw_text.strip()
    reference = reference_text.strip()
    character_operations = _alignment_operations(reference, raw)
    word_operations = _word_operations(reference, raw)
    return {
        "status": "comparison_available",
        "character_operations": character_operations,
        "word_operations": word_operations,
        "note": "Raw OCR is compared directly with reference text; normalized text is not used.",
    }


def _alignment_operations(expected: str, observed: str) -> list[dict[str, Any]]:
    operations: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None,
        expected,
        observed,
        autojunk=False,
    ).get_opcodes():
        if tag == "equal":
            continue
        marker = {
            "equal": "match",
            "replace": "character_substitution",
            "insert": "character_insertion",
            "delete": "character_omission",
        }.get(tag, "difference")
        operations.append(
            {
                "operation": marker,
                "observed_text": observed[j1:j2],
                "reference_text": expected[i1:i2],
                "observed_start": j1,
                "observed_end": j2,
                "reference_start": i1,
                "reference_end": i2,
                "line_number": _offset_line_number(observed, j1),
                "evidence_crop_line": _offset_line_number(observed, j1),
            }
        )
    if len(expected) == len(observed):
        for index in range(len(expected) - 1):
            if (
                expected[index:index + 2] != observed[index:index + 2]
                and expected[index:index + 2]
                == observed[index:index + 2][::-1]
            ):
                operations.append(
                    {
                        "operation": "letter_transposition",
                        "observed_text": observed[index:index + 2],
                        "reference_text": expected[index:index + 2],
                        "observed_start": index,
                        "observed_end": index + 2,
                        "reference_start": index,
                        "reference_end": index + 2,
                        "line_number": _offset_line_number(observed, index),
                        "evidence_crop_line": _offset_line_number(observed, index),
                    }
                )
    return operations


def _word_operations(expected_text: str, observed_text: str) -> list[dict[str, Any]]:
    expected_words = expected_text.split()
    observed_words = observed_text.split()
    operations: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None,
        expected_words,
        observed_words,
        autojunk=False,
    ).get_opcodes():
        if tag == "equal":
            continue
        observed_start = _word_offset(observed_text, j1)
        observed_end = _word_offset(observed_text, j2, exclusive=True)
        reference_start = _word_offset(expected_text, i1)
        reference_end = _word_offset(expected_text, i2, exclusive=True)
        operations.append(
            {
                "operation": (
                    "word_substitution"
                    if tag == "replace"
                    else "word_insertion"
                    if tag == "insert"
                    else "word_omission"
                    if tag == "delete"
                    else "word_segment_difference"
                ),
                "observed_text": " ".join(observed_words[j1:j2]),
                "reference_text": " ".join(expected_words[i1:i2]),
                "observed_start": observed_start,
                "observed_end": observed_end,
                "reference_start": reference_start,
                "reference_end": reference_end,
                "line_number": _offset_line_number(observed_text, observed_start),
                "evidence_crop_line": _offset_line_number(observed_text, observed_start),
            }
        )
    return operations


def _word_offset(text: str, word_index: int, *, exclusive: bool = False) -> int:
    """Return the character offset for a whitespace-delimited word index."""
    matches = list(re.finditer(r"\S+", text))
    if word_index <= 0:
        return 0
    if not matches:
        return len(text)
    if exclusive:
        if word_index <= len(matches):
            return matches[min(word_index, len(matches)) - 1].end()
        return matches[-1].end()
    if word_index >= len(matches):
        return len(text)
    return matches[word_index].start()


def _offset_line_number(text: str, offset: int) -> int:
    """Map a character offset to a one-based newline line number."""
    if offset <= 0:
        return 1
    return text.count("\n", 0, max(0, offset)) + 1


def _accuracy_evaluation(
    reference_supported: bool,
    reference: str | None,
    recognized: str | None,
) -> dict[str, Any]:
    if not reference_supported or reference is None or recognized is None:
        return {
            "status": "needs_reference",
            "metric": None,
            "unit": None,
            "note": "Accuracy is unassessed because no reference text was supplied.",
        }
    ratio = SequenceMatcher(None, reference, recognized, autojunk=False).ratio()
    return {
        "status": "reference_comparison_available",
        "character_similarity": round(ratio, 4),
        "metric": "Character similarity",
        "unit": "ratio",
        "note": "Similarity is not clinical accuracy and is not converted to a risk score.",
    }


def _mean_metric(metrics: list[dict[str, Any]], key: str) -> float:
    values = [
        float(item[key])
        for item in metrics
        if isinstance(item.get(key), (float, int))
    ]
    return sum(values) / len(values) if values else 0.0


def _coefficient_of_variation(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return (variance ** 0.5) / abs(mean)


def _levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row_index, left_char in enumerate(left, start=1):
        current = [row_index]
        for column_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_index] + 1,
                    previous[column_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def calculate_prototype_score(
    *,
    raw_text: str,
    reference_text: str | None,
    line_metrics: list[dict[str, Any]],
    character_confidence: float | None = None,
) -> dict[str, Any]:
    """Calculate transparent four-component KADYSNET prototype scores."""
    config = _load_scoring_config()
    weights = config["weights"]

    if reference_text and reference_text.strip():
        reference = " ".join(reference_text.lower().split())
        reviewed = " ".join(raw_text.lower().split())
        char_distance = _levenshtein(reference, reviewed)
        char_denominator = max(1, len(reference))
        character_accuracy = max(0.0, 1.0 - char_distance / char_denominator)
        reference_words = reference.split()
        reviewed_words = reviewed.split()
        word_distance = _levenshtein(
            " ".join(reference_words),
            " ".join(reviewed_words),
        )
        word_accuracy = max(
            0.0,
            1.0 - word_distance / max(1, len(" ".join(reference_words))),
        )
        accuracy_score = round(100 * (0.70 * character_accuracy + 0.30 * word_accuracy), 1)
        accuracy_status = "Measured – reference text supplied"
        accuracy_detail = (
            f"Character accuracy {character_accuracy * 100:.1f}%; "
            f"word accuracy {word_accuracy * 100:.1f}%."
        )
        ocr_accuracy = {
            "status": "Measured – reference text supplied",
            "character_accuracy_percent": round(character_accuracy * 100, 1),
            "word_accuracy_percent": round(word_accuracy * 100, 1),
            "combined_accuracy_percent": round(
                100 * (0.70 * character_accuracy + 0.30 * word_accuracy),
                1,
            ),
            "method": "Character and word comparison with the optional reference paragraph.",
        }
    else:
        confidence = character_confidence if character_confidence is not None else 0.55
        width_variation = _mean_metric(line_metrics, "component_width_variation")
        gap_variation = _mean_metric(line_metrics, "letter_gap_variation")
        accuracy_score = round(
            max(
                0.0,
                min(
                    100.0,
                    (confidence * 70.0)
                    + ((1.0 - min(width_variation, 1.0)) * 20.0)
                    + ((1.0 - min(gap_variation, 1.0)) * 10.0),
                ),
            ),
            1,
        )
        accuracy_status = "Estimated – no reference text supplied"
        accuracy_detail = "Exploratory estimate only; not measured OCR accuracy."
        ocr_accuracy = {
            "status": "Estimated – no reference text supplied",
            "character_accuracy_percent": None,
            "word_accuracy_percent": None,
            "combined_accuracy_percent": (
                round(character_confidence * 100, 1)
                if character_confidence is not None
                else None
            ),
            "method": "Token-derived model confidence; not the same as ground-truth OCR accuracy.",
        }

    spacing_variation = _mean_metric(line_metrics, "letter_gap_variation")
    spacing_score = round(
        max(0.0, min(100.0, 100.0 - min(spacing_variation, 2.0) * 50.0)),
        1,
    )

    baselines = [
        float(item["baseline_y"])
        for item in line_metrics
        if isinstance(item.get("baseline_y"), (float, int))
    ]
    baseline_variation = _coefficient_of_variation(baselines) if len(baselines) >= 2 else 0.0
    alignment_score = round(
        max(0.0, min(100.0, 100.0 - baseline_variation * 100.0)),
        1,
    )

    width_variation = _mean_metric(line_metrics, "component_width_variation")
    if character_confidence is None:
        readability_score = round(
            max(0.0, min(100.0, 100.0 - width_variation * 70.0)),
            1,
        )
    else:
        readability_score = round(
            max(
                0.0,
                min(
                    100.0,
                    (character_confidence * 70.0)
                    + ((1.0 - min(width_variation, 1.0)) * 30.0),
                ),
            ),
            1,
        )

    total_weight = sum(float(value) for value in weights.values())
    if total_weight <= 0:
        total_weight = 100.0
    overall_score = (
        accuracy_score * float(weights["accuracy"] / total_weight)
        + spacing_score * float(weights["spacing"] / total_weight)
        + alignment_score * float(weights["alignment"] / total_weight)
        + readability_score * float(weights["readability"] / total_weight)
    )
    overall_score = round(overall_score, 1)
    category = classify_prototype_score(overall_score)

    return {
        "title": "Prototype Handwriting Screening Estimate",
        "overall_score": overall_score,
        "category": category,
        "weights": weights,
        "ocr_accuracy": ocr_accuracy,
        "accuracy": {
            "score": accuracy_score,
            "status": accuracy_status,
            "detail": accuracy_detail,
        },
        "spacing": {
            "score": spacing_score,
            "measured_variation": round(spacing_variation, 4),
            "detail": "Letter-gap coefficient of variation from detected line components.",
        },
        "alignment": {
            "score": alignment_score,
            "measured_variation": round(baseline_variation, 4),
            "detail": "Coefficient of variation across detected line baselines.",
        },
        "readability": {
            "score": readability_score,
            "measured_variation": round(width_variation, 4),
            "detail": "Component-width variation and OCR legibility estimate.",
        },
        "calculation": (
            f"(Accuracy {accuracy_score:.1f} x {weights['accuracy']}%) + "
            f"(Spacing {spacing_score:.1f} x {weights['spacing']}%) + "
            f"(Alignment {alignment_score:.1f} x {weights['alignment']}%) + "
            f"(Readability {readability_score:.1f} x {weights['readability']}%)"
        ),
        "disclaimer": (
            "This is an experimental research demonstration based on handwriting "
            "observations and a provisional scoring configuration. It is not a "
            "clinical diagnosis or validated dyslexia probability."
        ),
    }


def classify_prototype_score(score: float) -> str:
    if score > 75:
        return "Normal"
    if score >= 50:
        return "Moderate Risk"
    return "High Risk"
