"""Case-sensitive OCR metrics and character confusion analysis."""

import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

UNCERTAIN_CHARACTER_MARKER = "⟦?⟧"
ILLEGIBLE_WORD_MARKER = "⟦illegible⟧"

_AlignmentOperation: TypeAlias = tuple[str | None, str | None, str]


@dataclass(frozen=True)
class CharacterConfusion:
    """A reference-to-prediction character mismatch and its frequency."""

    reference_character: str
    predicted_character: str
    count: int


@dataclass(frozen=True)
class EvaluationMetrics:
    """Micro-averaged OCR metrics and edit counts for a set of text pairs."""

    character_error_rate: float | None
    word_error_rate: float | None
    exact_word_accuracy: float | None
    character_accuracy: float | None
    reference_character_count: int
    reference_word_count: int
    character_substitutions: int
    character_deletions: int
    character_insertions: int
    word_substitutions: int
    word_deletions: int
    word_insertions: int
    character_confusions: tuple[CharacterConfusion, ...]


def normalize_for_metrics(text: str) -> str:
    """Apply Unicode NFC and whitespace collapse, preserving case and punctuation."""
    normalized = unicodedata.normalize("NFC", text)
    return " ".join(normalized.split())


def evaluate_transcriptions(
    references: Sequence[str], predictions: Sequence[str]
) -> EvaluationMetrics:
    """Compare transcriptions using CER, WER, exact-word and character accuracy.

    Case and punctuation are significant. Words containing either explicit
    uncertainty marker are omitted from scoring. The markers are
    ``⟦?⟧`` for an uncertain character and ``⟦illegible⟧`` for an illegible word.
    """
    if len(references) != len(predictions):
        raise ValueError("references and predictions must contain the same number of items.")

    totals = Counter()
    confusions: Counter[tuple[str, str]] = Counter()

    for reference, prediction in zip(references, predictions, strict=True):
        reference_words = normalize_for_metrics(reference).split()
        prediction_words = normalize_for_metrics(prediction).split()
        word_alignment = _align_words(reference_words, prediction_words)
        known_reference_words = 0
        exact_words = 0
        word_substitutions = 0
        word_deletions = 0
        word_insertions = 0
        scored_reference_words: list[str] = []
        scored_prediction_words: list[str] = []

        for reference_word, prediction_word, operation in word_alignment:
            if operation == "uncertain":
                continue
            if reference_word is None:
                word_insertions += 1
                scored_prediction_words.append(prediction_word or "")
            elif prediction_word is None:
                known_reference_words += 1
                word_deletions += 1
                scored_reference_words.append(reference_word)
            else:
                known_reference_words += 1
                scored_reference_words.append(reference_word)
                scored_prediction_words.append(prediction_word)
                if operation == "equal":
                    exact_words += 1
                else:
                    word_substitutions += 1

        reference_characters = " ".join(scored_reference_words)
        prediction_characters = " ".join(scored_prediction_words)
        character_alignment = _align_characters(
            reference_characters, prediction_characters
        )
        character_substitutions = 0
        character_deletions = 0
        character_insertions = 0
        for reference_character, predicted_character, operation in character_alignment:
            if operation == "substitution":
                character_substitutions += 1
                confusions[(reference_character or "", predicted_character or "")] += 1
            elif operation == "deletion":
                character_deletions += 1
                confusions[(reference_character or "", "<DELETE>")] += 1
            elif operation == "insertion":
                character_insertions += 1
                confusions[("<INSERT>", predicted_character or "")] += 1

        totals["reference_characters"] += len(reference_characters)
        totals["reference_words"] += known_reference_words
        totals["exact_words"] += exact_words
        totals["word_substitutions"] += word_substitutions
        totals["word_deletions"] += word_deletions
        totals["word_insertions"] += word_insertions
        totals["character_substitutions"] += character_substitutions
        totals["character_deletions"] += character_deletions
        totals["character_insertions"] += character_insertions

    character_errors = (
        totals["character_substitutions"]
        + totals["character_deletions"]
        + totals["character_insertions"]
    )
    word_errors = (
        totals["word_substitutions"]
        + totals["word_deletions"]
        + totals["word_insertions"]
    )
    reference_characters = totals["reference_characters"]
    reference_words = totals["reference_words"]
    character_accuracy = (
        max(
            0.0,
            (
                reference_characters
                - totals["character_substitutions"]
                - totals["character_deletions"]
            )
            / reference_characters,
        )
        if reference_characters
        else None
    )

    return EvaluationMetrics(
        character_error_rate=(
            character_errors / reference_characters if reference_characters else None
        ),
        word_error_rate=word_errors / reference_words if reference_words else None,
        exact_word_accuracy=(
            totals["exact_words"] / reference_words if reference_words else None
        ),
        character_accuracy=character_accuracy,
        reference_character_count=reference_characters,
        reference_word_count=reference_words,
        character_substitutions=totals["character_substitutions"],
        character_deletions=totals["character_deletions"],
        character_insertions=totals["character_insertions"],
        word_substitutions=totals["word_substitutions"],
        word_deletions=totals["word_deletions"],
        word_insertions=totals["word_insertions"],
        character_confusions=tuple(
            CharacterConfusion(reference, prediction, count)
            for (reference, prediction), count in sorted(
                confusions.items(),
                key=lambda item: (-item[1], item[0][0], item[0][1]),
            )
        ),
    )


def _is_uncertain_word(word: str) -> bool:
    folded = word.casefold()
    return (
        UNCERTAIN_CHARACTER_MARKER in word
        or ILLEGIBLE_WORD_MARKER in folded
    )


def _align_words(
    reference: Sequence[str], prediction: Sequence[str]
) -> list[_AlignmentOperation]:
    """Levenshtein-align words; uncertain reference words are zero-cost wildcards."""
    rows = len(reference) + 1
    columns = len(prediction) + 1
    distances = [[0] * columns for _ in range(rows)]
    actions: list[list[str | None]] = [[None] * columns for _ in range(rows)]

    for row in range(rows - 1, -1, -1):
        for column in range(columns - 1, -1, -1):
            if row == len(reference) and column == len(prediction):
                continue
            options: list[tuple[int, int, str]] = []
            if row < len(reference) and _is_uncertain_word(reference[row]):
                if column < len(prediction):
                    options.append((distances[row + 1][column + 1], 0, "uncertain_match"))
                options.append((distances[row + 1][column], 1, "uncertain_skip"))
            else:
                if row < len(reference) and column < len(prediction):
                    cost = int(reference[row] != prediction[column])
                    options.append(
                        (distances[row + 1][column + 1] + cost, 0, "pair")
                    )
                if row < len(reference):
                    options.append((distances[row + 1][column] + 1, 1, "delete"))
                if column < len(prediction):
                    options.append((distances[row][column + 1] + 1, 2, "insert"))
            distances[row][column], _, actions[row][column] = min(options)

    alignment: list[_AlignmentOperation] = []
    row = column = 0
    while row < len(reference) or column < len(prediction):
        action = actions[row][column]
        if action in {"uncertain_match", "uncertain_skip"}:
            alignment.append(
                (
                    reference[row],
                    prediction[column] if action == "uncertain_match" else None,
                    "uncertain",
                )
            )
            row += 1
            if action == "uncertain_match":
                column += 1
        elif action == "pair":
            reference_word = reference[row]
            prediction_word = prediction[column]
            alignment.append(
                (
                    reference_word,
                    prediction_word,
                    "equal" if reference_word == prediction_word else "substitution",
                )
            )
            row += 1
            column += 1
        elif action == "delete":
            alignment.append((reference[row], None, "deletion"))
            row += 1
        elif action == "insert":
            alignment.append((None, prediction[column], "insertion"))
            column += 1
        else:
            raise RuntimeError("Word alignment could not be reconstructed.")
    return alignment


def _align_characters(
    reference: str, prediction: str
) -> list[_AlignmentOperation]:
    """Return one deterministic Levenshtein alignment for two normalized strings."""
    rows = len(reference) + 1
    columns = len(prediction) + 1
    distances = [[0] * columns for _ in range(rows)]
    actions: list[list[str | None]] = [[None] * columns for _ in range(rows)]

    for row in range(rows - 1, -1, -1):
        for column in range(columns - 1, -1, -1):
            if row == len(reference) and column == len(prediction):
                continue
            options: list[tuple[int, int, str]] = []
            if row < len(reference) and column < len(prediction):
                cost = int(reference[row] != prediction[column])
                options.append(
                    (
                        distances[row + 1][column + 1] + cost,
                        0,
                        "equal" if cost == 0 else "substitution",
                    )
                )
            if row < len(reference):
                options.append((distances[row + 1][column] + 1, 1, "deletion"))
            if column < len(prediction):
                options.append((distances[row][column + 1] + 1, 2, "insertion"))
            distances[row][column], _, actions[row][column] = min(options)

    alignment: list[_AlignmentOperation] = []
    row = column = 0
    while row < len(reference) or column < len(prediction):
        action = actions[row][column]
        if action in {"equal", "substitution"}:
            alignment.append((reference[row], prediction[column], action))
            row += 1
            column += 1
        elif action == "deletion":
            alignment.append((reference[row], None, action))
            row += 1
        elif action == "insertion":
            alignment.append((None, prediction[column], action))
            column += 1
        else:
            raise RuntimeError("Character alignment could not be reconstructed.")
    return alignment
