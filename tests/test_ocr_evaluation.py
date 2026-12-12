"""Tests for known OCR evaluation cases and annotation uncertainty markers."""

import pytest

from childhandwritingai.services.ocr.evaluation import evaluate_transcriptions


def test_metrics_calculate_known_word_and_character_errors() -> None:
    """A single letter substitution produces the expected aggregate metrics."""
    metrics = evaluate_transcriptions(["cat sat"], ["cat set"])

    assert metrics.character_error_rate == pytest.approx(1 / 7)
    assert metrics.word_error_rate == pytest.approx(1 / 2)
    assert metrics.exact_word_accuracy == pytest.approx(1 / 2)
    assert metrics.character_accuracy == pytest.approx(6 / 7)
    assert metrics.character_substitutions == 1
    assert metrics.word_substitutions == 1
    assert [
        (item.reference_character, item.predicted_character, item.count)
        for item in metrics.character_confusions
    ] == [("a", "e", 1)]


def test_metrics_preserve_case_and_punctuation() -> None:
    """Capitalization and punctuation differences count as recognition errors."""
    metrics = evaluate_transcriptions(["Fox."], ["fox"])

    assert metrics.character_error_rate == pytest.approx(2 / 4)
    assert metrics.word_error_rate == 1.0
    assert metrics.exact_word_accuracy == 0.0


def test_metrics_count_insertions_deletions_and_empty_references() -> None:
    """Insertions and deletions affect error rates but not char accuracy equally."""
    insertion = evaluate_transcriptions(["cat"], ["cat fox"])
    assert insertion.character_error_rate == pytest.approx(4 / 3)
    assert insertion.word_error_rate == 1.0
    assert insertion.exact_word_accuracy == 1.0
    assert insertion.character_accuracy == 1.0
    assert insertion.word_insertions == 1

    deletion = evaluate_transcriptions(["cat fox"], ["cat"])
    assert deletion.character_error_rate == pytest.approx(4 / 7)
    assert deletion.word_error_rate == pytest.approx(1 / 2)
    assert deletion.exact_word_accuracy == pytest.approx(1 / 2)
    assert deletion.character_accuracy == pytest.approx(3 / 7)
    assert deletion.word_deletions == 1

    empty_reference = evaluate_transcriptions([""], ["unscored"])
    assert empty_reference.character_error_rate is None
    assert empty_reference.word_error_rate is None
    assert empty_reference.exact_word_accuracy is None
    assert empty_reference.character_accuracy is None


def test_uncertain_reference_words_are_excluded_from_all_metrics() -> None:
    """Explicit illegibility markers do not score the guessed OCR word."""
    metrics = evaluate_transcriptions(
        ["cat ⟦illegible⟧ dog"],
        ["cat fox dog"],
    )

    assert metrics.character_error_rate == 0.0
    assert metrics.word_error_rate == 0.0
    assert metrics.exact_word_accuracy == 1.0
    assert metrics.reference_word_count == 2
    assert metrics.reference_character_count == len("cat dog")


def test_uncertain_character_word_is_excluded_and_length_mismatch_rejected() -> None:
    """Uncertain-character markup is explicit, and pairs cannot be truncated."""
    metrics = evaluate_transcriptions(["cat c⟦?⟧t dog"], ["cat cart dog"])

    assert metrics.word_error_rate == 0.0
    assert metrics.reference_word_count == 2
    with pytest.raises(ValueError, match="same number"):
        evaluate_transcriptions(["one"], [])
