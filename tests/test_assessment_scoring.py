"""Tests for the documented threshold mapping without score generation."""

import pytest

from childhandwritingai.services.assessment.risk_scoring import (
    RiskCategory,
    classify_rubric_score,
)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (75.01, RiskCategory.NORMAL),
        (75, RiskCategory.MODERATE_RISK),
        (50, RiskCategory.MODERATE_RISK),
        (49.99, RiskCategory.HIGH_RISK),
    ],
)
def test_classifies_only_a_supplied_rubric_score(
    score: float, expected: RiskCategory
) -> None:
    """Thresholds classify an external score; they do not create one."""
    assert classify_rubric_score(score) == expected


@pytest.mark.parametrize("score", [-0.01, 100.01, float("nan"), float("inf")])
def test_rejects_scores_outside_the_defined_percentage_scale(score: float) -> None:
    """Invalid or non-finite score inputs are not silently classified."""
    with pytest.raises(ValueError):
        classify_rubric_score(score)


def test_missing_score_has_no_risk_category() -> None:
    """No risk category is returned while the scoring rubric is undefined."""
    assert classify_rubric_score(None) is None
