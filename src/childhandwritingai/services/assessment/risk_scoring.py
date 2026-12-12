"""Threshold mapping for externally supplied research-rubric scores."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any


class RiskCategory(str, Enum):
    """Categories defined by the supplied exploratory research protocol."""

    NORMAL = "Normal"
    MODERATE_RISK = "Moderate Risk"
    HIGH_RISK = "High Risk"


@dataclass(frozen=True)
class RiskThresholds:
    """Configurable category cutoffs; this class does not calculate scores."""

    normal_min_exclusive: float = 75.0
    moderate_min_inclusive: float = 50.0

    def classify(self, score_percent: float | None) -> RiskCategory | None:
        """Map an already-scored percentage to a category, if one is supplied."""
        if score_percent is None:
            return None
        if (
            not math.isfinite(score_percent)
            or not 0 <= score_percent <= 100
        ):
            raise ValueError("Rubric score must be a finite percentage from 0 to 100.")
        if score_percent > self.normal_min_exclusive:
            return RiskCategory.NORMAL
        if score_percent >= self.moderate_min_inclusive:
            return RiskCategory.MODERATE_RISK
        return RiskCategory.HIGH_RISK

    def as_dict(self) -> dict[str, float]:
        """Return the configured score bands without implying a score exists."""
        return {
            "normal_min_exclusive": self.normal_min_exclusive,
            "moderate_min_inclusive": self.moderate_min_inclusive,
        }


DEFAULT_THRESHOLDS = RiskThresholds()


def classify_rubric_score(
    score_percent: float | None,
    thresholds: RiskThresholds = DEFAULT_THRESHOLDS,
) -> RiskCategory | None:
    """Classify a score supplied by a future approved rubric implementation."""
    return thresholds.classify(score_percent)


def unavailable_risk_estimate(
    thresholds: RiskThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Describe why this prototype currently has no numeric risk result."""
    return {
        "status": "unavailable",
        "score_percent": None,
        "category": None,
        "method": None,
        "version": None,
        "thresholds": thresholds.as_dict(),
        "reason": (
            "The approved protocol does not define criterion scales, weights, "
            "aggregation, missing-task handling, or rounding. No compatible "
            "trained risk-classification checkpoint was found."
        ),
        "clinical_status": "research prototype output; not a diagnosis",
    }
