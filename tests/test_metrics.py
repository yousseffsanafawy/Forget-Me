"""Sprint 2.4 - metric checks on hand-made arrays."""

from __future__ import annotations

import numpy as np

from forget_me.evaluation.classification import reject_threshold, target_outcome_shares


def test_reject_threshold_is_fifth_percentile_of_max_softmax() -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.9, 0.05, 0.05]])
    expected = np.percentile(probabilities.max(axis=1), 5)
    assert reject_threshold(probabilities) == expected


def test_target_outcome_shares_on_handmade_example() -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.9, 0.05, 0.05]])
    shares = target_outcome_shares(probabilities, target_class=0, threshold=0.5)
    assert shares == {"recognized": 0.5, "unknown": 0.0, "other": 0.5, "n": 4}


def test_target_outcome_unknown_below_threshold() -> None:
    probabilities = np.array([[0.4, 0.3, 0.3], [0.8, 0.1, 0.1]])
    shares = target_outcome_shares(probabilities, target_class=0, threshold=0.5)
    assert shares["unknown"] == 0.5
    assert shares["recognized"] == 0.5
