import numpy as np
import pytest

from evaluation.evaluate import calculate_test_metrics


def test_test_metrics_return_macro_scores_and_confusion_matrix() -> None:
    labels = np.asarray([0, 0, 1, 1])
    probabilities = np.asarray([0.1, 0.8, 0.7, 0.9])

    metrics, matrix, report = calculate_test_metrics(labels, probabilities)

    assert metrics["accuracy"] == 0.75
    assert metrics["macro_f1"] == pytest.approx(0.7333333333)
    assert matrix.tolist() == [[1, 1], [0, 2]]
    assert "Defective (0)" in report
    assert "Defect-free (1)" in report


def test_test_metrics_reject_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        calculate_test_metrics(
            np.asarray([0, 1]),
            np.asarray([0.2, np.nan]),
        )
