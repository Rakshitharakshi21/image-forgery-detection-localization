"""Unit tests for src/metrics.py (hand-computed cases and sklearn parity)."""

import numpy as np
import pytest

from src.metrics import (
    _compute_metrics_numpy,
    _compute_metrics_sklearn,
    compute_metrics,
)


def test_perfect_predictions() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.05, 0.2, 0.8, 0.99])

    m = _compute_metrics_numpy(y_true, y_score, threshold=0.5)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["confusion_matrix"]["tn"] == 2
    assert m["confusion_matrix"]["fp"] == 0
    assert m["confusion_matrix"]["fn"] == 0
    assert m["confusion_matrix"]["tp"] == 2
    assert m["n_samples"] == 4


def test_all_wrong_predictions() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.9, 0.8, 0.2, 0.1])

    m = _compute_metrics_numpy(y_true, y_score, threshold=0.5)
    assert m["accuracy"] == pytest.approx(0.0)
    assert m["precision"] == pytest.approx(0.0)
    assert m["recall"] == pytest.approx(0.0)
    assert m["f1"] == pytest.approx(0.0)
    assert m["roc_auc"] == pytest.approx(0.0)
    assert m["confusion_matrix"]["tn"] == 0
    assert m["confusion_matrix"]["fp"] == 2
    assert m["confusion_matrix"]["fn"] == 2
    assert m["confusion_matrix"]["tp"] == 0


def test_mixed_known_metrics() -> None:
    # Threshold 0.5 -> y_pred = [0, 1, 1, 1, 0, 1]
    # y_true = [0, 0, 1, 1, 1, 0]
    # TN=1 (idx 0), FP=2 (idx 1, 5), FN=1 (idx 4), TP=2 (idx 2, 3)
    # acc = 3/6 = 0.5, prec = 2/4 = 0.5, rec = 2/3, f1 = 4/7
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_score = np.array([0.1, 0.6, 0.8, 0.9, 0.3, 0.7])

    m = _compute_metrics_numpy(y_true, y_score, threshold=0.5)
    assert m["confusion_matrix"]["tn"] == 1
    assert m["confusion_matrix"]["fp"] == 2
    assert m["confusion_matrix"]["fn"] == 1
    assert m["confusion_matrix"]["tp"] == 2
    assert m["accuracy"] == pytest.approx(3.0 / 6.0)
    assert m["precision"] == pytest.approx(2.0 / 4.0)
    assert m["recall"] == pytest.approx(2.0 / 3.0)
    assert m["f1"] == pytest.approx(4.0 / 7.0)
    # Pairs (neg, pos): scores neg=[0.1, 0.6, 0.7], pos=[0.3, 0.8, 0.9]
    # pos > neg counts: 0.3 beats 0.1 (1); 0.8 beats all 3 (3); 0.9 beats all 3 (3) -> 7/9
    assert m["roc_auc"] == pytest.approx(7.0 / 9.0, abs=1e-6)


def test_single_class_returns_none_auc() -> None:
    for val in (0, 1):
        y_true = np.full(5, val, dtype=int)
        y_score = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        m = compute_metrics(y_true, y_score, threshold=0.5)
        assert m["roc_auc"] is None
        assert m["n_samples"] == 5


def test_auc_ties() -> None:
    # All equal scores -> exact AUC = 0.5
    y_true_eq = np.array([0, 1, 0, 1])
    y_score_eq = np.array([0.5, 0.5, 0.5, 0.5])
    assert _compute_metrics_numpy(y_true_eq, y_score_eq)["roc_auc"] == pytest.approx(0.5, abs=1e-6)

    # Partial ties: neg=[0.2, 0.5], pos=[0.5, 0.8]
    # Ranks: 0.2->1, 0.5->2.5 (tie), 0.5->2.5 (tie), 0.8->4
    # pos rank sum = 2.5 + 4 = 6.5; U = 6.5 - 3 = 3.5; AUC = 3.5 / 4 = 0.875
    y_true_pt = np.array([0, 0, 1, 1])
    y_score_pt = np.array([0.2, 0.5, 0.5, 0.8])
    assert _compute_metrics_numpy(y_true_pt, y_score_pt)["roc_auc"] == pytest.approx(0.875, abs=1e-6)


def test_numpy_fallback_matches_sklearn() -> None:
    try:
        import sklearn.metrics  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"sklearn.metrics unavailable in this environment: {exc}")

    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=200)
    # Round scores to 1 decimal to introduce realistic ties
    y_score = np.round(rng.random(200), 1)

    m_np = _compute_metrics_numpy(y_true, y_score, threshold=0.5)
    m_sk = _compute_metrics_sklearn(y_true, y_score, threshold=0.5)

    assert m_np["metrics_backend"] == "numpy_fallback"
    assert m_sk["metrics_backend"] == "sklearn"
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert m_np[key] == pytest.approx(m_sk[key], abs=1e-6)
    assert m_np["confusion_matrix"] == m_sk["confusion_matrix"]
