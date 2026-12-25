"""Resilient binary classification metrics (sklearn with pure-NumPy fallback)."""

from typing import Any

import numpy as np


def _roc_auc_rank_sum(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute ROC-AUC using the Mann-Whitney U rank-sum method with average tie ranks."""
    pos_mask = y_true == 1
    n_pos = int(np.count_nonzero(pos_mask))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    # Sort scores ascending and assign 1-based average ranks for equal scores
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    n = len(sorted_scores)
    sorted_ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        # Average 1-based rank across indices i..j inclusive
        avg_rank = 0.5 * (i + j) + 1.0
        sorted_ranks[i : j + 1] = avg_rank
        i = j + 1

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks

    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _compute_metrics_numpy(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Pure-NumPy implementation matching sklearn binary metrics (pos_label=1, zero_division=0)."""
    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    y_p = (y_s > threshold).astype(int)

    tn = int(np.count_nonzero((y_t == 0) & (y_p == 0)))
    fp = int(np.count_nonzero((y_t == 0) & (y_p == 1)))
    fn = int(np.count_nonzero((y_t == 1) & (y_p == 0)))
    tp = int(np.count_nonzero((y_t == 1) & (y_p == 1)))

    n_samples = len(y_t)
    accuracy = float((tp + tn) / n_samples) if n_samples > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float((2.0 * precision * recall) / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    roc_auc = _roc_auc_rank_sum(y_t, y_s)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "n_samples": int(n_samples),
        "metrics_backend": "numpy_fallback",
    }


def _compute_metrics_sklearn(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary metrics with sklearn.metrics (pos_label=1, zero_division=0)."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    y_p = (y_s > threshold).astype(int)

    n_samples = len(y_t)
    accuracy = float(accuracy_score(y_t, y_p)) if n_samples > 0 else 0.0
    precision = float(precision_score(y_t, y_p, pos_label=1, zero_division=0)) if n_samples > 0 else 0.0
    recall = float(recall_score(y_t, y_p, pos_label=1, zero_division=0)) if n_samples > 0 else 0.0
    f1 = float(f1_score(y_t, y_p, pos_label=1, zero_division=0)) if n_samples > 0 else 0.0

    if len(np.unique(y_t)) == 2:
        roc_auc: float | None = float(roc_auc_score(y_t, y_s))
    else:
        roc_auc = None

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "n_samples": int(n_samples),
        "metrics_backend": "sklearn",
    }


def compute_metrics(
    y_true: Any,
    y_score: Any,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics, falling back to pure NumPy if sklearn cannot import."""
    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if len(y_t) != len(y_s):
        raise ValueError(f"Length mismatch: y_true ({len(y_t)}) vs y_score ({len(y_s)})")

    try:
        return _compute_metrics_sklearn(y_t, y_s, threshold=threshold)
    except ImportError:
        return _compute_metrics_numpy(y_t, y_s, threshold=threshold)
