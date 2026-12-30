"""Dependency-light classification, regression, ranking, and calibration metrics."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _binary_arrays(labels: Sequence[int], scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape or not len(y):
        raise ValueError("labels and scores must be non-empty arrays with equal length")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("binary labels must be 0/1 and scores must be finite")
    return y, s


def average_precision(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    y, s = _binary_arrays(labels, scores)
    positives = int(y.sum())
    if positives == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    ranked = y[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float((precision * ranked).sum() / positives)


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    y, s = _binary_arrays(labels, scores)
    pos_n = int(y.sum())
    neg_n = int(len(y) - pos_n)
    if not pos_n or not neg_n:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and s[order[j]] == s[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    rank_sum = float(ranks[y == 1].sum())
    return (rank_sum - pos_n * (pos_n + 1) / 2.0) / (pos_n * neg_n)


def binary_classification_metrics(labels: Sequence[int], scores: Sequence[float], *, threshold: float = 0.5,
                                  calibration_bins: int = 10) -> dict[str, Any]:
    y, p = _binary_arrays(labels, scores)
    p = np.clip(p, 0.0, 1.0)
    pred = (p >= threshold).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall) if precision is not None and recall is not None
          and precision + recall else (0.0 if precision == 0 or recall == 0 else None))
    ece = 0.0
    for lo in np.linspace(0.0, 1.0, calibration_bins + 1)[:-1]:
        hi = min(1.0, lo + 1.0 / calibration_bins)
        mask = ((p >= lo) & (p < hi if hi < 1.0 else p <= hi))
        if mask.any():
            ece += float(mask.mean() * abs(p[mask].mean() - y[mask].mean()))
    return {"n": len(y), "threshold": threshold, "accuracy": float(np.mean(pred == y)),
            "precision_incorrect": precision, "recall_incorrect": recall, "f1_incorrect": f1,
            "pr_auc_average_precision": average_precision(y, p), "roc_auc": roc_auc(y, p),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "brier_score": float(np.mean((p - y) ** 2)), "expected_calibration_error": ece,
            "calibration_bins": calibration_bins}


def multiclass_metrics(labels: Sequence[int], predicted: Sequence[int], class_count: int) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(predicted, dtype=np.int64)
    if y.shape != p.shape or not len(y):
        raise ValueError("labels and predictions must have equal non-empty length")
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    for truth, guess in zip(y, p):
        matrix[int(truth), int(guess)] += 1
    per_class = {}
    for index in range(class_count):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(index)] = {"precision": precision, "recall": recall, "f1": f1,
                                 "support": int(matrix[index, :].sum())}
    return {"n": len(y), "accuracy": float(np.mean(y == p)), "confusion_matrix": matrix.tolist(),
            "per_class": per_class}


def regression_metrics(target: Sequence[float], prediction: Sequence[float]) -> dict[str, Any]:
    y = np.asarray(target, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("regression arrays must be finite, equal, and non-empty")
    return {"n": len(y), "mae": float(np.mean(np.abs(y - p))), "mse": float(np.mean((y - p) ** 2))}


def top1_recommendation_accuracy(target: np.ndarray, prediction: np.ndarray, *, threshold: float = 0.0) -> dict[str, Any]:
    y, p = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or not len(y):
        raise ValueError("benefit target and prediction arrays must be non-empty, equal 2D arrays")
    target_max, prediction_max = y.max(axis=1), p.max(axis=1)
    target_choice = np.where(target_max > threshold, y.argmax(axis=1), -1)  # -1 denotes no enhancement
    predicted_choice = np.where(prediction_max > threshold, p.argmax(axis=1), -1)
    return {"n": len(y), "top1_recommendation_accuracy_including_none": float(np.mean(target_choice == predicted_choice)),
            "target_no_enhancement_rate": float(np.mean(target_choice == -1)),
            "predicted_no_enhancement_rate": float(np.mean(predicted_choice == -1)),
            "benefit_threshold": threshold, "mean_benefit_mae": float(np.mean(np.abs(y - p)))}


def recommendation_utility(target: np.ndarray, prediction: np.ndarray, *, threshold: float = 0.0) -> dict[str, Any]:
    """Single-operator realized proxy utility, allowing an explicit no-op choice."""
    y, p = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("benefit target and prediction arrays must be finite, non-empty, equal 2D arrays")
    best_idx = p.argmax(axis=1)
    choose_none = p[np.arange(len(p)), best_idx] <= float(threshold)
    selected = np.where(choose_none, -1, best_idx)
    realized = np.where(choose_none, 0.0, y[np.arange(len(y)), best_idx])
    oracle = np.maximum(0.0, y.max(axis=1))
    true_idx = y.argmax(axis=1)
    true_choice = np.where(y[np.arange(len(y)), true_idx] > 0.0, true_idx, -1)
    return {"n": len(y), "threshold": float(threshold),
            "selected_operator_or_none_accuracy": float(np.mean(selected == true_choice)),
            "mean_realized_selected_benefit": float(realized.mean()),
            "mean_oracle_benefit": float(oracle.mean()),
            "mean_regret_to_oracle": float((oracle - realized).mean()),
            "no_enhancement_rate": float(choose_none.mean()),
            "unhelpful_selection_rate": float(np.mean((~choose_none) & (realized <= 0.0))),
            "operator_selection_counts": {str(i): int(np.sum(selected == i)) for i in range(y.shape[1])} | {
                "none": int(np.sum(selected == -1))}}


def tune_recommendation_threshold(target: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """Tune only on a supplied validation set by maximizing mean realized utility."""
    y, p = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or not len(y):
        raise ValueError("benefit target and prediction arrays must be non-empty, equal 2D arrays")
    maxima = p.max(axis=1)
    candidates = np.unique(np.concatenate(([0.0], maxima[maxima > 0.0], [float(maxima.max(initial=0.0)) + 1e-8])))
    results = [(recommendation_utility(y, p, threshold=float(value)), float(value)) for value in candidates]
    best, threshold = max(results, key=lambda pair: (pair[0]["mean_realized_selected_benefit"], pair[1]))
    return {"selected_threshold": threshold, "selection_objective": "maximum_mean_realized_single_operator_benefit",
            "validation_utility": best, "candidate_threshold_count": len(candidates)}


def recall_at_k(labels: Sequence[int], scores: Sequence[float], k: int) -> dict[str, Any]:
    """Fraction of all incorrect claims found in the first k ranked claims."""
    y, s = _binary_arrays(labels, scores)
    positive_count = int(y.sum())
    k = max(0, min(int(k), len(y)))
    if positive_count == 0:
        return {"k": k, "incorrect_claims_found": 0, "incorrect_claims_total": 0,
                "recall_at_k": None}
    order = np.argsort(-s, kind="mergesort")[:k]
    found = int(y[order].sum())
    return {"k": k, "incorrect_claims_found": found, "incorrect_claims_total": positive_count,
            "recall_at_k": found / positive_count}


def ranking_metrics(labels: Sequence[int], scores: Sequence[float], *, budget_fractions=(0.01, 0.05, 0.10, 0.20)) -> dict[str, Any]:
    """Threshold-free retrieval metrics for claim inspection budgets."""
    y, s = _binary_arrays(labels, scores)
    budgets = {}
    for fraction in budget_fractions:
        k = min(len(y), max(1, int(np.ceil(len(y) * float(fraction)))))
        budgets[f"{float(fraction):.0%}"] = recall_at_k(y, s, k)
    return {"n": len(y), "incorrect_claims": int(y.sum()),
            "pr_auc_average_precision": average_precision(y, s), "roc_auc": roc_auc(y, s),
            "recall_at_inspection_budgets": budgets}

