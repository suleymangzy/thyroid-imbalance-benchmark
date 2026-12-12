"""Threshold selection, metrics and stratified paired bootstrap inference."""

from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from src.data_prep import SEED

METRICS = ("pr_auc", "roc_auc", "recall", "precision", "f1", "brier")


def metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> Dict[str, float]:
    predicted = probability >= threshold
    return {
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "brier": float(brier_score_loss(y, probability)),
    }


def select_threshold(y: np.ndarray, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if not len(thresholds):
        raise ValueError("Karar eşiği için kullanılabilir tahmin bulunamadı.")
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator != 0)
    # thresholds are ascending: the first maximum favors recall.
    return float(thresholds[np.argmax(f1)])


def stratified_indices(y: np.ndarray, n_bootstrap: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == value) for value in (0, 1)]
    if any(len(indices) == 0 for indices in classes):
        raise ValueError("Tabakalı bootstrap için iki sınıf da mevcut olmalı.")
    return np.concatenate([rng.choice(indices, size=(n_bootstrap, len(indices)), replace=True)
                           for indices in classes], axis=1)


def bootstrap_metrics(
    y: np.ndarray, probability: np.ndarray, threshold: float, indices: np.ndarray,
) -> Tuple[Dict[str, Tuple[float, float]], np.ndarray]:
    samples = np.empty((len(indices), len(METRICS)))
    for i, index in enumerate(indices):
        result = metrics(y[index], probability[index], threshold)
        samples[i] = [result[name] for name in METRICS]
    bounds = np.percentile(samples, [2.5, 97.5], axis=0)
    return {name: (float(bounds[0, i]), float(bounds[1, i]))
            for i, name in enumerate(METRICS)}, samples[:, 0]


def paired_bootstrap_p(first: Iterable[float], second: Iterable[float]) -> float:
    difference = np.asarray(first) - np.asarray(second)
    # Two-sided sign-tail bootstrap; add-one correction avoids zero estimates.
    lower = (np.count_nonzero(difference <= 0) + 1) / (len(difference) + 1)
    upper = (np.count_nonzero(difference >= 0) + 1) / (len(difference) + 1)
    return float(min(1.0, 2 * min(lower, upper)))
