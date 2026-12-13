"""Binary classification metrics shared by training and the ablation evaluation."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe(fn, *args, **kwargs) -> float | None:
    """Metric value, or None when undefined (e.g. ROC-AUC with one class present)."""
    try:
        v = float(fn(*args, **kwargs))
    except ValueError:
        return None
    return None if math.isnan(v) else v


def binary_metrics(labels: Sequence[int], probs: Sequence[float], threshold: float = 0.5) -> dict:
    """Accuracy, precision, recall, F1, balanced accuracy, ROC-AUC, PR-AUC and the
    confusion matrix for P(fake) scores. Positive class = fake (1)."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)) if len(y) else None,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": _safe(balanced_accuracy_score, y, pred) if both else None,
        "roc_auc": _safe(roc_auc_score, y, p) if both else None,
        "pr_auc": _safe(average_precision_score, y, p) if both else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": threshold,
    }


def bootstrap_ci(labels: Sequence[int], probs: Sequence[float], metrics: Sequence[str] = ("accuracy", "f1", "roc_auc"),
                 n_boot: int = 1000, threshold: float = 0.5, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs over videos. Class-dependent metrics (everything
    except accuracy) are only computed on resamples containing both classes -
    otherwise F1/recall would be scored 0 by convention and bias the interval.
    Returns None bounds if too few valid resamples remain."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot if len(y) > 1 else 0):
        idx = rng.integers(0, len(y), len(y))
        m = binary_metrics(y[idx], p[idx], threshold)
        both = len(np.unique(y[idx])) == 2
        for k in metrics:
            if m.get(k) is not None and (both or k == "accuracy"):
                draws[k].append(m[k])
    out = {}
    for k, vals in draws.items():
        if len(vals) < max(10, n_boot // 10):
            out[k] = {"low": None, "high": None, "n_valid": len(vals)}
        else:
            lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            out[k] = {"low": round(float(lo), 4), "high": round(float(hi), 4), "n_valid": len(vals)}
    return out


class EarlyStopping:
    """Track the best value of a monitored metric; ``step`` returns True when it
    improved (save a checkpoint) and sets ``should_stop`` after ``patience``
    epochs without improvement."""

    def __init__(self, patience: int, mode: str = "max", min_delta: float = 0.0):
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")
        self.patience, self.mode, self.min_delta = patience, mode, min_delta
        self.best: float | None = None
        self.best_epoch = -1
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float | None, epoch: int) -> bool:
        if value is None:  # undefined metric (e.g. AUC on a one-class val set) never counts as improvement
            improved = self.best is None
            value = -math.inf if self.mode == "max" else math.inf
        elif self.best is None:
            improved = True
        elif self.mode == "max":
            improved = value > self.best + self.min_delta
        else:
            improved = value < self.best - self.min_delta
        if improved:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
        else:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience
        return improved
