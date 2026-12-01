"""Metrics suited to imbalanced binary classification, plus the business cost model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

THRESHOLD_FREE = ("roc_auc", "pr_auc", "brier", "log_loss")
THRESHOLD_BASED = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "f2",
    "balanced_accuracy",
    "g_mean",
    "mcc",
)
ALL_METRICS = THRESHOLD_FREE + THRESHOLD_BASED


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    return tp, fp, fn, tn


def _div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0


def threshold_metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> dict[str, float]:
    n = tp + fp + fn + tn
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    f1 = _div(2 * precision * recall, precision + recall)
    f2 = _div(5 * precision * recall, 4 * precision + recall)
    denom = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = _div(tp * tn - fp * fn, denom)
    return {
        "accuracy": _div(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "f2": f2,
        "balanced_accuracy": 0.5 * (recall + specificity),
        "g_mean": float(np.sqrt(recall * specificity)),
        "mcc": mcc,
    }


def compute_metrics(
    y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """All metrics for one set of predicted default probabilities."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.clip(np.asarray(proba, dtype=float), 1e-7, 1 - 1e-7)
    out: dict[str, float] = {}
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, proba))
        out["pr_auc"] = float(average_precision_score(y_true, proba))
    else:  # single-class fold (e.g. one LOOCV sample) - ranking metrics undefined
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan
    out["brier"] = float(brier_score_loss(y_true, proba))
    out["log_loss"] = float(log_loss(y_true, proba, labels=[0, 1]))
    out.update(threshold_metrics_from_counts(*confusion_counts(y_true, proba >= threshold)))
    return out


# --------------------------------------------------------------------------- costs


@dataclass(frozen=True)
class CostModel:
    """Average dollar cost of each error type, estimated from development data.

    * False negative (approve a loan that defaults): average realised principal
      loss on defaulted loans, ``funded_amnt - total_pymnt`` (``total_pymnt``
      already includes post-charge-off recoveries).
    * False positive (decline a loan that would have been repaid): the net
      income forgone on a good loan, ``total_pymnt - funded_amnt``.

    These outcome fields are used only to *price* errors, never as features.
    """

    fn_cost: float
    fp_cost: float

    @property
    def ratio(self) -> float:
        return self.fn_cost / self.fp_cost

    @classmethod
    def from_outcomes(cls, y: np.ndarray, funded: np.ndarray, total_pymnt: np.ndarray) -> "CostModel":
        y = np.asarray(y).astype(bool)
        net = np.asarray(total_pymnt, float) - np.asarray(funded, float)
        loss = np.clip(-net[y], 0, None)
        profit = np.clip(net[~y], 0, None)
        return cls(fn_cost=float(loss.mean()), fp_cost=float(profit.mean()))

    def expected_cost(self, y_true: np.ndarray, proba: np.ndarray, threshold: float) -> float:
        tp, fp, fn, tn = confusion_counts(y_true, np.asarray(proba) >= threshold)
        return (fn * self.fn_cost + fp * self.fp_cost) / max(len(y_true), 1)

    def bayes_threshold(self) -> float:
        """Cost-optimal cut-off for *calibrated* probabilities: c_FP / (c_FP + c_FN)."""
        return self.fp_cost / (self.fp_cost + self.fn_cost)


def threshold_sweep(
    y_true: np.ndarray,
    proba: np.ndarray,
    thresholds: np.ndarray | None = None,
    cost: CostModel | None = None,
) -> "dict[str, np.ndarray]":
    """Precision / recall / F1 / cost across cut-offs (vectorised via sorting)."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    y_true = np.asarray(y_true).astype(bool)
    proba = np.asarray(proba, float)
    order = np.sort(proba)
    pos_sorted = np.sort(proba[y_true])
    # predicted positive  <=> proba >= t
    n_pos = y_true.sum()
    n_neg = (~y_true).sum()
    pred_pos = len(proba) - np.searchsorted(order, thresholds, side="left")
    tp = n_pos - np.searchsorted(pos_sorted, thresholds, side="left")
    fp = pred_pos - tp
    fn = n_pos - tp
    tn = n_neg - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_pos > 0, tp / pred_pos, np.nan)
        recall = tp / n_pos
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0)
    out = {
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f1": np.nan_to_num(f1),
        "fpr": fp / n_neg,
        "approval_rate": 1 - pred_pos / len(proba),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    if cost is not None:
        out["cost_per_loan"] = (fn * cost.fn_cost + fp * cost.fp_cost) / len(proba)
    return out


MetricFn = Callable[[np.ndarray, np.ndarray], float]


def metric_functions(threshold: float, cost: CostModel | None = None) -> Mapping[str, MetricFn]:
    """Scalar metric callables ``f(y, proba)`` used by the bootstrap CI code."""

    def thr(name: str) -> MetricFn:
        return lambda y, p: threshold_metrics_from_counts(*confusion_counts(y, p >= threshold))[name]

    fns: dict[str, MetricFn] = {
        "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
        "pr_auc": lambda y, p: float(average_precision_score(y, p)),
        "brier": lambda y, p: float(brier_score_loss(y, p)),
    }
    for name in THRESHOLD_BASED:
        fns[name] = thr(name)
    fns["log_loss"] = lambda y, p: float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))
    if cost is not None:
        fns["cost_per_loan_usd"] = lambda y, p: cost.expected_cost(y, p, threshold)
    return fns
