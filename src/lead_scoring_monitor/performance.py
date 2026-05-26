"""Compute live model performance on matured leads against the training baseline."""

from __future__ import annotations

from typing import TypedDict

import pandas as pd
from sklearn.metrics import precision_score, roc_auc_score


class PerformanceReport(TypedDict):
    live_auc: float
    baseline_auc: float
    auc_delta: float
    live_precision_at_top_decile: float


def live_performance(
    predicted_probabilities: pd.Series,
    realised_outcomes: pd.Series,
    baseline_auc: float,
    decile_cutoff: float = 0.9,
) -> PerformanceReport:
    """Score live predictions against realised 30-day outcomes.

    Mirrors the metrics computed at training time (see lead-scoring-model's
    ``evaluate.py``) so the live AUC is directly comparable to the baseline the
    model was registered with.

    Args:
        predicted_probabilities: conversion probabilities served by lead-scoring-api.
        realised_outcomes: realised 30-day conversion labels (1 = converted).
        baseline_auc: holdout AUC the live model was registered with.
        decile_cutoff: quantile defining the operational "top decile" cohort.

    Returns:
        A report with live AUC, the baseline, their delta, and top-decile precision.
    """
    live_auc = float(roc_auc_score(realised_outcomes, predicted_probabilities))
    threshold = predicted_probabilities.quantile(decile_cutoff)
    predicted_positive = predicted_probabilities >= threshold

    return PerformanceReport(
        live_auc=live_auc,
        baseline_auc=baseline_auc,
        auc_delta=live_auc - baseline_auc,
        live_precision_at_top_decile=float(
            precision_score(realised_outcomes, predicted_positive)
        ),
    )
