"""Smoke tests for the Lead Scoring monitoring job."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lead_scoring_monitor.drift import population_stability_index
from lead_scoring_monitor.alerts import evaluate_alerts
from lead_scoring_monitor.performance import PerformanceReport


def test_psi_is_near_zero_for_same_distribution() -> None:
    rng = np.random.default_rng(seed=0)
    sample = pd.Series(rng.normal(0, 1, 5000))
    other = pd.Series(rng.normal(0, 1, 5000))
    assert population_stability_index(sample, other) < 0.1


def test_psi_detects_a_shifted_distribution() -> None:
    rng = np.random.default_rng(seed=0)
    baseline = pd.Series(rng.normal(0, 1, 5000))
    shifted = pd.Series(rng.normal(3, 1, 5000))
    assert population_stability_index(baseline, shifted) > 0.25


def test_alerts_page_on_auc_degradation() -> None:
    report = PerformanceReport(
        live_auc=0.70,
        baseline_auc=0.82,
        auc_delta=-0.12,
        live_precision_at_top_decile=0.4,
    )
    decision = evaluate_alerts(feature_psi={"page_views": 0.02}, performance=report)
    assert decision.level == "page"
    assert decision.retrain_recommended is True


def test_alerts_ok_when_stable() -> None:
    report = PerformanceReport(
        live_auc=0.83,
        baseline_auc=0.82,
        auc_delta=0.01,
        live_precision_at_top_decile=0.6,
    )
    decision = evaluate_alerts(feature_psi={"page_views": 0.03}, performance=report)
    assert decision.level == "ok"
    assert decision.retrain_recommended is False
