"""Feature and prediction drift detection via population stability index."""

from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(
    baseline: pd.Series,
    live: pd.Series,
    bins: int = 10,
) -> float:
    """Population stability index (PSI) between a baseline and a live sample.

    PSI quantifies how far a live feature (or prediction) distribution has moved
    from the distribution the model was trained on. Rule of thumb: < 0.1 is
    stable, 0.1-0.25 is moderate drift, > 0.25 is significant drift.

    Args:
        baseline: reference sample (e.g. the training feature column).
        live: current production sample of the same quantity.
        bins: number of quantile buckets to compare across.

    Returns:
        The PSI as a non-negative float.
    """
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(baseline.quantile(quantiles).to_numpy())
    # Guard the outer edges so live values outside the baseline range still bin.
    edges[0], edges[-1] = -np.inf, np.inf

    baseline_pct = _bucket_share(baseline.to_numpy(), edges)
    live_pct = _bucket_share(live.to_numpy(), edges)

    # Floor the shares to avoid division-by-zero / log(0) on empty buckets.
    epsilon = 1e-6
    baseline_pct = np.clip(baseline_pct, epsilon, None)
    live_pct = np.clip(live_pct, epsilon, None)

    return float(np.sum((live_pct - baseline_pct) * np.log(live_pct / baseline_pct)))


def _bucket_share(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Fraction of ``values`` falling into each bucket defined by ``edges``."""
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    if total == 0:
        return np.zeros_like(counts, dtype=float)
    return counts / total
