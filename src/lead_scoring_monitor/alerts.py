"""Turn a drift + performance report into alert / retrain decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lead_scoring_monitor.performance import PerformanceReport


# PSI above this is treated as significant drift worth retraining on.
DRIFT_PSI_THRESHOLD = 0.25
# Live AUC dropping this far below the registered baseline is a degradation.
AUC_DROP_THRESHOLD = 0.05

AlertLevel = Literal["ok", "warn", "page"]


@dataclass(frozen=True)
class MonitoringDecision:
    """The outcome of a monitoring run, ready to route to on-call / retraining."""

    level: AlertLevel
    retrain_recommended: bool
    reasons: tuple[str, ...]


def evaluate_alerts(
    feature_psi: dict[str, float],
    performance: PerformanceReport,
) -> MonitoringDecision:
    """Decide whether a monitoring run should alert and/or trigger a retrain.

    Args:
        feature_psi: PSI per feature name (see ``drift.population_stability_index``).
        performance: live-vs-baseline performance report (see ``performance.py``).

    Returns:
        A MonitoringDecision carrying the alert level, retrain flag, and reasons.
    """
    reasons: list[str] = []

    drifted = {
        name: psi for name, psi in feature_psi.items() if psi > DRIFT_PSI_THRESHOLD
    }
    for name, psi in drifted.items():
        reasons.append(f"feature '{name}' drifted (PSI={psi:.3f})")

    auc_degraded = -performance["auc_delta"] >= AUC_DROP_THRESHOLD
    if auc_degraded:
        reasons.append(
            f"live AUC {performance['live_auc']:.3f} is "
            f"{-performance['auc_delta']:.3f} below baseline "
            f"{performance['baseline_auc']:.3f}"
        )

    retrain_recommended = bool(drifted) or auc_degraded
    if auc_degraded:
        level: AlertLevel = "page"
    elif drifted:
        level = "warn"
    else:
        level = "ok"

    return MonitoringDecision(
        level=level,
        retrain_recommended=retrain_recommended,
        reasons=tuple(reasons),
    )
