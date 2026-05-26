"""Entry point for the daily Lead Scoring monitoring job.

Usage:
    python scripts/run_monitoring.py --config configs/prod.yaml

Steps performed:
    1. Load lead-scoring-api prediction logs + realised 30-day outcomes from the
       CRM warehouse per config.
    2. Compute feature/prediction drift vs. the training distribution
       (src/lead_scoring_monitor/drift.py).
    3. Compute live AUC + top-decile precision vs. the registered baseline
       (src/lead_scoring_monitor/performance.py).
    4. Turn the report into an alert / retrain decision
       (src/lead_scoring_monitor/alerts.py).

A breached threshold pages platform engineering and opens a retrain ticket for
the training repo (lead-scoring-model).
"""

from __future__ import annotations

import argparse
import logging

from lead_scoring_monitor.drift import population_stability_index
from lead_scoring_monitor.performance import live_performance
from lead_scoring_monitor.alerts import evaluate_alerts


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monitor the live Lead Scoring model for drift and degradation.",
    )
    parser.add_argument(
        "--config", required=True, help="Path to monitoring config YAML."
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logger.info("Running monitoring per config: %s", args.config)

    # In production this would load the matured prediction window + outcomes from
    # the warehouse, pull the registered baseline from MLflow, and run the three
    # steps below. Wired up as a stub here — see src/lead_scoring_monitor/ for the
    # production implementations.
    raise NotImplementedError(
        "Wire up the prediction-log + outcome loaders before running. "
        "See src/lead_scoring_monitor/{drift,performance,alerts}.py."
    )


if __name__ == "__main__":
    main()
