# Lead Scoring Engine — Monitoring

**Project:** lead-scoring
**System:** Lead Scoring Engine
**Repo role:** Monitoring

## Related repositories

This service monitors the model served by [trancoso-cc/lead-scoring-api](https://github.com/trancoso-cc/lead-scoring-api) and trained by [trancoso-cc/lead-scoring-model](https://github.com/trancoso-cc/lead-scoring-model). All three repos are part of the **Lead Scoring Engine** system.

## Overview

This repository contains the production monitoring job for the Lead Scoring Engine — an internal AI system that predicts which inbound sales leads are likely to convert to paid customers within 30 days.

It joins the prediction logs emitted by `lead-scoring-api` with the realised 30-day conversion outcomes from the CRM warehouse, then computes two things: input/prediction **drift** against the training distribution, and live **performance** (AUC and top-decile precision) against the baseline the model was registered with. When either degrades past its threshold, the job raises an alert and signals the data platform team to retrain.

The monitoring job runs daily, a day behind the 30-day outcome maturity window.

## Architecture

```
lead-scoring-api prediction logs ─┐
                                  │  src/lead_scoring_monitor/drift.py
CRM warehouse 30-day outcomes ────┤  src/lead_scoring_monitor/performance.py
                                  ▼
                          drift + performance report
                                  │
                                  │  src/lead_scoring_monitor/alerts.py
                                  ▼
                    alert / retrain signal → data platform
                                  │
                                  ▼
                    lead-scoring-model retrains
```

The monitoring entry point is `scripts/run_monitoring.py`, which orchestrates the three core modules:

- `src/lead_scoring_monitor/drift.py` — population stability index (PSI) for feature and prediction drift.
- `src/lead_scoring_monitor/performance.py` — live AUC + top-decile precision on matured leads vs. the training baseline.
- `src/lead_scoring_monitor/alerts.py` — threshold logic that turns the report into an alert / retrain signal.

## Usage

```bash
pip install -r requirements.txt
python scripts/run_monitoring.py --config configs/prod.yaml
```

The job pulls the latest matured prediction window, compares it against the registered training baseline in MLflow, and emits a drift + performance report — paging on-call and opening a retrain ticket when thresholds are breached.

## Configuration

| Env var               | Purpose                                            | Default     |
|-----------------------|----------------------------------------------------|-------------|
| `MLFLOW_TRACKING_URI` | MLflow tracking server (for the training baseline) | local       |

## Testing

```bash
pip install -e ".[dev]"
pytest tests/
```

## On-call

Monitoring job failures page the **platform engineering** team (see [trancoso-cc/lead-scoring-api](https://github.com/trancoso-cc/lead-scoring-api)). A breached drift/performance threshold opens a retrain ticket for the **data platform** team (see [trancoso-cc/lead-scoring-model](https://github.com/trancoso-cc/lead-scoring-model)).
