# Unified Four-Strategy Experiment v1

This report is generated from `evaluation_metrics.csv`; no simulation is run by the finalizer.

- Evaluation rows: 320 (four strategies × four scenarios × 20 held-out seeds).
- Summary rows: 240; paired-statistics rows: 360.
- Statistical test: two-sided paired Wilcoxon signed-rank with Holm correction within each scenario/metric family.
- Waiting metrics are estimated pre-allocation operational proxies, not measured elapsed patient waiting time.
- Operational values are synthetic/model-derived; real hospital identities and coordinates are reference data only.

## Overall composite (unmet allocation rate + load imbalance)

- Predictive Demand-Aware: 0.402891
- Current Score: 0.454924
- Reinforcement Learning: 0.471866
- Nearest Eligible: 0.515714
