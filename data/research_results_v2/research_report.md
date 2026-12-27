# MediConnect V2 Synthetic Allocation Experiment

> All patients, demand, capacity, LOS, equipment, availability, and coordinates are research inputs; results are not real-world or clinical claims.

## Research question
Does incorporating predicted near-term hospital demand into allocation improve system-level outcomes compared with conventional strategies?

## Frozen-input integrity
- Input SHA-256 hashes are recorded in `experiment_config.json`; post-run hashes matched.
- Repetitions: 20 paired seeds (0 through 19).
- Selected alpha: 0.25.
- V1 files, the original manifest, the SQLite database, and production application were not used for state or writes.

## Forecasting
- Random Forest models were trained only on the chronological training period.
- Walk-forward features use rows strictly before each forecast date; final-period demand values are never forecast features.
- Patient demand and bed demand forecasts were evaluated separately.

| Period | Target | MAE | RMSE | R-squared |
|---|---|---:|---:|---:|
| calibration | patient_demand | 3.4201 | 4.2389 | 0.7159 |
| calibration | bed_demand | 3.2210 | 4.0260 | 0.9792 |
| final | patient_demand | 3.5620 | 4.5349 | 0.6747 |
| final | bed_demand | 3.1659 | 4.0140 | 0.9795 |

## Strategy definitions
- **Nearest Eligible:** eligibility first, then minimum Haversine distance.
- **Current Score:** `load * 0.5 + waiting * 0.3 + queue * 0.2`; existing tolerance `max(1.0, best_score * 0.10)` then nearest acceptable candidate.
- **Predictive Demand-Aware:** `R = alpha*S' + (1-alpha)*P'`, where `P = predicted_bed_demand / configured_simulation_capacity`; distance is only the final tie-break.

## Capacity and exhaustion interpretation
Configured capacity is the simulation total. Current available capacity is mutable state after allocations and synthetic LOS-based releases. Allocation delay is the pre-allocation operational waiting-time estimate for successful requests; there is no hidden staging queue. Capacity-pressure events mean scenario demand exceeded configured capacity. Resource exhaustion events mean an allocation request could not satisfy current available bed/equipment state. They are intentionally reported separately.

## Scenario results

### Normal

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | resource_utilization | icu_utilization | capacity_pressure_events | icu_pressure_events | resource_exhaustion_events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest Eligible | 5.70441 | 17.30850 | 0.17160 | 0.47468 | 0.57801 | 0.93761 | 0.00000 | 0.00000 | 6952.20000 |
| Current Score | 8.89427 | 16.37202 | 0.19378 | 0.47479 | 0.60018 | 0.95074 | 0.00000 | 0.00000 | 6953.80000 |
| Predictive Demand-Aware | 13.30117 | 15.95302 | 0.09702 | 0.47614 | 0.53247 | 0.95034 | 0.00000 | 0.00000 | 6973.50000 |

### +25% demand surge

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | resource_utilization | icu_utilization | capacity_pressure_events | icu_pressure_events | resource_exhaustion_events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest Eligible | 5.60602 | 16.59362 | 0.17455 | 0.50249 | 0.61463 | 0.96508 | 17.00000 | 0.00000 | 9199.00000 |
| Current Score | 8.99416 | 15.91494 | 0.19386 | 0.50397 | 0.63598 | 0.97112 | 17.00000 | 0.00000 | 9226.15000 |
| Predictive Demand-Aware | 13.32945 | 15.12105 | 0.11613 | 0.50460 | 0.56248 | 0.96945 | 17.00000 | 0.00000 | 9237.80000 |

### 25% ICU capacity reduction

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | resource_utilization | icu_utilization | capacity_pressure_events | icu_pressure_events | resource_exhaustion_events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest Eligible | 5.61056 | 16.45144 | 0.17399 | 0.49902 | 0.56652 | 0.96890 | 0.00000 | 0.00000 | 7308.60000 |
| Current Score | 8.74541 | 15.62473 | 0.19380 | 0.50116 | 0.58622 | 0.97444 | 0.00000 | 0.00000 | 7339.95000 |
| Predictive Demand-Aware | 13.25646 | 15.10252 | 0.09658 | 0.50291 | 0.51710 | 0.97353 | 0.00000 | 0.00000 | 7365.55000 |

### Uneven demand redistribution

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | resource_utilization | icu_utilization | capacity_pressure_events | icu_pressure_events | resource_exhaustion_events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest Eligible | 5.67384 | 17.31601 | 0.17171 | 0.47437 | 0.57675 | 0.93531 | 0.00000 | 0.00000 | 6934.35000 |
| Current Score | 9.04234 | 16.37070 | 0.19420 | 0.47453 | 0.59992 | 0.95002 | 0.00000 | 0.00000 | 6936.65000 |
| Predictive Demand-Aware | 13.13188 | 16.05901 | 0.08796 | 0.47639 | 0.54031 | 0.95042 | 0.00000 | 0.00000 | 6963.90000 |

## Overall comparison

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | resource_utilization | icu_utilization | capacity_pressure_events | icu_pressure_events | resource_exhaustion_events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest Eligible | 5.64871 | 16.91739 | 0.17296 | 0.48764 | 0.58398 | 0.95172 | 4.25000 | 0.00000 | 7598.53750 |
| Current Score | 8.91904 | 16.07060 | 0.19391 | 0.48861 | 0.60558 | 0.96158 | 4.25000 | 0.00000 | 7614.13750 |
| Predictive Demand-Aware | 13.25474 | 15.55890 | 0.09942 | 0.49001 | 0.53809 | 0.96094 | 4.25000 | 0.00000 | 7635.18750 |

## Paired statistical comparisons

All paired seed-level comparisons use a two-sided paired Wilcoxon signed-rank test (`zero_method=wilcox`). Shapiro-Wilk p-values are retained as diagnostic information in `paired_statistics.csv` only; they do not select the test. When all paired differences are exactly zero, the Wilcoxon statistic is recorded as 0 and its p-value is reported as NA because the test is undefined.
The `avg_allocation_delay` metric is an estimated waiting-time metric: it is the pre-allocation operational waiting-time estimate for successful requests, not measured elapsed patient waiting time.
The reported `effect_size` is a standardized paired-difference effect size calculated as `mean_difference / std_difference`; it is not labeled as Cohen's d.
No result is suppressed when predictive performance is worse.

- icu_reduction - Predictive Demand-Aware vs Nearest Eligible - avg_distance_km: mean difference 7.64590, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- icu_reduction - Predictive Demand-Aware vs Nearest Eligible - load_imbalance: mean difference -0.07741, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- icu_reduction - Predictive Demand-Aware vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00389, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- icu_reduction - Predictive Demand-Aware vs Current Score - avg_distance_km: mean difference 4.51105, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- icu_reduction - Predictive Demand-Aware vs Current Score - load_imbalance: mean difference -0.09722, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- icu_reduction - Predictive Demand-Aware vs Current Score - unmet_allocation_rate: mean difference 0.00175, test `paired Wilcoxon signed-rank`, p=0.0002921499310921639.
- icu_reduction - Current Score vs Nearest Eligible - avg_distance_km: mean difference 3.13485, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- icu_reduction - Current Score vs Nearest Eligible - load_imbalance: mean difference 0.01981, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- icu_reduction - Current Score vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00214, test `paired Wilcoxon signed-rank`, p=4.76837158203125e-05.
- normal - Predictive Demand-Aware vs Nearest Eligible - avg_distance_km: mean difference 7.59676, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- normal - Predictive Demand-Aware vs Nearest Eligible - load_imbalance: mean difference -0.07459, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- normal - Predictive Demand-Aware vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00145, test `paired Wilcoxon signed-rank`, p=0.0008354416642630052.
- normal - Predictive Demand-Aware vs Current Score - avg_distance_km: mean difference 4.40690, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- normal - Predictive Demand-Aware vs Current Score - load_imbalance: mean difference -0.09676, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- normal - Predictive Demand-Aware vs Current Score - unmet_allocation_rate: mean difference 0.00135, test `paired Wilcoxon signed-rank`, p=0.00023515403487594345.
- normal - Current Score vs Nearest Eligible - avg_distance_km: mean difference 3.18986, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- normal - Current Score vs Nearest Eligible - load_imbalance: mean difference 0.02217, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- normal - Current Score vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00011, test `paired Wilcoxon signed-rank`, p=0.9404550942366825.
- surge - Predictive Demand-Aware vs Nearest Eligible - avg_distance_km: mean difference 7.72344, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- surge - Predictive Demand-Aware vs Nearest Eligible - load_imbalance: mean difference -0.05842, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- surge - Predictive Demand-Aware vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00212, test `paired Wilcoxon signed-rank`, p=8.844915021211901e-05.
- surge - Predictive Demand-Aware vs Current Score - avg_distance_km: mean difference 4.33530, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- surge - Predictive Demand-Aware vs Current Score - load_imbalance: mean difference -0.07773, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- surge - Predictive Demand-Aware vs Current Score - unmet_allocation_rate: mean difference 0.00064, test `paired Wilcoxon signed-rank`, p=0.005111040727189062.
- surge - Current Score vs Nearest Eligible - avg_distance_km: mean difference 3.38814, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- surge - Current Score vs Nearest Eligible - load_imbalance: mean difference 0.01931, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- surge - Current Score vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00148, test `paired Wilcoxon signed-rank`, p=0.0001399457931085244.
- uneven - Predictive Demand-Aware vs Nearest Eligible - avg_distance_km: mean difference 7.45804, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- uneven - Predictive Demand-Aware vs Nearest Eligible - load_imbalance: mean difference -0.08375, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- uneven - Predictive Demand-Aware vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00202, test `paired Wilcoxon signed-rank`, p=8.819870204194453e-05.
- uneven - Predictive Demand-Aware vs Current Score - avg_distance_km: mean difference 4.08954, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- uneven - Predictive Demand-Aware vs Current Score - load_imbalance: mean difference -0.10625, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- uneven - Predictive Demand-Aware vs Current Score - unmet_allocation_rate: mean difference 0.00186, test `paired Wilcoxon signed-rank`, p=0.00010134824899683356.
- uneven - Current Score vs Nearest Eligible - avg_distance_km: mean difference 3.36850, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- uneven - Current Score vs Nearest Eligible - load_imbalance: mean difference 0.02249, test `paired Wilcoxon signed-rank`, p=1.9073486328125e-06.
- uneven - Current Score vs Nearest Eligible - unmet_allocation_rate: mean difference 0.00016, test `paired Wilcoxon signed-rank`, p=0.7088326810853274.

## Limitations
- All demand, patient profiles, LOS predictions, resource capacities, operational state, and locations are synthetic/model-derived.
- The experiment evaluates a controlled simulation and does not establish clinical or real-world operational effectiveness.
- REAL-03 uses the approved secondary coordinate and is not represented as an Apollo-published coordinate.
