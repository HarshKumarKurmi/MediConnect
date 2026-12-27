# MediConnect Synthetic Allocation Research

> Results are based on synthetic simulation and are not clinical validation.

## Research question
Does incorporating predicted near-term hospital demand into patient-to-hospital allocation improve system-level outcomes compared with conventional allocation strategies?

## Configuration
- Repetitions: 20; seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
- Train dates: 2025-01-01 to 2025-04-18
- Calibration dates: 2025-04-19 to 2025-05-24
- Final evaluation dates: 2025-05-25 to 2025-06-29
- Selected alpha: 0.25 (Selected by minimum mean calibration load imbalance; unmet allocation rate was the secondary criterion and alpha was the final tie-break.)

## Scenario transformations
- Normal Demand: Use the held-out demand rows unchanged.
- High Demand Surge: Multiply daily patient and category bed demand by 1.25 and round arrivals to whole patients.
- ICU Shortage: Multiply configured ICU capacity and starting available ICU beds by 0.75; other capacities are unchanged.
- Uneven Demand: For hospital h, multiply demand by m_h = (0.55 + 0.90 * mean_h / network_mean), normalize the multipliers by the demand-weighted mean, then rescale each day back to its original network total.

## Strategy definitions
- Nearest Eligible: production eligibility, then minimum Haversine distance and hospital ID tie-break.
- Current Score: production score `load * 0.5 + waiting * 0.3 + queue * 0.2`, lower is better; the current production 10% operational-tolerance proximity behavior is retained when coordinates are valid.
- Predictive Demand-Aware: `R = alpha * normalized operational score + (1 - alpha) * normalized predicted bed pressure`; distance is only a final tie-break.

## Metric-specific observations

### Table - Normal Demand

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | bed_utilization | icu_utilization | capacity_pressure_events |
|---|---|---|---|---|---|---|---|
| Nearest Eligible | 9.75048 | 0.00000 | 0.15038 | 0.56593 | 0.90995 | 0.99956 | 0.00000 |
| Current Score | 16.84278 | 0.00000 | 0.16251 | 0.56262 | 0.91846 | 0.99981 | 0.00000 |
| Predictive Demand-Aware | 20.21549 | 0.00000 | 0.08187 | 0.56289 | 0.89588 | 0.99971 | 0.00000 |

### Table - High Demand Surge

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | bed_utilization | icu_utilization | capacity_pressure_events |
|---|---|---|---|---|---|---|---|
| Nearest Eligible | 10.43453 | 0.00000 | 0.12732 | 0.59389 | 0.94361 | 0.99978 | 0.00000 |
| Current Score | 17.03223 | 0.00000 | 0.13030 | 0.58954 | 0.94858 | 0.99994 | 0.00000 |
| Predictive Demand-Aware | 19.92743 | 0.00000 | 0.07781 | 0.57544 | 0.93533 | 0.99995 | 0.00000 |

### Table - ICU Shortage

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | bed_utilization | icu_utilization | capacity_pressure_events |
|---|---|---|---|---|---|---|---|
| Nearest Eligible | 9.64957 | 0.00000 | 0.15475 | 0.57543 | 0.90694 | 0.99992 | 0.00000 |
| Current Score | 16.72502 | 0.00000 | 0.16729 | 0.57196 | 0.91533 | 0.99999 | 0.00000 |
| Predictive Demand-Aware | 20.24622 | 0.00000 | 0.08524 | 0.57215 | 0.89124 | 1.00000 | 0.00000 |

### Table - Uneven Demand

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | bed_utilization | icu_utilization | capacity_pressure_events |
|---|---|---|---|---|---|---|---|
| Nearest Eligible | 9.75048 | 0.00000 | 0.15038 | 0.56593 | 0.90995 | 0.99956 | 0.00000 |
| Current Score | 16.84278 | 0.00000 | 0.16251 | 0.56262 | 0.91846 | 0.99981 | 0.00000 |
| Predictive Demand-Aware | 20.20498 | 0.00000 | 0.08463 | 0.56288 | 0.89816 | 0.99973 | 0.00000 |
### ICU Shortage
- Nearest Eligible had lower mean load_imbalance than Current Score (-7.50% relative change).
- Nearest Eligible had higher mean unmet_allocation_rate than Current Score (0.61% relative change).
- Nearest Eligible had the same mean capacity_pressure_events as Current Score (0.00% relative change).
- Predictive Demand-Aware had lower mean load_imbalance than Current Score (-49.05% relative change).
- Predictive Demand-Aware had higher mean unmet_allocation_rate than Current Score (0.03% relative change).
- Predictive Demand-Aware had the same mean capacity_pressure_events as Current Score (0.00% relative change).

### Normal Demand
- Nearest Eligible had lower mean load_imbalance than Current Score (-7.46% relative change).
- Nearest Eligible had higher mean unmet_allocation_rate than Current Score (0.59% relative change).
- Nearest Eligible had the same mean capacity_pressure_events as Current Score (0.00% relative change).
- Predictive Demand-Aware had lower mean load_imbalance than Current Score (-49.62% relative change).
- Predictive Demand-Aware had higher mean unmet_allocation_rate than Current Score (0.05% relative change).
- Predictive Demand-Aware had the same mean capacity_pressure_events as Current Score (0.00% relative change).

### High Demand Surge
- Nearest Eligible had lower mean load_imbalance than Current Score (-2.29% relative change).
- Nearest Eligible had higher mean unmet_allocation_rate than Current Score (0.74% relative change).
- Nearest Eligible had the same mean capacity_pressure_events as Current Score (0.00% relative change).
- Predictive Demand-Aware had lower mean load_imbalance than Current Score (-40.28% relative change).
- Predictive Demand-Aware had lower mean unmet_allocation_rate than Current Score (-2.39% relative change).
- Predictive Demand-Aware had the same mean capacity_pressure_events as Current Score (0.00% relative change).

### Uneven Demand
- Nearest Eligible had lower mean load_imbalance than Current Score (-7.46% relative change).
- Nearest Eligible had higher mean unmet_allocation_rate than Current Score (0.59% relative change).
- Nearest Eligible had the same mean capacity_pressure_events as Current Score (0.00% relative change).
- Predictive Demand-Aware had lower mean load_imbalance than Current Score (-47.92% relative change).
- Predictive Demand-Aware had higher mean unmet_allocation_rate than Current Score (0.05% relative change).
- Predictive Demand-Aware had the same mean capacity_pressure_events as Current Score (0.00% relative change).

### Table - Average Across Scenarios

| Strategy | avg_distance_km | avg_allocation_delay | load_imbalance | unmet_allocation_rate | bed_utilization | icu_utilization | capacity_pressure_events |
|---|---|---|---|---|---|---|---|
| Nearest Eligible | 9.89627 | 0.00000 | 0.14571 | 0.57529 | 0.91761 | 0.99970 | 0.00000 |
| Current Score | 16.86070 | 0.00000 | 0.15565 | 0.57168 | 0.92521 | 0.99989 | 0.00000 |
| Predictive Demand-Aware | 20.14853 | 0.00000 | 0.08239 | 0.56834 | 0.90515 | 0.99985 | 0.00000 |
## Paired statistical analysis
Paired seed-level differences were calculated against Current Score. The paired Wilcoxon signed-rank test was used for non-zero primary-metric differences because each strategy receives the same seeded patient stream; effect size is the paired mean difference divided by its sample standard deviation.

## Limitations
- Hospitals, patient profiles, capacities, demand, and locations are synthetic development data.
- Initial occupancy and queue values come from the checked-in hospital snapshot; historical patient identities are unavailable, so baseline occupants are held as starting state while simulated arrivals receive model-predicted LOS.
- Allocation delay is zero when a request is immediately allocated; the simulator does not add a waiting admission queue.
- Results are comparative simulation evidence, not clinical or real-world effectiveness claims.

## Generated figures
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\01_average_travel_distance.svg`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\02_average_allocation_delay.svg`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\03_load_imbalance.svg`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\04_unmet_allocation_rate.svg`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\05_resource_utilization.svg`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\06_scenario_performance.svg`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\07_hospital_utilization_distribution.svg`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\figures\08_capacity_pressure_events.svg`

## Machine-readable tables

- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\tables\normal.csv`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\tables\surge.csv`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\tables\icu_shortage.csv`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\tables\uneven.csv`
- `C:\Users\Kritayush\OneDrive\Desktop\MediConnect\data\research_results\tables\overall.csv`
