# Harmonized active-patient time proxy — primary

This is an analysis-only replay using the existing selected DDQN checkpoint and frozen inputs. No training or experiment configuration was changed.

Metric definition: `max(0, current_day - arrival_day) * 5.0`, averaged over active records at the selected hospital immediately before reservation. The value is an **Active-patient time proxy (simulated minutes)**, not measured elapsed patient waiting time.

## Verification

- Original evaluation rows: 320; harmonized rows: 320.
- Non-waiting outcome comparison: PASS.
- Assigned hospital per request: NOT AVAILABLE: original event-level selections were not persisted.
- Five-minute conversion retained; no reward, observation, transition, eligibility, distance, load, unmet-rate, or utilization logic was changed.

## Harmonized proxy means by scenario

| Scenario | Strategy | Mean simulated minutes | 95% CI |
|---|---|---:|---:|
| icu_reduction | Current Score | 2.592168 | [2.564214, 2.620123] |
| icu_reduction | Nearest Eligible | 2.630619 | [2.598983, 2.662254] |
| icu_reduction | Predictive Demand-Aware | 2.498900 | [2.476530, 2.521269] |
| icu_reduction | Reinforcement Learning | 2.257122 | [2.218833, 2.295411] |
| normal | Current Score | 2.580146 | [2.559327, 2.600965] |
| normal | Nearest Eligible | 2.593936 | [2.568400, 2.619473] |
| normal | Predictive Demand-Aware | 2.476836 | [2.456088, 2.497585] |
| normal | Reinforcement Learning | 2.294610 | [2.268233, 2.320988] |
| overall | Current Score | 2.593970 | [2.581861, 2.606079] |
| overall | Nearest Eligible | 2.610709 | [2.597566, 2.623852] |
| overall | Predictive Demand-Aware | 2.491108 | [2.480237, 2.501979] |
| overall | Reinforcement Learning | 2.238416 | [2.215106, 2.261725] |
| surge | Current Score | 2.626466 | [2.605097, 2.647834] |
| surge | Nearest Eligible | 2.631840 | [2.615001, 2.648678] |
| surge | Predictive Demand-Aware | 2.512962 | [2.492818, 2.533105] |
| surge | Reinforcement Learning | 2.108982 | [2.071915, 2.146049] |
| uneven | Current Score | 2.577099 | [2.555725, 2.598473] |
| uneven | Nearest Eligible | 2.586442 | [2.562151, 2.610733] |
| uneven | Predictive Demand-Aware | 2.475733 | [2.454972, 2.496494] |
| uneven | Reinforcement Learning | 2.292948 | [2.264613, 2.321282] |

## Overall paired Wilcoxon results for the proxy

| Scenario | Candidate | Baseline | n | Mean difference | p | Holm p |
|---|---|---|---:|---:|---:|---:|
| icu_reduction | Current Score | Predictive Demand-Aware | 20 | 0.093269 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Current Score | Reinforcement Learning | 20 | 0.335046 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Nearest Eligible | Current Score | 20 | 0.038451 | 0.00143242 | 0.00143242 |
| icu_reduction | Nearest Eligible | Predictive Demand-Aware | 20 | 0.131719 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Nearest Eligible | Reinforcement Learning | 20 | 0.373497 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.241777 | 1.90735e-06 | 1.14441e-05 |
| normal | Current Score | Predictive Demand-Aware | 20 | 0.103310 | 1.90735e-06 | 1.14441e-05 |
| normal | Current Score | Reinforcement Learning | 20 | 0.285536 | 1.90735e-06 | 1.14441e-05 |
| normal | Nearest Eligible | Current Score | 20 | 0.013790 | 0.245487 | 0.245487 |
| normal | Nearest Eligible | Predictive Demand-Aware | 20 | 0.117100 | 1.90735e-06 | 1.14441e-05 |
| normal | Nearest Eligible | Reinforcement Learning | 20 | 0.299326 | 1.90735e-06 | 1.14441e-05 |
| normal | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.182226 | 1.90735e-06 | 1.14441e-05 |
| overall | Current Score | Predictive Demand-Aware | 80 | 0.102862 | 7.84953e-15 | 4.70972e-14 |
| overall | Current Score | Reinforcement Learning | 80 | 0.355554 | 7.84953e-15 | 4.70972e-14 |
| overall | Nearest Eligible | Current Score | 80 | 0.016739 | 0.00179393 | 0.00179393 |
| overall | Nearest Eligible | Predictive Demand-Aware | 80 | 0.119602 | 7.84953e-15 | 4.70972e-14 |
| overall | Nearest Eligible | Reinforcement Learning | 80 | 0.372294 | 7.84953e-15 | 4.70972e-14 |
| overall | Predictive Demand-Aware | Reinforcement Learning | 80 | 0.252692 | 7.84953e-15 | 4.70972e-14 |
| surge | Current Score | Predictive Demand-Aware | 20 | 0.113504 | 1.90735e-06 | 1.14441e-05 |
| surge | Current Score | Reinforcement Learning | 20 | 0.517483 | 1.90735e-06 | 1.14441e-05 |
| surge | Nearest Eligible | Current Score | 20 | 0.005374 | 0.570597 | 0.570597 |
| surge | Nearest Eligible | Predictive Demand-Aware | 20 | 0.118878 | 1.90735e-06 | 1.14441e-05 |
| surge | Nearest Eligible | Reinforcement Learning | 20 | 0.522857 | 1.90735e-06 | 1.14441e-05 |
| surge | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.403979 | 1.90735e-06 | 1.14441e-05 |
| uneven | Current Score | Predictive Demand-Aware | 20 | 0.101366 | 1.90735e-06 | 1.14441e-05 |
| uneven | Current Score | Reinforcement Learning | 20 | 0.284151 | 1.90735e-06 | 1.14441e-05 |
| uneven | Nearest Eligible | Current Score | 20 | 0.009343 | 0.329983 | 0.329983 |
| uneven | Nearest Eligible | Predictive Demand-Aware | 20 | 0.110709 | 1.90735e-06 | 1.14441e-05 |
| uneven | Nearest Eligible | Reinforcement Learning | 20 | 0.293494 | 1.90735e-06 | 1.14441e-05 |
| uneven | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.182785 | 1.90735e-06 | 1.14441e-05 |

## Limitations

- The original CSVs contain aggregate rows, not event-level selected hospital IDs; exact per-request assignment identity cannot be compared retrospectively.
- The replay regenerated the deterministic streams and compared every shared non-waiting evaluation field; the corrected proxy may differ by design.
- The original frozen result directories and checkpoints were not overwritten.
