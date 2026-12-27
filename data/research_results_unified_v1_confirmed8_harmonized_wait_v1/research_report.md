# Harmonized active-patient time proxy — confirmed8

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
| icu_reduction | Current Score | 2.646432 | [2.622683, 2.670180] |
| icu_reduction | Nearest Eligible | 2.701548 | [2.673717, 2.729379] |
| icu_reduction | Predictive Demand-Aware | 2.216808 | [2.193351, 2.240266] |
| icu_reduction | Reinforcement Learning | 1.851209 | [1.817433, 1.884985] |
| normal | Current Score | 2.658610 | [2.637250, 2.679971] |
| normal | Nearest Eligible | 2.675841 | [2.647137, 2.704546] |
| normal | Predictive Demand-Aware | 2.270901 | [2.250665, 2.291138] |
| normal | Reinforcement Learning | 1.807502 | [1.772159, 1.842846] |
| overall | Current Score | 2.656157 | [2.645129, 2.667185] |
| overall | Nearest Eligible | 2.686497 | [2.673149, 2.699844] |
| overall | Predictive Demand-Aware | 2.256132 | [2.244486, 2.267778] |
| overall | Reinforcement Learning | 1.833647 | [1.815832, 1.851462] |
| surge | Current Score | 2.662628 | [2.640358, 2.684898] |
| surge | Nearest Eligible | 2.701978 | [2.683904, 2.720052] |
| surge | Predictive Demand-Aware | 2.265631 | [2.244440, 2.286822] |
| surge | Reinforcement Learning | 1.865790 | [1.831721, 1.899858] |
| uneven | Current Score | 2.656960 | [2.635106, 2.678813] |
| uneven | Nearest Eligible | 2.666619 | [2.637623, 2.695616] |
| uneven | Predictive Demand-Aware | 2.271189 | [2.250547, 2.291831] |
| uneven | Reinforcement Learning | 1.810089 | [1.775359, 1.844818] |

## Overall paired Wilcoxon results for the proxy

| Scenario | Candidate | Baseline | n | Mean difference | p | Holm p |
|---|---|---|---:|---:|---:|---:|
| icu_reduction | Current Score | Predictive Demand-Aware | 20 | 0.429623 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Current Score | Reinforcement Learning | 20 | 0.795223 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Nearest Eligible | Current Score | 20 | 0.055117 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Nearest Eligible | Predictive Demand-Aware | 20 | 0.484740 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Nearest Eligible | Reinforcement Learning | 20 | 0.850340 | 1.90735e-06 | 1.14441e-05 |
| icu_reduction | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.365600 | 1.90735e-06 | 1.14441e-05 |
| normal | Current Score | Predictive Demand-Aware | 20 | 0.387709 | 1.90735e-06 | 1.14441e-05 |
| normal | Current Score | Reinforcement Learning | 20 | 0.851108 | 1.90735e-06 | 1.14441e-05 |
| normal | Nearest Eligible | Current Score | 20 | 0.017231 | 0.0192337 | 0.0192337 |
| normal | Nearest Eligible | Predictive Demand-Aware | 20 | 0.404940 | 1.90735e-06 | 1.14441e-05 |
| normal | Nearest Eligible | Reinforcement Learning | 20 | 0.868339 | 1.90735e-06 | 1.14441e-05 |
| normal | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.463399 | 1.90735e-06 | 1.14441e-05 |
| overall | Current Score | Predictive Demand-Aware | 80 | 0.400025 | 7.84953e-15 | 4.70972e-14 |
| overall | Current Score | Reinforcement Learning | 80 | 0.822510 | 7.84953e-15 | 4.70972e-14 |
| overall | Nearest Eligible | Current Score | 80 | 0.030339 | 1.42248e-09 | 1.42248e-09 |
| overall | Nearest Eligible | Predictive Demand-Aware | 80 | 0.430364 | 7.84953e-15 | 4.70972e-14 |
| overall | Nearest Eligible | Reinforcement Learning | 80 | 0.852849 | 7.84953e-15 | 4.70972e-14 |
| overall | Predictive Demand-Aware | Reinforcement Learning | 80 | 0.422485 | 7.84953e-15 | 4.70972e-14 |
| surge | Current Score | Predictive Demand-Aware | 20 | 0.396997 | 1.90735e-06 | 1.14441e-05 |
| surge | Current Score | Reinforcement Learning | 20 | 0.796838 | 1.90735e-06 | 1.14441e-05 |
| surge | Nearest Eligible | Current Score | 20 | 0.039350 | 9.53674e-06 | 1.14441e-05 |
| surge | Nearest Eligible | Predictive Demand-Aware | 20 | 0.436347 | 1.90735e-06 | 1.14441e-05 |
| surge | Nearest Eligible | Reinforcement Learning | 20 | 0.836188 | 1.90735e-06 | 1.14441e-05 |
| surge | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.399841 | 1.90735e-06 | 1.14441e-05 |
| uneven | Current Score | Predictive Demand-Aware | 20 | 0.385771 | 1.90735e-06 | 1.14441e-05 |
| uneven | Current Score | Reinforcement Learning | 20 | 0.846871 | 1.90735e-06 | 1.14441e-05 |
| uneven | Nearest Eligible | Current Score | 20 | 0.009660 | 0.294252 | 0.294252 |
| uneven | Nearest Eligible | Predictive Demand-Aware | 20 | 0.395430 | 1.90735e-06 | 1.14441e-05 |
| uneven | Nearest Eligible | Reinforcement Learning | 20 | 0.856531 | 1.90735e-06 | 1.14441e-05 |
| uneven | Predictive Demand-Aware | Reinforcement Learning | 20 | 0.461100 | 1.90735e-06 | 1.14441e-05 |

## Limitations

- The original CSVs contain aggregate rows, not event-level selected hospital IDs; exact per-request assignment identity cannot be compared retrospectively.
- The replay regenerated the deterministic streams and compared every shared non-waiting evaluation field; the corrected proxy may differ by design.
- The original frozen result directories and checkpoints were not overwritten.
