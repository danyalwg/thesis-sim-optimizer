# Thesis Simulator Run Report

## Executive Summary

| Item | Value |
| --- | --- |
| Feasible (according to run summary) | True |
| Total cost | 55128685.09534025 |
| Objective value | 55128685.09534025 |
| Penalized score | 55128685.09534025 |
| Save level | standard |
| Plot profile | exhaustive |
| Plot annotations | all |

## Run Information

| Field | Value |
| --- | --- |
| Run directory | `D:\personal projects\sir_mohsin_thesis\thesis_simulator_v5\runs\2026-02-25\14-34-25_run_0004` |
| Generated at | 2026-02-25 14:34:25 |
| Schema version | `2.8.0` |
| Preset | Solar-Rich Network |
| Mode | optimize |
| Seed | 2 |

## Optimizer Summary

| Key | Value |
| --- | --- |
| best_feasible_found | True |
| best_objective | 55128685.09534025 |
| best_penalized | 54443648.64276925 |
| trials_file | None |
| n_trials_saved | 0 |

### Derived Trial Summary (normalized)

| Metric | Value |
| --- | --- |
| n_trials | 250 |
| feasible_count | 132 |
| feasible_rate | 0.528 |
| best_feasible_found | True |
| best_feasible_raw_objective | 55128685.09534025 |
| best_feasible_penalized_score | 55128685.09534025 |
| best_feasible_trial_index | None |
| best_near_feasible_distance | None |
| best_near_feasible_trial_index | None |

### Constraint Feasibility Rates Across Trials

| Constraint | Feasibility rate |
| --- | --- |
| overall | 0.528 |
| dl | None |
| ul | None |
| outage | None |
| infeasible_fraction | None |

## Summary Metrics

| Metric | Value |
| --- | --- |
| total_cost | 55128685.09534025 |
| objective | 55128685.09534025 |
| raw_objective | 55128685.09534025 |
| penalized | 55128685.09534025 |
| penalized_score | 55128685.09534025 |
| penalty_total | 0.0 |
| penalty_dl | 0.0 |
| penalty_ul | 0.0 |
| penalty_outage | 0.0 |
| penalty_infeasible | None |
| avg_outage_proxy | 0.0 |
| outage_mean | 0.0 |
| outage_excess | 0.0 |
| pd_est_mean | 0.0 |
| pd_est_max | 0.0 |
| dl_violation_rate | 0.0 |
| ul_violation_rate | 0.0 |
| dl_any_violation_rate | 0.0 |
| ul_any_violation_rate | 0.0 |
| infeasible_fraction | 0.0 |
| near_feasible_distance | None |
| numerical_warning | False |

## Constraint Diagnosis

_No failing constraints detected from summary._

## Time Series Deep Dive

### Active Base Station Fraction

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Active base station fraction | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

### Cost per Time Step

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Cost per time step | 38283.80909398629 | 6603.936427104645 | 72097.83453796577 | 28740.393752796415 | 37791.07136473774 | 50260.94068653276 |

### Downlink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum downlink throughput requirement | 1200000.0 |
| Fraction of time steps with any downlink violation | 0.0 |

Worst downlink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 466 | 466.0 | 810034.8760347115 | 0 | 2 |
| 2 | 1401 | 1401.0 | 936864.1740589482 | 2 | 10 |
| 3 | 750 | 750.0 | 946901.7268603994 | 3 | 1 |
| 4 | 561 | 561.0 | 993841.1539203138 | 0 | 2 |
| 5 | 786 | 786.0 | 1029233.7791537605 | 2 | 10 |
| 6 | 1304 | 1304.0 | 1039985.4691775106 | 2 | 4 |
| 7 | 87 | 87.0 | 1059778.4133908958 | 2 | 4 |
| 8 | 187 | 187.0 | 1087167.7595172324 | 0 | 2 |
| 9 | 1315 | 1315.0 | 1110002.0036196653 | 1 | 16 |
| 10 | 1085 | 1085.0 | 1177985.5182584613 | 1 | 6 |

### Uplink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum uplink throughput requirement | 600000.0 |
| Fraction of time steps with any uplink violation | 0.0 |

Worst uplink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 675 | 675.0 | 1140709.706574229 | 1 | 149 |
| 2 | 942 | 942.0 | 1198288.329713719 | 0 | 157 |
| 3 | 399 | 399.0 | 1319924.1563662428 | 0 | 43 |
| 4 | 584 | 584.0 | 1332142.7423109128 | 1 | 144 |
| 5 | 435 | 435.0 | 1336722.4408276295 | 2 | 23 |
| 6 | 506 | 506.0 | 1339200.9524496582 | 0 | 57 |
| 7 | 666 | 666.0 | 1343893.0622821373 | 2 | 108 |
| 8 | 1213 | 1213.0 | 1366980.621890041 | 0 | 7 |
| 9 | 318 | 318.0 | 1376794.0580455207 | 0 | 113 |
| 10 | 988 | 988.0 | 1395351.9446936387 | 1 | 38 |

### Outage Constraint Deep Dive

| Item | Value |
| --- | --- |
| Outage target | 0.12 |
| Fraction of time steps exceeding outage target | 0.0 |
| Estimated outage probability mean | 0.0 |
| Estimated outage probability max | 0.0 |
| Estimated outage probability P95 | 0.0 |

### Base Station Transmit Power

| Series | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Macro base station | 20.68993101545034 | 2.041242169355555 | 39.99585356231649 | 3.9901772083056617 | 20.778731979506862 | 38.092254447748765 |
| Mean of pico base stations | 21.06337793332506 | 3.104794410098636 | 38.81391623247246 | 10.547837273605117 | 20.98842669231921 | 31.66118214250247 |

### Mobile Terminal Transmit Power (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal transmit power mean time series | 1.4188652520530576 | 1.3916173680945016 | 1.4482161145078398 | 1.4050917471751918 | 1.4190551944161938 | 1.4324406930912374 |

### Mobile Terminal Residual Energy (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal residual energy mean time series | 54127.699396106065 | 39584.292677529214 | 68688.97402389107 | 41027.91941248071 | 54131.32410572546 | 67199.2880523689 |

### Required Energy Threshold for Uplink Satisfaction (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Required energy threshold mean time series | 0.23292118474836734 | 0.03660746898175975 | 1.489220759645228 | 0.09157902162807281 | 0.2005459392881982 | 0.47357437343302133 |

## Preflight Checks

- Errors: **0**
- Warnings: **3**

### Warnings

- infeasible_frac_tol=0 is very strict for stochastic simulations.
- DL QoS may be trivially easy at mean macro load (required BS power << Pbs_max). Outage/violation terms may become weakly informative.
- UL QoS may be trivially easy at mean macro load (required MT power << Pmt_max). Outage/violation terms may become weakly informative.

## Key Parameters

| Parameter | Value |
| --- | --- |
| RDL_min | 1200000.0 |
| RUL_min | 600000.0 |
| zeta | 0.12 |
| Pbs_max | 40.0 |
| Pmt_max | 1.6 |
| B_DL_macro | 10000000.0 |
| B_UL_macro | 11000000.0 |
| B_DL_pico | 5000000.0 |
| B_UL_pico | 5500000.0 |
| users_mean_macro_dl | 22.0 |
| users_mean_macro_ul | 16.0 |
| users_mean_pico_dl | 12.0 |
| users_mean_pico_ul | 10.0 |
| solar_mean | 16.0 |
| solar_std | 4.0 |
| grid_cost | 1.2 |
| solar_cost | 0.05 |
| bs_batt_init | 15000.0 |
| bs_batt_max | 30000.0 |
| mu_charge | 0.9 |
| phi_discharge | 0.9 |
| mt_E_init_mean | 70000.0 |
| mt_E_max | 140000.0 |
| mt_Emin | 8000.0 |
| save_level | standard |
| plot_profile | exhaustive |
| plot_annotations | all |

## Plot Index

_No plots manifest found._

