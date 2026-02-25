# Thesis Simulator Run Report

## Executive Summary

| Item | Value |
| --- | --- |
| Feasible (according to run summary) | True |
| Total cost | 47473851.849889174 |
| Objective value | 47473851.849889174 |
| Penalized score | 47473851.849889174 |
| Save level | standard |
| Plot profile | exhaustive |
| Plot annotations | all |

## Run Information

| Field | Value |
| --- | --- |
| Run directory | `D:\personal projects\sir_mohsin_thesis\thesis_simulator_v5\runs\2026-02-25\10-10-13_run_0002` |
| Generated at | 2026-02-25 10:10:14 |
| Schema version | `2.8.0` |
| Preset | UL Stress Scenario |
| Mode | optimize |
| Seed | 4 |

## Optimizer Summary

| Key | Value |
| --- | --- |
| best_feasible_found | True |
| best_objective | 47473851.849889174 |
| best_penalized | 47473851.849889174 |
| trials_file | None |
| n_trials_saved | 0 |

### Derived Trial Summary (normalized)

| Metric | Value |
| --- | --- |
| n_trials | 800 |
| feasible_count | 800 |
| feasible_rate | 1.0 |
| best_feasible_found | True |
| best_feasible_raw_objective | 47473851.849889174 |
| best_feasible_penalized_score | 47473851.849889174 |
| best_feasible_trial_index | None |
| best_near_feasible_distance | None |
| best_near_feasible_trial_index | None |

### Constraint Feasibility Rates Across Trials

| Constraint | Feasibility rate |
| --- | --- |
| overall | 1.0 |
| dl | None |
| ul | None |
| outage | None |
| infeasible_fraction | None |

## Summary Metrics

| Metric | Value |
| --- | --- |
| total_cost | 47473851.849889174 |
| objective | 47473851.849889174 |
| raw_objective | 47473851.849889174 |
| penalized | 47473851.849889174 |
| penalized_score | 47473851.849889174 |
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
| Cost per time step | 32967.95267353415 | 9658.982724677122 | 46437.40434522077 | 25896.789909505987 | 32993.19168160517 | 40393.51652009111 |

### Downlink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum downlink throughput requirement | 1000000.0 |
| Fraction of time steps with any downlink violation | 0.0 |

Worst downlink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 127 | 127.0 | 1530485.6314273053 | 0 | 3 |
| 2 | 995 | 995.0 | 1733691.846437749 | 0 | 0 |
| 3 | 345 | 345.0 | 1819400.7461390202 | 2 | 15 |
| 4 | 807 | 807.0 | 1915116.733196909 | 0 | 1 |
| 5 | 1280 | 1280.0 | 1934701.2560776556 | 0 | 3 |
| 6 | 1129 | 1129.0 | 2047840.5231419825 | 3 | 16 |
| 7 | 278 | 278.0 | 2048521.8942004037 | 0 | 0 |
| 8 | 227 | 227.0 | 2099384.339706884 | 0 | 0 |
| 9 | 350 | 350.0 | 2182639.507254945 | 3 | 20 |
| 10 | 1193 | 1193.0 | 2197205.367939386 | 0 | 0 |

### Uplink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum uplink throughput requirement | 800000.0 |
| Fraction of time steps with any uplink violation | 0.0 |

Worst uplink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 729 | 729.0 | 1431749.3771068235 | 0 | 1 |
| 2 | 736 | 736.0 | 1526147.64890444 | 0 | 0 |
| 3 | 416 | 416.0 | 1615392.5031418707 | 0 | 3 |
| 4 | 410 | 410.0 | 1659125.3322319547 | 0 | 3 |
| 5 | 1307 | 1307.0 | 1661528.9274094035 | 0 | 0 |
| 6 | 397 | 397.0 | 1671889.1296571768 | 0 | 1 |
| 7 | 1132 | 1132.0 | 1741262.8404721548 | 0 | 3 |
| 8 | 451 | 451.0 | 1755367.5205933522 | 0 | 4 |
| 9 | 1430 | 1430.0 | 1819756.9458941687 | 0 | 0 |
| 10 | 142 | 142.0 | 1865635.479605202 | 0 | 6 |

### Outage Constraint Deep Dive

| Item | Value |
| --- | --- |
| Outage target | 0.18 |
| Fraction of time steps exceeding outage target | 0.0 |
| Estimated outage probability mean | 0.0 |
| Estimated outage probability max | 0.0 |
| Estimated outage probability P95 | 0.0 |

### Base Station Transmit Power

| Series | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Macro base station | 20.402503632840826 | 1.6208379314696697 | 39.983501725429456 | 3.4827857577777728 | 20.074390184025035 | 37.91505262705964 |
| Mean of pico base stations | 20.82578486899993 | 4.421177915485054 | 38.38856369337112 | 10.420046399851971 | 20.934550939626952 | 31.082112757751627 |

### Mobile Terminal Transmit Power (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal transmit power mean time series | 1.5999999999999963 | 1.5999999999999963 | 1.5999999999999963 | 1.5999999999999963 | 1.5999999999999963 | 1.5999999999999963 |

### Mobile Terminal Residual Energy (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal residual energy mean time series | 67622.71219043135 | 45024.70000438287 | 90311.75265247091 | 47260.785088071556 | 67634.23071754316 | 88031.20905131855 |

### Required Energy Threshold for Uplink Satisfaction (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Required energy threshold mean time series | 0.391216953814014 | 0.06318496377697799 | 2.70880386682121 | 0.146394506407805 | 0.32555443044822685 | 0.843787038179957 |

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
| RDL_min | 1000000.0 |
| RUL_min | 800000.0 |
| zeta | 0.18 |
| Pbs_max | 40.0 |
| Pmt_max | 1.6 |
| B_DL_macro | 10000000.0 |
| B_UL_macro | 16000000.0 |
| B_DL_pico | 5000000.0 |
| B_UL_pico | 9000000.0 |
| users_mean_macro_dl | 14.0 |
| users_mean_macro_ul | 18.0 |
| users_mean_pico_dl | 6.0 |
| users_mean_pico_ul | 8.0 |
| solar_mean | 6.0 |
| solar_std | 2.0 |
| grid_cost | 1.0 |
| solar_cost | 0.2 |
| bs_batt_init | 8000.0 |
| bs_batt_max | 16000.0 |
| mu_charge | 0.9 |
| phi_discharge | 0.9 |
| mt_E_init_mean | 90000.0 |
| mt_E_max | 160000.0 |
| mt_Emin | 9000.0 |
| save_level | standard |
| plot_profile | exhaustive |
| plot_annotations | all |

## Plot Index

_No plots manifest found._

