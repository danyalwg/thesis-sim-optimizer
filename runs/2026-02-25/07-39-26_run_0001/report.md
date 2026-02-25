# Thesis Simulator Run Report

## Executive Summary

| Item | Value |
| --- | --- |
| Feasible (according to run summary) | True |
| Total cost | 53353346.79884949 |
| Objective value | 53353346.79884949 |
| Penalized score | 53353346.79884949 |
| Save level | standard |
| Plot profile | exhaustive |
| Plot annotations | all |

## Run Information

| Field | Value |
| --- | --- |
| Run directory | `D:\personal projects\sir_mohsin_thesis\thesis_simulator_v5\runs\2026-02-25\07-39-26_run_0001` |
| Generated at | 2026-02-25 07:39:27 |
| Schema version | `2.8.0` |
| Preset | Balanced Feasible Baseline |
| Mode | optimize |
| Seed | 1 |

## Optimizer Summary

| Key | Value |
| --- | --- |
| best_feasible_found | True |
| best_objective | 53353346.79884949 |
| best_penalized | 53353346.79884949 |
| trials_file | None |
| n_trials_saved | 0 |

### Derived Trial Summary (normalized)

| Metric | Value |
| --- | --- |
| n_trials | 250 |
| feasible_count | 89 |
| feasible_rate | 0.356 |
| best_feasible_found | True |
| best_feasible_raw_objective | 53353346.79884949 |
| best_feasible_penalized_score | 53353346.79884949 |
| best_feasible_trial_index | None |
| best_near_feasible_distance | None |
| best_near_feasible_trial_index | None |

### Constraint Feasibility Rates Across Trials

| Constraint | Feasibility rate |
| --- | --- |
| overall | 0.356 |
| dl | None |
| ul | None |
| outage | None |
| infeasible_fraction | None |

## Summary Metrics

| Metric | Value |
| --- | --- |
| total_cost | 53353346.79884949 |
| objective | 53353346.79884949 |
| raw_objective | 53353346.79884949 |
| penalized | 53353346.79884949 |
| penalized_score | 53353346.79884949 |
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
| Cost per time step | 37050.93527697882 | 10356.770104311167 | 66168.43659381407 | 27491.30852175771 | 36196.2112558752 | 50825.15602319059 |

### Downlink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum downlink throughput requirement | 1000000.0 |
| Fraction of time steps with any downlink violation | 0.0 |

Worst downlink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 822 | 822.0 | 1502592.2314966526 | 1 | 3 |
| 2 | 124 | 124.0 | 1770825.881867515 | 3 | 2 |
| 3 | 116 | 116.0 | 1885952.7463343837 | 0 | 1 |
| 4 | 469 | 469.0 | 1927120.5656841653 | 2 | 0 |
| 5 | 1362 | 1362.0 | 1955328.9550254154 | 3 | 2 |
| 6 | 88 | 88.0 | 1967366.3597223507 | 3 | 2 |
| 7 | 1000 | 1000.0 | 1988012.1140528931 | 3 | 5 |
| 8 | 898 | 898.0 | 2004777.1223966852 | 3 | 2 |
| 9 | 1227 | 1227.0 | 2007253.9661157704 | 0 | 1 |
| 10 | 697 | 697.0 | 2026780.2657828652 | 1 | 3 |

### Uplink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum uplink throughput requirement | 500000.0 |
| Fraction of time steps with any uplink violation | 0.0 |

Worst uplink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 899 | 899.0 | 1521711.8208708623 | 2 | 25 |
| 2 | 510 | 510.0 | 1535275.307673896 | 3 | 96 |
| 3 | 536 | 536.0 | 1645507.0987564786 | 0 | 69 |
| 4 | 173 | 173.0 | 1668159.9108205764 | 0 | 94 |
| 5 | 708 | 708.0 | 1675102.5787565839 | 0 | 86 |
| 6 | 500 | 500.0 | 1678817.8347538281 | 0 | 1 |
| 7 | 1264 | 1264.0 | 1690886.5553369396 | 0 | 56 |
| 8 | 1209 | 1209.0 | 1695196.192576862 | 0 | 9 |
| 9 | 119 | 119.0 | 1695929.870103729 | 0 | 35 |
| 10 | 1043 | 1043.0 | 1723806.2023580712 | 0 | 9 |

### Outage Constraint Deep Dive

| Item | Value |
| --- | --- |
| Outage target | 0.1 |
| Fraction of time steps exceeding outage target | 0.0 |
| Estimated outage probability mean | 0.0 |
| Estimated outage probability max | 0.0 |
| Estimated outage probability P95 | 0.0 |

### Base Station Transmit Power

| Series | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Macro base station | 20.95363456057034 | 1.9674011176994195 | 39.95397896525224 | 4.08808131235416 | 20.82218127721456 | 38.075394960885305 |
| Mean of pico base stations | 21.012861107556375 | 4.04326618248155 | 36.69983892187265 | 10.922003051403262 | 21.31936501494645 | 31.350169444485775 |

### Mobile Terminal Transmit Power (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal transmit power mean time series | 1.2288210722223853 | 1.1836693677017605 | 1.2754495747361085 | 1.2057033465040163 | 1.2291329842677654 | 1.2517426172264834 |

### Mobile Terminal Residual Energy (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal residual energy mean time series | 53262.962637766366 | 46746.17780104653 | 59850.18316746476 | 47394.59706887839 | 53265.753224582935 | 59176.318257491854 |

### Required Energy Threshold for Uplink Satisfaction (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Required energy threshold mean time series | 0.16330141552091892 | 0.025429168955735885 | 0.784076518905337 | 0.06102016360350858 | 0.1374966567130642 | 0.3527792430684285 |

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
| RUL_min | 500000.0 |
| zeta | 0.1 |
| Pbs_max | 40.0 |
| Pmt_max | 1.5 |
| B_DL_macro | 10000000.0 |
| B_UL_macro | 11000000.0 |
| B_DL_pico | 5000000.0 |
| B_UL_pico | 5500000.0 |
| users_mean_macro_dl | 15.0 |
| users_mean_macro_ul | 10.0 |
| users_mean_pico_dl | 8.0 |
| users_mean_pico_ul | 6.0 |
| solar_mean | 7.0 |
| solar_std | 2.0 |
| grid_cost | 1.0 |
| solar_cost | 0.2 |
| bs_batt_init | 8000.0 |
| bs_batt_max | 16000.0 |
| mu_charge | 0.9 |
| phi_discharge | 0.9 |
| mt_E_init_mean | 60000.0 |
| mt_E_max | 120000.0 |
| mt_Emin | 8000.0 |
| save_level | standard |
| plot_profile | exhaustive |
| plot_annotations | all |

## Plot Index

_No plots manifest found._

