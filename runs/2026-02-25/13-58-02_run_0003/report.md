# Thesis Simulator Run Report

## Executive Summary

| Item | Value |
| --- | --- |
| Feasible (according to run summary) | True |
| Total cost | 105729740.80669948 |
| Objective value | 105729740.80669948 |
| Penalized score | 105729740.80669948 |
| Save level | standard |
| Plot profile | exhaustive |
| Plot annotations | all |

## Run Information

| Field | Value |
| --- | --- |
| Run directory | `D:\personal projects\sir_mohsin_thesis\thesis_simulator_v5\runs\2026-02-25\13-58-02_run_0003` |
| Generated at | 2026-02-25 13:58:03 |
| Schema version | `2.8.0` |
| Preset | Energy-Starved Network |
| Mode | optimize |
| Seed | 3 |

## Optimizer Summary

| Key | Value |
| --- | --- |
| best_feasible_found | True |
| best_objective | 105729740.80669948 |
| best_penalized | 105729740.80669948 |
| trials_file | None |
| n_trials_saved | 0 |

### Derived Trial Summary (normalized)

| Metric | Value |
| --- | --- |
| n_trials | 200 |
| feasible_count | 7 |
| feasible_rate | 0.035 |
| best_feasible_found | True |
| best_feasible_raw_objective | 105729740.80669948 |
| best_feasible_penalized_score | 105729740.80669948 |
| best_feasible_trial_index | None |
| best_near_feasible_distance | None |
| best_near_feasible_trial_index | None |

### Constraint Feasibility Rates Across Trials

| Constraint | Feasibility rate |
| --- | --- |
| overall | 0.035 |
| dl | None |
| ul | None |
| outage | None |
| infeasible_fraction | None |

## Summary Metrics

| Metric | Value |
| --- | --- |
| total_cost | 105729740.80669948 |
| objective | 105729740.80669948 |
| raw_objective | 105729740.80669948 |
| penalized | 105729740.80669948 |
| penalized_score | 105729740.80669948 |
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
| Cost per time step | 73423.43111576352 | 44796.825740968074 | 110519.17777002847 | 55237.907797081396 | 72276.18002877934 | 94615.25476774444 |

### Downlink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum downlink throughput requirement | 800000.0 |
| Fraction of time steps with any downlink violation | 0.0 |

Worst downlink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 611 | 611.0 | 1143990.7852048452 | 0 | 1 |
| 2 | 121 | 121.0 | 1295773.388679718 | 1 | 2 |
| 3 | 978 | 978.0 | 1308828.316884906 | 1 | 13 |
| 4 | 1124 | 1124.0 | 1372801.858586609 | 0 | 3 |
| 5 | 1433 | 1433.0 | 1389070.8986153835 | 0 | 3 |
| 6 | 333 | 333.0 | 1415871.1627619644 | 0 | 3 |
| 7 | 1283 | 1283.0 | 1451416.4578260276 | 0 | 1 |
| 8 | 1153 | 1153.0 | 1455978.611751705 | 0 | 9 |
| 9 | 1161 | 1161.0 | 1481221.7569463253 | 2 | 24 |
| 10 | 128 | 128.0 | 1488754.6290447963 | 0 | 1 |

### Uplink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum uplink throughput requirement | 400000.0 |
| Fraction of time steps with any uplink violation | 0.0 |

Worst uplink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 1213 | 1213.0 | 948589.3609732138 | 2 | 24 |
| 2 | 1250 | 1250.0 | 963857.8106763388 | 0 | 43 |
| 3 | 3 | 3.0 | 1092420.1349045597 | 0 | 37 |
| 4 | 129 | 129.0 | 1103803.9080118118 | 0 | 81 |
| 5 | 61 | 61.0 | 1112245.233875601 | 0 | 123 |
| 6 | 783 | 783.0 | 1187167.8711708684 | 0 | 144 |
| 7 | 1016 | 1016.0 | 1195699.7209387424 | 0 | 36 |
| 8 | 1201 | 1201.0 | 1220072.6020484113 | 0 | 11 |
| 9 | 248 | 248.0 | 1251924.2549222824 | 0 | 132 |
| 10 | 618 | 618.0 | 1258185.5784625541 | 0 | 6 |

### Outage Constraint Deep Dive

| Item | Value |
| --- | --- |
| Outage target | 0.25 |
| Fraction of time steps exceeding outage target | 0.0 |
| Estimated outage probability mean | 0.0 |
| Estimated outage probability max | 0.0 |
| Estimated outage probability P95 | 0.0 |

### Base Station Transmit Power

| Series | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Macro base station | 16.78968339871206 | 1.247438685638337 | 31.988604195262862 | 3.2594493890189145 | 17.019032826029985 | 30.46308241715764 |
| Mean of pico base stations | 16.74637644674828 | 2.3813171983548287 | 31.421275854381832 | 8.101501780228679 | 16.700345547210077 | 25.46571810915251 |

### Mobile Terminal Transmit Power (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal transmit power mean time series | 0.9416620096512879 | 0.897667036396932 | 0.9832222914391895 | 0.9219889789822509 | 0.9418997818811394 | 0.9612773713046551 |

### Mobile Terminal Residual Energy (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal residual energy mean time series | 49209.973234164114 | 28372.760408792128 | 69976.14807875078 | 30439.004390667535 | 49231.09252813597 | 67913.4401475813 |

### Required Energy Threshold for Uplink Satisfaction (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Required energy threshold mean time series | 0.18400712295631333 | 0.033563340579602204 | 1.016990089403342 | 0.07176032256876998 | 0.15356770990520946 | 0.39087402138447347 |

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
| RDL_min | 800000.0 |
| RUL_min | 400000.0 |
| zeta | 0.25 |
| Pbs_max | 32.0 |
| Pmt_max | 1.2 |
| B_DL_macro | 10000000.0 |
| B_UL_macro | 11000000.0 |
| B_DL_pico | 5000000.0 |
| B_UL_pico | 5500000.0 |
| users_mean_macro_dl | 20.0 |
| users_mean_macro_ul | 16.0 |
| users_mean_pico_dl | 10.0 |
| users_mean_pico_ul | 8.0 |
| solar_mean | 1.2 |
| solar_std | 0.6 |
| grid_cost | 2.5 |
| solar_cost | 0.2 |
| bs_batt_init | 2000.0 |
| bs_batt_max | 6500.0 |
| mu_charge | 0.9 |
| phi_discharge | 0.9 |
| mt_E_init_mean | 70000.0 |
| mt_E_max | 130000.0 |
| mt_Emin | 8000.0 |
| save_level | standard |
| plot_profile | exhaustive |
| plot_annotations | all |

## Plot Index

_No plots manifest found._

