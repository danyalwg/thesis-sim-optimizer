# Thesis Simulator Run Report

## Executive Summary

| Item | Value |
| --- | --- |
| Feasible (according to run summary) | False |
| Total cost | 34765397.961214796 |
| Objective value | 34765397.961214796 |
| Penalized score | 34765397.961214796 |
| Save level | standard |
| Plot profile | exhaustive |
| Plot annotations | all |

## Run Information

| Field | Value |
| --- | --- |
| Run directory | `D:\personal projects\sir_mohsin_thesis\thesis_simulator_v5\runs\2026-02-25\15-13-20_run_0005` |
| Generated at | 2026-02-25 15:13:20 |
| Schema version | `2.8.0` |
| Preset | Physically Infeasible Case |
| Mode | optimize |
| Seed | 5 |

## Optimizer Summary

| Key | Value |
| --- | --- |
| best_feasible_found | False |
| best_objective | None |
| best_penalized | 40060620.18343702 |
| trials_file | None |
| n_trials_saved | 0 |

### Derived Trial Summary (normalized)

| Metric | Value |
| --- | --- |
| n_trials | 250 |
| feasible_count | 0 |
| feasible_rate | 0.0 |
| best_feasible_found | False |
| best_feasible_raw_objective | None |
| best_feasible_penalized_score | None |
| best_feasible_trial_index | None |
| best_near_feasible_distance | None |
| best_near_feasible_trial_index | None |

### Constraint Feasibility Rates Across Trials

| Constraint | Feasibility rate |
| --- | --- |
| overall | 0.0 |
| dl | None |
| ul | None |
| outage | None |
| infeasible_fraction | None |

## Summary Metrics

| Metric | Value |
| --- | --- |
| total_cost | 34765397.961214796 |
| objective | 34765397.961214796 |
| raw_objective | 34765397.961214796 |
| penalized | 34765397.961214796 |
| penalized_score | 34765397.961214796 |
| penalty_total | 0.0 |
| penalty_dl | 0.0 |
| penalty_ul | 0.0 |
| penalty_outage | 0.0 |
| penalty_infeasible | None |
| avg_outage_proxy | 1.0 |
| outage_mean | 1.0 |
| outage_excess | 0.9 |
| pd_est_mean | 1.0 |
| pd_est_max | 0.0 |
| dl_violation_rate | 1.0 |
| ul_violation_rate | 1.0 |
| dl_any_violation_rate | 0.0 |
| ul_any_violation_rate | 0.0 |
| infeasible_fraction | 0.0 |
| near_feasible_distance | None |
| numerical_warning | False |

## Constraint Diagnosis

### Top failing constraints

| Constraint | Value | Limit | Excess |
| --- | --- | --- | --- |
| downlink violation rate near zero | 1.0 | 0.0 | 1.0 |
| uplink violation rate near zero | 1.0 | 0.0 | 1.0 |
| avg_outage_proxy <= outage target | 1.0 | 0.1 | 0.9 |

### Suggested fixes

- Relax outage target or increase mobile terminal energy budget.
- Increase mt_E_init_mean and/or mt_E_max (mobile terminal battery capacity).
- Enable mobile terminal harvesting (mt_harvest_mean > 0) if scenario supports it.
- Reduce minimum uplink throughput requirement or reduce uplink user load.
- Increase uplink bandwidth or increase mobile terminal maximum transmit power if physically allowed.
- Reduce minimum uplink throughput requirement or increase uplink bandwidth.
- Increase mobile terminal maximum transmit power or improve channel gains.
- Reduce uplink user load.
- Reduce minimum downlink throughput requirement or increase downlink bandwidth.
- Increase base station maximum transmit power or improve channel gains.

## Time Series Deep Dive

### Active Base Station Fraction

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Active base station fraction | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

### Cost per Time Step

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Cost per time step | 24142.63747306583 | 23475.2339749066 | 24217.318740608294 | 24113.479635993423 | 24142.462809730754 | 24174.762042823037 |

### Downlink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum downlink throughput requirement | 50000000.0 |
| Fraction of time steps with any downlink violation | 1.0 |

Worst downlink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 1145 | 1145.0 | -49626133.44351724 | 0 | 5 |
| 2 | 989 | 989.0 | -49532501.29229589 | 0 | 1 |
| 3 | 1182 | 1182.0 | -49510343.22031757 | 0 | 11 |
| 4 | 514 | 514.0 | -49480615.45793179 | 0 | 5 |
| 5 | 459 | 459.0 | -49445781.959504515 | 0 | 14 |
| 6 | 239 | 239.0 | -49435842.37408533 | 2 | 17 |
| 7 | 1320 | 1320.0 | -49424762.78668485 | 0 | 12 |
| 8 | 488 | 488.0 | -49414795.48070947 | 0 | 1 |
| 9 | 178 | 178.0 | -49410895.64176611 | 0 | 1 |
| 10 | 1349 | 1349.0 | -49409054.480273046 | 2 | 17 |

### Uplink Throughput and Violations

| Item | Value |
| --- | --- |
| Minimum uplink throughput requirement | 20000000.0 |
| Fraction of time steps with any uplink violation | 1.0 |

Worst uplink shortfall events (most negative margins):

| Rank | Time step | t value | Worst margin | Base station index | Mobile terminal index |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 | 10.0 | -19980113.50673952 | 0 | 18 |
| 2 | 965 | 965.0 | -19978939.116021484 | 0 | 5 |
| 3 | 946 | 946.0 | -19973525.797377083 | 0 | 4 |
| 4 | 1227 | 1227.0 | -19971276.03738781 | 0 | 4 |
| 5 | 705 | 705.0 | -19970048.473165765 | 0 | 12 |
| 6 | 1379 | 1379.0 | -19969136.75391616 | 0 | 5 |
| 7 | 446 | 446.0 | -19968874.99836119 | 0 | 21 |
| 8 | 797 | 797.0 | -19968038.154284935 | 0 | 4 |
| 9 | 1003 | 1003.0 | -19966043.18138351 | 0 | 1 |
| 10 | 792 | 792.0 | -19965761.410616923 | 0 | 15 |

### Outage Constraint Deep Dive

| Item | Value |
| --- | --- |
| Outage target | 0.1 |
| Fraction of time steps exceeding outage target | 1.0 |
| Estimated outage probability mean | 1.0 |
| Estimated outage probability max | 1.0 |
| Estimated outage probability P95 | 1.0 |

First outage target exceedances:

| Rank | Time step | t value | Estimated outage probability |
| --- | --- | --- | --- |
| 1 | 0 | 0.0 | 1.0 |
| 2 | 1 | 1.0 | 1.0 |
| 3 | 2 | 2.0 | 1.0 |
| 4 | 3 | 3.0 | 1.0 |
| 5 | 4 | 4.0 | 1.0 |
| 6 | 5 | 5.0 | 1.0 |
| 7 | 6 | 6.0 | 1.0 |
| 8 | 7 | 7.0 | 1.0 |
| 9 | 8 | 8.0 | 1.0 |
| 10 | 9 | 9.0 | 1.0 |

### Base Station Transmit Power

| Series | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Macro base station | 8.0 | 8.0 | 8.0 | 8.0 | 8.0 | 8.0 |
| Mean of pico base stations | 8.0 | 8.0 | 8.0 | 8.0 | 8.0 | 8.0 |

### Mobile Terminal Transmit Power (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal transmit power mean time series | 0.19999999999999954 | 0.1999999999999995 | 0.1999999999999995 | 0.1999999999999995 | 0.1999999999999995 | 0.1999999999999995 |

### Mobile Terminal Residual Energy (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile terminal residual energy mean time series | 16064.281412905259 | 14.42970300107628 | 40020.39187584981 | 126.10177362458579 | 14699.413833820714 | 37488.31636823252 |

### Required Energy Threshold for Uplink Satisfaction (mean over mobile terminals)

| Metric | Mean | Min | Max | P05 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Required energy threshold mean time series | 4008893308469972.5 | 97980024638896.98 | 3.371647438315265e+16 | 854634292049835.8 | 3344727933318411.0 | 9029843421289820.0 |

## Preflight Checks

- Errors: **0**
- Warnings: **3**

### Warnings

- infeasible_frac_tol=0 is very strict for stochastic simulations.
- DL QoS likely hard at mean macro load: approximate required BS power exceeds Pbs_max by >2×.
- UL QoS likely hard at mean macro load: approximate required MT power exceeds Pmt_max by >2×.

## Key Parameters

| Parameter | Value |
| --- | --- |
| RDL_min | 50000000.0 |
| RUL_min | 20000000.0 |
| zeta | 0.1 |
| Pbs_max | 8.0 |
| Pmt_max | 0.2 |
| B_DL_macro | 5000000.0 |
| B_UL_macro | 5000000.0 |
| B_DL_pico | 2000000.0 |
| B_UL_pico | 2000000.0 |
| users_mean_macro_dl | 20.0 |
| users_mean_macro_ul | 15.0 |
| users_mean_pico_dl | 10.0 |
| users_mean_pico_ul | 8.0 |
| solar_mean | 0.5 |
| solar_std | 0.2 |
| grid_cost | 1.0 |
| solar_cost | 0.2 |
| bs_batt_init | 200.0 |
| bs_batt_max | 2000.0 |
| mu_charge | 0.9 |
| phi_discharge | 0.9 |
| mt_E_init_mean | 40000.0 |
| mt_E_max | 60000.0 |
| mt_Emin | 5000.0 |
| save_level | standard |
| plot_profile | exhaustive |
| plot_annotations | all |

## Plot Index

_No plots manifest found._

