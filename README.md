# ThesisSim Optimizer (Client Edition)
A thesis-based, simulation-driven optimizer for energy-aware heterogeneous cellular networks with QoS and uplink outage constraints.

---

## Table of Contents
- [1. What this project is](#1-what-this-project-is)
- [2. Thesis background in plain English](#2-thesis-background-in-plain-english)
- [3. The optimization problem](#3-the-optimization-problem)
- [4. What the simulator actually solves (important)](#4-what-the-simulator-actually-solves-important)
- [5. High-level architecture](#5-high-level-architecture)
- [6. Folder structure](#6-folder-structure)
- [7. File-by-file guide](#7-file-by-file-guide)
- [8. Simulation model details (what is simulated)](#8-simulation-model-details-what-is-simulated)
- [9. Policies and “optimization” (how decisions are made)](#9-policies-and-optimization-how-decisions-are-made)
- [10. Presets (scenario configurations)](#10-presets-scenario-configurations)
- [11. Running from GitHub](#11-running-from-github)
- [12. How to run a simulation](#12-how-to-run-a-simulation)
- [13. Understanding outputs](#13-understanding-outputs)
- [14. Every output file explained](#14-every-output-file-explained)
- [15. Every plot explained](#15-every-plot-explained)
- [16. Common troubleshooting](#16-common-troubleshooting)
- [17. Reproducibility and validation](#17-reproducibility-and-validation)

---

## 1. What this project is

This project is a **simulation and optimization framework** for a heterogeneous cellular network (HetNet) that includes:

- A macro base station (BS) and multiple pico BSs
- Downlink (DL) and uplink (UL) service
- Base-station energy provisioning from:
  - grid
  - solar
  - battery storage
- Mobile-terminal (MT) battery dynamics and uplink “outage” due to insufficient energy
- QoS constraints on:
  - downlink minimum throughput
  - uplink minimum throughput
  - uplink outage probability (a reliability constraint)

The simulator runs time-series experiments under uncertainty in:
- channel gains
- user load (number of active users)
- file sizes / bursty traffic
- solar harvest variability
- MT harvesting variability (optional, depending on config)

The “optimizer” does not directly solve a closed-form constrained optimization problem. Instead, it performs **policy parameter search**: it tries different policy parameters, simulates forward, scores outcomes, and returns the best feasible (or near-feasible) results.

---

## 2. Thesis background in plain English

The core thesis idea is:

> Minimize the total operating cost of base stations while still guaranteeing quality of service, especially protecting uplink reliability when mobile devices have limited battery energy.

Most classic cellular optimization problems focus on network-side metrics only (base-station cost, throughput). This thesis includes the **mobile battery** as a first-class constraint in uplink.

In uplink, even if the channel is good, a file upload can fail if the device battery energy is not enough to support the required transmission energy for the target minimum rate.

So the thesis introduces an uplink QoS concept that includes both:
- minimum uplink throughput
- probability of failure due to mobile battery constraints (outage)

This project implements those ideas in an end-to-end simulator, producing highly interpretable plots and run artifacts.

---

## 3. The optimization problem

The thesis-style problem can be summarized like this:

### Objective
Minimize the long-run operating cost of base stations:

- Energy cost depends on:
  - how much grid energy is used (priced)
  - how solar and battery reduce grid usage
  - base-station transmit power and fixed “support” power

### Constraints
At all relevant time instants, enforce:

- Downlink throughput constraint:
  - Each served user must meet minimum DL rate
- Uplink throughput constraint:
  - Each served user must meet minimum UL rate
- Uplink outage probability constraint:
  - The probability of uplink service disruption due to MT energy shortage must be below a threshold ζ

### Why uplink is special
Uplink success depends on:
- channel gain
- MT transmit power
- file size (bursty)
- MT residual energy distribution or realized residual energy state

So the uplink outage constraint couples communication and energy in a nontrivial way.

---

## 4. What the simulator actually solves (important)

In a mathematical thesis, you might “choose power variables directly” for each time step.

In this software, we instead choose **policy parameters**. Each policy is a decision rule:

- Inputs:
  - channel gains
  - thresholds
  - bounds
  - demand context (user counts, SOC, tariff)
- Output:
  - BS transmit power vector
  - MT transmit power vector
  - optionally: BS activation intent (ON/OFF)

Then, the simulator runs forward with those decisions and evaluates:

- total cost
- violation rates for DL and UL throughput constraints
- outage estimate
- feasibility and penalized score

So the “optimization” is:

> Find policy parameter values that yield low cost while satisfying constraints as measured by simulation-time estimates.

This approach is extremely practical for real systems because it produces deployable policies and realistic time-series behavior.

---

## 5. High-level architecture

Conceptually the project is layered like this:

1. **UI / Configuration**
   - Load a preset or manual configuration
   - Validate config and present warnings or errors
   - Launch simulation runs

2. **Simulation Engine**
   - Generates stochastic processes (load, channel, solar, MT energy)
   - Applies policies at each time step to select powers and activation
   - Tracks energy flows, throughput, outages, constraints

3. **Metrics and Scoring**
   - Summarizes outcomes: cost, outage estimate, violation rates
   - Computes feasibility and penalized objective score
   - Supports optimizer reporting

4. **Run Artifact Manager**
   - Writes:
     - JSON summaries
     - NPZ time-series arrays
     - plots and manifests
     - Markdown report
   - Ensures runs are reproducible and self-contained

---

## 6. Folder structure

```
thesis_simulator_v5/
  main.py
  README.md
  requirements.txt

  presets/
    Balanced Feasible Baseline.json
    Energy-Starved Network.json
    Manual (no preset).json
    Physically Infeasible Case.json
    Solar-Rich Network.json
    UL Stress Scenario.json

  runs/
    YYYY-MM-DD/
      HH-MM-SS_run_XXXX/
        params.json
        summary.json
        meta.json
        preflight.json
        artifacts.json
        plots.json
        plots_legacy.json
        report.md
        timeseries.npz
        (optional) aggregates.npz
        (optional) diagnostics.npz
        plots/
          overview/
          channels/
          load/
          power/
          throughput/
          outage/
          constraints/
          mobile_terminal/
          optimizer/

  src/
    config_schema.py
    validators.py
    ui_pyqt.py
    sim_engine.py
    policy.py
    thesis_equations.py
    metrics.py
    models.py
    plotting.py
    run_manager.py
```

---

## 7. File-by-file guide

This section explains every top-level file and every `src/` module.

### 7.1 Top-level files

#### `main.py`
Entry point. Adds `src/` to `sys.path` so imports work regardless of current working directory, then launches the PyQt UI.

Typical usage is just:

```
python main.py
```

#### `requirements.txt`
Python dependencies. Install using:

```
pip3 install -r requirements.txt
```

#### `README.md`
This document.

---

### 7.2 `presets/` folder
Scenario configurations as JSON files. Each preset is a fully specified simulation configuration and also indirectly documents typical parameter regimes:

- **Balanced Feasible Baseline.json**
  A sane default where constraints should generally be satisfiable without extreme cost.
- **Energy-Starved Network.json**
  Low solar, small battery, expensive grid, or high load. Designed to stress feasibility.
- **Solar-Rich Network.json**
  High solar availability. Shows cost reduction through harvesting.
- **UL Stress Scenario.json**
  Specifically stresses uplink. Often creates high outage pressure or UL violations.
- **Physically Infeasible Case.json**
  Intentionally violates physical constraints or makes QoS unattainable. Used to test validators and error handling.
- **Manual (no preset).json**
  Default configuration used if no preset is chosen.

Presets are the primary way to run reproducible experiments without hand-tuning dozens of parameters.

---

### 7.3 `src/` folder

#### `src/config_schema.py`
Defines:
- Parameter groups for the UI
- Types, ranges, default values
- Backward-compatible alias mapping between old and new config keys
- Default config load behavior:
  - Prefer `Manual (no preset).json`
  - Fall back to schema defaults if missing

This file is crucial because it defines the contract between:
- JSON configuration
- UI controls
- simulator runtime expectations

It also defines outage estimator modes and outage event definitions.

#### `src/validators.py`
Performs config validation before running:
- Hard errors that prevent simulation
- Warnings that indicate likely nonsense (unit mismatch, impossible targets)
- Optimizer constraint tolerance sanity checks

In practical terms:
- If the client enters dangerous settings, the validator prevents wasting time and producing misleading outputs.

#### `src/ui_pyqt.py`
The PyQt GUI:
- Lets user choose preset
- Shows configuration fields grouped by schema
- Runs the simulation and displays:
  - progress
  - run results
  - artifact links
  - plot browser
  - run summaries
- Manages the user workflow for:
  - quick experiments
  - optimizer sweeps
  - post-run inspection

#### `src/sim_engine.py`
The heart of the simulator. It:
- Creates and evolves stochastic state:
  - load and demand
  - channels
  - MT energy
  - BS energy (grid, solar, battery)
- Calls policies every time step:
  - BS power selection
  - MT power selection
  - optional BS activation intent
- Applies an explicit **BS activation state machine** (startup delays, hysteresis)
- Computes:
  - DL and UL rates via Shannon-like models
  - outages (event-based plus estimator)
  - violation indicators
  - costs
- Produces time-series arrays and diagnostics outputs

This file is where the thesis becomes a simulated system.

#### `src/policy.py`
Defines decision policies. It supports:
- Power-only selection (older API)
- Activation-aware selection returning a structured action object (new API)

Policies include families such as:
- threshold-based
- soft-threshold
- channel inversion like
- cost-aware
- demand-aware
- risk-aware (SOC-aware backoff)
- two-stage (activation stage + power stage)
- hysteresis-based activation

It also provides utilities for optimizer exploration:
- stage-1 LHS sampling
- adaptive local refinement around good anchors
- parameter spaces and correlated sampling rules

#### `src/thesis_equations.py`
Math module implementing the thesis equations in a numerically safe way.

Examples of what it contains:
- BS power model
- MT power model
- DL and UL rate equations
- UL required energy threshold \(E_{sat}\)
- constraint check functions for DL, UL, outage
- outage probability estimation logic (integral form interpreted via sampling)

This file is the “single source of truth” for the thesis-level formulas.

#### `src/metrics.py`
Takes simulation outputs and computes:
- total cost and cost breakdown
- outage estimate summary
- DL and UL violation rates
- feasibility flags
- penalized score and ranking metrics
- optimizer trial summaries

The optimizer plots and best-feasible selection are driven by these computed metrics.

#### `src/models.py`
Defines dataclasses and typed structures like:
- `SimConfig`
- `SimOutputs`
- `RunSummary`
- `RunBundle`

This file ensures internal consistency and makes it easier to serialize to JSON.

#### `src/plotting.py`
Plot generation module. It:
- produces all PNG plots under `plots/`
- supports plot manifests
- organizes plots into thematic subfolders
- ensures plots are consistently labeled and saved

#### `src/run_manager.py`
Responsible for run directory creation and saving artifacts:
- `params.json`, `summary.json`, `meta.json`, `preflight.json`
- `timeseries.npz` and optional `aggregates.npz`, `diagnostics.npz`
- `report.md`
- `plots.json`, `plots_legacy.json`
- `artifacts.json` index for UI

Also includes robust run loading for post-hoc inspection.

---

## 8. Simulation model details (what is simulated)

### 8.1 Time discretization
The simulation uses discrete time steps. Conceptually:
- A “long interval” corresponds to slow traffic pattern changes
- A “short interval” corresponds to fast fading and short-term demand fluctuations

In code, the simulator runs a sequence of time steps `t = 0..T-1` with a step duration `kappa` (seconds or minutes depending on configuration).

### 8.2 Base station power model
Each BS has:
- fixed support power (cooling, power supply, baseband overhead)
- transmit power multiplied by a slope factor (linear approximation)

This corresponds to the thesis BS power model:
- Active: \(P_{support} + \Delta P_{trans}\)
- Standby: \(P_{idle}\)

### 8.3 Mobile terminal power and energy model
Each MT has:
- transmit power decision
- transmission efficiency term
- circuit power (idle baseline)
- rate-dependent circuit term

MT energy evolves by:
- previous energy
- plus harvesting (optional)
- minus consumption from UL activity

The simulator clips MT energy to:
- 0 at the bottom
- `E_max` at the top

This avoids unphysical negative energy and unrealistic infinite energy.

### 8.4 Channel model
The simulator generates:
- downlink channel gains over time for each BS
- uplink channel gains over time for each BS and/or MT

These are treated as stochastic processes whose distribution parameters are defined in config.

### 8.5 User demand model (bursty traffic)
Demand is generated per time step:
- number of DL users per BS
- number of UL users per BS

The file-size variability (bursty traffic) is consistent with the thesis idea of using heavy-tailed or hyper-exponential models to represent “mice vs elephant” flows.

The simulator uses this to compute probability-of-service style terms and/or outage events depending on selected outage definition.

### 8.6 Energy provisioning at BS (grid, solar, battery)
At each time step:
1. Solar energy is applied to load first
2. Battery discharge supplies remaining load subject to discharge limits and efficiency
3. Grid supplies remaining load
4. Leftover solar can charge the battery subject to charge limits and efficiency
5. Optional grid charging can charge battery when:
   - price is below a threshold
   - SOC is below target
   - max grid charging power is respected

This is exactly how you would implement constraints (9)-(13) as operational control rules.

---

## 9. Policies and “optimization” (how decisions are made)

### 9.1 What a “policy” is
A policy is a deterministic or randomized rule that maps the current system state to decisions:

Inputs may include:
- channel gain
- power thresholds
- user counts and demand
- battery SOC
- price signal (tariff)
- previous active state and hysteresis timers

Outputs include:
- BS transmit power vector per BS
- MT transmit power vector (or proxy)
- optional activation intent per BS

### 9.2 Policy families (conceptual)
The simulator supports policies aligned with the thesis discussion:

- **Threshold-based distribution**
  - Select power above a computed threshold
  - Often independent of channel, or only weakly dependent
- **Channel inversion like**
  - Choose higher power when channel is worse, to keep received power or rate stable
- **Cost-aware**
  - Use tariff and SOC to reduce cost when grid is expensive
- **Risk-aware**
  - Back off power and/or change activation strategy when SOC is low
- **Demand-aware**
  - Activate more BSs when demand is high, fewer when demand is low
- **Two-stage**
  - Stage 1 chooses activation
  - Stage 2 chooses power

### 9.3 What “the optimizer” does
The optimizer performs:
- exploratory sampling of policy parameters (often using LHS)
- simulation evaluation of each sampled parameter set
- ranking by a penalized objective score:
  - raw cost
  - plus penalties for violating constraints beyond tolerance
- selection of:
  - best feasible candidate
  - best near-feasible candidate (useful for diagnosis)

This generates a Pareto style view:
- cost vs outage
- feasibility vs trial
- penalized score vs trial

---

## 10. Presets (scenario configurations)

Presets exist because a complete configuration includes many parameters:
- time horizon
- channel distributions
- battery capacities
- solar scaling
- pricing
- load intensities
- QoS targets
- outage estimator modes and thresholds
- optimizer settings

Each preset is a reproducible “experiment”.

Recommended usage pattern:
- start with Balanced Feasible Baseline
- validate the system
- then move to stress scenarios to demonstrate system behavior:
  - energy-starved
  - UL stress
  - solar-rich
  - physically infeasible

---

## 11. Running from GitHub

### 11.1 Clone the repository
```
git clone https://github.com/danyalwg/thesis-sim-optimizer.git
```

### 11.2 Go into Project Directory

```
cd thesis-sim-optimizer
```

### 11.3 Install dependencies
```
pip3 install -r requirements.txt
```

### 11.4 Run the application (GUI)
```
python main.py
```

---

## 12. How to run a simulation

### 12.1 GUI workflow (standard)
1. Launch `python main.py`
2. Choose a preset
3. Review config parameters
4. Run simulation
5. Inspect:
   - report
   - summary
   - plots
   - timeseries arrays

### 12.2 Headless workflow (if supported in your build)
If your current build includes only GUI entry, then headless runs should be added as a small wrapper in the future.

If a headless entry exists in your client build, the typical pattern is:
```
python -m src.sim_engine --preset presets/Balanced\ Feasible\ Baseline.json
```
If that command does not exist in your current version, use GUI mode.

---

## 13. Understanding outputs

Each run produces a timestamped folder under:
- `runs/YYYY-MM-DD/HH-MM-SS_run_XXXX/`

This run folder is designed to be portable and self-contained:
- The configuration is saved (`params.json`)
- The computed summary is saved (`summary.json`)
- The complete time-series is saved (`timeseries.npz`)
- A human-readable report is saved (`report.md`)
- All plots are saved under `plots/`

---

## 14. Every output file explained

Inside each run folder:

### `params.json`
The exact simulation configuration used for the run.
This is the source of truth for reproducibility.

### `preflight.json`
Validation results from the validator:
- warnings
- errors
- normalization notes

If errors exist, the run may be aborted or marked infeasible.

### `meta.json`
Metadata about the run:
- timestamps
- schema versions
- optimizer metadata (trial counts, caches)
- save levels

### `summary.json`
Main numerical outcomes:
- total cost
- outage estimate summary
- constraint violation rates
- feasibility flags
- penalties and diagnosis suggestions

This is what you show in presentations and reports.

### `report.md`
Human-readable narrative report:
- configuration highlights
- objective and constraint summary
- feasibility diagnosis
- pointers to plots and artifacts

This is typically the first file a client reads.

### `timeseries.npz`
Compressed numpy archive containing key arrays over time.

Typical content includes arrays like:
- active/capable states
- p_bs, p_mt
- r_dl, r_ul
- outage events and PD estimates
- battery SOC and grid/solar/battery energy flows
- user counts per BS over time

### `aggregates.npz` (optional)
Aggregated arrays computed from timeseries to speed plotting or reporting.

### `diagnostics.npz` (optional)
Diagnostics counters and rates:
- violation counts
- binding rates
- clipping rates
- feasibility markers

### `plots.json`
Manifest listing plots by category and file path. Used by UI to browse plots.

### `plots_legacy.json`
Legacy plotting metadata for backwards compatibility.

### `artifacts.json`
Index for UI “Artifacts” tab describing which artifacts exist and how to open them.

---

## 15. Every plot explained

Plots are saved under `plots/` with consistent subfolders.
Below is the meaning of each plot filename family. The goal is that a reader can interpret results without reading code.

### 15.1 `plots/overview/`

#### `active_base_station_fraction_over_time.png`
Time-series of:
- fraction of BSs active at each time step

Interpretation:
- High values: network mostly ON, higher support power cost
- Low values: more sleeping BSs, lower cost, possible QoS risk

#### `distribution_of_active_base_station_fraction.png`
Histogram of active fraction values.

Interpretation:
- shows typical operating regime
- reveals whether activation is dynamic or stuck

#### `cost_per_time_step_over_time.png`
Time-series of per-step cost.

Interpretation:
- spikes often correspond to:
  - increased grid usage
  - increased transmit power
  - low solar periods
  - high demand periods

#### `distribution_of_cost_per_time_step.png`
Histogram of per-step cost.

Interpretation:
- shows cost variability
- heavy tail indicates occasional expensive intervals

#### `cumulative_cost_over_time.png`
Cumulative cost integral across time.

Interpretation:
- monotone curve, useful to compare runs quickly

#### `cost_vs_active_base_station_fraction.png`
Scatter or relationship plot between:
- active fraction and cost

Interpretation:
- shows how much activation controls cost
- reveals diminishing returns

---

### 15.2 `plots/channels/`

#### `downlink_channel_gain_over_time.png`
Time-series of DL channel gain(s).

Interpretation:
- demonstrates fading variability
- used to explain rate violations and power requirements

#### `uplink_channel_gain_over_time.png`
Time-series of UL channel gain(s).

#### `distribution_of_downlink_channel_gain.png`
Histogram of DL channel gains.

#### `distribution_of_uplink_channel_gain.png`
Histogram of UL channel gains.

Interpretation for both distributions:
- confirms channel model sanity
- helps explain feasibility of meeting QoS targets

---

### 15.3 `plots/load/`

#### `downlink_users_per_base_station_over_time.png`
Time-series of DL user count per BS.

Interpretation:
- illustrates traffic bursts and load imbalance

#### `uplink_users_per_base_station_over_time.png`
Time-series of UL user count per BS.

#### `distribution_of_downlink_users_per_base_station.png`
Histogram of DL users per BS across time.

#### `distribution_of_uplink_users_per_base_station.png`
Histogram of UL users per BS across time.

Interpretation:
- higher user counts reduce per-user bandwidth share
- can cause rate violations even if power is high

---

### 15.4 `plots/power/`

#### `base_station_transmit_power_over_time.png`
Time-series of BS transmit powers.

Interpretation:
- reflects policy behavior
- reveals saturation at min or max

#### `distribution_of_base_station_transmit_power.png`
Histogram of BS transmit power across time.

Interpretation:
- shows if policy often clips at bounds

#### `mobile_terminal_transmit_power_over_time.png`
Time-series of MT transmit power.

Interpretation:
- drives MT energy consumption and UL outage risk

#### `distribution_of_mobile_terminal_transmit_power.png`
Histogram of MT transmit power.

---

### 15.5 `plots/throughput/`

#### `downlink_throughput_over_time.png`
Time-series of achieved DL throughput.

Interpretation:
- compare against minimum DL requirement
- dips correspond to channel fades, overload, or low power decisions

#### `uplink_throughput_over_time.png`
Time-series of achieved UL throughput.

#### `distribution_of_downlink_throughput.png`
Histogram of DL throughput values.

#### `distribution_of_uplink_throughput.png`
Histogram of UL throughput values.

#### `distribution_of_downlink_throughput_margin.png`
Histogram of:
- achieved DL throughput minus required minimum

Interpretation:
- margin > 0 means satisfied
- margin < 0 means violated

#### `distribution_of_uplink_throughput_margin.png`
Same concept for UL.

---

### 15.6 `plots/outage/`

#### `estimated_outage_probability_over_time.png`
Time-series of the estimated outage probability \(P_D\) (or its estimator).

Interpretation:
- must stay below ζ to satisfy outage constraint
- estimator smoothing mode affects how quickly it reacts

#### `distribution_of_estimated_outage_probability.png`
Histogram of estimated outage probability.

Interpretation:
- shows whether system is consistently safe or frequently risky

#### `outage_margin_over_time.png`
Time-series of:
- ζ minus outage estimate

Interpretation:
- positive margin means safe
- negative margin means violation

#### `distribution_of_outage_margin.png`
Histogram of outage margin.

#### `required_energy_threshold_over_time.png`
Time-series of required UL energy threshold (proxy for \(E_{sat}\)).

Interpretation:
- higher required energy means UL is harder to satisfy
- driven by rate targets, channel gain, bandwidth share

#### `mobile_energy_vs_required_energy_threshold.png`
Compares MT energy state against required threshold.

Interpretation:
- when MT energy < threshold, energy-based outage triggers

---

### 15.7 `plots/constraints/`

These plots answer: “Are constraints being violated?”

#### `any_downlink_minimum_rate_violation_over_time.png`
Binary time-series: any DL min-rate violation exists in step.

Interpretation:
- if it frequently equals 1, DL QoS is failing

#### `any_uplink_minimum_rate_violation_over_time.png`
Binary time-series: any UL min-rate violation exists in step.

#### `any_infeasibility_over_time.png`
Binary time-series: any infeasibility condition exists.

Interpretation:
- infeasibility includes energy contradictions, invalid states, or forced failure conditions

---

### 15.8 `plots/mobile_terminal/`

#### `mobile_terminal_residual_energy_over_time.png`
Time-series of MT residual energy.

Interpretation:
- downward drift indicates net energy deficit
- clipping at zero indicates severe outage risk regime

#### `distribution_of_mobile_terminal_residual_energy.png`
Histogram of MT energy.

Interpretation:
- reveals whether most MTs are safe or many are near depletion

---

### 15.9 `plots/optimizer/`
These appear when running multi-trial policy search.

#### `best_feasible_objective_value_vs_trial.png`
Tracks best feasible cost found as trials progress.

Interpretation:
- decreasing curve indicates optimizer is improving

#### `feasibility_vs_trial.png`
Feasible or infeasible per trial.

Interpretation:
- useful to see whether parameter space is mostly feasible

#### `penalized_score_vs_trial.png`
Penalized score includes cost plus penalties for violations.

Interpretation:
- shows how “bad” infeasible points are relative to feasible points

#### `violation_rates_vs_trial.png`
Shows violation rates per trial, often including:
- DL violation rate
- UL violation rate
- outage violation rate

Interpretation:
- indicates which constraint binds most often

#### `pareto_frontier_outage_vs_cost.png`
Cost vs outage tradeoff view.

Interpretation:
- shows the best-known achievable curve
- reveals if reducing outage sharply increases cost

#### `total_cost_vs_outage_estimate.png`
Scatter of trials in cost-outage space.

Interpretation:
- combined with frontier, shows exploration coverage

---

## 16. Common troubleshooting

### GUI does not start
- Ensure dependencies installed:
  ```
  pip3 install -r requirements.txt
  ```
- Ensure PyQt is installed (it should be in requirements).

### “Non-finite rates” warnings or crashes
This usually means:
- invalid channel gains (0, NaN)
- impossible rate targets for given bandwidth and power bounds
- unit mismatch in `kappa`, `N0`, or gain scales

Fix:
- start with Balanced Feasible Baseline preset
- verify channel gain distributions are realistic
- lower minimum rate targets

### Outage stays exactly zero but DL/UL violations exist
This indicates:
- outage event definition is disconnected from rate violation logic
- outage estimator settings may not be aligned with “what counts as outage”

Fix:
- use outage_event_definition = `any_qos_or_energy`
- confirm outage estimator mode and scope

### Everything is always feasible, always all BS ON
This can happen if:
- activation is disabled
- policy always activates everything
- hysteresis thresholds prevent switching

Fix:
- enable activation logic and choose an activation-aware policy
- adjust hysteresis thresholds and minimum up/down steps

---

## 17. Reproducibility and validation

### Reproducibility
Every run saves:
- configuration (`params.json`)
- random seed in config
- time-series outputs (`timeseries.npz`)
- summary (`summary.json`)
- plots and report

So a run can be reproduced by:
1. loading `params.json`
2. setting the same seed
3. re-running simulation

### Validation approach (recommended client method)
Use presets as validation tests:

- Balanced Feasible Baseline:
  - should generally be feasible and show reasonable cost
- Physically Infeasible Case:
  - should trigger errors or strong infeasibility
- Energy-Starved Network:
  - should show battery empty events and higher grid usage
- Solar-Rich Network:
  - should show reduced cost via solar and battery charging
- UL Stress Scenario:
  - should show increased UL outage pressure and/or UL violations

---


---

## Appendix A: Quick-start commands

### Install and run

```
git clone https://github.com/danyalwg/thesis-sim-optimizer.git
```
```
cd thesis-sim-optimizer
```

```
pip3 install -r requirements.txt
```
```
python main.py
```

### Typical workflow
- Select `Balanced Feasible Baseline`
- Run
- Open run folder in `runs/`
- Read `report.md`
- Inspect:
  - `overview/`
  - `outage/`
  - `constraints/`
  - `optimizer/` (if optimization enabled)

---

## Appendix B: Glossary

- **BS:** Base Station (macro or pico)
- **MT:** Mobile Terminal (user device)
- **DL:** Downlink (BS → MT)
- **UL:** Uplink (MT → BS)
- **QoS:** Quality of Service
- **Outage:** Uplink service disruption due to QoS violation and/or energy insufficiency (definition configurable)
- **SOC:** State of charge (battery normalized level)
- **Estimator:** Method used to estimate outage probability from events (empirical mean, EWMA, windowed mean, etc.)
- **Feasible:** Run/trial satisfies constraints within configured tolerances
- **Penalized score:** Objective cost plus penalties for violating constraints

---


---

End of README.
