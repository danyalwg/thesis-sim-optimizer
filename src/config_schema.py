from __future__ import annotations

"""
Parameter schema for the PyQt6 UI.

This file defines:
- which parameters exist,
- how they appear in the UI (labels, types, ranges),
- and how presets are loaded.

Behavior:
- default_config_dict() loads the "Manual (no preset)" JSON as the canonical initial config.
- get_preset_bundle(name) loads JSON for that preset and returns a dict (can be {}).
- If a preset JSON file is missing or empty -> returns {} and does nothing.

Updated (thesis diagnostics + realism controls):
- Explicit BS activation/sleep policy controls
- Outage estimator controls (empirical / EWMA / windowed)
- Traffic continuity / queue controls
- Diagnostics and warning/error handling controls
- Additional instrumentation toggles
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import math


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    ptype: str  # "int", "float", "bool", "enum"
    default: Any
    unit: str
    rng: Optional[Tuple[float, float]]  # (min, max) for numeric; inclusive in UI widgets
    step: Optional[float]
    choices: Optional[List[str]]
    description: str
    affects: str  # equations / model pieces


# ==========================================================
# Preset names (UI dropdown)
# ==========================================================
PRESET_MANUAL = "Manual (no preset)"
PRESET_BALANCED = "Balanced Feasible Baseline"
PRESET_UL_STRESS = "UL Stress Scenario"
PRESET_ENERGY_STARVED = "Energy-Starved Network"
PRESET_SOLAR_RICH = "Solar-Rich Network"
PRESET_INFEASIBLE = "Physically Infeasible Case"

PRESET_NAMES: List[str] = [
    PRESET_MANUAL,
    PRESET_BALANCED,
    PRESET_UL_STRESS,
    PRESET_ENERGY_STARVED,
    PRESET_SOLAR_RICH,
    PRESET_INFEASIBLE,
]


def get_preset_names() -> List[str]:
    return list(PRESET_NAMES)


# ==========================================================
# Preset JSON loading
# ==========================================================
def _project_root_from_here() -> Path:
    # src/config_schema.py -> project root is ../
    return Path(__file__).resolve().parent.parent


def presets_dir() -> Path:
    return _project_root_from_here() / "presets"


def _sanitize_filename(name: str) -> str:
    """
    Make a Windows-safe filename. Preset names contain spaces and parentheses (fine),
    but remove characters illegal on Windows: \\ / : * ? " < > |
    """
    bad = '\\/:*?"<>|'
    out = "".join("_" if c in bad else c for c in name)
    return out.strip()


def preset_json_path(preset_name: str) -> Path:
    return presets_dir() / f"{_sanitize_filename(preset_name)}.json"


def _read_json_dict(p: Path) -> Dict[str, Any]:
    """
    Read a JSON file and return a dict.
    - Missing file -> {}
    - Empty file -> {}
    - Non-dict JSON -> {}
    """
    try:
        if not p.exists():
            return {}
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            return {}
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_preset_bundle(preset_name: str) -> Dict[str, Any]:
    """
    Load overrides from presets/<preset_name>.json.

    - Unknown preset -> {}
    - Empty/missing file -> {}
    - Returns only key/value pairs from that JSON.

    Note:
    - If the JSON contains "preset": "<name>" and it does not match the selected name,
      we ignore it to avoid accidental cross-loading.
    """
    name = str(preset_name or "").strip()
    if name not in PRESET_NAMES:
        return {}

    p = preset_json_path(name)
    data = _read_json_dict(p)
    if not data:
        return {}

    declared = data.get("preset", None)
    if declared is not None and str(declared).strip() != name:
        return {}

    data["preset"] = name
    return data


# ==========================================================
# Param groups for UI
# ==========================================================
def get_param_groups() -> List[Tuple[str, List[ParamSpec]]]:
    """
    Returns grouped parameter specs to drive the PyQt UI.

    NOTE:
    - ParamSpec.default values are FALLBACKS only.
      The GUI loads defaults from presets/Manual (no preset).json via default_config_dict().
    """
    groups: List[Tuple[str, List[ParamSpec]]] = []

    # ==========================================================
    # Scenario Preset
    # ==========================================================
    groups.append(
        (
            "Scenario Preset",
            [
                ParamSpec(
                    "preset",
                    "Preset scenario",
                    "enum",
                    PRESET_MANUAL,
                    "",
                    None,
                    None,
                    PRESET_NAMES,
                    "Select a preset scenario.\n\n"
                    "Presets are loaded from JSON files in the presets/ folder.\n"
                    "Selecting a preset applies values from that preset JSON onto the current fields.",
                    "UI convenience (applies a configuration bundle)",
                ),
            ],
        )
    )

    # ==========================================================
    # Output / Saving
    # ==========================================================
    groups.append(
        (
            "Output / Saving",
            [
                ParamSpec(
                    "save_level",
                    "Run artifact save level",
                    "enum",
                    "standard",
                    "",
                    None,
                    None,
                    ["minimal", "standard", "debug"],
                    "Controls how many files are written into each run folder.\n\n"
                    "minimal: keeps only essentials (params, summary, report, timeseries.npz, plots, plots.json)\n"
                    "standard: minimal + meta.json + preflight.json\n"
                    "debug: standard + heavy debug artifacts (csv, diagnostics, environment, data quality, optimizer trials)",
                    "Run folder size and clutter control",
                ),
                ParamSpec(
                    "plot_profile",
                    "Plot profile",
                    "enum",
                    "thesis",
                    "",
                    None,
                    None,
                    ["minimal", "thesis", "debug", "exhaustive"],
                    "Controls how many plots are generated.\n\n"
                    "minimal: small set for quick inspection\n"
                    "thesis: thesis-grade set (recommended default)\n"
                    "debug: adds deeper diagnostics plots\n"
                    "exhaustive: very large set (can be slow and produce many files)",
                    "Plot volume control",
                ),
                ParamSpec(
                    "plot_annotations",
                    "Plot annotations",
                    "enum",
                    "thresholds",
                    "",
                    None,
                    None,
                    ["none", "peaks", "thresholds", "all"],
                    "Controls red markers and annotations on plots.\n\n"
                    "none: no markers\n"
                    "peaks: mark maxima and minima\n"
                    "thresholds: mark threshold crossings (requirements, targets)\n"
                    "all: peaks + thresholds",
                    "Plot readability and emphasis",
                ),
                ParamSpec(
                    "export_svg",
                    "Export plots as SVG",
                    "bool",
                    False,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, plots are exported as SVG (vector) in addition to PNG.",
                    "Plot output format",
                ),
            ],
        )
    )

    # ==========================================================
    # Diagnostics / Strictness (NEW, thesis-critical)
    # ==========================================================
    groups.append(
        (
            "Diagnostics / Strictness",
            [
                ParamSpec(
                    "diagnostics_enable",
                    "Enable diagnostics collection",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Collect and save diagnostic counters and structured health indicators for each run.",
                    "Engine instrumentation and run diagnostics",
                ),
                ParamSpec(
                    "diagnostics_timeseries_enable",
                    "Save diagnostic time series",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, diagnostic time-series arrays are saved (more disk usage, better debugging).",
                    "Engine instrumentation outputs",
                ),
                ParamSpec(
                    "save_run_diagnostics_json",
                    "Save run_diagnostics.json",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Writes structured diagnostics/warnings/error counters for thesis traceability.",
                    "Run artifact diagnostics",
                ),
                ParamSpec(
                    "warning_mode",
                    "Warning behavior",
                    "enum",
                    "structured",
                    "",
                    None,
                    None,
                    ["silent", "structured", "raise_on_critical"],
                    "How the engine handles non-fatal model/data issues.\n\n"
                    "silent: suppress warnings (not recommended for thesis)\n"
                    "structured: collect and save warnings with counters/examples\n"
                    "raise_on_critical: structured warnings + raise on critical invalid states",
                    "Safety and thesis reproducibility",
                ),
                ParamSpec(
                    "fallback_mode",
                    "Fallback behavior for invalid derived values",
                    "enum",
                    "warn_and_patch",
                    "",
                    None,
                    None,
                    ["warn_and_patch", "patch_debug_only", "raise"],
                    "Controls what happens when a derived quantity is invalid (NaN, inf, negative where impossible).\n\n"
                    "warn_and_patch: patch and log warning\n"
                    "patch_debug_only: patch only in debug contexts, otherwise raise\n"
                    "raise: fail fast (recommended for final thesis validation runs)",
                    "Engine robustness and transparency",
                ),
                ParamSpec(
                    "diagnostics_max_examples_per_warning",
                    "Max examples per warning type",
                    "int",
                    5,
                    "",
                    (0, 1000),
                    1,
                    None,
                    "Maximum number of example occurrences to save for each warning type.",
                    "Diagnostics file size and readability",
                ),
                ParamSpec(
                    "assert_units_sanity",
                    "Assert unit sanity checks",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Run unit-sanity checks (W vs J/step consistency and energy balance scaling checks).",
                    "Energy model consistency auditing",
                ),
            ],
        )
    )

    # ==========================================================
    # Optimizer
    # ==========================================================
    groups.append(
        (
            "Optimizer",
            [
                ParamSpec(
                    "mode",
                    "Run mode",
                    "enum",
                    "single",
                    "",
                    None,
                    None,
                    ["single", "optimize"],
                    "Select simulation mode.\n"
                    "• single: run one simulation with current parameters.\n"
                    "• optimize: run multiple trials and select the best run.\n\n"
                    "In optimize mode, the engine prefers feasible solutions.\n"
                    "If no feasible solution exists, it selects the lowest penalized objective.",
                    "Optimization wrapper around objective + constraint checks (simulated)",
                ),
                ParamSpec(
                    "optimizer_trials",
                    "Number of optimizer trials",
                    "int",
                    30,
                    "",
                    (1, 10000),
                    1,
                    None,
                    "Number of randomized trials to evaluate when mode='optimize'.",
                    "Random-search trials over a search space (policy params)",
                ),
                ParamSpec(
                    "optimizer_stop_early",
                    "Stop after first feasible",
                    "bool",
                    False,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, the optimizer stops as soon as it finds a feasible solution.\n"
                    "Faster but may miss a cheaper feasible solution.",
                    "Optimizer control (early stopping)",
                ),
                ParamSpec(
                    "optimizer_tol",
                    "Feasibility tolerance (strict)",
                    "float",
                    1e-6,
                    "",
                    (0.0, 1e-2),
                    None,
                    None,
                    "Numerical tolerance for strict feasibility checks of violation rates.\n"
                    "This is kept mainly for debugging strict feasibility.\n\n"
                    "Practical note: using this to demand exact 0 violations is unrealistic.\n"
                    "Prefer the soft feasibility tolerances below.",
                    "Constraint checking tolerance (strict debug)",
                ),
                ParamSpec(
                    "dl_vrate_tol",
                    "DL violation rate tolerance",
                    "float",
                    1e-3,
                    "",
                    (0.0, 1.0),
                    1e-4,
                    None,
                    "Soft feasibility tolerance for mean DL violation rate.\n"
                    "Typical values: 1e-4 to 1e-2 depending on how strict you want to be.",
                    "Soft feasibility: DL mean violation rate",
                ),
                ParamSpec(
                    "ul_vrate_tol",
                    "UL violation rate tolerance",
                    "float",
                    1e-2,
                    "",
                    (0.0, 1.0),
                    1e-4,
                    None,
                    "Soft feasibility tolerance for mean UL violation rate.\n"
                    "UL is often harder than DL, so default is looser than DL.",
                    "Soft feasibility: UL mean violation rate",
                ),
                ParamSpec(
                    "outage_tol",
                    "Outage tolerance (added to ζ)",
                    "float",
                    0.0,
                    "",
                    (0.0, 1.0),
                    0.001,
                    None,
                    "Soft feasibility slack on outage limit.\n"
                    "Rule: outage_mean <= ζ + outage_tol.\n"
                    "Set to 0.0 to enforce exactly ζ as the limit.",
                    "Soft feasibility: outage constraint",
                ),
                ParamSpec(
                    "infeasible_frac_tol",
                    "Infeasible-time fraction tolerance",
                    "float",
                    0.0,
                    "",
                    (0.0, 1.0),
                    0.001,
                    None,
                    "Soft feasibility tolerance for infeasible_any_t mean.\n"
                    "Default 0.0 means no infeasible time steps allowed.",
                    "Soft feasibility: composite infeasibility",
                ),
                ParamSpec(
                    "optimizer_w_dl",
                    "Penalty weight: DL violation",
                    "float",
                    1e6,
                    "",
                    (0.0, 1e12),
                    None,
                    None,
                    "Penalty multiplier applied when DL throughput constraint is violated.",
                    "Penalty term added to objective when DL constraints are violated",
                ),
                ParamSpec(
                    "optimizer_w_ul",
                    "Penalty weight: UL violation",
                    "float",
                    1e6,
                    "",
                    (0.0, 1e12),
                    None,
                    None,
                    "Penalty multiplier applied when UL throughput constraint is violated.",
                    "Penalty term added to objective when UL constraints are violated",
                ),
                ParamSpec(
                    "optimizer_w_out",
                    "Penalty weight: outage excess",
                    "float",
                    1e6,
                    "",
                    (0.0, 1e12),
                    None,
                    None,
                    "Penalty multiplier applied when the outage metric exceeds ζ.",
                    "Penalty term added if outage limit is violated",
                ),
                ParamSpec(
                    "optimizer_stage2_enable",
                    "Enable stage-2 refinement",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, after the global random search, the optimizer performs a second stage\n"
                    "that samples parameters in a narrower region around the best trials found so far.",
                    "Optimizer (two-stage refinement)",
                ),
                ParamSpec(
                    "optimizer_stage2_top_k",
                    "Stage-2: top-K centers",
                    "int",
                    5,
                    "",
                    (1, 50),
                    1,
                    None,
                    "Number of top trials to use as 'centers' for stage-2 refinement.",
                    "Optimizer (two-stage refinement)",
                ),
                ParamSpec(
                    "optimizer_stage2_trials",
                    "Stage-2: refinement trials",
                    "int",
                    15,
                    "",
                    (0, 20000),
                    1,
                    None,
                    "Number of stage-2 refinement trials. Set to 0 to effectively skip stage-2.",
                    "Optimizer (two-stage refinement)",
                ),
                ParamSpec(
                    "optimizer_stage2_shrink",
                    "Stage-2: shrink factor",
                    "float",
                    0.25,
                    "",
                    (0.01, 1.0),
                    0.01,
                    None,
                    "How aggressively to shrink parameter ranges around each center.\n"
                    "0.25 means the width is 25% of the original range.",
                    "Optimizer (two-stage refinement)",
                ),
            ],
        )
    )

    # -------------------------
    # Time / Resolution
    # -------------------------
    groups.append(
        (
            "Time / Resolution",
            [
                ParamSpec(
                    "J",
                    "Long intervals J",
                    "int",
                    24,
                    "",
                    (1, 96),
                    1,
                    None,
                    "Number of long time-intervals (j). Total simulated steps = J × I.",
                    "System model: long vs short timescales (indexing)",
                ),
                ParamSpec(
                    "I",
                    "Short intervals per long interval I",
                    "int",
                    60,
                    "",
                    (1, 600),
                    1,
                    None,
                    "Number of short intervals (i) inside each long interval (j). Total steps = J × I.",
                    "System model: time discretization (indexing)",
                ),
                ParamSpec(
                    "kappa",
                    "Short interval duration κ",
                    "float",
                    60.0,
                    "s",
                    (1.0, 3600.0),
                    1.0,
                    None,
                    "Duration (seconds) of a single short interval. Energy per step ≈ Power × κ.",
                    "Scaling used throughout simulation: E_spent = P·κ",
                ),
                ParamSpec(
                    "output_time_first",
                    "Output arrays time-first (T,S)",
                    "bool",
                    False,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, 2D arrays are stored as (T,S) instead of (S,T).\n"
                    "Recommended for GUI plotting and consistent report rendering.\n"
                    "Default is False to remain backward-compatible.",
                    "Output formatting (UI/plotting convenience)",
                ),
            ],
        )
    )

    # -------------------------
    # Energy Units
    # -------------------------
    groups.append(
        (
            "Energy Units",
            [
                ParamSpec(
                    "solar_units",
                    "Solar input units",
                    "enum",
                    "W",
                    "",
                    None,
                    None,
                    ["W", "J_per_step"],
                    "Interpret solar_mean/std as either:\n"
                    "• W: sampled as power then converted to energy per step by multiplying κ.\n"
                    "• J_per_step: sampled directly as energy per step (no κ scaling).",
                    "Energy model consistency",
                ),
                ParamSpec(
                    "mt_harvest_units",
                    "MT harvest input units",
                    "enum",
                    "J_per_step",
                    "",
                    None,
                    None,
                    ["W", "J_per_step"],
                    "Interpret mt_harvest_mean/std as either W (converted using κ) or J_per_step.",
                    "MT battery dynamics scaling",
                ),
            ],
        )
    )

    # -------------------------
    # Topology
    # -------------------------
    groups.append(
        (
            "Topology",
            [
                ParamSpec(
                    "S_pico",
                    "Number of pico BS (S_pico)",
                    "int",
                    3,
                    "",
                    (0, 30),
                    1,
                    None,
                    "Number of pico base stations in addition to the macro. Total BS count S = 1 + S_pico.",
                    "System model topology",
                ),
            ],
        )
    )

    # -------------------------
    # Bandwidth
    # -------------------------
    groups.append(
        (
            "Bandwidth",
            [
                ParamSpec("B_DL_macro", "Macro DL bandwidth B_DL", "float", 10e6, "Hz", (1e3, 1e9), None, None, "Macro downlink bandwidth (Hz).", "Eq(4): B_DL,s"),
                ParamSpec("B_UL_macro", "Macro UL bandwidth B_UL", "float", 10e6, "Hz", (1e3, 1e9), None, None, "Macro uplink bandwidth (Hz).", "Eq(5): B_UL,s"),
                ParamSpec("B_DL_pico", "Pico DL bandwidth B_DL", "float", 5e6, "Hz", (1e3, 1e9), None, None, "Pico downlink bandwidth (Hz).", "Eq(4): pico B_DL,s"),
                ParamSpec("B_UL_pico", "Pico UL bandwidth B_UL", "float", 5e6, "Hz", (1e3, 1e9), None, None, "Pico uplink bandwidth (Hz).", "Eq(5): pico B_UL,s"),
            ],
        )
    )

    # -------------------------
    # Noise / Channel
    # -------------------------
    groups.append(
        (
            "Noise / Channel",
            [
                ParamSpec("N0", "Noise spectral density N0", "float", 4e-21, "W/Hz", (1e-30, 1e-10), None, None, "Noise power spectral density (W/Hz). Typical thermal noise ≈ 4e-21 W/Hz.", "Eq(4)/(5): N0"),
                ParamSpec("ch_gain_mean_macro", "Mean channel gain (macro)", "float", 1e-13, "", (1e-20, 1e-3), None, None, "Mean channel gain for macro links (exponential fading mean).", "Simulation: mean of exponential fading (macro)"),
                ParamSpec("ch_gain_mean_pico", "Mean channel gain (pico)", "float", 3e-13, "", (1e-20, 1e-3), None, None, "Mean channel gain for pico links (exponential fading mean).", "Simulation: mean of exponential fading (pico)"),
            ],
        )
    )

    # -------------------------
    # QoS / Constraints
    # -------------------------
    groups.append(
        (
            "QoS / Constraints",
            [
                ParamSpec("RDL_min", "Min DL throughput R_DL,min", "float", 2e6, "bps", (0.0, 1e9), None, None, "Minimum downlink throughput threshold R_DL,min.", "DL constraint; affects throughput/outage events"),
                ParamSpec("RUL_min", "Min UL throughput R_UL,min", "float", 1e6, "bps", (0.0, 1e9), None, None, "Minimum uplink throughput threshold R_UL,min.", "UL constraint; affects throughput/outage events"),
                ParamSpec("zeta", "Outage limit ζ", "float", 0.10, "", (0.0, 1.0), 0.01, None, "Outage threshold ζ (limit for outage metric).", "Outage constraint"),
                ParamSpec(
                    "outage_event_definition",
                    "Outage event definition",
                    "enum",
                    "any_qos_or_energy",
                    "",
                    None,
                    None,
                    [
                        "throughput_only",
                        "energy_only",
                        "any_qos_or_energy",
                        "all_qos_and_energy",
                    ],
                    "Defines what counts as an outage event at each time step.\n\n"
                    "throughput_only: outage if DL/UL QoS event condition triggers\n"
                    "energy_only: outage if energy insufficiency event triggers\n"
                    "any_qos_or_energy: outage if any configured outage reason occurs\n"
                    "all_qos_and_energy: outage only if all configured conditions occur (strict)",
                    "Outage event logic used by outage estimator",
                ),
                ParamSpec(
                    "outage_scope",
                    "Outage scope",
                    "enum",
                    "time_step_any",
                    "",
                    None,
                    None,
                    ["time_step_any", "time_step_fraction", "per_user_proxy"],
                    "How outage events are aggregated.\n\n"
                    "time_step_any: binary event if any relevant service fails in a step\n"
                    "time_step_fraction: event based on fraction exceeding threshold\n"
                    "per_user_proxy: use aggregated user-level proxy fraction",
                    "Outage event aggregation and interpretation",
                ),
                ParamSpec(
                    "outage_fraction_threshold",
                    "Outage fraction threshold (for time_step_fraction)",
                    "float",
                    0.05,
                    "",
                    (0.0, 1.0),
                    0.001,
                    None,
                    "If outage_scope='time_step_fraction', a time step is marked outage when the relevant outage fraction exceeds this threshold.",
                    "Outage event thresholding",
                ),
            ],
        )
    )

    # -------------------------
    # Outage Estimator (NEW)
    # -------------------------
    groups.append(
        (
            "Outage Estimator",
            [
                ParamSpec(
                    "outage_estimator_mode",
                    "Outage probability estimator",
                    "enum",
                    "empirical_running_mean",
                    "",
                    None,
                    None,
                    [
                        "empirical_running_mean",
                        "ewma",
                        "windowed_mean",
                        "beta_posterior_mean",
                    ],
                    "Estimator used for outage probability over time.\n\n"
                    "empirical_running_mean: cumulative mean of binary outage events\n"
                    "ewma: exponentially weighted moving average\n"
                    "windowed_mean: sliding-window mean\n"
                    "beta_posterior_mean: Bayesian mean with Beta prior",
                    "Outage estimate dynamics and optimizer coupling",
                ),
                ParamSpec(
                    "outage_ewma_alpha",
                    "EWMA alpha",
                    "float",
                    0.05,
                    "",
                    (1e-6, 1.0),
                    0.001,
                    None,
                    "EWMA smoothing factor when outage_estimator_mode='ewma'. Higher means faster response.",
                    "Outage probability estimator (EWMA)",
                ),
                ParamSpec(
                    "outage_window_size",
                    "Outage window size",
                    "int",
                    60,
                    "steps",
                    (1, 100000),
                    1,
                    None,
                    "Sliding window size when outage_estimator_mode='windowed_mean'.",
                    "Outage probability estimator (windowed)",
                ),
                ParamSpec(
                    "outage_beta_prior_a",
                    "Beta prior α (successes)",
                    "float",
                    1.0,
                    "",
                    (1e-9, 1e9),
                    0.1,
                    None,
                    "Alpha parameter of Beta prior for outage probability when using beta_posterior_mean.",
                    "Bayesian outage estimator",
                ),
                ParamSpec(
                    "outage_beta_prior_b",
                    "Beta prior β (failures)",
                    "float",
                    1.0,
                    "",
                    (1e-9, 1e9),
                    0.1,
                    None,
                    "Beta parameter of Beta prior for outage probability when using beta_posterior_mean.",
                    "Bayesian outage estimator",
                ),
                ParamSpec(
                    "outage_confidence_enable",
                    "Compute outage confidence bounds",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, the engine computes uncertainty bounds (e.g., Wilson/Beta interval) for the outage estimate.",
                    "Outage diagnostics and thesis reporting",
                ),
                ParamSpec(
                    "outage_confidence_method",
                    "Outage confidence bound method",
                    "enum",
                    "wilson",
                    "",
                    None,
                    None,
                    ["wilson", "beta_credible", "normal_approx"],
                    "Method used to estimate outage confidence interval.",
                    "Outage diagnostics",
                ),
                ParamSpec(
                    "outage_confidence_level",
                    "Outage confidence level",
                    "float",
                    0.95,
                    "",
                    (0.5, 0.9999),
                    0.001,
                    None,
                    "Confidence level for outage confidence bounds (if enabled).",
                    "Outage diagnostics",
                ),
            ],
        )
    )

    # -------------------------
    # BS Power (Eq 1)
    # -------------------------
    groups.append(
        (
            "BS Power (Eq 1)",
            [
                ParamSpec("P_support_macro", "Macro support power P_support", "float", 120.0, "W", (0.0, 5000.0), 1.0, None, "Macro BS support/overhead power when active.", "Eq(1)"),
                ParamSpec("Delta_macro", "Macro slope Δ", "float", 4.0, "", (0.0, 100.0), 0.01, None, "Macro Δ coefficient multiplying transmit power when active.", "Eq(1)"),
                ParamSpec("P_idle_macro", "Macro idle power P_idle", "float", 15.0, "W", (0.0, 2000.0), 1.0, None, "Macro BS standby/idle power (inactive).", "Eq(1)"),
                ParamSpec("P_support_pico", "Pico support power P_support", "float", 60.0, "W", (0.0, 5000.0), 1.0, None, "Pico BS support/overhead power when active.", "Eq(1)"),
                ParamSpec("Delta_pico", "Pico slope Δ", "float", 3.0, "", (0.0, 100.0), 0.01, None, "Pico Δ coefficient multiplying transmit power when active.", "Eq(1)"),
                ParamSpec("P_idle_pico", "Pico idle power P_idle", "float", 8.0, "W", (0.0, 2000.0), 1.0, None, "Pico BS standby/idle power (inactive).", "Eq(1)"),
            ],
        )
    )

    # -------------------------
    # BS Activation / Sleep Policy (NEW, critical)
    # -------------------------
    groups.append(
        (
            "BS Activation / Sleep Policy",
            [
                ParamSpec(
                    "bs_activation_mode",
                    "BS activation mode",
                    "enum",
                    "always_on",
                    "",
                    None,
                    None,
                    [
                        "always_on",
                        "traffic_threshold",
                        "traffic_and_energy",
                        "qos_risk_aware",
                    ],
                    "Controls BS on/off decisions.\n\n"
                    "always_on: legacy behavior (all BS effectively active)\n"
                    "traffic_threshold: activate based on offered load / queued demand\n"
                    "traffic_and_energy: activate only if demand warrants and energy allows\n"
                    "qos_risk_aware: activate based on demand plus outage/QoS risk",
                    "Green networking realism and activation decisions",
                ),
                ParamSpec(
                    "bs_activation_decision_period_steps",
                    "Activation decision period",
                    "int",
                    1,
                    "steps",
                    (1, 10000),
                    1,
                    None,
                    "Number of simulation steps between BS activation state updates. >1 introduces slower control timescale.",
                    "Decision timescale for activation control",
                ),
                ParamSpec(
                    "bs_wake_load_threshold_users",
                    "Wake threshold (users)",
                    "float",
                    1.0,
                    "users",
                    (0.0, 1e6),
                    0.1,
                    None,
                    "Wake BS when offered/queued load exceeds this threshold (policy-dependent).",
                    "Activation threshold logic",
                ),
                ParamSpec(
                    "bs_sleep_load_threshold_users",
                    "Sleep threshold (users)",
                    "float",
                    0.25,
                    "users",
                    (0.0, 1e6),
                    0.1,
                    None,
                    "Sleep BS when offered/queued load falls below this threshold. Should be <= wake threshold (hysteresis).",
                    "Activation hysteresis",
                ),
                ParamSpec(
                    "bs_wake_qos_risk_threshold",
                    "Wake QoS risk threshold",
                    "float",
                    0.02,
                    "",
                    (0.0, 1.0),
                    0.001,
                    None,
                    "If qos_risk_aware mode is used, wake BS when local estimated QoS/outage risk exceeds this threshold.",
                    "Risk-aware activation control",
                ),
                ParamSpec(
                    "bs_min_up_time_steps",
                    "Minimum up-time",
                    "int",
                    1,
                    "steps",
                    (0, 1_000_000),
                    1,
                    None,
                    "Once woken up, a BS must stay active for at least this many steps.",
                    "Activation hysteresis / anti-chatter",
                ),
                ParamSpec(
                    "bs_min_down_time_steps",
                    "Minimum down-time",
                    "int",
                    1,
                    "steps",
                    (0, 1_000_000),
                    1,
                    None,
                    "Once put to sleep, a BS must remain inactive for at least this many steps.",
                    "Activation hysteresis / anti-chatter",
                ),
                ParamSpec(
                    "bs_wakeup_delay_steps",
                    "Wake-up delay",
                    "int",
                    0,
                    "steps",
                    (0, 100000),
                    1,
                    None,
                    "Delay between wake command and service capability. Traffic arriving during delay may queue or be blocked.",
                    "Activation-service coupling realism",
                ),
                ParamSpec(
                    "bs_startup_energy_cost_J",
                    "Start-up energy cost",
                    "float",
                    0.0,
                    "J",
                    (0.0, 1e12),
                    1.0,
                    None,
                    "Extra energy cost paid when a BS transitions from sleep to active.",
                    "Activation transition energy cost",
                ),
                ParamSpec(
                    "bs_startup_monetary_cost",
                    "Start-up monetary cost",
                    "float",
                    0.0,
                    "",
                    (0.0, 1e12),
                    0.01,
                    None,
                    "Extra objective cost for each wake-up event. Helps discourage chatter in optimization.",
                    "Activation transition cost in objective",
                ),
                ParamSpec(
                    "service_when_bs_inactive",
                    "Service behavior when BS inactive",
                    "enum",
                    "block",
                    "",
                    None,
                    None,
                    ["block", "queue", "reroute_if_possible"],
                    "How to handle demand assigned to an inactive BS.\n\n"
                    "block: no service, count blocked traffic/events\n"
                    "queue: store as queued demand (if queue enabled)\n"
                    "reroute_if_possible: attempt transfer to active BS pool if implemented",
                    "Traffic-service coupling under sleep control",
                ),
                ParamSpec(
                    "macro_forced_active",
                    "Keep macro BS always active",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, macro BS cannot sleep. Useful as a staged migration toward realistic pico sleep logic first.",
                    "Topology control and robustness",
                ),
            ],
        )
    )

    # -------------------------
    # MT Power (Eq 2) + Battery Dynamics
    # -------------------------
    groups.append(
        (
            "MT Power (Eq 2) + Battery Dynamics",
            [
                ParamSpec("theta", "MT transmission efficiency θ", "float", 0.7, "", (1e-6, 10.0), 0.01, None, "Transmission efficiency θ (dimensionless).", "Eq(2)"),
                ParamSpec("alpha_m", "MT idle power α", "float", 0.3, "W", (0.0, 50.0), 0.01, None, "Baseline/idle power α_m (W).", "Eq(2)"),
                ParamSpec("beta_m", "MT rate coefficient β", "float", 1e-8, "W/bps", (0.0, 1.0), None, None, "Rate-dependent circuit power coefficient β_m (W per bps).", "Eq(2)"),
                ParamSpec("mt_E_init_mean", "MT initial energy mean", "float", 40000.0, "J", (0.0, 1e9), 100.0, None, "Mean initial MT battery energy (J).", "Residual energy distribution context"),
                ParamSpec("mt_E_init_std", "MT initial energy std", "float", 5000.0, "J", (0.0, 1e9), 100.0, None, "Std deviation of initial MT energy (J).", "Residual energy distribution context"),
                ParamSpec("mt_E_max", "MT hard max energy (clip)", "float", 60000.0, "J", (1e-6, 1e9), 100.0, None, "Simulation safeguard: MT energy clipped to this max (J).", "Simulation stability"),
                ParamSpec("mt_Emin", "MT Emin", "float", 5000.0, "J", (0.0, 1e9), 100.0, None, "E_min used in piecewise definition.", "Piecewise residual-energy probability"),
                ParamSpec("mt_harvest_mean", "MT harvest mean (per step)", "float", 0.0, "W or J", (0.0, 1e6), 0.01, None, "Toy MT recharge mean per step (interpretation depends on mt_harvest_units).", "Simulation-only"),
                ParamSpec("mt_harvest_std", "MT harvest std (per step)", "float", 0.0, "W or J", (0.0, 1e6), 0.01, None, "Toy MT recharge std per step (interpretation depends on mt_harvest_units).", "Simulation-only"),
            ],
        )
    )

    # -------------------------
    # Energy Diagnostics / Binding Audits (NEW)
    # -------------------------
    groups.append(
        (
            "Energy Diagnostics / Binding Audits",
            [
                ParamSpec(
                    "track_energy_clipping_counters",
                    "Track energy clipping counters",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Track counts for MT/BS battery clipping at upper/lower bounds.",
                    "Energy dynamics diagnostics",
                ),
                ParamSpec(
                    "track_power_bound_counters",
                    "Track power-bound counters",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Track fractions of powers hitting min/max bounds per time step.",
                    "Constraint binding diagnostics",
                ),
                ParamSpec(
                    "track_battery_state_fractions",
                    "Track battery empty/full fractions",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Track fraction of nodes at battery floor/ceiling per time step.",
                    "Constraint binding diagnostics",
                ),
                ParamSpec(
                    "battery_near_bound_eps_frac",
                    "Near-bound epsilon (SoC fraction)",
                    "float",
                    0.01,
                    "",
                    (0.0, 0.5),
                    0.001,
                    None,
                    "Threshold for considering a battery 'near empty' or 'near full' in diagnostics.",
                    "Battery binding-rate diagnostics",
                ),
                ParamSpec(
                    "log_energy_balance_summary",
                    "Log energy balance summary",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Compute and save average harvested/consumed/charged/discharged energy per step summaries.",
                    "Unit audit and model coupling diagnostics",
                ),
            ],
        )
    )

    # -------------------------
    # Traffic / File Size (Eq 3)
    # -------------------------
    groups.append(
        (
            "Traffic / File Size (Eq 3)",
            [
                ParamSpec("x", "Hyper-exp weight x", "float", 0.8, "", (0.0, 1.0), 0.01, None, "Mixture weight x in two-phase hyper-exponential file size distribution.", "Eq(3)"),
                ParamSpec("y", "Hyper-exp weight y", "float", 0.2, "", (0.0, 1.0), 0.01, None, "Mixture weight y in two-phase hyper-exponential file size distribution.", "Eq(3)"),
                ParamSpec("a", "Hyper-exp rate a", "float", 2.0, "", (1e-6, 1e6), None, None, "Rate parameter a in hyper-exponential distribution.", "Eq(3)"),
                ParamSpec("b", "Hyper-exp rate b", "float", 0.7, "", (1e-6, 1e6), None, None, "Rate parameter b in hyper-exponential distribution.", "Eq(3)"),
                ParamSpec("L_bar", "Mean file size L̄", "float", 1000.0, "", (1e-6, 1e9), None, None, "Mean file size scale used for sampling.", "Eq(3)"),
            ],
        )
    )

    # -------------------------
    # Traffic Dynamics / Queueing (NEW)
    # -------------------------
    groups.append(
        (
            "Traffic Dynamics / Queueing",
            [
                ParamSpec(
                    "traffic_model_mode",
                    "Traffic model mode",
                    "enum",
                    "snapshot_poisson",
                    "",
                    None,
                    None,
                    ["snapshot_poisson", "arrival_departure", "arrival_departure_queue"],
                    "Traffic generation model.\n\n"
                    "snapshot_poisson: legacy per-step random user counts\n"
                    "arrival_departure: persistent users with arrivals/departures\n"
                    "arrival_departure_queue: persistent users plus queued demand/backlog",
                    "Traffic temporal continuity and realism",
                ),
                ParamSpec(
                    "queue_enable",
                    "Enable queue dynamics",
                    "bool",
                    False,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, unmet traffic can be queued (subject to queue limits and service policy).",
                    "Traffic-service coupling realism",
                ),
                ParamSpec(
                    "queue_max_bits_per_bs",
                    "Queue max backlog per BS",
                    "float",
                    1e9,
                    "bits",
                    (0.0, 1e15),
                    None,
                    None,
                    "Maximum backlog stored per BS (aggregate queue) before drops occur.",
                    "Queue dynamics and drop behavior",
                ),
                ParamSpec(
                    "queue_drop_policy",
                    "Queue overflow policy",
                    "enum",
                    "drop_tail",
                    "",
                    None,
                    None,
                    ["drop_tail", "block_new", "truncate"],
                    "How backlog overflow is handled when queue is full.",
                    "Queue/drop behavior",
                ),
                ParamSpec(
                    "traffic_arrival_rate_scale",
                    "Traffic arrival scale",
                    "float",
                    1.0,
                    "",
                    (0.0, 1e6),
                    0.01,
                    None,
                    "Scales offered load / user arrivals for stress testing without changing baseline means.",
                    "Traffic intensity control",
                ),
                ParamSpec(
                    "user_departure_prob_per_step",
                    "User departure probability per step",
                    "float",
                    0.02,
                    "",
                    (0.0, 1.0),
                    0.001,
                    None,
                    "Departure probability for active users in arrival_departure modes (simple persistence model).",
                    "Traffic continuity and session duration",
                ),
                ParamSpec(
                    "queue_service_weight_dl",
                    "Queue service weight (DL)",
                    "float",
                    1.0,
                    "",
                    (0.0, 1e6),
                    0.01,
                    None,
                    "Relative weight for serving DL queued demand when using aggregate scheduling.",
                    "Aggregate scheduling / queue service split",
                ),
                ParamSpec(
                    "queue_service_weight_ul",
                    "Queue service weight (UL)",
                    "float",
                    1.0,
                    "",
                    (0.0, 1e6),
                    0.01,
                    None,
                    "Relative weight for serving UL queued demand when using aggregate scheduling.",
                    "Aggregate scheduling / queue service split",
                ),
                ParamSpec(
                    "track_dropped_traffic",
                    "Track dropped traffic counters",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Track dropped traffic and blocked service due to queue overflow / inactive BS / energy shortfall.",
                    "Diagnostics for traffic-service realism",
                ),
            ],
        )
    )

    # -------------------------
    # User Load
    # -------------------------
    groups.append(
        (
            "User Load",
            [
                ParamSpec("users_mean_macro_dl", "Macro DL users mean", "float", 20.0, "", (0.0, 2000.0), 1.0, None, "Mean Poisson user count for macro DL per step.", "Bandwidth sharing / traffic"),
                ParamSpec("users_mean_macro_ul", "Macro UL users mean", "float", 15.0, "", (0.0, 2000.0), 1.0, None, "Mean Poisson user count for macro UL per step.", "Bandwidth sharing / traffic"),
                ParamSpec("users_mean_pico_dl", "Pico DL users mean", "float", 10.0, "", (0.0, 2000.0), 1.0, None, "Mean Poisson user count for pico DL per step.", "Bandwidth sharing / traffic"),
                ParamSpec("users_mean_pico_ul", "Pico UL users mean", "float", 8.0, "", (0.0, 2000.0), 1.0, None, "Mean Poisson user count for pico UL per step.", "Bandwidth sharing / traffic"),
            ],
        )
    )

    # -------------------------
    # Scheduling / Service Aggregation (NEW)
    # -------------------------
    groups.append(
        (
            "Scheduling / Service Aggregation",
            [
                ParamSpec(
                    "scheduler_mode",
                    "Scheduler mode",
                    "enum",
                    "equal_share",
                    "",
                    None,
                    None,
                    ["equal_share", "weighted_share", "demand_limited"],
                    "Aggregate scheduler used when converting capacity to served throughput.\n\n"
                    "equal_share: equal sharing among active users\n"
                    "weighted_share: weighted aggregate sharing\n"
                    "demand_limited: serve min(capacity, demand) with aggregate demand model",
                    "Traffic-to-service coupling",
                ),
                ParamSpec(
                    "scheduler_weight_macro_bias",
                    "Scheduler macro weight bias",
                    "float",
                    1.0,
                    "",
                    (0.0, 1e6),
                    0.01,
                    None,
                    "Weight multiplier for macro service under weighted scheduling.",
                    "Aggregate scheduling behavior",
                ),
                ParamSpec(
                    "scheduler_weight_pico_bias",
                    "Scheduler pico weight bias",
                    "float",
                    1.0,
                    "",
                    (0.0, 1e6),
                    0.01,
                    None,
                    "Weight multiplier for pico service under weighted scheduling.",
                    "Aggregate scheduling behavior",
                ),
            ],
        )
    )

    # -------------------------
    # Policies
    # -------------------------
    groups.append(
        (
            "Policies",
            [
                ParamSpec(
                    "policy_bs",
                    "BS power policy",
                    "enum",
                    "threshold_uniform",
                    "",
                    None,
                    None,
                    ["uniform", "threshold_uniform", "channel_inversion_like"],
                    "Policy used to pick BS transmit powers between [Pbs_min, Pbs_max].",
                    "Policy layer controlling Pbs selection",
                ),
                ParamSpec(
                    "policy_mt",
                    "MT power policy",
                    "enum",
                    "threshold_uniform",
                    "",
                    None,
                    None,
                    ["uniform", "threshold_uniform", "channel_inversion_like"],
                    "Policy used to pick MT transmit powers between [Pmt_min, Pmt_max].",
                    "Policy layer controlling Pmt selection",
                ),
            ],
        )
    )

    # -------------------------
    # Power Bounds
    # -------------------------
    groups.append(
        (
            "Power Bounds",
            [
                ParamSpec("Pbs_min", "BS min transmit power", "float", 1.0, "W", (0.0, 1000.0), 0.01, None, "Minimum BS transmit power (W).", "Pbs bounds"),
                ParamSpec("Pbs_max", "BS max transmit power", "float", 20.0, "W", (0.0, 5000.0), 0.01, None, "Maximum BS transmit power (W).", "Pbs bounds"),
                ParamSpec("Pmt_min", "MT min transmit power", "float", 0.01, "W", (0.0, 10.0), 0.0001, None, "Minimum MT transmit power (W).", "Pmt bounds"),
                ParamSpec("Pmt_max", "MT max transmit power", "float", 0.50, "W", (0.0, 100.0), 0.0001, None, "Maximum MT transmit power (W).", "Pmt bounds"),
            ],
        )
    )

    # -------------------------
    # BS Battery + Solar + Cost + Tariff + Grid Charging
    # -------------------------
    groups.append(
        (
            "BS Battery + Solar + Cost",
            [
                ParamSpec("bs_batt_init", "Initial BS battery energy", "float", 5000.0, "J", (0.0, 1e12), 10.0, None, "Initial BS battery energy (J).", "Energy provisioning"),
                ParamSpec("bs_batt_max", "Max BS battery energy", "float", 10000.0, "J", (0.0, 1e12), 10.0, None, "Maximum BS battery energy (J).", "Energy provisioning"),
                ParamSpec(
                    "bs_batt_charge_limit_W",
                    "BS battery charge limit",
                    "float",
                    float("inf"),
                    "W",
                    (0.0, 1e6),
                    None,
                    None,
                    "Optional max charging power into the BS battery (W).\n"
                    "The engine converts this to energy per step using κ.\n"
                    "Set very large (or inf) to disable the limit.",
                    "Battery charge rate limiting",
                ),
                ParamSpec(
                    "bs_batt_discharge_limit_W",
                    "BS battery discharge limit",
                    "float",
                    float("inf"),
                    "W",
                    (0.0, 1e6),
                    None,
                    None,
                    "Optional max discharging power from the BS battery (W).\n"
                    "The engine converts this to energy per step using κ.\n"
                    "Set very large (or inf) to disable the limit.",
                    "Battery discharge rate limiting",
                ),
                ParamSpec("solar_mean", "Solar mean (per step)", "float", 5.0, "W or J", (0.0, 1e9), 0.01, None, "Mean solar input per step (interpretation depends on solar_units).", "Energy provisioning"),
                ParamSpec("solar_std", "Solar std (per step)", "float", 2.0, "W or J", (0.0, 1e9), 0.01, None, "Std dev solar input per step (interpretation depends on solar_units).", "Energy provisioning"),
                ParamSpec("grid_cost", "Grid cost coefficient (flat)", "float", 1.0, "", (0.0, 1e6), 0.01, None, "Base/flat grid energy cost coefficient. Used if grid_tariff_24 is not provided.", "Objective cost / tariff base"),
                ParamSpec("solar_cost", "Solar cost coefficient", "float", 0.2, "", (0.0, 1e6), 0.01, None, "Cost coefficient for solar energy used to serve load.", "Objective cost"),
                ParamSpec("batt_cost", "Battery discharge cost coefficient", "float", 0.1, "", (0.0, 1e6), 0.01, None, "Cost coefficient for battery raw discharge energy.", "Objective cost"),
                ParamSpec(
                    "grid_tariff_24",
                    "Grid tariff 24h vector",
                    "float",
                    None,
                    "",
                    None,
                    None,
                    None,
                    "Optional 24-hour tariff vector used by the engine.\n"
                    "Edit in JSON (the UI provides a JSON editor for this key).\n"
                    "If present, it must be a list of 24 numbers.\n"
                    "If missing or invalid, grid_cost is used.",
                    "Time-varying grid price c_E(j)",
                ),
                ParamSpec("mu_charge", "Battery charge efficiency μ", "float", 0.9, "", (1e-6, 1.0), 0.01, None, "Battery charging efficiency μ (0..1).", "Energy dynamics"),
                ParamSpec("phi_discharge", "Battery discharge efficiency φ", "float", 0.9, "", (1e-6, 1.0), 0.01, None, "Battery discharge efficiency φ (0..1).", "Energy dynamics"),
                ParamSpec(
                    "grid_charge_enable",
                    "Enable grid→battery charging",
                    "bool",
                    False,
                    "",
                    None,
                    None,
                    None,
                    "If enabled, the BS is allowed to charge its battery from the grid\n"
                    "when grid price is sufficiently low and SoC is below target.",
                    "Energy management policy",
                ),
                ParamSpec(
                    "grid_charge_price_threshold",
                    "Grid charge price threshold",
                    "float",
                    float("inf"),
                    "",
                    (0.0, 1e9),
                    None,
                    None,
                    "Grid→battery charging will only occur when current grid price <= this threshold.\n"
                    "Set to inf to ignore price (always eligible).",
                    "Energy management policy",
                ),
                ParamSpec(
                    "grid_charge_target_soc_frac",
                    "Grid charge target SoC fraction",
                    "float",
                    0.8,
                    "",
                    (0.0, 1.0),
                    0.01,
                    None,
                    "Target SoC fraction of bs_batt_max that grid charging tries to reach.",
                    "Energy management policy",
                ),
                ParamSpec(
                    "grid_charge_max_W",
                    "Grid charge max power",
                    "float",
                    0.0,
                    "W",
                    (0.0, 1e6),
                    None,
                    None,
                    "Maximum grid charging power (W). 0 disables grid charging even if enabled.\n"
                    "The engine converts this to energy per step using κ.",
                    "Energy management policy",
                ),
            ],
        )
    )

    # -------------------------
    # Service Blocking / Constraint Accounting (NEW)
    # -------------------------
    groups.append(
        (
            "Service Blocking / Constraint Accounting",
            [
                ParamSpec(
                    "count_activation_block_as_violation",
                    "Activation-blocked service counts as QoS violation",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "If true, service blocked due to BS inactivity contributes to DL/UL violation/outage accounting.",
                    "QoS and outage event accounting",
                ),
                ParamSpec(
                    "count_energy_block_as_violation",
                    "Energy-blocked service counts as QoS violation",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "If true, service blocked due to energy insufficiency contributes to DL/UL violation/outage accounting.",
                    "QoS and outage event accounting",
                ),
                ParamSpec(
                    "track_constraint_binding_rates",
                    "Track constraint binding rates",
                    "bool",
                    True,
                    "",
                    None,
                    None,
                    None,
                    "Track per-step and summary rates for each major constraint being active/binding.",
                    "Diagnostics and optimizer interpretability",
                ),
            ],
        )
    )

    # -------------------------
    # Export / RNG
    # -------------------------
    groups.append(
        (
            "Export / RNG",
            [
                ParamSpec("seed", "Random seed", "int", 0, "", (0, 2_147_483_647), 1, None, "Random seed for reproducibility.", "RNG initialization"),
            ],
        )
    )

    return groups


def _fallback_defaults_from_schema() -> Dict[str, Any]:
    """
    Fallback if Manual preset JSON is missing.
    Uses ParamSpec defaults.

    Also normalizes non-JSON-safe values (inf) to large finite sentinels.
    """
    cfg: Dict[str, Any] = {}
    for _, specs in get_param_groups():
        for p in specs:
            v = p.default
            if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
                cfg[p.key] = 1e30 if math.isinf(v) else 0.0
            else:
                cfg[p.key] = v
    return cfg


def default_config_dict() -> Dict[str, Any]:
    """
    Canonical defaults for the app.

    PRIMARY source: presets/Manual (no preset).json
    FALLBACK: ParamSpec defaults (so the GUI still opens even if the file is missing)

    Notes:
    - Unknown keys in preset JSON are preserved (so advanced settings can live in JSON even
      before the UI is updated to expose them).
    - Missing new keys are filled from schema defaults for backward compatibility with old presets.
    """
    base = _fallback_defaults_from_schema()

    manual_path = preset_json_path(PRESET_MANUAL)
    manual = _read_json_dict(manual_path)
    if manual:
        manual["preset"] = PRESET_MANUAL
        base.update(manual)

    return base

def normalize_config_aliases(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compatibility patch:
    Maps newer UI/schema keys to engine/runtime keys expected by current modules.

    This lets the UI evolve without silently breaking engine behavior.
    """
    out = dict(cfg or {})

    def _set_if_missing(dst_key: str, src_key: str, transform=None) -> None:
        if dst_key in out:
            return
        if src_key not in out:
            return
        v = out[src_key]
        out[dst_key] = transform(v) if transform else v

    # -------------------------------------------------
    # Engine strictness / diagnostics aliases
    # -------------------------------------------------
    _set_if_missing("strict_engine_mode", "warning_mode",
                    lambda v: str(v).strip().lower() == "raise_on_critical")

    # Fallback handling can be interpreted by engine if you later consume it
    _set_if_missing("engine_fallback_mode", "fallback_mode")

    # -------------------------------------------------
    # Outage estimator aliases (UI -> sim_engine.py)
    # sim_engine expects: outage_estimator, outage_ewma_alpha, outage_window
    # -------------------------------------------------
    estimator_map = {
        "empirical_running_mean": "empirical",
        "ewma": "ewma",
        "windowed_mean": "window",
        "beta_posterior_mean": "empirical",  # fallback unless engine supports beta mode
    }
    _set_if_missing(
        "outage_estimator",
        "outage_estimator_mode",
        lambda v: estimator_map.get(str(v).strip().lower(), "ewma"),
    )
    _set_if_missing("outage_ewma_alpha", "outage_ewma_alpha")
    _set_if_missing("outage_window", "outage_window_size")

    # Outage mode mapping (if engine uses outage_mode: any|ul_energy|rate|composite)
    outage_def_map = {
        "throughput_only": "rate",
        "energy_only": "ul_energy",
        "any_qos_or_energy": "composite",
        "all_qos_and_energy": "composite",  # closest fallback in current engine
    }
    _set_if_missing(
        "outage_mode",
        "outage_event_definition",
        lambda v: outage_def_map.get(str(v).strip().lower(), "any"),
    )

    # -------------------------------------------------
    # Queue / traffic coupling aliases
    # sim_engine expects enable_queue_dynamics, queue_max_dl, queue_max_ul, queue_drop_enable
    # -------------------------------------------------
    _set_if_missing("enable_queue_dynamics", "queue_enable", lambda v: bool(v))
    _set_if_missing("queue_drop_enable", "track_dropped_traffic", lambda v: bool(v))

    if "queue_max_dl" not in out or "queue_max_ul" not in out:
        qmax = float(out.get("queue_max_bits_per_bs", 1e12))
        out.setdefault("queue_max_dl", qmax)
        out.setdefault("queue_max_ul", qmax)

    # Optional service efficiency if not exposed in UI
    out.setdefault("queue_service_efficiency", 1.0)
    out.setdefault("queue_demand_multiplier", 1.0)

    # -------------------------------------------------
    # BS activation aliases
    # sim_engine expects:
    # enable_bs_activation_logic
    # bs_wake_queue_threshold / bs_sleep_queue_threshold
    # bs_wake_user_threshold / bs_sleep_user_threshold
    # bs_min_up_steps / bs_min_down_steps
    # bs_startup_delay_steps / bs_startup_cost
    # -------------------------------------------------
    _set_if_missing(
        "enable_bs_activation_logic",
        "bs_activation_mode",
        lambda v: str(v).strip().lower() != "always_on"
    )

    _set_if_missing("bs_wake_user_threshold", "bs_wake_load_threshold_users", float)
    _set_if_missing("bs_sleep_user_threshold", "bs_sleep_load_threshold_users", float)

    # Queue thresholds are not directly exposed separately in your schema, so derive from load thresholds
    _set_if_missing("bs_wake_queue_threshold", "bs_wake_load_threshold_users", float)
    _set_if_missing("bs_sleep_queue_threshold", "bs_sleep_load_threshold_users", float)

    _set_if_missing("bs_min_up_steps", "bs_min_up_time_steps", int)
    _set_if_missing("bs_min_down_steps", "bs_min_down_time_steps", int)
    _set_if_missing("bs_startup_delay_steps", "bs_wakeup_delay_steps", int)

    # Current engine uses bs_startup_cost as a monetary penalty-like quantity
    _set_if_missing("bs_startup_cost", "bs_startup_monetary_cost", float)

    # Initial activation convenience defaults
    out.setdefault("bs_init_active", True)

    # -------------------------------------------------
    # Preserve macro control intent for engine (even if engine ignores it for now)
    # -------------------------------------------------
    _set_if_missing("macro_forced_active", "macro_forced_active", bool)

    # -------------------------------------------------
    # Plotting profile alias (if plotting.py expects a different field later)
    # -------------------------------------------------
    out.setdefault("plot_mode", out.get("plot_profile", "thesis"))

    return out
