from __future__ import annotations

from dataclasses import dataclass, asdict, field, replace
from typing import Any, Dict, Optional, List, Literal
import json
import numpy as np


# =========================
# Simulation Configuration
# =========================

@dataclass
class SimConfig:
    """
    Immutable snapshot of all simulation parameters.
    Mirrors config_schema keys as closely as possible while remaining backward-compatible.

    IMPORTANT:
    - Prefer constructing via SimConfig.from_dict()
    - Unknown keys are ignored (safe forward/backward compatibility)
    """

    # -------------------------
    # UI / Scenario Preset
    # -------------------------
    preset: str = "Manual (no preset)"

    # -------------------------
    # Output / Saving
    # -------------------------
    save_level: str = "standard"                # "minimal" | "standard" | "debug"
    plot_profile: str = "thesis"                # legacy-compatible
    plot_mode: str = "thesis_clean"             # "thesis_clean" | "debug_diagnostics" | "distribution_analysis"
    plot_annotations: str = "thresholds"        # "none" | "peaks" | "thresholds" | "all"
    plot_log_hist_y: bool = False
    plot_conditional_histograms: bool = True
    plot_add_degeneracy_flags: bool = True
    plot_shade_infeasible_periods: bool = True
    export_svg: bool = False
    output_time_first: bool = False             # store 2D arrays as (T,S)/(T,M) if True

    # -------------------------
    # Optimizer / Mode
    # -------------------------
    mode: str = "single"                        # "single" | "optimize"
    optimizer_trials: int = 30
    optimizer_stop_early: bool = False
    optimizer_tol: float = 1e-12

    # Penalty weights
    optimizer_w_dl: float = 1e6
    optimizer_w_ul: float = 1e6
    optimizer_w_out: float = 1e6
    optimizer_w_inf: float = 5e6

    # Feasibility tolerances
    dl_vrate_tol: float = 1e-3
    ul_vrate_tol: float = 1e-2
    outage_tol: float = 0.0
    infeasible_frac_tol: float = 0.0

    # Optional stage2 refinement
    optimizer_stage2_enable: bool = True
    optimizer_stage2_top_k: int = 5
    optimizer_stage2_trials: int = 15
    optimizer_stage2_shrink: float = 0.25

    # -------------------------
    # Optimizer rigor enhancements
    # -------------------------
    optimizer_sampling_strategy: str = "random"         # "random" | "lhs"
    optimizer_adaptive_refine: bool = True
    optimizer_adaptive_refine_top_k: int = 10
    optimizer_adaptive_refine_shrink: float = 0.35

    optimizer_parallel_enable: bool = False
    optimizer_parallel_workers: int = 0                 # 0 -> auto
    optimizer_cache_enable: bool = True
    optimizer_cache_round_decimals: int = 10

    optimizer_prune_enable: bool = False
    optimizer_prune_checkpoints: Optional[List[float]] = None   # fractions in (0,1], e.g. [0.25,0.5,0.75]
    optimizer_prune_penalized_score_factor: float = 5.0         # prune if clearly worse than incumbent
    optimizer_prune_violation_hard_cap: float = 1.0             # optional guard

    # Multi-seed optimization / validation
    optimizer_train_seeds: Optional[List[int]] = None
    optimizer_val_seeds: Optional[List[int]] = None
    optimizer_validate_top_k: int = 5
    optimizer_validation_mode: str = "mean_worst"       # "mean" | "worst" | "mean_worst"
    optimizer_report_seed_sensitivity: bool = True

    # -------------------------
    # Core simulation time
    # -------------------------
    J: int = 24
    I: int = 60
    kappa: float = 60.0

    # -------------------------
    # Energy units
    # -------------------------
    solar_units: str = "W"                    # "W" | "J_per_step"
    mt_harvest_units: str = "J_per_step"      # "W" | "J_per_step"

    # -------------------------
    # Topology
    # -------------------------
    S_pico: int = 3

    # -------------------------
    # Bandwidth
    # -------------------------
    B_DL_macro: float = 10e6
    B_UL_macro: float = 10e6
    B_DL_pico: float = 5e6
    B_UL_pico: float = 5e6

    # -------------------------
    # Noise
    # -------------------------
    N0: float = 4e-21

    # -------------------------
    # QoS thresholds
    # -------------------------
    RDL_min: float = 2e6
    RUL_min: float = 1e6
    zeta: float = 0.10

    # -------------------------
    # BS power model
    # -------------------------
    P_support_macro: float = 120.0
    Delta_macro: float = 4.0
    P_idle_macro: float = 15.0
    P_support_pico: float = 60.0
    Delta_pico: float = 3.0
    P_idle_pico: float = 8.0

    # -------------------------
    # MT power model
    # -------------------------
    theta: float = 0.7
    alpha_m: float = 0.3
    beta_m: float = 1e-8

    # -------------------------
    # Policies
    # -------------------------
    policy_bs: str = "threshold_uniform"
    policy_mt: str = "threshold_uniform"

    # Activation-aware policy integration flags
    policy_enable_activation_actions: bool = True
    policy_two_stage_enable: bool = True
    policy_diagnostics_enable: bool = True

    # -------------------------
    # Power bounds
    # -------------------------
    Pbs_min: float = 1.0
    Pbs_max: float = 20.0
    Pmt_min: float = 0.01
    Pmt_max: float = 0.50

    # -------------------------
    # Users
    # -------------------------
    users_mean_macro_dl: float = 20.0
    users_mean_macro_ul: float = 15.0
    users_mean_pico_dl: float = 10.0
    users_mean_pico_ul: float = 8.0

    # Optional demand dynamics controls (for more realistic coupling)
    demand_arrival_process: str = "poisson"            # "poisson" | "bursty_poisson"
    user_session_memory: bool = False
    user_session_stay_prob: float = 0.0                # if session memory enabled
    user_burst_prob: float = 0.0                       # bursty mode
    user_burst_multiplier: float = 1.0

    # -------------------------
    # Channel gains
    # -------------------------
    ch_gain_mean_macro: float = 1e-13
    ch_gain_mean_pico: float = 3e-13

    # -------------------------
    # File size model
    # -------------------------
    x: float = 0.8
    y: float = 0.2
    a: float = 2.0
    b: float = 0.7
    L_bar: float = 1000.0

    # -------------------------
    # MT energy dynamics
    # -------------------------
    mt_E_init_mean: float = 40000.0
    mt_E_init_std: float = 5000.0
    mt_E_max: float = 60000.0
    mt_Emin: float = 5000.0
    mt_Emax: float = 55000.0  # back-compat alias
    mt_harvest_mean: float = 0.0
    mt_harvest_std: float = 0.0

    # -------------------------
    # BS energy
    # -------------------------
    bs_batt_init: float = 5000.0
    bs_batt_max: float = 10000.0
    bs_batt_charge_limit_W: float = float("inf")
    bs_batt_discharge_limit_W: float = float("inf")

    solar_mean: float = 5.0
    solar_std: float = 2.0

    grid_cost: float = 1.0
    solar_cost: float = 0.2
    batt_cost: float = 0.1
    grid_tariff_24: Optional[List[float]] = None

    mu_charge: float = 0.9
    phi_discharge: float = 0.9

    grid_charge_enable: bool = False
    grid_charge_price_threshold: float = float("inf")
    grid_charge_target_soc_frac: float = 0.8
    grid_charge_max_W: float = 0.0

    # -------------------------
    # BS Activation / Sleep Logic
    # -------------------------
    enable_bs_activation_logic: bool = True
    bs_init_active: bool = True

    bs_wake_queue_threshold: float = 1.0
    bs_sleep_queue_threshold: float = 0.1
    bs_wake_user_threshold: float = 1.0
    bs_sleep_user_threshold: float = 0.0

    bs_min_up_steps: int = 1
    bs_min_down_steps: int = 1
    bs_startup_delay_steps: int = 0
    bs_startup_cost: float = 0.0

    # -------------------------
    # Queue / Service Coupling
    # -------------------------
    enable_queue_dynamics: bool = True
    queue_max_dl: float = 1e12
    queue_max_ul: float = 1e12
    queue_drop_enable: bool = True
    queue_service_efficiency: float = 1.0
    queue_demand_multiplier: float = 1.0

    # -------------------------
    # Outage modeling
    # -------------------------
    outage_mode: str = "any"                  # "any" | "ul_energy" | "rate" | "composite"
    outage_estimator: str = "ewma"            # "empirical" | "ewma" | "window"
    outage_ewma_alpha: float = 0.02
    outage_window: int = 50

    # -------------------------
    # Diagnostics / strictness
    # -------------------------
    strict_engine_mode: bool = False
    diagnostics_enable: bool = True
    diagnostics_save_run_json: bool = True
    diagnostics_warning_preview_limit: int = 50

    # -------------------------
    # Reproducibility
    # -------------------------
    seed: int = 0

    # -------------------------
    # Construction helpers
    # -------------------------
    @staticmethod
    def _coerce_scalar(v: Any) -> Any:
        """
        Make JSON-loaded strings behave:
          "3" -> 3, "3.5" -> 3.5, "true" -> True, "inf" -> inf
        """
        if isinstance(v, (int, float, bool)) or v is None:
            return v

        if isinstance(v, str):
            s = v.strip()
            sl = s.lower()
            if sl in {"true", "false"}:
                return sl == "true"
            if sl in {"inf", "+inf", "infinity", "+infinity"}:
                return float("inf")
            if sl in {"-inf", "-infinity"}:
                return float("-inf")
            try:
                if "." in s or "e" in sl:
                    return float(s)
                return int(s)
            except Exception:
                return v

        return v

    @staticmethod
    def _coerce_enum(v: Any, allowed: List[str], default: str) -> str:
        try:
            s = str(v).strip().lower()
        except Exception:
            return default
        allowed_l = [a.lower() for a in allowed]
        if s in allowed_l:
            return allowed[allowed_l.index(s)]
        return default

    @staticmethod
    def _coerce_int_list(v: Any, default: Optional[List[int]] = None) -> Optional[List[int]]:
        if v is None:
            return None
        if isinstance(v, str):
            s = v.strip()
            if s == "":
                return None
            try:
                parsed = json.loads(s)
                v = parsed
            except Exception:
                parts = [p.strip() for p in s.split(",") if p.strip() != ""]
                out: List[int] = []
                for p in parts:
                    try:
                        out.append(int(float(p)))
                    except Exception:
                        return default
                return out if out else None

        try:
            arr = np.asarray(v, dtype=float).reshape(-1)
            if arr.size == 0:
                return None
            out = [int(x) for x in arr.tolist()]
            return out
        except Exception:
            return default

    @staticmethod
    def _coerce_float_list(v: Any, *, require_len: Optional[int] = None) -> Optional[List[float]]:
        if v is None:
            return None
        try:
            arr = np.asarray(v, dtype=float).reshape(-1)
            if require_len is not None and arr.size != require_len:
                return None
            if not np.all(np.isfinite(arr)):
                return None
            return list(arr.tolist())
        except Exception:
            return None

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SimConfig":
        from config_schema import default_config_dict

        base = default_config_dict()
        base.update(d or {})

        allowed_keys = set(SimConfig.__annotations__.keys())

        # Back-compat aliases
        if "mt_Emax" in base and "mt_E_max" not in base:
            base["mt_E_max"] = base["mt_Emax"]

        alias_map = {
            "plot_profile_mode": "plot_mode",
            "bs_activation_enable": "enable_bs_activation_logic",
            "queue_dynamics_enable": "enable_queue_dynamics",
            "strict_mode": "strict_engine_mode",
        }
        for old_k, new_k in alias_map.items():
            if old_k in base and new_k not in base:
                base[new_k] = base[old_k]

        cleaned: Dict[str, Any] = {}
        for k, v in base.items():
            if k in allowed_keys:
                cleaned[k] = SimConfig._coerce_scalar(v)

        cleaned["save_level"] = SimConfig._coerce_enum(
            cleaned.get("save_level", "standard"),
            ["minimal", "standard", "debug"],
            "standard",
        )
        cleaned["plot_profile"] = SimConfig._coerce_enum(
            cleaned.get("plot_profile", "thesis"),
            ["minimal", "thesis", "debug", "exhaustive"],
            "thesis",
        )
        cleaned["plot_mode"] = SimConfig._coerce_enum(
            cleaned.get("plot_mode", "thesis_clean"),
            ["thesis_clean", "debug_diagnostics", "distribution_analysis"],
            "thesis_clean",
        )
        cleaned["plot_annotations"] = SimConfig._coerce_enum(
            cleaned.get("plot_annotations", "thresholds"),
            ["none", "peaks", "thresholds", "all"],
            "thresholds",
        )
        cleaned["mode"] = SimConfig._coerce_enum(
            cleaned.get("mode", "single"),
            ["single", "optimize"],
            "single",
        )
        cleaned["solar_units"] = SimConfig._coerce_enum(
            cleaned.get("solar_units", "W"),
            ["W", "J_per_step"],
            "W",
        )
        cleaned["mt_harvest_units"] = SimConfig._coerce_enum(
            cleaned.get("mt_harvest_units", "J_per_step"),
            ["W", "J_per_step"],
            "J_per_step",
        )
        cleaned["optimizer_sampling_strategy"] = SimConfig._coerce_enum(
            cleaned.get("optimizer_sampling_strategy", "random"),
            ["random", "lhs"],
            "random",
        )
        cleaned["optimizer_validation_mode"] = SimConfig._coerce_enum(
            cleaned.get("optimizer_validation_mode", "mean_worst"),
            ["mean", "worst", "mean_worst"],
            "mean_worst",
        )
        cleaned["demand_arrival_process"] = SimConfig._coerce_enum(
            cleaned.get("demand_arrival_process", "poisson"),
            ["poisson", "bursty_poisson"],
            "poisson",
        )
        cleaned["outage_mode"] = SimConfig._coerce_enum(
            cleaned.get("outage_mode", "any"),
            ["any", "ul_energy", "rate", "composite"],
            "any",
        )
        cleaned["outage_estimator"] = SimConfig._coerce_enum(
            cleaned.get("outage_estimator", "ewma"),
            ["empirical", "ewma", "window"],
            "ewma",
        )

        if "grid_tariff_24" in cleaned:
            cleaned["grid_tariff_24"] = SimConfig._coerce_float_list(
                cleaned.get("grid_tariff_24"), require_len=24
            )

        if "optimizer_train_seeds" in cleaned:
            cleaned["optimizer_train_seeds"] = SimConfig._coerce_int_list(cleaned.get("optimizer_train_seeds"))
        if "optimizer_val_seeds" in cleaned:
            cleaned["optimizer_val_seeds"] = SimConfig._coerce_int_list(cleaned.get("optimizer_val_seeds"))

        if "optimizer_prune_checkpoints" in cleaned:
            chk = SimConfig._coerce_float_list(cleaned.get("optimizer_prune_checkpoints"))
            if chk is not None:
                chk = [float(x) for x in chk if np.isfinite(x)]
                cleaned["optimizer_prune_checkpoints"] = chk if len(chk) > 0 else None
            else:
                cleaned["optimizer_prune_checkpoints"] = None

        for key in (
            "dl_vrate_tol",
            "ul_vrate_tol",
            "outage_tol",
            "infeasible_frac_tol",
            "optimizer_tol",
            "optimizer_stage2_shrink",
            "optimizer_adaptive_refine_shrink",
            "outage_ewma_alpha",
            "queue_service_efficiency",
            "queue_demand_multiplier",
            "grid_charge_target_soc_frac",
            "user_session_stay_prob",
            "user_burst_prob",
            "user_burst_multiplier",
        ):
            if key in cleaned:
                try:
                    cleaned[key] = float(cleaned[key])
                except Exception:
                    pass

        for key in (
            "optimizer_trials",
            "optimizer_stage2_top_k",
            "optimizer_stage2_trials",
            "optimizer_adaptive_refine_top_k",
            "optimizer_parallel_workers",
            "optimizer_cache_round_decimals",
            "optimizer_validate_top_k",
            "J",
            "I",
            "S_pico",
            "seed",
            "bs_min_up_steps",
            "bs_min_down_steps",
            "bs_startup_delay_steps",
            "outage_window",
            "diagnostics_warning_preview_limit",
        ):
            if key in cleaned:
                try:
                    cleaned[key] = int(cleaned[key])
                except Exception:
                    pass

        if "queue_service_efficiency" in cleaned:
            try:
                cleaned["queue_service_efficiency"] = float(np.clip(cleaned["queue_service_efficiency"], 0.0, 1.0))
            except Exception:
                pass

        if "outage_ewma_alpha" in cleaned:
            try:
                cleaned["outage_ewma_alpha"] = float(np.clip(cleaned["outage_ewma_alpha"], 1e-6, 1.0))
            except Exception:
                pass

        if "grid_charge_target_soc_frac" in cleaned:
            try:
                cleaned["grid_charge_target_soc_frac"] = float(np.clip(cleaned["grid_charge_target_soc_frac"], 0.0, 1.0))
            except Exception:
                pass

        if "user_session_stay_prob" in cleaned:
            try:
                cleaned["user_session_stay_prob"] = float(np.clip(cleaned["user_session_stay_prob"], 0.0, 1.0))
            except Exception:
                pass

        if "user_burst_prob" in cleaned:
            try:
                cleaned["user_burst_prob"] = float(np.clip(cleaned["user_burst_prob"], 0.0, 1.0))
            except Exception:
                pass

        if cleaned.get("optimizer_prune_checkpoints") is None:
            cleaned["optimizer_prune_checkpoints"] = [0.25, 0.5, 0.75]

        return SimConfig(**cleaned)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def copy_with(self, **kwargs: Any) -> "SimConfig":
        """
        Convenience for optimizer stage2 refinement and what-if variations.
        """
        return replace(self, **kwargs)


# =========================
# Simulation Outputs
# =========================

@dataclass
class SimOutputs:
    timeseries: Dict[str, np.ndarray] = field(default_factory=dict)
    aggregates: Dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: Dict[str, np.ndarray] = field(default_factory=dict)

    meta: Dict[str, Any] = field(default_factory=dict)
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Back-compat: some old code used outputs.arrays only
        if self.arrays and not self.timeseries:
            self.timeseries = dict(self.arrays)
        if self.timeseries and not self.arrays:
            self.arrays = dict(self.timeseries)

    def list_all_keys(self) -> List[str]:
        return sorted(
            list(self.timeseries.keys())
            + list(self.aggregates.keys())
            + list(self.diagnostics.keys())
        )

    def get_json_from_diagnostics(self, key: str) -> Optional[Any]:
        v = self.diagnostics.get(key)
        if v is None:
            return None
        try:
            s = np.asarray(v).reshape(-1)[0]
            if isinstance(s, bytes):
                s = s.decode("utf-8")
            return json.loads(str(s))
        except Exception:
            return None

    # Structured accessors (optional diagnostics payloads)
    def constraint_margins(self) -> Optional[Dict[str, Any]]:
        return self.get_json_from_diagnostics("constraint_margins_json")

    def penalty_breakdown(self) -> Optional[Dict[str, Any]]:
        return self.get_json_from_diagnostics("penalty_breakdown_json")

    def worst_violations(self) -> Optional[List[Dict[str, Any]]]:
        return self.get_json_from_diagnostics("worst_violations_json")

    def optimizer_summary(self) -> Optional[Dict[str, Any]]:
        return self.get_json_from_diagnostics("optimizer_summary_json")

    def run_diagnostics(self) -> Optional[Dict[str, Any]]:
        meta_rd = self.meta.get("run_diagnostics")
        return meta_rd if isinstance(meta_rd, dict) else None


# =========================
# Run Summary
# =========================

@dataclass
class RunSummary:
    """
    Backward- and forward-compatible summary schema.

    IMPORTANT:
    - `metrics.py` currently constructs this using:
      objective_value, total_cost, avg_outage_proxy, dl_violation_rate, ul_violation_rate,
      infeasible_fraction, numerical_warning, penalty_lambda
    - Older code may expect fields like objective, penalized, outage_mean, etc.
    """

    # Core fields used by current metrics.py (kept first for positional friendliness)
    objective_value: float = 0.0
    total_cost: float = 0.0
    avg_outage_proxy: float = 0.0
    dl_violation_rate: float = 0.0
    ul_violation_rate: float = 0.0
    infeasible_fraction: float = 0.0
    numerical_warning: bool = False
    penalty_lambda: float = 0.0

    # Optional but commonly useful summary stats (current/legacy)
    dl_any_violation_rate: float = 0.0
    ul_any_violation_rate: float = 0.0
    pd_est_mean: float = 0.0
    pd_est_max: float = 0.0

    # Optimizer extensions
    feasible: Optional[bool] = None
    objective: Optional[float] = None           # raw cost objective (legacy alias style)
    penalized: Optional[float] = None           # penalized score (used for ranking)
    near_feasible_distance: Optional[float] = None

    # Penalty breakdown
    penalty_total: Optional[float] = None
    penalty_dl: Optional[float] = None
    penalty_ul: Optional[float] = None
    penalty_outage: Optional[float] = None
    penalty_energy: Optional[float] = None
    penalty_infeasible: Optional[float] = None

    # Outage / feasibility details
    outage_mean: Optional[float] = None
    outage_excess: Optional[float] = None
    feasible_dl: Optional[bool] = None
    feasible_ul: Optional[bool] = None
    feasible_outage: Optional[bool] = None
    feasible_infeasible_frac: Optional[bool] = None

    # Diagnostics summary additions
    active_fraction_mean: Optional[float] = None
    active_fraction_std: Optional[float] = None
    pd_est_unique_values: Optional[int] = None

    dl_violation_count: Optional[int] = None
    ul_violation_count: Optional[int] = None
    outage_event_count: Optional[int] = None

    zero_user_dl_fraction: Optional[float] = None
    zero_user_ul_fraction: Optional[float] = None

    energy_constraint_binding_rate_mt: Optional[float] = None
    energy_constraint_binding_rate_bs: Optional[float] = None

    power_clip_rate_bs_min: Optional[float] = None
    power_clip_rate_bs_max: Optional[float] = None
    power_clip_rate_mt_min: Optional[float] = None
    power_clip_rate_mt_max: Optional[float] = None

    notes: Optional[List[str]] = None

    def __post_init__(self) -> None:
        # Keep legacy aliases synchronized when omitted
        if self.objective is None:
            self.objective = float(self.objective_value)

        # outage_mean is a common legacy field name, keep it aligned with avg_outage_proxy
        if self.outage_mean is None:
            self.outage_mean = float(self.avg_outage_proxy)

        # pd_est_mean default can reasonably mirror outage proxy if not explicitly set
        if self.pd_est_mean == 0.0 and np.isfinite(self.avg_outage_proxy):
            self.pd_est_mean = float(self.avg_outage_proxy)

        # penalized may be unavailable in single-run mode, default to objective_value
        if self.penalized is None:
            self.penalized = float(self.objective_value)

    # Convenience aliases for older/newer code readability
    @property
    def objective_score(self) -> float:
        return float(self.objective_value)

    @property
    def outage_proxy_mean(self) -> float:
        return float(self.avg_outage_proxy)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =========================
# Run Bundle
# =========================

RunMode = Literal["baseline", "stress", "adversarial", "infeasible"]


@dataclass
class RunBundle:
    config: SimConfig
    preflight: Dict[str, Any]
    outputs: SimOutputs
    summary: RunSummary

    run_mode: RunMode = "baseline"
    thesis_version: Optional[str] = None

    run_dir: Optional[str] = None
    plots_dir: Optional[str] = None
    timeseries_csv: Optional[str] = None

    artifacts: Dict[str, Any] = field(default_factory=dict)

    def list_all_arrays(self) -> List[str]:
        return self.outputs.list_all_keys()
