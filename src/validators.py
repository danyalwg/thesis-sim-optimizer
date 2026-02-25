from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple
import math
import json


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate a simulation config dictionary.

    Returns:
      {
        "errors": [...],
        "warnings": [...],
        "notes": [...],
        "derived": {...}
      }

    Design goals:
    - Never throws on bad inputs.
    - Strong numeric validation.
    - Scientific plausibility + degeneracy-risk warnings.
    - Forward-compatible (prefer warnings over hard failures for unknown policy names etc.).
    """

    errors: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []
    derived: Dict[str, Any] = {}

    # -----------------------------
    # Local helpers
    # -----------------------------
    def _as_float(key: str, default: float = float("nan")) -> float:
        if key not in cfg:
            return default
        v = cfg.get(key)
        if v is None:
            return default
        try:
            if isinstance(v, str):
                s = v.strip().lower()
                if s in {"inf", "+inf", "infinity", "+infinity"}:
                    return float("inf")
                if s in {"-inf", "-infinity"}:
                    return float("-inf")
            return float(v)
        except Exception:
            return default

    def _as_int(key: str, default: int = -1) -> int:
        if key not in cfg:
            return default
        v = cfg.get(key)
        if v is None:
            return default
        try:
            return int(float(v))
        except Exception:
            return default

    def _isfinite(x: float) -> bool:
        try:
            return math.isfinite(float(x))
        except Exception:
            return False

    def _safe_ratio(a: float, b: float) -> float:
        try:
            if not (_isfinite(a) and _isfinite(b)) or b == 0:
                return float("nan")
            return float(a) / float(b)
        except Exception:
            return float("nan")

    def _clamp(x: float, lo: float, hi: float) -> float:
        if not _isfinite(x):
            return x
        return max(lo, min(hi, x))

    def req_finite(key: str) -> float:
        v = _as_float(key)
        if not _isfinite(v):
            errors.append(f"{key} must be a finite number.")
        return v

    def req_pos(key: str) -> float:
        v = req_finite(key)
        if _isfinite(v) and v <= 0:
            errors.append(f"{key} must be > 0.")
        return v

    def req_nonneg(key: str) -> float:
        v = req_finite(key)
        if _isfinite(v) and v < 0:
            errors.append(f"{key} must be >= 0.")
        return v

    def opt_nonneg(key: str, default: float = float("nan")) -> float:
        if key not in cfg:
            return default
        v = _as_float(key, default=default)
        if not _isfinite(v):
            errors.append(f"{key} must be a finite number if provided.")
            return float("nan")
        if v < 0:
            errors.append(f"{key} must be >= 0.")
        return v

    def opt_finite(key: str, default: float = float("nan")) -> float:
        if key not in cfg:
            return default
        v = _as_float(key, default=default)
        if not _isfinite(v):
            errors.append(f"{key} must be a finite number if provided.")
            return float("nan")
        return v

    def opt_bool(key: str, default: bool = False) -> bool:
        if key not in cfg:
            return default
        v = cfg.get(key)
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            try:
                if _isfinite(float(v)):
                    return bool(int(v))
            except Exception:
                pass
        if isinstance(v, str):
            s = v.strip().lower()
            if s in {"true", "1", "yes", "y", "on"}:
                return True
            if s in {"false", "0", "no", "n", "off"}:
                return False
        warnings.append(f"{key} could not be parsed as bool; treating as {default}.")
        return default

    def opt_enum(key: str, allowed: List[str], default: str) -> str:
        if key not in cfg:
            return default
        try:
            s = str(cfg.get(key)).strip().lower()
        except Exception:
            errors.append(f"{key} must be one of {allowed}.")
            return default
        allowed_l = [a.lower() for a in allowed]
        if s in allowed_l:
            return allowed[allowed_l.index(s)]
        errors.append(f"{key} must be one of {allowed}.")
        return default

    def _as_list(key: str) -> Optional[List[Any]]:
        if key not in cfg:
            return None
        v = cfg.get(key)
        if v is None:
            return None
        if isinstance(v, str):
            s = v.strip()
            if s == "":
                return None
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return parsed
                return None
            except Exception:
                # comma-separated fallback
                parts = [p.strip() for p in s.split(",") if p.strip() != ""]
                return parts if parts else None
        try:
            return list(v)
        except Exception:
            return None

    def _as_float_list(key: str, require_len: Optional[int] = None) -> Optional[List[float]]:
        seq = _as_list(key)
        if seq is None:
            return None
        out: List[float] = []
        for item in seq:
            try:
                f = float(item)
            except Exception:
                return None
            if not _isfinite(f):
                return None
            out.append(f)
        if require_len is not None and len(out) != require_len:
            return None
        return out

    def _as_int_list(key: str) -> Optional[List[int]]:
        seq = _as_list(key)
        if seq is None:
            return None
        out: List[int] = []
        for item in seq:
            try:
                out.append(int(float(item)))
            except Exception:
                return None
        return out

    def _clamp01_err(key: str, v: float) -> None:
        if not _isfinite(v):
            errors.append(f"{key} must be finite.")
            return
        if v < 0.0 or v > 1.0:
            errors.append(f"{key} must be within [0, 1].")

    def _approx_required_power_for_rate(B: float, N0: float, G: float, Rmin: float, m_users: float) -> Tuple[float, float]:
        """
        Approx inverse Shannon power threshold:
          R = (B/m) * log2(1 + P G / (N0 B/m))
        => P = ((2^(R m/B)-1) * N0 * B/m) / G
        Returns (snr_req, P_req)
        """
        if not all(_isfinite(x) for x in [B, N0, G, Rmin, m_users]):
            return (float("nan"), float("nan"))
        if B <= 0 or N0 <= 0 or G <= 0 or m_users <= 0:
            return (float("nan"), float("nan"))
        try:
            exponent = _clamp((Rmin * m_users) / B, -50.0, 50.0)
            snr_req = (2.0 ** exponent) - 1.0
            bw_user = B / m_users
            p_req = (snr_req * N0 * bw_user) / G
            return float(snr_req), float(p_req)
        except Exception:
            return (float("nan"), float("nan"))

    def _push_derived(key: str, value: Any) -> None:
        derived[key] = value

    # -----------------------------
    # Output / plotting controls
    # -----------------------------
    save_level = opt_enum("save_level", ["minimal", "standard", "debug"], "standard")
    plot_profile = opt_enum("plot_profile", ["minimal", "thesis", "debug", "exhaustive"], "thesis")
    plot_mode = opt_enum("plot_mode", ["thesis_clean", "debug_diagnostics", "distribution_analysis"], "thesis_clean")
    plot_annotations = opt_enum("plot_annotations", ["none", "peaks", "thresholds", "all"], "thresholds")

    plot_log_hist_y = opt_bool("plot_log_hist_y", False)
    plot_conditional_histograms = opt_bool("plot_conditional_histograms", True)
    plot_add_degeneracy_flags = opt_bool("plot_add_degeneracy_flags", True)
    plot_shade_infeasible_periods = opt_bool("plot_shade_infeasible_periods", True)
    export_svg = opt_bool("export_svg", False)
    output_time_first = opt_bool("output_time_first", False)

    if save_level == "debug":
        notes.append("save_level='debug' will generate many artifacts and large run folders.")
    if plot_profile in {"debug", "exhaustive"}:
        notes.append("plot_profile is large; plot generation may be slow and produce many files.")
    if plot_mode == "distribution_analysis" and not plot_conditional_histograms:
        warnings.append("plot_mode='distribution_analysis' is most useful with plot_conditional_histograms=True.")
    if plot_log_hist_y and plot_mode == "thesis_clean":
        notes.append("plot_log_hist_y=True can make thesis histograms harder to read if not labeled carefully.")
    if export_svg:
        notes.append("export_svg=True may increase plot export time and disk usage.")
    if output_time_first:
        notes.append("output_time_first=True changes 2D array layout to (T, S)/(T, M); ensure plotting/metrics expect this.")

    # -----------------------------
    # Optimizer / mode
    # -----------------------------
    mode = opt_enum("mode", ["single", "optimize"], "single")

    optimizer_trials = _as_int("optimizer_trials", 30)
    optimizer_tol = _as_float("optimizer_tol", 1e-12)

    optimizer_w_dl = _as_float("optimizer_w_dl", 1e6)
    optimizer_w_ul = _as_float("optimizer_w_ul", 1e6)
    optimizer_w_out = _as_float("optimizer_w_out", 1e6)
    optimizer_w_inf = _as_float("optimizer_w_inf", 5e6)

    dl_vrate_tol = _as_float("dl_vrate_tol", 1e-3)
    ul_vrate_tol = _as_float("ul_vrate_tol", 1e-2)
    outage_tol = _as_float("outage_tol", 0.0)
    infeasible_frac_tol = _as_float("infeasible_frac_tol", 0.0)

    optimizer_stop_early = opt_bool("optimizer_stop_early", False)

    stage2_enable = opt_bool("optimizer_stage2_enable", True)
    stage2_top_k = _as_int("optimizer_stage2_top_k", 5)
    stage2_trials = _as_int("optimizer_stage2_trials", 15)
    stage2_shrink = _as_float("optimizer_stage2_shrink", 0.25)

    optimizer_sampling_strategy = opt_enum("optimizer_sampling_strategy", ["random", "lhs"], "random")
    optimizer_adaptive_refine = opt_bool("optimizer_adaptive_refine", True)
    optimizer_adaptive_refine_top_k = _as_int("optimizer_adaptive_refine_top_k", 10)
    optimizer_adaptive_refine_shrink = _as_float("optimizer_adaptive_refine_shrink", 0.35)

    optimizer_parallel_enable = opt_bool("optimizer_parallel_enable", False)
    optimizer_parallel_workers = _as_int("optimizer_parallel_workers", 0)
    optimizer_cache_enable = opt_bool("optimizer_cache_enable", True)
    optimizer_cache_round_decimals = _as_int("optimizer_cache_round_decimals", 10)

    optimizer_prune_enable = opt_bool("optimizer_prune_enable", False)
    optimizer_prune_checkpoints = _as_float_list("optimizer_prune_checkpoints")
    optimizer_prune_penalized_score_factor = _as_float("optimizer_prune_penalized_score_factor", 5.0)
    optimizer_prune_violation_hard_cap = _as_float("optimizer_prune_violation_hard_cap", 1.0)

    optimizer_train_seeds = _as_int_list("optimizer_train_seeds")
    optimizer_val_seeds = _as_int_list("optimizer_val_seeds")
    optimizer_validate_top_k = _as_int("optimizer_validate_top_k", 5)
    optimizer_validation_mode = opt_enum("optimizer_validation_mode", ["mean", "worst", "mean_worst"], "mean_worst")
    optimizer_report_seed_sensitivity = opt_bool("optimizer_report_seed_sensitivity", True)

    if mode == "optimize":
        if optimizer_trials < 1:
            errors.append("optimizer_trials must be >= 1 when mode='optimize'.")
        if not _isfinite(optimizer_tol) or optimizer_tol < 0:
            errors.append("optimizer_tol must be a finite number >= 0.")

        for k, v in [
            ("optimizer_w_dl", optimizer_w_dl),
            ("optimizer_w_ul", optimizer_w_ul),
            ("optimizer_w_out", optimizer_w_out),
            ("optimizer_w_inf", optimizer_w_inf),
        ]:
            if not _isfinite(v) or v < 0:
                errors.append(f"{k} must be a finite number >= 0.")

        _clamp01_err("dl_vrate_tol", dl_vrate_tol)
        _clamp01_err("ul_vrate_tol", ul_vrate_tol)
        _clamp01_err("outage_tol", outage_tol)
        _clamp01_err("infeasible_frac_tol", infeasible_frac_tol)

        if optimizer_trials > 2000:
            warnings.append("optimizer_trials is very large; optimization may take a long time.")
        elif optimizer_trials > 500:
            notes.append("optimizer_trials is moderately large; compute time may be significant.")

        if stage2_top_k < 1:
            errors.append("optimizer_stage2_top_k must be >= 1.")
        if stage2_trials < 0:
            errors.append("optimizer_stage2_trials must be >= 0.")
        if not _isfinite(stage2_shrink) or not (0.0 < stage2_shrink <= 1.0):
            errors.append("optimizer_stage2_shrink must be in (0, 1].")

        if stage2_enable and stage2_trials == 0:
            notes.append("Stage-2 is enabled but optimizer_stage2_trials=0; stage-2 will do nothing.")
        if stage2_enable and optimizer_trials >= 1 and stage2_top_k > optimizer_trials:
            warnings.append("optimizer_stage2_top_k > optimizer_trials; stage-2 centers will repeat.")

        if optimizer_sampling_strategy == "random" and optimizer_trials < 50:
            notes.append("With small optimizer_trials, LHS sampling often gives better parameter-space coverage than pure random search.")

        if optimizer_adaptive_refine:
            if optimizer_adaptive_refine_top_k < 1:
                errors.append("optimizer_adaptive_refine_top_k must be >= 1.")
            if not _isfinite(optimizer_adaptive_refine_shrink) or not (0.0 < optimizer_adaptive_refine_shrink <= 1.0):
                errors.append("optimizer_adaptive_refine_shrink must be in (0, 1].")

        if optimizer_parallel_enable and optimizer_parallel_workers < 0:
            errors.append("optimizer_parallel_workers must be >= 0.")
        if optimizer_cache_round_decimals < 0:
            errors.append("optimizer_cache_round_decimals must be >= 0.")

        if optimizer_prune_enable:
            if not _isfinite(optimizer_prune_penalized_score_factor) or optimizer_prune_penalized_score_factor <= 0:
                errors.append("optimizer_prune_penalized_score_factor must be > 0.")
            if not _isfinite(optimizer_prune_violation_hard_cap) or optimizer_prune_violation_hard_cap < 0:
                errors.append("optimizer_prune_violation_hard_cap must be >= 0.")
            if optimizer_prune_checkpoints is None:
                notes.append("optimizer_prune_enable=True but optimizer_prune_checkpoints not provided; defaults should be used by the engine.")
            else:
                bad_chk = [x for x in optimizer_prune_checkpoints if (not _isfinite(x)) or x <= 0.0 or x > 1.0]
                if bad_chk:
                    errors.append("optimizer_prune_checkpoints must contain only values in (0, 1].")
                if len(optimizer_prune_checkpoints) != len(set(round(x, 12) for x in optimizer_prune_checkpoints)):
                    warnings.append("optimizer_prune_checkpoints contains duplicates.")
                if optimizer_prune_checkpoints != sorted(optimizer_prune_checkpoints):
                    warnings.append("optimizer_prune_checkpoints is not sorted; sorting before use is recommended.")

        if optimizer_train_seeds is not None:
            if len(optimizer_train_seeds) == 0:
                warnings.append("optimizer_train_seeds is empty; it will behave like single-seed optimization.")
            if any(s < 0 for s in optimizer_train_seeds):
                errors.append("optimizer_train_seeds must contain non-negative integers only.")

        if optimizer_val_seeds is not None:
            if len(optimizer_val_seeds) == 0:
                warnings.append("optimizer_val_seeds is empty; no real validation will occur.")
            if any(s < 0 for s in optimizer_val_seeds):
                errors.append("optimizer_val_seeds must contain non-negative integers only.")

        if optimizer_validate_top_k < 1:
            errors.append("optimizer_validate_top_k must be >= 1.")

        if optimizer_train_seeds and optimizer_val_seeds:
            if set(optimizer_train_seeds) & set(optimizer_val_seeds):
                warnings.append("optimizer_train_seeds and optimizer_val_seeds overlap; validation may be optimistic.")

        if optimizer_report_seed_sensitivity and not (optimizer_train_seeds or optimizer_val_seeds):
            notes.append("optimizer_report_seed_sensitivity=True is most useful when optimizer_train_seeds and/or optimizer_val_seeds are provided.")
    else:
        if optimizer_trials > 1:
            notes.append("optimizer_trials is set but mode='single'; it will be ignored.")
        if optimizer_stop_early:
            notes.append("optimizer_stop_early is ignored in mode='single'.")

    if _isfinite(optimizer_tol):
        if optimizer_tol < 1e-10:
            warnings.append("optimizer_tol is extremely strict; floating jitter may affect feasibility classification.")
        elif optimizer_tol > 1e-2:
            warnings.append("optimizer_tol is very loose; runs with nontrivial violations may appear feasible.")

    if mode == "optimize":
        if _isfinite(infeasible_frac_tol) and infeasible_frac_tol == 0.0:
            warnings.append("infeasible_frac_tol=0 is very strict for stochastic simulations.")
        if _isfinite(dl_vrate_tol) and dl_vrate_tol == 0.0:
            warnings.append("dl_vrate_tol=0 means any DL violation marks a run infeasible.")
        if _isfinite(ul_vrate_tol) and ul_vrate_tol == 0.0:
            warnings.append("ul_vrate_tol=0 means any UL violation marks a run infeasible.")

    # -----------------------------
    # Time / resolution
    # -----------------------------
    J = req_pos("J")
    I = req_pos("I")
    kappa = req_pos("kappa")

    J_i = _as_int("J", -1)
    I_i = _as_int("I", -1)
    if _isfinite(J) and J_i > 0 and abs(J - float(J_i)) > 1e-9:
        warnings.append("J is not an integer; engine will truncate to int(J).")
    if _isfinite(I) and I_i > 0 and abs(I - float(I_i)) > 1e-9:
        warnings.append("I is not an integer; engine will truncate to int(I).")
    if _isfinite(kappa) and kappa > 3600:
        warnings.append("kappa is very large (> 1 hour); energy dynamics may be too coarse.")
    elif _isfinite(kappa) and kappa < 0.01:
        warnings.append("kappa is extremely small; simulation may become noisy or slow relative to horizon length.")

    T = float("nan")
    if _isfinite(J) and _isfinite(I):
        T = J * I
        _push_derived("T_steps", int(J_i * I_i) if J_i > 0 and I_i > 0 else float(T))
        if T > 200_000:
            warnings.append("J×I is very large; runs may be slow and outputs huge.")
        elif T > 50_000:
            notes.append("J×I is moderately large; expect higher CPU and storage usage.")

    # -----------------------------
    # Energy units
    # -----------------------------
    solar_units = opt_enum("solar_units", ["W", "J_per_step"], "W")
    mt_units = opt_enum("mt_harvest_units", ["W", "J_per_step"], "J_per_step")

    # -----------------------------
    # Bandwidth / noise
    # -----------------------------
    B_DL_macro = req_pos("B_DL_macro")
    B_UL_macro = req_pos("B_UL_macro")
    B_DL_pico = req_pos("B_DL_pico")
    B_UL_pico = req_pos("B_UL_pico")
    N0 = req_pos("N0")

    if _isfinite(N0) and N0 < 1e-30:
        warnings.append("N0 is extremely small; rates may be unrealistically large.")
    if _isfinite(N0) and N0 > 1e-10:
        warnings.append("N0 is unusually large; QoS may become unrealistically difficult.")

    # -----------------------------
    # QoS thresholds
    # -----------------------------
    RDL_min = req_pos("RDL_min")
    RUL_min = req_pos("RUL_min")
    zeta = req_finite("zeta")
    if _isfinite(zeta) and not (0.0 <= zeta <= 1.0):
        errors.append("zeta must be within [0, 1].")

    # -----------------------------
    # Topology / users
    # -----------------------------
    S_pico = req_nonneg("S_pico")
    S_pico_i = _as_int("S_pico", -1)
    if _isfinite(S_pico) and S_pico_i >= 0 and abs(S_pico - float(S_pico_i)) > 1e-9:
        warnings.append("S_pico is not an integer; engine will truncate to int(S_pico).")

    if _isfinite(S_pico) and S_pico > 50:
        warnings.append("S_pico is very large; memory and plotting load will be heavy.")
    elif _isfinite(S_pico) and S_pico > 15:
        notes.append("S_pico is somewhat large; expect heavier CPU and larger outputs.")

    users_mean_macro_dl = req_nonneg("users_mean_macro_dl")
    users_mean_macro_ul = req_nonneg("users_mean_macro_ul")
    users_mean_pico_dl = req_nonneg("users_mean_pico_dl")
    users_mean_pico_ul = req_nonneg("users_mean_pico_ul")

    demand_arrival_process = opt_enum("demand_arrival_process", ["poisson", "bursty_poisson"], "poisson")
    user_session_memory = opt_bool("user_session_memory", False)
    user_session_stay_prob = opt_finite("user_session_stay_prob", 0.0)
    user_burst_prob = opt_finite("user_burst_prob", 0.0)
    user_burst_multiplier = opt_finite("user_burst_multiplier", 1.0)

    if _isfinite(user_session_stay_prob) and not (0.0 <= user_session_stay_prob <= 1.0):
        errors.append("user_session_stay_prob must be within [0,1].")
    if _isfinite(user_burst_prob) and not (0.0 <= user_burst_prob <= 1.0):
        errors.append("user_burst_prob must be within [0,1].")
    if _isfinite(user_burst_multiplier) and user_burst_multiplier < 1.0:
        warnings.append("user_burst_multiplier < 1 reduces bursts rather than intensifying them.")

    if demand_arrival_process == "bursty_poisson" and (not _isfinite(user_burst_prob) or user_burst_prob <= 0):
        notes.append("demand_arrival_process='bursty_poisson' with user_burst_prob<=0 behaves close to plain Poisson.")
    if user_session_memory and (_isfinite(user_session_stay_prob) and user_session_stay_prob < 0.1):
        notes.append("user_session_memory=True but user_session_stay_prob is low; temporal continuity may remain weak.")

    # -----------------------------
    # Power bounds
    # -----------------------------
    Pbs_min = req_nonneg("Pbs_min")
    Pbs_max = req_pos("Pbs_max")
    if _isfinite(Pbs_min) and _isfinite(Pbs_max) and Pbs_min > Pbs_max:
        errors.append("Pbs_min must be <= Pbs_max.")

    Pmt_min = req_nonneg("Pmt_min")
    Pmt_max = req_pos("Pmt_max")
    if _isfinite(Pmt_min) and _isfinite(Pmt_max) and Pmt_min > Pmt_max:
        errors.append("Pmt_min must be <= Pmt_max.")

    # -----------------------------
    # BS power model
    # -----------------------------
    for k in [
        "P_support_macro", "Delta_macro", "P_idle_macro",
        "P_support_pico", "Delta_pico", "P_idle_pico",
    ]:
        req_nonneg(k)

    P_support_macro = _as_float("P_support_macro")
    Delta_macro = _as_float("Delta_macro")
    P_idle_macro = _as_float("P_idle_macro")
    P_support_pico = _as_float("P_support_pico")
    Delta_pico = _as_float("Delta_pico")
    P_idle_pico = _as_float("P_idle_pico")

    # -----------------------------
    # MT power model
    # -----------------------------
    theta = req_pos("theta")
    alpha_m = req_nonneg("alpha_m")
    beta_m = req_nonneg("beta_m")

    if _isfinite(theta) and theta < 0.05:
        warnings.append("theta is very small; MT power consumption may become excessively high (Ptrans/theta).")

    # -----------------------------
    # File size model (hyper-exponential params)
    # -----------------------------
    x = req_nonneg("x")
    y = req_nonneg("y")
    if _isfinite(x) and _isfinite(y) and (x + y) <= 0:
        errors.append("x + y must be > 0 (mixture weights).")

    a = req_pos("a")
    b = req_pos("b")
    L_bar = req_pos("L_bar")

    # -----------------------------
    # Channel gains
    # -----------------------------
    g_macro = req_pos("ch_gain_mean_macro")
    g_pico = req_pos("ch_gain_mean_pico")

    if _isfinite(g_macro) and g_macro < 1e-15:
        warnings.append("ch_gain_mean_macro is extremely small; required powers may exceed bounds.")
    if _isfinite(g_pico) and g_pico < 1e-15:
        warnings.append("ch_gain_mean_pico is extremely small; required powers may exceed bounds.")

    # -----------------------------
    # MT energy dynamics
    # -----------------------------
    mt_E_init_mean = req_nonneg("mt_E_init_mean")
    mt_E_init_std = req_nonneg("mt_E_init_std")
    mt_E_max = req_pos("mt_E_max")
    mt_Emin = req_nonneg("mt_Emin")

    mt_Emax_alias = opt_nonneg("mt_Emax")
    if _isfinite(mt_Emin) and _isfinite(mt_Emax_alias) and mt_Emin > mt_Emax_alias:
        errors.append("mt_Emin must be <= mt_Emax (alias key).")

    mt_harvest_mean = req_nonneg("mt_harvest_mean")
    mt_harvest_std = req_nonneg("mt_harvest_std")

    if _isfinite(mt_Emin) and _isfinite(mt_E_max) and mt_Emin > mt_E_max:
        errors.append("mt_Emin must be <= mt_E_max.")
    if _isfinite(mt_Emax_alias) and _isfinite(mt_E_max) and mt_Emax_alias > mt_E_max:
        warnings.append("mt_Emax exceeds mt_E_max; MT energy will be clipped.")

    if _isfinite(mt_E_init_mean) and _isfinite(mt_E_max) and mt_E_init_mean > mt_E_max:
        warnings.append("mt_E_init_mean > mt_E_max; many MTs may start clipped at upper bound.")
    if _isfinite(mt_E_init_std) and _isfinite(mt_E_init_mean) and mt_E_init_std > 2.0 * max(mt_E_init_mean, 1e-12):
        warnings.append("mt_E_init_std is very large relative to mt_E_init_mean; MT initial energy distribution may be unrealistic.")

    # -----------------------------
    # BS energy system
    # -----------------------------
    bs_batt_init = req_nonneg("bs_batt_init")
    bs_batt_max = req_pos("bs_batt_max")
    if _isfinite(bs_batt_init) and _isfinite(bs_batt_max) and bs_batt_init > bs_batt_max:
        warnings.append("bs_batt_init > bs_batt_max; BS battery will be clipped.")

    chg_lim = opt_nonneg("bs_batt_charge_limit_W")
    dis_lim = opt_nonneg("bs_batt_discharge_limit_W")
    if _isfinite(chg_lim) and _isfinite(dis_lim) and chg_lim == 0 and dis_lim == 0:
        notes.append("Both BS charge/discharge limits are 0; battery will be effectively unusable.")

    solar_mean = req_nonneg("solar_mean")
    solar_std = req_nonneg("solar_std")
    grid_cost = req_nonneg("grid_cost")
    solar_cost = req_nonneg("solar_cost")
    batt_cost = req_nonneg("batt_cost")

    tariff = _as_float_list("grid_tariff_24", require_len=24)
    if "grid_tariff_24" in cfg and cfg.get("grid_tariff_24") is not None:
        if tariff is None:
            warnings.append("grid_tariff_24 is invalid; it must be a list of 24 finite numbers. Engine should fall back to grid_cost.")
        else:
            if any(t < 0 for t in tariff):
                warnings.append("grid_tariff_24 contains negative values; this implies being paid to consume grid energy.")
            if max(tariff) > 1e6:
                warnings.append("grid_tariff_24 contains extremely large values; costs may dominate the objective.")
            if min(tariff) == max(tariff):
                notes.append("grid_tariff_24 is constant; tariff-aware policies may have little effect.")

    mu = req_finite("mu_charge")
    phi = req_finite("phi_discharge")
    if _isfinite(mu) and not (0.0 < mu <= 1.0):
        errors.append("mu_charge must be in (0, 1].")
    if _isfinite(phi) and not (0.0 < phi <= 1.0):
        errors.append("phi_discharge must be in (0, 1].")

    # Grid charging controls
    grid_charge_enable = opt_bool("grid_charge_enable", False)
    grid_charge_price_threshold = _as_float("grid_charge_price_threshold", float("inf"))
    grid_charge_target_soc_frac = _as_float("grid_charge_target_soc_frac", 0.8)
    grid_charge_max_W = _as_float("grid_charge_max_W", 0.0)

    if grid_charge_enable:
        if not _isfinite(grid_charge_price_threshold) or grid_charge_price_threshold < 0:
            errors.append("grid_charge_price_threshold must be finite and >= 0 when grid_charge_enable=True.")
        if not _isfinite(grid_charge_target_soc_frac) or not (0.0 <= grid_charge_target_soc_frac <= 1.0):
            errors.append("grid_charge_target_soc_frac must be within [0,1] when grid_charge_enable=True.")
        if not _isfinite(grid_charge_max_W) or grid_charge_max_W < 0:
            errors.append("grid_charge_max_W must be finite and >= 0 when grid_charge_enable=True.")
        if _isfinite(grid_charge_max_W) and grid_charge_max_W == 0:
            warnings.append("grid_charge_enable=True but grid_charge_max_W=0; grid charging will never occur.")
        if _isfinite(bs_batt_max) and bs_batt_max == 0:
            errors.append("grid_charge_enable=True but bs_batt_max=0; battery capacity is zero.")
    else:
        if ("grid_charge_max_W" in cfg) and _isfinite(grid_charge_max_W) and grid_charge_max_W > 0:
            notes.append("grid_charge_max_W is set but grid_charge_enable=False; it will be ignored.")

    # -----------------------------
    # Activation / sleep logic (NEW)
    # -----------------------------
    enable_bs_activation_logic = opt_bool("enable_bs_activation_logic", True)
    bs_init_active = opt_bool("bs_init_active", True)

    bs_wake_queue_threshold = opt_nonneg("bs_wake_queue_threshold", 1.0)
    bs_sleep_queue_threshold = opt_nonneg("bs_sleep_queue_threshold", 0.1)
    bs_wake_user_threshold = opt_nonneg("bs_wake_user_threshold", 1.0)
    bs_sleep_user_threshold = opt_nonneg("bs_sleep_user_threshold", 0.0)

    bs_min_up_steps = _as_int("bs_min_up_steps", 1)
    bs_min_down_steps = _as_int("bs_min_down_steps", 1)
    bs_startup_delay_steps = _as_int("bs_startup_delay_steps", 0)
    bs_startup_cost = opt_nonneg("bs_startup_cost", 0.0)

    for key, val in [
        ("bs_min_up_steps", bs_min_up_steps),
        ("bs_min_down_steps", bs_min_down_steps),
        ("bs_startup_delay_steps", bs_startup_delay_steps),
    ]:
        if val < 0:
            errors.append(f"{key} must be >= 0.")

    if _isfinite(bs_wake_queue_threshold) and _isfinite(bs_sleep_queue_threshold):
        if bs_sleep_queue_threshold > bs_wake_queue_threshold:
            warnings.append("bs_sleep_queue_threshold > bs_wake_queue_threshold; queue hysteresis is inverted.")
    if _isfinite(bs_wake_user_threshold) and _isfinite(bs_sleep_user_threshold):
        if bs_sleep_user_threshold > bs_wake_user_threshold:
            warnings.append("bs_sleep_user_threshold > bs_wake_user_threshold; user-count hysteresis is inverted.")

    if enable_bs_activation_logic:
        if bs_min_up_steps == 0 and bs_min_down_steps == 0 and bs_startup_delay_steps == 0:
            notes.append("Activation logic is enabled but no hysteresis/min-up/min-down/startup delay is configured; BS states may chatter.")
        if not bs_init_active and _isfinite(bs_wake_user_threshold) and bs_wake_user_threshold > 1e6 and _isfinite(bs_wake_queue_threshold) and bs_wake_queue_threshold > 1e12:
            warnings.append("BSs start inactive and wake thresholds are extremely high; network may remain asleep.")
    else:
        notes.append("enable_bs_activation_logic=False: BS activity may become traffic-driven or constant, reducing sleep-optimization realism.")

    # -----------------------------
    # Queue / service coupling (NEW)
    # -----------------------------
    enable_queue_dynamics = opt_bool("enable_queue_dynamics", True)
    queue_max_dl = opt_nonneg("queue_max_dl", 1e12)
    queue_max_ul = opt_nonneg("queue_max_ul", 1e12)
    queue_drop_enable = opt_bool("queue_drop_enable", True)
    queue_service_efficiency = opt_finite("queue_service_efficiency", 1.0)
    queue_demand_multiplier = opt_nonneg("queue_demand_multiplier", 1.0)

    if _isfinite(queue_service_efficiency) and not (0.0 <= queue_service_efficiency <= 1.0):
        errors.append("queue_service_efficiency must be within [0,1].")
    if enable_queue_dynamics:
        if _isfinite(queue_max_dl) and queue_max_dl == 0 and not queue_drop_enable:
            warnings.append("queue_max_dl=0 and queue_drop_enable=False creates immediate truncation/degenerate DL queue behavior.")
        if _isfinite(queue_max_ul) and queue_max_ul == 0 and not queue_drop_enable:
            warnings.append("queue_max_ul=0 and queue_drop_enable=False creates immediate truncation/degenerate UL queue behavior.")
        if _isfinite(queue_service_efficiency) and queue_service_efficiency == 0.0:
            warnings.append("queue_service_efficiency=0: queues can only grow (unless no arrivals).")
    else:
        notes.append("enable_queue_dynamics=False: throughput-demand temporal continuity and drop metrics will be weak.")

    # -----------------------------
    # Outage modeling (NEW)
    # -----------------------------
    outage_mode = opt_enum("outage_mode", ["any", "ul_energy", "rate", "composite"], "any")
    outage_estimator = opt_enum("outage_estimator", ["empirical", "ewma", "window"], "ewma")
    outage_ewma_alpha = opt_finite("outage_ewma_alpha", 0.02)
    outage_window = _as_int("outage_window", 50)

    if _isfinite(outage_ewma_alpha) and not (0.0 < outage_ewma_alpha <= 1.0):
        errors.append("outage_ewma_alpha must be in (0,1].")
    if outage_window < 1:
        errors.append("outage_window must be >= 1.")

    if outage_estimator == "window" and outage_window > 0 and _isfinite(T) and T > 0 and outage_window > T:
        notes.append("outage_window > simulation horizon; windowed outage estimate will behave like cumulative average near the end.")
    if outage_mode == "ul_energy" and _isfinite(mt_harvest_mean) and _isfinite(mt_E_init_mean):
        notes.append("outage_mode='ul_energy' ignores DL-rate outages and inactive-BS outage causes by design.")

    # -----------------------------
    # Diagnostics / strictness (NEW)
    # -----------------------------
    strict_engine_mode = opt_bool("strict_engine_mode", False)
    diagnostics_enable = opt_bool("diagnostics_enable", True)
    diagnostics_save_run_json = opt_bool("diagnostics_save_run_json", True)
    diagnostics_warning_preview_limit = _as_int("diagnostics_warning_preview_limit", 50)

    if diagnostics_warning_preview_limit < 0:
        errors.append("diagnostics_warning_preview_limit must be >= 0.")
    if strict_engine_mode:
        notes.append("strict_engine_mode=True: simulation may stop on non-finite intermediate values instead of patching them.")
    if (not diagnostics_enable) and diagnostics_save_run_json:
        warnings.append("diagnostics_save_run_json=True but diagnostics_enable=False; diagnostics output may be empty or limited.")

    # -----------------------------
    # Policy validation
    # -----------------------------
    # Known baseline + requested extensions (allow forward-compat custom names with warning)
    known_policies = {
        "uniform",
        "threshold_uniform",
        "threshold_min",
        "threshold_soft",
        "channel_inversion_like",
        "hysteresis_threshold",
        "cost_aware_threshold",
        "risk_aware",
        "demand_aware",
        "two_stage",
    }

    pbs = str(cfg.get("policy_bs", "")).strip()
    pmt = str(cfg.get("policy_mt", "")).strip()

    if not pbs:
        errors.append("policy_bs must be a non-empty string.")
    elif pbs not in known_policies:
        warnings.append(f"policy_bs='{pbs}' is not in the known set {sorted(list(known_policies))}. If supported by policy.py, this is OK.")

    if not pmt:
        errors.append("policy_mt must be a non-empty string.")
    elif pmt not in known_policies:
        warnings.append(f"policy_mt='{pmt}' is not in the known set {sorted(list(known_policies))}. If supported by policy.py, this is OK.")

    policy_enable_activation_actions = opt_bool("policy_enable_activation_actions", True)
    policy_two_stage_enable = opt_bool("policy_two_stage_enable", True)
    policy_diagnostics_enable = opt_bool("policy_diagnostics_enable", True)

    if mode == "optimize":
        notes.append("For inversion-like policies, keeping auto-scale bounded away from 0 often improves search stability.")

    if policy_two_stage_enable and not policy_enable_activation_actions:
        warnings.append("policy_two_stage_enable=True but policy_enable_activation_actions=False. Two-stage sleep/power optimization intent may not be realized.")

    # -----------------------------
    # Reproducibility
    # -----------------------------
    seed = _as_int("seed", -1)
    if seed < 0:
        errors.append("seed must be a non-negative integer.")

    # -----------------------------
    # Derived summary (NEW)
    # -----------------------------
    # Expected load regime
    S_total = 1 + max(S_pico_i, 0) if S_pico_i >= 0 else None
    if S_total is not None:
        _push_derived("S_total", int(S_total))

    if all(_isfinite(v) for v in [users_mean_macro_dl, users_mean_pico_dl, S_pico]):
        mean_total_dl_users = users_mean_macro_dl + S_pico * users_mean_pico_dl
        _push_derived("mean_total_dl_users", float(mean_total_dl_users))
    else:
        mean_total_dl_users = float("nan")

    if all(_isfinite(v) for v in [users_mean_macro_ul, users_mean_pico_ul, S_pico]):
        mean_total_ul_users = users_mean_macro_ul + S_pico * users_mean_pico_ul
        _push_derived("mean_total_ul_users", float(mean_total_ul_users))
    else:
        mean_total_ul_users = float("nan")

    _push_derived("expected_load_regime", {
        "macro_dl_mean_users": users_mean_macro_dl if _isfinite(users_mean_macro_dl) else None,
        "macro_ul_mean_users": users_mean_macro_ul if _isfinite(users_mean_macro_ul) else None,
        "pico_dl_mean_users": users_mean_pico_dl if _isfinite(users_mean_pico_dl) else None,
        "pico_ul_mean_users": users_mean_pico_ul if _isfinite(users_mean_pico_ul) else None,
        "demand_arrival_process": demand_arrival_process,
        "user_session_memory": bool(user_session_memory),
    })

    # Rough required SNR / power envelopes for m=1 and mean-load regimes
    snr_req_dl_macro_m1, p_req_dl_macro_m1 = _approx_required_power_for_rate(B_DL_macro, N0, g_macro, RDL_min, 1.0)
    snr_req_ul_macro_m1, p_req_ul_macro_m1 = _approx_required_power_for_rate(B_UL_macro, N0, g_macro, RUL_min, 1.0)

    # Mean-load approximations (macro only and pico only)
    m_dl_macro_mean = max(users_mean_macro_dl, 1.0) if _isfinite(users_mean_macro_dl) else float("nan")
    m_ul_macro_mean = max(users_mean_macro_ul, 1.0) if _isfinite(users_mean_macro_ul) else float("nan")
    m_dl_pico_mean = max(users_mean_pico_dl, 1.0) if _isfinite(users_mean_pico_dl) else float("nan")
    m_ul_pico_mean = max(users_mean_pico_ul, 1.0) if _isfinite(users_mean_pico_ul) else float("nan")

    snr_req_dl_macro_mean, p_req_dl_macro_mean = _approx_required_power_for_rate(B_DL_macro, N0, g_macro, RDL_min, m_dl_macro_mean)
    snr_req_ul_macro_mean, p_req_ul_macro_mean = _approx_required_power_for_rate(B_UL_macro, N0, g_macro, RUL_min, m_ul_macro_mean)
    snr_req_dl_pico_mean, p_req_dl_pico_mean = _approx_required_power_for_rate(B_DL_pico, N0, g_pico, RDL_min, m_dl_pico_mean)
    snr_req_ul_pico_mean, p_req_ul_pico_mean = _approx_required_power_for_rate(B_UL_pico, N0, g_pico, RUL_min, m_ul_pico_mean)

    _push_derived("implied_required_snr", {
        "dl_macro_m1": snr_req_dl_macro_m1 if _isfinite(snr_req_dl_macro_m1) else None,
        "ul_macro_m1": snr_req_ul_macro_m1 if _isfinite(snr_req_ul_macro_m1) else None,
        "dl_macro_mean_load": snr_req_dl_macro_mean if _isfinite(snr_req_dl_macro_mean) else None,
        "ul_macro_mean_load": snr_req_ul_macro_mean if _isfinite(snr_req_ul_macro_mean) else None,
        "dl_pico_mean_load": snr_req_dl_pico_mean if _isfinite(snr_req_dl_pico_mean) else None,
        "ul_pico_mean_load": snr_req_ul_pico_mean if _isfinite(snr_req_ul_pico_mean) else None,
    })

    _push_derived("approx_required_powers", {
        "dl_macro_m1_mean_gain_W": p_req_dl_macro_m1 if _isfinite(p_req_dl_macro_m1) else None,
        "ul_macro_m1_mean_gain_W": p_req_ul_macro_m1 if _isfinite(p_req_ul_macro_m1) else None,
        "dl_macro_mean_load_mean_gain_W": p_req_dl_macro_mean if _isfinite(p_req_dl_macro_mean) else None,
        "ul_macro_mean_load_mean_gain_W": p_req_ul_macro_mean if _isfinite(p_req_ul_macro_mean) else None,
        "dl_pico_mean_load_mean_gain_W": p_req_dl_pico_mean if _isfinite(p_req_dl_pico_mean) else None,
        "ul_pico_mean_load_mean_gain_W": p_req_ul_pico_mean if _isfinite(p_req_ul_pico_mean) else None,
    })

    # Ratios to bounds
    _push_derived("required_power_to_bound_ratios", {
        "dl_macro_m1_over_Pbs_max": _safe_ratio(p_req_dl_macro_m1, Pbs_max),
        "ul_macro_m1_over_Pmt_max": _safe_ratio(p_req_ul_macro_m1, Pmt_max),
        "dl_macro_mean_over_Pbs_max": _safe_ratio(p_req_dl_macro_mean, Pbs_max),
        "ul_macro_mean_over_Pmt_max": _safe_ratio(p_req_ul_macro_mean, Pmt_max),
        "dl_pico_mean_over_Pbs_max": _safe_ratio(p_req_dl_pico_mean, Pbs_max),
        "ul_pico_mean_over_Pmt_max": _safe_ratio(p_req_ul_pico_mean, Pmt_max),
    })

    # Rough BS load/energy envelope heuristics
    # Approx BS TX power at threshold + support/idle (very rough, for warning only)
    approx_bs_macro_total_W = float("nan")
    if all(_isfinite(v) for v in [P_support_macro, Delta_macro, p_req_dl_macro_mean, P_idle_macro]):
        try:
            # Assume active for roughness, TX threshold at mean load
            approx_bs_macro_total_W = P_support_macro + Delta_macro * max(0.0, p_req_dl_macro_mean) + P_idle_macro
        except Exception:
            approx_bs_macro_total_W = float("nan")

    approx_bs_pico_total_W = float("nan")
    if all(_isfinite(v) for v in [P_support_pico, Delta_pico, p_req_dl_pico_mean, P_idle_pico]):
        try:
            approx_bs_pico_total_W = P_support_pico + Delta_pico * max(0.0, p_req_dl_pico_mean) + P_idle_pico
        except Exception:
            approx_bs_pico_total_W = float("nan")

    approx_bs_energy = {
        "macro_total_power_est_W": approx_bs_macro_total_W if _isfinite(approx_bs_macro_total_W) else None,
        "pico_total_power_est_W": approx_bs_pico_total_W if _isfinite(approx_bs_pico_total_W) else None,
        "solar_mean_input_units": solar_mean if _isfinite(solar_mean) else None,
        "solar_units": solar_units,
    }
    _push_derived("rough_bs_energy_envelope", approx_bs_energy)

    # MT energy rough heuristic (very approximate)
    # If mt_harvest_units=W convert to J/step using kappa. If already J/step, use directly.
    mt_harvest_mean_J_step = float("nan")
    if _isfinite(mt_harvest_mean) and _isfinite(kappa):
        if mt_units == "W":
            mt_harvest_mean_J_step = mt_harvest_mean * kappa
        else:
            mt_harvest_mean_J_step = mt_harvest_mean

    # Rough MT consume threshold from UL threshold power only (ignores alpha/beta dynamics)
    approx_mt_tx_threshold_W = p_req_ul_macro_mean if _isfinite(p_req_ul_macro_mean) else float("nan")
    approx_mt_total_power_threshold_W = float("nan")
    if all(_isfinite(v) for v in [approx_mt_tx_threshold_W, theta, alpha_m]):
        try:
            # crude lower-order proxy, ignores beta*r term for simplicity
            approx_mt_total_power_threshold_W = (approx_mt_tx_threshold_W / max(theta, 1e-12)) + alpha_m
        except Exception:
            approx_mt_total_power_threshold_W = float("nan")

    approx_mt_consume_J_step = float("nan")
    if _isfinite(approx_mt_total_power_threshold_W) and _isfinite(kappa):
        approx_mt_consume_J_step = approx_mt_total_power_threshold_W * kappa

    harvest_consume_ratio = _safe_ratio(mt_harvest_mean_J_step, approx_mt_consume_J_step)
    _push_derived("rough_mt_energy_envelope", {
        "mt_harvest_mean_J_per_step": mt_harvest_mean_J_step if _isfinite(mt_harvest_mean_J_step) else None,
        "mt_consume_threshold_proxy_J_per_step": approx_mt_consume_J_step if _isfinite(approx_mt_consume_J_step) else None,
        "mt_harvest_to_consume_ratio_proxy": harvest_consume_ratio if _isfinite(harvest_consume_ratio) else None,
        "mt_harvest_units": mt_units,
    })

    # -----------------------------
    # Plausibility & degeneracy-risk warnings (NEW)
    # -----------------------------
    # Too-easy / too-hard QoS heuristics
    ratios = derived.get("required_power_to_bound_ratios", {})
    try:
        dl_ratio_macro_mean = float(ratios.get("dl_macro_mean_over_Pbs_max"))
    except Exception:
        dl_ratio_macro_mean = float("nan")
    try:
        ul_ratio_macro_mean = float(ratios.get("ul_macro_mean_over_Pmt_max"))
    except Exception:
        ul_ratio_macro_mean = float("nan")

    # Existing style notes, but stronger
    if _isfinite(RDL_min) and _isfinite(B_DL_macro) and (RDL_min < 0.01 * B_DL_macro):
        notes.append("RDL_min is low relative to macro downlink bandwidth; DL violations may be rare.")
    if _isfinite(RUL_min) and _isfinite(B_UL_macro) and (RUL_min < 0.01 * B_UL_macro):
        notes.append("RUL_min is low relative to macro uplink bandwidth; UL violations may be rare.")

    # Hard regime
    if _isfinite(dl_ratio_macro_mean) and dl_ratio_macro_mean > 2.0:
        warnings.append("DL QoS likely hard at mean macro load: approximate required BS power exceeds Pbs_max by >2×.")
    elif _isfinite(dl_ratio_macro_mean) and dl_ratio_macro_mean > 1.0:
        warnings.append("DL QoS may be hard at mean macro load: approximate required BS power exceeds Pbs_max.")

    if _isfinite(ul_ratio_macro_mean) and ul_ratio_macro_mean > 2.0:
        warnings.append("UL QoS likely hard at mean macro load: approximate required MT power exceeds Pmt_max by >2×.")
    elif _isfinite(ul_ratio_macro_mean) and ul_ratio_macro_mean > 1.0:
        warnings.append("UL QoS may be hard at mean macro load: approximate required MT power exceeds Pmt_max.")

    # Easy / degenerate regime
    if _isfinite(dl_ratio_macro_mean) and dl_ratio_macro_mean < 0.05:
        warnings.append("DL QoS may be trivially easy at mean macro load (required BS power << Pbs_max). Outage/violation terms may become weakly informative.")
    if _isfinite(ul_ratio_macro_mean) and ul_ratio_macro_mean < 0.05:
        warnings.append("UL QoS may be trivially easy at mean macro load (required MT power << Pmt_max). Outage/violation terms may become weakly informative.")

    if _isfinite(harvest_consume_ratio):
        if harvest_consume_ratio > 10.0:
            warnings.append("MT harvest appears to dominate MT consumption by a large factor (proxy >10×). MT energy constraints may be non-binding.")
        elif harvest_consume_ratio > 3.0:
            notes.append("MT harvest may dominate MT consumption (proxy >3×); verify MT energy constraints are active in results.")

    if solar_units == "W" and _isfinite(solar_mean) and _isfinite(approx_bs_macro_total_W):
        solar_to_macro_load_ratio = _safe_ratio(solar_mean, approx_bs_macro_total_W)
        _push_derived("solar_to_macro_load_ratio_proxy", solar_to_macro_load_ratio if _isfinite(solar_to_macro_load_ratio) else None)
        if _isfinite(solar_to_macro_load_ratio) and solar_to_macro_load_ratio > 5.0:
            warnings.append("Solar mean appears much larger than rough macro BS load proxy. BS grid cost optimization may become trivial.")
        elif _isfinite(solar_to_macro_load_ratio) and solar_to_macro_load_ratio > 2.0:
            notes.append("Solar mean may dominate BS load for some periods; verify battery and grid use are still active.")

    # Outage-target looseness
    if _isfinite(zeta):
        if zeta >= 0.5:
            warnings.append("zeta is very loose (>=0.5). Outage constraint may be weak.")
        elif zeta <= 1e-4:
            notes.append("zeta is very strict (<=1e-4). Fully feasible runs may be rare in stochastic settings.")

    # Activation degeneracy risk
    if enable_bs_activation_logic:
        if (_isfinite(bs_wake_user_threshold) and _isfinite(bs_sleep_user_threshold)
                and _isfinite(users_mean_macro_dl) and _isfinite(users_mean_macro_ul)):
            macro_user_mean_total = users_mean_macro_dl + users_mean_macro_ul
            if bs_sleep_user_threshold <= 0 and bs_wake_user_threshold <= 1 and macro_user_mean_total > 5:
                notes.append("BS activation may stay mostly ON in macro cells under current user thresholds unless queue-based sleeping becomes active.")
    else:
        # This is one of the explicit checks you asked for
        if mode == "optimize" and (optimizer_w_out > 0 or optimizer_w_inf > 0 or grid_cost > 0):
            warnings.append("Optimization includes energy/cost/outage objectives but enable_bs_activation_logic=False. active_fraction may remain constant and sleep optimization intent is not realized.")

    # Optimization intent vs policy controls
    if mode == "optimize" and enable_bs_activation_logic and not policy_enable_activation_actions:
        warnings.append("enable_bs_activation_logic=True but policy_enable_activation_actions=False. BS sleep may be governed only by engine thresholds, not policy optimization.")
    if mode == "optimize" and ("two_stage" in (pbs.lower() if pbs else "")) and not policy_two_stage_enable:
        warnings.append("policy_bs suggests two-stage behavior but policy_two_stage_enable=False.")
    if mode == "optimize" and optimizer_w_out > 0 and outage_mode == "ul_energy":
        notes.append("optimizer_w_out > 0 with outage_mode='ul_energy' means outage penalties ignore DL-rate and activation-caused outages.")

    # Queue/traffic realism warning
    if not enable_queue_dynamics and mode == "optimize":
        warnings.append("enable_queue_dynamics=False in optimize mode may cause policy optimization to overfit per-step randomness instead of temporal service continuity.")

    # Cost triviality warning
    if _isfinite(grid_cost) and _isfinite(solar_cost) and _isfinite(batt_cost):
        if abs(grid_cost - solar_cost) < 1e-12 and abs(grid_cost - batt_cost) < 1e-12:
            notes.append("grid_cost, solar_cost, and batt_cost are equal; source-selection cost tradeoffs may be weak.")

    # -----------------------------
    # Feasibility envelope label (NEW)
    # -----------------------------
    hard_flags = 0
    easy_flags = 0
    if _isfinite(dl_ratio_macro_mean):
        if dl_ratio_macro_mean > 1.0:
            hard_flags += 1
        if dl_ratio_macro_mean < 0.05:
            easy_flags += 1
    if _isfinite(ul_ratio_macro_mean):
        if ul_ratio_macro_mean > 1.0:
            hard_flags += 1
        if ul_ratio_macro_mean < 0.05:
            easy_flags += 1
    if _isfinite(harvest_consume_ratio) and harvest_consume_ratio > 10.0:
        easy_flags += 1

    if hard_flags >= 2:
        feasibility_envelope = "likely_hard"
    elif easy_flags >= 2:
        feasibility_envelope = "likely_easy_or_degenerate"
    elif hard_flags == 1 and easy_flags == 0:
        feasibility_envelope = "mixed_but_qos_hard"
    elif easy_flags == 1 and hard_flags == 0:
        feasibility_envelope = "mixed_but_potentially_easy"
    else:
        feasibility_envelope = "mixed_or_uncertain"

    _push_derived("rough_feasibility_envelope", feasibility_envelope)

    # -----------------------------
    # Final cleanup and return
    # -----------------------------
    # Remove NaN/inf from derived where JSON serialization would be messy
    def _json_clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _json_clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_json_clean(v) for v in obj]
        if isinstance(obj, tuple):
            return [_json_clean(v) for v in obj]
        if isinstance(obj, float):
            if not math.isfinite(obj):
                return None
            return obj
        return obj

    derived = _json_clean(derived)

    return {
        "errors": errors,
        "warnings": warnings,
        "notes": notes,
        "derived": derived,
    }
