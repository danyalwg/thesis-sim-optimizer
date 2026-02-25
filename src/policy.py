from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional, Tuple, List
import numpy as np


# =============================================================================
# Structured policy actions (activation-aware)
# =============================================================================

@dataclass
class PolicyAction:
    """
    Unified action object for the simulator.

    Fields:
      - p_bs: BS transmit power array/scalar
      - p_mt: MT transmit power array/scalar
      - activate_macro: bool or scalar {0,1}
      - activate_pico_mask: bool array (or scalar bool if single BS model)
      - battery_charge_action: optional placeholder for future extensions
      - diagnostics: per-decision debug metadata (clipping rates, thresholds, etc.)
      - policy_name: normalized policy family used
      - policy_params: effective sampled / provided parameters
    """
    p_bs: np.ndarray
    p_mt: np.ndarray
    activate_macro: Any
    activate_pico_mask: Any
    battery_charge_action: Optional[Any] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    policy_name: str = ""
    policy_params: Dict[str, float] = field(default_factory=dict)


# =============================================================================
# Policy parameter space
# =============================================================================

def default_param_space() -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Return parameter ranges for each policy.

    Format:
      {
        "policy_name": {
           "param_name": {"low": ..., "high": ...}
        }
      }

    Notes:
    - Some parameters span multiple orders of magnitude; sampling uses log-uniform.
    - Added activation-aware parameters for sleep/activation decisions and hysteresis.
    """
    return {
        "uniform": {},

        "threshold_uniform": {
            "thr_margin_mult": {"low": 1.0, "high": 1.8},
            "thr_margin_add": {"low": 0.0, "high": 5.0},
            "u_floor": {"low": 0.0, "high": 0.6},
        },

        "threshold_min": {},

        "threshold_soft": {
            "mix": {"low": 0.3, "high": 0.97},
            "thr_margin_mult": {"low": 1.0, "high": 2.2},
            "thr_margin_add": {"low": 0.0, "high": 8.0},
        },

        "channel_inversion_like": {
            "auto_scale": {"low": 0.0, "high": 1.0},
            "inv_k_mult": {"low": 1e-2, "high": 1e2},
            "inv_k": {"low": 1e-12, "high": 1e6},
            "eps": {"low": 1e-18, "high": 1e-6},
            "inv_exp": {"low": 0.5, "high": 2.5},
            "thr_margin_mult": {"low": 1.0, "high": 1.8},
            "thr_margin_add": {"low": 0.0, "high": 5.0},
        },

        # New: activation-aware threshold with hysteresis
        "hysteresis_threshold": {
            "wake_thr_mult": {"low": 1.0, "high": 2.5},
            "wake_thr_add": {"low": 0.0, "high": 8.0},
            "sleep_thr_mult": {"low": 0.2, "high": 1.5},
            "sleep_thr_add": {"low": 0.0, "high": 4.0},
            "soc_wake_min": {"low": 0.02, "high": 0.30},
            "soc_sleep_max": {"low": 0.05, "high": 0.60},
            "min_up_steps": {"low": 0.0, "high": 20.0},
            "min_down_steps": {"low": 0.0, "high": 20.0},
            "thr_margin_mult": {"low": 1.0, "high": 2.0},
            "thr_margin_add": {"low": 0.0, "high": 6.0},
        },

        # New: cost-aware threshold (tariff + SOC dependent)
        "cost_aware_threshold": {
            "tariff_weight": {"low": 0.0, "high": 5.0},
            "soc_weight": {"low": 0.0, "high": 5.0},
            "base_activation_bias": {"low": -2.0, "high": 2.0},
            "high_tariff_sleep_bias": {"low": 0.0, "high": 4.0},
            "low_soc_sleep_bias": {"low": 0.0, "high": 4.0},
            "thr_margin_mult": {"low": 1.0, "high": 2.2},
            "thr_margin_add": {"low": 0.0, "high": 8.0},
            "u_floor": {"low": 0.0, "high": 0.6},
        },

        # New: risk-aware threshold (reserve-conscious)
        "risk_aware_threshold": {
            "reserve_target_soc": {"low": 0.05, "high": 0.80},
            "reserve_penalty": {"low": 0.0, "high": 8.0},
            "activation_reserve_min": {"low": 0.01, "high": 0.50},
            "risk_power_backoff": {"low": 0.0, "high": 0.8},
            "thr_margin_mult": {"low": 1.0, "high": 2.5},
            "thr_margin_add": {"low": 0.0, "high": 10.0},
        },

        # New: demand-aware threshold (user-count conditional)
        "demand_aware_threshold": {
            "users_wake_thr": {"low": 0.0, "high": 20.0},
            "users_sleep_thr": {"low": 0.0, "high": 10.0},
            "demand_wake_thr": {"low": 0.0, "high": 100.0},
            "demand_sleep_thr": {"low": 0.0, "high": 50.0},
            "demand_gain": {"low": 0.0, "high": 5.0},
            "thr_margin_mult": {"low": 1.0, "high": 2.2},
            "thr_margin_add": {"low": 0.0, "high": 8.0},
        },

        # New: two-stage policy (activation first, power second)
        "two_stage_threshold": {
            "stage1_mode": {"low": 0.0, "high": 3.0},  # discretized internally
            "act_score_gain_demand": {"low": 0.0, "high": 5.0},
            "act_score_gain_soc": {"low": 0.0, "high": 5.0},
            "act_score_gain_tariff": {"low": 0.0, "high": 5.0},
            "act_score_bias": {"low": -3.0, "high": 3.0},
            "act_score_threshold": {"low": -2.0, "high": 3.0},
            "thr_margin_mult": {"low": 1.0, "high": 2.5},
            "thr_margin_add": {"low": 0.0, "high": 10.0},
            "mix": {"low": 0.2, "high": 0.98},
        },
    }


# =============================================================================
# Sampling utilities (log-uniform + correlated + LHS)
# =============================================================================

def _is_log_param(name: str) -> bool:
    n = (name or "").strip().lower()
    # IMPORTANT: do not classify every "_mult" as log-uniform.
    # Threshold multipliers are better sampled linearly for stability.
    explicit = {"inv_k", "eps", "inv_k_mult"}
    return n in explicit or n.endswith("_eps") or n.endswith("_scale_log")


def _sample_log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0.0 or hi <= lo:
        return float(lo) if np.isfinite(lo) else 1.0
    a = np.log(lo)
    b = np.log(hi)
    return float(np.exp(rng.uniform(a, b)))


def _sample_linear(rng: np.random.Generator, lo: float, hi: float) -> float:
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return float(lo) if np.isfinite(lo) else 0.0
    return float(rng.uniform(lo, hi))


def _normalize_unit_to_range(u: float, lo: float, hi: float, log_scale: bool = False) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return float(lo) if np.isfinite(lo) else 0.0
    if log_scale:
        if lo <= 0.0:
            return _sample_linear(np.random.default_rng(), lo, hi)
        return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
    return float(lo + u * (hi - lo))


def _lhs_unit_samples(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """
    Simple Latin Hypercube sampling in [0,1]^d without external deps.
    """
    n = int(max(1, n))
    d = int(max(1, d))
    U = np.zeros((n, d), dtype=float)
    for j in range(d):
        cut = (np.arange(n) + rng.random(n)) / n
        rng.shuffle(cut)
        U[:, j] = cut
    return U


def _normalize_policy_name(p: str) -> str:
    s = str(p or "").strip().lower()
    aliases = {
        "thr_uniform": "threshold_uniform",
        "threshold": "threshold_uniform",
        "thr": "threshold_uniform",
        "threshold_hard": "threshold_min",
        "threshold_max": "threshold_min",
        "soft_threshold": "threshold_soft",
        "threshold_blend": "threshold_soft",
        "channel_inversion": "channel_inversion_like",
        "inversion_like": "channel_inversion_like",
        "ci": "channel_inversion_like",
        "hysteresis": "hysteresis_threshold",
        "cost_aware": "cost_aware_threshold",
        "risk_aware": "risk_aware_threshold",
        "demand_aware": "demand_aware_threshold",
        "two_stage": "two_stage_threshold",
    }
    return aliases.get(s, s)


def normalize_policy_name(p: str) -> str:
    return _normalize_policy_name(p)


def _apply_correlated_threshold_params(params: Dict[str, float], spec: Dict[str, Dict[str, float]], rng: np.random.Generator) -> None:
    """
    Correlated sampling for threshold-related parameters.
    This prevents silly combinations like huge multiplier + huge additive margin too often.
    """
    has_mult = "thr_margin_mult" in spec
    has_add = "thr_margin_add" in spec
    if has_mult and has_add:
        # Sample latent z, then anti-correlate additive term slightly
        z = float(rng.uniform(0.0, 1.0))
        m_spec = spec["thr_margin_mult"]
        a_spec = spec["thr_margin_add"]

        m = _normalize_unit_to_range(z, m_spec["low"], m_spec["high"], log_scale=False)
        # anti-correlated + noise to avoid always extreme thresholds
        z2 = float(np.clip(0.75 * (1.0 - z) + 0.25 * rng.uniform(0.0, 1.0), 0.0, 1.0))
        a = _normalize_unit_to_range(z2, a_spec["low"], a_spec["high"], log_scale=False)

        params["thr_margin_mult"] = float(m)
        params["thr_margin_add"] = float(a)

    # Hysteresis consistency: wake threshold should usually be >= sleep threshold
    if "wake_thr_mult" in params and "sleep_thr_mult" in params:
        if params["wake_thr_mult"] < params["sleep_thr_mult"]:
            params["wake_thr_mult"], params["sleep_thr_mult"] = params["sleep_thr_mult"], params["wake_thr_mult"]
    if "wake_thr_add" in params and "sleep_thr_add" in params:
        if params["wake_thr_add"] < params["sleep_thr_add"]:
            # not mandatory, but generally more sensible
            pass

    # Hysteresis consistency: min_up/down should be integer-like
    for k in ("min_up_steps", "min_down_steps"):
        if k in params:
            params[k] = float(max(0, int(round(params[k]))))


def sample_policy_params(
    rng: np.random.Generator,
    policy: str,
    space: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    prior_center: Optional[Dict[str, float]] = None,
    prior_strength: float = 0.0,
    feasible_center: Optional[Dict[str, float]] = None,
    feasible_radius_frac: float = 0.25,
) -> Dict[str, float]:
    """
    Sample a concrete parameter set for a given policy.

    Enhancements:
      - correlated sampling for related threshold params
      - optional prior-centered shrinkage
      - optional local sampling around feasible_center (adaptive exploitation)
    """
    p = _normalize_policy_name(str(policy or "").strip().lower())
    space = space or default_param_space()
    spec = space.get(p, {})
    if not isinstance(spec, dict) or not spec:
        return {}

    out: Dict[str, float] = {}

    local = isinstance(feasible_center, dict) and len(feasible_center) > 0
    prior_center = prior_center or {}
    prior_strength = float(np.clip(prior_strength, 0.0, 1.0))
    feasible_radius_frac = float(np.clip(feasible_radius_frac, 1e-3, 1.0))

    for name, r in spec.items():
        try:
            lo = float(r["low"])
            hi = float(r["high"])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue

            # Local adaptive sampling around feasible center
            if local and name in feasible_center and np.isfinite(float(feasible_center[name])):
                c = float(feasible_center[name])
                width = (hi - lo) * feasible_radius_frac
                lo2 = max(lo, c - width)
                hi2 = min(hi, c + width)
                if hi2 > lo2:
                    if _is_log_param(name) and lo2 > 0:
                        x = _sample_log_uniform(rng, lo2, hi2)
                    else:
                        x = _sample_linear(rng, lo2, hi2)
                else:
                    x = float(np.clip(c, lo, hi))
            else:
                if _is_log_param(name):
                    x = _sample_log_uniform(rng, lo, hi)
                else:
                    x = _sample_linear(rng, lo, hi)

            # Prior shrinkage (pull sampled x toward prior center)
            if name in prior_center:
                pc = float(prior_center[name])
                if np.isfinite(pc):
                    x = (1.0 - prior_strength) * x + prior_strength * float(np.clip(pc, lo, hi))

            out[name] = float(np.clip(x, lo, hi))
        except Exception:
            continue

    # Apply correlated constraints after base sampling
    _apply_correlated_threshold_params(out, spec, rng)

    return out


def sample_policy_params_lhs(
    rng: np.random.Generator,
    policy: str,
    n_samples: int,
    space: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> List[Dict[str, float]]:
    """
    Generate a batch of parameter samples using Latin Hypercube Sampling.
    Useful for stage-1 exploration before local refinement.
    """
    p = _normalize_policy_name(str(policy or "").strip().lower())
    space = space or default_param_space()
    spec = space.get(p, {})
    if not isinstance(spec, dict) or not spec:
        return [{} for _ in range(int(max(1, n_samples)))]

    names = list(spec.keys())
    n = int(max(1, n_samples))
    d = len(names)
    U = _lhs_unit_samples(rng, n=n, d=d)

    out: List[Dict[str, float]] = []
    for i in range(n):
        params: Dict[str, float] = {}
        for j, name in enumerate(names):
            r = spec[name]
            lo = float(r["low"])
            hi = float(r["high"])
            params[name] = _normalize_unit_to_range(U[i, j], lo, hi, log_scale=_is_log_param(name))
        _apply_correlated_threshold_params(params, spec, rng)
        out.append(params)
    return out


# =============================================================================
# Power selection helpers
# =============================================================================

def _clip(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.minimum(np.maximum(x, lo), hi)


def _as_array(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _safe_bounds(P_low: float, P_high: float) -> Tuple[float, float]:
    lo = float(P_low)
    hi = float(P_high)
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return lo, hi


def _thr_with_margin(thr: np.ndarray, mult: float, add: float, P_low: float) -> np.ndarray:
    thr = _as_array(thr)
    thr = np.where(np.isfinite(thr), thr, P_low)

    mult = float(mult)
    add = float(add)

    if not np.isfinite(mult) or mult <= 0.0:
        mult = 1.0
    if not np.isfinite(add) or add < 0.0:
        add = 0.0

    out = mult * thr + add
    out = np.where(np.isfinite(out), out, P_low)
    return out


def _robust_median(x: np.ndarray, fallback: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float(fallback)
    return float(np.median(x))


def _broadcast2(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    shape = np.broadcast(a, b).shape
    return (
        np.broadcast_to(a, shape).astype(float, copy=False),
        np.broadcast_to(b, shape).astype(float, copy=False),
    )


def _choose_powers_core(
    rng: np.random.Generator,
    policy: str,
    G: np.ndarray,
    P_low: float,
    P_high: float,
    thr: np.ndarray,
    params: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Internal power selector returning both powers and introspection diagnostics.
    """
    p = _normalize_policy_name(str(policy or "").strip().lower())
    params = params or {}
    P_low, P_high = _safe_bounds(P_low, P_high)

    thr_arr = _as_array(thr)
    G_arr = _as_array(G)

    thr_arr = np.where(np.isfinite(thr_arr), thr_arr, P_low)
    G_arr = np.where(np.isfinite(G_arr), G_arr, 0.0)

    thr_b, G_b = _broadcast2(thr_arr, G_arr)
    shape = thr_b.shape

    diag: Dict[str, Any] = {
        "policy": p,
        "shape": tuple(int(s) for s in shape),
        "P_low": float(P_low),
        "P_high": float(P_high),
        "thr_stats": _basic_stats(thr_b),
        "G_stats": _basic_stats(G_b),
        "inversion_auto_scale": None,
    }

    if p == "uniform":
        u = rng.random(size=shape)
        out = P_low + (P_high - P_low) * u
        out = _clip(out, P_low, P_high)
        diag.update(_power_clip_diagnostics(out, P_low, P_high))
        return out, diag

    if p == "threshold_min":
        out = np.maximum(thr_b, P_low)
        out = _clip(out, P_low, P_high)
        diag.update(_power_clip_diagnostics(out, P_low, P_high))
        return out, diag

    if p == "threshold_uniform":
        mult = float(params.get("thr_margin_mult", 1.0))
        add = float(params.get("thr_margin_add", 0.0))
        u_floor = float(params.get("u_floor", 0.0))

        if not np.isfinite(u_floor) or u_floor < 0.0:
            u_floor = 0.0
        if u_floor >= 1.0:
            u_floor = 0.99

        thr2 = _thr_with_margin(thr_b, mult, add, P_low)
        lo = np.maximum(thr2, P_low)
        lo_clip = np.minimum(lo, P_high)

        u = u_floor + (1.0 - u_floor) * rng.random(size=shape)
        out = lo_clip + (P_high - lo_clip) * u
        out = _clip(out, P_low, P_high)

        diag["thr_eff_stats"] = _basic_stats(thr2)
        diag["u_floor"] = float(u_floor)
        diag.update(_power_clip_diagnostics(out, P_low, P_high))
        return out, diag

    if p == "threshold_soft":
        mix = float(params.get("mix", 0.8))
        mult = float(params.get("thr_margin_mult", 1.0))
        add = float(params.get("thr_margin_add", 0.0))

        if not np.isfinite(mix):
            mix = 0.8
        mix = float(np.clip(mix, 0.0, 1.0))

        thr2 = _thr_with_margin(thr_b, mult, add, P_low)
        thr2 = np.maximum(thr2, P_low)

        u = rng.random(size=shape)
        U = P_low + (P_high - P_low) * u

        out = mix * thr2 + (1.0 - mix) * U
        out = np.maximum(out, thr2)
        out = _clip(out, P_low, P_high)

        diag["thr_eff_stats"] = _basic_stats(thr2)
        diag["mix"] = float(mix)
        diag.update(_power_clip_diagnostics(out, P_low, P_high))
        return out, diag

    if p == "channel_inversion_like":
        inv_exp = float(params.get("inv_exp", 1.0))
        eps = float(params.get("eps", 1e-12))
        mult = float(params.get("thr_margin_mult", 1.0))
        add = float(params.get("thr_margin_add", 0.0))

        if not np.isfinite(inv_exp) or inv_exp <= 0.0:
            inv_exp = 1.0
        if not np.isfinite(eps) or eps <= 0.0:
            eps = 1e-12

        thr2 = _thr_with_margin(thr_b, mult, add, P_low)
        thr2 = np.maximum(thr2, P_low)

        Gsafe = np.maximum(G_b, 0.0)
        denom = np.power(Gsafe + eps, inv_exp)
        denom = np.maximum(denom, eps)

        auto_scale = float(params.get("auto_scale", 0.0))
        use_auto = np.isfinite(auto_scale) and (auto_scale >= 0.5)

        if use_auto:
            inv_k_mult = float(params.get("inv_k_mult", 1.0))
            if not np.isfinite(inv_k_mult) or inv_k_mult <= 0.0:
                inv_k_mult = 1.0
            base = _robust_median(thr2 * denom, fallback=1.0)
            inv_k = inv_k_mult * base
            diag["inversion_auto_scale"] = {
                "enabled": True,
                "inv_k_mult": float(inv_k_mult),
                "base_scale": float(base),
                "inv_k_effective": float(inv_k),
                "inv_exp": float(inv_exp),
                "eps": float(eps),
            }
        else:
            inv_k = float(params.get("inv_k", 1.0))
            if not np.isfinite(inv_k) or inv_k <= 0.0:
                inv_k = 1.0
            diag["inversion_auto_scale"] = {
                "enabled": False,
                "inv_k_effective": float(inv_k),
                "inv_exp": float(inv_exp),
                "eps": float(eps),
            }

        P_raw = inv_k / denom
        out = np.maximum(P_raw, thr2)
        out = _clip(out, P_low, P_high)

        diag["thr_eff_stats"] = _basic_stats(thr2)
        diag["P_raw_stats"] = _basic_stats(P_raw)
        diag.update(_power_clip_diagnostics(out, P_low, P_high))
        return out, diag

    # Unknown fallback to safe threshold-uniform behavior
    lo = np.maximum(thr_b, P_low)
    lo_clip = np.minimum(lo, P_high)
    u = rng.random(size=shape)
    out = lo_clip + (P_high - lo_clip) * u
    out = _clip(out, P_low, P_high)
    diag["fallback"] = True
    diag.update(_power_clip_diagnostics(out, P_low, P_high))
    return out, diag


def choose_powers(
    rng: np.random.Generator,
    policy: str,
    G: np.ndarray,
    P_low: float,
    P_high: float,
    thr: np.ndarray,
    params: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Backward-compatible power-only API used by existing sim_engine code.
    """
    out, _diag = _choose_powers_core(rng, policy, G, P_low, P_high, thr, params=params)
    return out


# =============================================================================
# Activation helpers
# =============================================================================

def _basic_stats(x: np.ndarray) -> Dict[str, float]:
    a = np.asarray(x, dtype=float)
    m = np.isfinite(a)
    if not np.any(m):
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    z = a[m]
    return {
        "mean": float(np.mean(z)),
        "std": float(np.std(z)),
        "min": float(np.min(z)),
        "max": float(np.max(z)),
        "p05": float(np.quantile(z, 0.05)),
        "p50": float(np.quantile(z, 0.50)),
        "p95": float(np.quantile(z, 0.95)),
    }


def _power_clip_diagnostics(p: np.ndarray, P_low: float, P_high: float, tol: float = 1e-12) -> Dict[str, Any]:
    x = np.asarray(p, dtype=float)
    m = np.isfinite(x)
    if not np.any(m):
        return {"power_clip_frac_min": None, "power_clip_frac_max": None}
    z = x[m]
    denom = max(1, z.size)
    return {
        "power_clip_frac_min": float(np.sum(np.abs(z - P_low) <= tol) / denom),
        "power_clip_frac_max": float(np.sum(np.abs(z - P_high) <= tol) / denom),
        "power_stats": _basic_stats(z),
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _as_bool_array_like(x: Any, shape: Tuple[int, ...], default: bool = True) -> np.ndarray:
    if x is None:
        return np.full(shape, bool(default), dtype=bool)
    arr = np.asarray(x)
    if arr.dtype == bool and arr.shape == shape:
        return arr.copy()
    try:
        arrb = np.broadcast_to(arr, shape)
        return (arrb.astype(float) > 0).astype(bool)
    except Exception:
        return np.full(shape, bool(default), dtype=bool)


def _coerce_optional_array(x: Any, shape: Tuple[int, ...], fill: float = 0.0) -> np.ndarray:
    if x is None:
        return np.full(shape, float(fill), dtype=float)
    arr = np.asarray(x, dtype=float)
    try:
        return np.broadcast_to(arr, shape).astype(float, copy=False)
    except Exception:
        return np.full(shape, float(fill), dtype=float)


def _discretize_stage1_mode(v: float) -> int:
    if not np.isfinite(v):
        return 0
    # 0,1,2,3
    return int(np.clip(np.round(v), 0, 3))


def _compute_activation_decision(
    rng: np.random.Generator,
    policy: str,
    params: Dict[str, float],
    shape: Tuple[int, ...],
    thr_ref: np.ndarray,
    user_count: Optional[np.ndarray] = None,
    demand: Optional[np.ndarray] = None,
    soc: Optional[np.ndarray] = None,
    tariff: Optional[np.ndarray] = None,
    prev_active: Optional[np.ndarray] = None,
    up_timer: Optional[np.ndarray] = None,
    down_timer: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Returns activation mask (bool array) and diagnostics.
    """
    p = _normalize_policy_name(policy)
    thr_ref = np.asarray(thr_ref, dtype=float)
    thr_ref = np.where(np.isfinite(thr_ref), thr_ref, 0.0)
    user_count = _coerce_optional_array(user_count, shape, fill=0.0)
    demand = _coerce_optional_array(demand, shape, fill=0.0)
    soc = _coerce_optional_array(soc, shape, fill=1.0)
    tariff = _coerce_optional_array(tariff, shape, fill=0.0)
    prev_active_b = _as_bool_array_like(prev_active, shape, default=True)
    up_timer = _coerce_optional_array(up_timer, shape, fill=0.0)
    down_timer = _coerce_optional_array(down_timer, shape, fill=0.0)

    diag: Dict[str, Any] = {
        "activation_policy_family": p,
        "activation_shape": tuple(int(s) for s in shape),
    }

    # Default behavior for legacy policies: active whenever there is any demand/users or threshold is positive
    if p in {"uniform", "threshold_uniform", "threshold_min", "threshold_soft", "channel_inversion_like"}:
        activate = (demand > 0.0) | (user_count > 0.0) | (thr_ref > 0.0)
        if not np.any(activate):
            activate = np.full(shape, True, dtype=bool)
        diag["activation_rule"] = "legacy_demand_or_users_or_thr"
        diag["activation_fraction"] = float(np.mean(activate))
        return activate.astype(bool), diag

    if p == "hysteresis_threshold":
        wake_mult = float(params.get("wake_thr_mult", 1.2))
        wake_add = float(params.get("wake_thr_add", 0.0))
        sleep_mult = float(params.get("sleep_thr_mult", 0.8))
        sleep_add = float(params.get("sleep_thr_add", 0.0))
        soc_wake_min = float(params.get("soc_wake_min", 0.05))
        soc_sleep_max = float(params.get("soc_sleep_max", 0.1))
        min_up_steps = int(max(0, round(float(params.get("min_up_steps", 0)))))
        min_down_steps = int(max(0, round(float(params.get("min_down_steps", 0)))))

        wake_signal = wake_mult * thr_ref + wake_add + 0.25 * demand + 0.10 * user_count
        sleep_signal = sleep_mult * thr_ref + sleep_add + 0.10 * demand + 0.05 * user_count

        want_wake = (wake_signal > 0.0) & (soc >= soc_wake_min)
        want_sleep = (sleep_signal <= 0.0) | (soc <= soc_sleep_max)

        activate = prev_active_b.copy()
        can_sleep = (~prev_active_b) | (up_timer >= min_up_steps)
        can_wake = prev_active_b | (down_timer >= min_down_steps)

        # Apply hysteresis transitions
        to_wake = (~prev_active_b) & want_wake & can_wake
        to_sleep = prev_active_b & want_sleep & can_sleep

        activate[to_wake] = True
        activate[to_sleep] = False

        diag.update({
            "activation_rule": "hysteresis_threshold",
            "wake_signal_stats": _basic_stats(wake_signal),
            "sleep_signal_stats": _basic_stats(sleep_signal),
            "soc_stats": _basic_stats(soc),
            "min_up_steps": int(min_up_steps),
            "min_down_steps": int(min_down_steps),
            "wake_fraction": float(np.mean(want_wake)),
            "sleep_fraction": float(np.mean(want_sleep)),
            "sleep_to_wake_fraction": float(np.mean(to_wake)),
            "wake_to_sleep_fraction": float(np.mean(to_sleep)),
            "activation_fraction": float(np.mean(activate)),
        })
        return activate.astype(bool), diag

    if p == "cost_aware_threshold":
        tariff_weight = float(params.get("tariff_weight", 1.0))
        soc_weight = float(params.get("soc_weight", 1.0))
        base_activation_bias = float(params.get("base_activation_bias", 0.0))
        high_tariff_sleep_bias = float(params.get("high_tariff_sleep_bias", 1.0))
        low_soc_sleep_bias = float(params.get("low_soc_sleep_bias", 1.0))

        # Normalize features roughly to [0,1]
        tariff_n = _normalize_feature(tariff)
        demand_n = _normalize_feature(demand)
        users_n = _normalize_feature(user_count)
        soc_n = np.clip(soc, 0.0, 1.0)

        score = (
            base_activation_bias
            + 1.5 * demand_n
            + 1.0 * users_n
            + soc_weight * soc_n
            - tariff_weight * tariff_n
            - high_tariff_sleep_bias * (tariff_n > 0.8).astype(float)
            - low_soc_sleep_bias * (soc_n < 0.15).astype(float)
        )

        prob = _sigmoid(score)
        activate = prob >= 0.5

        # Make sure nonzero demand/users can still trigger activation unless energy is critically low
        force_on = ((demand > 0) | (user_count > 0)) & (soc_n > 0.02)
        activate = activate | force_on

        diag.update({
            "activation_rule": "cost_aware_score",
            "score_stats": _basic_stats(score),
            "prob_stats": _basic_stats(prob),
            "tariff_stats": _basic_stats(tariff_n),
            "soc_stats": _basic_stats(soc_n),
            "activation_fraction": float(np.mean(activate)),
        })
        return activate.astype(bool), diag

    if p == "risk_aware_threshold":
        reserve_target_soc = float(params.get("reserve_target_soc", 0.2))
        reserve_penalty = float(params.get("reserve_penalty", 2.0))
        activation_reserve_min = float(params.get("activation_reserve_min", 0.05))

        soc_n = np.clip(soc, 0.0, 1.0)
        demand_n = _normalize_feature(demand)
        users_n = _normalize_feature(user_count)

        reserve_gap = np.maximum(0.0, reserve_target_soc - soc_n)
        score = 1.5 * demand_n + 1.0 * users_n - reserve_penalty * reserve_gap

        activate = (score > 0.25) & (soc_n >= activation_reserve_min)
        # If already active and demand persists, allow staying on with softer threshold
        stay_on = prev_active_b & ((demand > 0) | (user_count > 0)) & (soc_n >= 0.5 * activation_reserve_min)
        activate = activate | stay_on

        diag.update({
            "activation_rule": "risk_aware_reserve",
            "reserve_gap_stats": _basic_stats(reserve_gap),
            "score_stats": _basic_stats(score),
            "soc_stats": _basic_stats(soc_n),
            "activation_fraction": float(np.mean(activate)),
        })
        return activate.astype(bool), diag

    if p == "demand_aware_threshold":
        users_wake_thr = float(params.get("users_wake_thr", 1.0))
        users_sleep_thr = float(params.get("users_sleep_thr", 0.0))
        demand_wake_thr = float(params.get("demand_wake_thr", 1.0))
        demand_sleep_thr = float(params.get("demand_sleep_thr", 0.0))
        demand_gain = float(params.get("demand_gain", 1.0))

        wake = (user_count >= users_wake_thr) | (demand_gain * demand >= demand_wake_thr)
        sleep = (user_count <= users_sleep_thr) & (demand_gain * demand <= demand_sleep_thr)

        activate = prev_active_b.copy()
        activate[(~prev_active_b) & wake] = True
        activate[prev_active_b & sleep] = False

        # safety if demand exists
        activate = activate | ((demand > 0.0) & (soc > 0.01))

        diag.update({
            "activation_rule": "demand_aware_threshold",
            "wake_fraction": float(np.mean(wake)),
            "sleep_fraction": float(np.mean(sleep)),
            "activation_fraction": float(np.mean(activate)),
            "user_count_stats": _basic_stats(user_count),
            "demand_stats": _basic_stats(demand),
        })
        return activate.astype(bool), diag

    if p == "two_stage_threshold":
        stage1_mode = _discretize_stage1_mode(float(params.get("stage1_mode", 0.0)))
        g_d = float(params.get("act_score_gain_demand", 1.0))
        g_s = float(params.get("act_score_gain_soc", 1.0))
        g_t = float(params.get("act_score_gain_tariff", 1.0))
        b0 = float(params.get("act_score_bias", 0.0))
        th = float(params.get("act_score_threshold", 0.0))

        demand_n = _normalize_feature(demand)
        users_n = _normalize_feature(user_count)
        soc_n = np.clip(soc, 0.0, 1.0)
        tariff_n = _normalize_feature(tariff)

        if stage1_mode == 0:
            score = b0 + g_d * demand_n + 0.5 * users_n
        elif stage1_mode == 1:
            score = b0 + g_d * demand_n + 0.5 * users_n + g_s * soc_n
        elif stage1_mode == 2:
            score = b0 + g_d * demand_n + 0.5 * users_n + g_s * soc_n - g_t * tariff_n
        else:
            # mode 3, more conservative
            score = b0 + 1.2 * g_d * demand_n + 0.8 * users_n + 0.6 * g_s * soc_n - 1.2 * g_t * tariff_n

        activate = score >= th
        activate = activate | (((demand > 0.0) | (user_count > 0.0)) & (soc_n > 0.02))

        diag.update({
            "activation_rule": "two_stage_score",
            "stage1_mode": int(stage1_mode),
            "score_stats": _basic_stats(score),
            "score_threshold": float(th),
            "activation_fraction": float(np.mean(activate)),
        })
        return activate.astype(bool), diag

    # default fallback
    activate = np.full(shape, True, dtype=bool)
    diag["activation_rule"] = "fallback_all_on"
    diag["activation_fraction"] = 1.0
    return activate, diag


def _normalize_feature(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    m = np.isfinite(a)
    if not np.any(m):
        return np.zeros_like(a, dtype=float)
    z = a.copy()
    z[~m] = 0.0
    lo = float(np.min(z[m]))
    hi = float(np.max(z[m]))
    if hi <= lo:
        return np.zeros_like(z, dtype=float)
    return (z - lo) / (hi - lo)


# =============================================================================
# Activation-aware policy API
# =============================================================================

def choose_action(
    rng: np.random.Generator,
    policy: str,
    *,
    # BS side
    G_bs: np.ndarray,
    thr_bs: np.ndarray,
    P_bs_low: float,
    P_bs_high: float,
    # MT side
    G_mt: Optional[np.ndarray] = None,
    thr_mt: Optional[np.ndarray] = None,
    P_mt_low: Optional[float] = None,
    P_mt_high: Optional[float] = None,
    # Context for activation/risk/cost/demand aware policies
    user_count: Optional[np.ndarray] = None,
    demand: Optional[np.ndarray] = None,
    soc_bs: Optional[np.ndarray] = None,
    tariff: Optional[np.ndarray] = None,
    prev_active: Optional[np.ndarray] = None,
    up_timer: Optional[np.ndarray] = None,
    down_timer: Optional[np.ndarray] = None,
    # Optional forced macro/pico split semantics
    macro_index: Optional[int] = 0,
    pico_mask_shape: Optional[Tuple[int, ...]] = None,
    # Params
    params: Optional[Dict[str, float]] = None,
) -> PolicyAction:
    """
    Activation-aware policy entry point.

    Returns a structured PolicyAction:
      - p_bs, p_mt
      - activate_macro, activate_pico_mask
      - diagnostics with introspection

    Notes:
    - This is additive and can coexist with old choose_powers-based engine paths.
    - If MT fields are omitted, MT power is inferred from BS shape and zeros/default threshold.
    """
    p = _normalize_policy_name(policy)
    params = dict(params or {})

    # Normalize BS arrays
    G_bs_arr = _as_array(G_bs)
    thr_bs_arr = _as_array(thr_bs)
    G_bs_arr = np.where(np.isfinite(G_bs_arr), G_bs_arr, 0.0)
    thr_bs_arr = np.where(np.isfinite(thr_bs_arr), thr_bs_arr, 0.0)
    thr_bs_b, G_bs_b = _broadcast2(thr_bs_arr, G_bs_arr)
    shape_bs = thr_bs_b.shape

    # Activation stage
    activate_bs, act_diag = _compute_activation_decision(
        rng=rng,
        policy=p,
        params=params,
        shape=shape_bs,
        thr_ref=thr_bs_b,
        user_count=user_count,
        demand=demand,
        soc=soc_bs,
        tariff=tariff,
        prev_active=prev_active,
        up_timer=up_timer,
        down_timer=down_timer,
    )

    # BS power stage
    p_bs, pbs_diag = _choose_powers_core(
        rng=rng,
        policy=_power_subpolicy_for(p),
        G=G_bs_b,
        P_low=P_bs_low,
        P_high=P_bs_high,
        thr=thr_bs_b,
        params=params,
    )

    # Zero or suppress power for inactive BS
    p_bs = np.where(activate_bs, p_bs, 0.0)
    pbs_diag["post_activation_zero_fraction"] = float(np.mean(~activate_bs))
    pbs_diag["post_activation_power_stats"] = _basic_stats(p_bs)

    # MT side defaults
    if G_mt is None:
        G_mt_arr = np.ones_like(G_bs_b, dtype=float)
    else:
        G_mt_arr = _as_array(G_mt)
    if thr_mt is None:
        thr_mt_arr = np.zeros_like(G_mt_arr, dtype=float)
    else:
        thr_mt_arr = _as_array(thr_mt)

    # Default MT bounds if omitted
    if P_mt_low is None:
        P_mt_low = 0.0
    if P_mt_high is None:
        P_mt_high = max(float(P_mt_low) + 1.0, 1.0)

    thr_mt_b, G_mt_b = _broadcast2(np.asarray(thr_mt_arr, dtype=float), np.asarray(G_mt_arr, dtype=float))
    p_mt, pmt_diag = _choose_powers_core(
        rng=rng,
        policy=_mt_power_subpolicy_for(p),
        G=G_mt_b,
        P_low=float(P_mt_low),
        P_high=float(P_mt_high),
        thr=thr_mt_b,
        params=params,
    )

    # Risk-aware power backoff (optional)
    if p == "risk_aware_threshold":
        risk_power_backoff = float(np.clip(params.get("risk_power_backoff", 0.0), 0.0, 0.99))
        if soc_bs is not None:
            soc_b = _coerce_optional_array(soc_bs, p_bs.shape, fill=1.0)
            # backoff stronger when SOC is low
            low_soc_factor = np.clip(1.0 - soc_b, 0.0, 1.0)
            p_bs = p_bs * (1.0 - risk_power_backoff * low_soc_factor)

    # Split macro and pico activation if meaningful
    activate_macro, activate_pico_mask = _split_macro_pico_activation(
        activate_bs=activate_bs,
        macro_index=macro_index,
        pico_mask_shape=pico_mask_shape,
    )

    # Optional battery action placeholder (future storage/charge logic)
    battery_charge_action = _battery_charge_placeholder(policy=p, params=params, shape=shape_bs, soc_bs=soc_bs, tariff=tariff)

    diagnostics = {
        "policy_name": p,
        "policy_params": {k: _safe_json_number(v) for k, v in params.items()},
        "activation": act_diag,
        "p_bs": pbs_diag,
        "p_mt": pmt_diag,
        "threshold_stats": {
            "thr_bs": _basic_stats(thr_bs_b),
            "thr_mt": _basic_stats(thr_mt_b),
        },
        "activation_fraction": float(np.mean(np.asarray(activate_bs, dtype=bool))),
        "activate_macro_fraction": float(np.mean(np.asarray(activate_macro, dtype=bool))) if isinstance(activate_macro, np.ndarray) else float(bool(activate_macro)),
        "activate_pico_fraction": float(np.mean(np.asarray(activate_pico_mask, dtype=bool))),
    }

    return PolicyAction(
        p_bs=np.asarray(p_bs, dtype=float),
        p_mt=np.asarray(p_mt, dtype=float),
        activate_macro=activate_macro,
        activate_pico_mask=activate_pico_mask,
        battery_charge_action=battery_charge_action,
        diagnostics=diagnostics,
        policy_name=p,
        policy_params={k: float(v) for k, v in params.items() if _is_number(v)},
    )


def _power_subpolicy_for(policy: str) -> str:
    """
    Map activation-aware policies to a concrete power subpolicy.
    """
    p = _normalize_policy_name(policy)
    if p in {"hysteresis_threshold", "cost_aware_threshold", "demand_aware_threshold"}:
        return "threshold_uniform"
    if p in {"risk_aware_threshold"}:
        return "threshold_soft"
    if p in {"two_stage_threshold"}:
        return "threshold_soft"
    return p


def _mt_power_subpolicy_for(policy: str) -> str:
    """
    MT power can be slightly more conservative than BS in some families.
    """
    p = _normalize_policy_name(policy)
    if p in {"risk_aware_threshold"}:
        return "threshold_min"
    if p in {"cost_aware_threshold"}:
        return "threshold_soft"
    return _power_subpolicy_for(p)


def _split_macro_pico_activation(
    activate_bs: np.ndarray,
    macro_index: Optional[int] = 0,
    pico_mask_shape: Optional[Tuple[int, ...]] = None,
) -> Tuple[Any, Any]:
    """
    Heuristic split helper.

    If activate_bs is scalar-like, macro gets scalar and pico gets empty/False-like.
    If 1D+, macro_index is treated as the macro entry along axis 0.
    """
    a = np.asarray(activate_bs, dtype=bool)

    if a.ndim == 0 or a.size == 1:
        macro = bool(a.reshape(-1)[0])
        if pico_mask_shape is None:
            pico = np.zeros((0,), dtype=bool)
        else:
            pico = np.zeros(pico_mask_shape, dtype=bool)
        return macro, pico

    idx = 0 if macro_index is None else int(np.clip(macro_index, 0, a.shape[0] - 1))
    macro = a[idx]

    if a.shape[0] <= 1:
        pico = np.zeros(a.shape[1:] if a.ndim > 1 else (0,), dtype=bool)
        return macro, pico

    pico = np.delete(a, idx, axis=0)
    return macro, pico


def _battery_charge_placeholder(policy: str, params: Dict[str, float], shape: Tuple[int, ...], soc_bs: Optional[np.ndarray], tariff: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Placeholder battery action:
      >0 charge preference, <0 discharge preference, 0 neutral.
    This does not enforce physics. Engine should interpret if storage model exists.
    """
    p = _normalize_policy_name(policy)
    if p not in {"cost_aware_threshold", "risk_aware_threshold", "two_stage_threshold"}:
        return None

    soc = _coerce_optional_array(soc_bs, shape, fill=1.0)
    tar = _coerce_optional_array(tariff, shape, fill=0.0)
    tar_n = _normalize_feature(tar)
    soc_n = np.clip(soc, 0.0, 1.0)

    if p == "cost_aware_threshold":
        # charge preference when tariff is low and SOC not full
        act = (1.0 - tar_n) * (1.0 - soc_n) - tar_n * np.maximum(0.0, soc_n - 0.5)
    elif p == "risk_aware_threshold":
        reserve_target = float(params.get("reserve_target_soc", 0.2))
        act = np.maximum(0.0, reserve_target - soc_n) - 0.25 * np.maximum(0.0, soc_n - reserve_target)
    else:
        # two-stage generic
        act = (1.0 - tar_n) * (1.0 - soc_n) - 0.5 * tar_n * soc_n

    return np.asarray(np.clip(act, -1.0, 1.0), dtype=float)


# =============================================================================
# Policy introspection / summaries
# =============================================================================

def describe_policy(policy: str, params: Optional[Dict[str, float]] = None) -> str:
    """
    Human-readable summary of a policy and parameters, for reporting.
    """
    p = _normalize_policy_name(str(policy or "").strip())
    params = params or {}

    if p == "uniform":
        return "Uniform random power in [P_min, P_max], with default activation inferred from traffic."

    if p == "threshold_min":
        return "Hard threshold power policy: power = max(threshold, P_min) clipped to P_max."

    if p == "threshold_uniform":
        return (
            "Threshold-uniform power policy with margin and randomized headroom above threshold.\n"
            f"Parameters: thr_margin_mult={params.get('thr_margin_mult', 1.0)}, "
            f"thr_margin_add={params.get('thr_margin_add', 0.0)}, "
            f"u_floor={params.get('u_floor', 0.0)}."
        )

    if p == "threshold_soft":
        return (
            "Soft threshold power policy blending threshold and uniform random power, then enforcing threshold.\n"
            f"Parameters: mix={params.get('mix', 0.8)}, "
            f"thr_margin_mult={params.get('thr_margin_mult', 1.0)}, "
            f"thr_margin_add={params.get('thr_margin_add', 0.0)}."
        )

    if p == "channel_inversion_like":
        return (
            "Channel inversion-like power policy with threshold floor and clipping. Supports auto-scaled inversion gain.\n"
            f"Parameters: inv_exp={params.get('inv_exp', 1.0)}, eps={params.get('eps', 1e-12)}, "
            f"auto_scale={params.get('auto_scale', 0.0)}, inv_k_mult={params.get('inv_k_mult', 1.0)}, "
            f"inv_k={params.get('inv_k', None)}, thr_margin_mult={params.get('thr_margin_mult', 1.0)}, "
            f"thr_margin_add={params.get('thr_margin_add', 0.0)}."
        )

    if p == "hysteresis_threshold":
        return (
            "Activation-aware hysteresis threshold policy: separate wake/sleep thresholds with min up/down time, "
            "then threshold-based power selection."
        )

    if p == "cost_aware_threshold":
        return (
            "Activation-aware cost-threshold policy: activation score depends on tariff and SOC, then threshold-based power selection."
        )

    if p == "risk_aware_threshold":
        return (
            "Activation-aware risk-threshold policy: preserves energy reserve (SOC) and backs off power at low reserves."
        )

    if p == "demand_aware_threshold":
        return (
            "Activation-aware demand-threshold policy: activation depends on user counts / demand, then threshold-based power selection."
        )

    if p == "two_stage_threshold":
        return (
            "Two-stage policy: stage 1 chooses activation via score; stage 2 chooses power via threshold-soft family."
        )

    return f"Unknown policy '{p}'. The engine should fall back to safe threshold-based behavior."


def policy_introspection_summary(
    policy_name: str,
    params: Optional[Dict[str, float]],
    action: Optional[PolicyAction] = None,
) -> Dict[str, Any]:
    """
    Compact report-ready dictionary.
    """
    out: Dict[str, Any] = {
        "policy_name": _normalize_policy_name(policy_name),
        "sampled_params": {k: _safe_json_number(v) for k, v in (params or {}).items()},
        "description": describe_policy(policy_name, params or {}),
    }
    if action is not None:
        out["action_shapes"] = {
            "p_bs": tuple(int(s) for s in np.asarray(action.p_bs).shape),
            "p_mt": tuple(int(s) for s in np.asarray(action.p_mt).shape),
        }
        out["activation_fraction"] = action.diagnostics.get("activation_fraction")
        out["threshold_statistics"] = action.diagnostics.get("threshold_stats")
        out["p_bs_clip"] = {
            "power_clip_frac_min": _nested_get(action.diagnostics, ["p_bs", "power_clip_frac_min"]),
            "power_clip_frac_max": _nested_get(action.diagnostics, ["p_bs", "power_clip_frac_max"]),
            "post_activation_zero_fraction": _nested_get(action.diagnostics, ["p_bs", "post_activation_zero_fraction"]),
        }
        out["p_mt_clip"] = {
            "power_clip_frac_min": _nested_get(action.diagnostics, ["p_mt", "power_clip_frac_min"]),
            "power_clip_frac_max": _nested_get(action.diagnostics, ["p_mt", "power_clip_frac_max"]),
        }
        out["inversion_auto_scale_diagnostics"] = _nested_get(action.diagnostics, ["p_bs", "inversion_auto_scale"])
    return out


def _nested_get(d: Dict[str, Any], path: List[str]) -> Any:
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def _is_number(x: Any) -> bool:
    try:
        v = float(x)
        return np.isfinite(v)
    except Exception:
        return False


def _safe_json_number(x: Any) -> Any:
    try:
        v = float(x)
        if np.isfinite(v):
            return float(v)
        return None
    except Exception:
        return x


# =============================================================================
# Optional optimizer helper utilities (thesis experimentation support)
# =============================================================================

def propose_stage1_samples(
    rng: np.random.Generator,
    policy: str,
    n_samples: int = 32,
    method: str = "lhs",
    space: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> List[Dict[str, float]]:
    """
    Convenience wrapper for optimizer stage-1 exploratory sampling.
    method: 'lhs' or 'random'
    """
    m = str(method or "lhs").strip().lower()
    if m == "lhs":
        return sample_policy_params_lhs(rng, policy, n_samples=n_samples, space=space)
    return [sample_policy_params(rng, policy, space=space) for _ in range(int(max(1, n_samples)))]


def propose_adaptive_samples(
    rng: np.random.Generator,
    policy: str,
    anchors: List[Dict[str, float]],
    n_per_anchor: int = 8,
    radius_frac: float = 0.15,
    space: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> List[Dict[str, float]]:
    """
    Local refinement around feasible/good anchors.
    """
    out: List[Dict[str, float]] = []
    if not anchors:
        return out
    for anchor in anchors:
        for _ in range(int(max(1, n_per_anchor))):
            out.append(
                sample_policy_params(
                    rng=rng,
                    policy=policy,
                    space=space,
                    feasible_center=anchor,
                    feasible_radius_frac=radius_frac,
                )
            )
    return out
