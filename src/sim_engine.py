from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Dict, Any, Tuple, NamedTuple, List

import numpy as np

from models import SimConfig, SimOutputs

# Policy API (current)
from policy import choose_powers, sample_policy_params, default_param_space

# Optional newer policy API (activation-aware)
try:
    from policy import choose_action as _choose_action  # type: ignore
except Exception:
    _choose_action = None

# Thesis equations module (do not edit)
import thesis_equations as te


# =======================================
# Helpers
# =======================================

def _safe_progress(cb: Optional[Callable[[int, str], None]], pct: int, msg: str) -> None:
    if cb is None:
        return
    try:
        cb(int(pct), str(msg))
    except Exception:
        pass


def _safe_cancel(cb: Optional[Callable[[], bool]]) -> bool:
    if cb is None:
        return False
    try:
        return bool(cb())
    except Exception:
        return False


def _finite_or(v: float, fallback: float) -> float:
    v = float(v)
    return v if np.isfinite(v) else float(fallback)


def _clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _cfg_get(cfg: Any, *names: str, default: Any) -> Any:
    """
    Read the first existing config attribute from aliases.
    """
    for n in names:
        if hasattr(cfg, n):
            return getattr(cfg, n)
    return default


def _split_params(policy_params: Optional[Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Support namespaced params:
      - bs.* for BS policy
      - mt.* for MT policy

    Back-compat:
      If no prefixes exist, treat all params as shared and pass them to both.
    """
    pp = dict(policy_params or {})
    has_prefix = any(k.startswith("bs.") or k.startswith("mt.") for k in pp.keys())

    if not has_prefix:
        return dict(pp), dict(pp), dict(pp)

    bs: Dict[str, float] = {}
    mt: Dict[str, float] = {}
    shared: Dict[str, float] = {}

    for k, v in pp.items():
        if k.startswith("bs."):
            bs[k[3:]] = float(v)
        elif k.startswith("mt."):
            mt[k[3:]] = float(v)
        else:
            shared[k] = float(v)

    bs2 = dict(shared)
    bs2.update(bs)
    mt2 = dict(shared)
    mt2.update(mt)
    return bs2, mt2, shared


def _required_power_for_rate(B: np.ndarray, m: np.ndarray, G: np.ndarray, N0: float, R_min: float) -> np.ndarray:
    """
    Invert Shannon-style formula used by thesis Eq. (4)/(5):
      R = (B/m) * log2(1 + P*G / (N0*(B/m)))

    Solve for P:
      P = ( (2^(R/(B/m)) - 1) * N0*(B/m) ) / G
        = ( (2^(R*m/B) - 1) * N0*(B/m) ) / G

    Returns Pthr (same shape as broadcast of inputs).
    """
    B = np.asarray(B, dtype=float)
    m = np.asarray(m, dtype=float)
    G = np.asarray(G, dtype=float)

    m_safe = np.maximum(m, 1.0)
    bw_user = B / m_safe

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        exponent = (R_min * m_safe) / np.maximum(B, 1e-300)
        exp_clip = np.clip(exponent, -50.0, 50.0)
        snr_req = (np.power(2.0, exp_clip) - 1.0)
        denom = np.maximum(G, 0.0)
        Pthr = (snr_req * N0 * bw_user) / np.maximum(denom, 1e-300)

    Pthr = np.where(np.isfinite(Pthr), Pthr, np.inf)
    return Pthr


def _lognormal_from_mean(rng: np.random.Generator, mean: float, sigma: float, size: Tuple[int, ...]) -> np.ndarray:
    """
    Create lognormal samples with a target arithmetic mean.
    """
    mean = float(mean)
    sigma = float(sigma)
    if mean <= 0 or not np.isfinite(mean):
        return np.zeros(size, dtype=float)

    mu = np.log(mean) - 0.5 * (sigma ** 2)
    return rng.lognormal(mean=mu, sigma=sigma, size=size).astype(float)


def _any_violation_t(rate_m_t: np.ndarray, demand_m_t: np.ndarray, rmin: float) -> np.ndarray:
    """
    Per-time indicator: any user with demand has rate < rmin.
    rate_m_t: (M,T)
    demand_m_t: (M,T) bool
    """
    rate_m_t = np.asarray(rate_m_t, dtype=float)
    demand_m_t = np.asarray(demand_m_t, dtype=bool)
    if rate_m_t.ndim != 2 or demand_m_t.ndim != 2:
        return np.zeros(1, dtype=float)
    violated = demand_m_t & np.isfinite(rate_m_t) & (rate_m_t < float(rmin))
    any_v = np.any(violated, axis=0)
    return any_v.astype(float)


def _maybe_time_first(arr: np.ndarray, time_first: bool) -> np.ndarray:
    """
    Convert (S,T)->(T,S) or (M,T)->(T,M) if time_first=True.
    Otherwise return as-is.
    """
    arr = np.asarray(arr)
    if not time_first:
        return arr
    if arr.ndim != 2:
        return arr
    return arr.T


def _warn_append(warnings: List[Dict[str, Any]], code: str, message: str, **extra: Any) -> None:
    item = {"code": str(code), "message": str(message)}
    if extra:
        item.update(extra)
    warnings.append(item)


def _to_jsonable_warning_counts(warnings: List[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for w in warnings:
        c = str(w.get("code", "unknown"))
        out[c] = out.get(c, 0) + 1
    return out


def _extract_bs_activation_intent_from_action(action: Any, S: int) -> Optional[np.ndarray]:
    """
    Try to reconstruct a full BS activation mask from a policy action object.

    Supports:
      - activate_mask / activate_bs_mask / activate
      - activate_macro + activate_pico_mask (from newer policy.py)
    """
    if action is None:
        return None

    # direct mask candidates
    for name in ("activate_mask", "activate_bs_mask", "activate"):
        if hasattr(action, name):
            try:
                v = getattr(action, name)
                if v is None:
                    continue
                arr = np.asarray(v).astype(bool).reshape(-1)
                if arr.size == S:
                    return arr.copy()
            except Exception:
                pass

    # split macro + pico candidates
    has_macro = hasattr(action, "activate_macro")
    has_pico = hasattr(action, "activate_pico_mask")
    if has_macro and has_pico:
        try:
            macro = getattr(action, "activate_macro")
            pico = getattr(action, "activate_pico_mask")

            out = np.ones((S,), dtype=bool)

            macro_arr = np.asarray(macro).astype(bool).reshape(-1)
            if macro_arr.size >= 1:
                out[0] = bool(macro_arr[0])

            pico_arr = np.asarray(pico).astype(bool).reshape(-1)
            if S > 1:
                if pico_arr.size == (S - 1):
                    out[1:] = pico_arr
                elif pico_arr.size == S:
                    out[:] = pico_arr
            return out
        except Exception:
            return None

    return None


# Outage reason bitmask
OUTAGE_REASON_NONE = 0
OUTAGE_REASON_UL_ENERGY = 1 << 0
OUTAGE_REASON_DL_RATE = 1 << 1
OUTAGE_REASON_UL_RATE = 1 << 2
OUTAGE_REASON_BS_INACTIVE = 1 << 3
OUTAGE_REASON_BS_STARTUP = 1 << 4
OUTAGE_REASON_NUMERIC = 1 << 5


@dataclass
class BSStateMachineParams:
    wake_queue_threshold: float
    sleep_queue_threshold: float
    wake_user_threshold: float
    sleep_user_threshold: float
    min_up_steps: int
    min_down_steps: int
    startup_delay_steps: int
    startup_cost: float


class TrialResult(NamedTuple):
    score: float
    feasible_soft: bool
    penalties: Dict[str, float]
    outputs: SimOutputs


# =======================================
# Main simulation engine
# =======================================

def run_simulation(
    cfg: SimConfig,
    policy_params: Optional[Dict[str, float]] = None,
    *,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> SimOutputs:
    """
    Simulator aligned to your current codebase, with stronger diagnostics and explicit BS activation/outage modeling.

    Canonical outputs (preferred plotting/report keys) are preserved and extended.
    Legacy keys are also preserved for back-compat.
    """
    _safe_progress(progress_cb, 0, "Initializing simulation...")

    warnings_list: List[Dict[str, Any]] = []
    rng = np.random.default_rng(int(cfg.seed))
    time_first = bool(getattr(cfg, "output_time_first", False))

    # ---------------------------------------
    # Derived dimensions
    # ---------------------------------------
    S = int(1 + int(cfg.S_pico))  # macro (0) + pico (1..)
    J = int(cfg.J)
    I = int(cfg.I)
    T = int(J * I)
    kappa = float(cfg.kappa)
    N0 = float(cfg.N0)

    # ---------------------------------------
    # Choose a consistent MT population size
    # ---------------------------------------
    mean_total_dl = float(cfg.users_mean_macro_dl) + float(cfg.S_pico) * float(cfg.users_mean_pico_dl)
    mean_total_ul = float(cfg.users_mean_macro_ul) + float(cfg.S_pico) * float(cfg.users_mean_pico_ul)

    M = int(max(50.0, 3.0 * max(mean_total_dl, mean_total_ul), 10.0 * (1 + cfg.S_pico)))
    M = int(min(max(M, 50), 5000))  # guardrail

    # ---------------------------------------
    # Policy parameters (namespaced)
    # ---------------------------------------
    bs_params, mt_params, _ = _split_params(policy_params)

    # ---------------------------------------
    # Optional behavior flags / defaults
    # ---------------------------------------
    strict_mode = bool(_cfg_get(cfg, "strict_engine_mode", default=False))
    enable_bs_activation_logic = bool(_cfg_get(cfg, "enable_bs_activation_logic", "bs_sleep_enable", "allow_bs_sleep", default=True))
    enable_queue_dynamics = bool(_cfg_get(cfg, "enable_queue_dynamics", default=True))
    queue_max_dl = float(_cfg_get(cfg, "queue_max_dl", default=1e12))
    queue_max_ul = float(_cfg_get(cfg, "queue_max_ul", default=1e12))
    queue_drop_enable = bool(_cfg_get(cfg, "queue_drop_enable", default=True))
    queue_service_efficiency = float(np.clip(float(_cfg_get(cfg, "queue_service_efficiency", default=1.0)), 0.0, 1.0))

    outage_mode = str(_cfg_get(cfg, "outage_mode", default="any")).strip().lower()  # any | ul_energy | rate | composite
    outage_estimator = str(_cfg_get(cfg, "outage_estimator", "outage_estimator_mode", default="ewma")).strip().lower()
    outage_estimator = {
        "empirical_running_mean": "empirical",
        "running_mean": "empirical",
        "windowed_mean": "window",
        "windowed": "window",
        "exponential": "ewma",
        "exp": "ewma",
    }.get(outage_estimator, outage_estimator)
    outage_ewma_alpha = float(np.clip(float(_cfg_get(cfg, "outage_ewma_alpha", default=0.02)), 1e-6, 1.0))
    outage_window = int(max(1, int(_cfg_get(cfg, "outage_window", "outage_window_size", default=50))))

    # BS activation state machine defaults (with alias support)
    act_params = BSStateMachineParams(
        wake_queue_threshold=float(_cfg_get(cfg, "bs_wake_queue_threshold", default=1.0)),
        sleep_queue_threshold=float(_cfg_get(cfg, "bs_sleep_queue_threshold", default=0.1)),
        wake_user_threshold=float(_cfg_get(cfg, "bs_wake_user_threshold", "bs_wake_load_threshold_users", default=1.0)),
        sleep_user_threshold=float(_cfg_get(cfg, "bs_sleep_user_threshold", "bs_sleep_load_threshold_users", default=0.0)),
        min_up_steps=int(max(0, int(_cfg_get(cfg, "bs_min_up_steps", "bs_min_up_time_steps", default=1)))),
        min_down_steps=int(max(0, int(_cfg_get(cfg, "bs_min_down_steps", "bs_min_down_time_steps", default=1)))),
        startup_delay_steps=int(max(0, int(_cfg_get(cfg, "bs_startup_delay_steps", default=0)))),
        startup_cost=float(max(0.0, float(_cfg_get(cfg, "bs_startup_cost", default=0.0)))),
    )

    if act_params.sleep_queue_threshold > act_params.wake_queue_threshold:
        _warn_append(
            warnings_list,
            "activation_threshold_inversion",
            "bs_sleep_queue_threshold > bs_wake_queue_threshold; hysteresis may be inverted.",
            sleep_queue_threshold=act_params.sleep_queue_threshold,
            wake_queue_threshold=act_params.wake_queue_threshold,
        )

    # ---------------------------------------
    # Allocate arrays
    # ---------------------------------------
    t_idx = np.arange(T, dtype=int)

    # BS-level: shape (S,T)
    g_dl = np.zeros((S, T), dtype=float)
    g_ul = np.zeros((S, T), dtype=float)

    m_dl = np.zeros((S, T), dtype=float)
    m_ul = np.zeros((S, T), dtype=float)

    p_bs = np.zeros((S, T), dtype=float)

    bs_batt = np.zeros((S, T), dtype=float)
    eg_to_load = np.zeros((S, T), dtype=float)
    eg_to_batt = np.zeros((S, T), dtype=float)
    ep_to_load = np.zeros((S, T), dtype=float)
    ep_to_batt = np.zeros((S, T), dtype=float)
    eb_to_load = np.zeros((S, T), dtype=float)
    cost = np.zeros((S, T), dtype=float)
    active = np.zeros((S, T), dtype=float)  # explicit state machine output (0/1)
    capable = np.zeros((S, T), dtype=float)  # active and startup-ready and numerically usable

    solar_W = np.zeros((S, T), dtype=float)
    grid_price = np.zeros((S, T), dtype=float)

    # BS activation/queue diagnostics
    bs_startup_remaining = np.zeros((S,), dtype=int)
    bs_up_time = np.zeros((S,), dtype=int)
    bs_down_time = np.zeros((S,), dtype=int)

    wake_to_sleep_events_t = np.zeros((T,), dtype=float)
    sleep_to_wake_events_t = np.zeros((T,), dtype=float)
    num_active_macro_t = np.zeros((T,), dtype=float)
    num_active_pico_t = np.zeros((T,), dtype=float)
    num_capable_macro_t = np.zeros((T,), dtype=float)
    num_capable_pico_t = np.zeros((T,), dtype=float)

    # Aggregate queues per BS per direction (units: bits)
    queue_dl = np.zeros((S, T), dtype=float)
    queue_ul = np.zeros((S, T), dtype=float)
    dropped_dl_bits_t = np.zeros((T,), dtype=float)
    dropped_ul_bits_t = np.zeros((T,), dtype=float)
    served_dl_bits_t = np.zeros((T,), dtype=float)
    served_ul_bits_t = np.zeros((T,), dtype=float)

    # Blocked service diagnostics
    dl_service_blocked_activation_t = np.zeros((T,), dtype=float)
    ul_service_blocked_activation_t = np.zeros((T,), dtype=float)
    dl_service_blocked_energy_t = np.zeros((T,), dtype=float)
    ul_service_blocked_energy_t = np.zeros((T,), dtype=float)

    # MT-level: shape (M,T)
    assoc_bs = np.zeros((M,), dtype=int)
    demand_dl = np.zeros((M, T), dtype=bool)
    demand_ul = np.zeros((M, T), dtype=bool)

    p_mt = np.zeros((M, T), dtype=float)
    r_dl = np.zeros((M, T), dtype=float)
    r_ul = np.zeros((M, T), dtype=float)

    dl_violation = np.zeros((M, T), dtype=float)
    ul_violation = np.zeros((M, T), dtype=float)

    mt_energy = np.zeros((M, T), dtype=float)
    mt_energy_deficit = np.zeros((M, T), dtype=float)

    e_sat_energy_ul = np.zeros((M, T), dtype=float)
    outage_ul_energy = np.zeros((M, T), dtype=float)  # kept as legacy-compatible binary proxy

    infeasible_thr = np.zeros((S, T), dtype=bool)

    # New outage/event diagnostics
    outage_event_t = np.zeros((T,), dtype=float)
    outage_event_reason_t = np.zeros((T,), dtype=np.int64)
    outage_event_empirical_t = np.zeros((T,), dtype=float)
    outage_event_ewma_t = np.zeros((T,), dtype=float)
    outage_event_window_t = np.zeros((T,), dtype=float)
    outage_event_wilson_upper_t = np.zeros((T,), dtype=float)

    # Constraint/binding diagnostics
    threshold_clipped_bs_frac_t = np.zeros((T,), dtype=float)
    threshold_clipped_mt_frac_t = np.zeros((T,), dtype=float)
    power_at_min_frac_t = np.zeros((T,), dtype=float)
    power_at_max_frac_t = np.zeros((T,), dtype=float)
    battery_empty_frac_t = np.zeros((T,), dtype=float)
    battery_full_frac_t = np.zeros((T,), dtype=float)

    # Clipping counters
    mt_energy_clipped_high_count = 0
    mt_energy_clipped_low_count = 0
    bs_battery_clipped_high_count = 0
    bs_battery_clipped_low_count = 0

    # Additional counters
    numeric_invalid_count = 0
    threshold_invalid_count = 0

    # Policy diagnostics snapshots
    policy_bs_activation_diag: List[Dict[str, Any]] = []
    policy_bs_power_diag: List[Dict[str, Any]] = []

    # ---------------------------------------
    # Initialize association and energies
    # ---------------------------------------
    weights = np.zeros(S, dtype=float)
    weights[0] = max(float(cfg.users_mean_macro_dl) + float(cfg.users_mean_macro_ul), 1e-9)
    for s in range(1, S):
        weights[s] = max(float(cfg.users_mean_pico_dl) + float(cfg.users_mean_pico_ul), 1e-9)
    weights = weights / np.sum(weights)

    assoc_bs[:] = rng.choice(np.arange(S), size=M, replace=True, p=weights)

    # BS battery init
    bs_batt[:, 0] = float(cfg.bs_batt_init)

    # Initial BS activation state
    init_active = bool(_cfg_get(cfg, "bs_init_active", default=True))
    active[:, 0] = 1.0 if init_active else 0.0
    capable[:, 0] = active[:, 0]
    bs_up_time[:] = 1 if init_active else 0
    bs_down_time[:] = 0 if init_active else 1
    bs_startup_remaining[:] = 0

    # MT energy init distribution
    mt0 = rng.normal(float(cfg.mt_E_init_mean), float(cfg.mt_E_init_std), size=M)
    mt_energy[:, 0] = np.clip(mt0, 0.0, float(cfg.mt_E_max))

    # MT harvesting per step
    mt_h = np.zeros((M, T), dtype=float)
    if float(cfg.mt_harvest_mean) > 0.0 or float(cfg.mt_harvest_std) > 0.0:
        mt_h[:, :] = np.maximum(
            0.0,
            rng.normal(float(cfg.mt_harvest_mean), float(cfg.mt_harvest_std), size=(M, T)),
        )

    _safe_progress(progress_cb, 10, "Generating channels and demand...")

    # ---------------------------------------
    # Channels (per BS)
    # ---------------------------------------
    sigma_ch = 0.7

    g_dl[0, :] = _lognormal_from_mean(rng, float(cfg.ch_gain_mean_macro), sigma_ch, (T,))
    g_ul[0, :] = _lognormal_from_mean(rng, float(cfg.ch_gain_mean_macro), sigma_ch, (T,))
    for s in range(1, S):
        g_dl[s, :] = _lognormal_from_mean(rng, float(cfg.ch_gain_mean_pico), sigma_ch, (T,))
        g_ul[s, :] = _lognormal_from_mean(rng, float(cfg.ch_gain_mean_pico), sigma_ch, (T,))

    # ---------------------------------------
    # Demand generation (still synthetic, but now coupled later via queues/capability)
    # ---------------------------------------
    for t in range(T):
        if (t % 2000 == 0) and _safe_cancel(cancel_cb):
            raise RuntimeError("Simulation cancelled")

        m_dl[0, t] = float(rng.poisson(max(float(cfg.users_mean_macro_dl), 0.0)))
        m_ul[0, t] = float(rng.poisson(max(float(cfg.users_mean_macro_ul), 0.0)))
        for s in range(1, S):
            m_dl[s, t] = float(rng.poisson(max(float(cfg.users_mean_pico_dl), 0.0)))
            m_ul[s, t] = float(rng.poisson(max(float(cfg.users_mean_pico_ul), 0.0)))

        for s in range(S):
            mt_idx = np.where(assoc_bs == s)[0]
            if mt_idx.size == 0:
                continue

            k_dl = int(min(mt_idx.size, int(m_dl[s, t])))
            if k_dl > 0:
                chosen = rng.choice(mt_idx, size=k_dl, replace=False)
                demand_dl[chosen, t] = True

            k_ul = int(min(mt_idx.size, int(m_ul[s, t])))
            if k_ul > 0:
                chosen = rng.choice(mt_idx, size=k_ul, replace=False)
                demand_ul[chosen, t] = True

        for s in range(S):
            mt_idx = np.where(assoc_bs == s)[0]
            if mt_idx.size == 0:
                m_dl[s, t] = 0.0
                m_ul[s, t] = 0.0
            else:
                m_dl[s, t] = float(np.sum(demand_dl[mt_idx, t]))
                m_ul[s, t] = float(np.sum(demand_ul[mt_idx, t]))

    m_dl_safe = np.maximum(m_dl, 1.0)
    m_ul_safe = np.maximum(m_ul, 1.0)

    _safe_progress(progress_cb, 20, "Simulating BS power, energy flows, rates, activation, and outage...")

    # ---------------------------------------
    # BS energy config
    # ---------------------------------------
    bs_batt_max = float(cfg.bs_batt_max)
    mu = float(cfg.mu_charge)
    phi = float(cfg.phi_discharge)

    charge_lim_E = float(cfg.bs_batt_charge_limit_W) * kappa if np.isfinite(float(cfg.bs_batt_charge_limit_W)) else float("inf")
    discharge_lim_E = float(cfg.bs_batt_discharge_limit_W) * kappa if np.isfinite(float(cfg.bs_batt_discharge_limit_W)) else float("inf")

    # ---------------------------------------
    # Cost config
    # ---------------------------------------
    base_grid_cost = float(cfg.grid_cost)
    solar_cost = float(cfg.solar_cost)
    batt_cost = float(cfg.batt_cost)

    tariff_24 = None
    if cfg.grid_tariff_24 is not None:
        try:
            x = np.asarray(cfg.grid_tariff_24, dtype=float).reshape(-1)
            if x.size == 24 and np.all(np.isfinite(x)):
                tariff_24 = x
        except Exception:
            tariff_24 = None

    # ---------------------------------------
    # Bandwidth config (macro/pico)
    # ---------------------------------------
    B_DL_macro = float(cfg.B_DL_macro)
    B_UL_macro = float(cfg.B_UL_macro)
    B_DL_pico = float(cfg.B_DL_pico)
    B_UL_pico = float(cfg.B_UL_pico)

    # ---------------------------------------
    # Power bounds
    # ---------------------------------------
    Pbs_min = float(cfg.Pbs_min)
    Pbs_max = float(cfg.Pbs_max)
    Pmt_min = float(cfg.Pmt_min)
    Pmt_max = float(cfg.Pmt_max)

    # ---------------------------------------
    # QoS thresholds
    # ---------------------------------------
    RDL_min = float(cfg.RDL_min)
    RUL_min = float(cfg.RUL_min)
    zeta = float(cfg.zeta)

    # ---------------------------------------
    # Hyper-exponential params (kept for forward use)
    # ---------------------------------------
    _ = te.HyperExponentialParams(
        x=float(cfg.x), y=float(cfg.y), a=float(cfg.a), b=float(cfg.b), L_bar=float(cfg.L_bar)
    )

    # ---------------------------------------
    # Static BS support parameters
    # ---------------------------------------
    P_support = np.where(np.arange(S) == 0, float(cfg.P_support_macro), float(cfg.P_support_pico))
    Delta = np.where(np.arange(S) == 0, float(cfg.Delta_macro), float(cfg.Delta_pico))
    P_idle = np.where(np.arange(S) == 0, float(cfg.P_idle_macro), float(cfg.P_idle_pico))

    # ---------------------------------------
    # Simulation loop
    # ---------------------------------------
    P_bs_total = np.zeros((S, T), dtype=float)

    # For outage estimators
    outage_cum = 0.0
    outage_ewma = 0.0
    outage_hist = np.zeros((T,), dtype=float)

    # Rough demand bits per active user per step for queues
    # Default uses min-rate * step duration. Can be scaled via cfg queue_demand_multiplier.
    qd_mult = float(_cfg_get(cfg, "queue_demand_multiplier", default=1.0))
    demand_bits_dl_per_user = max(0.0, RDL_min * kappa * qd_mult)
    demand_bits_ul_per_user = max(0.0, RUL_min * kappa * qd_mult)

    for t in range(T):
        if (t % 2000 == 0) and _safe_cancel(cancel_cb):
            raise RuntimeError("Simulation cancelled")

        j = t // I

        solar_W[:, t] = np.maximum(0.0, rng.normal(float(cfg.solar_mean), float(cfg.solar_std), size=S))
        solar_E = solar_W[:, t] * kappa

        price = float(tariff_24[j]) if tariff_24 is not None else float(base_grid_cost)
        grid_price[:, t] = price

        # battery state needed by policy (soc-aware policies)
        batt_prev = bs_batt[:, t - 1] if t > 0 else bs_batt[:, 0]

        # ---------------------------------------
        # Queue arrivals (aggregate, per BS)
        # ---------------------------------------
        arrivals_dl_bits_s = m_dl[:, t] * demand_bits_dl_per_user
        arrivals_ul_bits_s = m_ul[:, t] * demand_bits_ul_per_user

        if t == 0:
            qdl_prev = np.zeros((S,), dtype=float)
            qul_prev = np.zeros((S,), dtype=float)
        else:
            qdl_prev = queue_dl[:, t - 1].copy()
            qul_prev = queue_ul[:, t - 1].copy()

        qdl_pre = qdl_prev + arrivals_dl_bits_s
        qul_pre = qul_prev + arrivals_ul_bits_s

        # ---------------------------------------
        # Determine thresholds needed to hit Rmin for active users
        # ---------------------------------------
        bs_idx = assoc_bs
        B_dl_mt = np.where(bs_idx == 0, B_DL_macro, B_DL_pico)
        B_ul_mt = np.where(bs_idx == 0, B_UL_macro, B_UL_pico)

        eff_m_dl_mt = m_dl_safe[bs_idx, t]
        eff_m_ul_mt = m_ul_safe[bs_idx, t]

        gdl_mt = g_dl[bs_idx, t]
        gul_mt = g_ul[bs_idx, t]

        pthr_dl_mt = _required_power_for_rate(B=B_dl_mt, m=eff_m_dl_mt, G=gdl_mt, N0=N0, R_min=RDL_min)
        pthr_ul_mt = _required_power_for_rate(B=B_ul_mt, m=eff_m_ul_mt, G=gul_mt, N0=N0, R_min=RUL_min)

        # Detect invalid thresholds explicitly
        bad_thr_mask = (~np.isfinite(pthr_dl_mt)) | (~np.isfinite(pthr_ul_mt))
        n_bad_thr = int(np.sum(bad_thr_mask))
        if n_bad_thr > 0:
            threshold_invalid_count += n_bad_thr
            _warn_append(
                warnings_list,
                "invalid_threshold_value",
                "Non-finite required transmit power threshold encountered.",
                t=int(t),
                count=int(n_bad_thr),
            )
            if strict_mode:
                raise RuntimeError(f"Non-finite threshold(s) at t={t}: count={n_bad_thr}")

        thr_bs = np.full((S,), Pbs_min, dtype=float)
        for s in range(S):
            mt_s = np.where(bs_idx == s)[0]
            if mt_s.size == 0:
                continue
            act_dl = demand_dl[mt_s, t]
            if np.any(act_dl):
                v = pthr_dl_mt[mt_s][act_dl]
                if np.any(np.isfinite(v)):
                    thr_bs[s] = float(np.nanmax(v[np.isfinite(v)]))
                else:
                    thr_bs[s] = Pbs_max
            else:
                thr_bs[s] = Pbs_min

        thr_mt = np.where(demand_ul[:, t], pthr_ul_mt, Pmt_min)

        threshold_clipped_bs_frac_t[t] = float(np.mean((thr_bs < Pbs_min) | (thr_bs > Pbs_max)))
        threshold_clipped_mt_frac_t[t] = float(np.mean(demand_ul[:, t] & ((thr_mt < Pmt_min) | (thr_mt > Pmt_max))))

        # ---------------------------------------
        # Physically impossible threshold checks
        # ---------------------------------------
        for s in range(S):
            mt_s = np.where(bs_idx == s)[0]
            if mt_s.size == 0:
                infeasible_thr[s, t] = False
                continue
            bad_dl = np.any(demand_dl[mt_s, t] & (pthr_dl_mt[mt_s] > Pbs_max))
            bad_ul = np.any(demand_ul[mt_s, t] & (pthr_ul_mt[mt_s] > Pmt_max))
            infeasible_thr[s, t] = bool(bad_dl or bad_ul)

        # ---------------------------------------
        # Choose transmit powers (policies) and optional policy activation intent
        # ---------------------------------------
        policy_activate_mask: Optional[np.ndarray] = None
        bs_action_diag_activation: Optional[Dict[str, Any]] = None
        bs_action_diag_power: Optional[Dict[str, Any]] = None

        if _choose_action is not None:
            try:
                prev_active_bool_for_policy = (active[:, t - 1] > 0.5) if t > 0 else (active[:, 0] > 0.5)
                tariff_vec = np.full((S,), float(price), dtype=float)
                user_count_bs = (m_dl[:, t] + m_ul[:, t]).astype(float)
                demand_bs = (qdl_pre + qul_pre).astype(float)
                soc_bs = np.clip(batt_prev / max(bs_batt_max, 1e-12), 0.0, 1.0)

                bs_action = _choose_action(
                    rng=rng,
                    policy=str(cfg.policy_bs),
                    G_bs=g_dl[:, t],
                    thr_bs=thr_bs,
                    P_bs_low=Pbs_min,
                    P_bs_high=Pbs_max,
                    user_count=user_count_bs,
                    demand=demand_bs,
                    soc_bs=soc_bs,
                    tariff=tariff_vec,
                    prev_active=prev_active_bool_for_policy.astype(float),
                    up_timer=bs_up_time.astype(float),
                    down_timer=bs_down_time.astype(float),
                    params=bs_params,
                )

                p_bs_action = getattr(bs_action, "p_bs", None)
                if p_bs_action is not None:
                    p_bs[:, t] = np.asarray(p_bs_action, dtype=float).reshape(-1)[:S]
                else:
                    raise ValueError("choose_action returned no p_bs")

                policy_activate_mask = _extract_bs_activation_intent_from_action(bs_action, S)

                try:
                    diag = getattr(bs_action, "diagnostics", None)
                    if isinstance(diag, dict):
                        bs_action_diag_activation = diag.get("activation")
                        bs_action_diag_power = diag.get("p_bs")
                except Exception:
                    pass

            except Exception as e:
                _warn_append(
                    warnings_list,
                    "policy_choose_action_failed",
                    "choose_action() failed; falling back to choose_powers().",
                    t=int(t),
                    error=str(e),
                )
                p_bs[:, t] = choose_powers(
                    rng=rng,
                    policy=str(cfg.policy_bs),
                    G=g_dl[:, t],
                    P_low=Pbs_min,
                    P_high=Pbs_max,
                    thr=thr_bs,
                    params=bs_params,
                ).astype(float)
        else:
            p_bs[:, t] = choose_powers(
                rng=rng,
                policy=str(cfg.policy_bs),
                G=g_dl[:, t],
                P_low=Pbs_min,
                P_high=Pbs_max,
                thr=thr_bs,
                params=bs_params,
            ).astype(float)

        p_mt[:, t] = choose_powers(
            rng=rng,
            policy=str(cfg.policy_mt),
            G=gul_mt,
            P_low=Pmt_min,
            P_high=Pmt_max,
            thr=thr_mt,
            params=mt_params,
        ).astype(float)

        # ---------------------------------------
        # Explicit BS activation state machine (decision variable)
        # ---------------------------------------
        if t > 0:
            prev_active_bool = active[:, t - 1] > 0.5
        else:
            prev_active_bool = active[:, 0] > 0.5

        curr_active_bool = prev_active_bool.copy()

        if enable_bs_activation_logic:
            # Engine-level hysteresis state machine remains canonical.
            # Policy activation intent, if present, is treated as additional desired on/off signal.
            for s in range(S):
                users_now = m_dl[s, t] + m_ul[s, t]
                q_now = qdl_pre[s] + qul_pre[s]

                wake_cond_engine = (users_now >= act_params.wake_user_threshold) or (q_now >= act_params.wake_queue_threshold)
                sleep_cond_engine = (users_now <= act_params.sleep_user_threshold) and (q_now <= act_params.sleep_queue_threshold)

                if policy_activate_mask is not None and s < policy_activate_mask.size:
                    wake_cond = bool(wake_cond_engine or policy_activate_mask[s])
                    sleep_cond = bool(sleep_cond_engine and (not policy_activate_mask[s]))
                else:
                    wake_cond = bool(wake_cond_engine)
                    sleep_cond = bool(sleep_cond_engine)

                if prev_active_bool[s]:
                    # Can sleep only after min up time
                    if bs_up_time[s] >= act_params.min_up_steps and sleep_cond:
                        curr_active_bool[s] = False
                else:
                    # Can wake only after min down time
                    if bs_down_time[s] >= act_params.min_down_steps and wake_cond:
                        curr_active_bool[s] = True
                        if act_params.startup_delay_steps > 0:
                            bs_startup_remaining[s] = act_params.startup_delay_steps
                # else keep previous state
        else:
            # legacy-ish fallback: active if any traffic
            curr_active_bool = ((m_dl[:, t] > 0.0) | (m_ul[:, t] > 0.0))

        # Event counters
        prev_for_events = prev_active_bool
        woke = (~prev_for_events) & curr_active_bool
        slept = prev_for_events & (~curr_active_bool)
        sleep_to_wake_events_t[t] = float(np.sum(woke))
        wake_to_sleep_events_t[t] = float(np.sum(slept))

        # Update timers
        for s in range(S):
            if curr_active_bool[s]:
                bs_up_time[s] += 1
                bs_down_time[s] = 0
            else:
                bs_down_time[s] += 1
                bs_up_time[s] = 0

        # Startup countdown determines capability
        if t > 0:
            for s in range(S):
                if curr_active_bool[s]:
                    if bs_startup_remaining[s] > 0:
                        bs_startup_remaining[s] -= 1
                else:
                    bs_startup_remaining[s] = 0

        active[:, t] = curr_active_bool.astype(float)
        capable_bool = curr_active_bool & (bs_startup_remaining <= 0)
        capable[:, t] = capable_bool.astype(float)

        num_active_macro_t[t] = float(active[0, t])
        num_active_pico_t[t] = float(np.sum(active[1:, t])) if S > 1 else 0.0
        num_capable_macro_t[t] = float(capable[0, t])
        num_capable_pico_t[t] = float(np.sum(capable[1:, t])) if S > 1 else 0.0

        # Save compact policy diagnostics snapshots occasionally (avoid huge meta)
        if bs_action_diag_activation is not None and (t < 5 or t in {T // 4, T // 2, (3 * T) // 4, T - 1}):
            policy_bs_activation_diag.append({"t": int(t), **{k: v for k, v in bs_action_diag_activation.items() if k in ("activation_rule", "activation_fraction", "wake_fraction", "sleep_fraction", "stage1_mode")}})
        if bs_action_diag_power is not None and (t < 5 or t in {T // 4, T // 2, (3 * T) // 4, T - 1}):
            policy_bs_power_diag.append({"t": int(t), **{k: v for k, v in bs_action_diag_power.items() if k in ("power_clip_frac_min", "power_clip_frac_max", "post_activation_zero_fraction")}})

        # Force BS TX to zero when not capable
        p_bs[:, t] = np.where(capable_bool, p_bs[:, t], 0.0)

        # For MTs attached to non-capable BS, no UL service attempt this step (set TX to zero)
        mt_bs_capable = capable_bool[bs_idx]
        p_mt[:, t] = np.where(mt_bs_capable, p_mt[:, t], 0.0)

        # Power saturation diagnostics
        all_powers_concat = np.concatenate([p_bs[:, t].reshape(-1), p_mt[:, t].reshape(-1)])
        power_at_min_frac_t[t] = float(np.mean(all_powers_concat <= (min(Pbs_min, Pmt_min) + 1e-12)))
        power_at_max_frac_t[t] = float(
            np.mean(
                np.concatenate(
                    [
                        (p_bs[:, t] >= (Pbs_max - 1e-12)).astype(float),
                        (p_mt[:, t] >= (Pmt_max - 1e-12)).astype(float),
                    ]
                )
            )
        )

        # ---------------------------------------
        # Throughputs (gated by capability)
        # ---------------------------------------
        RDL_mt_raw = te.eq4_downlink_rate(
            B_DL_s=B_dl_mt,
            m_DL_s=eff_m_dl_mt,
            P_trans_s=p_bs[bs_idx, t],
            G_DL_s=gdl_mt,
            N0=N0,
        )

        RUL_mt_raw = te.eq5_uplink_rate(
            B_UL_s=B_ul_mt,
            m_UL_s=eff_m_ul_mt,
            P_trans_m=p_mt[:, t],
            G_UL_s=gul_mt,
            N0=N0,
        )

        # Capable gating is already reflected via zero powers, but do a hard gate for clarity
        RDL_mt = np.where(mt_bs_capable, RDL_mt_raw, 0.0)
        RUL_mt = np.where(mt_bs_capable, RUL_mt_raw, 0.0)

        # Store per-user rates only for demanded users
        r_dl[:, t] = np.where(demand_dl[:, t], RDL_mt, 0.0)
        r_ul[:, t] = np.where(demand_ul[:, t], RUL_mt, 0.0)

        # Numeric checks
        bad_num = int(np.sum(~np.isfinite(r_dl[:, t])) + np.sum(~np.isfinite(r_ul[:, t])))
        if bad_num > 0:
            numeric_invalid_count += bad_num
            _warn_append(
                warnings_list,
                "nonfinite_rate",
                "Non-finite throughput encountered.",
                t=int(t),
                count=int(bad_num),
            )
            if strict_mode:
                raise RuntimeError(f"Non-finite rates at t={t}: count={bad_num}")
            r_dl[:, t] = np.where(np.isfinite(r_dl[:, t]), r_dl[:, t], 0.0)
            r_ul[:, t] = np.where(np.isfinite(r_ul[:, t]), r_ul[:, t], 0.0)

        # ---------------------------------------
        # MT energy and UL energy outage component
        # ---------------------------------------
        e_sat_energy_ul[:, t] = np.where(demand_ul[:, t], pthr_ul_mt * kappa, 0.0)

        mt_prev = mt_energy[:, t - 1] if t > 0 else mt_energy[:, 0]
        outage_ul_energy[:, t] = np.where(demand_ul[:, t], (mt_prev < e_sat_energy_ul[:, t]).astype(float), 0.0)

        P_mt_total = te.eq2_mt_power(p_mt[:, t], float(cfg.theta), float(cfg.alpha_m), float(cfg.beta_m), r_ul[:, t])
        E_consume = P_mt_total * kappa

        avg_harv_this_t = float(np.mean(mt_h[:, t])) if M > 0 else 0.0
        avg_cons_this_t = float(np.mean(E_consume)) if M > 0 else 0.0

        mt_pre = mt_prev + mt_h[:, t] - E_consume
        if t > 0:
            mt_energy_deficit[:, t] = (demand_ul[:, t] & (mt_pre < 0.0)).astype(float)

        mt_energy_clipped_low_count += int(np.sum(mt_pre < 0.0))
        mt_energy_clipped_high_count += int(np.sum(mt_pre > float(cfg.mt_E_max)))
        mt_energy[:, t] = np.clip(mt_pre, 0.0, float(cfg.mt_E_max))

        # ---------------------------------------
        # BS total power and load (uses explicit active state)
        # ---------------------------------------
        P_total_bs = te.eq1_bs_power(P_support, Delta, p_bs[:, t], P_idle, curr_active_bool)
        P_bs_total[:, t] = P_total_bs
        load_E = P_total_bs * kappa

        # ---------------------------------------
        # BS energy allocation
        # ---------------------------------------
        ep_to_load[:, t] = np.minimum(solar_E, load_E)
        rem = load_E - ep_to_load[:, t]

        discharge_cap = np.minimum(batt_prev, discharge_lim_E)
        eb_draw = np.minimum(discharge_cap, rem / max(phi, 1e-12))
        eb_to_load[:, t] = eb_draw
        rem = rem - phi * eb_draw

        eg_to_load[:, t] = np.maximum(rem, 0.0)

        solar_left = np.maximum(0.0, solar_E - ep_to_load[:, t])
        ep_to_batt[:, t] = np.minimum(solar_left, charge_lim_E)

        # Optional grid charging policy (per BS)
        eg_to_batt[:, t] = 0.0
        if bool(cfg.grid_charge_enable):
            soc = batt_prev / max(bs_batt_max, 1e-9)
            target = float(np.clip(float(cfg.grid_charge_target_soc_frac), 0.0, 1.0))
            price_thr = float(cfg.grid_charge_price_threshold)
            max_grid_W = float(cfg.grid_charge_max_W)
            max_grid_E = max(0.0, max_grid_W * kappa)

            price_ok = (np.isfinite(price) and price <= price_thr)
            if price_ok and max_grid_E > 0.0:
                need_E = (target * bs_batt_max) - batt_prev
                need_E = np.maximum(need_E, 0.0)
                mask = soc < target
                if np.any(mask):
                    eg_to_batt[mask, t] = np.minimum(need_E[mask] / max(mu, 1e-12), max_grid_E)

        batt_next = batt_prev + mu * (ep_to_batt[:, t] + eg_to_batt[:, t]) - eb_to_load[:, t]

        bs_battery_clipped_low_count += int(np.sum(batt_next < 0.0))
        bs_battery_clipped_high_count += int(np.sum(batt_next > bs_batt_max))
        bs_batt[:, t] = np.clip(batt_next, 0.0, bs_batt_max)

        battery_empty_frac_t[t] = float(np.mean(bs_batt[:, t] <= 1e-12))
        battery_full_frac_t[t] = float(np.mean(bs_batt[:, t] >= (bs_batt_max - 1e-12)))

        # Add startup cost explicitly when waking
        startup_cost_E = act_params.startup_cost * sleep_to_wake_events_t[t]
        cost[:, t] = (
            float(price) * (eg_to_load[:, t] + eg_to_batt[:, t])
            + solar_cost * (ep_to_load[:, t] + ep_to_batt[:, t])
            + batt_cost * eb_to_load[:, t]
        )
        if startup_cost_E > 0.0:
            # assign all startup cost to macro for simplicity
            cost[0, t] += float(startup_cost_E)

        # ---------------------------------------
        # Queue service coupling (activation/capability/energy aware)
        # ---------------------------------------
        if enable_queue_dynamics:
            # Aggregate service bits available from sum of delivered rates
            served_dl_bits_s = np.zeros((S,), dtype=float)
            served_ul_bits_s = np.zeros((S,), dtype=float)
            for s in range(S):
                mt_s = np.where(assoc_bs == s)[0]
                if mt_s.size == 0:
                    continue

                # If not capable, service is blocked by activation/startup
                if not capable_bool[s]:
                    if not curr_active_bool[s]:
                        dl_service_blocked_activation_t[t] += float(qdl_pre[s])
                        ul_service_blocked_activation_t[t] += float(qul_pre[s])
                    else:
                        dl_service_blocked_activation_t[t] += float(qdl_pre[s])
                        ul_service_blocked_activation_t[t] += float(qul_pre[s])
                    served_dl_bits_s[s] = 0.0
                    served_ul_bits_s[s] = 0.0
                    continue

                served_dl_bits_s[s] = float(np.sum(r_dl[mt_s, t])) * kappa * queue_service_efficiency
                served_ul_bits_s[s] = float(np.sum(r_ul[mt_s, t])) * kappa * queue_service_efficiency

            # UL energy blocked accounting (users had UL demand but insufficient pre-step energy)
            if np.any(demand_ul[:, t]):
                ul_energy_blocked_bits = float(np.sum(demand_ul[:, t] * outage_ul_energy[:, t])) * demand_bits_ul_per_user
                ul_service_blocked_energy_t[t] = ul_energy_blocked_bits

            # DL energy blocked is not directly modeled at MT side
            dl_service_blocked_energy_t[t] = 0.0

            qdl_post = np.maximum(0.0, qdl_pre - served_dl_bits_s)
            qul_post = np.maximum(0.0, qul_pre - served_ul_bits_s)

            if queue_drop_enable:
                dl_drop = np.maximum(0.0, qdl_post - queue_max_dl)
                ul_drop = np.maximum(0.0, qul_post - queue_max_ul)
                qdl_post = np.minimum(qdl_post, queue_max_dl)
                qul_post = np.minimum(qul_post, queue_max_ul)
                dropped_dl_bits_t[t] = float(np.sum(dl_drop))
                dropped_ul_bits_t[t] = float(np.sum(ul_drop))

            queue_dl[:, t] = qdl_post
            queue_ul[:, t] = qul_post
            served_dl_bits_t[t] = float(np.sum(np.minimum(qdl_pre, served_dl_bits_s)))
            served_ul_bits_t[t] = float(np.sum(np.minimum(qul_pre, served_ul_bits_s)))
        else:
            queue_dl[:, t] = qdl_pre
            queue_ul[:, t] = qul_pre

        # ---------------------------------------
        # Violations (now reflect capability/zero service)
        # ---------------------------------------
        dl_violation[:, t] = np.where(demand_dl[:, t], (r_dl[:, t] < RDL_min).astype(float), 0.0)
        ul_violation[:, t] = np.where(demand_ul[:, t], (r_ul[:, t] < RUL_min).astype(float), 0.0)

        # ---------------------------------------
        # Outage event (binary) + reason bitmask + estimators
        # ---------------------------------------
        dl_any_v_t = bool(np.any(dl_violation[:, t] > 0.5))
        ul_any_v_t = bool(np.any(ul_violation[:, t] > 0.5))
        ul_energy_any_t = bool(np.any(outage_ul_energy[:, t] > 0.5))
        bs_inactive_with_demand_t = bool(
            np.any(((m_dl[:, t] + m_ul[:, t]) > 0.0) & (~(active[:, t] > 0.5)))
        )
        bs_startup_block_t = bool(
            np.any((active[:, t] > 0.5) & (~(capable[:, t] > 0.5)) & ((m_dl[:, t] + m_ul[:, t]) > 0.0))
        )

        reason = OUTAGE_REASON_NONE
        if ul_energy_any_t:
            reason |= OUTAGE_REASON_UL_ENERGY
        if dl_any_v_t:
            reason |= OUTAGE_REASON_DL_RATE
        if ul_any_v_t:
            reason |= OUTAGE_REASON_UL_RATE
        if bs_inactive_with_demand_t:
            reason |= OUTAGE_REASON_BS_INACTIVE
        if bs_startup_block_t:
            reason |= OUTAGE_REASON_BS_STARTUP
        if bad_num > 0:
            reason |= OUTAGE_REASON_NUMERIC

        if outage_mode == "ul_energy":
            evt = ul_energy_any_t
        elif outage_mode == "rate":
            evt = dl_any_v_t or ul_any_v_t
        elif outage_mode == "composite":
            evt = ul_energy_any_t or dl_any_v_t or ul_any_v_t or bs_inactive_with_demand_t or bs_startup_block_t
        else:  # "any"
            evt = (reason != OUTAGE_REASON_NONE)

        outage_event_t[t] = 1.0 if evt else 0.0
        outage_event_reason_t[t] = int(reason)

        outage_hist[t] = outage_event_t[t]
        outage_cum += outage_event_t[t]
        outage_event_empirical_t[t] = outage_cum / float(t + 1)

        if t == 0:
            outage_ewma = outage_event_t[t]
        else:
            outage_ewma = (1.0 - outage_ewma_alpha) * outage_ewma + outage_ewma_alpha * outage_event_t[t]
        outage_event_ewma_t[t] = outage_ewma

        w0 = max(0, t - outage_window + 1)
        win = outage_hist[w0:t + 1]
        outage_event_window_t[t] = float(np.mean(win)) if win.size > 0 else 0.0

        # Wilson upper bound (95%) for empirical p
        n = t + 1
        phat = outage_event_empirical_t[t]
        z = 1.959963984540054
        denom = 1.0 + z * z / n
        center = phat + z * z / (2.0 * n)
        rad = z * np.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)
        outage_event_wilson_upper_t[t] = float((center + rad) / denom)

        if t in {T // 4, T // 2, (3 * T) // 4}:
            pct = int(20 + 40 * (t / max(1, T - 1)))
            _safe_progress(progress_cb, pct, f"Sim loop: t={t}/{T}")

        # Energy diagnostic warnings (non-fatal)
        if (t % max(1, T // 10) == 0) and (avg_cons_this_t > 0.0):
            ratio = avg_harv_this_t / max(avg_cons_this_t, 1e-12)
            if ratio > 10.0:
                _warn_append(
                    warnings_list,
                    "mt_harvest_dominates_consumption",
                    "Average MT harvest appears much larger than consumption; MT energy constraint may be non-binding.",
                    t=int(t),
                    harvest_to_consume_ratio=float(ratio),
                )

    _safe_progress(progress_cb, 70, "Computing aggregates and diagnostics...")

    # ---------------------------------------
    # Aggregates and infeasibility
    # ---------------------------------------
    cost_per_t = np.sum(cost, axis=0)

    # Use configurable outage estimate for canonical PD_est
    if outage_estimator == "empirical":
        PD_est = outage_event_empirical_t.copy()
    elif outage_estimator == "window":
        PD_est = outage_event_window_t.copy()
    else:  # ewma default
        PD_est = outage_event_ewma_t.copy()

    # Legacy outage proxy retained for comparability
    outage_proxy_legacy_t = np.nanmean(outage_ul_energy.astype(float), axis=0)

    infeasible_thr_t = np.any(infeasible_thr, axis=0).astype(bool)
    infeasible_mt_energy_t = np.any(mt_energy_deficit > 0.0, axis=0).astype(bool)
    infeasible_outage_t = (np.isfinite(PD_est) & (PD_est > zeta)).astype(bool)

    infeasible_num_t = (
        (~np.isfinite(cost_per_t))
        | (~np.isfinite(np.nanmean(r_dl, axis=0)))
        | (~np.isfinite(np.nanmean(r_ul, axis=0)))
        | (~np.isfinite(PD_est))
    )

    infeasible_any_t = (infeasible_thr_t | infeasible_mt_energy_t | infeasible_outage_t | infeasible_num_t).astype(float)

    dl_any_violation_t = _any_violation_t(r_dl, demand_dl, RDL_min)
    ul_any_violation_t = _any_violation_t(r_ul, demand_ul, RUL_min)

    dl_zero_user_fraction = float(np.mean(np.sum(demand_dl, axis=0) == 0))
    ul_zero_user_fraction = float(np.mean(np.sum(demand_ul, axis=0) == 0))

    # Constraint binding rates (major)
    constraint_binding_rates = {
        "dl_rate_violation_any_t_rate": float(np.mean(dl_any_violation_t > 0.5)),
        "ul_rate_violation_any_t_rate": float(np.mean(ul_any_violation_t > 0.5)),
        "infeasible_threshold_t_rate": float(np.mean(infeasible_thr_t)),
        "mt_energy_deficit_t_rate": float(np.mean(infeasible_mt_energy_t)),
        "outage_event_t_rate": float(np.mean(outage_event_t > 0.5)),
        "outage_above_target_t_rate": float(np.mean(infeasible_outage_t)),
        "bs_battery_empty_t_rate": float(np.mean(battery_empty_frac_t > 0.0)),
        "bs_battery_full_t_rate": float(np.mean(battery_full_frac_t > 0.0)),
        "bs_not_all_active_t_rate": float(np.mean(np.sum(active, axis=0) < S)),
        "bs_not_all_capable_t_rate": float(np.mean(np.sum(capable, axis=0) < S)),
    }

    # Summaries requested in your A-F list
    sleep_to_wake_events = float(np.sum(sleep_to_wake_events_t))
    wake_to_sleep_events = float(np.sum(wake_to_sleep_events_t))

    active_fraction_t = np.mean(active > 0.5, axis=0).astype(float)
    pd_est_unique_values = int(np.unique(np.round(PD_est, 12)).size)

    aggregates: Dict[str, Any] = {
        "total_cost": np.array([float(np.nansum(cost))], dtype=float),
        "dl_violation_rate": np.array([float(np.nanmean(dl_violation))], dtype=float),
        "ul_violation_rate": np.array([float(np.nanmean(ul_violation))], dtype=float),
        "outage_proxy_mean": np.array([float(np.nanmean(PD_est))], dtype=float),  # canonical optimizer metric now
        "outage_proxy_mean_legacy_ul_energy": np.array([float(np.nanmean(outage_ul_energy))], dtype=float),
        "infeasible_fraction": np.array([float(np.nanmean(infeasible_any_t))], dtype=float),

        # New aggregate diagnostics
        "sleep_to_wake_events": np.array([sleep_to_wake_events], dtype=float),
        "wake_to_sleep_events": np.array([wake_to_sleep_events], dtype=float),
        "dl_zero_user_fraction": np.array([dl_zero_user_fraction], dtype=float),
        "ul_zero_user_fraction": np.array([ul_zero_user_fraction], dtype=float),
        "avg_served_dl_bits_per_step": np.array([float(np.mean(served_dl_bits_t))], dtype=float),
        "avg_served_ul_bits_per_step": np.array([float(np.mean(served_ul_bits_t))], dtype=float),
        "avg_dropped_dl_bits_per_step": np.array([float(np.mean(dropped_dl_bits_t))], dtype=float),
        "avg_dropped_ul_bits_per_step": np.array([float(np.mean(dropped_ul_bits_t))], dtype=float),

        # Degeneracy diagnostics requested for summary.json
        "active_fraction_mean": np.array([float(np.mean(active_fraction_t))], dtype=float),
        "active_fraction_std": np.array([float(np.std(active_fraction_t))], dtype=float),
        "active_fraction_unique_values_count": np.array([float(np.unique(np.round(active_fraction_t, 12)).size)], dtype=float),
        "pd_est_unique_values_count": np.array([float(pd_est_unique_values)], dtype=float),
        "outage_event_count": np.array([float(np.sum(outage_event_t > 0.5))], dtype=float),
    }

    diagnostics: Dict[str, Any] = {
        "seed": np.array([int(cfg.seed)], dtype=int),
        "T": np.array([int(T)], dtype=int),
        "S": np.array([int(S)], dtype=int),
        "M": np.array([int(M)], dtype=int),
        "zeta": np.array([float(zeta)], dtype=float),
        "grid_tariff_used": np.array([1 if tariff_24 is not None else 0], dtype=int),

        "infeasible_threshold_fraction": np.array([float(np.mean(infeasible_thr))], dtype=float),
        "infeasible_mt_energy_fraction": np.array([float(np.mean(mt_energy_deficit))], dtype=float),
        "outage_mean": np.array([float(np.nanmean(PD_est))], dtype=float),
        "outage_mean_legacy_ul_energy": np.array([float(np.nanmean(outage_ul_energy))], dtype=float),
        "dl_violation_mean": np.array([float(np.nanmean(dl_violation))], dtype=float),
        "ul_violation_mean": np.array([float(np.nanmean(ul_violation))], dtype=float),

        # Unit / clipping audits
        "avg_mt_harvest_per_step": np.array([float(np.mean(mt_h))], dtype=float),
        "avg_mt_consumption_per_step": np.array([float(np.mean(te.eq2_mt_power(p_mt, float(cfg.theta), float(cfg.alpha_m), float(cfg.beta_m), r_ul) * kappa))], dtype=float),
        "mt_energy_clipped_high_count": np.array([int(mt_energy_clipped_high_count)], dtype=int),
        "mt_energy_clipped_low_count": np.array([int(mt_energy_clipped_low_count)], dtype=int),
        "bs_battery_clipped_high_count": np.array([int(bs_battery_clipped_high_count)], dtype=int),
        "bs_battery_clipped_low_count": np.array([int(bs_battery_clipped_low_count)], dtype=int),

        # Additional counters
        "numeric_invalid_count": np.array([int(numeric_invalid_count)], dtype=int),
        "threshold_invalid_count": np.array([int(threshold_invalid_count)], dtype=int),

        # Queue and activation summaries
        "sleep_to_wake_events": np.array([float(sleep_to_wake_events)], dtype=float),
        "wake_to_sleep_events": np.array([float(wake_to_sleep_events)], dtype=float),
        "mean_active_fraction_all_bs": np.array([float(np.mean(active))], dtype=float),
        "mean_capable_fraction_all_bs": np.array([float(np.mean(capable))], dtype=float),
        "mean_queue_dl": np.array([float(np.mean(queue_dl))], dtype=float),
        "mean_queue_ul": np.array([float(np.mean(queue_ul))], dtype=float),
        "mean_dl_service_blocked_activation": np.array([float(np.mean(dl_service_blocked_activation_t))], dtype=float),
        "mean_ul_service_blocked_activation": np.array([float(np.mean(ul_service_blocked_activation_t))], dtype=float),
        "mean_dl_service_blocked_energy": np.array([float(np.mean(dl_service_blocked_energy_t))], dtype=float),
        "mean_ul_service_blocked_energy": np.array([float(np.mean(ul_service_blocked_energy_t))], dtype=float),

        # Degeneracy checks
        "active_fraction_mean": np.array([float(np.mean(active_fraction_t))], dtype=float),
        "active_fraction_std": np.array([float(np.std(active_fraction_t))], dtype=float),
        "active_fraction_unique_values": np.array([float(np.unique(np.round(active_fraction_t, 12)).size)], dtype=float),
        "pd_est_unique_values": np.array([float(pd_est_unique_values)], dtype=float),
        "dl_violation_count": np.array([int(np.sum(dl_violation > 0.5))], dtype=int),
        "ul_violation_count": np.array([int(np.sum(ul_violation > 0.5))], dtype=int),
        "outage_event_count": np.array([int(np.sum(outage_event_t > 0.5))], dtype=int),
        "zero_user_dl_fraction": np.array([float(dl_zero_user_fraction)], dtype=float),
        "zero_user_ul_fraction": np.array([float(ul_zero_user_fraction)], dtype=float),
        "energy_constraint_binding_rate_mt": np.array([float(np.mean(mt_energy_deficit > 0.5))], dtype=float),
        "energy_constraint_binding_rate_bs": np.array([float(np.mean(battery_empty_frac_t > 0.0))], dtype=float),
        "power_clip_rate_bs_min": np.array([float(np.mean(p_bs <= (Pbs_min + 1e-12)))], dtype=float),
        "power_clip_rate_bs_max": np.array([float(np.mean(p_bs >= (Pbs_max - 1e-12)))], dtype=float),
        "power_clip_rate_mt_min": np.array([float(np.mean(p_mt <= (Pmt_min + 1e-12)))], dtype=float),
        "power_clip_rate_mt_max": np.array([float(np.mean(p_mt >= (Pmt_max - 1e-12)))], dtype=float),
    }

    # Inject constraint binding rates as diagnostics arrays too
    for k, v in constraint_binding_rates.items():
        diagnostics[f"constraint_binding_rate__{k}"] = np.array([float(v)], dtype=float)

    # ---------------------------------------
    # Sanity checks that fail loudly (warnings unless strict_mode)
    # ---------------------------------------
    if np.all(np.round(PD_est, 12) == 0.0) and (np.any(dl_violation > 0.5) or np.any(ul_violation > 0.5)):
        _warn_append(
            warnings_list,
            "outage_zero_but_violations_present",
            "PD_est is zero across all time while DL/UL violations exist. Outage definition may be disconnected.",
        )
        if strict_mode:
            raise RuntimeError("PD_est is zero for all time despite rate violations.")

    if bool(enable_bs_activation_logic) and np.unique(np.round(active_fraction_t, 12)).size == 1 and float(np.mean(active_fraction_t)) >= 0.999999:
        _warn_append(
            warnings_list,
            "active_fraction_constant_all_on",
            "Active BS fraction is constant 1.0 in a sleep-capable scenario. Optimization may be degenerate.",
        )

    for name, arr in {
        "PD_est": PD_est,
        "cost_per_t": cost_per_t,
        "active_fraction_t": active_fraction_t,
    }.items():
        arrf = np.asarray(arr, dtype=float)
        if arrf.size > 1 and np.all(np.isfinite(arrf)):
            if float(np.max(arrf) - np.min(arrf)) <= 1e-14:
                _warn_append(
                    warnings_list,
                    "constant_timeseries_metric",
                    f"{name} appears constant to machine precision.",
                    metric=name,
                )

    # ---------------------------------------
    # Canonical + legacy timeseries outputs
    # ---------------------------------------
    timeseries: Dict[str, Any] = {
        "t": t_idx.astype(float),

        # canonical BS-level keys
        "active": _maybe_time_first(active, time_first),
        "capable": _maybe_time_first(capable, time_first),
        "Pbs": _maybe_time_first(p_bs, time_first),
        "GDL": _maybe_time_first(g_dl, time_first),
        "GUL": _maybe_time_first(g_ul, time_first),
        "mDL": _maybe_time_first(m_dl, time_first),
        "mUL": _maybe_time_first(m_ul, time_first),
        "P_bs_total": _maybe_time_first(P_bs_total, time_first),

        # canonical MT-level keys
        "Pmt": _maybe_time_first(p_mt, time_first),
        "RDL": _maybe_time_first(r_dl, time_first),
        "RUL": _maybe_time_first(r_ul, time_first),
        "E_mt": _maybe_time_first(mt_energy, time_first),
        "Esat": _maybe_time_first(e_sat_energy_ul, time_first),

        # scalar time series
        "cost_per_t": cost_per_t,
        "PD_est": PD_est,
        "PD_est_empirical_t": outage_event_empirical_t,
        "PD_est_ewma_t": outage_event_ewma_t,
        "PD_est_window_t": outage_event_window_t,
        "PD_est_wilson_upper_t": outage_event_wilson_upper_t,
        "outage_event_t": outage_event_t,
        "outage_event_reason_t": outage_event_reason_t.astype(float),

        "dl_any_violation_t": dl_any_violation_t,
        "ul_any_violation_t": ul_any_violation_t,
        "infeasible_any_t": infeasible_any_t,

        # requested diagnostics time-series
        "num_active_macro_t": num_active_macro_t,
        "num_active_pico_t": num_active_pico_t,
        "num_capable_macro_t": num_capable_macro_t,
        "num_capable_pico_t": num_capable_pico_t,
        "num_active_bs_t": (num_active_macro_t + num_active_pico_t),
        "active_fraction_t": active_fraction_t,
        "sleep_to_wake_events_t": sleep_to_wake_events_t,
        "wake_to_sleep_events_t": wake_to_sleep_events_t,

        "dl_service_blocked_energy_t": dl_service_blocked_energy_t,
        "ul_service_blocked_energy_t": ul_service_blocked_energy_t,
        "dl_service_blocked_activation_t": dl_service_blocked_activation_t,
        "ul_service_blocked_activation_t": ul_service_blocked_activation_t,

        "threshold_clipped_bs_frac_t": threshold_clipped_bs_frac_t,
        "threshold_clipped_mt_frac_t": threshold_clipped_mt_frac_t,
        "power_at_min_frac_t": power_at_min_frac_t,
        "power_at_max_frac_t": power_at_max_frac_t,
        "battery_empty_frac_t": battery_empty_frac_t,
        "battery_full_frac_t": battery_full_frac_t,

        # queue dynamics
        "queue_dl": _maybe_time_first(queue_dl, time_first),
        "queue_ul": _maybe_time_first(queue_ul, time_first),
        "served_dl_bits_t": served_dl_bits_t,
        "served_ul_bits_t": served_ul_bits_t,
        "dropped_dl_bits_t": dropped_dl_bits_t,
        "dropped_ul_bits_t": dropped_ul_bits_t,

        # energy system (BS-level)
        "bs_batt": _maybe_time_first(bs_batt, time_first),
        "solar_W": _maybe_time_first(solar_W, time_first),
        "grid_price": _maybe_time_first(grid_price, time_first),
        "eg_to_load": _maybe_time_first(eg_to_load, time_first),
        "eg_to_batt": _maybe_time_first(eg_to_batt, time_first),
        "ep_to_load": _maybe_time_first(ep_to_load, time_first),
        "ep_to_batt": _maybe_time_first(ep_to_batt, time_first),
        "eb_to_load": _maybe_time_first(eb_to_load, time_first),
        "cost": _maybe_time_first(cost, time_first),

        # legacy keys (kept)
        "p_bs": _maybe_time_first(p_bs, time_first),
        "g_dl": _maybe_time_first(g_dl, time_first),
        "g_ul": _maybe_time_first(g_ul, time_first),
        "m_dl": _maybe_time_first(m_dl, time_first),
        "m_ul": _maybe_time_first(m_ul, time_first),
        "p_mt": _maybe_time_first(p_mt, time_first),
        "r_dl": _maybe_time_first(r_dl, time_first),
        "r_ul": _maybe_time_first(r_ul, time_first),
        "mt_energy": _maybe_time_first(mt_energy, time_first),
        "e_sat_energy_ul": _maybe_time_first(e_sat_energy_ul, time_first),
        "outage_ul_energy": _maybe_time_first(outage_ul_energy, time_first),
        "PD_est_legacy_ul_energy_mean": outage_proxy_legacy_t,

        # other
        "assoc_bs": assoc_bs.astype(float),
        "dl_violation": _maybe_time_first(dl_violation, time_first),
        "ul_violation": _maybe_time_first(ul_violation, time_first),
        "mt_energy_deficit": _maybe_time_first(mt_energy_deficit, time_first),
        "infeasible_thr": _maybe_time_first(infeasible_thr.astype(float), time_first),
    }

    # Extra explicit run diagnostics object (requested)
    run_diagnostics = {
        "warning_counts": _to_jsonable_warning_counts(warnings_list),
        "warnings_preview": warnings_list[:50],
        "constraint_binding_rates": constraint_binding_rates,
        "activation_logic_enabled": bool(enable_bs_activation_logic),
        "queue_dynamics_enabled": bool(enable_queue_dynamics),
        "outage_mode": str(outage_mode),
        "outage_estimator": str(outage_estimator),
        "outage_ewma_alpha": float(outage_ewma_alpha),
        "outage_window": int(outage_window),
        "bs_activation_params": {
            "wake_queue_threshold": float(act_params.wake_queue_threshold),
            "sleep_queue_threshold": float(act_params.sleep_queue_threshold),
            "wake_user_threshold": float(act_params.wake_user_threshold),
            "sleep_user_threshold": float(act_params.sleep_user_threshold),
            "min_up_steps": int(act_params.min_up_steps),
            "min_down_steps": int(act_params.min_down_steps),
            "startup_delay_steps": int(act_params.startup_delay_steps),
            "startup_cost": float(act_params.startup_cost),
        },
        "clipping_counters": {
            "mt_energy_clipped_high_count": int(mt_energy_clipped_high_count),
            "mt_energy_clipped_low_count": int(mt_energy_clipped_low_count),
            "bs_battery_clipped_high_count": int(bs_battery_clipped_high_count),
            "bs_battery_clipped_low_count": int(bs_battery_clipped_low_count),
        },
        "policy_integration": {
            "choose_action_available": bool(_choose_action is not None),
            "bs_policy_activation_diag_samples": policy_bs_activation_diag[:25],
            "bs_policy_power_diag_samples": policy_bs_power_diag[:25],
        },
        "sanity": {
            "mean_active_fraction": float(np.mean(active)),
            "mean_capable_fraction": float(np.mean(capable)),
            "active_fraction_unique_values": int(np.unique(np.round(active_fraction_t, 12)).size),
            "outage_event_rate": float(np.mean(outage_event_t)),
            "pd_est_mean": float(np.mean(PD_est)),
            "pd_est_unique_values": int(pd_est_unique_values),
            "legacy_ul_energy_outage_mean": float(np.mean(outage_ul_energy)),
            "queue_dl_mean": float(np.mean(queue_dl)),
            "queue_ul_mean": float(np.mean(queue_ul)),
        },
    }

    _safe_progress(progress_cb, 90, "Finalizing outputs...")

    return SimOutputs(
        timeseries=timeseries,
        aggregates=aggregates,
        diagnostics=diagnostics,
        meta={
            "policy_params": dict(policy_params or {}),
            "policy_params_bs": dict(bs_params),
            "policy_params_mt": dict(mt_params),
            "config": cfg.to_dict(),
            "run_diagnostics": run_diagnostics,
            "engine_warnings": warnings_list,
        },
    )


def run_trial(
    cfg: SimConfig,
    policy_params: Dict[str, float],
    *,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> TrialResult:
    outputs = run_simulation(cfg, policy_params, progress_cb=progress_cb, cancel_cb=cancel_cb)
    score, feasible_soft, penalties = _trial_score(cfg, outputs)
    return TrialResult(
        score=float(score),
        feasible_soft=bool(feasible_soft),
        penalties=penalties,
        outputs=outputs,
    )


def _trial_score(cfg: SimConfig, outputs: SimOutputs) -> Tuple[float, bool, Dict[str, float]]:
    """
    Scoring for optimizer:
      score = total_cost + penalties

    Notes:
      - Uses aggregates["outage_proxy_mean"], which is now the configured outage estimator
        over explicit outage events (not the old flat UL energy-only proxy).
      - Legacy UL-energy outage is still exported separately for analysis.
    """
    agg = outputs.aggregates

    total_cost = float(np.asarray(agg.get("total_cost", np.array([np.inf]))).reshape(-1)[0])
    dl_v = float(np.asarray(agg.get("dl_violation_rate", np.array([1.0]))).reshape(-1)[0])
    ul_v = float(np.asarray(agg.get("ul_violation_rate", np.array([1.0]))).reshape(-1)[0])
    outage_mean = float(np.asarray(agg.get("outage_proxy_mean", np.array([1.0]))).reshape(-1)[0])
    infeasible_fraction = float(np.asarray(agg.get("infeasible_fraction", np.array([1.0]))).reshape(-1)[0])

    dl_tol = float(getattr(cfg, "dl_vrate_tol", 1e-3))
    ul_tol = float(getattr(cfg, "ul_vrate_tol", 1e-2))
    outage_tol = float(getattr(cfg, "outage_tol", 0.0))
    inf_tol = float(getattr(cfg, "infeasible_frac_tol", 0.0))

    w_dl = float(getattr(cfg, "optimizer_w_dl", 1e6))
    w_ul = float(getattr(cfg, "optimizer_w_ul", 1e6))
    w_out = float(getattr(cfg, "optimizer_w_out", 1e6))
    w_inf = float(getattr(cfg, "optimizer_w_inf", 5e6))

    pen_dl = w_dl * max(0.0, dl_v - dl_tol)
    pen_ul = w_ul * max(0.0, ul_v - ul_tol)
    pen_out = w_out * max(0.0, outage_mean - float(cfg.zeta) - outage_tol)
    pen_inf = w_inf * max(0.0, infeasible_fraction - inf_tol)

    penalties = {
        "pen_dl": float(pen_dl),
        "pen_ul": float(pen_ul),
        "pen_outage": float(pen_out),
        "pen_infeasible": float(pen_inf),
        "dl_violation_rate": float(dl_v),
        "ul_violation_rate": float(ul_v),
        "outage_mean": float(outage_mean),
        "infeasible_fraction": float(infeasible_fraction),
        "total_cost": float(total_cost),
        "dl_tol": float(dl_tol),
        "ul_tol": float(ul_tol),
        "outage_tol": float(outage_tol),
        "inf_tol": float(inf_tol),
        "zeta": float(cfg.zeta),
    }

    feasible_soft = (
        (dl_v <= dl_tol + 1e-12)
        and (ul_v <= ul_tol + 1e-12)
        and (outage_mean <= float(cfg.zeta) + outage_tol + 1e-12)
        and (infeasible_fraction <= inf_tol + 1e-12)
        and np.isfinite(total_cost)
    )

    score = total_cost + pen_dl + pen_ul + pen_out + pen_inf
    return float(score), bool(feasible_soft), penalties


def sample_params(cfg: SimConfig, rng: np.random.Generator) -> Dict[str, float]:
    """
    Sample a policy parameter vector for BOTH BS and MT policies.

    Returns a namespaced dict:
      bs.<param> and mt.<param>
    """
    space = default_param_space()

    bs_p = str(cfg.policy_bs or "").strip().lower()
    mt_p = str(cfg.policy_mt or "").strip().lower()

    bs_params = sample_policy_params(rng=rng, policy=bs_p, space=space)
    mt_params = sample_policy_params(rng=rng, policy=mt_p, space=space)

    out: Dict[str, float] = {}
    for k, v in bs_params.items():
        out[f"bs.{k}"] = float(v)
    for k, v in mt_params.items():
        out[f"mt.{k}"] = float(v)
    return out
