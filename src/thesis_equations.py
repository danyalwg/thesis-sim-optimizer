# thesis_equations.py
# Python 3 module implementing one function per equation (Eq. 1 to Eq. 34)
# Uses numpy only. No placeholders. All functions are callable from another script.

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Union
import math
import numpy as np


Number = Union[float, int, np.ndarray]

# Numerical safety constants
# EPS: used to prevent division-by-zero in channel inversion terms and other ratios.
# MAX_EXPONENT_LOG2: used to prevent overflow in 2**x computations (Eq. 7 and related).
EPS = 1e-12
MAX_EXPONENT_LOG2 = 50.0  # 2**50 ~ 1.12e15, large enough for feasibility checks without overflow


def _safe_user_share(B: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Safely compute per-user bandwidth share B/m.

    Thesis equations (Eq. 4-7) assume m >= 1. In simulation, m may be 0.

    Returns:
      - bw_user: B / max(m,1)
      - mask_zero: boolean mask where m <= 0
    """
    m_np = np.asarray(m, dtype=float)
    B_np = np.asarray(B, dtype=float)
    mask_zero = m_np <= 0
    m_safe = np.where(mask_zero, 1.0, m_np)
    return B_np / m_safe, mask_zero


def _safe_exp2m1(exponent: np.ndarray) -> np.ndarray:
    """Compute 2**exponent - 1 with exponent clipping for numerical stability."""
    exp_clip = np.clip(exponent, -MAX_EXPONENT_LOG2, MAX_EXPONENT_LOG2)
    return np.power(2.0, exp_clip) - 1.0


# -----------------------------
# Helper functions (used by multiple equations)
# -----------------------------

def _to_numpy(x: Number) -> np.ndarray:
    """Convert scalar/array-like to numpy array for vectorized operations."""
    return np.asarray(x, dtype=float)


@dataclass(frozen=True)
class HyperExponentialParams:
    """
    Parameters for the hyper-exponential file-size model used in Eq. (3), (25), (28).

    x, y: mixture weights (relative weights; actual mixture probs are x/(x+y), y/(x+y))
    a, b: rate-scaling parameters
    L_bar: average file size (denoted as \\bar{L})
    """
    x: float
    y: float
    a: float
    b: float
    L_bar: float

    def validate(self) -> None:
        if self.x < 0 or self.y < 0:
            raise ValueError("x and y must be non-negative.")
        if self.x == 0 and self.y == 0:
            raise ValueError("x and y cannot both be zero.")
        if self.a <= 0 or self.b <= 0 or self.L_bar <= 0:
            raise ValueError("a, b, and L_bar must be positive.")


def hyperexp_pdf(l: Number, p: HyperExponentialParams) -> np.ndarray:
    """
    Eq. (3): Hyper-exponential PDF of file size L.

    LaTeX (Eq. 3):
        f_L(l) =
            (x/(x+y)) * (a/(b\\bar{L})) * exp(-a l/(b\\bar{L}))
          + (y/(x+y)) * (b/(a\\bar{L})) * exp(-b l/(a\\bar{L})).

    Variables:
      - l: file size / file length (random variable)
      - f_L(l): PDF of file size
      - x, y: mixture weights
      - a, b: exponential component scaling parameters
      - \\bar{L}: average file size

    What it does:
      - Returns the probability density of file size under a 2-component hyper-exponential model.
    """
    p.validate()
    l_np = _to_numpy(l)
    # File size is non-negative. If negative values appear, density is treated as 0 by convention.
    l_np = np.where(l_np < 0, 0.0, l_np)

    w1 = p.x / (p.x + p.y)
    w2 = p.y / (p.x + p.y)
    term1 = w1 * (p.a / (p.b * p.L_bar)) * np.exp(-(p.a * l_np) / (p.b * p.L_bar))
    term2 = w2 * (p.b / (p.a * p.L_bar)) * np.exp(-(p.b * l_np) / (p.a * p.L_bar))
    return term1 + term2


def hyperexp_cdf(l: Number, p: HyperExponentialParams) -> np.ndarray:
    """
    CDF for Eq. (24)/(27) integrals (not numbered in thesis, but required for computing Eq. 24/27 cleanly).

    CDF:
        F_L(l) = 1 - S_L(l)
    where survival function S_L(l) is a weighted sum of exponentials.

    What it does:
      - Returns P(L <= l).
    """
    return 1.0 - hyperexp_survival(l, p)


def hyperexp_survival(l: Number, p: HyperExponentialParams) -> np.ndarray:
    """
    Survival function S_L(l) = P(L > l), used directly in Eq. (25) and Eq. (28).

    S_L(l) =
        (x/(x+y)) * exp(-a l/(b\\bar{L}))
      + (y/(x+y)) * exp(-b l/(a\\bar{L}))

    What it does:
      - Returns P(L > l) under the hyper-exponential model.
    """
    p.validate()
    l_np = _to_numpy(l)
    l_np = np.where(l_np < 0, 0.0, l_np)

    w1 = p.x / (p.x + p.y)
    w2 = p.y / (p.x + p.y)
    return w1 * np.exp(-(p.a * l_np) / (p.b * p.L_bar)) + w2 * np.exp(-(p.b * l_np) / (p.a * p.L_bar))


# -----------------------------
# Eq. (1) to Eq. (34)
# -----------------------------

def eq1_bs_power(P_support_s: Number, Delta_s: Number, P_trans_s: Number,
                P_idle_s: Number, active: Union[bool, np.ndarray]) -> np.ndarray:
    """
    Eq. (1): Base Station Power Model

    LaTeX (Eq. 1):
        P_s =
            P_support,s + Δ_s P_trans,s   (For Active BS)
            P_idle,s                      (For Standby BS)

    Variables:
      - P_s: total power consumed by BS s
      - P_support,s: fixed/support power (cooling, supply, etc.)
      - Δ_s: gradient linking transmit power to total power (load-based)
      - P_trans,s: transmit power of BS s
      - P_idle,s: standby/idle power of BS s

    What it does:
      - Returns total BS power depending on whether BS is active or idle.
    """
    P_support_s = _to_numpy(P_support_s)
    Delta_s = _to_numpy(Delta_s)
    P_trans_s = _to_numpy(P_trans_s)
    P_idle_s = _to_numpy(P_idle_s)
    active_np = np.asarray(active, dtype=bool)
    return np.where(active_np, P_support_s + Delta_s * P_trans_s, P_idle_s)


def eq2_mt_power(P_trans_m: Number, theta: Number, alpha_m: Number, beta_m: Number, R_m: Number) -> np.ndarray:
    """
    Eq. (2): Mobile Terminal Power Model

    LaTeX (Eq. 2):
        P_m = P_trans,m / θ + α_m + β_m R_m

    Variables:
      - P_m: total power consumed by the MT m
      - P_trans,m: transmit power of MT m
      - θ: transmission efficiency
      - α_m: base/idle power consumption
      - β_m: rate-dependent power coefficient
      - R_m: data rate (uplink or downlink, depending on context)

    What it does:
      - Returns MT power consumption for given transmit power and rate.
    """
    P_trans_m = _to_numpy(P_trans_m)
    theta = _to_numpy(theta)
    alpha_m = _to_numpy(alpha_m)
    beta_m = _to_numpy(beta_m)
    R_m = _to_numpy(R_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (P_trans_m / theta) + alpha_m + (beta_m * R_m)
    out = np.where(np.isfinite(out), out, np.inf)
    return out


def eq3_file_pdf(l: Number, x: float, y: float, a: float, b: float, L_bar: float) -> np.ndarray:
    """
    Eq. (3): File size PDF (hyper-exponential)

    This is a direct wrapper around hyperexp_pdf for convenience.

    What it does:
      - Returns f_L(l).
    """
    params = HyperExponentialParams(x=x, y=y, a=a, b=b, L_bar=L_bar)
    return hyperexp_pdf(l, params)


def eq4_downlink_rate(B_DL_s: Number, m_DL_s: Number, P_trans_s: Number, G_DL_s: Number, N0: Number) -> np.ndarray:
    """
    Eq. (4): Downlink throughput (Shannon-style with per-user bandwidth share)

    LaTeX (Eq. 4):
        R_m^DL(i,j) = (B_s^DL / m_s^DL(i,j)) * log2( 1 + (P_trans,s(i,j) G_s^DL(i,j)) /
                              (N0 * (B_s^DL / m_s^DL(i,j))) )

    Variables:
      - R_m^DL(i,j): downlink throughput for MT m at (i,j)
      - B_s^DL: downlink bandwidth at BS s
      - m_s^DL(i,j): number of downlink users connected to BS s
      - P_trans,s(i,j): BS transmit power
      - G_s^DL(i,j): downlink channel gain
      - N0: noise spectral density

    What it does:
      - Returns downlink throughput for given parameters.

    Numerical notes (implementation detail, not a thesis change):
      - Eq. (4) is defined for m_s^DL >= 1. In simulation, m can be 0.
        By convention, if m == 0 we return 0 throughput (no served users).
      - Uses safe guards to avoid 0/0 and NaNs.
    """
    B = _to_numpy(B_DL_s)
    m = _to_numpy(m_DL_s)
    P = _to_numpy(P_trans_s)
    G = _to_numpy(G_DL_s)
    N0_np = _to_numpy(N0)

    bw_user, m_is_zero = _safe_user_share(B, m)

    # SNR = (P*G) / (N0 * bw_user)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        snr = (P * G) / (N0_np * bw_user)
        rate = bw_user * np.log2(1.0 + snr)

    # If no users, define throughput as 0 (no active link)
    if np.any(m_is_zero):
        rate = np.where(m_is_zero, 0.0, rate)

    # Replace any non-finite artifacts with 0 (conservative)
    rate = np.where(np.isfinite(rate), rate, 0.0)
    return rate


def eq5_uplink_rate(B_UL_s: Number, m_UL_s: Number, P_trans_m: Number, G_UL_s: Number, N0: Number) -> np.ndarray:
    """
    Eq. (5): Uplink throughput (Shannon-style with per-user bandwidth share)

    LaTeX (Eq. 5):
        R_m^UL(i,j) = (B_s^UL / m_s^UL(i,j)) * log2( 1 + (P_trans,m(i,j) G_s^UL(i,j)) /
                              (N0 * (B_s^UL / m_s^UL(i,j))) )

    Variables:
      - R_m^UL(i,j): uplink throughput for MT m at (i,j)
      - B_s^UL: uplink bandwidth at BS s
      - m_s^UL(i,j): number of uplink users connected to BS s
      - P_trans,m(i,j): MT transmit power
      - G_s^UL(i,j): uplink channel gain
      - N0: noise spectral density

    What it does:
      - Returns uplink throughput for given parameters.

    Numerical notes (implementation detail, not a thesis change):
      - Eq. (5) is defined for m_s^UL >= 1. In simulation, m can be 0.
        By convention, if m == 0 we return 0 throughput.
      - Uses safe guards to avoid 0/0 and NaNs.
    """
    B = _to_numpy(B_UL_s)
    m = _to_numpy(m_UL_s)
    P = _to_numpy(P_trans_m)
    G = _to_numpy(G_UL_s)
    N0_np = _to_numpy(N0)

    bw_user, m_is_zero = _safe_user_share(B, m)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        snr = (P * G) / (N0_np * bw_user)
        rate = bw_user * np.log2(1.0 + snr)

    if np.any(m_is_zero):
        rate = np.where(m_is_zero, 0.0, rate)

    rate = np.where(np.isfinite(rate), rate, 0.0)
    return rate


def eq6_ul_min_rate_from_Esat(B_UL_s: Number, m_UL_s: Number, Esat: Number, G_UL_s: Number,
                              kappa: Number, N0: Number) -> np.ndarray:
    """
    Eq. (6): Minimum uplink throughput expressed with required energy E_sat

    LaTeX (Eq. 6):
        R_min,m^UL = (B_s^UL/m_s^UL(i,j)) * log2(1 + (E_sat(i,j) G_s^UL(i,j)) /
                             (κ N0 (B_s^UL/m_s^UL(i,j))))

    Variables:
      - R_min,m^UL: minimum uplink throughput target
      - E_sat(i,j): energy needed to satisfy minimum uplink throughput
      - κ: short time interval duration
      - others as Eq. (5)

    What it does:
      - Computes the throughput implied by an energy amount Esat used over duration κ.

    Numerical notes:
      - Defined for m_s^UL >= 1. If m == 0 we return 0 by convention.
    """
    B = _to_numpy(B_UL_s)
    m = _to_numpy(m_UL_s)
    E = _to_numpy(Esat)
    G = _to_numpy(G_UL_s)
    kappa_np = _to_numpy(kappa)
    N0_np = _to_numpy(N0)

    bw_user, m_is_zero = _safe_user_share(B, m)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        snr = (E * G) / (kappa_np * N0_np * bw_user)
        rate = bw_user * np.log2(1.0 + snr)

    if np.any(m_is_zero):
        rate = np.where(m_is_zero, 0.0, rate)

    rate = np.where(np.isfinite(rate), rate, 0.0)
    return rate


def eq7_Esat(B_UL_s: Number, kappa: Number, m_UL_s: Number, G_UL_s: Number,
             R_UL_min_m: Number, N0: Number) -> np.ndarray:
    """
    Eq. (7): Required energy E_sat to satisfy minimum uplink throughput

    LaTeX (Eq. 7):
        E_sat(i,j) = (N0 B_s^UL κ)/(m_s^UL(i,j) G_s^UL(i,j)) * (2^{ (m_s^UL(i,j) R_min,m^UL)/B_s^UL } - 1)

    Variables:
      - E_sat(i,j): energy needed to satisfy minimum uplink throughput in a short interval
      - B_s^UL: uplink bandwidth
      - κ: short interval duration
      - m_s^UL(i,j): uplink users count
      - G_s^UL(i,j): uplink channel gain
      - R_min,m^UL: minimum uplink throughput requirement
      - N0: noise spectral density

    What it does:
      - Returns energy threshold needed for meeting uplink throughput QoS.

    Numerical notes (implementation detail, not a thesis change):
      - Eq. (7) is defined for m_s^UL >= 1 and G_s^UL > 0.
        If m == 0 we return 0 energy requirement (no UL users).
        If G <= 0 and m > 0, the energy requirement is treated as +inf (physically infeasible).
      - The exponent in 2^exponent can overflow for extreme parameters; we clip exponent
        to avoid numerical overflow while still flagging infeasibility via a very large Esat.
    """
    B = _to_numpy(B_UL_s)
    kappa_np = _to_numpy(kappa)
    m = _to_numpy(m_UL_s)
    G = _to_numpy(G_UL_s)
    Rmin = _to_numpy(R_UL_min_m)
    N0_np = _to_numpy(N0)

    bw_user, m_is_zero = _safe_user_share(B, m)

    # exponent = (m * Rmin) / B  (as in thesis)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        exponent = (m * Rmin) / B
        pow_term = _safe_exp2m1(exponent)

        # core formula: (N0*B*kappa)/(m*G) * (2^exponent - 1)
        # Use m_safe via bw_user = B/m_safe => m_safe = B/bw_user
        m_safe = np.where(m_is_zero, 1.0, m)
        denom = m_safe * G

        # If G is extremely small, treat as infeasible by producing very large numbers,
        # then explicitly set inf where G <= 0.
        denom_safe = np.where(np.abs(denom) < EPS, np.sign(denom) * EPS + EPS, denom)
        Esat = (N0_np * B * kappa_np) / denom_safe * pow_term

    # Apply conventions
    if np.any(m_is_zero):
        Esat = np.where(m_is_zero, 0.0, Esat)

    # If gain is non-positive while users exist, infeasible
    infeasible_gain = (G <= 0) & (~m_is_zero)
    if np.any(infeasible_gain):
        Esat = np.where(infeasible_gain, np.inf, Esat)

    # Guard against negative Esat due to weird inputs; energy requirement should be >= 0
    Esat = np.where(Esat < 0, 0.0, Esat)

    return Esat


def eq8_objective_cost_sum(c_E_s: Number, kappa: Number, I: int, J: int, P_s: Number) -> float:
    """
    Eq. (8): Objective function (cost minimization)

    LaTeX (Eq. 8):
        Minimize  Σ_s Σ_i Σ_j  c_E,s(i,j) * (κ/(I J)) * P_s(i,j)

    Variables:
      - c_E,s(i,j): cost of energy provisioning to BS s
      - κ: short interval duration
      - I, J: number of short/long intervals
      - P_s(i,j): power consumption of BS s

    What it does:
      - Computes cost sum for given arrays and scaling factors.
    """
    c_E_s = _to_numpy(c_E_s)
    kappa = float(_to_numpy(kappa))
    P_s = _to_numpy(P_s)
    return float(np.sum(c_E_s * (kappa / (I * J)) * P_s))


def eq9_grid_energy_constraint(E_g: Number, E_g_l: Number, E_g_b: Number) -> np.ndarray:
    """
    Eq. (9): Grid energy constraint

    LaTeX (Eq. 9):
        E_g(i) ≥ E_{g-l}(i) + E_{g-b}(i)

    What it does:
      - Returns boolean array of constraint satisfaction.
    """
    return _to_numpy(E_g) >= (_to_numpy(E_g_l) + _to_numpy(E_g_b))


def eq10_solar_energy_constraint(E_p: Number, E_p_l: Number, E_p_b: Number) -> np.ndarray:
    """
    Eq. (10): Solar energy constraint

    LaTeX (Eq. 10):
        E_p(i) ≥ E_{p-l}(i) + E_{p-b}(i)

    What it does:
      - Returns boolean array of constraint satisfaction.
    """
    return _to_numpy(E_p) >= (_to_numpy(E_p_l) + _to_numpy(E_p_b))


def eq11_battery_state(E_b_prev: Number, mu: Number, E_g_b: Number, E_p_b: Number, E_b_l: Number) -> np.ndarray:
    """
    Eq. (11): Battery energy update (charging/discharging with efficiencies)

    LaTeX (Eq. 11):
        E_b(i) ≤ μ E_{g-b}(i) + μ E_{p-b}(i) - E_{b-l}(i) + E_b(i-1)

    What it does:
      - Returns RHS battery energy based on inputs (use externally for checking).
    """
    return _to_numpy(mu) * _to_numpy(E_g_b) + _to_numpy(mu) * _to_numpy(E_p_b) - _to_numpy(E_b_l) + _to_numpy(E_b_prev)


def eq12_load_constraint(L_i: Number, E_g_l: Number, E_p_l: Number, phi: Number, E_b_l: Number) -> np.ndarray:
    """
    Eq. (12): Load satisfaction constraint

    LaTeX (Eq. 12):
        L(i) ≤ E_{g-l}(i) + E_{p-l}(i) + φ E_{b-l}(i)

    What it does:
      - Returns boolean array of constraint satisfaction.
    """
    return _to_numpy(L_i) <= (_to_numpy(E_g_l) + _to_numpy(E_p_l) + _to_numpy(phi) * _to_numpy(E_b_l))


def eq13_solar_generation(gamma: Number, A_p: Number, sigma_i: Number) -> np.ndarray:
    """
    Eq. (13): Solar generation

    LaTeX (Eq. 13):
        E_p(i) = γ A_p σ(i)

    What it does:
      - Returns solar energy available E_p(i).
    """
    return _to_numpy(gamma) * _to_numpy(A_p) * _to_numpy(sigma_i)


def eq14_dl_qos_constraint(R_dl: Number, R_dl_min: Number) -> np.ndarray:
    """
    Eq. (14): Downlink QoS constraint

    LaTeX (Eq. 14):
        R_m^DL(i,j) ≥ R_min,m^DL  ∀ m,i,j

    What it does:
      - Returns boolean array of DL QoS satisfaction.
    """
    return _to_numpy(R_dl) >= _to_numpy(R_dl_min)


def eq15_ul_qos_constraint(R_ul: Number, R_ul_min: Number) -> np.ndarray:
    """
    Eq. (15): Uplink QoS constraint

    LaTeX (Eq. 15):
        R_m^UL(i,j) ≥ R_min,m^UL  ∀ m,i,j

    What it does:
      - Returns boolean array of UL QoS satisfaction.
    """
    return _to_numpy(R_ul) >= _to_numpy(R_ul_min)


def eq16_outage_constraint(P_D: Number, zeta: Number) -> np.ndarray:
    """
    Eq. (16): Outage probability constraint

    LaTeX (Eq. 16):
        P_D ≤ ζ  ∀ i,j

    What it does:
      - Returns boolean array of outage constraint satisfaction.
    """
    return _to_numpy(P_D) <= _to_numpy(zeta)


def eq17_mt_residual_energy_prob(Ec_i_m_j: Number, Esat_m_i_j: Number, Emin: float, Emax: float,
                                 F_Em: Callable[[Number], Number]) -> np.ndarray:
    """
    Eq. (17): Probability that MT residual energy is available for i+1 (piecewise)

    LaTeX (Eq. 17):
        Pr(MT residual energy available for i+1 | p_ijm, g_ijm) =
            1,                              for Ec_i,m(j) + Esat,m(i,j) <= Emin
            1 - F_Em(Ec_i,m(j) + Esat,m(i,j)), for Emin < ... < Emax
            0,                              for Ec_i,m(j) + Esat,m(i,j) >= Emax

    Variables:
      - Ec_i_m_j: energy consumed till instant i of j
      - Esat_m_i_j: energy required to satisfy minimum uplink throughput
      - Emin/Emax: min/max residual energy bounds
      - F_Em: CDF of residual energy at MT

    What it does:
      - Returns the piecewise probability value per Eq. (17).
    """
    S = _to_numpy(Ec_i_m_j) + _to_numpy(Esat_m_i_j)
    out = np.empty_like(S, dtype=float)
    out[S <= Emin] = 1.0
    mid = (S > Emin) & (S < Emax)
    if np.any(mid):
        tmp = np.zeros_like(S, dtype=float)
        for idx in np.argwhere(mid):
            ii = tuple(idx)
            tmp[ii] = float(F_Em(float(S[ii])))
        out[mid] = 1.0 - tmp[mid]
    out[S >= Emax] = 0.0
    return out


def eq18_outage_probability_integral(D: Callable[[Number, Number, Number], Number],
                                     f_joint: Callable[[Number, Number, Number], Number],
                                     p_samples: np.ndarray,
                                     g_samples: np.ndarray,
                                     i_samples: np.ndarray) -> float:
    """
    Eq. (18): Outage probability integral (numerical Monte Carlo estimator)

    LaTeX (Eq. 18):
        P_D = ∫∫∫ D * f(p_ijm, g_ijm, i) dp dg di

    Variables:
      - P_D: outage probability
      - D: disruption risk function D(p,g,i)
      - f(p,g,i): joint PDF of transmit power, channel gain, and time index

    What it does:
      - Provides a practical numerical approximation.

    IMPORTANT (math correctness):
      - The integral ∫ D(p,g,i) f(p,g,i) dp dg di equals the expectation E[D]
        when (p,g,i) are distributed according to the joint PDF f.
      - Therefore, if your samples (p_samples, g_samples, i_samples) are drawn
        from the joint distribution described by f_joint, then:
            P_D ≈ mean( D(p,g,i) )
        and the explicit values of f_joint are not needed for the estimator.

      - If, instead, your samples are drawn from a different proposal distribution q
        (for example, uniform sampling over a bounded domain), then an importance
        sampling correction is required:
            P_D = E_q[ D * f/q ]
        In that case, you should pass f_joint that already incorporates the f/q weight,
        or pre-compute weights externally.

    Compatibility note:
      - This function keeps the same signature as your original code, but fixes the
        estimator to the mathematically correct default (samples drawn from f_joint).
    """
    if not (len(p_samples) == len(g_samples) == len(i_samples)):
        raise ValueError("p_samples, g_samples, and i_samples must have the same length.")

    # Default: treat provided samples as already drawn from f_joint.
    # (Then P_D is simply E[D].)
    vals = []
    for p, g, i_ in zip(p_samples, g_samples, i_samples):
        vals.append(float(D(p, g, i_)))

    out = float(np.mean(vals)) if len(vals) else 0.0

    # Ensure numeric sanity in case D returns NaN/Inf
    if not math.isfinite(out):
        out = 0.0
    return out


def eq19_disruption_risk_ratio_integral(f_e: Callable[[Number], Number],
                                       Ec_i_m_j: float,
                                       Esat_m_i_j: float,
                                       Ec_m_ip1_j: float,
                                       upper: float = 1e9,
                                       n: int = 10000) -> float:
    """
    Eq. (19): Disruption risk ratio integral form

    LaTeX (Eq. 19):
        D = ( ∫_{Ec+Esat}^{Ec+Esat+Ec(i+1)} f(e) de ) / ( ∫_{Ec+Esat}^{∞} f(e) de )

    What it does:
      - Numerically integrates using simple trapezoidal rule for a finite upper bound.
      - The thesis uses ∞. In computation, we approximate ∞ with a large 'upper'.
    """
    lower = Ec_i_m_j + Esat_m_i_j
    upper1 = lower + Ec_m_ip1_j

    if upper1 <= lower:
        return 0.0

    xs_num = np.linspace(lower, upper1, n, dtype=float)
    ys_num = np.array([float(f_e(x)) for x in xs_num], dtype=float)
    num = float(np.trapz(ys_num, xs_num))

    xs_den = np.linspace(lower, upper, n, dtype=float)
    ys_den = np.array([float(f_e(x)) for x in xs_den], dtype=float)
    den = float(np.trapz(ys_den, xs_den))

    if den <= 0:
        return 0.0
    return num / den


def eq20_disruption_risk_from_cdf(F_Em: Callable[[Number], Number],
                                 Ec_i_m_j: Number,
                                 Esat_m_i_j: Number,
                                 Ec_m_ip1_j: Number) -> np.ndarray:
    """
    Eq. (20): Disruption risk expressed with CDF (derived from Eq. 17)

    LaTeX (Eq. 20):
        D = [F_Em(Ec_i,m(j) + Ec_m(i+1,j) + Esat,m(i,j)) - F_Em(Ec_i,m(j)+Esat,m(i,j))]
            / [1 - F_Em(Ec_i,m(j)+Esat,m(i,j))]

    What it does:
      - Computes disruption risk D using the MT residual energy CDF.
    """
    A = _to_numpy(Ec_i_m_j) + _to_numpy(Esat_m_i_j)
    B = _to_numpy(Ec_i_m_j) + _to_numpy(Ec_m_ip1_j) + _to_numpy(Esat_m_i_j)

    out = np.empty_like(A, dtype=float)

    for idx, av in np.ndenumerate(A):
        bv = float(B[idx])
        avf = float(av)
        Fa = float(F_Em(avf))
        Fb = float(F_Em(bv))
        denom = 1.0 - Fa
        if abs(denom) < EPS:
            out[idx] = 0.0
        else:
            out[idx] = (Fb - Fa) / denom
    return out


def eq21_joint_pdf_factorization_1(f_p: Callable[[Number], Number],
                                  f_g_given_p: Callable[[Number, Number], Number],
                                  f_i_given_pg: Callable[[Number, Number, Number], Number],
                                  p: Number, g: Number, i: Number) -> float:
    """
    Eq. (21): Joint PDF factorization form 1

    LaTeX (Eq. 21):
        f(p_ijm, g_ijm, i) = f(p_ijm) f(g_ijm | p_ijm) f(i | p_ijm, g_ijm)

    What it does:
      - Returns a scalar value of the joint density according to this factorization.
    """
    return float(f_p(p)) * float(f_g_given_p(g, p)) * float(f_i_given_pg(i, p, g))


def eq22_joint_pdf_factorization_2(f_g: Callable[[Number], Number],
                                  f_p_given_g: Callable[[Number, Number], Number],
                                  f_i_given_pg: Callable[[Number, Number, Number], Number],
                                  p: Number, g: Number, i: Number) -> float:
    """
    Eq. (22): Joint PDF factorization form 2

    LaTeX (Eq. 22):
        f(p_ijm, g_ijm, i) = f(g_ijm) f(p_ijm | g_ijm) f(i | p_ijm, g_ijm)

    What it does:
      - Returns a scalar value of the joint density according to this factorization.
    """
    return float(f_g(g)) * float(f_p_given_g(p, g)) * float(f_i_given_pg(i, p, g))


def eq23_service_prob_definition(l: Number, R_ul_m_i_j: Number) -> np.ndarray:
    """
    Eq. (23): Service probability definition in uplink

    LaTeX (Eq. 23):
        f(i | p_ijm, g_ijm) = Pr( l > R^UL_{m,i,j} | p_ijm, g_ijm )

    What it does:
      - Given l and threshold R, returns indicator l > R.
    """
    return _to_numpy(l) > _to_numpy(R_ul_m_i_j)


def eq24_service_prob_integral(R_ul_m_i_j: Number, x: float, y: float, a: float, b: float, L_bar: float) -> np.ndarray:
    """
    Eq. (24): Service probability integral in uplink

    LaTeX (Eq. 24):
        = 1 - ∫_0^{R^UL_{m,i,j}} f_L(l) dl

    What it does:
      - Returns 1 - CDF_L(R_ul).
    """
    params = HyperExponentialParams(x=x, y=y, a=a, b=b, L_bar=L_bar)
    R_ul = _to_numpy(R_ul_m_i_j)
    return 1.0 - hyperexp_cdf(R_ul, params)


def eq25_service_prob_closed_form_uplink(R_ul_m_i_j: Number, x: float, y: float, a: float, b: float, L_bar: float) -> np.ndarray:
    """
    Eq. (25): Closed-form service probability in uplink

    LaTeX (Eq. 25):
        f(i | p_ijm, g_ijm) = (x/(x+y)) exp(-a R_ul/(b L_bar)) + (y/(x+y)) exp(-b R_ul/(a L_bar))

    What it does:
      - Computes survival function S_L(R_ul) per hyper-exponential model.
    """
    params = HyperExponentialParams(x=x, y=y, a=a, b=b, L_bar=L_bar)
    R_ul = _to_numpy(R_ul_m_i_j)
    return hyperexp_survival(R_ul, params)


def eq26_service_prob_definition_downlink(l: Number, R_dl_m_i_j: Number) -> np.ndarray:
    """
    Eq. (26): Service probability definition in downlink

    LaTeX (Eq. 26):
        f(i | p_ijs, g_ijs) = Pr( l > R^DL_{m,i,j} | p_ijs, g_ijs )

    What it does:
      - Given l and threshold R, returns indicator l > R.
    """
    return _to_numpy(l) > _to_numpy(R_dl_m_i_j)


def eq27_service_prob_integral_downlink(R_dl_m_i_j: Number, x: float, y: float, a: float, b: float, L_bar: float) -> np.ndarray:
    """
    Eq. (27): Service probability integral in downlink

    LaTeX (Eq. 27):
        = 1 - ∫_0^{R^DL_{m,i,j}} f_L(l) dl

    What it does:
      - Returns 1 - CDF_L(R_dl).
    """
    params = HyperExponentialParams(x=x, y=y, a=a, b=b, L_bar=L_bar)
    R_dl = _to_numpy(R_dl_m_i_j)
    return 1.0 - hyperexp_cdf(R_dl, params)


def eq28_service_prob_closed_form_downlink(R_dl_m_i_j: Number, x: float, y: float, a: float, b: float, L_bar: float) -> np.ndarray:
    """
    Eq. (28): Closed-form service probability in downlink

    LaTeX (Eq. 28):
        f(i | p_ijs, g_ijs) = (x/(x+y)) exp(-a R_dl/(b L_bar)) + (y/(x+y)) exp(-b R_dl/(a L_bar))

    What it does:
      - Computes survival function S_L(R_dl) per hyper-exponential model.
    """
    params = HyperExponentialParams(x=x, y=y, a=a, b=b, L_bar=L_bar)
    R_dl = _to_numpy(R_dl_m_i_j)
    return hyperexp_survival(R_dl, params)


def eq29_power_cdf_channel_inversion(c: Number, G: Number, p_ijs: Number) -> np.ndarray:
    """
    Eq. (29): CDF step (channel inversion)

    LaTeX (Eq. 29):
        F_p(P ≤ p_ijs) = Pr( c/G ≤ p_ijs )

    Variables:
      - c: constant related to target RSS / received power threshold
      - G: channel gain random variable (or samples)
      - p_ijs: transmit power threshold being evaluated

    What it does:
      - Returns indicator probability over samples of G:
        computes fraction of samples where c/G ≤ p_ijs.
      - If you need symbolic probability, use Eq. (32) with F_g.

    Numerical notes:
      - If any G samples are 0 (or extremely small), c/G diverges.
        We treat those as +inf, which makes the inequality false for finite p_ijs.
    """
    G_np = _to_numpy(G)
    p_np = _to_numpy(p_ijs)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(G_np > EPS, (float(c) / G_np), np.inf)
        return np.mean(ratio <= p_np)


def eq30_power_cdf_step() -> None:
    """
    Eq. (30): Algebraic probability step

    LaTeX (Eq. 30):
        = 1 - Pr( G/c ≥ 1/p_ijs )

    What it does:
      - This is an algebraic rearrangement step; use Eq. (32) or Eq. (34) in computation.
    """
    return None


def eq31_power_cdf_step() -> None:
    """
    Eq. (31): Algebraic probability step

    LaTeX (Eq. 31):
        = 1 - Pr( G ≥ c/p_ijs )

    What it does:
      - Another algebraic rearrangement; use Eq. (32) with F_g or Eq. (34) with f_g.
    """
    return None


def eq32_power_cdf_from_channel_cdf(F_g: Callable[[Number], Number], c: Number, p_ijs: Number) -> np.ndarray:
    """
    Eq. (32): CDF of power from CDF of channel gain

    LaTeX (Eq. 32):
        F_p(P ≤ p_ijs) = 1 - F_g( c/p_ijs )

    Variables:
      - F_g: CDF of channel gain G
      - c: constant target parameter
      - p_ijs: transmit power argument

    What it does:
      - Returns the power CDF under channel inversion using channel gain CDF.

    Numerical notes:
      - The expression involves c/p_ijs and assumes p_ijs > 0.
        For p_ijs <= 0, by convention we return 0 (no probability mass at non-positive power).
    """
    p_np = _to_numpy(p_ijs)
    out = np.empty_like(p_np, dtype=float)

    for idx, pv in np.ndenumerate(p_np):
        if pv <= 0:
            out[idx] = 0.0
        else:
            out[idx] = 1.0 - float(F_g(float(c) / float(pv)))
    return out


def eq33_power_pdf_as_is(c: Number, p_ijs: Number, f_g: Callable[[Number], Number]) -> np.ndarray:
    """
    Eq. (33): Power PDF expression (AS-IS, per your request)

    LaTeX (Eq. 33) AS-IS:
        f_p(p_ijs) = 0 - (c)(-1) (1/p_ijs^2) f_g( c/p_ijs )

    Variables:
      - f_p(p_ijs): PDF of transmit power under channel inversion
      - c: constant related to target RSS / received power
      - p_ijs: transmit power argument at (i,j) for BS s
      - f_g(·): PDF of channel gain evaluated at (c/p_ijs)

    What it does:
      - Computes exactly the Eq. (33) expression as written (no derivation).

    Numerical notes:
      - Assumes p_ijs > 0. For p_ijs <= 0 we return 0 by convention.
    """
    p_np = _to_numpy(p_ijs)
    out = np.empty_like(p_np, dtype=float)
    c_f = float(c)

    for idx, pv in np.ndenumerate(p_np):
        pv_f = float(pv)
        if pv_f <= 0:
            out[idx] = 0.0
        else:
            out[idx] = 0.0 - c_f * (-1.0) * (1.0 / (pv_f ** 2)) * float(f_g(c_f / pv_f))
    return out


def eq34_power_pdf_as_is(c: Number, p_ijs: Number, f_g: Callable[[Number], Number]) -> np.ndarray:
    """
    Eq. (34): Power PDF expression (AS-IS)

    LaTeX (Eq. 34) AS-IS:
        f_p(p_ijs) = (c/p_ijs^2) f_g( c/p_ijs )

    Variables:
      - f_p(p_ijs): PDF of transmit power
      - c: constant related to target RSS / received power
      - p_ijs: transmit power argument
      - f_g(·): PDF of channel gain

    What it does:
      - Computes exactly the Eq. (34) expression as written.

    Numerical notes:
      - Assumes p_ijs > 0. For p_ijs <= 0 we return 0 by convention.
    """
    p_np = _to_numpy(p_ijs)
    out = np.empty_like(p_np, dtype=float)
    c_f = float(c)

    for idx, pv in np.ndenumerate(p_np):
        pv_f = float(pv)
        if pv_f <= 0:
            out[idx] = 0.0
        else:
            out[idx] = (c_f / (pv_f ** 2)) * float(f_g(c_f / pv_f))
    return out
