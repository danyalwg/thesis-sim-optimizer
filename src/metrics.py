from __future__ import annotations

from typing import Dict, Any, Optional, List
import json
import warnings
import numpy as np

from models import RunSummary, SimConfig, SimOutputs


# -------------------------
# Helpers (NaN/Inf safe)
# -------------------------
def _finite_mask(x: np.ndarray) -> np.ndarray:
    return np.isfinite(x)


def _safe_mean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    m = _finite_mask(x)
    if not np.any(m):
        return float("nan")
    return float(np.mean(x[m]))


def _safe_std(x: np.ndarray, ddof: int = 0) -> float:
    x = np.asarray(x, dtype=float)
    m = _finite_mask(x)
    if np.sum(m) <= ddof:
        return float("nan")
    return float(np.std(x[m], ddof=ddof))


def _safe_se(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    m = _finite_mask(x)
    n = int(np.sum(m))
    if n <= 1:
        return float("nan")
    return float(np.std(x[m], ddof=1) / np.sqrt(n))


def _safe_max(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    m = _finite_mask(x)
    if not np.any(m):
        return float("nan")
    return float(np.max(x[m]))


def _safe_min(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    m = _finite_mask(x)
    if not np.any(m):
        return float("nan")
    return float(np.min(x[m]))


def _safe_sum(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    m = _finite_mask(x)
    if not np.any(m):
        return float("nan")
    return float(np.sum(x[m]))


def _safe_quantile(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=float)
    m = _finite_mask(x)
    if not np.any(m):
        return float("nan")
    return float(np.quantile(x[m], q))


def _as_array(maybe: Any) -> Optional[np.ndarray]:
    if maybe is None:
        return None
    try:
        return np.asarray(maybe)
    except Exception:
        return None


def _first_scalar(maybe: Optional[np.ndarray]) -> float:
    if maybe is None:
        return float("nan")
    try:
        a = np.asarray(maybe, dtype=float).ravel()
        if a.size == 0:
            return float("nan")
        v = float(a[0])
        return v if np.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def _json_safe_dumps(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True)
    except Exception:
        return json.dumps(str(obj))


def _cfg_get_float(cfg: SimConfig, names: List[str], default: float = float("nan")) -> float:
    for n in names:
        try:
            v = getattr(cfg, n)
        except Exception:
            v = None
        if v is None:
            continue
        try:
            fv = float(v)
            if np.isfinite(fv):
                return fv
        except Exception:
            continue
    return float(default)


def _cfg_get_bool(cfg: SimConfig, names: List[str], default: bool = False) -> bool:
    for n in names:
        try:
            v = getattr(cfg, n)
        except Exception:
            v = None
        if v is None:
            continue
        if isinstance(v, bool):
            return v
        try:
            return bool(v)
        except Exception:
            continue
    return bool(default)


def _rs_get(run_summary: RunSummary, *names: str, default: Any = None) -> Any:
    for n in names:
        try:
            if hasattr(run_summary, n):
                return getattr(run_summary, n)
        except Exception:
            continue
    return default


def _runsummary_field_names() -> set:
    names = set()
    try:
        # dataclass fields
        if hasattr(RunSummary, "__dataclass_fields__"):
            names.update(set(getattr(RunSummary, "__dataclass_fields__", {}).keys()))
    except Exception:
        pass
    try:
        # pydantic v1/v2 compatibility
        if hasattr(RunSummary, "__fields__"):
            names.update(set(getattr(RunSummary, "__fields__", {}).keys()))
    except Exception:
        pass
    try:
        if hasattr(RunSummary, "model_fields"):
            names.update(set(getattr(RunSummary, "model_fields", {}).keys()))
    except Exception:
        pass
    return names


def _build_run_summary_compatible(
    *,
    objective_value: float,
    total_cost: float,
    outage_mean: float,
    dl_violation_rate: float,
    ul_violation_rate: float,
    infeasible_fraction: float,
    numerical_warning: bool,
    penalty_lambda: float,
    zeta: float,
    penalty_breakdown: Optional[Dict[str, Any]] = None,
) -> RunSummary:
    """
    Construct RunSummary across old/new schemas by introspecting available field names.
    """
    fields = _runsummary_field_names()

    if penalty_breakdown is None:
        penalty_breakdown = {}

    obj = float(objective_value)
    total = float(total_cost) if np.isfinite(total_cost) else float(objective_value)
    out_mean = float(outage_mean) if np.isfinite(outage_mean) else 0.0
    dl_v = float(dl_violation_rate)
    ul_v = float(ul_violation_rate)
    inf_f = float(infeasible_fraction)
    num_warn = bool(numerical_warning)
    lam = float(penalty_lambda) if np.isfinite(penalty_lambda) else 0.0
    zeta_f = float(zeta) if np.isfinite(zeta) else 0.0

    feasible_guess = bool(
        (dl_v <= 0.0)
        and (ul_v <= 0.0)
        and (out_mean <= zeta_f)
        and (inf_f <= 0.0)
        and (not num_warn)
    )

    payload: Dict[str, Any] = {}

    # Old schema names
    if "objective_value" in fields:
        payload["objective_value"] = obj
    if "avg_outage_proxy" in fields:
        payload["avg_outage_proxy"] = out_mean

    # New schema names
    if "objective" in fields:
        payload["objective"] = obj
    if "penalized" in fields:
        payload["penalized"] = float(
            penalty_breakdown.get("penalized", penalty_breakdown.get("objective", obj))
            if penalty_breakdown
            else obj
        )
    if "feasible" in fields:
        payload["feasible"] = feasible_guess
    if "outage_mean" in fields:
        payload["outage_mean"] = out_mean
    if "outage_excess" in fields:
        payload["outage_excess"] = max(0.0, out_mean - zeta_f)

    # Penalty breakdown (newer schema)
    for k in ["penalty_total", "penalty_dl", "penalty_ul", "penalty_outage", "penalty_energy", "penalty_activation", "penalty_queue"]:
        if k in fields:
            v = penalty_breakdown.get(k, 0.0)
            try:
                payload[k] = float(v) if v is not None and np.isfinite(float(v)) else 0.0
            except Exception:
                payload[k] = 0.0

    # Common / legacy-still-useful fields
    if "total_cost" in fields:
        payload["total_cost"] = total
    if "dl_violation_rate" in fields:
        payload["dl_violation_rate"] = dl_v
    if "ul_violation_rate" in fields:
        payload["ul_violation_rate"] = ul_v
    if "infeasible_fraction" in fields:
        payload["infeasible_fraction"] = inf_f
    if "numerical_warning" in fields:
        payload["numerical_warning"] = num_warn
    if "penalty_lambda" in fields:
        payload["penalty_lambda"] = lam

    # If introspection failed (empty) or class is permissive, try richer payload then fallback
    if not payload:
        candidate_payloads = [
            {
                "feasible": feasible_guess,
                "objective": obj,
                "penalized": float(penalty_breakdown.get("penalized", obj)) if penalty_breakdown else obj,
                "penalty_total": float(penalty_breakdown.get("penalty_total", 0.0)) if penalty_breakdown else 0.0,
                "penalty_dl": float(penalty_breakdown.get("penalty_dl", 0.0)) if penalty_breakdown else 0.0,
                "penalty_ul": float(penalty_breakdown.get("penalty_ul", 0.0)) if penalty_breakdown else 0.0,
                "penalty_outage": float(penalty_breakdown.get("penalty_outage", 0.0)) if penalty_breakdown else 0.0,
                "penalty_energy": float(penalty_breakdown.get("penalty_energy", 0.0)) if penalty_breakdown else 0.0,
                "outage_mean": out_mean,
                "outage_excess": max(0.0, out_mean - zeta_f),
                "total_cost": total,
                "dl_violation_rate": dl_v,
                "ul_violation_rate": ul_v,
                "infeasible_fraction": inf_f,
                "numerical_warning": num_warn,
                "penalty_lambda": lam,
            },
            {
                "objective_value": obj,
                "total_cost": total,
                "avg_outage_proxy": out_mean,
                "dl_violation_rate": dl_v,
                "ul_violation_rate": ul_v,
                "infeasible_fraction": inf_f,
                "numerical_warning": num_warn,
                "penalty_lambda": lam,
            },
        ]
        last_err = None
        for cp in candidate_payloads:
            try:
                return RunSummary(**cp)
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Could not construct RunSummary with known schemas. Last error: {last_err}")

    # First try exact introspected payload
    try:
        return RunSummary(**payload)
    except Exception:
        # Second chance: remove optional/derived newer fields if model is strict
        for noisy in ["outage_excess", "feasible", "penalty_total", "penalty_dl", "penalty_ul", "penalty_outage", "penalty_energy", "penalty_activation", "penalty_queue", "penalized"]:
            payload.pop(noisy, None)
        try:
            return RunSummary(**payload)
        except Exception as e:
            raise RuntimeError(f"Failed to build RunSummary with payload keys={sorted(payload.keys())}: {e}")


# -------------------------
# Statistical uncertainty helpers
# -------------------------
def bootstrap_ci(
    x: np.ndarray,
    *,
    stat: str = "mean",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Dict[str, float]:
    """
    Non-parametric bootstrap confidence interval for 1D finite samples.
    stat: mean | median | p95 | p99 | rate
    """
    arr = np.asarray(x, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    if n == 1:
        v = float(arr[0])
        return {"estimate": v, "ci_low": v, "ci_high": v, "n": 1}

    if stat == "mean":
        f = np.mean
    elif stat == "median":
        f = np.median
    elif stat == "p95":
        f = lambda z: np.quantile(z, 0.95)
    elif stat == "p99":
        f = lambda z: np.quantile(z, 0.99)
    elif stat == "rate":
        f = np.mean
    else:
        raise ValueError(f"Unsupported bootstrap stat='{stat}'")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(max(1, n_boot)), n))
    boots = np.asarray([float(f(arr[i])) for i in idx], dtype=float)

    est = float(f(arr))
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "n": int(n)}


def _wilson_ci_for_rate(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    """
    Approximate Wilson interval using z=1.96 for alpha=0.05.
    """
    if n <= 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    p = k / n
    z = 1.959963984540054
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    rad = (z / den) * np.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n)))
    lo = max(0.0, center - rad)
    hi = min(1.0, center + rad)
    return {"estimate": float(p), "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


# -------------------------
# Key lookup helpers
# -------------------------
def _get_ts(outputs: SimOutputs, key: str) -> Optional[np.ndarray]:
    return outputs.timeseries.get(key, None)


def _get_ts_any(outputs: SimOutputs, keys: List[str]) -> Optional[np.ndarray]:
    for k in keys:
        try:
            if k in outputs.timeseries:
                v = outputs.timeseries.get(k, None)
                if v is not None:
                    return np.asarray(v)
        except Exception:
            continue
    return None


def _get_diag(outputs: SimOutputs, key: str) -> Optional[np.ndarray]:
    return outputs.diagnostics.get(key, None)


def _get_diag_any(outputs: SimOutputs, keys: List[str]) -> Optional[np.ndarray]:
    for k in keys:
        try:
            if k in outputs.diagnostics:
                v = outputs.diagnostics.get(k, None)
                if v is not None:
                    return np.asarray(v)
        except Exception:
            continue
    return None


def _get_agg(outputs: SimOutputs, key: str) -> Optional[np.ndarray]:
    return outputs.aggregates.get(key, None)


def _get_agg_any(outputs: SimOutputs, keys: List[str]) -> Optional[np.ndarray]:
    for k in keys:
        try:
            if k in outputs.aggregates:
                v = outputs.aggregates.get(k, None)
                if v is not None:
                    return np.asarray(v)
        except Exception:
            continue
    return None


def _ensure_time_first_2d(x: np.ndarray, t: Optional[np.ndarray]) -> np.ndarray:
    """
    Ensure 2D arrays are (T, S) when possible.
    If x is (S, T) and t is length T, transpose.
    Otherwise return x unchanged.
    """
    x = np.asarray(x)
    if x.ndim != 2:
        return x
    if t is None:
        return x
    t = np.asarray(t)
    T = int(t.shape[0])
    if x.shape[0] == T:
        return x
    if x.shape[1] == T:
        return x.T
    return x


def _align_ts_1d(x: Optional[np.ndarray], t: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    If x is 1D, return as-is.
    If x is 2D and looks like (S,T) or (T,S), reduce to (T,) by mean over S after aligning.
    """
    if x is None:
        return None
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        return a
    if a.ndim == 2:
        a2 = _ensure_time_first_2d(a, t)
        return np.nanmean(a2, axis=1)
    return a.reshape(-1)


def _mean_over_axis_if_2d(x: np.ndarray, t: Optional[np.ndarray]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x2 = _ensure_time_first_2d(x, t)
        return np.nanmean(x2, axis=1)
    return x.reshape(-1)


def _broadcast_mask_to_shape(mask: Optional[np.ndarray], target: np.ndarray, t: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    m = np.asarray(mask).astype(bool)
    x = np.asarray(target)
    if m.shape == x.shape:
        return m
    if x.ndim == 2 and m.ndim == 2:
        m2 = _ensure_time_first_2d(m, t)
        if m2.shape == x.shape:
            return m2
        if m2.T.shape == x.shape:
            return m2.T
    if x.ndim == 2 and m.ndim == 1:
        if t is not None and m.shape[0] == np.asarray(t).shape[0]:
            if x.shape[0] == m.shape[0]:
                return np.repeat(m[:, None], x.shape[1], axis=1)
            if x.shape[1] == m.shape[0]:
                return np.repeat(m[None, :], x.shape[0], axis=0)
        if x.shape[0] == m.shape[0]:
            return np.repeat(m[:, None], x.shape[1], axis=1)
        if x.shape[1] == m.shape[0]:
            return np.repeat(m[None, :], x.shape[0], axis=0)
    return None


def _flatten_valid(x: np.ndarray, extra_mask: Optional[np.ndarray] = None) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    m = np.isfinite(a)
    if extra_mask is not None:
        em = np.asarray(extra_mask).astype(bool)
        if em.shape == a.shape:
            m = m & em
    return a[m].reshape(-1)


# -------------------------
# Active mask inference
# -------------------------
def _infer_active_mask(
    outputs: SimOutputs,
    *,
    kind: str,
    R: Optional[np.ndarray],
    t: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """
    Infer a per-sample boolean mask indicating "service was demanded / attempted".

    Priority order:
    1) demand masks if present in outputs.timeseries
    2) infer from violation arrays if present: active if (viol > 0) or (R > 0)
    3) fallback: active if R > 0
    """
    if R is None:
        return None

    R_arr = np.asarray(R, dtype=float)
    if R_arr.ndim == 2:
        R2 = _ensure_time_first_2d(R_arr, t)
    else:
        R2 = R_arr

    kind_l = kind.strip().lower()
    if kind_l == "dl":
        demand = _get_ts_any(outputs, ["demand_dl", "dl_demand", "demandDL", "is_dl_demand", "dl_active"])
        users = _get_ts_any(outputs, ["Ndl", "n_dl", "dl_users", "users_dl"])
        viol = _get_ts_any(outputs, ["dl_violation", "dl_viol", "dl_violation_ts"])
        active_bs = _get_ts_any(outputs, ["active_bs_dl", "bs_active_dl", "dl_bs_active_mask"])
    else:
        demand = _get_ts_any(outputs, ["demand_ul", "ul_demand", "demandUL", "is_ul_demand", "ul_active"])
        users = _get_ts_any(outputs, ["Nul", "n_ul", "ul_users", "users_ul"])
        viol = _get_ts_any(outputs, ["ul_violation", "ul_viol", "ul_violation_ts"])
        active_bs = _get_ts_any(outputs, ["active_bs_ul", "bs_active_ul", "ul_bs_active_mask"])

    if demand is not None:
        d = np.asarray(demand).astype(bool)
        if d.ndim == 2 and R2.ndim == 2:
            d = _ensure_time_first_2d(d, t)
            if d.shape == R2.shape:
                return d
            if d.T.shape == R2.shape:
                return d.T
        elif d.ndim == 1 and R2.ndim == 1 and d.shape == R2.shape:
            return d

    if users is not None:
        u = np.asarray(users, dtype=float)
        if u.ndim == 2 and R2.ndim == 2:
            u = _ensure_time_first_2d(u, t)
            if u.shape == R2.shape:
                return np.isfinite(u) & (u > 0)
            if u.T.shape == R2.shape:
                return np.isfinite(u.T) & (u.T > 0)
        elif u.ndim == 1 and R2.ndim == 1 and u.shape == R2.shape:
            return np.isfinite(u) & (u > 0)

    if viol is not None:
        v = np.asarray(viol, dtype=float)
        if v.ndim == 2 and R2.ndim == 2:
            v = _ensure_time_first_2d(v, t)
            if v.shape != R2.shape and v.T.shape == R2.shape:
                v = v.T
        elif v.ndim == 1 and R2.ndim == 1:
            pass
        else:
            v = None

        if v is not None and v.shape == R2.shape:
            base = (_finite_mask(v) & (v > 0.0)) | (_finite_mask(R2) & (R2 > 0.0))
            if active_bs is not None:
                ab = _broadcast_mask_to_shape(active_bs, R2, t)
                if ab is not None:
                    base = base & ab
            return base

    base = _finite_mask(R2) & (R2 > 0.0)
    if active_bs is not None:
        ab = _broadcast_mask_to_shape(active_bs, R2, t)
        if ab is not None:
            base = base & ab
    return base


# -------------------------
# QoS violations
# -------------------------
def compute_qos_violations(R: np.ndarray, R_min: float, active_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    QoS violation indicator for throughput.

    Returns:
      1.0 where (active & R < R_min)
      0.0 where (active & R >= R_min)
      0.0 where (~active)
      NaN where invalid entries in R
    """
    R = np.asarray(R, dtype=float)
    mask = _finite_mask(R)

    viol = np.full(R.shape, np.nan, dtype=float)
    viol[mask] = (R[mask] < float(R_min)).astype(float)

    if active_mask is not None:
        a = np.asarray(active_mask).astype(bool)
        try:
            viol = np.where(a, viol, 0.0)
        except Exception:
            pass

    return viol


def violation_rate(violations: np.ndarray, active_mask: Optional[np.ndarray] = None) -> float:
    v = np.asarray(violations, dtype=float)

    finite = _finite_mask(v)
    if active_mask is not None:
        a = np.asarray(active_mask).astype(bool)
        try:
            finite = finite & a
        except Exception:
            pass

    if not np.any(finite):
        return 0.0

    return float(np.mean(v[finite]))


def any_violation_rate_over_time(violations: np.ndarray, active_mask: Optional[np.ndarray] = None) -> float:
    v = np.asarray(violations, dtype=float)

    if v.size == 0:
        return 0.0

    if v.ndim == 1:
        finite = _finite_mask(v)
        if active_mask is not None:
            a = np.asarray(active_mask).astype(bool)
            try:
                finite = finite & a
            except Exception:
                pass
        if not np.any(finite):
            return 0.0
        return float(np.mean((v[finite] > 0.0).astype(float)))

    finite = _finite_mask(v)
    if active_mask is not None:
        a = np.asarray(active_mask).astype(bool)
        try:
            finite = finite & a
        except Exception:
            pass

    T = v.shape[0]
    any_v = np.zeros(T, dtype=float)
    valid_t = np.zeros(T, dtype=bool)

    for ti in range(T):
        ft = finite[ti]
        if np.any(ft):
            valid_t[ti] = True
            any_v[ti] = float(np.any(v[ti][ft] > 0.0))

    if not np.any(valid_t):
        return 0.0

    return float(np.mean(any_v[valid_t]))


# -------------------------
# Outage statistics
# -------------------------
def outage_stats(outage_proxy: np.ndarray) -> Dict[str, float]:
    """
    outage_proxy is a 1D time series in [0,1] (or close).

    Returns mean, max, p95, p99.
    """
    x = np.asarray(outage_proxy, dtype=float).reshape(-1)
    m = _finite_mask(x)
    if not np.any(m):
        return {"mean": float("nan"), "max": float("nan"), "p95": float("nan"), "p99": float("nan")}
    xs = x[m]
    return {
        "mean": float(np.mean(xs)),
        "max": float(np.max(xs)),
        "p95": float(np.quantile(xs, 0.95)),
        "p99": float(np.quantile(xs, 0.99)),
    }


# -------------------------
# New richer margin and distribution diagnostics
# -------------------------
def _rate_margin_profile(
    R: Optional[np.ndarray],
    R_min: float,
    *,
    t: Optional[np.ndarray],
    active_mask: Optional[np.ndarray] = None,
    users_mask: Optional[np.ndarray] = None,
    demand_mask: Optional[np.ndarray] = None,
    bs_active_mask: Optional[np.ndarray] = None,
    kind: str = "dl",
) -> Dict[str, Any]:
    """
    Produces:
      - instantaneous margin timeseries (mean over samples if 2D)
      - percentile margins (P1/P5/P50)
      - worst-user margin
      - conditional margins (users>0, demand>0, active BS)
      - decomposition counts (heuristic if reason arrays unavailable)
    """
    out: Dict[str, Any] = {
        "kind": str(kind),
        "R_min": float(R_min) if np.isfinite(R_min) else None,
    }
    if R is None or (not np.isfinite(R_min)):
        out["available"] = False
        return out

    X = np.asarray(R, dtype=float)
    if X.ndim == 2:
        X = _ensure_time_first_2d(X, t)
    margin = X - float(R_min)
    out["available"] = True

    m_active = _broadcast_mask_to_shape(active_mask, margin, t) if active_mask is not None else None
    m_users = _broadcast_mask_to_shape(users_mask, margin, t) if users_mask is not None else None
    m_demand = _broadcast_mask_to_shape(demand_mask, margin, t) if demand_mask is not None else None
    m_bs_active = _broadcast_mask_to_shape(bs_active_mask, margin, t) if bs_active_mask is not None else None

    if margin.ndim == 1:
        inst = margin
        worst = margin
    else:
        inst = np.nanmean(margin, axis=1)
        worst = np.nanmin(margin, axis=1)

    out["instantaneous_margin_mean_t_stats"] = {
        "mean": _safe_mean(inst),
        "std": _safe_std(inst),
        "min": _safe_min(inst),
        "max": _safe_max(inst),
        "p01": _safe_quantile(inst, 0.01),
        "p05": _safe_quantile(inst, 0.05),
        "p50": _safe_quantile(inst, 0.50),
    }
    out["worst_user_margin_t_stats"] = {
        "mean": _safe_mean(worst),
        "min": _safe_min(worst),
        "p01": _safe_quantile(worst, 0.01),
        "p05": _safe_quantile(worst, 0.05),
        "p50": _safe_quantile(worst, 0.50),
    }

    all_flat = _flatten_valid(margin)
    out["margin_percentiles_all_samples"] = {
        "p01": _safe_quantile(all_flat, 0.01),
        "p05": _safe_quantile(all_flat, 0.05),
        "p50": _safe_quantile(all_flat, 0.50),
        "mean": _safe_mean(all_flat),
        "std": _safe_std(all_flat),
        "min": _safe_min(all_flat),
        "max": _safe_max(all_flat),
    }

    def _cond_stats(name: str, mask: Optional[np.ndarray]) -> None:
        if mask is None:
            out[f"{name}_available"] = False
            return
        vals = _flatten_valid(margin, mask)
        out[f"{name}_available"] = True
        out[f"{name}_n"] = int(vals.size)
        out[f"{name}_stats"] = {
            "mean": _safe_mean(vals),
            "std": _safe_std(vals),
            "min": _safe_min(vals),
            "max": _safe_max(vals),
            "p01": _safe_quantile(vals, 0.01),
            "p05": _safe_quantile(vals, 0.05),
            "p50": _safe_quantile(vals, 0.50),
            "violation_rate": float(np.mean(vals < 0.0)) if vals.size > 0 else 0.0,
        }

    _cond_stats("conditional_active_service", m_active)
    _cond_stats("conditional_users_gt_0", m_users)
    _cond_stats("conditional_demand_gt_0", m_demand)
    _cond_stats("conditional_bs_active", m_bs_active)

    neg = np.isfinite(margin) & (margin < 0)
    total_neg = int(np.sum(neg))

    activation_limited = (
        neg & (m_bs_active == 0)
        if (m_bs_active is not None and np.asarray(m_bs_active).shape == margin.shape)
        else np.zeros_like(neg, dtype=bool)
    )
    no_demand = (
        neg & (m_demand == 0)
        if (m_demand is not None and np.asarray(m_demand).shape == margin.shape)
        else np.zeros_like(neg, dtype=bool)
    )

    classified = activation_limited | no_demand
    remainder = neg & (~classified)

    out["margin_decomposition"] = {
        "negative_margin_count_total": int(total_neg),
        "activation_limited_count": int(np.sum(activation_limited)),
        "energy_limited_count": None,
        "power_limited_count": None,
        "throughput_limited_count": int(np.sum(remainder)),
        "unclassified_negative_count": 0,
        "note": "Heuristic decomposition unless engine reason masks are provided.",
    }

    return out


def _distribution_conditioned(
    x: Optional[np.ndarray],
    *,
    t: Optional[np.ndarray],
    demand_mask: Optional[np.ndarray] = None,
    users_mask: Optional[np.ndarray] = None,
    active_bs_mask: Optional[np.ndarray] = None,
    name: str = "metric",
) -> Dict[str, Any]:
    """
    Returns descriptive stats for:
      - unconditional
      - conditional on demand > 0
      - conditional on users > 0
      - conditional on active BS
    """
    out: Dict[str, Any] = {"name": str(name), "available": x is not None}
    if x is None:
        return out

    X = np.asarray(x, dtype=float)
    if X.ndim == 2:
        X = _ensure_time_first_2d(X, t)

    dm = _broadcast_mask_to_shape(demand_mask, X, t) if demand_mask is not None else None
    um = _broadcast_mask_to_shape(users_mask, X, t) if users_mask is not None else None
    am = _broadcast_mask_to_shape(active_bs_mask, X, t) if active_bs_mask is not None else None

    def _stats(vals: np.ndarray) -> Dict[str, Any]:
        return {
            "n": int(vals.size),
            "mean": _safe_mean(vals),
            "std": _safe_std(vals),
            "se": _safe_se(vals),
            "min": _safe_min(vals),
            "max": _safe_max(vals),
            "p01": _safe_quantile(vals, 0.01),
            "p05": _safe_quantile(vals, 0.05),
            "p50": _safe_quantile(vals, 0.50),
            "p95": _safe_quantile(vals, 0.95),
            "p99": _safe_quantile(vals, 0.99),
            "zero_fraction": float(np.mean(vals == 0.0)) if vals.size > 0 else float("nan"),
        }

    vals_all = _flatten_valid(X)
    out["unconditional"] = _stats(vals_all)

    if dm is not None and np.asarray(dm).shape == X.shape:
        out["conditional_on_demand_gt_0"] = _stats(_flatten_valid(X, dm))
    else:
        out["conditional_on_demand_gt_0"] = None

    if um is not None and np.asarray(um).shape == X.shape:
        out["conditional_on_users_gt_0"] = _stats(_flatten_valid(X, um))
    else:
        out["conditional_on_users_gt_0"] = None

    if am is not None and np.asarray(am).shape == X.shape:
        out["conditional_on_active_bs"] = _stats(_flatten_valid(X, am))
    else:
        out["conditional_on_active_bs"] = None

    return out


# -------------------------
# Soft feasibility helper
# -------------------------
def compute_soft_feasibility(
    run_summary: RunSummary,
    cfg: SimConfig,
    dl_vrate_tol: float = 1e-3,
    ul_vrate_tol: float = 1e-2,
    outage_tol: float = 0.0,
    infeasible_frac_tol: float = 0.0,
    require_no_numerical_warning: bool = True,
) -> Dict[str, Any]:
    dl_tol = float(getattr(cfg, "dl_vrate_tol", dl_vrate_tol))
    ul_tol = float(getattr(cfg, "ul_vrate_tol", ul_vrate_tol))
    out_tol = float(getattr(cfg, "outage_tol", outage_tol))
    inf_tol = float(getattr(cfg, "infeasible_frac_tol", infeasible_frac_tol))

    zeta = _cfg_get_float(cfg, ["zeta"], default=0.10)

    rs_dl_v = _rs_get(run_summary, "dl_violation_rate", default=float("nan"))
    rs_ul_v = _rs_get(run_summary, "ul_violation_rate", default=float("nan"))
    rs_outage_mean = _rs_get(run_summary, "outage_mean", "avg_outage_proxy", default=float("nan"))
    rs_inf_frac = _rs_get(run_summary, "infeasible_fraction", default=float("nan"))
    rs_num_warn = _rs_get(run_summary, "numerical_warning", default=False)

    dl_ok = float(rs_dl_v) <= dl_tol
    ul_ok = float(rs_ul_v) <= ul_tol
    out_ok = float(rs_outage_mean) <= (float(zeta) + out_tol)

    inf_frac = float(rs_inf_frac) if np.isfinite(float(rs_inf_frac)) else 0.0
    infeasible_ok = inf_frac <= inf_tol

    num_ok = True
    if require_no_numerical_warning:
        num_ok = (not bool(rs_num_warn))

    feasible = bool(dl_ok and ul_ok and out_ok and infeasible_ok and num_ok)

    return {
        "feasible_soft": feasible,
        "dl_ok": bool(dl_ok),
        "ul_ok": bool(ul_ok),
        "outage_ok": bool(out_ok),
        "infeasible_ok": bool(infeasible_ok),
        "numerical_ok": bool(num_ok),
        "dl_vrate": float(rs_dl_v),
        "ul_vrate": float(rs_ul_v),
        "outage_mean": float(rs_outage_mean),
        "zeta": float(zeta),
        "dl_tol": float(dl_tol),
        "ul_tol": float(ul_tol),
        "out_tol": float(out_tol),
        "infeasible_frac": float(inf_frac),
        "infeasible_tol": float(inf_tol),
    }


# -------------------------
# Optimizer meta extraction
# -------------------------
def _extract_optimizer_summary(outputs: SimOutputs) -> Optional[Dict[str, Any]]:
    meta = getattr(outputs, "meta", None)
    if not isinstance(meta, dict):
        return None
    opt = meta.get("optimizer")
    if not isinstance(opt, dict):
        return None

    keep: Dict[str, Any] = {}
    for k in [
        "mode",
        "n_trials_requested",
        "n_trials_executed",
        "best_feasible",
        "best_score",
        "trials_file",
        "n_trials_saved",
        "best_feasible_found",
        "best_objective",
        "best_penalized",
        "selected",
        "selected_score",
        "selected_feasible",
        "n_trials",
    ]:
        if k in opt:
            keep[k] = opt.get(k)

    tr = opt.get("trials")
    if isinstance(tr, list):
        keep["n_trials_embedded"] = len(tr)

    return keep if keep else None


def _persist_optimizer_summary(outputs: SimOutputs) -> None:
    opt_summary = _extract_optimizer_summary(outputs)
    if opt_summary is None:
        return

    try:
        outputs.diagnostics["optimizer_summary_json"] = np.array([_json_safe_dumps(opt_summary)], dtype=object)
    except Exception:
        outputs.diagnostics["optimizer_summary_json"] = np.array([str(opt_summary)], dtype=object)


# -------------------------
# Constraint margins + penalty breakdown
# -------------------------
def _compute_constraint_margins(outputs: SimOutputs, cfg: SimConfig) -> Dict[str, Any]:
    """
    Compute "how far" constraints are violated (worst-case margins).
    Negative margin => violation.

    - dl_rate_margin_min = min (RDL - RDL_min) over active demand
    - ul_rate_margin_min = min (RUL - RUL_min) over active demand
    - outage_margin_mean = (zeta - mean_outage_metric)
    """
    t = _get_ts_any(outputs, ["t", "time", "T"])

    RDL = _get_ts_any(outputs, ["RDL", "r_dl", "R_dl"])
    RUL = _get_ts_any(outputs, ["RUL", "r_ul", "R_ul"])

    margins: Dict[str, Any] = {}

    rdl_min = _cfg_get_float(cfg, ["RDL_min", "r_dl_min", "R_dl_min"], default=float("nan"))
    rul_min = _cfg_get_float(cfg, ["RUL_min", "r_ul_min", "R_ul_min"], default=float("nan"))
    zeta = _cfg_get_float(cfg, ["zeta"], default=0.10)

    if RDL is not None and np.isfinite(rdl_min):
        RDL2 = _ensure_time_first_2d(np.asarray(RDL, dtype=float), t) if np.asarray(RDL).ndim == 2 else np.asarray(RDL, dtype=float)
        active_dl = _infer_active_mask(outputs, kind="dl", R=RDL2, t=t)
        active = _finite_mask(RDL2) & (active_dl.astype(bool) if active_dl is not None else True)
        if np.any(active):
            margin = RDL2[active] - float(rdl_min)
            margins["dl_rate_margin_min"] = float(np.min(margin))
            margins["dl_rate_margin_p05"] = float(np.quantile(margin, 0.05))
            margins["dl_rate_margin_p50"] = float(np.quantile(margin, 0.50))
        else:
            margins["dl_rate_margin_min"] = None
            margins["dl_rate_margin_p05"] = None
            margins["dl_rate_margin_p50"] = None
    else:
        margins["dl_rate_margin_min"] = None
        margins["dl_rate_margin_p05"] = None
        margins["dl_rate_margin_p50"] = None

    if RUL is not None and np.isfinite(rul_min):
        RUL2 = _ensure_time_first_2d(np.asarray(RUL, dtype=float), t) if np.asarray(RUL).ndim == 2 else np.asarray(RUL, dtype=float)
        active_ul = _infer_active_mask(outputs, kind="ul", R=RUL2, t=t)
        active = _finite_mask(RUL2) & (active_ul.astype(bool) if active_ul is not None else True)
        if np.any(active):
            margin = RUL2[active] - float(rul_min)
            margins["ul_rate_margin_min"] = float(np.min(margin))
            margins["ul_rate_margin_p05"] = float(np.quantile(margin, 0.05))
            margins["ul_rate_margin_p50"] = float(np.quantile(margin, 0.50))
        else:
            margins["ul_rate_margin_min"] = None
            margins["ul_rate_margin_p05"] = None
            margins["ul_rate_margin_p50"] = None
    else:
        margins["ul_rate_margin_min"] = None
        margins["ul_rate_margin_p05"] = None
        margins["ul_rate_margin_p50"] = None

    PD_est = _get_ts_any(outputs, ["PD_est", "pd_est", "PD"])
    if PD_est is not None:
        pd = np.asarray(PD_est, dtype=float).reshape(-1)
        pd_stats = outage_stats(pd)
        if np.isfinite(pd_stats["mean"]):
            margins["outage_metric_mean"] = float(pd_stats["mean"])
            margins["outage_margin_mean"] = float(zeta) - float(pd_stats["mean"])
            margins["outage_p95"] = float(pd_stats["p95"])
            margins["outage_p99"] = float(pd_stats["p99"])
        else:
            margins["outage_metric_mean"] = None
            margins["outage_margin_mean"] = None
            margins["outage_p95"] = None
            margins["outage_p99"] = None
        margins["outage_metric_source"] = "PD_est"
        return margins

    out_ul = _get_ts_any(outputs, ["outage_ul_energy", "outage_ul_energy_legacy", "outage_ul"])
    if out_ul is not None:
        ou = np.asarray(out_ul, dtype=float)
        if ou.ndim == 2:
            if t is not None:
                ou_tf = _ensure_time_first_2d(ou, np.asarray(t).reshape(-1))
            else:
                ou_tf = ou if ou.shape[0] >= ou.shape[1] else ou.T
            ou_1d = np.nanmean(ou_tf, axis=1)
        else:
            ou_1d = ou.reshape(-1)

        ou_stats = outage_stats(ou_1d)
        if np.isfinite(ou_stats["mean"]):
            margins["outage_metric_mean"] = float(ou_stats["mean"])
            margins["outage_margin_mean"] = float(zeta) - float(ou_stats["mean"])
            margins["outage_p95"] = float(ou_stats["p95"])
            margins["outage_p99"] = float(ou_stats["p99"])
        else:
            margins["outage_metric_mean"] = None
            margins["outage_margin_mean"] = None
            margins["outage_p95"] = None
            margins["outage_p99"] = None
        margins["outage_metric_source"] = "outage_ul_energy"
        return margins

    out_mean = _get_agg_any(outputs, ["outage_proxy_mean", "outage_mean"])
    if out_mean is not None and np.isfinite(_first_scalar(out_mean)):
        m = float(_first_scalar(out_mean))
        margins["outage_metric_mean"] = m
        margins["outage_margin_mean"] = float(zeta) - m
        margins["outage_p95"] = None
        margins["outage_p99"] = None
        margins["outage_metric_source"] = "aggregate_outage_mean"
        return margins

    margins["outage_metric_mean"] = None
    margins["outage_margin_mean"] = None
    margins["outage_p95"] = None
    margins["outage_p99"] = None
    margins["outage_metric_source"] = None
    return margins


def _extract_penalty_breakdown(outputs: SimOutputs) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in [
        "objective",
        "penalized",
        "penalty_total",
        "penalty_dl",
        "penalty_ul",
        "penalty_outage",
        "penalty_energy",
        "penalty_activation",
        "penalty_queue",
    ]:
        v = _get_diag(outputs, k)
        if v is None:
            continue
        out[k] = _first_scalar(v)
    return out


# -------------------------
# New: summary/diagnostics extraction blocks
# -------------------------
def _extract_activation_diagnostics(outputs: SimOutputs, t: Optional[np.ndarray]) -> Dict[str, Any]:
    diag: Dict[str, Any] = {}

    active_fraction_t = _get_ts_any(outputs, ["active_bs_fraction_t", "active_fraction_t", "active_base_station_fraction"])
    active_fraction_t = _align_ts_1d(active_fraction_t, t)

    num_active_macro_t = _get_ts_any(outputs, ["num_active_macro_t", "active_macro_count_t"])
    num_active_pico_t = _get_ts_any(outputs, ["num_active_pico_t", "active_pico_count_t"])

    if active_fraction_t is not None:
        a = np.asarray(active_fraction_t, dtype=float).reshape(-1)
        fin = np.isfinite(a)
        vals = a[fin]
        diag["active_fraction_mean"] = _safe_mean(vals)
        diag["active_fraction_std"] = _safe_std(vals)
        diag["active_fraction_min"] = _safe_min(vals)
        diag["active_fraction_max"] = _safe_max(vals)
        diag["active_fraction_unique_values"] = [float(v) for v in np.unique(vals)] if vals.size > 0 else []
        diag["active_fraction_n_unique"] = int(len(np.unique(vals))) if vals.size > 0 else 0
    else:
        diag["active_fraction_mean"] = None
        diag["active_fraction_std"] = None
        diag["active_fraction_min"] = None
        diag["active_fraction_max"] = None
        diag["active_fraction_unique_values"] = []
        diag["active_fraction_n_unique"] = 0

    if num_active_macro_t is not None:
        x = _align_ts_1d(num_active_macro_t, t)
        diag["num_active_macro_t_stats"] = {
            "mean": _safe_mean(x),
            "std": _safe_std(x),
            "min": _safe_min(x),
            "max": _safe_max(x),
        }

    if num_active_pico_t is not None:
        x = _align_ts_1d(num_active_pico_t, t)
        diag["num_active_pico_t_stats"] = {
            "mean": _safe_mean(x),
            "std": _safe_std(x),
            "min": _safe_min(x),
            "max": _safe_max(x),
        }

    sleep_to_wake = _get_agg_any(outputs, ["sleep_to_wake_events", "sleep_to_wake_count"])
    wake_to_sleep = _get_agg_any(outputs, ["wake_to_sleep_events", "wake_to_sleep_count"])
    if sleep_to_wake is not None:
        diag["sleep_to_wake_events"] = _first_scalar(sleep_to_wake)
    if wake_to_sleep is not None:
        diag["wake_to_sleep_events"] = _first_scalar(wake_to_sleep)

    return diag


def _extract_outage_diagnostics(outputs: SimOutputs, t: Optional[np.ndarray]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    PD_est = _get_ts_any(outputs, ["PD_est", "pd_est", "PD"])
    PD_est_1d = _align_ts_1d(PD_est, t)

    if PD_est_1d is not None:
        pd = np.asarray(PD_est_1d, dtype=float).reshape(-1)
        m = np.isfinite(pd)
        pdv = pd[m]
        out["pd_est_unique_values"] = [float(v) for v in np.unique(pdv)] if pdv.size > 0 else []
        out["pd_est_n_unique"] = int(len(np.unique(pdv))) if pdv.size > 0 else 0
        out["pd_est_stats"] = outage_stats(pdv)
        if pdv.size > 0 and np.all((pdv == 0) | (pdv == 1)):
            k = int(np.sum(pdv > 0.5))
            out["pd_est_rate_wilson_ci"] = _wilson_ci_for_rate(k, int(pdv.size))
        else:
            out["pd_est_mean_bootstrap_ci"] = bootstrap_ci(pdv, stat="mean", n_boot=300)
    else:
        out["pd_est_unique_values"] = []
        out["pd_est_n_unique"] = 0
        out["pd_est_stats"] = None

    outage_event_t = _get_ts_any(outputs, ["outage_event_t", "outage_any_t", "outage_flag_t"])
    outage_event_t = _align_ts_1d(outage_event_t, t)
    if outage_event_t is not None:
        oe = np.asarray(outage_event_t, dtype=float).reshape(-1)
        m = np.isfinite(oe)
        oe = oe[m]
        out["outage_event_count"] = int(np.sum(oe > 0.0))
        out["outage_event_fraction"] = float(np.mean(oe > 0.0)) if oe.size > 0 else 0.0
        out["outage_event_fraction_wilson_ci"] = _wilson_ci_for_rate(int(np.sum(oe > 0.0)), int(oe.size)) if oe.size > 0 else None
    else:
        out["outage_event_count"] = None
        out["outage_event_fraction"] = None

    outage_reason_t = _get_ts_any(outputs, ["outage_event_reason_t", "outage_reason_t"])
    if outage_reason_t is not None:
        try:
            rr = np.asarray(outage_reason_t)
            finite_vals = rr[np.isfinite(rr)] if np.issubdtype(rr.dtype, np.number) else rr.reshape(-1)
            uniq, cnt = np.unique(finite_vals, return_counts=True)
            out["outage_event_reason_counts"] = {str(k): int(v) for k, v in zip(uniq, cnt)}
        except Exception:
            out["outage_event_reason_counts"] = None

    return out


def _extract_constraint_binding_diagnostics(outputs: SimOutputs, t: Optional[np.ndarray]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    def add_frac(key_aliases: List[str], summary_key: str) -> None:
        x = _get_ts_any(outputs, key_aliases)
        x1 = _align_ts_1d(x, t)
        if x1 is None:
            out[summary_key] = None
            return
        arr = np.asarray(x1, dtype=float).reshape(-1)
        out[summary_key] = float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else None
        out[f"{summary_key}_std"] = float(np.nanstd(arr)) if np.any(np.isfinite(arr)) else None

    add_frac(["battery_empty_frac_t_mt", "mt_battery_empty_frac_t", "battery_empty_frac_t"], "energy_constraint_binding_rate_mt")
    add_frac(["battery_empty_frac_t_bs", "bs_battery_empty_frac_t"], "energy_constraint_binding_rate_bs")
    add_frac(["power_at_min_frac_t_bs", "bs_power_at_min_frac_t"], "power_clip_rate_bs_min")
    add_frac(["power_at_max_frac_t_bs", "bs_power_at_max_frac_t"], "power_clip_rate_bs_max")
    add_frac(["power_at_min_frac_t_mt", "mt_power_at_min_frac_t"], "power_clip_rate_mt_min")
    add_frac(["power_at_max_frac_t_mt", "mt_power_at_max_frac_t"], "power_clip_rate_mt_max")
    add_frac(["threshold_clipped_bs_frac_t"], "threshold_clipped_bs_rate")
    add_frac(["threshold_clipped_mt_frac_t"], "threshold_clipped_mt_rate")
    add_frac(["battery_full_frac_t_bs", "bs_battery_full_frac_t"], "battery_full_frac_bs")
    add_frac(["battery_full_frac_t_mt", "mt_battery_full_frac_t"], "battery_full_frac_mt")
    add_frac(["battery_empty_frac_t_bs", "bs_battery_empty_frac_t"], "battery_empty_frac_bs")
    add_frac(["battery_empty_frac_t_mt", "mt_battery_empty_frac_t", "battery_empty_frac_t"], "battery_empty_frac_mt")

    for key in [
        "mt_energy_clipped_high_count",
        "mt_energy_clipped_low_count",
        "bs_battery_clipped_high_count",
        "bs_battery_clipped_low_count",
    ]:
        v = _get_agg_any(outputs, [key])
        if v is not None:
            out[key] = _first_scalar(v)

    return out


def _extract_traffic_zero_fractions(outputs: SimOutputs, t: Optional[np.ndarray]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    n_dl = _get_ts_any(outputs, ["Ndl", "n_dl", "dl_users", "users_dl"])
    n_ul = _get_ts_any(outputs, ["Nul", "n_ul", "ul_users", "users_ul"])
    n_dl_1 = _align_ts_1d(n_dl, t)
    n_ul_1 = _align_ts_1d(n_ul, t)

    if n_dl_1 is not None:
        a = np.asarray(n_dl_1, dtype=float).reshape(-1)
        m = np.isfinite(a)
        out["zero_user_dl_fraction"] = float(np.mean(a[m] <= 0.0)) if np.any(m) else None
        out["dl_zero_user_fraction"] = out["zero_user_dl_fraction"]
    else:
        out["zero_user_dl_fraction"] = None
        out["dl_zero_user_fraction"] = None

    if n_ul_1 is not None:
        a = np.asarray(n_ul_1, dtype=float).reshape(-1)
        m = np.isfinite(a)
        out["zero_user_ul_fraction"] = float(np.mean(a[m] <= 0.0)) if np.any(m) else None
        out["ul_zero_user_fraction"] = out["zero_user_ul_fraction"]
    else:
        out["zero_user_ul_fraction"] = None
        out["ul_zero_user_fraction"] = None

    d_dl = _get_ts_any(outputs, ["demand_dl", "dl_demand"])
    d_ul = _get_ts_any(outputs, ["demand_ul", "ul_demand"])
    d_dl_1 = _align_ts_1d(d_dl, t)
    d_ul_1 = _align_ts_1d(d_ul, t)
    if d_dl_1 is not None:
        a = np.asarray(d_dl_1, dtype=float).reshape(-1)
        m = np.isfinite(a)
        out["zero_demand_dl_fraction"] = float(np.mean(a[m] <= 0.0)) if np.any(m) else None
    if d_ul_1 is not None:
        a = np.asarray(d_ul_1, dtype=float).reshape(-1)
        m = np.isfinite(a)
        out["zero_demand_ul_fraction"] = float(np.mean(a[m] <= 0.0)) if np.any(m) else None

    return out


def _persist_uncertainty_diagnostics(outputs: SimOutputs, cfg: SimConfig) -> None:
    """
    Add bootstrap CI / standard errors for key summary metrics and selected timeseries.
    """
    t = _get_ts_any(outputs, ["t", "time", "T"])
    cpt = _get_ts_any(outputs, ["cost_per_t", "cost_t", "cost_per_time_step"])
    cpt_1 = _align_ts_1d(cpt, t)

    pd = _get_ts_any(outputs, ["PD_est", "pd_est", "PD"])
    pd_1 = _align_ts_1d(pd, t)

    dl_any = _get_ts_any(outputs, ["dl_any_violation_t", "dl_any_v_t"])
    ul_any = _get_ts_any(outputs, ["ul_any_violation_t", "ul_any_v_t"])
    dl_any_1 = _align_ts_1d(dl_any, t)
    ul_any_1 = _align_ts_1d(ul_any, t)

    uncertainty: Dict[str, Any] = {}

    if cpt_1 is not None:
        x = np.asarray(cpt_1, dtype=float).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size > 0:
            uncertainty["cost_per_t"] = {
                "mean": float(np.mean(x)),
                "std": float(np.std(x)),
                "se": float(np.std(x, ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan"),
                "bootstrap_mean_ci": bootstrap_ci(x, stat="mean", n_boot=300),
            }

    if pd_1 is not None:
        x = np.asarray(pd_1, dtype=float).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size > 0:
            uncertainty["outage_estimate_t"] = {
                "mean": float(np.mean(x)),
                "std": float(np.std(x)),
                "se": float(np.std(x, ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan"),
                "bootstrap_mean_ci": bootstrap_ci(x, stat="mean", n_boot=300),
            }

    if dl_any_1 is not None:
        x = np.asarray(dl_any_1, dtype=float).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size > 0:
            k = int(np.sum(x > 0.0))
            uncertainty["dl_any_violation_t"] = {
                "rate": float(np.mean(x > 0.0)),
                "wilson_ci": _wilson_ci_for_rate(k, int(x.size)),
                "bootstrap_rate_ci": bootstrap_ci((x > 0.0).astype(float), stat="rate", n_boot=300),
            }

    if ul_any_1 is not None:
        x = np.asarray(ul_any_1, dtype=float).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size > 0:
            k = int(np.sum(x > 0.0))
            uncertainty["ul_any_violation_t"] = {
                "rate": float(np.mean(x > 0.0)),
                "wilson_ci": _wilson_ci_for_rate(k, int(x.size)),
                "bootstrap_rate_ci": bootstrap_ci((x > 0.0).astype(float), stat="rate", n_boot=300),
            }

    seed_scores = _get_diag_any(outputs, ["seed_sensitivity_scores", "multi_seed_objective_values"])
    if seed_scores is not None:
        x = np.asarray(seed_scores, dtype=float).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size > 0:
            uncertainty["seed_sensitivity_objective"] = {
                "n_seeds": int(x.size),
                "mean": float(np.mean(x)),
                "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
                "cv": float(np.std(x, ddof=1) / np.mean(x)) if (x.size > 1 and np.mean(x) != 0) else None,
                "min": float(np.min(x)),
                "max": float(np.max(x)),
                "bootstrap_mean_ci": bootstrap_ci(x, stat="mean", n_boot=300),
            }

    if uncertainty:
        outputs.diagnostics["uncertainty_summary_json"] = np.array([_json_safe_dumps(uncertainty)], dtype=object)


def _persist_distribution_and_margin_diagnostics(outputs: SimOutputs, cfg: SimConfig) -> None:
    """
    Implements requested metrics changes:
      A) split margin metrics
      B) condition distributions on traffic present/users/active BS
    """
    t = _get_ts_any(outputs, ["t", "time", "T"])

    RDL = _get_ts_any(outputs, ["RDL", "r_dl", "R_dl"])
    RUL = _get_ts_any(outputs, ["RUL", "r_ul", "R_ul"])

    n_dl = _get_ts_any(outputs, ["Ndl", "n_dl", "dl_users", "users_dl"])
    n_ul = _get_ts_any(outputs, ["Nul", "n_ul", "ul_users", "users_ul"])
    d_dl = _get_ts_any(outputs, ["demand_dl", "dl_demand"])
    d_ul = _get_ts_any(outputs, ["demand_ul", "ul_demand"])
    active_bs = _get_ts_any(outputs, ["active_bs_t", "active_base_station_fraction", "active_fraction_t"])
    active_bs_mask = None
    if active_bs is not None:
        active_bs_mask = np.asarray(active_bs, dtype=float) > 0.0

    rdl_min = _cfg_get_float(cfg, ["RDL_min", "r_dl_min", "R_dl_min"], default=float("nan"))
    rul_min = _cfg_get_float(cfg, ["RUL_min", "r_ul_min", "R_ul_min"], default=float("nan"))

    active_dl = _infer_active_mask(outputs, kind="dl", R=RDL, t=t) if RDL is not None else None
    active_ul = _infer_active_mask(outputs, kind="ul", R=RUL, t=t) if RUL is not None else None

    n_dl_mask = None
    n_ul_mask = None
    d_dl_mask = None
    d_ul_mask = None

    if RDL is not None and n_dl is not None:
        n_dl_arr = np.asarray(n_dl, dtype=float)
        if n_dl_arr.ndim == 2:
            n_dl_arr = _ensure_time_first_2d(n_dl_arr, t)
            n_dl_mask = n_dl_arr > 0
        else:
            n_dl_mask = (n_dl_arr > 0)
    if RUL is not None and n_ul is not None:
        n_ul_arr = np.asarray(n_ul, dtype=float)
        if n_ul_arr.ndim == 2:
            n_ul_arr = _ensure_time_first_2d(n_ul_arr, t)
            n_ul_mask = n_ul_arr > 0
        else:
            n_ul_mask = (n_ul_arr > 0)

    if RDL is not None and d_dl is not None:
        d_dl_arr = np.asarray(d_dl, dtype=float)
        if d_dl_arr.ndim == 2:
            d_dl_arr = _ensure_time_first_2d(d_dl_arr, t)
            d_dl_mask = d_dl_arr > 0
        else:
            d_dl_mask = (d_dl_arr > 0)
    if RUL is not None and d_ul is not None:
        d_ul_arr = np.asarray(d_ul, dtype=float)
        if d_ul_arr.ndim == 2:
            d_ul_arr = _ensure_time_first_2d(d_ul_arr, t)
            d_ul_mask = d_ul_arr > 0
        else:
            d_ul_mask = (d_ul_arr > 0)

    diag_dist: Dict[str, Any] = {}
    diag_margin: Dict[str, Any] = {}

    if RDL is not None:
        diag_dist["dl_throughput"] = _distribution_conditioned(
            RDL, t=t, demand_mask=d_dl_mask, users_mask=n_dl_mask, active_bs_mask=active_bs_mask, name="dl_throughput"
        )
        if np.isfinite(rdl_min):
            diag_margin["dl_margin"] = _rate_margin_profile(
                RDL, rdl_min, t=t, active_mask=active_dl, users_mask=n_dl_mask, demand_mask=d_dl_mask, bs_active_mask=active_bs_mask, kind="dl"
            )

    if RUL is not None:
        diag_dist["ul_throughput"] = _distribution_conditioned(
            RUL, t=t, demand_mask=d_ul_mask, users_mask=n_ul_mask, active_bs_mask=active_bs_mask, name="ul_throughput"
        )
        if np.isfinite(rul_min):
            diag_margin["ul_margin"] = _rate_margin_profile(
                RUL, rul_min, t=t, active_mask=active_ul, users_mask=n_ul_mask, demand_mask=d_ul_mask, bs_active_mask=active_bs_mask, kind="ul"
            )

    for key, name, dm, um in [
        ("dl_margin", "dl_margin_explicit", d_dl_mask, n_dl_mask),
        ("downlink_throughput_margin", "dl_margin_explicit_alt", d_dl_mask, n_dl_mask),
        ("ul_margin", "ul_margin_explicit", d_ul_mask, n_ul_mask),
        ("uplink_throughput_margin", "ul_margin_explicit_alt", d_ul_mask, n_ul_mask),
    ]:
        x = _get_ts_any(outputs, [key])
        if x is not None:
            diag_dist[name] = _distribution_conditioned(
                x, t=t, demand_mask=dm, users_mask=um, active_bs_mask=active_bs_mask, name=name
            )

    if diag_dist:
        outputs.diagnostics["conditional_distributions_json"] = np.array([_json_safe_dumps(diag_dist)], dtype=object)
    if diag_margin:
        outputs.diagnostics["margin_profiles_json"] = np.array([_json_safe_dumps(diag_margin)], dtype=object)


def _build_sanity_warnings(outputs: SimOutputs, cfg: SimConfig) -> Dict[str, Any]:
    """
    Metrics-layer sanity checks that fail loudly (warnings module + diagnostics).
    """
    t = _get_ts_any(outputs, ["t", "time", "T"])
    warns: List[str] = []

    PD_est = _get_ts_any(outputs, ["PD_est", "pd_est", "PD"])
    pd = _align_ts_1d(PD_est, t)
    dl_viol = _get_ts_any(outputs, ["dl_violation", "dl_viol", "dl_violation_ts"])
    ul_viol = _get_ts_any(outputs, ["ul_violation", "ul_viol", "ul_violation_ts"])

    any_viol_exists = False
    for v in [dl_viol, ul_viol]:
        if v is None:
            continue
        arr = np.asarray(v, dtype=float)
        if np.any(np.isfinite(arr) & (arr > 0.0)):
            any_viol_exists = True
            break

    if pd is not None:
        p = np.asarray(pd, dtype=float).reshape(-1)
        p = p[np.isfinite(p)]
        if p.size > 0 and np.all(np.abs(p) <= 1e-15) and any_viol_exists:
            msg = "Outage estimate is identically zero while DL/UL violations exist. Outage proxy may be disconnected from violation process."
            warns.append(msg)
            warnings.warn(msg)

    sleep_capable = _cfg_get_bool(cfg, ["sleep_capable", "enable_sleep", "allow_bs_sleep"], default=False)
    active_frac_t = _get_ts_any(outputs, ["active_bs_fraction_t", "active_fraction_t", "active_base_station_fraction"])
    active_frac_t = _align_ts_1d(active_frac_t, t)
    if active_frac_t is not None:
        a = np.asarray(active_frac_t, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size > 0 and np.all(np.abs(a - 1.0) <= 1e-15):
            msg = "Active base-station fraction is identically 1.0 for the whole run."
            if sleep_capable:
                msg += " In a sleep-capable scenario this indicates a likely degenerate activation model."
            warns.append(msg)
            warnings.warn(msg)

    for key in [
        "outage_margin_t",
        "dl_margin_t",
        "ul_margin_t",
        "downlink_throughput_margin",
        "uplink_throughput_margin",
    ]:
        x = _get_ts_any(outputs, [key])
        if x is None:
            continue
        arr = np.asarray(x, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size > 1:
            if float(np.nanmax(arr) - np.nanmin(arr)) <= 1e-12 * max(1.0, float(np.nanmax(np.abs(arr)))):
                msg = f"Metric '{key}' is effectively constant to machine precision."
                warns.append(msg)
                warnings.warn(msg)

    cost_t = _get_ts_any(outputs, ["cost_per_t", "cost_t", "cost_per_time_step"])
    c = _align_ts_1d(cost_t, t)
    if c is not None:
        c = np.asarray(c, dtype=float).reshape(-1)
        c = c[np.isfinite(c)]
        cost_varies = (c.size > 1) and (float(np.max(c) - np.min(c)) > 1e-12)
        if cost_varies:
            control_candidates = [
                _align_ts_1d(_get_ts_any(outputs, ["active_bs_fraction_t", "active_fraction_t", "active_base_station_fraction"]), t),
                _align_ts_1d(_get_ts_any(outputs, ["PD_est", "pd_est", "PD"]), t),
                _align_ts_1d(_get_ts_any(outputs, ["P_BS_t", "base_station_transmit_power_t", "pbs_t"]), t),
                _align_ts_1d(_get_ts_any(outputs, ["P_MT_t", "mobile_terminal_transmit_power_t", "pmt_t"]), t),
            ]
            all_constant = True
            any_present = False
            for cc in control_candidates:
                if cc is None:
                    continue
                aa = np.asarray(cc, dtype=float).reshape(-1)
                aa = aa[np.isfinite(aa)]
                if aa.size == 0:
                    continue
                any_present = True
                span = float(np.max(aa) - np.min(aa))
                if span > 1e-12 * max(1.0, float(np.max(np.abs(aa)))):
                    all_constant = False
                    break
            if any_present and all_constant:
                msg = "Cost varies over time while all detected control/state metrics are constant. This suggests hidden randomness or missing logged controls."
                warns.append(msg)
                warnings.warn(msg)

    zeta = _cfg_get_float(cfg, ["zeta"], default=0.10)
    if pd is not None:
        p = np.asarray(pd, dtype=float).reshape(-1)
        p = p[np.isfinite(p)]
        if p.size > 0 and float(np.max(np.abs(p))) <= 1e-15 and not any_viol_exists:
            msg = f"Outage estimate is identically zero and no recorded DL/UL violations. If this persists across sweeps, outage constraints may be non-binding (zeta={zeta})."
            warns.append(msg)
            warnings.warn(msg)

    return {
        "warning_count": int(len(warns)),
        "warnings": warns,
    }


# -------------------------
# Main summary builder
# -------------------------
def summarize_run(outputs: SimOutputs, cfg: SimConfig) -> RunSummary:
    t = _get_ts_any(outputs, ["t", "time", "T"])
    t_arr = np.asarray(t).reshape(-1) if t is not None else None

    RDL = _get_ts_any(outputs, ["RDL", "r_dl", "R_dl"])
    RUL = _get_ts_any(outputs, ["RUL", "r_ul", "R_ul"])

    RDL_min = _cfg_get_float(cfg, ["RDL_min", "r_dl_min", "R_dl_min"], default=0.0)
    RUL_min = _cfg_get_float(cfg, ["RUL_min", "r_ul_min", "R_ul_min"], default=0.0)
    zeta = _cfg_get_float(cfg, ["zeta"], default=0.10)

    active_dl = _infer_active_mask(outputs, kind="dl", R=RDL, t=t_arr) if RDL is not None else None
    active_ul = _infer_active_mask(outputs, kind="ul", R=RUL, t=t_arr) if RUL is not None else None

    dl_violation_rate = 0.0
    ul_violation_rate = 0.0
    dl_viol = None
    ul_viol = None

    if RDL is not None:
        rdl_arr = np.asarray(RDL, dtype=float)
        if rdl_arr.ndim == 2:
            rdl_arr = _ensure_time_first_2d(rdl_arr, t_arr)
            if active_dl is not None and np.asarray(active_dl).shape != rdl_arr.shape:
                active_dl = _broadcast_mask_to_shape(active_dl, rdl_arr, t_arr)
        dl_viol = compute_qos_violations(rdl_arr, RDL_min, active_mask=active_dl)
        dl_violation_rate = violation_rate(dl_viol, active_mask=active_dl)
        outputs.timeseries.setdefault("dl_violation", dl_viol)

    if RUL is not None:
        rul_arr = np.asarray(RUL, dtype=float)
        if rul_arr.ndim == 2:
            rul_arr = _ensure_time_first_2d(rul_arr, t_arr)
            if active_ul is not None and np.asarray(active_ul).shape != rul_arr.shape:
                active_ul = _broadcast_mask_to_shape(active_ul, rul_arr, t_arr)
        ul_viol = compute_qos_violations(rul_arr, RUL_min, active_mask=active_ul)
        ul_violation_rate = violation_rate(ul_viol, active_mask=active_ul)
        outputs.timeseries.setdefault("ul_violation", ul_viol)

    if dl_viol is not None:
        if dl_viol.ndim == 2:
            finite = np.isfinite(dl_viol)
            if active_dl is not None and np.asarray(active_dl).shape == dl_viol.shape:
                finite = finite & np.asarray(active_dl).astype(bool)
            dl_any_t = np.zeros(dl_viol.shape[0], dtype=float)
            valid_t = np.zeros(dl_viol.shape[0], dtype=bool)
            for i in range(dl_viol.shape[0]):
                if np.any(finite[i]):
                    valid_t[i] = True
                    dl_any_t[i] = float(np.any(dl_viol[i][finite[i]] > 0.0))
            outputs.timeseries.setdefault("dl_any_violation_t", dl_any_t)
        else:
            outputs.timeseries.setdefault("dl_any_violation_t", (np.asarray(dl_viol, dtype=float) > 0.0).astype(float))

    if ul_viol is not None:
        if ul_viol.ndim == 2:
            finite = np.isfinite(ul_viol)
            if active_ul is not None and np.asarray(active_ul).shape == ul_viol.shape:
                finite = finite & np.asarray(active_ul).astype(bool)
            ul_any_t = np.zeros(ul_viol.shape[0], dtype=float)
            valid_t = np.zeros(ul_viol.shape[0], dtype=bool)
            for i in range(ul_viol.shape[0]):
                if np.any(finite[i]):
                    valid_t[i] = True
                    ul_any_t[i] = float(np.any(ul_viol[i][finite[i]] > 0.0))
            outputs.timeseries.setdefault("ul_any_violation_t", ul_any_t)
        else:
            outputs.timeseries.setdefault("ul_any_violation_t", (np.asarray(ul_viol, dtype=float) > 0.0).astype(float))

    infeasible_t = _get_ts_any(outputs, ["infeasible_t", "is_infeasible_t", "infeasible_flag_t"])
    infeasible_fraction = 0.0
    if infeasible_t is not None:
        inf_arr = _align_ts_1d(infeasible_t, t_arr)
        if inf_arr is not None:
            x = np.asarray(inf_arr, dtype=float).reshape(-1)
            m = np.isfinite(x)
            if np.any(m):
                infeasible_fraction = float(np.mean(x[m] > 0.0))

    invalid_counts: Dict[str, int] = {}
    for k, v in outputs.timeseries.items():
        try:
            arr = np.asarray(v, dtype=float)
            n_bad = int(np.sum(~np.isfinite(arr)))
            if n_bad > 0:
                invalid_counts[k] = n_bad
        except Exception:
            continue
    numerical_warning = len(invalid_counts) > 0

    PD_est = _get_ts_any(outputs, ["PD_est", "pd_est", "PD"])
    if PD_est is not None:
        pd = _align_ts_1d(PD_est, t_arr)
        outage_mean = outage_stats(pd)["mean"] if pd is not None else float("nan")
    else:
        out_ul = _get_ts_any(outputs, ["outage_ul_energy", "outage_ul"])
        if out_ul is not None:
            out_1d = _align_ts_1d(out_ul, t_arr)
            outage_mean = outage_stats(out_1d)["mean"] if out_1d is not None else float("nan")
        else:
            outage_mean = _first_scalar(_get_agg_any(outputs, ["outage_proxy_mean", "outage_mean"]))

    if not np.isfinite(outage_mean):
        outage_mean = 0.0

    total_cost = _first_scalar(_get_agg_any(outputs, ["total_cost", "J_total", "cost_total"]))
    if not np.isfinite(total_cost):
        cpt = _align_ts_1d(_get_ts_any(outputs, ["cost_per_t", "cost_t", "cost_per_time_step"]), t_arr)
        total_cost = _safe_sum(cpt) if cpt is not None else float("nan")

    objective_value = _first_scalar(_get_agg_any(outputs, ["objective", "objective_value", "J"]))
    if not np.isfinite(objective_value):
        objective_value = total_cost if np.isfinite(total_cost) else 0.0

    penalty_lambda = _first_scalar(_get_agg_any(outputs, ["lambda_penalty", "penalty_lambda", "lambda"]))
    if not np.isfinite(penalty_lambda):
        penalty_lambda = 0.0

    # Pull penalty breakdown before building RunSummary so new schema fields can be populated
    penalty_breakdown = _extract_penalty_breakdown(outputs)

    summary = _build_run_summary_compatible(
        objective_value=float(objective_value),
        total_cost=float(total_cost) if np.isfinite(total_cost) else float(objective_value),
        outage_mean=float(outage_mean),
        dl_violation_rate=float(dl_violation_rate),
        ul_violation_rate=float(ul_violation_rate),
        infeasible_fraction=float(infeasible_fraction),
        numerical_warning=bool(numerical_warning),
        penalty_lambda=float(penalty_lambda),
        zeta=float(zeta),
        penalty_breakdown=penalty_breakdown if penalty_breakdown else None,
    )

    if invalid_counts:
        outputs.diagnostics["invalid_counts_json"] = np.array([_json_safe_dumps(invalid_counts)], dtype=object)

    outputs.diagnostics["constraint_margins_json"] = np.array([_json_safe_dumps(_compute_constraint_margins(outputs, cfg))], dtype=object)

    if penalty_breakdown:
        outputs.diagnostics["penalty_breakdown_json"] = np.array([_json_safe_dumps(penalty_breakdown)], dtype=object)

    _persist_optimizer_summary(outputs)

    activation_diag = _extract_activation_diagnostics(outputs, t_arr)
    outage_diag = _extract_outage_diagnostics(outputs, t_arr)
    traffic_diag = _extract_traffic_zero_fractions(outputs, t_arr)
    binding_diag = _extract_constraint_binding_diagnostics(outputs, t_arr)

    outputs.diagnostics["activation_diagnostics_json"] = np.array([_json_safe_dumps(activation_diag)], dtype=object)
    outputs.diagnostics["outage_diagnostics_json"] = np.array([_json_safe_dumps(outage_diag)], dtype=object)
    outputs.diagnostics["traffic_diagnostics_json"] = np.array([_json_safe_dumps(traffic_diag)], dtype=object)
    outputs.diagnostics["binding_diagnostics_json"] = np.array([_json_safe_dumps(binding_diag)], dtype=object)

    _persist_distribution_and_margin_diagnostics(outputs, cfg)
    _persist_uncertainty_diagnostics(outputs, cfg)

    sanity = _build_sanity_warnings(outputs, cfg)
    outputs.diagnostics["sanity_warnings_json"] = np.array([_json_safe_dumps(sanity)], dtype=object)

    return summary


# -------------------------
# Summary JSON serializer
# -------------------------
def to_summary_dict(run_summary: RunSummary, outputs: Optional[SimOutputs] = None, cfg: Optional[SimConfig] = None) -> Dict[str, Any]:
    """
    Convert RunSummary to serializable dict and enrich with metrics diagnostics if outputs available.

    Backward and forward compatible across old/new RunSummary schemas.
    """
    obj = _rs_get(run_summary, "objective", "objective_value", default=float("nan"))
    total_cost = _rs_get(run_summary, "total_cost", default=float("nan"))
    out_mean = _rs_get(run_summary, "outage_mean", "avg_outage_proxy", default=float("nan"))

    dl_v = _rs_get(run_summary, "dl_violation_rate", default=float("nan"))
    ul_v = _rs_get(run_summary, "ul_violation_rate", default=float("nan"))
    inf_frac = _rs_get(run_summary, "infeasible_fraction", default=float("nan"))
    num_warn = _rs_get(run_summary, "numerical_warning", default=False)
    pen_lambda = _rs_get(run_summary, "penalty_lambda", default=0.0)

    penalized = _rs_get(run_summary, "penalized", default=None)
    feasible = _rs_get(run_summary, "feasible", default=None)
    pen_total = _rs_get(run_summary, "penalty_total", default=None)
    out_excess = _rs_get(run_summary, "outage_excess", default=None)

    d: Dict[str, Any] = {
        "objective": float(obj) if np.isfinite(float(obj)) else None,
        "objective_value": float(obj) if np.isfinite(float(obj)) else None,
        "total_cost": float(total_cost) if np.isfinite(float(total_cost)) else None,
        "outage_mean": float(out_mean) if np.isfinite(float(out_mean)) else None,
        "avg_outage_proxy": float(out_mean) if np.isfinite(float(out_mean)) else None,
        "dl_violation_rate": float(dl_v) if np.isfinite(float(dl_v)) else None,
        "ul_violation_rate": float(ul_v) if np.isfinite(float(ul_v)) else None,
        "infeasible_fraction": float(inf_frac) if np.isfinite(float(inf_frac)) else None,
        "numerical_warning": bool(num_warn),
        "penalty_lambda": float(pen_lambda) if np.isfinite(float(pen_lambda)) else 0.0,
    }

    if penalized is not None:
        try:
            d["penalized"] = float(penalized)
        except Exception:
            d["penalized"] = penalized
    if feasible is not None:
        d["feasible"] = bool(feasible)
    if pen_total is not None:
        try:
            d["penalty_total"] = float(pen_total)
        except Exception:
            d["penalty_total"] = pen_total
    if out_excess is not None:
        try:
            d["outage_excess"] = float(out_excess)
        except Exception:
            d["outage_excess"] = out_excess

    for k in ["penalty_dl", "penalty_ul", "penalty_outage", "penalty_energy", "penalty_activation", "penalty_queue"]:
        v = _rs_get(run_summary, k, default=None)
        if v is not None:
            try:
                d[k] = float(v)
            except Exception:
                d[k] = v

    if cfg is not None:
        try:
            d["soft_feasibility"] = compute_soft_feasibility(run_summary, cfg)
        except Exception as e:
            d["soft_feasibility_error"] = str(e)

    if outputs is None:
        return d

    t = _get_ts_any(outputs, ["t", "time", "T"])

    def _load_json_diag(key: str) -> Optional[Dict[str, Any]]:
        arr = _get_diag(outputs, key)
        if arr is None:
            return None
        try:
            raw = np.asarray(arr).ravel()[0]
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8")
            return json.loads(str(raw))
        except Exception:
            return None

    activation_diag = _load_json_diag("activation_diagnostics_json") or {}
    outage_diag = _load_json_diag("outage_diagnostics_json") or {}
    traffic_diag = _load_json_diag("traffic_diagnostics_json") or {}
    binding_diag = _load_json_diag("binding_diagnostics_json") or {}
    sanity_diag = _load_json_diag("sanity_warnings_json") or {}

    d["active_fraction_mean"] = activation_diag.get("active_fraction_mean")
    d["active_fraction_std"] = activation_diag.get("active_fraction_std")
    d["active_fraction_unique_values"] = activation_diag.get("active_fraction_unique_values", [])
    d["pd_est_unique_values"] = outage_diag.get("pd_est_unique_values", [])

    dl_viol = _get_ts_any(outputs, ["dl_violation", "dl_viol", "dl_violation_ts"])
    ul_viol = _get_ts_any(outputs, ["ul_violation", "ul_viol", "ul_violation_ts"])

    if dl_viol is not None:
        arr = np.asarray(dl_viol, dtype=float)
        d["dl_violation_count"] = int(np.sum(np.isfinite(arr) & (arr > 0.0)))
    else:
        d["dl_violation_count"] = None

    if ul_viol is not None:
        arr = np.asarray(ul_viol, dtype=float)
        d["ul_violation_count"] = int(np.sum(np.isfinite(arr) & (arr > 0.0)))
    else:
        d["ul_violation_count"] = None

    d["outage_event_count"] = outage_diag.get("outage_event_count")

    d["zero_user_dl_fraction"] = traffic_diag.get("zero_user_dl_fraction")
    d["zero_user_ul_fraction"] = traffic_diag.get("zero_user_ul_fraction")

    d["energy_constraint_binding_rate_mt"] = binding_diag.get("energy_constraint_binding_rate_mt")
    d["energy_constraint_binding_rate_bs"] = binding_diag.get("energy_constraint_binding_rate_bs")
    d["power_clip_rate_bs_min"] = binding_diag.get("power_clip_rate_bs_min")
    d["power_clip_rate_bs_max"] = binding_diag.get("power_clip_rate_bs_max")
    d["power_clip_rate_mt_min"] = binding_diag.get("power_clip_rate_mt_min")
    d["power_clip_rate_mt_max"] = binding_diag.get("power_clip_rate_mt_max")

    d["sanity_warning_count"] = sanity_diag.get("warning_count", 0)
    d["sanity_warnings"] = sanity_diag.get("warnings", [])

    cm = _load_json_diag("constraint_margins_json")
    if cm is not None:
        d["constraint_margins"] = cm

    pb = _load_json_diag("penalty_breakdown_json")
    if pb is not None:
        d["penalty_breakdown"] = pb

    uq = _load_json_diag("uncertainty_summary_json")
    if uq is not None:
        d["uncertainty"] = uq

    cdist = _load_json_diag("conditional_distributions_json")
    if cdist is not None:
        d["conditional_distributions"] = cdist
    mp = _load_json_diag("margin_profiles_json")
    if mp is not None:
        d["margin_profiles"] = mp

    opt = _load_json_diag("optimizer_summary_json")
    if opt is not None:
        d["optimizer"] = opt

    if t is not None:
        try:
            d["n_time_steps"] = int(np.asarray(t).reshape(-1).size)
        except Exception:
            pass

    return d


def save_summary_json(path: str, run_summary: RunSummary, outputs: Optional[SimOutputs] = None, cfg: Optional[SimConfig] = None) -> None:
    data = to_summary_dict(run_summary, outputs=outputs, cfg=cfg)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True)


def save_run_diagnostics_json(path: str, outputs: SimOutputs, cfg: Optional[SimConfig] = None) -> None:
    """
    Explicit diagnostics artifact requested for thesis-grade runs.
    Aggregates all JSON diagnostics blobs and selected scalar summaries into a single file.
    """
    payload: Dict[str, Any] = {
        "diagnostics_keys": sorted(list(outputs.diagnostics.keys())),
        "timeseries_keys": sorted(list(outputs.timeseries.keys())),
        "aggregate_keys": sorted(list(outputs.aggregates.keys())),
    }

    for k in sorted(outputs.diagnostics.keys()):
        v = outputs.diagnostics.get(k)
        if v is None:
            payload[k] = None
            continue
        try:
            raw = np.asarray(v).ravel()[0]
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8")
            txt = str(raw)
            try:
                payload[k] = json.loads(txt)
            except Exception:
                payload[k] = txt
        except Exception:
            payload[k] = str(v)

    t = _get_ts_any(outputs, ["t", "time", "T"])
    for k in [
        "active_bs_fraction_t",
        "active_fraction_t",
        "PD_est",
        "pd_est",
        "cost_per_t",
        "cost_t",
        "cost_per_time_step",
        "dl_any_violation_t",
        "ul_any_violation_t",
    ]:
        x = _get_ts_any(outputs, [k])
        x1 = _align_ts_1d(x, t)
        if x1 is None:
            continue
        arr = np.asarray(x1, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        payload.setdefault("timeseries_scalar_snapshots", {})[k] = {
            "n": int(arr.size),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "unique_values_sample": [float(v) for v in np.unique(arr)[:20]],
            "n_unique": int(np.unique(arr).size),
        }

    if cfg is not None:
        payload["config_excerpt"] = {}
        for name in [
            "RDL_min", "RUL_min", "zeta",
            "sleep_capable", "enable_sleep", "allow_bs_sleep",
            "dl_vrate_tol", "ul_vrate_tol", "outage_tol", "infeasible_frac_tol"
        ]:
            if hasattr(cfg, name):
                try:
                    payload["config_excerpt"][name] = getattr(cfg, name)
                except Exception:
                    payload["config_excerpt"][name] = str(getattr(cfg, name))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)


def compute_run_summary(outputs: SimOutputs, cfg: SimConfig) -> RunSummary:
    """
    Backward-compatible alias for older callers (e.g., UI code).
    """
    return summarize_run(outputs, cfg)
