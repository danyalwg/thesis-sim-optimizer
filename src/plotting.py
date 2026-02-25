from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Callable, Iterable, Set
import json
import math
import datetime as _dt

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from models import RunBundle


# ============================================================
# Safe plotting backend helpers (Qt-safe, no pyplot)
# ============================================================

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _new_fig(size: Tuple[float, float] = (8.8, 4.8)) -> Tuple[Figure, Any]:
    fig = Figure(figsize=size)
    ax = fig.add_subplot(111)
    return fig, ax


def _save_figure(fig: Figure, out_png: Path, export_svg: bool) -> List[str]:
    _ = FigureCanvas(fig)
    _ensure_dir(out_png.parent)
    paths: List[str] = []

    # Extra breathing room to avoid clipped titles/labels
    try:
        fig.subplots_adjust(left=0.11, right=0.98, top=0.88, bottom=0.14)
    except Exception:
        pass

    fig.savefig(out_png, dpi=150)
    paths.append(str(out_png))

    if export_svg:
        out_svg = out_png.with_suffix(".svg")
        fig.savefig(out_svg)
        paths.append(str(out_svg))

    fig.clf()
    return paths


# ============================================================
# Data extraction and shape normalization
# ============================================================

def _asarray(x: Any) -> np.ndarray:
    return np.asarray(x)


def _safe_np_array(v: Any) -> Optional[np.ndarray]:
    if v is None:
        return None
    try:
        return np.asarray(v)
    except Exception:
        return None


def _outputs_ts(run: RunBundle) -> Dict[str, Any]:
    return getattr(run.outputs, "timeseries", {}) or {}


def _cfg(run: RunBundle) -> Any:
    return run.config


def _cfg_float(run: RunBundle, key: str, default: float) -> float:
    try:
        return float(getattr(run.config, key, default))
    except Exception:
        return float(default)


def _cfg_str(run: RunBundle, key: str, default: str) -> str:
    try:
        return str(getattr(run.config, key, default))
    except Exception:
        return default


def _t(run: RunBundle) -> np.ndarray:
    ts = _outputs_ts(run)
    t = ts.get("t", None)
    if t is None:
        # fallback from any 1D series length
        for k, v in ts.items():
            a = _safe_np_array(v)
            if a is not None and a.ndim == 1 and a.size > 1:
                return np.arange(a.size, dtype=float)
        return np.arange(1, dtype=float)
    arr = np.asarray(t, dtype=float).reshape(-1)
    if arr.size == 0:
        return np.arange(1, dtype=float)
    return arr


def _get_any(ts: Dict[str, Any], keys: Iterable[str]) -> Optional[np.ndarray]:
    for k in keys:
        if k in ts:
            arr = _safe_np_array(ts[k])
            if arr is not None:
                return arr
    return None


def _ensure_time_first_2d(arr: np.ndarray, t: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim != 2:
        return arr
    T = int(t.size)
    if arr.shape[0] == T:
        return arr
    if arr.shape[1] == T:
        return arr.T
    return arr


def _series_time(arr: np.ndarray, t: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.reshape(-1)
    if arr.ndim == 2:
        arr_tf = _ensure_time_first_2d(arr, t)
        if arr_tf.ndim == 2 and arr_tf.shape[0] == t.size:
            return np.nanmean(arr_tf, axis=1)
    return np.asarray([])


def _macro_series(arr: np.ndarray, t: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.reshape(-1)
    arr_tf = _ensure_time_first_2d(arr, t)
    if arr_tf.ndim == 2 and arr_tf.shape[1] >= 1:
        return arr_tf[:, 0]
    return np.asarray([])


def _pico_mean_series(arr: np.ndarray, t: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.reshape(-1)
    arr_tf = _ensure_time_first_2d(arr, t)
    if arr_tf.ndim == 2:
        if arr_tf.shape[1] <= 1:
            return arr_tf[:, 0]
        return np.nanmean(arr_tf[:, 1:], axis=1)
    return np.asarray([])


def _flatten(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr).reshape(-1)
    m = np.isfinite(a)
    return a[m]


def _flatten_2d_timefirst(arr: np.ndarray, t: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = _ensure_time_first_2d(a, t)
    return _flatten(a)


def _active_fraction_series(ts: Dict[str, Any], t: np.ndarray) -> Optional[np.ndarray]:
    active = _get_any(ts, ["active"])
    if active is None:
        return None
    a = np.asarray(active)
    if a.ndim == 1:
        return a.astype(float)
    a = _ensure_time_first_2d(a, t)
    if a.ndim != 2:
        return None
    return np.nanmean(a.astype(float), axis=1)


def _infeasible_any_series(ts: Dict[str, Any], t: np.ndarray) -> Optional[np.ndarray]:
    a = _get_any(ts, ["infeasible_any_t"])
    if a is None:
        return None
    v = np.asarray(a, dtype=float).reshape(-1)
    if v.size == t.size:
        return v
    return None


# ============================================================
# Plot style modes and diagnostics flags
# ============================================================

def _map_plot_profile_to_mode(plot_profile: str) -> str:
    p = (plot_profile or "thesis").strip().lower()
    if p in {"minimal", "thesis"}:
        return "thesis_clean"
    if p == "debug":
        return "debug_diagnostics"
    if p == "exhaustive":
        return "distribution_analysis"
    return "thesis_clean"


def _plot_mode(run: RunBundle) -> str:
    return _map_plot_profile_to_mode(_cfg_str(run, "plot_profile", "thesis"))


def _annotation_mode(run: RunBundle) -> str:
    s = _cfg_str(run, "plot_annotations", "thresholds").strip().lower()
    if s not in {"none", "peaks", "thresholds", "all"}:
        return "thresholds"
    return s


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size == 0:
        return x
    w = int(max(1, min(w, x.size)))
    out = np.full_like(x, np.nan, dtype=float)
    csum = np.cumsum(np.where(np.isfinite(x), x, 0.0))
    cnt = np.cumsum(np.isfinite(x).astype(int))
    for i in range(x.size):
        j0 = max(0, i - w + 1)
        s = csum[i] - (csum[j0 - 1] if j0 > 0 else 0.0)
        c = cnt[i] - (cnt[j0 - 1] if j0 > 0 else 0)
        out[i] = s / c if c > 0 else np.nan
    return out


def _degeneracy_flags(run: RunBundle, ts: Dict[str, Any], t: np.ndarray) -> List[str]:
    flags: List[str] = []

    af = _active_fraction_series(ts, t)
    if af is not None and af.size > 0:
        finite = af[np.isfinite(af)]
        if finite.size > 0:
            if np.nanmax(finite) - np.nanmin(finite) <= 1e-12:
                flags.append(f"active_fraction constant={float(np.nanmean(finite)):.3g}")
            if np.all(np.abs(finite - 1.0) <= 1e-12):
                flags.append("active_fraction constant=1.0")

    pd = _get_any(ts, ["PD_est", "PD_est_ewma_t", "PD_est_empirical_t", "PD_est_window_t"])
    if pd is not None:
        p = np.asarray(pd, dtype=float).reshape(-1)
        p = p[np.isfinite(p)]
        if p.size > 0 and (np.nanmax(p) - np.nanmin(p) <= 1e-12):
            flags.append(f"outage_estimate constant={float(np.nanmean(p)):.3g}")

    # Zero-dominance in throughput due to no-demand intervals
    for key, label in [("RDL", "DL throughput"), ("RUL", "UL throughput")]:
        arr = _get_any(ts, [key, key.lower()])
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if a.ndim == 2:
            zfrac = float(np.mean(np.isfinite(a) & (np.abs(a) <= 1e-15)))
            if zfrac >= 0.95:
                flags.append(f"{label}: >=95% zeros (possibly no-demand dominated)")
        elif a.ndim == 1:
            zfrac = float(np.mean(np.isfinite(a) & (np.abs(a) <= 1e-15)))
            if zfrac >= 0.95:
                flags.append(f"{label}: >=95% zeros")

    return flags[:4]


def _subtitle_with_flags(run: RunBundle, ts: Dict[str, Any], t: np.ndarray, extra: Optional[str] = None) -> str:
    flags = _degeneracy_flags(run, ts, t)
    parts: List[str] = []
    if extra:
        parts.append(extra)
    if flags:
        parts.append("Degeneracy flags: " + " | ".join(flags))
    return "\n".join(parts) if parts else ""


# ============================================================
# Generic plotting primitives
# ============================================================

def _style_axes(ax: Any, title: str, xlabel: str, ylabel: str, subtitle: str = "") -> None:
    if subtitle:
        ax.set_title(f"{title}\n{subtitle}", fontsize=10)
    else:
        ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def _shade_infeasible(ax: Any, t: np.ndarray, infeasible_any_t: Optional[np.ndarray]) -> None:
    if infeasible_any_t is None:
        return
    f = np.asarray(infeasible_any_t, dtype=float).reshape(-1)
    if f.size != t.size:
        return
    mask = f > 0.5
    if not np.any(mask):
        return
    # shade contiguous regions
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == mask.size - 1) and start is not None:
            end = i if not m else i + 1
            x0 = t[start]
            x1 = t[end - 1] if end - 1 < t.size else t[-1]
            ax.axvspan(x0, x1, alpha=0.08)
            start = None


def _annotate_threshold_crossings(ax: Any, t: np.ndarray, y: np.ndarray, thr: float, label: str = "threshold crossing") -> None:
    if not np.isfinite(thr):
        return
    x = np.asarray(t, dtype=float).reshape(-1)
    v = np.asarray(y, dtype=float).reshape(-1)
    if x.size != v.size or x.size < 2:
        return
    m = np.isfinite(v)
    if np.sum(m) < 2:
        return
    vv = np.where(m, v, np.nan)
    above = vv >= thr
    idxs = np.where(above[1:] != above[:-1])[0]
    if idxs.size == 0:
        return
    k = int(idxs[0] + 1)
    if np.isfinite(v[k]):
        ax.scatter([x[k]], [v[k]], s=22, marker="o", zorder=6)
        ax.annotate(label, (x[k], v[k]), textcoords="offset points", xytext=(5, 5), fontsize=8)


def _annotate_top_peaks(ax: Any, t: np.ndarray, y: np.ndarray, n: int = 5, kind: str = "max") -> None:
    x = np.asarray(t, dtype=float).reshape(-1)
    v = np.asarray(y, dtype=float).reshape(-1)
    if x.size != v.size or x.size == 0:
        return
    m = np.isfinite(v)
    if not np.any(m):
        return
    idx = np.where(m)[0]
    vals = v[idx]
    if kind == "max":
        order = np.argsort(vals)[-min(n, vals.size):]
    else:
        order = np.argsort(vals)[:min(n, vals.size)]
    picks = idx[order]
    for k in picks:
        ax.scatter([x[k]], [v[k]], s=16, marker="o", zorder=5)


def _plot_time_series(
    run: RunBundle,
    title: str,
    ylabel: str,
    series: Dict[str, np.ndarray],
    *,
    thresholds: Optional[List[Tuple[float, str]]] = None,
    units_note: Optional[str] = None,
    rolling: bool = True,
    y_min_zero_if_positive: bool = False,
) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    if t.size == 0:
        return None

    fig, ax = _new_fig()
    plotted = False

    for label, y in series.items():
        if y is None:
            continue
        yy = np.asarray(y, dtype=float).reshape(-1)
        if yy.size != t.size:
            continue
        ax.plot(t, yy, label=label, linewidth=1.0)
        plotted = True

        if rolling and _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"} and yy.size >= 5:
            w = max(5, int(round(0.03 * yy.size)))
            rm = _rolling_mean(yy, w=w)
            ax.plot(t, rm, linewidth=1.8, alpha=0.9, label=f"{label} rolling mean")

        if _annotation_mode(run) in {"peaks", "all"} and _plot_mode(run) != "thesis_clean":
            _annotate_top_peaks(ax, t, yy, n=5, kind="max")

    if not plotted:
        fig.clf()
        return None

    if thresholds:
        for thr, thr_label in thresholds:
            if np.isfinite(thr):
                ax.axhline(float(thr), linestyle="--", linewidth=1.0, label=thr_label)
                if _annotation_mode(run) in {"thresholds", "all"}:
                    # annotate crossing on first series only if possible
                    first_y = next(iter(series.values()))
                    if first_y is not None:
                        _annotate_threshold_crossings(ax, t, np.asarray(first_y).reshape(-1), float(thr), "crossing")

    infeasible = _infeasible_any_series(ts, t)
    if _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        _shade_infeasible(ax, t, infeasible)

    if y_min_zero_if_positive:
        allv = np.concatenate([np.asarray(v, dtype=float).reshape(-1) for v in series.values() if v is not None])
        allv = allv[np.isfinite(allv)]
        if allv.size > 0 and np.nanmin(allv) >= 0:
            ax.set_ylim(bottom=0.0)

    subtitle = _subtitle_with_flags(run, ts, t, units_note)
    _style_axes(ax, title, "Time step [index]", ylabel, subtitle=subtitle)

    if len(series) + (len(thresholds) if thresholds else 0) > 1:
        ax.legend(fontsize=8, loc="best")

    return fig


def _hist(
    run: RunBundle,
    title: str,
    xlabel: str,
    data_map: Dict[str, np.ndarray],
    *,
    bins: int = 50,
    log_count: bool = False,
    note: Optional[str] = None,
) -> Optional[Figure]:
    fig, ax = _new_fig()
    plotted = False
    for label, data in data_map.items():
        x = np.asarray(data, dtype=float).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        ax.hist(x, bins=bins, alpha=0.45, label=label)
        plotted = True

    if not plotted:
        fig.clf()
        return None

    if log_count:
        try:
            ax.set_yscale("log")
        except Exception:
            pass

    ts = _outputs_ts(run)
    t = _t(run)
    subtitle = _subtitle_with_flags(run, ts, t, note)
    _style_axes(ax, title, xlabel, "Count", subtitle=subtitle)
    if len(data_map) > 1:
        ax.legend(fontsize=8, loc="best")
    return fig


def _conditional_masks_for_throughput(run: RunBundle, direction: str) -> Dict[str, np.ndarray]:
    """
    Returns boolean masks aligned to MT-level throughput arrays (M,T), if available.
    """
    ts = _outputs_ts(run)
    t = _t(run)
    direction = direction.lower()

    if direction == "dl":
        demand = _get_any(ts, ["demand_dl"])
        users_bs = _get_any(ts, ["mDL", "m_dl"])
        thr = _get_any(ts, ["RDL", "r_dl"])
    else:
        demand = _get_any(ts, ["demand_ul"])
        users_bs = _get_any(ts, ["mUL", "m_ul"])
        thr = _get_any(ts, ["RUL", "r_ul"])

    masks: Dict[str, np.ndarray] = {}
    if thr is None:
        return masks

    thr_arr = np.asarray(thr)
    if thr_arr.ndim != 2:
        return masks

    # default unconditional mask
    masks["unconditional"] = np.ones_like(thr_arr, dtype=bool)

    if demand is not None:
        d = np.asarray(demand).astype(bool)
        if d.shape == thr_arr.shape:
            masks["conditional: demand > 0"] = d

    # users > 0 requires mapping MT to BS
    assoc = _get_any(ts, ["assoc_bs"])
    if assoc is not None and users_bs is not None:
        assoc_i = np.asarray(assoc).astype(int).reshape(-1)
        u = np.asarray(users_bs, dtype=float)
        u = _ensure_time_first_2d(u, t) if u.ndim == 2 else u
        if u.ndim == 2 and assoc_i.size == thr_arr.shape[0] and u.shape[0] == thr_arr.shape[1]:
            # u is (T,S), need MTxT by association
            try:
                users_mt_t = u[:, assoc_i].T
                masks["conditional: users > 0"] = users_mt_t > 0.0
            except Exception:
                pass

    active = _get_any(ts, ["active"])
    if active is not None and assoc is not None:
        a = np.asarray(active, dtype=float)
        a = _ensure_time_first_2d(a, t) if a.ndim == 2 else a
        assoc_i = np.asarray(assoc).astype(int).reshape(-1)
        if a.ndim == 2 and assoc_i.size == thr_arr.shape[0] and a.shape[0] == thr_arr.shape[1]:
            try:
                active_mt_t = a[:, assoc_i].T
                masks["conditional: active BS"] = active_mt_t > 0.5
            except Exception:
                pass

    return masks


def _distribution_variants_for_metric(
    run: RunBundle,
    arr: np.ndarray,
    *,
    direction: Optional[str] = None,
    margin: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Builds unconditional + conditional distributions for throughput/margins where possible.
    """
    out: Dict[str, np.ndarray] = {}
    a = np.asarray(arr, dtype=float)

    if a.ndim == 1:
        out["unconditional"] = a
        return out

    if a.ndim != 2:
        out["unconditional"] = a.reshape(-1)
        return out

    out["unconditional"] = a.reshape(-1)

    if direction in {"dl", "ul"}:
        masks = _conditional_masks_for_throughput(run, direction=direction)
        for label, m in masks.items():
            if m.shape == a.shape:
                out[label] = a[m]
    return out


# ============================================================
# Metric decomposition helpers for margins and diagnostics
# ============================================================

def _throughput_margin_arrays(run: RunBundle, direction: str) -> Optional[np.ndarray]:
    ts = _outputs_ts(run)
    direction = direction.lower()
    if direction == "dl":
        r = _get_any(ts, ["RDL", "r_dl"])
        rmin = _cfg_float(run, "RDL_min", 0.0)
    else:
        r = _get_any(ts, ["RUL", "r_ul"])
        rmin = _cfg_float(run, "RUL_min", 0.0)

    if r is None:
        return None
    rr = np.asarray(r, dtype=float)
    return rr - float(rmin)


def _margin_percentile_time(margin_mt_t: np.ndarray, p: float) -> Optional[np.ndarray]:
    a = np.asarray(margin_mt_t, dtype=float)
    if a.ndim != 2:
        return None
    # Treat zeros from no-demand as present unless caller masks beforehand
    with np.errstate(all="ignore"):
        return np.nanpercentile(a, p, axis=0)


def _worst_user_margin_time(margin_mt_t: np.ndarray) -> Optional[np.ndarray]:
    a = np.asarray(margin_mt_t, dtype=float)
    if a.ndim != 2:
        return None
    with np.errstate(all="ignore"):
        return np.nanmin(a, axis=0)


def _instantaneous_margin_time(margin_mt_t: np.ndarray) -> Optional[np.ndarray]:
    a = np.asarray(margin_mt_t, dtype=float)
    if a.ndim != 2:
        return None
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=0)


def _conditional_margin_time(run: RunBundle, margin_mt_t: np.ndarray, direction: str) -> Optional[np.ndarray]:
    masks = _conditional_masks_for_throughput(run, direction)
    m = masks.get("conditional: users > 0", None) or masks.get("conditional: demand > 0", None)
    a = np.asarray(margin_mt_t, dtype=float)
    if m is None or a.ndim != 2 or m.shape != a.shape:
        return None
    out = np.full(a.shape[1], np.nan, dtype=float)
    for ti in range(a.shape[1]):
        vals = a[:, ti][m[:, ti]]
        vals = vals[np.isfinite(vals)]
        out[ti] = float(np.mean(vals)) if vals.size > 0 else np.nan
    return out


def _margin_decomposition_proxy(run: RunBundle, direction: str) -> Dict[str, np.ndarray]:
    """
    Proxy decomposition into throughput-limited, power-limited, energy-limited, activation-limited.
    This uses available diagnostics and is thesis-useful for diagnosis even if not exact causal attribution.
    """
    ts = _outputs_ts(run)
    t = _t(run)
    direction = direction.lower()
    T = t.size

    zeros = np.zeros(T, dtype=float)

    if direction == "dl":
        vio_any = _get_any(ts, ["dl_any_violation_t"])
        blocked_act = _get_any(ts, ["dl_service_blocked_activation_t"])
        blocked_energy = _get_any(ts, ["dl_service_blocked_energy_t"])
    else:
        vio_any = _get_any(ts, ["ul_any_violation_t"])
        blocked_act = _get_any(ts, ["ul_service_blocked_activation_t"])
        blocked_energy = _get_any(ts, ["ul_service_blocked_energy_t"])

    pmax_frac = _get_any(ts, ["power_at_max_frac_t"])
    thr_clip = _get_any(ts, ["threshold_clipped_mt_frac_t", "threshold_clipped_bs_frac_t"])

    def _vec(x: Optional[np.ndarray]) -> np.ndarray:
        if x is None:
            return zeros.copy()
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size == T:
            return np.nan_to_num(v, nan=0.0)
        return zeros.copy()

    vio = _vec(vio_any)
    actb = _vec(blocked_act)
    enb = _vec(blocked_energy)
    pmax = _vec(pmax_frac)
    tclip = _vec(thr_clip)

    # Proxy shares
    activation_limited = (actb > 0).astype(float)
    energy_limited = (enb > 0).astype(float)
    power_limited = ((pmax > 0.2) | (tclip > 0.05)).astype(float)
    throughput_limited = np.clip(vio - np.maximum.reduce([activation_limited, energy_limited]), 0.0, 1.0)

    return {
        "throughput-limited (proxy)": throughput_limited,
        "power-limited (proxy)": power_limited,
        "energy-limited (proxy)": energy_limited,
        "activation-limited (proxy)": activation_limited,
    }


# ============================================================
# Plot builders for categories
# ============================================================

def _plot_overview_active_fraction(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    af = _active_fraction_series(ts, t)
    if af is None:
        return None
    return _plot_time_series(
        run,
        "Active base station fraction over time",
        "Active fraction [0 to 1]",
        {"Active base station fraction": af},
        y_min_zero_if_positive=True,
        units_note="Unitless fraction of all base stations active.",
    )


def _plot_overview_cost_per_t(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    c = _get_any(ts, ["cost_per_t"])
    if c is None:
        return None
    return _plot_time_series(
        run,
        "Cost per time step over time",
        "Cost [cost units/step]",
        {"Cost per time step": np.asarray(c, dtype=float).reshape(-1)},
        y_min_zero_if_positive=True,
        units_note="Cost per simulation step.",
    )


def _plot_overview_cumulative_cost(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    c = _get_any(ts, ["cost_per_t"])
    if c is None:
        return None
    cc = np.cumsum(np.nan_to_num(np.asarray(c, dtype=float).reshape(-1), nan=0.0))
    return _plot_time_series(
        run,
        "Cumulative cost over time",
        "Cumulative cost [cost units]",
        {"Cumulative cost": cc},
        y_min_zero_if_positive=True,
        units_note="Cumulative sum of cost per time step.",
        rolling=False,
    )


def _plot_overview_cost_vs_active_fraction(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    c = _get_any(ts, ["cost_per_t"])
    af = _active_fraction_series(ts, t)
    if c is None or af is None:
        return None
    x = np.asarray(af, dtype=float).reshape(-1)
    y = np.asarray(c, dtype=float).reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) == 0:
        return None
    fig, ax = _new_fig()
    ax.scatter(x[m], y[m], s=8, alpha=0.5)
    _style_axes(
        ax,
        "Cost versus active base station fraction",
        "Active base station fraction [0 to 1]",
        "Cost per time step [cost units/step]",
        subtitle=_subtitle_with_flags(run, ts, t, "Scatter across time steps."),
    )
    return fig


def _plot_distribution_active_fraction(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    af = _active_fraction_series(ts, t)
    if af is None:
        return None
    return _hist(
        run,
        "Distribution of active base station fraction",
        "Active base station fraction [0 to 1]",
        {"Active fraction": af},
        bins=min(50, max(10, int(np.sqrt(max(1, af.size))))),
        note="Histogram of per-time active fractions.",
    )


def _plot_distribution_cost_per_t(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    c = _get_any(ts, ["cost_per_t"])
    if c is None:
        return None
    mode = _plot_mode(run)
    return _hist(
        run,
        "Distribution of cost per time step",
        "Cost per time step [cost units/step]",
        {"Cost per time step": np.asarray(c, dtype=float).reshape(-1)},
        bins=60,
        log_count=(mode in {"debug_diagnostics", "distribution_analysis"}),
        note="Histogram of per-step cost values.",
    )


def _plot_channels_over_time(run: RunBundle, direction: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    if direction == "dl":
        g = _get_any(ts, ["GDL", "g_dl"])
        title = "Downlink channel gain over time"
        ylabel = "Channel gain [linear]"
    else:
        g = _get_any(ts, ["GUL", "g_ul"])
        title = "Uplink channel gain over time"
        ylabel = "Channel gain [linear]"
    if g is None:
        return None
    arr = np.asarray(g, dtype=float)
    return _plot_time_series(
        run,
        title,
        ylabel,
        {
            "Macro base station": _macro_series(arr, t),
            "Mean of pico base stations": _pico_mean_series(arr, t),
        },
        units_note="Macro series and mean across pico base stations.",
    )


def _plot_channels_distribution(run: RunBundle, direction: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    if direction == "dl":
        g = _get_any(ts, ["GDL", "g_dl"])
        title = "Distribution of downlink channel gain"
    else:
        g = _get_any(ts, ["GUL", "g_ul"])
        title = "Distribution of uplink channel gain"
    if g is None:
        return None
    arr = np.asarray(g, dtype=float)
    arr_tf = _ensure_time_first_2d(arr, t) if arr.ndim == 2 else arr
    mode = _plot_mode(run)
    if arr_tf.ndim == 2 and arr_tf.shape[1] >= 1:
        data_map = {
            "Macro base station": arr_tf[:, 0].reshape(-1),
            "Pico base stations": arr_tf[:, 1:].reshape(-1) if arr_tf.shape[1] > 1 else arr_tf[:, 0].reshape(-1),
        }
    else:
        data_map = {"All": np.asarray(arr_tf).reshape(-1)}
    return _hist(
        run,
        title,
        "Channel gain [linear]",
        data_map,
        bins=60,
        log_count=(mode in {"debug_diagnostics", "distribution_analysis"}),
        note="Histogram split by macro and pico groups.",
    )


def _plot_users_over_time(run: RunBundle, direction: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    if direction == "dl":
        m = _get_any(ts, ["mDL", "m_dl"])
        title = "Downlink users per base station over time"
    else:
        m = _get_any(ts, ["mUL", "m_ul"])
        title = "Uplink users per base station over time"
    if m is None:
        return None
    arr = np.asarray(m, dtype=float)
    return _plot_time_series(
        run,
        title,
        "Users per base station [count]",
        {
            "Macro base station": _macro_series(arr, t),
            "Mean of pico base stations": _pico_mean_series(arr, t),
        },
        y_min_zero_if_positive=True,
        units_note="Counts per base station; pico series is mean across pico cells.",
    )


def _plot_users_distribution(run: RunBundle, direction: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    if direction == "dl":
        m = _get_any(ts, ["mDL", "m_dl"])
        title = "Distribution of downlink users per base station"
    else:
        m = _get_any(ts, ["mUL", "m_ul"])
        title = "Distribution of uplink users per base station"
    if m is None:
        return None
    arr = np.asarray(m, dtype=float)
    arr_tf = _ensure_time_first_2d(arr, t) if arr.ndim == 2 else arr
    if arr_tf.ndim == 2 and arr_tf.shape[1] >= 1:
        dm = {
            "Macro base station": arr_tf[:, 0].reshape(-1),
            "Pico base stations": arr_tf[:, 1:].reshape(-1) if arr_tf.shape[1] > 1 else arr_tf[:, 0].reshape(-1),
        }
    else:
        dm = {"All": np.asarray(arr_tf).reshape(-1)}
    return _hist(
        run,
        title,
        "Users per base station [count]",
        dm,
        bins=40,
        note="Histogram of user counts per BS per time step.",
    )


def _plot_mt_energy_over_time(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    e = _get_any(ts, ["E_mt", "mt_energy"])
    if e is None:
        return None
    arr = np.asarray(e, dtype=float)
    if arr.ndim != 2:
        return None
    # MT-level array (M,T) usually. Build mean and percentile bands in debug mode.
    if arr.shape[1] == t.size:
        mt_t = arr
    elif arr.shape[0] == t.size:
        mt_t = arr.T
    else:
        return None

    mean_t = np.nanmean(mt_t, axis=0)
    p5_t = np.nanpercentile(mt_t, 5, axis=0)
    p50_t = np.nanpercentile(mt_t, 50, axis=0)
    p95_t = np.nanpercentile(mt_t, 95, axis=0)

    fig, ax = _new_fig()
    ax.plot(t, mean_t, label="Mean residual energy")
    if _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        ax.plot(t, p50_t, label="Median residual energy")
        ax.plot(t, p5_t, linestyle="--", label="P5 residual energy")
        ax.plot(t, p95_t, linestyle="--", label="P95 residual energy")

    # MT energy threshold if configured
    mt_emin = _cfg_float(run, "mt_Emin", _cfg_float(run, "mt_Emin", 0.0))
    if np.isfinite(mt_emin):
        ax.axhline(mt_emin, linestyle="--", linewidth=1.0, label="Configured MT minimum energy threshold")

    _style_axes(
        ax,
        "Mobile terminal residual energy over time",
        "Time step [index]",
        "Energy [J]",
        subtitle=_subtitle_with_flags(run, ts, t, "Mean and percentiles across mobile terminals."),
    )
    ax.legend(fontsize=8, loc="best")
    if _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        _shade_infeasible(ax, t, _infeasible_any_series(ts, t))
    return fig


def _plot_mt_energy_distribution(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    e = _get_any(ts, ["E_mt", "mt_energy"])
    if e is None:
        return None
    arr = np.asarray(e, dtype=float)
    return _hist(
        run,
        "Distribution of mobile terminal residual energy",
        "Residual energy [J]",
        {"Residual energy": _flatten_2d_timefirst(arr, t)},
        bins=70,
        log_count=(_plot_mode(run) == "distribution_analysis"),
        note="Histogram across all MTs and time steps.",
    )


def _plot_power_over_time(run: RunBundle, who: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    who = who.lower()
    if who == "bs":
        p = _get_any(ts, ["Pbs", "p_bs"])
        title = "Base station transmit power over time"
        ylabel = "Transmit power [W]"
    else:
        p = _get_any(ts, ["Pmt", "p_mt"])
        title = "Mobile terminal transmit power over time"
        ylabel = "Transmit power [W]"
    if p is None:
        return None
    arr = np.asarray(p, dtype=float)
    if who == "bs":
        series = {
            "Macro base station": _macro_series(arr, t),
            "Mean of pico base stations": _pico_mean_series(arr, t),
        }
        note = "Macro series and mean across pico base stations."
    else:
        # MT is (M,T), so use mean and selected percentiles
        if arr.ndim == 2 and arr.shape[1] == t.size:
            mt_t = arr
        elif arr.ndim == 2 and arr.shape[0] == t.size:
            mt_t = arr.T
        else:
            return None
        series = {"Mean of mobile terminals": np.nanmean(mt_t, axis=0)}
        if _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
            series["P95 of mobile terminals"] = np.nanpercentile(mt_t, 95, axis=0)
        note = "Mean (and optional P95) across mobile terminals."
    return _plot_time_series(
        run,
        title,
        ylabel,
        series,
        y_min_zero_if_positive=True,
        units_note=note,
    )


def _plot_power_distribution(run: RunBundle, who: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    who = who.lower()
    if who == "bs":
        p = _get_any(ts, ["Pbs", "p_bs"])
        title = "Distribution of base station transmit power"
        xlabel = "Transmit power [W]"
    else:
        p = _get_any(ts, ["Pmt", "p_mt"])
        title = "Distribution of mobile terminal transmit power"
        xlabel = "Transmit power [W]"
    if p is None:
        return None
    arr = np.asarray(p, dtype=float)
    data = {"All samples": _flatten_2d_timefirst(arr, t)}
    return _hist(
        run,
        title,
        xlabel,
        data,
        bins=60,
        log_count=(_plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}),
        note="Histogram across all available samples.",
    )


def _plot_throughput_over_time(run: RunBundle, direction: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    direction = direction.lower()
    if direction == "dl":
        r = _get_any(ts, ["RDL", "r_dl"])
        title = "Downlink throughput over time"
        rmin = _cfg_float(run, "RDL_min", 0.0)
    else:
        r = _get_any(ts, ["RUL", "r_ul"])
        title = "Uplink throughput over time"
        rmin = _cfg_float(run, "RUL_min", 0.0)

    if r is None:
        return None
    arr = np.asarray(r, dtype=float)
    if arr.ndim != 2:
        return None

    # MT-level matrix expected (M,T) or (T,M)
    if arr.shape[1] == t.size:
        mt_t = arr
    elif arr.shape[0] == t.size:
        mt_t = arr.T
    else:
        return None

    mean_t = np.nanmean(mt_t, axis=0)
    p50_t = np.nanpercentile(mt_t, 50, axis=0)
    p5_t = np.nanpercentile(mt_t, 5, axis=0)

    series = {"Mean throughput": mean_t}
    if _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        series["Median throughput"] = p50_t
        series["P5 throughput"] = p5_t

    return _plot_time_series(
        run,
        title,
        "Throughput [bit/s]",
        series,
        thresholds=[(rmin, "Minimum throughput requirement")],
        y_min_zero_if_positive=True,
        units_note="Mean and percentiles across mobile terminals.",
    )


def _plot_throughput_distribution(run: RunBundle, direction: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    direction = direction.lower()
    if direction == "dl":
        r = _get_any(ts, ["RDL", "r_dl"])
        title = "Distribution of downlink throughput"
    else:
        r = _get_any(ts, ["RUL", "r_ul"])
        title = "Distribution of uplink throughput"
    if r is None:
        return None
    arr = np.asarray(r, dtype=float)
    data_map = _distribution_variants_for_metric(run, arr, direction=direction, margin=False)
    mode = _plot_mode(run)

    # Thesis clean mode shows only unconditional + users>0 if available
    if mode == "thesis_clean":
        filtered: Dict[str, np.ndarray] = {}
        for k in ["unconditional", "conditional: users > 0"]:
            if k in data_map:
                filtered[k] = data_map[k]
        if not filtered:
            filtered = data_map
        data_map = filtered

    return _hist(
        run,
        title,
        "Throughput [bit/s]",
        data_map,
        bins=70,
        log_count=(mode in {"debug_diagnostics", "distribution_analysis"}),
        note="Unconditional and conditional throughput distributions.",
    )


def _plot_margin_over_time(run: RunBundle, direction: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    direction = direction.lower()
    marg = _throughput_margin_arrays(run, direction)
    if marg is None:
        return None

    a = np.asarray(marg, dtype=float)
    if a.ndim != 2:
        return None

    if a.shape[1] == t.size:
        mt_t = a
    elif a.shape[0] == t.size:
        mt_t = a.T
    else:
        return None

    inst = _instantaneous_margin_time(mt_t)
    worst = _worst_user_margin_time(mt_t)
    p1 = _margin_percentile_time(mt_t, 1)
    p5 = _margin_percentile_time(mt_t, 5)
    p50 = _margin_percentile_time(mt_t, 50)
    cond = _conditional_margin_time(run, mt_t, direction)

    series: Dict[str, np.ndarray] = {}
    if inst is not None:
        series["Instantaneous mean margin"] = inst
    if p50 is not None:
        series["P50 margin"] = p50
    if p5 is not None and _plot_mode(run) != "thesis_clean":
        series["P5 margin"] = p5
    if p1 is not None and _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        series["P1 margin"] = p1
    if worst is not None and _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        series["Worst-user margin"] = worst
    if cond is not None:
        series["Conditional mean margin (users > 0)"] = cond

    title = "Downlink throughput margin over time" if direction == "dl" else "Uplink throughput margin over time"

    fig = _plot_time_series(
        run,
        title,
        "Margin [bit/s]",
        series,
        thresholds=[(0.0, "Violation boundary (margin = 0)")],
        units_note="Margin variants: instantaneous, percentile, worst-user, and conditional.",
    )
    if fig is None:
        return None

    # Add decomposition proxy as inset-like second axis only in debug modes
    if _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        try:
            ax = fig.axes[0]
            dec = _margin_decomposition_proxy(run, direction)
            # plot a lightweight decomposition summary as dotted indicators
            for lbl, v in dec.items():
                vv = np.asarray(v, dtype=float).reshape(-1)
                if vv.size == t.size:
                    ax.plot(t, vv, linestyle=":", linewidth=0.9, alpha=0.8, label=lbl)
            ax.legend(fontsize=7, loc="best")
        except Exception:
            pass

    return fig


def _plot_margin_distribution(run: RunBundle, direction: str) -> Optional[Figure]:
    direction = direction.lower()
    marg = _throughput_margin_arrays(run, direction)
    if marg is None:
        return None
    arr = np.asarray(marg, dtype=float)
    data_map = _distribution_variants_for_metric(run, arr, direction=direction, margin=True)

    title = "Distribution of downlink throughput margin" if direction == "dl" else "Distribution of uplink throughput margin"
    mode = _plot_mode(run)

    if mode == "thesis_clean":
        filtered: Dict[str, np.ndarray] = {}
        for k in ["unconditional", "conditional: users > 0"]:
            if k in data_map:
                filtered[k] = data_map[k]
        data_map = filtered or data_map

    fig = _hist(
        run,
        title,
        "Throughput margin [bit/s]",
        data_map,
        bins=70,
        log_count=(mode in {"debug_diagnostics", "distribution_analysis"}),
        note="Margins are throughput minus minimum requirement. Conditional histograms reduce idle-period dominance.",
    )
    if fig is None:
        return None
    # mark margin zero
    try:
        ax = fig.axes[0]
        ax.axvline(0.0, linestyle="--", linewidth=1.0, label="Violation boundary")
        ax.legend(fontsize=8, loc="best")
    except Exception:
        pass
    return fig


def _plot_outage_over_time(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    pd = _get_any(ts, ["PD_est", "PD_est_ewma_t", "PD_est_empirical_t", "PD_est_window_t"])
    if pd is None:
        return None
    t = _t(run)
    v = np.asarray(pd, dtype=float).reshape(-1)
    if v.size != t.size:
        return None

    series: Dict[str, np.ndarray] = {"Estimated outage probability": v}
    for k, lbl in [
        ("PD_est_empirical_t", "Empirical outage estimate"),
        ("PD_est_ewma_t", "EWMA outage estimate"),
        ("PD_est_window_t", "Windowed outage estimate"),
        ("PD_est_wilson_upper_t", "Wilson upper bound (95%)"),
    ]:
        a = _get_any(ts, [k])
        if a is not None:
            aa = np.asarray(a, dtype=float).reshape(-1)
            if aa.size == t.size and k != "PD_est":
                if _plot_mode(run) != "thesis_clean" or "EWMA" in lbl:
                    series[lbl] = aa

    zeta = _cfg_float(run, "zeta", np.nan)
    return _plot_time_series(
        run,
        "Estimated outage probability over time",
        "Outage probability [0 to 1]",
        series,
        thresholds=[(zeta, "Outage target (zeta)")],
        y_min_zero_if_positive=True,
        units_note="Configured outage estimator and optional uncertainty curves.",
    )


def _plot_outage_distribution(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    pd = _get_any(ts, ["PD_est", "PD_est_ewma_t", "PD_est_empirical_t", "PD_est_window_t"])
    if pd is None:
        return None
    return _hist(
        run,
        "Distribution of estimated outage probability",
        "Estimated outage probability [0 to 1]",
        {"Estimated outage probability": np.asarray(pd, dtype=float).reshape(-1)},
        bins=60,
        note="Histogram of outage estimate time series.",
    )


def _plot_outage_margin_over_time(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    pd = _get_any(ts, ["PD_est", "PD_est_ewma_t", "PD_est_empirical_t", "PD_est_window_t"])
    if pd is None:
        return None
    p = np.asarray(pd, dtype=float).reshape(-1)
    if p.size != t.size:
        return None
    zeta = _cfg_float(run, "zeta", 0.0)
    margin = zeta - p
    return _plot_time_series(
        run,
        "Outage margin over time",
        "Outage margin [target - estimate]",
        {"Outage margin": margin},
        thresholds=[(0.0, "Violation boundary (margin = 0)")],
        units_note="Positive margin means outage estimate is below target.",
    )


def _plot_outage_margin_distribution(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    pd = _get_any(ts, ["PD_est", "PD_est_ewma_t", "PD_est_empirical_t", "PD_est_window_t"])
    if pd is None:
        return None
    zeta = _cfg_float(run, "zeta", 0.0)
    margin = zeta - np.asarray(pd, dtype=float).reshape(-1)
    fig = _hist(
        run,
        "Distribution of outage margin",
        "Outage margin [target - estimate]",
        {"Outage margin": margin},
        bins=60,
        note="Positive values satisfy outage target.",
    )
    if fig is None:
        return None
    try:
        ax = fig.axes[0]
        ax.axvline(0.0, linestyle="--", linewidth=1.0, label="Violation boundary")
        ax.legend(fontsize=8, loc="best")
    except Exception:
        pass
    return fig


def _plot_required_energy_threshold_over_time(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    es = _get_any(ts, ["Esat", "e_sat_energy_ul"])
    if es is None:
        return None
    arr = np.asarray(es, dtype=float)
    if arr.ndim != 2:
        return None
    if arr.shape[1] == t.size:
        mt_t = arr
    elif arr.shape[0] == t.size:
        mt_t = arr.T
    else:
        return None
    mean_t = np.nanmean(mt_t, axis=0)
    p95_t = np.nanpercentile(mt_t, 95, axis=0)
    series = {"Mean required energy threshold": mean_t}
    if _plot_mode(run) in {"debug_diagnostics", "distribution_analysis"}:
        series["P95 required energy threshold"] = p95_t
    return _plot_time_series(
        run,
        "Required energy threshold over time",
        "Required energy [J/step]",
        series,
        y_min_zero_if_positive=True,
        units_note="Derived UL energy threshold from required UL power.",
    )


def _plot_mobile_energy_vs_required_threshold(run: RunBundle) -> Optional[Figure]:
    ts = _outputs_ts(run)
    t = _t(run)
    e = _get_any(ts, ["E_mt", "mt_energy"])
    es = _get_any(ts, ["Esat", "e_sat_energy_ul"])
    if e is None or es is None:
        return None

    e_arr = np.asarray(e, dtype=float)
    es_arr = np.asarray(es, dtype=float)
    if e_arr.ndim != 2 or es_arr.ndim != 2:
        return None

    if e_arr.shape[1] == t.size:
        e_mt = e_arr
    elif e_arr.shape[0] == t.size:
        e_mt = e_arr.T
    else:
        return None

    if es_arr.shape[1] == t.size:
        es_mt = es_arr
    elif es_arr.shape[0] == t.size:
        es_mt = es_arr.T
    else:
        return None

    mean_e = np.nanmean(e_mt, axis=0)
    mean_es = np.nanmean(es_mt, axis=0)
    p95_es = np.nanpercentile(es_mt, 95, axis=0)

    return _plot_time_series(
        run,
        "Mobile terminal energy versus required energy threshold",
        "Energy [J]",
        {
            "Mean residual energy": mean_e,
            "Mean required energy threshold": mean_es,
            "P95 required energy threshold": p95_es,
        },
        units_note="Residual energy and UL required threshold over time.",
    )


def _plot_constraint_indicator(run: RunBundle, which: str) -> Optional[Figure]:
    ts = _outputs_ts(run)
    which = which.lower()
    if which == "dl":
        y = _get_any(ts, ["dl_any_violation_t"])
        title = "Any downlink minimum-rate violation over time"
    elif which == "ul":
        y = _get_any(ts, ["ul_any_violation_t"])
        title = "Any uplink minimum-rate violation over time"
    else:
        y = _get_any(ts, ["infeasible_any_t"])
        title = "Any infeasibility over time"

    if y is None:
        return None
    arr = np.asarray(y, dtype=float).reshape(-1)
    fig = _plot_time_series(
        run,
        title,
        "Indicator [0 or 1]",
        {"Indicator": arr},
        thresholds=[(0.5, "Indicator active threshold")],
        units_note="Binary indicator at each time step.",
        rolling=False,
    )
    if fig is not None:
        try:
            ax = fig.axes[0]
            ax.set_ylim(-0.05, 1.05)
        except Exception:
            pass
    return fig


# ============================================================
# Optimizer plot support (kept compatible)
# ============================================================

def _read_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _as_float_safe(v: Any) -> float:
    try:
        if v is None:
            return float("nan")
        return float(v)
    except Exception:
        return float("nan")


def _load_optimizer_trials(run: RunBundle) -> List[dict]:
    if not run.run_dir:
        return []
    p = Path(run.run_dir) / "optimizer_trials.json"
    j = _read_json(p)
    if isinstance(j, list):
        return j
    meta = getattr(run.outputs, "meta", {}) or {}
    opt = meta.get("optimizer", None)
    if isinstance(opt, dict) and isinstance(opt.get("trials"), list):
        return opt["trials"]
    return []


def _optimizer_best_series(trials: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(trials)
    x = np.arange(n, dtype=float)
    feasible = np.zeros(n, dtype=float)
    raw_cost = np.full(n, np.nan, dtype=float)
    penalized = np.full(n, np.nan, dtype=float)

    for i, tr in enumerate(trials):
        # support old and new fields
        feas = tr.get("feasible_soft", tr.get("feasible", False))
        feasible[i] = 1.0 if bool(feas) else 0.0
        raw_cost[i] = _as_float_safe(tr.get("raw_cost", tr.get("objective", tr.get("total_cost", tr.get("score", None)))))
        penalized[i] = _as_float_safe(tr.get("penalized_score", tr.get("penalized", tr.get("score", None))))

    best_raw_feasible = np.full(n, np.nan, dtype=float)
    best_pen = np.full(n, np.nan, dtype=float)
    best_r = float("inf")
    best_p = float("inf")

    for i in range(n):
        if np.isfinite(penalized[i]) and penalized[i] < best_p:
            best_p = penalized[i]
        best_pen[i] = best_p if np.isfinite(best_p) else np.nan

        if feasible[i] > 0.5 and np.isfinite(raw_cost[i]) and raw_cost[i] < best_r:
            best_r = raw_cost[i]
        best_raw_feasible[i] = best_r if np.isfinite(best_r) and best_r < float("inf") else np.nan

    return x, feasible, best_raw_feasible, best_pen, penalized


def _pareto_frontier(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if x.size == 0:
        return np.array([]), np.array([])
    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]
    fx: List[float] = []
    fy: List[float] = []
    best_y = float("inf")
    for xi, yi in zip(x, y):
        if yi < best_y:
            best_y = float(yi)
            fx.append(float(xi))
            fy.append(float(yi))
    return np.asarray(fx), np.asarray(fy)

def build_interactive_figure(run, plot_id):
    """
    Backward-compatible UI helper.
    Returns a Matplotlib Figure for the requested plot_id, or None if unavailable.
    """
    try:
        spec = _PLOTS.get(str(plot_id))
        if spec is None:
            return None
        return spec.build(run)
    except Exception:
        return None


def _generate_optimizer_plots(run: RunBundle, plots_dir: Path, export_svg: bool) -> List[str]:
    trials = _load_optimizer_trials(run)
    if not trials:
        return []

    x, feasible, best_raw_feasible, best_pen, penalized = _optimizer_best_series(trials)
    out_mean = np.array([_as_float_safe(tr.get("outage_proxy_mean", tr.get("out_mean", tr.get("outage_mean", None)))) for tr in trials], dtype=float)
    raw_cost = np.array([_as_float_safe(tr.get("raw_cost", tr.get("objective", tr.get("total_cost", tr.get("cost", None))))) for tr in trials], dtype=float)
    dl_rate = np.array([_as_float_safe(tr.get("dl_violation_rate", tr.get("dl_rate", None))) for tr in trials], dtype=float)
    ul_rate = np.array([_as_float_safe(tr.get("ul_violation_rate", tr.get("ul_rate", None))) for tr in trials], dtype=float)

    generated: List[str] = []

    # best feasible raw objective
    fig, ax = _new_fig()
    if np.any(np.isfinite(best_raw_feasible)):
        ax.plot(x, best_raw_feasible, label="Best feasible raw cost objective")
        _style_axes(ax, "Best feasible objective value versus trial", "Trial index", "Raw cost objective [cost units]", "")
    else:
        ax.plot(x, best_pen, label="Best penalized score")
        _style_axes(ax, "Best penalized score versus trial (no feasible trial)", "Trial index", "Penalized score", "")
    ax.legend(fontsize=8, loc="best")
    generated += _save_figure(fig, plots_dir / "optimizer/best_feasible_objective_value_vs_trial.png", export_svg)

    # feasibility
    fig, ax = _new_fig()
    cum_rate = np.cumsum(feasible) / (x + 1.0)
    ax.plot(x, feasible, label="Feasible flag (0 or 1)")
    ax.plot(x, cum_rate, label="Cumulative feasibility rate")
    ax.set_ylim(-0.05, 1.05)
    _style_axes(ax, "Feasibility versus trial", "Trial index", "Value", "")
    ax.legend(fontsize=8, loc="best")
    generated += _save_figure(fig, plots_dir / "optimizer/feasibility_vs_trial.png", export_svg)

    # penalized score
    fig, ax = _new_fig()
    ax.plot(x, penalized, label="Penalized score")
    _style_axes(ax, "Penalized score versus trial", "Trial index", "Penalized score", "")
    ax.legend(fontsize=8, loc="best")
    generated += _save_figure(fig, plots_dir / "optimizer/penalized_score_vs_trial.png", export_svg)

    # cost vs outage scatter
    fig, ax = _new_fig()
    mF = feasible > 0.5
    if np.any(mF):
        ax.scatter(out_mean[mF], raw_cost[mF], s=10, alpha=0.6, label="Feasible")
    if np.any(~mF):
        ax.scatter(out_mean[~mF], raw_cost[~mF], s=10, alpha=0.35, label="Infeasible")
    _style_axes(
        ax,
        "Total cost versus outage estimate",
        "Outage estimate (mean) [probability]",
        "Raw cost objective [cost units]",
        "Raw objective separated from feasibility status.",
    )
    ax.legend(fontsize=8, loc="best")
    generated += _save_figure(fig, plots_dir / "optimizer/total_cost_vs_outage_estimate.png", export_svg)

    # violation rates
    fig, ax = _new_fig()
    ax.plot(x, dl_rate, label="Downlink violation rate")
    ax.plot(x, ul_rate, label="Uplink violation rate")
    _style_axes(ax, "Constraint violation rates versus trial", "Trial index", "Violation rate [0 to 1]", "")
    ax.legend(fontsize=8, loc="best")
    generated += _save_figure(fig, plots_dir / "optimizer/violation_rates_vs_trial.png", export_svg)

    # pareto frontier
    fig, ax = _new_fig()
    fx, fy = _pareto_frontier(out_mean, raw_cost)
    if fx.size > 0:
        ax.scatter(out_mean, raw_cost, s=8, alpha=0.25, label="Trials")
        ax.plot(fx, fy, linewidth=2.0, label="Pareto frontier")
        _style_axes(
            ax,
            "Pareto frontier (outage versus cost)",
            "Outage estimate (mean) [probability]",
            "Raw cost objective [cost units]",
            "",
        )
        ax.legend(fontsize=8, loc="best")
    else:
        ax.text(0.5, 0.5, "No finite optimizer trial points available", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    generated += _save_figure(fig, plots_dir / "optimizer/pareto_frontier_outage_vs_cost.png", export_svg)

    return generated


# ============================================================
# PlotSpec registry
# ============================================================

@dataclass(frozen=True)
class PlotSpec:
    plot_id: str
    title: str
    kind: str
    category: str
    description: str
    filename_png: str
    build: Callable[[RunBundle], Optional[Figure]]
    profiles: Tuple[str, ...]


def _spec(
    plot_id: str,
    title: str,
    kind: str,
    category: str,
    description: str,
    builder: Callable[[RunBundle], Optional[Figure]],
    filename_png: str,
    profiles: Iterable[str],
) -> PlotSpec:
    return PlotSpec(
        plot_id=plot_id,
        title=title,
        kind=kind,
        category=category,
        description=description,
        filename_png=filename_png,
        build=builder,
        profiles=tuple(profiles),
    )


_PROFILES_MIN = ("minimal", "thesis", "debug", "exhaustive")
_PROFILES_THESIS_PLUS = ("thesis", "debug", "exhaustive")
_PROFILES_DEBUG_PLUS = ("debug", "exhaustive")


_PLOTS: Dict[str, PlotSpec] = {
    # Overview
    "active_base_station_fraction_over_time": _spec(
        "active_base_station_fraction_over_time",
        "Active base station fraction over time",
        "time_series",
        "Overview",
        "Fraction of active base stations over time.",
        _plot_overview_active_fraction,
        "overview/active_base_station_fraction_over_time.png",
        _PROFILES_MIN,
    ),
    "cost_per_time_step_over_time": _spec(
        "cost_per_time_step_over_time",
        "Cost per time step over time",
        "time_series",
        "Overview",
        "Per-step cost over time.",
        _plot_overview_cost_per_t,
        "overview/cost_per_time_step_over_time.png",
        _PROFILES_MIN,
    ),
    "cumulative_cost_over_time": _spec(
        "cumulative_cost_over_time",
        "Cumulative cost over time",
        "time_series",
        "Overview",
        "Cumulative cost.",
        _plot_overview_cumulative_cost,
        "overview/cumulative_cost_over_time.png",
        _PROFILES_MIN,
    ),
    "cost_vs_active_base_station_fraction": _spec(
        "cost_vs_active_base_station_fraction",
        "Cost versus active base station fraction",
        "scatter",
        "Overview",
        "Scatter of per-step cost versus active BS fraction.",
        _plot_overview_cost_vs_active_fraction,
        "overview/cost_vs_active_base_station_fraction.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_active_base_station_fraction": _spec(
        "distribution_of_active_base_station_fraction",
        "Distribution of active base station fraction",
        "distribution",
        "Overview",
        "Histogram of active fraction.",
        _plot_distribution_active_fraction,
        "overview/distribution_of_active_base_station_fraction.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_cost_per_time_step": _spec(
        "distribution_of_cost_per_time_step",
        "Distribution of cost per time step",
        "distribution",
        "Overview",
        "Histogram of per-step costs.",
        _plot_distribution_cost_per_t,
        "overview/distribution_of_cost_per_time_step.png",
        _PROFILES_THESIS_PLUS,
    ),

    # Channels
    "downlink_channel_gain_over_time": _spec(
        "downlink_channel_gain_over_time",
        "Downlink channel gain over time",
        "time_series",
        "Channels",
        "Macro and mean pico downlink channel gain.",
        lambda run: _plot_channels_over_time(run, "dl"),
        "channels/downlink_channel_gain_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "uplink_channel_gain_over_time": _spec(
        "uplink_channel_gain_over_time",
        "Uplink channel gain over time",
        "time_series",
        "Channels",
        "Macro and mean pico uplink channel gain.",
        lambda run: _plot_channels_over_time(run, "ul"),
        "channels/uplink_channel_gain_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_downlink_channel_gain": _spec(
        "distribution_of_downlink_channel_gain",
        "Distribution of downlink channel gain",
        "distribution",
        "Channels",
        "Histogram of downlink channel gains.",
        lambda run: _plot_channels_distribution(run, "dl"),
        "channels/distribution_of_downlink_channel_gain.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_uplink_channel_gain": _spec(
        "distribution_of_uplink_channel_gain",
        "Distribution of uplink channel gain",
        "distribution",
        "Channels",
        "Histogram of uplink channel gains.",
        lambda run: _plot_channels_distribution(run, "ul"),
        "channels/distribution_of_uplink_channel_gain.png",
        _PROFILES_THESIS_PLUS,
    ),

    # Load
    "downlink_users_per_base_station_over_time": _spec(
        "downlink_users_per_base_station_over_time",
        "Downlink users per base station over time",
        "time_series",
        "Load",
        "DL users over time.",
        lambda run: _plot_users_over_time(run, "dl"),
        "load/downlink_users_per_base_station_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "uplink_users_per_base_station_over_time": _spec(
        "uplink_users_per_base_station_over_time",
        "Uplink users per base station over time",
        "time_series",
        "Load",
        "UL users over time.",
        lambda run: _plot_users_over_time(run, "ul"),
        "load/uplink_users_per_base_station_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_downlink_users_per_base_station": _spec(
        "distribution_of_downlink_users_per_base_station",
        "Distribution of downlink users per base station",
        "distribution",
        "Load",
        "DL users histogram.",
        lambda run: _plot_users_distribution(run, "dl"),
        "load/distribution_of_downlink_users_per_base_station.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_uplink_users_per_base_station": _spec(
        "distribution_of_uplink_users_per_base_station",
        "Distribution of uplink users per base station",
        "distribution",
        "Load",
        "UL users histogram.",
        lambda run: _plot_users_distribution(run, "ul"),
        "load/distribution_of_uplink_users_per_base_station.png",
        _PROFILES_THESIS_PLUS,
    ),

    # Mobile terminal energy
    "mobile_terminal_residual_energy_over_time": _spec(
        "mobile_terminal_residual_energy_over_time",
        "Mobile terminal residual energy over time",
        "time_series",
        "Mobile Terminal",
        "MT residual energy over time.",
        _plot_mt_energy_over_time,
        "mobile_terminal/mobile_terminal_residual_energy_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_mobile_terminal_residual_energy": _spec(
        "distribution_of_mobile_terminal_residual_energy",
        "Distribution of mobile terminal residual energy",
        "distribution",
        "Mobile Terminal",
        "MT residual energy histogram.",
        _plot_mt_energy_distribution,
        "mobile_terminal/distribution_of_mobile_terminal_residual_energy.png",
        _PROFILES_THESIS_PLUS,
    ),

    # Throughput
    "downlink_throughput_over_time": _spec(
        "downlink_throughput_over_time",
        "Downlink throughput over time",
        "time_series",
        "Throughput",
        "DL throughput over time.",
        lambda run: _plot_throughput_over_time(run, "dl"),
        "throughput/downlink_throughput_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "uplink_throughput_over_time": _spec(
        "uplink_throughput_over_time",
        "Uplink throughput over time",
        "time_series",
        "Throughput",
        "UL throughput over time.",
        lambda run: _plot_throughput_over_time(run, "ul"),
        "throughput/uplink_throughput_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_downlink_throughput": _spec(
        "distribution_of_downlink_throughput",
        "Distribution of downlink throughput",
        "distribution",
        "Throughput",
        "DL throughput histogram with conditional variants.",
        lambda run: _plot_throughput_distribution(run, "dl"),
        "throughput/distribution_of_downlink_throughput.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_uplink_throughput": _spec(
        "distribution_of_uplink_throughput",
        "Distribution of uplink throughput",
        "distribution",
        "Throughput",
        "UL throughput histogram with conditional variants.",
        lambda run: _plot_throughput_distribution(run, "ul"),
        "throughput/distribution_of_uplink_throughput.png",
        _PROFILES_THESIS_PLUS,
    ),
    "downlink_throughput_margin_over_time": _spec(
        "downlink_throughput_margin_over_time",
        "Downlink throughput margin over time",
        "time_series",
        "Throughput",
        "DL margin variants over time.",
        lambda run: _plot_margin_over_time(run, "dl"),
        "throughput/downlink_throughput_margin_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "uplink_throughput_margin_over_time": _spec(
        "uplink_throughput_margin_over_time",
        "Uplink throughput margin over time",
        "time_series",
        "Throughput",
        "UL margin variants over time.",
        lambda run: _plot_margin_over_time(run, "ul"),
        "throughput/uplink_throughput_margin_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_downlink_throughput_margin": _spec(
        "distribution_of_downlink_throughput_margin",
        "Distribution of downlink throughput margin",
        "distribution",
        "Throughput",
        "DL margin histogram with conditional variants.",
        lambda run: _plot_margin_distribution(run, "dl"),
        "throughput/distribution_of_downlink_throughput_margin.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_uplink_throughput_margin": _spec(
        "distribution_of_uplink_throughput_margin",
        "Distribution of uplink throughput margin",
        "distribution",
        "Throughput",
        "UL margin histogram with conditional variants.",
        lambda run: _plot_margin_distribution(run, "ul"),
        "throughput/distribution_of_uplink_throughput_margin.png",
        _PROFILES_THESIS_PLUS,
    ),

    # Outage
    "estimated_outage_probability_over_time": _spec(
        "estimated_outage_probability_over_time",
        "Estimated outage probability over time",
        "time_series",
        "Outage",
        "Outage estimate over time with target and optional uncertainty curves.",
        _plot_outage_over_time,
        "outage/estimated_outage_probability_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_estimated_outage_probability": _spec(
        "distribution_of_estimated_outage_probability",
        "Distribution of estimated outage probability",
        "distribution",
        "Outage",
        "Outage estimate histogram.",
        _plot_outage_distribution,
        "outage/distribution_of_estimated_outage_probability.png",
        _PROFILES_THESIS_PLUS,
    ),
    "outage_margin_over_time": _spec(
        "outage_margin_over_time",
        "Outage margin over time",
        "time_series",
        "Outage",
        "Outage target minus outage estimate.",
        _plot_outage_margin_over_time,
        "outage/outage_margin_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_outage_margin": _spec(
        "distribution_of_outage_margin",
        "Distribution of outage margin",
        "distribution",
        "Outage",
        "Outage margin histogram.",
        _plot_outage_margin_distribution,
        "outage/distribution_of_outage_margin.png",
        _PROFILES_THESIS_PLUS,
    ),
    "required_energy_threshold_over_time": _spec(
        "required_energy_threshold_over_time",
        "Required energy threshold over time",
        "time_series",
        "Outage",
        "UL required energy threshold statistics over time.",
        _plot_required_energy_threshold_over_time,
        "outage/required_energy_threshold_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "mobile_energy_vs_required_energy_threshold": _spec(
        "mobile_energy_vs_required_energy_threshold",
        "Mobile terminal energy versus required energy threshold",
        "time_series",
        "Outage",
        "Residual energy and required threshold overlay.",
        _plot_mobile_energy_vs_required_threshold,
        "outage/mobile_energy_vs_required_energy_threshold.png",
        _PROFILES_THESIS_PLUS,
    ),

    # Constraints
    "any_downlink_minimum_rate_violation_over_time": _spec(
        "any_downlink_minimum_rate_violation_over_time",
        "Any downlink minimum-rate violation over time",
        "time_series",
        "Constraints",
        "Binary indicator for any DL violation each time step.",
        lambda run: _plot_constraint_indicator(run, "dl"),
        "constraints/any_downlink_minimum_rate_violation_over_time.png",
        _PROFILES_MIN,
    ),
    "any_uplink_minimum_rate_violation_over_time": _spec(
        "any_uplink_minimum_rate_violation_over_time",
        "Any uplink minimum-rate violation over time",
        "time_series",
        "Constraints",
        "Binary indicator for any UL violation each time step.",
        lambda run: _plot_constraint_indicator(run, "ul"),
        "constraints/any_uplink_minimum_rate_violation_over_time.png",
        _PROFILES_MIN,
    ),
    "any_infeasibility_over_time": _spec(
        "any_infeasibility_over_time",
        "Any infeasibility over time",
        "time_series",
        "Constraints",
        "Binary indicator for any infeasibility each time step.",
        lambda run: _plot_constraint_indicator(run, "all"),
        "constraints/any_infeasibility_over_time.png",
        _PROFILES_MIN,
    ),

    # Power
    "base_station_transmit_power_over_time": _spec(
        "base_station_transmit_power_over_time",
        "Base station transmit power over time",
        "time_series",
        "Power",
        "BS transmit power over time.",
        lambda run: _plot_power_over_time(run, "bs"),
        "power/base_station_transmit_power_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "mobile_terminal_transmit_power_over_time": _spec(
        "mobile_terminal_transmit_power_over_time",
        "Mobile terminal transmit power over time",
        "time_series",
        "Power",
        "MT transmit power over time.",
        lambda run: _plot_power_over_time(run, "mt"),
        "power/mobile_terminal_transmit_power_over_time.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_base_station_transmit_power": _spec(
        "distribution_of_base_station_transmit_power",
        "Distribution of base station transmit power",
        "distribution",
        "Power",
        "BS transmit power histogram.",
        lambda run: _plot_power_distribution(run, "bs"),
        "power/distribution_of_base_station_transmit_power.png",
        _PROFILES_THESIS_PLUS,
    ),
    "distribution_of_mobile_terminal_transmit_power": _spec(
        "distribution_of_mobile_terminal_transmit_power",
        "Distribution of mobile terminal transmit power",
        "distribution",
        "Power",
        "MT transmit power histogram.",
        lambda run: _plot_power_distribution(run, "mt"),
        "power/distribution_of_mobile_terminal_transmit_power.png",
        _PROFILES_THESIS_PLUS,
    ),
}


# ============================================================
# Plot manifest generation API (public)
# ============================================================

def _plot_profile(run: RunBundle) -> str:
    p = _cfg_str(run, "plot_profile", "thesis").strip().lower()
    if p not in {"minimal", "thesis", "debug", "exhaustive"}:
        p = "thesis"
    return p


def _spec_allowed_in_profile(spec: PlotSpec, profile: str) -> bool:
    return profile in set(spec.profiles)


def generate_all_plots(run: RunBundle) -> List[str]:
    """
    Generates plots and writes:
      - <run_dir>/plots/...
      - <run_dir>/plots.json
      - <run_dir>/plots_legacy.json

    Compatible with your current UI/report flow.
    """
    if not run.run_dir:
        raise ValueError("RunBundle.run_dir is missing; cannot generate plots.")

    cfg = run.config
    run_dir = Path(run.run_dir)
    plots_dir = run_dir / "plots"
    _ensure_dir(plots_dir)

    export_svg = bool(getattr(cfg, "export_svg", False))
    profile = _plot_profile(run)
    plot_mode = _plot_mode(run)

    manifest: Dict[str, Any] = {
        "schema_version": "4.0",
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "plots_dir": "plots",
        "plot_profile": profile,
        "plot_mode": plot_mode,
        "plot_annotations": _annotation_mode(run),
        "plots": [],
    }

    generated_paths: List[str] = []
    legacy_list: List[str] = []

    for plot_id in sorted(_PLOTS.keys()):
        spec = _PLOTS[plot_id]
        if not _spec_allowed_in_profile(spec, profile):
            continue

        fig: Optional[Figure] = None
        try:
            fig = spec.build(run)
        except Exception:
            fig = None

        if fig is None:
            continue

        out_png = plots_dir / spec.filename_png
        try:
            paths = _save_figure(fig, out_png, export_svg)
        except Exception:
            continue

        generated_paths.extend(paths)
        legacy_list.extend(paths)

        files_rel: List[str] = []
        for p in paths:
            pp = Path(p)
            if pp.suffix.lower() not in {".png", ".svg"}:
                continue
            try:
                files_rel.append(str(pp.relative_to(plots_dir)))
            except Exception:
                files_rel.append(pp.name)

        manifest["plots"].append(
            {
                "id": spec.plot_id,
                "title": spec.title,
                "kind": spec.kind,
                "category": spec.category,
                "description": spec.description,
                "primary_png": spec.filename_png,
                "primary_html": None,
                "files_png": files_rel,
                "files_html": [],
                "format": "png",
                "file": str(Path("plots") / spec.filename_png),
            }
        )

    # optimizer plots
    try:
        opt_paths = _generate_optimizer_plots(run, plots_dir, export_svg)
    except Exception:
        opt_paths = []

    for p in opt_paths:
        generated_paths.append(p)
        legacy_list.append(p)
        pp = Path(p)
        if pp.suffix.lower() != ".png":
            continue
        try:
            rel = str(pp.relative_to(plots_dir))
        except Exception:
            rel = pp.name
        manifest["plots"].append(
            {
                "id": pp.stem,
                "title": pp.stem.replace("_", " ").capitalize(),
                "kind": "optimizer",
                "category": "Optimizer",
                "description": "Optimizer diagnostic plot.",
                "primary_png": rel,
                "primary_html": None,
                "files_png": [rel],
                "files_html": [],
                "format": "png",
                "file": str(Path("plots") / rel),
            }
        )

    # Save manifests
    try:
        with (run_dir / "plots.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
    except Exception:
        pass

    try:
        with (run_dir / "plots_legacy.json").open("w", encoding="utf-8") as f:
            json.dump(legacy_list, f, indent=2)
    except Exception:
        pass

    return generated_paths


# ============================================================
# Backward compatibility helpers (public)
# ============================================================

def list_saved_plots(run_dir: Path) -> List[str]:
    run_dir = Path(run_dir)
    plots_dir = run_dir / "plots"
    if not plots_dir.exists():
        return []

    manifest = run_dir / "plots.json"
    if manifest.exists():
        j = _read_json(manifest)
        if isinstance(j, dict) and isinstance(j.get("plots"), list):
            out: List[str] = []
            for item in j["plots"]:
                if isinstance(item, dict):
                    primary = item.get("primary_png")
                    if isinstance(primary, str):
                        p = plots_dir / primary
                        if p.exists():
                            out.append(str(p))
            if out:
                return out

    legacy = run_dir / "plots_legacy.json"
    if legacy.exists():
        j = _read_json(legacy)
        if isinstance(j, list):
            out = []
            for s in j:
                try:
                    p = Path(s)
                    if p.exists() and p.suffix.lower() == ".png":
                        out.append(str(p))
                except Exception:
                    continue
            if out:
                return out

    return [str(p) for p in sorted(plots_dir.rglob("*.png"))]


def list_available_plot_ids_for_run(run: RunBundle) -> List[str]:
    profile = _plot_profile(run)
    ok: List[str] = []
    for pid, spec in _PLOTS.items():
        if not _spec_allowed_in_profile(spec, profile):
            continue
        try:
            fig = spec.build(run)
            if fig is not None:
                ok.append(pid)
        except Exception:
            continue
    return sorted(ok)
