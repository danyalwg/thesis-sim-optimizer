from __future__ import annotations

import json
import sys
import platform
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np

from models import SimConfig, SimOutputs, RunSummary, RunBundle


# -----------------------------
# Paths / versioning
# -----------------------------
# Bumped because we now:
# - strengthen optimizer reporting for thesis rigor:
#   * raw objective vs penalized score separation
#   * feasibility flags by constraint
#   * near-feasible distance reporting
#   * optional multi-seed validation summaries/tables
# - preserve compatibility with existing artifacts and UI
SCHEMA_VERSION = "2.8.0"


def _project_root_from_here() -> Path:
    return Path(__file__).resolve().parent.parent


def ensure_runs_root(runs_dir: Optional[Path] = None) -> Path:
    if runs_dir is None:
        runs_dir = _project_root_from_here() / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    return runs_dir


def _next_run_index(day_dir: Path) -> int:
    day_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in day_dir.iterdir() if p.is_dir() and "_run_" in p.name]
    idx = 0
    for p in existing:
        try:
            idx = max(idx, int(p.name.split("_run_")[-1]))
        except Exception:
            pass
    return idx + 1


def create_run_dir(runs_root: Optional[Path] = None) -> Tuple[Path, Path]:
    runs_root = ensure_runs_root(runs_root)
    now = datetime.now()

    day_dir = runs_root / now.strftime("%Y-%m-%d")
    run_idx = _next_run_index(day_dir)

    run_dir = day_dir / f"{now.strftime('%H-%M-%S')}_run_{run_idx:04d}"
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    return run_dir, plots_dir


# -----------------------------
# JSON helpers
# -----------------------------
def _json_dump(path: Path, obj: Any) -> None:
    """
    Pretty JSON for GUI viewing (stable ordering, UTF-8).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str, ensure_ascii=False)


def _json_load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _text_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


# -----------------------------
# Save level
# -----------------------------
def _save_level(cfg: SimConfig) -> str:
    """
    save_level:
      - minimal: small, clean run folder
      - standard: adds meta and preflight
      - debug: adds heavy artifacts (csv, diagnostics, environment, data quality, optimizer trials)
    """
    try:
        v = getattr(cfg, "save_level", None)
        if v is None:
            return "standard"
        v = str(v).strip().lower()
    except Exception:
        return "standard"

    if v not in {"minimal", "standard", "debug"}:
        return "standard"
    return v


def _should_save(level: str, what: str) -> bool:
    """
    Decide which artifacts are saved at each level.
    """
    always = {
        "params_json",
        "summary_json",
        "report_md",
        "timeseries_npz",
        "plots_manifest",
        "artifacts_index",
    }
    if what in always:
        return True

    if level == "minimal":
        return False

    if level == "standard":
        return what in {
            "preflight_json",
            "meta_json",
        }

    return what in {
        "preflight_json",
        "meta_json",
        "data_quality_json",
        "environment_json",
        "timeseries_csv",
        "aggregates_npz",
        "diagnostics_npz",
        "plots_legacy_json",
        "optimizer_trials_json",
        "optimizer_summary_json",
        "optimizer_validation_json",
        "optimizer_cache_index_json",
    }


# -----------------------------
# NPZ helpers (pickle-safe by design)
# -----------------------------
def _to_np_safe_array(v: Any) -> np.ndarray:
    """
    Convert arbitrary data to a numpy array that can be stored in NPZ safely with allow_pickle=False.
    """
    a0 = np.asarray(v)

    if a0.ndim == 0:
        try:
            f = float(a0)
            if np.isfinite(f):
                return np.asarray(f)
        except Exception:
            pass
        return np.asarray(str(a0), dtype="<U")

    if a0.dtype.kind in {"i", "u", "f", "b"}:
        return np.asarray(a0)

    if a0.dtype.kind in {"U", "S"}:
        return a0.astype("<U", copy=False)

    try:
        return a0.astype("<U")
    except Exception:
        flat = a0.reshape(-1)
        out = np.empty(flat.shape[0], dtype=object)
        for i in range(flat.shape[0]):
            try:
                out[i] = str(flat[i])
            except Exception:
                out[i] = "<unprintable>"
        return out.astype("<U").reshape(a0.shape)


def sanitize_arrays_for_npz(arrays: Dict[str, Any]) -> Dict[str, np.ndarray]:
    safe: Dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        try:
            safe[k] = _to_np_safe_array(v)
        except Exception:
            safe[k] = np.asarray(f"<failed_to_serialize:{k}>", dtype="<U")
    return safe


def save_arrays_npz(path: Path, arrays: Dict[str, Any]) -> None:
    safe = sanitize_arrays_for_npz(arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **safe)


def load_arrays_npz(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(str(path), allow_pickle=False)
    return {k: data[k] for k in data.files}


# -----------------------------
# Diagnostics / environment
# -----------------------------
def array_quality_stats(arrays: Dict[str, Any]) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    for k, v in arrays.items():
        a0 = np.asarray(v)
        if a0.size == 0:
            continue
        try:
            a = np.asarray(v, dtype=float)
            stats[k] = {
                "nan_frac": float(np.isnan(a).sum() / a.size),
                "inf_frac": float(np.isinf(a).sum() / a.size),
                "finite_frac": float(np.isfinite(a).sum() / a.size),
                "shape": list(a.shape),
                "dtype": str(a.dtype),
            }
        except Exception:
            stats[k] = {
                "nan_frac": None,
                "inf_frac": None,
                "finite_frac": None,
                "shape": list(a0.shape),
                "dtype": str(a0.dtype),
                "note": "non-numeric diagnostic (skipped numeric quality stats)",
            }
    return stats


def environment_info() -> Dict[str, str]:
    return {
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
    }


# -----------------------------
# Shape helper (CSV safety)
# -----------------------------
def _ensure_time_first(arr: np.ndarray, t: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    t = np.asarray(t)

    if arr.ndim != 2:
        return arr

    T = int(t.shape[0])
    if arr.shape[0] == T:
        return arr
    if arr.shape[1] == T:
        return arr.T
    return arr


def _get_any_key(d: Dict[str, Any], keys: List[str]) -> Optional[np.ndarray]:
    for k in keys:
        if k in d and d.get(k) is not None:
            try:
                return np.asarray(d.get(k))
            except Exception:
                return None
    return None


# -----------------------------
# CSV export (from timeseries)
# -----------------------------
def build_timeseries_csv(
    timeseries: Dict[str, Any],
    out_path: Path,
    extra_columns: Optional[List[str]] = None,
) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols: Dict[str, np.ndarray] = {}

    t = _get_any_key(timeseries, ["t"])
    if t is None or np.asarray(t).ndim != 1:
        t = None
        for _, v in timeseries.items():
            a = np.asarray(v)
            if a.ndim == 1 and a.shape[0] > 0:
                t = a
                break
        if t is None:
            t = np.arange(1)
    t = np.asarray(t).reshape(-1)
    T = int(t.shape[0])

    cols["t"] = t

    S_est: Optional[int] = None
    active_guess = _get_any_key(timeseries, ["active", "bs_active"])
    if active_guess is not None and np.asarray(active_guess).ndim == 2:
        ag = _ensure_time_first(np.asarray(active_guess), t)
        if ag.shape[0] == T:
            S_est = int(ag.shape[1])

    preferred_1d_keysets: Dict[str, List[str]] = {
        "j_idx": ["j_idx", "j"],
        "i_idx": ["i_idx", "i"],
        "cost_per_t": ["cost_per_t", "cost_t"],
        "PD_est": ["PD_est", "pd_est"],
        "dl_any_violation_t": ["dl_any_violation_t"],
        "ul_any_violation_t": ["ul_any_violation_t"],
        "infeasible_any_t": ["infeasible_any_t"],
    }

    for out_name, keys in preferred_1d_keysets.items():
        v = _get_any_key(timeseries, keys)
        if v is None:
            continue
        a = np.asarray(v)
        if a.ndim == 1 and int(a.shape[0]) == T:
            cols[out_name] = a

    common_2d_keysets: Dict[str, List[str]] = {
        "GDL": ["GDL", "gdl", "g_dl"],
        "GUL": ["GUL", "gul", "g_ul"],
        "mDL": ["mDL", "m_dl"],
        "mUL": ["mUL", "m_ul"],
        "Pbs": ["Pbs", "p_bs"],
        "P_bs_total": ["P_bs_total", "bs_total_power"],
        "bs_batt": ["bs_batt"],
        "solar_W": ["solar_W", "solar"],
        "grid_price": ["grid_price", "grid_price_t"],
        "eg_to_load": ["eg_to_load"],
        "eg_to_batt": ["eg_to_batt"],
        "ep_to_load": ["ep_to_load"],
        "ep_to_batt": ["ep_to_batt"],
        "eb_to_load": ["eb_to_load"],
        "active": ["active", "bs_active"],
        "capable": ["capable"],
    }

    mt_2d_keysets: Dict[str, List[str]] = {
        "RDL": ["RDL", "r_dl", "R_dl"],
        "RUL": ["RUL", "r_ul", "R_ul"],
        "Pmt": ["Pmt", "p_mt", "P_mt"],
        "E_mt": ["E_mt", "mt_energy", "E_m"],
        "Esat": ["Esat", "E_sat", "E_required", "e_sat_energy_ul"],
        "outage_ul_energy": ["outage_ul_energy", "outage_ul_energy_legacy", "outage_ul"],
        "dl_violation": ["dl_violation", "dl_viol"],
        "ul_violation": ["ul_violation", "ul_viol"],
        "mt_energy_deficit": ["mt_energy_deficit"],
    }

    def _is_bs_level(arr_tf: np.ndarray) -> bool:
        if S_est is None:
            return arr_tf.shape[1] <= 16
        return arr_tf.shape[1] == S_est

    for out_name, keys in common_2d_keysets.items():
        arr = _get_any_key(timeseries, keys)
        if arr is None:
            continue
        arr = np.asarray(arr)
        if arr.ndim != 2:
            continue
        arr_tf = _ensure_time_first(arr, t)
        if arr_tf.shape[0] != T:
            continue
        if not _is_bs_level(arr_tf):
            continue
        cols[f"{out_name}_macro"] = arr_tf[:, 0]
        if arr_tf.shape[1] > 1:
            cols[f"{out_name}_pico_mean"] = np.nanmean(arr_tf[:, 1:], axis=1)

    for out_name, keys in mt_2d_keysets.items():
        arr = _get_any_key(timeseries, keys)
        if arr is None:
            continue
        arr = np.asarray(arr)
        if arr.ndim != 2:
            continue
        arr_tf = _ensure_time_first(arr, t)
        if arr_tf.shape[0] != T:
            continue
        if _is_bs_level(arr_tf):
            continue
        cols[f"{out_name}_mean"] = np.nanmean(arr_tf, axis=1)

    if extra_columns:
        for k in extra_columns:
            arr = timeseries.get(k)
            if arr is None:
                continue
            arr = np.asarray(arr)
            if arr.ndim == 1 and int(arr.shape[0]) == T:
                cols[k] = arr
            elif arr.ndim == 2:
                arr_tf = _ensure_time_first(arr, t)
                if arr_tf.shape[0] != T:
                    continue
                cols[f"{k}_mean"] = np.nanmean(arr_tf, axis=1)

    bad = [k for k in list(cols.keys()) if np.asarray(cols[k]).ndim == 1 and int(len(cols[k])) != T]
    for k in bad:
        cols.pop(k, None)

    keys = list(cols.keys())

    with out_path.open("w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for i in range(T):
            row: List[str] = []
            for k in keys:
                val = cols[k][i]
                if isinstance(val, np.generic):
                    val = val.item()
                row.append(str(val))
            f.write(",".join(row) + "\n")

    return str(out_path)


# -----------------------------
# Generic scalar helpers
# -----------------------------
def _float_or_none(x: Any) -> Optional[float]:
    try:
        v = float(x)
        if not np.isfinite(v):
            return None
        return v
    except Exception:
        return None


def _int_or_none(x: Any) -> Optional[int]:
    try:
        v = int(float(x))
        return v
    except Exception:
        return None


def _boolish(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, np.integer)):
        return bool(int(x))
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            return None
        return bool(int(x))
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"true", "yes", "1", "y"}:
            return True
        if s in {"false", "no", "0", "n"}:
            return False
    return None


def _json_hashable(obj: Any) -> str:
    try:
        s = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:
        s = str(obj)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# -----------------------------
# Optimizer rigor helpers
# -----------------------------
def _extract_feasibility_flags_from_trial(tr: Dict[str, Any]) -> Dict[str, Optional[bool]]:
    """
    Normalize per-trial feasibility flags from heterogeneous trial schemas.
    """
    flags: Dict[str, Optional[bool]] = {
        "overall": None,
        "dl": None,
        "ul": None,
        "outage": None,
        "infeasible_fraction": None,
    }

    candidate_keys = [
        "feasibility_flags",
        "flags",
        "constraint_flags",
    ]
    block = None
    for k in candidate_keys:
        if isinstance(tr.get(k), dict):
            block = tr.get(k)
            break

    if isinstance(block, dict):
        flags["overall"] = _boolish(block.get("overall", block.get("feasible")))
        flags["dl"] = _boolish(block.get("dl", block.get("dl_ok", block.get("dl_feasible"))))
        flags["ul"] = _boolish(block.get("ul", block.get("ul_ok", block.get("ul_feasible"))))
        flags["outage"] = _boolish(block.get("outage", block.get("outage_ok", block.get("outage_feasible"))))
        flags["infeasible_fraction"] = _boolish(
            block.get("infeasible_fraction", block.get("infeasible_ok", block.get("infeasible_fraction_ok")))
        )

    if flags["overall"] is None:
        flags["overall"] = _boolish(tr.get("feasible", tr.get("feasible_soft", tr.get("is_feasible"))))

    return flags


def _extract_penalties_from_trial(tr: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """
    Normalize penalty breakdown when present.
    """
    out: Dict[str, Optional[float]] = {
        "penalty_total": None,
        "penalty_dl": None,
        "penalty_ul": None,
        "penalty_outage": None,
        "penalty_infeasible": None,
    }

    pblock = tr.get("penalties")
    if isinstance(pblock, dict):
        out["penalty_dl"] = _float_or_none(pblock.get("pen_dl", pblock.get("dl")))
        out["penalty_ul"] = _float_or_none(pblock.get("pen_ul", pblock.get("ul")))
        out["penalty_outage"] = _float_or_none(pblock.get("pen_outage", pblock.get("pen_out", pblock.get("outage"))))
        out["penalty_infeasible"] = _float_or_none(
            pblock.get("pen_infeasible", pblock.get("pen_inf", pblock.get("infeasible")))
        )

    out["penalty_total"] = _float_or_none(
        tr.get("penalty_total", tr.get("total_penalty", tr.get("penalty", tr.get("penalties_total"))))
    )

    # If not explicitly present, infer from penalized - raw if available
    raw = _float_or_none(
        tr.get("raw_objective", tr.get("objective_raw", tr.get("raw_cost", tr.get("total_cost", tr.get("cost")))))
    )
    penal = _float_or_none(tr.get("penalized", tr.get("penalized_score", tr.get("score"))))
    if out["penalty_total"] is None and raw is not None and penal is not None:
        out["penalty_total"] = float(max(0.0, penal - raw))

    return out


def _extract_trial_metrics(tr: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """
    Normalize key scalar metrics used for ranking/reporting.
    """
    return {
        "raw_objective": _float_or_none(
            tr.get("raw_objective", tr.get("objective_raw", tr.get("raw_cost", tr.get("total_cost", tr.get("cost")))))
        ),
        "total_cost": _float_or_none(tr.get("total_cost", tr.get("cost"))),
        "penalized_score": _float_or_none(tr.get("penalized_score", tr.get("penalized", tr.get("score")))),
        "dl_violation_rate": _float_or_none(tr.get("dl_violation_rate", tr.get("dl_rate"))),
        "ul_violation_rate": _float_or_none(tr.get("ul_violation_rate", tr.get("ul_rate"))),
        "outage_mean": _float_or_none(tr.get("outage_mean", tr.get("outage_proxy_mean", tr.get("out_mean")))),
        "infeasible_fraction": _float_or_none(tr.get("infeasible_fraction", tr.get("infeasible_frac"))),
        "near_feasible_distance": _float_or_none(tr.get("near_feasible_distance", tr.get("distance_to_feasible"))),
        "seed": _float_or_none(tr.get("seed")),
        "trial_index": _float_or_none(tr.get("trial_index", tr.get("trial", tr.get("idx")))),
    }


def _compute_near_feasible_distance_from_trial(tr: Dict[str, Any], cfg: SimConfig) -> Optional[float]:
    """
    Compute a normalized L1 distance to feasibility when explicit distance is absent.
    This does not replace optimizer scoring. It is for reporting and diagnostics.
    """
    explicit = _float_or_none(tr.get("near_feasible_distance", tr.get("distance_to_feasible")))
    if explicit is not None:
        return explicit

    dl_v = _float_or_none(tr.get("dl_violation_rate", tr.get("dl_rate")))
    ul_v = _float_or_none(tr.get("ul_violation_rate", tr.get("ul_rate")))
    out_m = _float_or_none(tr.get("outage_mean", tr.get("outage_proxy_mean", tr.get("out_mean"))))
    inf_f = _float_or_none(tr.get("infeasible_fraction", tr.get("infeasible_frac")))

    dl_tol = _float_or_none(getattr(cfg, "dl_vrate_tol", 1e-3))
    ul_tol = _float_or_none(getattr(cfg, "ul_vrate_tol", 1e-2))
    zeta = _float_or_none(getattr(cfg, "zeta", 0.0))
    outage_tol = _float_or_none(getattr(cfg, "outage_tol", 0.0))
    inf_tol = _float_or_none(getattr(cfg, "infeasible_frac_tol", 0.0))

    if any(v is None for v in [dl_v, ul_v, out_m, inf_f, dl_tol, ul_tol, zeta, outage_tol, inf_tol]):
        return None

    dl_ex = max(0.0, dl_v - dl_tol)
    ul_ex = max(0.0, ul_v - ul_tol)
    out_ex = max(0.0, out_m - (zeta + outage_tol))
    inf_ex = max(0.0, inf_f - inf_tol)

    # Normalize by tolerances (with floor to avoid exploding)
    ndl = dl_ex / max(dl_tol, 1e-9)
    nul = ul_ex / max(ul_tol, 1e-9)
    nout = out_ex / max(zeta + outage_tol, 1e-9 if (zeta + outage_tol) == 0 else 1.0)
    ninf = inf_ex / max(inf_tol, 1e-9)

    return float(ndl + nul + nout + ninf)


def _normalize_optimizer_trial_record(tr: Dict[str, Any], cfg: SimConfig) -> Dict[str, Any]:
    """
    Produce a stable, thesis-friendly trial record schema while preserving original fields.
    """
    tr0 = dict(tr or {})
    metrics = _extract_trial_metrics(tr0)
    penalties = _extract_penalties_from_trial(tr0)
    flags = _extract_feasibility_flags_from_trial(tr0)

    nfd = _compute_near_feasible_distance_from_trial(tr0, cfg)
    if metrics["near_feasible_distance"] is None and nfd is not None:
        metrics["near_feasible_distance"] = nfd

    trial_norm: Dict[str, Any] = dict(tr0)
    trial_norm.setdefault("raw_objective", metrics["raw_objective"])
    trial_norm.setdefault("total_cost", metrics["total_cost"])
    trial_norm.setdefault("penalized_score", metrics["penalized_score"])
    trial_norm.setdefault("dl_violation_rate", metrics["dl_violation_rate"])
    trial_norm.setdefault("ul_violation_rate", metrics["ul_violation_rate"])
    trial_norm.setdefault("outage_mean", metrics["outage_mean"])
    trial_norm.setdefault("infeasible_fraction", metrics["infeasible_fraction"])
    trial_norm.setdefault("near_feasible_distance", metrics["near_feasible_distance"])

    trial_norm["feasibility_flags"] = {
        "overall": flags["overall"],
        "dl": flags["dl"],
        "ul": flags["ul"],
        "outage": flags["outage"],
        "infeasible_fraction": flags["infeasible_fraction"],
    }

    trial_norm["penalty_breakdown"] = {
        "penalty_total": penalties["penalty_total"],
        "penalty_dl": penalties["penalty_dl"],
        "penalty_ul": penalties["penalty_ul"],
        "penalty_outage": penalties["penalty_outage"],
        "penalty_infeasible": penalties["penalty_infeasible"],
    }

    if "trial_cache_key" not in trial_norm:
        sig_payload = {
            "policy_params": tr0.get("policy_params", tr0.get("params")),
            "seed": tr0.get("seed"),
            "policy_bs": tr0.get("policy_bs"),
            "policy_mt": tr0.get("policy_mt"),
        }
        trial_norm["trial_cache_key"] = _json_hashable(sig_payload)

    return trial_norm


def _summarize_optimizer_trials(trials: List[Dict[str, Any]], cfg: SimConfig) -> Dict[str, Any]:
    """
    Build a compact scientific summary from normalized trial records.
    """
    if not trials:
        return {
            "n_trials": 0,
            "feasible_count": 0,
            "best_feasible_found": False,
            "raw_objective_stats": {},
            "penalized_score_stats": {},
            "near_feasible_distance_stats": {},
            "constraint_feasibility_rates": {},
        }

    norm = [_normalize_optimizer_trial_record(t, cfg) for t in trials]

    def _arr(key: str) -> np.ndarray:
        vals = []
        for t in norm:
            v = _float_or_none(t.get(key))
            if v is not None:
                vals.append(v)
        return np.asarray(vals, dtype=float) if vals else np.asarray([], dtype=float)

    def _stats(a: np.ndarray) -> Dict[str, Optional[float]]:
        if a.size == 0:
            return {"mean": None, "min": None, "max": None, "p05": None, "p50": None, "p95": None}
        return {
            "mean": float(np.mean(a)),
            "min": float(np.min(a)),
            "max": float(np.max(a)),
            "p05": float(np.percentile(a, 5)),
            "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
        }

    feasible_overall = np.asarray(
        [1.0 if _boolish(t.get("feasibility_flags", {}).get("overall")) else 0.0 for t in norm],
        dtype=float,
    )

    def _flag_rate(name: str) -> Optional[float]:
        vals = []
        for t in norm:
            ff = t.get("feasibility_flags", {})
            if not isinstance(ff, dict):
                continue
            b = _boolish(ff.get(name))
            if b is None:
                continue
            vals.append(1.0 if b else 0.0)
        if not vals:
            return None
        return float(np.mean(vals))

    feasible_count = int(np.sum(feasible_overall > 0.5))

    # Best feasible by raw objective, fallback by penalized score
    best_feasible = None
    feasible_trials = [t for t in norm if _boolish(t.get("feasibility_flags", {}).get("overall")) is True]
    if feasible_trials:
        feasible_trials_sorted = sorted(
            feasible_trials,
            key=lambda t: (
                _float_or_none(t.get("raw_objective")) if _float_or_none(t.get("raw_objective")) is not None else float("inf"),
                _float_or_none(t.get("penalized_score")) if _float_or_none(t.get("penalized_score")) is not None else float("inf"),
            ),
        )
        best_feasible = feasible_trials_sorted[0]

    near_sorted = sorted(
        norm,
        key=lambda t: (
            _float_or_none(t.get("near_feasible_distance")) if _float_or_none(t.get("near_feasible_distance")) is not None else float("inf"),
            _float_or_none(t.get("penalized_score")) if _float_or_none(t.get("penalized_score")) is not None else float("inf"),
        ),
    )

    best_near = near_sorted[0] if near_sorted else None

    return {
        "n_trials": int(len(norm)),
        "feasible_count": int(feasible_count),
        "feasible_rate": float(feasible_count / max(len(norm), 1)),
        "best_feasible_found": bool(best_feasible is not None),
        "best_feasible_raw_objective": _float_or_none(best_feasible.get("raw_objective")) if best_feasible else None,
        "best_feasible_penalized_score": _float_or_none(best_feasible.get("penalized_score")) if best_feasible else None,
        "best_feasible_trial_index": _int_or_none(best_feasible.get("trial_index")) if best_feasible else None,
        "best_near_feasible_distance": _float_or_none(best_near.get("near_feasible_distance")) if best_near else None,
        "best_near_feasible_trial_index": _int_or_none(best_near.get("trial_index")) if best_near else None,
        "raw_objective_stats": _stats(_arr("raw_objective")),
        "penalized_score_stats": _stats(_arr("penalized_score")),
        "near_feasible_distance_stats": _stats(_arr("near_feasible_distance")),
        "constraint_feasibility_rates": {
            "overall": _flag_rate("overall"),
            "dl": _flag_rate("dl"),
            "ul": _flag_rate("ul"),
            "outage": _flag_rate("outage"),
            "infeasible_fraction": _flag_rate("infeasible_fraction"),
        },
    }


def _extract_optimizer_validation_block(opt: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Accept several possible schemas for multi-seed validation metadata.
    """
    if not isinstance(opt, dict):
        return None
    for k in ["validation", "multi_seed_validation", "validation_results"]:
        v = opt.get(k)
        if isinstance(v, dict):
            return v
    return None


# -----------------------------
# Optimizer artifact helpers
# -----------------------------
def _split_optimizer_artifacts(meta: Dict[str, Any], cfg: SimConfig, run_dir: Path, save_level: str) -> Dict[str, Any]:
    """
    Split optimizer metadata into lightweight meta + optional debug artifacts.

    Debug can save:
      - optimizer_summary.json
      - optimizer_trials.json
      - optimizer_validation.json
      - optimizer_cache_index.json (if provided)
    """
    opt = meta.get("optimizer")
    if not isinstance(opt, dict):
        return meta

    opt0 = dict(opt)
    trials_raw = opt0.pop("trials", None)
    validation_block = _extract_optimizer_validation_block(opt0)
    cache_index_block = None
    for k in ["cache_index", "trial_cache", "cache"]:
        if isinstance(opt0.get(k), dict):
            cache_index_block = opt0[k]
            break

    # Normalize trial records for stronger scientific analysis
    normalized_trials: List[Dict[str, Any]] = []
    if isinstance(trials_raw, list):
        for tr in trials_raw:
            if isinstance(tr, dict):
                normalized_trials.append(_normalize_optimizer_trial_record(tr, cfg))

    derived_summary = _summarize_optimizer_trials(normalized_trials, cfg) if normalized_trials else {}

    summary = dict(opt0)
    summary["trial_reporting_schema"] = "normalized_v1"
    summary["n_trials_observed"] = int(len(normalized_trials))
    summary["derived_trial_summary"] = derived_summary

    if _should_save(save_level, "optimizer_summary_json"):
        _json_dump(run_dir / "optimizer_summary.json", summary)

    if normalized_trials:
        if _should_save(save_level, "optimizer_trials_json"):
            _json_dump(run_dir / "optimizer_trials.json", normalized_trials)
            summary["trials_file"] = "optimizer_trials.json"
            summary["n_trials_saved"] = int(len(normalized_trials))
        else:
            summary["trials_file"] = None
            summary["n_trials_saved"] = 0
    else:
        summary["trials_file"] = None
        summary["n_trials_saved"] = 0

    if isinstance(validation_block, dict):
        if _should_save(save_level, "optimizer_validation_json"):
            _json_dump(run_dir / "optimizer_validation.json", validation_block)
            summary["validation_file"] = "optimizer_validation.json"
        else:
            summary["validation_file"] = None

    if isinstance(cache_index_block, dict):
        # Keep lightweight cache stats in meta summary
        cache_stats = {
            "entries": _int_or_none(cache_index_block.get("entries", cache_index_block.get("n_entries"))),
            "hits": _int_or_none(cache_index_block.get("hits")),
            "misses": _int_or_none(cache_index_block.get("misses")),
            "hit_rate": _float_or_none(cache_index_block.get("hit_rate")),
        }
        summary["cache_stats"] = cache_stats
        if _should_save(save_level, "optimizer_cache_index_json"):
            _json_dump(run_dir / "optimizer_cache_index.json", cache_index_block)
            summary["cache_index_file"] = "optimizer_cache_index.json"
        else:
            summary["cache_index_file"] = None

    meta2 = dict(meta)
    meta2["optimizer"] = summary
    return meta2


# -----------------------------
# Artifacts index (for UI "Artifacts" tab)
# -----------------------------
def _file_entry(path: Path, kind: str, title: str, viewer: str, description: str = "") -> Dict[str, Any]:
    try:
        st = path.stat()
        size = st.st_size
        mtime = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
    except Exception:
        size = None
        mtime = None

    return {
        "kind": kind,
        "viewer": viewer,
        "title": title,
        "description": description,
        "path": str(path.name),
        "exists": bool(path.exists()),
        "bytes": size,
        "modified_at": mtime,
    }


def build_artifacts_index(run_dir: Path, save_level: str) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    artifacts: List[Dict[str, Any]] = []

    artifacts.append(_file_entry(run_dir / "report.md", "markdown", "Run report", "markdown",
                                 "Markdown report summarizing objective, constraints, feasibility, and diagnostics."))
    artifacts.append(_file_entry(run_dir / "summary.json", "json", "Summary", "json",
                                 "Key metrics, feasibility, penalties, and diagnosis."))
    artifacts.append(_file_entry(run_dir / "params.json", "json", "Parameters", "json", "Exact parameters used."))

    if (run_dir / "preflight.json").exists():
        artifacts.append(_file_entry(run_dir / "preflight.json", "json", "Preflight checks", "json", "Validation outputs."))
    if (run_dir / "meta.json").exists():
        artifacts.append(_file_entry(run_dir / "meta.json", "json", "Meta", "json", "Run metadata (including optimizer)."))
    if (run_dir / "data_quality.json").exists():
        artifacts.append(_file_entry(run_dir / "data_quality.json", "json", "Data quality", "json", "NaN/Inf stats."))
    if (run_dir / "environment.json").exists():
        artifacts.append(_file_entry(run_dir / "environment.json", "json", "Environment", "json", "System info."))
    if (run_dir / "timeseries.csv").exists():
        artifacts.append(_file_entry(run_dir / "timeseries.csv", "csv", "Timeseries CSV", "csv", "Wide CSV preview."))

    if (run_dir / "optimizer_summary.json").exists():
        artifacts.append(_file_entry(run_dir / "optimizer_summary.json", "json", "Optimizer summary", "json", "Optimization summary and derived trial statistics."))
    if (run_dir / "optimizer_trials.json").exists():
        artifacts.append(_file_entry(run_dir / "optimizer_trials.json", "json", "Optimizer trials", "json", "Normalized per-trial records with raw and penalized metrics."))
    if (run_dir / "optimizer_validation.json").exists():
        artifacts.append(_file_entry(run_dir / "optimizer_validation.json", "json", "Optimizer validation", "json", "Multi-seed validation results for top candidates."))
    if (run_dir / "optimizer_cache_index.json").exists():
        artifacts.append(_file_entry(run_dir / "optimizer_cache_index.json", "json", "Optimizer cache index", "json", "Cache statistics and entries (if enabled)."))

    artifacts.append(_file_entry(run_dir / "plots.json", "json", "Plots manifest", "json",
                                 "Plot registry used by the GUI plot viewer."))
    if (run_dir / "plots_legacy.json").exists():
        artifacts.append(_file_entry(run_dir / "plots_legacy.json", "json", "Legacy plot list", "json", "Compatibility only."))

    artifacts.append(_file_entry(run_dir / "timeseries.npz", "npz", "Timeseries NPZ", "npz", "Full-fidelity arrays."))
    if (run_dir / "aggregates.npz").exists():
        artifacts.append(_file_entry(run_dir / "aggregates.npz", "npz", "Aggregates NPZ", "npz", "Aggregate arrays."))
    if (run_dir / "diagnostics.npz").exists():
        artifacts.append(_file_entry(run_dir / "diagnostics.npz", "npz", "Diagnostics NPZ", "npz", "Intermediate arrays."))

    plots_dir = run_dir / "plots"
    artifacts.append(
        {
            "kind": "folder",
            "viewer": "folder",
            "title": "Plots directory",
            "description": "Folder containing saved plot images and/or interactive HTML.",
            "path": "plots",
            "exists": bool(plots_dir.exists()),
        }
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "run_dir": str(run_dir),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "save_level": save_level,
        "artifacts": artifacts,
    }


# -----------------------------
# Diagnosis helpers (constraint failures + suggested fixes)
# -----------------------------
def _diagnose_run(config: SimConfig, summary_dict: Dict[str, Any]) -> Dict[str, Any]:
    cfg = config.to_dict()
    s = dict(summary_dict or {})

    zeta = _float_or_none(cfg.get("zeta"))
    out_mean = _float_or_none(s.get("avg_outage_proxy"))
    pd_mean = _float_or_none(s.get("pd_est_mean"))
    dl_v = _float_or_none(s.get("dl_violation_rate"))
    ul_v = _float_or_none(s.get("ul_violation_rate"))

    fail_reasons: List[Dict[str, Any]] = []
    suggested: List[str] = []

    if zeta is not None:
        if out_mean is not None and out_mean > zeta:
            fail_reasons.append(
                {"constraint": "avg_outage_proxy <= outage target", "value": out_mean, "limit": zeta, "excess": out_mean - zeta}
            )
        elif pd_mean is not None and pd_mean > zeta:
            fail_reasons.append(
                {"constraint": "mean estimated outage probability <= outage target", "value": pd_mean, "limit": zeta, "excess": pd_mean - zeta}
            )

    if dl_v is not None and dl_v > 0:
        fail_reasons.append({"constraint": "downlink violation rate near zero", "value": dl_v, "limit": 0.0, "excess": dl_v})
    if ul_v is not None and ul_v > 0:
        fail_reasons.append({"constraint": "uplink violation rate near zero", "value": ul_v, "limit": 0.0, "excess": ul_v})

    def _score(fr: Dict[str, Any]) -> float:
        ex = _float_or_none(fr.get("excess"))
        return float(ex) if ex is not None else 0.0

    fail_reasons = sorted(fail_reasons, key=_score, reverse=True)

    if zeta is not None and out_mean is not None and out_mean > zeta:
        suggested.extend(
            [
                "Relax outage target or increase mobile terminal energy budget.",
                "Increase mt_E_init_mean and/or mt_E_max (mobile terminal battery capacity).",
                "Enable mobile terminal harvesting (mt_harvest_mean > 0) if scenario supports it.",
                "Reduce minimum uplink throughput requirement or reduce uplink user load.",
                "Increase uplink bandwidth or increase mobile terminal maximum transmit power if physically allowed.",
            ]
        )
    if ul_v is not None and ul_v > 0.01:
        suggested.extend(
            [
                "Reduce minimum uplink throughput requirement or increase uplink bandwidth.",
                "Increase mobile terminal maximum transmit power or improve channel gains.",
                "Reduce uplink user load.",
            ]
        )
    if dl_v is not None and dl_v > 0.01:
        suggested.extend(
            [
                "Reduce minimum downlink throughput requirement or increase downlink bandwidth.",
                "Increase base station maximum transmit power or improve channel gains.",
                "Reduce downlink user load.",
            ]
        )

    seen = set()
    suggested_fixes: List[str] = []
    for x in suggested:
        if x not in seen:
            suggested_fixes.append(x)
            seen.add(x)

    return {"fail_reasons": fail_reasons[:10], "suggested_fixes": suggested_fixes[:10]}


# -----------------------------
# Report helpers
# -----------------------------
def _md_table(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    body = rows[1:]
    out = []
    out.append("| " + " | ".join(header) + " |")
    out.append("| " + " | ".join(["---"] * len(header)) + " |")
    for r in body:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out) + "\n"


def _safe_percentile(x: np.ndarray, q: float) -> Optional[float]:
    try:
        a = np.asarray(x, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return None
        return float(np.percentile(a, q))
    except Exception:
        return None


def _safe_stat_line(x: np.ndarray) -> Dict[str, Optional[float]]:
    a = np.asarray(x, dtype=float).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"mean": None, "min": None, "max": None, "p05": None, "p50": None, "p95": None}
    return {
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "p05": _safe_percentile(a, 5.0),
        "p50": _safe_percentile(a, 50.0),
        "p95": _safe_percentile(a, 95.0),
    }


def _ts_1d(timeseries: Dict[str, Any], keys: List[str]) -> Optional[np.ndarray]:
    v = _get_any_key(timeseries, keys)
    if v is None:
        return None
    a = np.asarray(v)
    if a.ndim != 1:
        return None
    return a.reshape(-1)


def _ts_2d(timeseries: Dict[str, Any], keys: List[str], t: np.ndarray) -> Optional[np.ndarray]:
    v = _get_any_key(timeseries, keys)
    if v is None:
        return None
    a = np.asarray(v)
    if a.ndim != 2:
        return None
    return _ensure_time_first(a, t)


def _macro(arr2d: np.ndarray) -> np.ndarray:
    return np.asarray(arr2d)[:, 0]


def _pico_mean(arr2d: np.ndarray) -> np.ndarray:
    a = np.asarray(arr2d)
    if a.shape[1] <= 1:
        return a[:, 0]
    return np.nanmean(a[:, 1:], axis=1)


def _align_to_time_first(rate_2d: np.ndarray, t: np.ndarray) -> Optional[np.ndarray]:
    rate_2d = np.asarray(rate_2d)
    t = np.asarray(t).reshape(-1)
    if rate_2d.ndim != 2:
        return None
    if rate_2d.shape[0] == t.size:
        return rate_2d
    if rate_2d.shape[1] == t.size:
        return rate_2d.T
    return None


def _compute_any_violation_t_from_mt_rates(rate_mt: np.ndarray, t: np.ndarray, rmin: float) -> np.ndarray:
    rate_tf = _align_to_time_first(rate_mt, t)
    if rate_tf is None:
        return np.zeros(int(np.asarray(t).size), dtype=float)

    active = np.isfinite(rate_tf) & (rate_tf > 0.0)
    violated = active & (rate_tf < float(rmin))
    return np.any(violated, axis=1).astype(float)


def _top_k_worst_shortfall_mt(
    rate_mt: np.ndarray,
    assoc_bs: Optional[np.ndarray],
    t: np.ndarray,
    rmin: float,
    k: int = 10,
) -> List[Dict[str, Any]]:
    rate_tf = _align_to_time_first(rate_mt, t)
    if rate_tf is None:
        return []

    t = np.asarray(t).reshape(-1)
    T = int(t.size)
    if rate_tf.shape[0] != T:
        return []

    _, M = rate_tf.shape

    assoc: Optional[np.ndarray] = None
    if assoc_bs is not None:
        a = np.asarray(assoc_bs).reshape(-1)
        if a.size == M:
            assoc = a.astype(int)

    active = np.isfinite(rate_tf) & (rate_tf > 0.0)
    margin = np.full(rate_tf.shape, np.nan, dtype=float)
    margin[active] = rate_tf[active] - float(rmin)

    worst_margin_t = np.nanmin(margin, axis=1)
    order = np.argsort(worst_margin_t)

    out: List[Dict[str, Any]] = []
    for ti in order[:k]:
        mm = worst_margin_t[ti]
        if not np.isfinite(mm):
            continue
        mt_idx = int(np.nanargmin(margin[ti, :]))
        rec: Dict[str, Any] = {
            "time_step": int(ti),
            "t_value": float(t[ti]) if ti < t.size else float(ti),
            "worst_margin": float(mm),
            "mobile_terminal_index": mt_idx,
            "station_index": int(assoc[mt_idx]) if assoc is not None else None,
        }
        out.append(rec)

    return out


def _read_plots_manifest(run_dir: Path) -> Optional[Dict[str, Any]]:
    p = run_dir / "plots.json"
    if not p.exists():
        return None
    try:
        j = _json_load(p)
        if isinstance(j, dict):
            return j
    except Exception:
        return None
    return None


def _report_plot_index(run_dir: Path) -> str:
    j = _read_plots_manifest(run_dir)
    if not j:
        return "_No plots manifest found._\n"

    items = j.get("plots", [])
    if not isinstance(items, list) or not items:
        return "_No plots recorded in the manifest._\n"

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        cat = str(it.get("category", "Uncategorized"))
        grouped.setdefault(cat, []).append(it)

    lines: List[str] = []
    for cat in sorted(grouped.keys()):
        lines.append(f"### {cat}\n\n")
        for it in grouped[cat]:
            title = str(it.get("title", it.get("id", "")))
            desc = str(it.get("description", "")).strip()
            primary = str(it.get("primary_png", "")).strip()
            rel = f"`plots/{primary}`" if primary else "`(no file)`"
            if desc:
                lines.append(f"- **{title}**: {desc} ({rel})\n")
            else:
                lines.append(f"- **{title}** ({rel})\n")
        lines.append("\n")
    return "".join(lines)


def _read_optimizer_trials(run_dir: Path) -> List[Dict[str, Any]]:
    p = run_dir / "optimizer_trials.json"
    if not p.exists():
        return []
    try:
        j = _json_load(p)
        if isinstance(j, list):
            return j
    except Exception:
        return []
    return []


def _read_optimizer_validation(run_dir: Path) -> Optional[Dict[str, Any]]:
    p = run_dir / "optimizer_validation.json"
    if not p.exists():
        return None
    try:
        j = _json_load(p)
        if isinstance(j, dict):
            return j
    except Exception:
        return None
    return None


def _trial_sort_key_for_report(tr: Dict[str, Any]) -> Tuple[int, float, float, float]:
    ff = tr.get("feasibility_flags", {})
    overall = _boolish(ff.get("overall")) if isinstance(ff, dict) else _boolish(tr.get("feasible"))
    overall_rank = 0 if overall is True else 1

    raw_obj = _float_or_none(tr.get("raw_objective", tr.get("total_cost", tr.get("cost"))))
    penal = _float_or_none(tr.get("penalized_score", tr.get("penalized", tr.get("score"))))
    nfd = _float_or_none(tr.get("near_feasible_distance"))

    return (
        overall_rank,
        raw_obj if raw_obj is not None else float("inf"),
        penal if penal is not None else float("inf"),
        nfd if nfd is not None else float("inf"),
    )


def _optimizer_top_trials_table(trials: List[Dict[str, Any]], k: int = 10) -> str:
    if not trials:
        return "_Optimizer trials were not saved (or none exist)._ \n"

    scored = sorted([t for t in trials if isinstance(t, dict)], key=_trial_sort_key_for_report)

    rows = [[
        "Rank", "Feasible", "Raw objective", "Total cost", "Penalized score",
        "Near-feasible distance", "DL flag", "UL flag", "Outage flag", "Inf-frac flag"
    ]]

    for i, tr in enumerate(scored[:k], start=1):
        ff = tr.get("feasibility_flags", {})
        if not isinstance(ff, dict):
            ff = {}
        rows.append([
            str(i),
            str(ff.get("overall", tr.get("feasible", ""))),
            str(tr.get("raw_objective", "")),
            str(tr.get("total_cost", tr.get("cost", ""))),
            str(tr.get("penalized_score", tr.get("penalized", tr.get("score", "")))),
            str(tr.get("near_feasible_distance", "")),
            str(ff.get("dl", "")),
            str(ff.get("ul", "")),
            str(ff.get("outage", "")),
            str(ff.get("infeasible_fraction", "")),
        ])

    return _md_table(rows) + "\n"


def _optimizer_constraint_feasibility_table(trials: List[Dict[str, Any]]) -> str:
    if not trials:
        return "_No optimizer trial records available._\n"

    names = ["overall", "dl", "ul", "outage", "infeasible_fraction"]
    rows = [["Constraint flag", "Observed count", "True rate"]]

    for name in names:
        vals: List[float] = []
        for t in trials:
            ff = t.get("feasibility_flags", {})
            if not isinstance(ff, dict):
                continue
            b = _boolish(ff.get(name))
            if b is None:
                continue
            vals.append(1.0 if b else 0.0)
        if vals:
            rows.append([name, str(len(vals)), str(float(np.mean(vals)))])
        else:
            rows.append([name, "0", "N/A"])

    return _md_table(rows) + "\n"


def _optimizer_validation_tables(validation: Optional[Dict[str, Any]]) -> str:
    if not isinstance(validation, dict):
        return "_No multi-seed validation results saved._\n"

    lines: List[str] = []

    lines.append("### Validation Overview\n\n")
    rows = [["Key", "Value"]]
    for k in [
        "train_seed_set", "validation_seed_set", "top_k", "selection_rule",
        "n_candidates_evaluated", "n_candidates_validated"
    ]:
        if k in validation:
            rows.append([k, str(validation.get(k))])
    lines.append(_md_table(rows) + "\n")

    summary = validation.get("summary")
    if isinstance(summary, dict):
        lines.append("### Validation Summary Metrics\n\n")
        rows2 = [["Metric", "Value"]]
        for k in [
            "best_candidate_index",
            "best_validation_mean_penalized",
            "best_validation_worst_penalized",
            "best_validation_mean_raw_objective",
            "best_validation_worst_raw_objective",
            "best_validation_feasible_rate",
        ]:
            if k in summary:
                rows2.append([k, str(summary.get(k))])
        lines.append(_md_table(rows2) + "\n")

    candidates = validation.get("candidates")
    if isinstance(candidates, list) and candidates:
        lines.append("### Top Validated Candidates\n\n")
        rows3 = [[
            "Rank", "Candidate index", "Validation mean raw objective", "Validation worst raw objective",
            "Validation mean penalized", "Validation worst penalized", "Validation feasible rate"
        ]]
        for i, c in enumerate(candidates[:10], start=1):
            if not isinstance(c, dict):
                continue
            rows3.append([
                str(i),
                str(c.get("candidate_index", c.get("trial_index", ""))),
                str(c.get("validation_mean_raw_objective", c.get("mean_raw_objective", ""))),
                str(c.get("validation_worst_raw_objective", c.get("worst_raw_objective", ""))),
                str(c.get("validation_mean_penalized", c.get("mean_penalized", ""))),
                str(c.get("validation_worst_penalized", c.get("worst_penalized", ""))),
                str(c.get("validation_feasible_rate", c.get("feasible_rate", ""))),
            ])
        lines.append(_md_table(rows3) + "\n")

    return "".join(lines)


# -----------------------------
# Report (thesis-grade markdown)
# -----------------------------
def write_report_md(
    out_path: Path,
    config: SimConfig,
    preflight: Dict[str, Any],
    summary_dict: Dict[str, Any],
    data_quality: Dict[str, Any],
    env: Dict[str, str],
    run_dir: Path,
    meta: Optional[Dict[str, Any]] = None,
    timeseries: Optional[Dict[str, Any]] = None,
) -> None:
    cfg = config.to_dict()
    summ = dict(summary_dict or {})

    warnings = preflight.get("warnings", []) if isinstance(preflight, dict) else []
    errors = preflight.get("errors", []) if isinstance(preflight, dict) else []

    diag = summ.get("diagnosis", {}) if isinstance(summ.get("diagnosis", {}), dict) else {}
    save_level = _save_level(config)

    lines: List[str] = []
    lines.append("# Thesis Simulator Run Report\n\n")

    feasible = summ.get("feasible", None)
    objective = summ.get("objective", None)
    total_cost = summ.get("total_cost", None)
    penalized = summ.get("penalized", None)

    lines.append("## Executive Summary\n\n")
    ex_rows = [
        ["Item", "Value"],
        ["Feasible (according to run summary)", str(feasible)],
        ["Total cost", str(total_cost)],
        ["Objective value", str(objective)],
        ["Penalized score", str(penalized)],
        ["Save level", save_level],
        ["Plot profile", str(cfg.get("plot_profile", ""))],
        ["Plot annotations", str(cfg.get("plot_annotations", ""))],
    ]
    lines.append(_md_table(ex_rows) + "\n")

    lines.append("## Run Information\n\n")
    info_rows = [
        ["Field", "Value"],
        ["Run directory", f"`{run_dir}`"],
        ["Generated at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Schema version", f"`{SCHEMA_VERSION}`"],
        ["Preset", str(cfg.get("preset", ""))],
        ["Mode", str(cfg.get("mode", ""))],
        ["Seed", str(cfg.get("seed", ""))],
    ]
    lines.append(_md_table(info_rows) + "\n")

    if meta and isinstance(meta.get("optimizer"), dict):
        opt = meta["optimizer"]
        lines.append("## Optimizer Summary\n\n")
        opt_rows = [["Key", "Value"]]
        for k in [
            "best_feasible_found",
            "best_objective",
            "best_penalized",
            "trials_file",
            "n_trials_saved",
            "validation_file",
            "cache_index_file",
        ]:
            if k in opt:
                opt_rows.append([k, str(opt.get(k))])
        lines.append(_md_table(opt_rows) + "\n")

        # Derived summary from normalized trials
        dts = opt.get("derived_trial_summary")
        if isinstance(dts, dict):
            lines.append("### Derived Trial Summary (normalized)\n\n")
            rows = [["Metric", "Value"]]
            for k in [
                "n_trials",
                "feasible_count",
                "feasible_rate",
                "best_feasible_found",
                "best_feasible_raw_objective",
                "best_feasible_penalized_score",
                "best_feasible_trial_index",
                "best_near_feasible_distance",
                "best_near_feasible_trial_index",
            ]:
                if k in dts:
                    rows.append([k, str(dts.get(k))])
            lines.append(_md_table(rows) + "\n")

            cfr = dts.get("constraint_feasibility_rates")
            if isinstance(cfr, dict):
                rows2 = [["Constraint", "Feasibility rate"]]
                for kk in ["overall", "dl", "ul", "outage", "infeasible_fraction"]:
                    if kk in cfr:
                        rows2.append([kk, str(cfr.get(kk))])
                lines.append("### Constraint Feasibility Rates Across Trials\n\n")
                lines.append(_md_table(rows2) + "\n")

    lines.append("## Summary Metrics\n\n")
    metric_rows = [["Metric", "Value"]]
    for k in [
        "total_cost",
        "objective",
        "raw_objective",
        "penalized",
        "penalized_score",
        "penalty_total",
        "penalty_dl",
        "penalty_ul",
        "penalty_outage",
        "penalty_infeasible",
        "avg_outage_proxy",
        "outage_mean",
        "outage_excess",
        "pd_est_mean",
        "pd_est_max",
        "dl_violation_rate",
        "ul_violation_rate",
        "dl_any_violation_rate",
        "ul_any_violation_rate",
        "infeasible_fraction",
        "near_feasible_distance",
        "numerical_warning",
    ]:
        if k in summ:
            metric_rows.append([k, str(summ.get(k))])
    lines.append(_md_table(metric_rows) + "\n")

    lines.append("## Constraint Diagnosis\n\n")
    fr = diag.get("fail_reasons", []) if isinstance(diag, dict) else []
    fixes = diag.get("suggested_fixes", []) if isinstance(diag, dict) else []
    if fr:
        lines.append("### Top failing constraints\n\n")
        lines.append(
            _md_table([["Constraint", "Value", "Limit", "Excess"]] + [
                [str(x.get("constraint", "")), str(x.get("value", "")), str(x.get("limit", "")), str(x.get("excess", ""))]
                for x in fr[:10] if isinstance(x, dict)
            ]) + "\n"
        )
    else:
        lines.append("_No failing constraints detected from summary._\n\n")

    if fixes:
        lines.append("### Suggested fixes\n\n")
        for fx in fixes[:10]:
            lines.append(f"- {fx}\n")
        lines.append("\n")

    if timeseries and isinstance(timeseries, dict):
        lines.append("## Time Series Deep Dive\n\n")

        t = _ts_1d(timeseries, ["t"])
        if t is None:
            for _, v in timeseries.items():
                a = np.asarray(v)
                if a.ndim == 1 and a.size > 0:
                    t = a.reshape(-1)
                    break
        if t is None:
            t = np.arange(1, dtype=float)
        t = np.asarray(t).reshape(-1)

        cost_t = _ts_1d(timeseries, ["cost_per_t", "cost_t"])
        active_bs = _ts_2d(timeseries, ["active", "bs_active"], t)
        assoc_bs = _ts_1d(timeseries, ["assoc_bs", "assoc", "association_bs"])

        RDL_mt = _ts_2d(timeseries, ["RDL", "r_dl", "R_dl"], t)
        RUL_mt = _ts_2d(timeseries, ["RUL", "r_ul", "R_ul"], t)
        PD = _ts_1d(timeseries, ["PD_est", "pd_est", "PD"])

        Pbs = _ts_2d(timeseries, ["Pbs", "P_bs", "p_bs", "P_trans_s", "P_trans"], t)
        Pmt = _ts_2d(timeseries, ["Pmt", "P_mt", "p_mt", "P_trans_m"], t)
        E_mt = _ts_2d(timeseries, ["E_mt", "E_m", "mt_energy"], t)
        Esat = _ts_2d(timeseries, ["Esat", "E_sat", "E_required", "e_sat_energy_ul"], t)

        if active_bs is not None:
            af = np.nanmean(np.asarray(active_bs, dtype=float), axis=1)
            s_af = _safe_stat_line(af)
            rows = [["Metric", "Mean", "Min", "Max", "P05", "P50", "P95"]]
            rows.append(["Active base station fraction"] + [str(s_af[k]) for k in ["mean", "min", "max", "p05", "p50", "p95"]])
            lines.append("### Active Base Station Fraction\n\n")
            lines.append(_md_table(rows) + "\n")

        if cost_t is not None:
            s_cost = _safe_stat_line(cost_t)
            rows = [["Metric", "Mean", "Min", "Max", "P05", "P50", "P95"]]
            rows.append(["Cost per time step"] + [str(s_cost[k]) for k in ["mean", "min", "max", "p05", "p50", "p95"]])
            lines.append("### Cost per Time Step\n\n")
            lines.append(_md_table(rows) + "\n")

        RDL_min = _float_or_none(cfg.get("RDL_min"))
        RUL_min = _float_or_none(cfg.get("RUL_min"))
        zeta = _float_or_none(cfg.get("zeta"))

        if RDL_mt is not None and RDL_min is not None:
            dl_any = _compute_any_violation_t_from_mt_rates(RDL_mt, t, RDL_min)
            dl_rate = float(np.nanmean(dl_any)) if dl_any.size > 0 else None
            worst = _top_k_worst_shortfall_mt(RDL_mt, assoc_bs, t, RDL_min, k=10)

            lines.append("### Downlink Throughput and Violations\n\n")
            lines.append(_md_table([["Item", "Value"]] + [
                ["Minimum downlink throughput requirement", str(RDL_min)],
                ["Fraction of time steps with any downlink violation", str(dl_rate)],
            ]) + "\n")
            if worst:
                rows = [["Rank", "Time step", "t value", "Worst margin", "Base station index", "Mobile terminal index"]]
                for i, w in enumerate(worst, start=1):
                    rows.append([
                        str(i),
                        str(w.get("time_step")),
                        str(w.get("t_value")),
                        str(w.get("worst_margin")),
                        str(w.get("station_index")),
                        str(w.get("mobile_terminal_index")),
                    ])
                lines.append("Worst downlink shortfall events (most negative margins):\n\n")
                lines.append(_md_table(rows) + "\n")

        if RUL_mt is not None and RUL_min is not None:
            ul_any = _compute_any_violation_t_from_mt_rates(RUL_mt, t, RUL_min)
            ul_rate = float(np.nanmean(ul_any)) if ul_any.size > 0 else None
            worst = _top_k_worst_shortfall_mt(RUL_mt, assoc_bs, t, RUL_min, k=10)

            lines.append("### Uplink Throughput and Violations\n\n")
            lines.append(_md_table([["Item", "Value"]] + [
                ["Minimum uplink throughput requirement", str(RUL_min)],
                ["Fraction of time steps with any uplink violation", str(ul_rate)],
            ]) + "\n")
            if worst:
                rows = [["Rank", "Time step", "t value", "Worst margin", "Base station index", "Mobile terminal index"]]
                for i, w in enumerate(worst, start=1):
                    rows.append([
                        str(i),
                        str(w.get("time_step")),
                        str(w.get("t_value")),
                        str(w.get("worst_margin")),
                        str(w.get("station_index")),
                        str(w.get("mobile_terminal_index")),
                    ])
                lines.append("Worst uplink shortfall events (most negative margins):\n\n")
                lines.append(_md_table(rows) + "\n")

        if PD is not None and zeta is not None:
            s_pd = _safe_stat_line(PD)
            exceed = np.isfinite(PD) & (np.asarray(PD, dtype=float) > float(zeta))
            exceed_frac = float(np.mean(exceed)) if PD.size > 0 else None

            lines.append("### Outage Constraint Deep Dive\n\n")
            lines.append(_md_table([["Item", "Value"]] + [
                ["Outage target", str(zeta)],
                ["Fraction of time steps exceeding outage target", str(exceed_frac)],
                ["Estimated outage probability mean", str(s_pd["mean"])],
                ["Estimated outage probability max", str(s_pd["max"])],
                ["Estimated outage probability P95", str(s_pd["p95"])],
            ]) + "\n")

            idx = np.where(exceed)[0]
            if idx.size > 0:
                rows = [["Rank", "Time step", "t value", "Estimated outage probability"]]
                for i, ii in enumerate(idx[:10], start=1):
                    rows.append([str(i), str(int(ii)), str(float(t[ii]) if ii < t.size else float(ii)), str(float(PD[ii]))])
                lines.append("First outage target exceedances:\n\n")
                lines.append(_md_table(rows) + "\n")

        if Pbs is not None:
            s_macro = _safe_stat_line(_macro(Pbs))
            s_pico = _safe_stat_line(_pico_mean(Pbs))
            lines.append("### Base Station Transmit Power\n\n")
            lines.append(_md_table([["Series", "Mean", "Min", "Max", "P05", "P50", "P95"]] + [
                ["Macro base station"] + [str(s_macro[k]) for k in ["mean", "min", "max", "p05", "p50", "p95"]],
                ["Mean of pico base stations"] + [str(s_pico[k]) for k in ["mean", "min", "max", "p05", "p50", "p95"]],
            ]) + "\n")

        def _mt_summary(arr_tf: Optional[np.ndarray]) -> Optional[Dict[str, Optional[float]]]:
            if arr_tf is None:
                return None
            a = np.asarray(arr_tf, dtype=float)
            if a.ndim != 2:
                return None
            if a.shape[0] != t.size and a.shape[1] == t.size:
                a = a.T
            if a.shape[0] != t.size:
                return None
            mean_t = np.nanmean(a, axis=1)
            return _safe_stat_line(mean_t)

        s_pmt = _mt_summary(Pmt)
        if s_pmt is not None:
            lines.append("### Mobile Terminal Transmit Power (mean over mobile terminals)\n\n")
            lines.append(_md_table([["Metric", "Mean", "Min", "Max", "P05", "P50", "P95"]] + [
                ["Mobile terminal transmit power mean time series"] + [str(s_pmt[k]) for k in ["mean", "min", "max", "p05", "p50", "p95"]],
            ]) + "\n")

        s_emt = _mt_summary(E_mt)
        if s_emt is not None:
            lines.append("### Mobile Terminal Residual Energy (mean over mobile terminals)\n\n")
            lines.append(_md_table([["Metric", "Mean", "Min", "Max", "P05", "P50", "P95"]] + [
                ["Mobile terminal residual energy mean time series"] + [str(s_emt[k]) for k in ["mean", "min", "max", "p05", "p50", "p95"]],
            ]) + "\n")

        s_esat = _mt_summary(Esat)
        if s_esat is not None:
            lines.append("### Required Energy Threshold for Uplink Satisfaction (mean over mobile terminals)\n\n")
            lines.append(_md_table([["Metric", "Mean", "Min", "Max", "P05", "P50", "P95"]] + [
                ["Required energy threshold mean time series"] + [str(s_esat[k]) for k in ["mean", "min", "max", "p05", "p50", "p95"]],
            ]) + "\n")

    lines.append("## Preflight Checks\n\n")
    lines.append(f"- Errors: **{len(errors)}**\n")
    lines.append(f"- Warnings: **{len(warnings)}**\n\n")

    if errors:
        lines.append("### Errors\n\n")
        for e in errors:
            lines.append(f"- {e}\n")
        lines.append("\n")

    if warnings:
        lines.append("### Warnings\n\n")
        for w in warnings:
            lines.append(f"- {w}\n")
        lines.append("\n")

    lines.append("## Key Parameters\n\n")
    key_rows = [["Parameter", "Value"]]
    for k in [
        "RDL_min", "RUL_min", "zeta",
        "Pbs_max", "Pmt_max",
        "B_DL_macro", "B_UL_macro", "B_DL_pico", "B_UL_pico",
        "users_mean_macro_dl", "users_mean_macro_ul",
        "users_mean_pico_dl", "users_mean_pico_ul",
        "solar_mean", "solar_std", "grid_cost", "solar_cost",
        "bs_batt_init", "bs_batt_max", "mu_charge", "phi_discharge",
        "mt_E_init_mean", "mt_E_max", "mt_Emin",
        "save_level", "plot_profile", "plot_annotations",
    ]:
        if k in cfg:
            key_rows.append([k, str(cfg.get(k))])
    lines.append(_md_table(key_rows) + "\n")

    lines.append("## Plot Index\n\n")
    lines.append(_report_plot_index(Path(run_dir)))
    lines.append("\n")

    trials = _read_optimizer_trials(Path(run_dir))
    if trials:
        lines.append("## Optimizer Trials (Top Candidates)\n\n")
        lines.append(_optimizer_top_trials_table(trials, k=10))

        lines.append("## Optimizer Constraint Feasibility Across Trials\n\n")
        lines.append(_optimizer_constraint_feasibility_table(trials))

    validation = _read_optimizer_validation(Path(run_dir))
    if validation is not None:
        lines.append("## Multi-Seed Validation\n\n")
        lines.append(_optimizer_validation_tables(validation))

    if data_quality:
        lines.append("## Data Quality\n\n")
        for section_name, stats in data_quality.items():
            lines.append(f"### {section_name}\n\n")
            if not stats:
                lines.append("_No arrays found._\n\n")
                continue

            rows = [["Array", "Shape", "Dtype", "Finite", "NaN", "Inf", "Notes"]]
            for k, d in stats.items():
                finite = d.get("finite_frac", None)
                nanf = d.get("nan_frac", None)
                inff = d.get("inf_frac", None)
                shape = str(d.get("shape", ""))
                dtype = str(d.get("dtype", ""))

                if finite is None or nanf is None or inff is None:
                    rows.append([k, shape, dtype, "-", "-", "-", "non-numeric"])
                else:
                    rows.append([
                        k,
                        shape,
                        dtype,
                        f"{float(finite) * 100:.2f}%",
                        f"{float(nanf) * 100:.2f}%",
                        f"{float(inff) * 100:.2f}%",
                        "",
                    ])

            lines.append(_md_table(rows) + "\n")

    if env:
        lines.append("## Environment\n\n")
        env_rows = [["Key", "Value"]] + [[k, str(v)] for k, v in env.items()]
        lines.append(_md_table(env_rows) + "\n")

    _text_write(out_path, "".join(lines))


# -----------------------------
# Plots manifest (GUI needs a reliable registry)
# -----------------------------
def _infer_plots_manifest(plots_dir: Path) -> Dict[str, Any]:
    plots_dir = Path(plots_dir)

    found: Dict[str, Dict[str, Any]] = {}

    if plots_dir.exists():
        for p in sorted(plots_dir.rglob("*.png")):
            pid = p.stem
            rel = str(p.relative_to(plots_dir))
            cat = p.parent.name if p.parent != plots_dir else "Uncategorized"
            found.setdefault(pid, {})["png"] = rel
            found.setdefault(pid, {})["category"] = cat

        for p in sorted(plots_dir.rglob("*.html")):
            pid = p.stem
            rel = str(p.relative_to(plots_dir))
            cat = p.parent.name if p.parent != plots_dir else "Uncategorized"
            found.setdefault(pid, {})["html"] = rel
            found.setdefault(pid, {})["category"] = cat

    items: List[Dict[str, Any]] = []
    for pid in sorted(found.keys()):
        title = pid.replace("_", " ").strip() or pid
        png = str(found[pid].get("png", ""))
        htmlf = str(found[pid].get("html", ""))
        cat = str(found[pid].get("category", "Uncategorized"))

        entry: Dict[str, Any] = {
            "id": pid,
            "title": title,
            "kind": "image" if png else ("interactive" if htmlf else "unknown"),
            "category": cat,
            "description": "",
            "primary_png": png,
            "primary_html": htmlf,
            "files_png": [png] if png else [],
            "files_html": [htmlf] if htmlf else [],
            "format": "png" if png else ("html" if htmlf else ""),
            "file": str(Path("plots") / (png if png else htmlf)) if (png or htmlf) else "",
        }
        items.append(entry)

    return {
        "schema_version": "3.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "plots_dir": "plots",
        "plots": items,
    }


# -----------------------------
# Summary enrichment (from outputs.diagnostics)
# -----------------------------
def _scalar_from_np(v: Any) -> Optional[float]:
    try:
        a = np.asarray(v).reshape(-1)
        if a.size == 0:
            return None
        x = a[0]
        if isinstance(x, (str, bytes)):
            return None
        xf = float(x)
        return xf if np.isfinite(xf) else None
    except Exception:
        return None


def _bool_from_np(v: Any) -> Optional[bool]:
    try:
        a = np.asarray(v).reshape(-1)
        if a.size == 0:
            return None
        x = a[0]
        if isinstance(x, (str, bytes)):
            return None
        xi = int(float(x))
        return bool(xi)
    except Exception:
        return None


def _enrich_summary_dict_from_outputs(summary: RunSummary, outputs: SimOutputs, cfg: SimConfig) -> Dict[str, Any]:
    summ = summary.to_dict()
    diag = outputs.diagnostics if isinstance(outputs.diagnostics, dict) else {}
    agg = outputs.aggregates if isinstance(outputs.aggregates, dict) else {}
    ts = outputs.timeseries if isinstance(outputs.timeseries, dict) else {}

    # Fill common optimizer/run-summary fields if missing
    for k in [
        "objective", "raw_objective", "penalized", "penalized_score",
        "penalty_total", "penalty_dl", "penalty_ul", "penalty_outage", "penalty_infeasible",
        "outage_mean", "outage_excess", "near_feasible_distance"
    ]:
        if summ.get(k, None) is None:
            v = _scalar_from_np(diag.get(k, None))
            if v is not None:
                summ[k] = v

    if summ.get("feasible", None) is None:
        v = _bool_from_np(diag.get("feasible", None))
        if v is not None:
            summ["feasible"] = v

    # Compatibility aliases
    if summ.get("penalized", None) is None and summ.get("penalized_score", None) is not None:
        summ["penalized"] = summ["penalized_score"]
    if summ.get("penalized_score", None) is None and summ.get("penalized", None) is not None:
        summ["penalized_score"] = summ["penalized"]

    if summ.get("raw_objective", None) is None:
        # Most runs use total_cost as raw objective
        if summ.get("total_cost", None) is not None:
            try:
                summ["raw_objective"] = float(summ["total_cost"])
            except Exception:
                pass

    if summ.get("outage_mean", None) is None and summ.get("avg_outage_proxy", None) is not None:
        try:
            summ["outage_mean"] = float(summ["avg_outage_proxy"])
        except Exception:
            pass

    if summ.get("outage_excess", None) is None:
        try:
            zeta = float(getattr(cfg, "zeta", 0.0))
            om = summ.get("outage_mean", None)
            if om is not None:
                summ["outage_excess"] = max(0.0, float(om) - zeta)
        except Exception:
            pass

    # Add richer summary diagnostics requested for thesis defensibility
    active = _get_any_key(ts, ["active", "bs_active"])
    if active is not None and np.asarray(active).ndim == 2:
        a = np.asarray(active, dtype=float)
        # Use time-first if obvious, otherwise just compute elementwise stats
        active_frac_t = np.nanmean(a, axis=0) if a.shape[0] <= a.shape[1] else np.nanmean(a, axis=1)
        try:
            summ.setdefault("active_fraction_mean", float(np.nanmean(active_frac_t)))
            summ.setdefault("active_fraction_std", float(np.nanstd(active_frac_t)))
            uniq = np.unique(np.round(active_frac_t[np.isfinite(active_frac_t)], 12))
            summ.setdefault("active_fraction_unique_values", [float(x) for x in uniq.tolist()[:200]])
        except Exception:
            pass

    pd_est = _get_any_key(ts, ["PD_est", "pd_est"])
    if pd_est is not None and np.asarray(pd_est).ndim == 1:
        try:
            p = np.asarray(pd_est, dtype=float).reshape(-1)
            uniq = np.unique(np.round(p[np.isfinite(p)], 12))
            summ.setdefault("pd_est_unique_values", [float(x) for x in uniq.tolist()[:500]])
            summ.setdefault("pd_est_mean", float(np.nanmean(p)))
            summ.setdefault("pd_est_max", float(np.nanmax(p)))
        except Exception:
            pass

    # Counts from timeseries if present
    for src_key, dst_key in [
        ("dl_violation", "dl_violation_count"),
        ("ul_violation", "ul_violation_count"),
        ("outage_event_t", "outage_event_count"),
    ]:
        arr = _get_any_key(ts, [src_key])
        if arr is None:
            continue
        try:
            a = np.asarray(arr, dtype=float)
            summ.setdefault(dst_key, int(np.nansum(a > 0.5)))
        except Exception:
            pass

    # Pull binding and clipping rates from diagnostics when present
    diag_map = {
        "constraint_binding_rate__mt_energy_deficit_t_rate": "energy_constraint_binding_rate_mt",
        "constraint_binding_rate__bs_battery_empty_t_rate": "energy_constraint_binding_rate_bs",
    }
    for dk, sk in diag_map.items():
        if summ.get(sk, None) is None:
            v = _scalar_from_np(diag.get(dk))
            if v is not None:
                summ[sk] = v

    # Explicit clipping rates if engine exported them in diagnostics
    for src, dst in [
        ("power_clip_rate_bs_min", "power_clip_rate_bs_min"),
        ("power_clip_rate_bs_max", "power_clip_rate_bs_max"),
        ("power_clip_rate_mt_min", "power_clip_rate_mt_min"),
        ("power_clip_rate_mt_max", "power_clip_rate_mt_max"),
        ("zero_user_dl_fraction", "zero_user_dl_fraction"),
        ("zero_user_ul_fraction", "zero_user_ul_fraction"),
    ]:
        if summ.get(dst, None) is None:
            v = _scalar_from_np(diag.get(src))
            if v is not None:
                summ[dst] = v

    # Fallback zero-user fractions from aggregates if present
    if summ.get("zero_user_dl_fraction", None) is None:
        v = _scalar_from_np(agg.get("dl_zero_user_fraction"))
        if v is not None:
            summ["zero_user_dl_fraction"] = v
    if summ.get("zero_user_ul_fraction", None) is None:
        v = _scalar_from_np(agg.get("ul_zero_user_fraction"))
        if v is not None:
            summ["zero_user_ul_fraction"] = v

    return summ


# -----------------------------
# Save / Load
# -----------------------------
def save_run_bundle(
    config: SimConfig,
    preflight: Dict[str, Any],
    outputs: SimOutputs,
    summary: RunSummary,
    runs_root: Optional[Path] = None,
    plots_generated: Optional[List[str]] = None,
) -> RunBundle:
    """
    Saves what is needed for the UI and analysis, with save_level controlling noise.
    """
    run_dir, plots_dir = create_run_dir(runs_root)
    level = _save_level(config)

    meta = dict(outputs.meta) if isinstance(outputs.meta, dict) else {}
    meta["schema_version"] = SCHEMA_VERSION
    meta["saved_at"] = datetime.now().isoformat(timespec="seconds")
    meta["save_level"] = level

    # Split and normalize optimizer artifacts with cfg-aware trial normalization
    meta = _split_optimizer_artifacts(meta, config, run_dir, level)

    summary_dict = _enrich_summary_dict_from_outputs(summary, outputs, config)
    try:
        diagnosis = _diagnose_run(config, summary_dict)
    except Exception:
        diagnosis = {"fail_reasons": [], "suggested_fixes": []}
    summary_dict["diagnosis"] = diagnosis
    summary_dict["save_level"] = level

    if _should_save(level, "params_json"):
        _json_dump(run_dir / "params.json", config.to_dict())
    if _should_save(level, "summary_json"):
        _json_dump(run_dir / "summary.json", summary_dict)

    if _should_save(level, "preflight_json"):
        _json_dump(run_dir / "preflight.json", preflight)
    if _should_save(level, "meta_json"):
        _json_dump(run_dir / "meta.json", meta)

    dq: Dict[str, Any] = {}
    env: Dict[str, str] = {}

    if _should_save(level, "data_quality_json"):
        dq = {
            "timeseries": array_quality_stats(outputs.timeseries),
            "aggregates": array_quality_stats(outputs.aggregates),
            "diagnostics": array_quality_stats(outputs.diagnostics),
        }
        _json_dump(run_dir / "data_quality.json", dq)

    if _should_save(level, "environment_json"):
        env = environment_info()
        _json_dump(run_dir / "environment.json", env)

    if _should_save(level, "timeseries_npz"):
        save_arrays_npz(run_dir / "timeseries.npz", outputs.timeseries)

    if _should_save(level, "aggregates_npz"):
        save_arrays_npz(run_dir / "aggregates.npz", outputs.aggregates)

    if _should_save(level, "diagnostics_npz"):
        save_arrays_npz(run_dir / "diagnostics.npz", outputs.diagnostics)

    timeseries_csv: Optional[str]
    if _should_save(level, "timeseries_csv"):
        timeseries_csv = build_timeseries_csv(outputs.timeseries, run_dir / "timeseries.csv")
    else:
        timeseries_csv = None

    if _should_save(level, "report_md"):
        if not dq:
            dq = {}
        if not env:
            env = {}
        write_report_md(
            run_dir / "report.md",
            config,
            preflight if isinstance(preflight, dict) else {},
            summary_dict,
            dq,
            env,
            run_dir,
            meta=meta,
            timeseries=outputs.timeseries,
        )

    plots_manifest_path = run_dir / "plots.json"
    if not plots_manifest_path.exists():
        try:
            manifest = _infer_plots_manifest(plots_dir)
            _json_dump(plots_manifest_path, manifest)
        except Exception:
            pass

    if plots_generated and _should_save(level, "plots_legacy_json"):
        try:
            _json_dump(run_dir / "plots_legacy.json", plots_generated)
        except Exception:
            pass

    if _should_save(level, "artifacts_index"):
        try:
            artifacts = build_artifacts_index(run_dir, level)
            _json_dump(run_dir / "artifacts.json", artifacts)
        except Exception:
            pass

    return RunBundle(
        config=config,
        preflight=preflight if isinstance(preflight, dict) else {},
        outputs=outputs,
        summary=summary,
        timeseries_csv=timeseries_csv,
        run_dir=str(run_dir),
        plots_dir=str(plots_dir),
    )


def load_run_bundle(run_dir: Path) -> RunBundle:
    """
    Load a run bundle robustly.

    With save_level=minimal, some files may not exist.
    This loader tolerates missing optional artifacts and still loads what it can.
    """
    run_dir = Path(run_dir).resolve()
    plots_dir = run_dir / "plots"

    cfg_dict = _json_load(run_dir / "params.json") if (run_dir / "params.json").exists() else {}
    config = SimConfig.from_dict(cfg_dict) if cfg_dict else SimConfig.from_dict({})

    preflight = _json_load(run_dir / "preflight.json") if (run_dir / "preflight.json").exists() else {"warnings": [], "errors": []}
    summary_dict = _json_load(run_dir / "summary.json") if (run_dir / "summary.json").exists() else {}

    meta_path = run_dir / "meta.json"
    meta = _json_load(meta_path) if meta_path.exists() else {}

    # Merge optimizer summary if split to separate file
    opt_summary_path = run_dir / "optimizer_summary.json"
    if opt_summary_path.exists():
        try:
            opt_summary = _json_load(opt_summary_path)
            meta_opt = meta.get("optimizer")
            if not isinstance(meta_opt, dict):
                meta["optimizer"] = opt_summary
            else:
                merged = dict(meta_opt)
                merged.update(opt_summary)
                meta["optimizer"] = merged
        except Exception:
            pass

    # Annotate presence of validation/cache files if they exist
    if (run_dir / "optimizer_validation.json").exists():
        meta.setdefault("optimizer", {})
        if isinstance(meta.get("optimizer"), dict):
            meta["optimizer"].setdefault("validation_file", "optimizer_validation.json")
    if (run_dir / "optimizer_cache_index.json").exists():
        meta.setdefault("optimizer", {})
        if isinstance(meta.get("optimizer"), dict):
            meta["optimizer"].setdefault("cache_index_file", "optimizer_cache_index.json")

    summary_clean = dict(summary_dict)
    summary_clean.pop("diagnosis", None)
    if summary_clean:
        try:
            summary = RunSummary(**summary_clean)
        except Exception:
            summary = RunSummary(**{})
    else:
        summary = RunSummary(**{})

    timeseries = load_arrays_npz(run_dir / "timeseries.npz")
    aggregates = load_arrays_npz(run_dir / "aggregates.npz")
    diagnostics = load_arrays_npz(run_dir / "diagnostics.npz")

    outputs = SimOutputs(
        meta=meta,
        timeseries=timeseries,
        aggregates=aggregates,
        diagnostics=diagnostics,
    )

    ts_csv_path = run_dir / "timeseries.csv"
    ts_csv = str(ts_csv_path) if ts_csv_path.exists() else None

    artifacts_path = run_dir / "artifacts.json"
    if not artifacts_path.exists():
        try:
            level = _save_level(config)
            _json_dump(artifacts_path, build_artifacts_index(run_dir, level))
        except Exception:
            pass

    plots_manifest_path = run_dir / "plots.json"
    if not plots_manifest_path.exists():
        try:
            manifest = _infer_plots_manifest(plots_dir)
            _json_dump(plots_manifest_path, manifest)
        except Exception:
            pass

    return RunBundle(
        config=config,
        preflight=preflight if isinstance(preflight, dict) else {"warnings": [], "errors": []},
        outputs=outputs,
        summary=summary,
        timeseries_csv=ts_csv,
        run_dir=str(run_dir),
        plots_dir=str(plots_dir),
    )
