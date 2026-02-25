from __future__ import annotations

import json
import traceback
import html
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

import numpy as np

from PyQt6.QtCore import Qt, QObject, QThread, pyqtSignal, QSize, QUrl
from PyQt6.QtGui import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QMessageBox,
    QScrollArea,
    QGroupBox,
    QFormLayout,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QProgressBar,
    QTabWidget,
    QDialog,
    QDialogButtonBox,
    QPlainTextEdit,
    QLineEdit,
    QTextBrowser,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
)

# Matplotlib embedding (fallback / optional)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

# Optional: QWebEngineView for Plotly HTML interactivity
try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView  # type: ignore

    _HAS_WEBENGINE = True
except Exception:
    QWebEngineView = None  # type: ignore
    _HAS_WEBENGINE = False

from config_schema import get_param_groups, ParamSpec, default_config_dict
from models import SimConfig, RunBundle
from validators import validate_config
from sim_engine import run_simulation, run_trial, sample_params
from metrics import compute_run_summary
from run_manager import save_run_bundle, load_run_bundle, ensure_runs_root

from plotting import (
    generate_all_plots,
    build_interactive_figure,
    list_saved_plots,
)

# Optional: lazy-generate plotly html when opening an older run
try:
    from plotting import build_plotly_html  # type: ignore

    _HAS_BUILD_PLOTLY_HTML = True
except Exception:
    build_plotly_html = None  # type: ignore
    _HAS_BUILD_PLOTLY_HTML = False


# --------------------------------------------------------------------------------------
# Project paths (NO hard-coded absolute paths)
# --------------------------------------------------------------------------------------
def _project_root_from_here() -> Path:
    # src/ui_pyqt.py -> project root is ../
    return Path(__file__).resolve().parent.parent


def _runs_root() -> Path:
    return ensure_runs_root(_project_root_from_here() / "runs")


def _presets_root() -> Path:
    return _project_root_from_here() / "presets"


def _now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        if not np.isfinite(x):
            return default
        return x
    except Exception:
        return default


def _read_json_file_any(path: Path) -> Any:
    try:
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _read_json_file(path: Path) -> Dict[str, Any]:
    obj = _read_json_file_any(path)
    return obj if isinstance(obj, dict) else {}


def _read_text_file(path: Path, max_chars: int = 2_000_000) -> str:
    try:
        if not path.exists():
            return ""
        s = path.read_text(encoding="utf-8", errors="replace")
        if len(s) > max_chars:
            return s[:max_chars] + "\n\n[... truncated ...]"
        return s
    except Exception:
        return ""


def _preset_file_for_name(preset_name: str) -> Path:
    return _presets_root() / f"{preset_name}.json"


def _load_preset_patch(preset_name: str) -> Dict[str, Any]:
    name = str(preset_name or "").strip()
    if not name:
        return {}
    return _read_json_file(_preset_file_for_name(name))


def _load_manual_config() -> Dict[str, Any]:
    manual_name = "Manual (no preset)"
    manual_path = _preset_file_for_name(manual_name)
    data = _read_json_file(manual_path)
    if data:
        return data
    return default_config_dict()


def _build_config_from_preset(preset_name: str) -> Dict[str, Any]:
    base = _load_manual_config()
    overlay = _load_preset_patch(preset_name)

    if not isinstance(base, dict):
        base = {}
    if not isinstance(overlay, dict):
        overlay = {}

    base.update(overlay)
    base["preset"] = str(preset_name or "").strip() or base.get("preset", "Manual (no preset)")
    return base


def _fmt_float(x: Any, default: str = "n/a") -> str:
    try:
        v = float(x)
        if not np.isfinite(v):
            return default
        if abs(v) >= 1e6 or (abs(v) > 0 and abs(v) < 1e-4):
            return f"{v:.3e}"
        return f"{v:.6g}"
    except Exception:
        return default


def _markdown_to_html(md_text: str) -> str:
    """
    Render markdown for QTextBrowser.
    - If the `markdown` package is installed, use it.
    - Otherwise fallback to a safe <pre> escaped view.
    """
    md = md_text or ""
    try:
        import markdown  # type: ignore

        html_body = markdown.markdown(
            md,
            extensions=[
                "fenced_code",
                "tables",
                "sane_lists",
                "toc",
            ],
            output_format="html5",
        )
        css = """
        <style>
          body { font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; line-height: 1.35; padding: 10px; }
          h1,h2,h3 { margin-top: 18px; }
          code, pre { font-family: Consolas, 'Courier New', monospace; }
          pre { background: #f6f8fa; padding: 10px; border-radius: 8px; overflow-x: auto; }
          table { border-collapse: collapse; margin: 8px 0; }
          th, td { border: 1px solid #ddd; padding: 6px 10px; }
          th { background: #f0f0f0; }
          a { color: #0969da; text-decoration: none; }
          a:hover { text-decoration: underline; }
        </style>
        """
        return f"<!doctype html><html><head>{css}</head><body>{html_body}</body></html>"
    except Exception:
        escaped = html.escape(md)
        css = """
        <style>
          body { font-family: Consolas, 'Courier New', monospace; padding: 10px; white-space: pre-wrap; }
        </style>
        """
        return f"<!doctype html><html><head>{css}</head><body><pre>{escaped}</pre></body></html>"


# --------------------------------------------------------------------------------------
# Helper dialogs
# --------------------------------------------------------------------------------------
class InfoDialog(QDialog):
    """A richer info dialog than tooltips for parameter explanations."""

    def __init__(self, title: str, body: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 520)

        root = QVBoxLayout(self)

        txt = QPlainTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText(body)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        txt.setFont(mono)
        root.addWidget(txt, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept)
        root.addWidget(buttons)


class CompareRunsDialog(QDialog):
    """
    Simple run-comparison tool:
      - user selects multiple run directories
      - loads RunBundle summaries
      - prints a comparison table in monospace text
    """

    def __init__(self, run_dirs: List[Path], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Compare Runs")
        self.resize(980, 640)

        self._run_dirs = run_dirs[:]

        root = QVBoxLayout(self)

        root.addWidget(QLabel("Select runs to compare (Ctrl/Shift multi-select):"))

        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        root.addWidget(self.list, stretch=1)

        for d in self._run_dirs:
            item = QListWidgetItem(str(d))
            item.setData(Qt.ItemDataRole.UserRole, str(d))
            self.list.addItem(item)

        btn_row = QHBoxLayout()
        self.btn_compare = QPushButton("Compare selected")
        self.btn_open = QPushButton("Open selected folder")
        btn_row.addWidget(self.btn_compare)
        btn_row.addWidget(self.btn_open)
        btn_row.addStretch(1)
        root.addLayout(btn_row)

        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(mono)
        root.addWidget(self.out, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        root.addWidget(buttons)

        self.btn_compare.clicked.connect(self._compare)
        self.btn_open.clicked.connect(self._open_selected)

    def _selected_dirs(self) -> List[Path]:
        out: List[Path] = []
        for item in self.list.selectedItems():
            p = item.data(Qt.ItemDataRole.UserRole)
            if p:
                out.append(Path(str(p)))
        return out

    def _open_selected(self) -> None:
        ds = self._selected_dirs()
        if not ds:
            return
        d0 = ds[0]
        if d0.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(d0)))

    def _compare(self) -> None:
        ds = self._selected_dirs()
        if len(ds) < 2:
            self.out.setPlainText("Select at least 2 runs to compare.")
            return

        bundles: List[Tuple[Path, Optional[RunBundle], Optional[str]]] = []
        for d in ds:
            try:
                rb = load_run_bundle(d)
                bundles.append((d, rb, None))
            except Exception as e:
                bundles.append((d, None, str(e)))

        lines: List[str] = []
        lines.append("Run Comparison")
        lines.append("=" * 100)

        hdr = (
            f"{'RUN':<42} | {'COST':>10} | {'OUT':>8} | {'DLv':>8} | {'ULv':>8} | {'PDmean':>10} | {'PDmax':>10}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))

        for d, rb, err in bundles:
            name = str(d.name)
            if rb is None:
                lines.append(
                    f"{name:<42} | {'ERR':>10} | {'-':>8} | {'-':>8} | {'-':>8} | {'-':>10} | {'-':>10}   ({err})"
                )
                continue

            s = rb.summary
            lines.append(
                f"{name:<42} | "
                f"{_fmt_float(s.total_cost):>10} | "
                f"{_fmt_float(s.avg_outage_proxy):>8} | "
                f"{_fmt_float(s.dl_violation_rate):>8} | "
                f"{_fmt_float(s.ul_violation_rate):>8} | "
                f"{_fmt_float(s.pd_est_mean):>10} | "
                f"{_fmt_float(s.pd_est_max):>10}"
            )

        lines.append("")
        lines.append("Notes:")
        lines.append("- OUT is the summary's outage proxy (your metrics module).")
        lines.append("- Optimizer runs may not save full trial dumps unless save_level is set to debug.")

        self.out.setPlainText("\n".join(lines))


# --------------------------------------------------------------------------------------
# Worker thread to avoid freezing UI
# --------------------------------------------------------------------------------------
class SimWorker(QObject):
    progress = pyqtSignal(int, int, str)  # current, total, message
    finished = pyqtSignal(object)  # RunBundle
    failed = pyqtSignal(str, str)  # short_error, traceback
    cancelled = pyqtSignal(str)  # message

    def __init__(self, cfg: SimConfig, preflight: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.preflight = preflight
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def _progress_emit(self, current: int, total: int, msg: str) -> None:
        try:
            self.progress.emit(int(current), int(total), str(msg))
        except Exception:
            pass

    def _cancel_cb(self) -> bool:
        return bool(self._cancel_requested)

    def _progress_cb(self, *args: Any) -> None:
        """
        Compatibility adapter:

        - If sim_engine calls progress_cb(pct:int, msg:str), convert to (pct, 100, msg)
        - If sim_engine calls progress_cb(current:int, total:int, msg:str), forward it
        """
        try:
            if len(args) == 2:
                pct = int(args[0])
                msg = str(args[1])
                self._progress_emit(pct, 100, msg)
                return
            if len(args) >= 3:
                cur = int(args[0])
                tot = int(args[1])
                msg = str(args[2])
                self._progress_emit(cur, tot, msg)
                return
        except Exception:
            pass

    def _cfg_with_seed(self, cfg: SimConfig, seed: int) -> SimConfig:
        """
        Create a config copy with a different seed to ensure trial diversity.
        """
        try:
            if hasattr(cfg, "copy_with"):
                return cfg.copy_with(seed=int(seed))  # type: ignore
        except Exception:
            pass

        d = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg.__dict__)
        d["seed"] = int(seed)
        return SimConfig.from_dict(d)

    def run(self) -> None:
        try:
            mode = str(getattr(self.cfg, "mode", "single")).strip().lower()
            if mode not in {"single", "optimize"}:
                mode = "single"

            if mode == "optimize":
                trials = int(getattr(self.cfg, "optimizer_trials", 30) or 30)
                trials = max(1, trials)

                rng = np.random.default_rng(int(getattr(self.cfg, "seed", 0)))

                trial_rows: List[Dict[str, Any]] = []

                best_feasible_score = float("inf")
                best_any_score = float("inf")
                best_result: Optional[Any] = None
                best_result_any: Optional[Any] = None

                self._progress_emit(0, trials, f"Optimizer started (trials={trials})")

                for k in range(trials):
                    if self._cancel_requested:
                        self.cancelled.emit("Run cancelled by user.")
                        return

                    trial_seed = int(getattr(self.cfg, "seed", 0)) + int(k)
                    cfg_k = self._cfg_with_seed(self.cfg, trial_seed)

                    params = sample_params(cfg_k, rng)

                    tr = run_trial(cfg_k, params, progress_cb=self._progress_cb, cancel_cb=self._cancel_cb)

                    # Compute a summary for each trial so optimizer plots and report can be meaningful.
                    # This can be heavier, but keeps the output consistent and self-explanatory.
                    try:
                        tr_summary = compute_run_summary(tr.outputs, cfg_k)
                        tr_s = tr_summary.to_dict()
                    except Exception:
                        tr_s = {}

                    row = {
                        "trial": int(k + 1),
                        "seed": int(trial_seed),
                        # Standardized fields for plotting/reporting:
                        "feasible": bool(getattr(tr, "feasible_soft", False)),
                        "objective": float(getattr(tr, "score", float("nan"))),
                        "penalized": float(getattr(tr, "score", float("nan"))),
                        "total_cost": tr_s.get("total_cost", None),
                        "outage_proxy_mean": tr_s.get("avg_outage_proxy", None),
                        "dl_violation_rate": tr_s.get("dl_violation_rate", None),
                        "ul_violation_rate": tr_s.get("ul_violation_rate", None),
                        # Keep original details:
                        "feasible_soft": bool(getattr(tr, "feasible_soft", False)),
                        "score": float(getattr(tr, "score", float("nan"))),
                        "penalties": dict(getattr(tr, "penalties", {})),
                        "policy_params": dict(params),
                    }
                    trial_rows.append(row)

                    if row["feasible"] and float(row["penalized"]) < best_feasible_score:
                        best_feasible_score = float(row["penalized"])
                        best_result = tr
                    if float(row["penalized"]) < best_any_score:
                        best_any_score = float(row["penalized"])
                        best_result_any = tr

                    msg = f"Trial {k+1}/{trials}: score={float(row['penalized']):.6g}, feasible={bool(row['feasible'])}"
                    if best_result is not None:
                        msg += f" | best_feasible={best_feasible_score:.6g}"
                    msg += f" | best_any={best_any_score:.6g}"
                    self._progress_emit(k + 1, trials, msg)

                chosen = best_result if best_result is not None else best_result_any
                if chosen is None:
                    raise RuntimeError("Optimizer produced no trials.")

                outputs = chosen.outputs

                # Store optimizer metadata in outputs.meta so run_manager controls file outputs via save_level.
                if not isinstance(outputs.meta, dict):
                    outputs.meta = {}
                outputs.meta["optimizer"] = {
                    "trials": trial_rows,
                    "best_feasible_found": bool(best_result is not None),
                    "best_objective": None if best_result is None else float(best_feasible_score),
                    "best_penalized": float(best_any_score),
                    "selected": "best_feasible" if best_result is not None else "best_any",
                    "selected_score": float(getattr(chosen, "score", float("nan"))),
                    "selected_feasible": bool(getattr(chosen, "feasible_soft", False)),
                    "n_trials": int(trials),
                }

                summary = compute_run_summary(outputs, self.cfg)

                run_bundle = save_run_bundle(
                    config=self.cfg,
                    preflight=self.preflight,
                    outputs=outputs,
                    summary=summary,
                    runs_root=_runs_root(),
                )

                self.finished.emit(run_bundle)
                return

            # Single simulation mode
            try:
                outputs = run_simulation(self.cfg, progress_cb=self._progress_cb, cancel_cb=self._cancel_cb)  # type: ignore
            except TypeError:
                outputs = run_simulation(self.cfg, progress_cb=self._progress_cb)

            if self._cancel_requested:
                self.cancelled.emit("Run cancelled by user.")
                return

            summary = compute_run_summary(outputs, self.cfg)

            run_bundle = save_run_bundle(
                config=self.cfg,
                preflight=self.preflight,
                outputs=outputs,
                summary=summary,
                runs_root=_runs_root(),
            )

            self.finished.emit(run_bundle)

        except Exception as e:
            tb = traceback.format_exc()
            self.failed.emit(f"{type(e).__name__}: {e}", tb)


# --------------------------------------------------------------------------------------
# Parameter Editor (dynamic from config_schema)
# --------------------------------------------------------------------------------------
class ParamEditor(QWidget):
    _SCI_KEYS = {"N0", "ch_gain_mean_macro", "ch_gain_mean_pico", "beta_m"}
    _JSON_LIST_KEYS = {"grid_tariff_24"}

    def __init__(self):
        super().__init__()
        self.widgets: Dict[str, QWidget] = {}
        self.specs_by_key: Dict[str, ParamSpec] = {}
        self.last_parse_errors: List[str] = []
        self._preset_apply_guard: bool = False

        root = QVBoxLayout(self)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root.addWidget(scroll, stretch=1)

        inner = QWidget()
        scroll.setWidget(inner)
        inner_layout = QVBoxLayout(inner)

        for group_name, specs in get_param_groups():
            box = QGroupBox(group_name)
            form = QFormLayout(box)

            for spec in specs:
                self.specs_by_key[spec.key] = spec
                row_widget = self._build_row(spec)
                form.addRow(row_widget)

            inner_layout.addWidget(box)

        inner_layout.addStretch(1)

        btn_row = QHBoxLayout()
        self.btn_defaults = QPushButton("Reset to defaults")
        self.btn_export = QPushButton("Save config JSON…")
        self.btn_import = QPushButton("Load config JSON…")
        btn_row.addWidget(self.btn_defaults)
        btn_row.addWidget(self.btn_export)
        btn_row.addWidget(self.btn_import)
        btn_row.addStretch(1)
        root.addLayout(btn_row)

        self.btn_defaults.clicked.connect(self.reset_defaults)
        self.btn_export.clicked.connect(self.save_config_json)
        self.btn_import.clicked.connect(self.load_config_json)

        self.set_config_dict(default_config_dict())

        preset_w = self.widgets.get("preset", None)
        if isinstance(preset_w, QComboBox):
            preset_w.currentTextChanged.connect(self._on_preset_changed)

    def _on_preset_changed(self, preset_name: str) -> None:
        if self._preset_apply_guard:
            return

        name = str(preset_name or "").strip()
        if not name:
            return

        composed = _build_config_from_preset(name)

        self._preset_apply_guard = True
        try:
            self.set_config_dict(composed)
        finally:
            self._preset_apply_guard = False

    def _build_row(self, spec: ParamSpec) -> QWidget:
        row = QWidget()
        row_l = QHBoxLayout(row)
        row_l.setContentsMargins(0, 0, 0, 0)

        label_text = spec.label
        if spec.unit:
            label_text = f"{label_text} ({spec.unit})"

        lbl = QLabel(label_text)
        lbl.setMinimumWidth(320)

        tip = spec.description or ""
        if spec.affects:
            tip = f"{tip}\n\nAffects: {spec.affects}"
        lbl.setToolTip(tip)

        row_l.addWidget(lbl)

        w = self._make_input_widget(spec)
        row_l.addWidget(w, stretch=1)

        info = QPushButton("ℹ")
        info.setFixedSize(QSize(30, 28))
        info.setCursor(Qt.CursorShape.WhatsThisCursor)
        info.setToolTip("Click for full description")
        info.clicked.connect(lambda _=False, s=spec: self._show_info(s))
        row_l.addWidget(info)

        return row

    def _show_info(self, spec: ParamSpec) -> None:
        body = (
            f"Parameter key: {spec.key}\n"
            f"Label: {spec.label}\n"
            f"Type: {spec.ptype}\n"
            f"Default: {spec.default}\n"
        )
        if spec.unit:
            body += f"Unit: {spec.unit}\n"
        if spec.rng:
            body += f"Range: [{spec.rng[0]}, {spec.rng[1]}]\n"
        if spec.step is not None:
            body += f"Step: {spec.step}\n"
        if spec.choices:
            body += f"Choices: {', '.join(map(str, spec.choices))}\n"
        body += "\nDescription:\n" + (spec.description or "(no description)") + "\n"
        body += "\nAffects:\n" + (spec.affects or "(not specified)") + "\n"

        dlg = InfoDialog(title=f"ℹ {spec.label}", body=body, parent=self)
        dlg.exec()

    def _should_use_sci_input(self, spec: ParamSpec) -> bool:
        if spec.key in self._SCI_KEYS:
            return True

        try:
            d = float(spec.default)
        except Exception:
            d = 0.0

        if spec.ptype == "float" and (d != 0.0) and (abs(d) < 1e-8):
            return True

        if spec.ptype == "float" and spec.rng is not None:
            lo, hi = float(spec.rng[0]), float(spec.rng[1])
            safe_lo = max(abs(lo), 1e-300)
            safe_hi = max(abs(hi), 1e-300)
            span = max(safe_lo, safe_hi) / min(safe_lo, safe_hi)
            if span > 1e12:
                return True

        return False

    def _make_sci_line_edit(self, spec: ParamSpec) -> QLineEdit:
        w = QLineEdit()
        w.setText(str(spec.default))
        w.setPlaceholderText("e.g. 1e-6, 3.2e-20")
        return w

    def _make_json_list_editor(self, spec: ParamSpec) -> QPlainTextEdit:
        w = QPlainTextEdit()
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        w.setFont(mono)
        w.setPlaceholderText("Enter JSON list (length 24) or leave blank / write null / None")
        if spec.default is None:
            w.setPlainText("")
        else:
            try:
                w.setPlainText(json.dumps(spec.default, indent=2))
            except Exception:
                w.setPlainText(str(spec.default))
        w.setFixedHeight(120)
        return w

    def _make_input_widget(self, spec: ParamSpec) -> QWidget:
        if spec.key in self._JSON_LIST_KEYS:
            w = self._make_json_list_editor(spec)
            tip = spec.description or ""
            if spec.affects:
                tip = f"{tip}\n\nAffects: {spec.affects}"
            w.setToolTip(tip)
            self.widgets[spec.key] = w
            return w

        if spec.ptype == "int":
            w = QSpinBox()
            if spec.rng:
                w.setMinimum(int(spec.rng[0]))
                w.setMaximum(int(spec.rng[1]))
            else:
                w.setMinimum(-10**9)
                w.setMaximum(10**9)
            w.setValue(int(_safe_int(spec.default, 0)))
            w.setSingleStep(int(spec.step) if spec.step else 1)

        elif spec.ptype == "float":
            if self._should_use_sci_input(spec):
                w = self._make_sci_line_edit(spec)
            else:
                w = QDoubleSpinBox()
                w.setDecimals(16)

                if spec.rng:
                    lo = float(spec.rng[0])
                    hi = float(spec.rng[1])
                    if not np.isfinite(lo):
                        lo = -1e300
                    if not np.isfinite(hi):
                        hi = 1e300
                    if hi <= lo:
                        hi = lo + 1.0
                    w.setMinimum(lo)
                    w.setMaximum(hi)
                else:
                    w.setMinimum(-1e300)
                    w.setMaximum(1e300)

                try:
                    fv = float(spec.default)
                    if not np.isfinite(fv):
                        fv = 0.0
                except Exception:
                    fv = 0.0
                w.setValue(float(fv))

                if spec.step is not None:
                    w.setSingleStep(float(spec.step))

        elif spec.ptype == "bool":
            w = QCheckBox()
            w.setChecked(bool(spec.default))

        elif spec.ptype == "enum":
            w = QComboBox()
            choices = spec.choices or []
            w.addItems([str(c) for c in choices])
            if spec.default in choices:
                w.setCurrentText(str(spec.default))
            elif choices:
                w.setCurrentIndex(0)

        else:
            w = QDoubleSpinBox()
            w.setDecimals(16)
            w.setValue(float(_safe_float(spec.default, 0.0)))

        tip = spec.description or ""
        if spec.affects:
            tip = f"{tip}\n\nAffects: {spec.affects}"
        w.setToolTip(tip)

        self.widgets[spec.key] = w
        return w

    def _clear_error_style(self, w: QWidget) -> None:
        w.setStyleSheet("")

    def _set_error_style(self, w: QWidget) -> None:
        w.setStyleSheet("border: 2px solid #cc0000;")

    def reset_defaults(self) -> None:
        self._preset_apply_guard = True
        try:
            cfg = _build_config_from_preset("Manual (no preset)")
            self.set_config_dict(cfg)
        finally:
            self._preset_apply_guard = False

    def _parse_json_list_24(self, txt: str) -> Tuple[Optional[List[float]], Optional[str]]:
        s = (txt or "").strip()
        if s == "" or s.lower() in {"none", "null"}:
            return None, None
        if s.lower().startswith("none"):
            return None, None

        try:
            data = json.loads(s)
        except Exception as e:
            return None, f"Invalid JSON: {e}"

        if data is None:
            return None, None
        if not isinstance(data, list):
            return None, "Must be a JSON list of 24 numbers (or null/empty)."
        if len(data) != 24:
            return None, f"List length must be 24, got {len(data)}."

        out: List[float] = []
        for i, v in enumerate(data):
            try:
                f = float(v)
            except Exception:
                return None, f"Item {i} is not a number."
            if not np.isfinite(f):
                return None, f"Item {i} is not finite."
            out.append(f)

        return out, None

    def get_config_dict_with_errors(self) -> Tuple[Dict[str, Any], List[str]]:
        cfg: Dict[str, Any] = {}
        parse_errors: List[str] = []

        for w in self.widgets.values():
            self._clear_error_style(w)

        for key, w in self.widgets.items():
            spec = self.specs_by_key.get(key, None)
            label = spec.label if spec else key

            if isinstance(w, QSpinBox):
                cfg[key] = int(w.value())

            elif isinstance(w, QDoubleSpinBox):
                cfg[key] = float(w.value())

            elif isinstance(w, QLineEdit):
                txt = (w.text() or "").strip()
                if txt == "":
                    cfg[key] = float("nan")
                    parse_errors.append(f"{label}: empty value (use e.g. 1e-6)")
                    self._set_error_style(w)
                    continue
                try:
                    v = float(txt)
                except Exception:
                    cfg[key] = float("nan")
                    parse_errors.append(f"{label}: invalid number '{txt}' (use e.g. 1e-6)")
                    self._set_error_style(w)
                    continue

                if spec and spec.rng is not None:
                    lo, hi = float(spec.rng[0]), float(spec.rng[1])
                    if np.isfinite(lo) and np.isfinite(hi) and not (lo <= v <= hi):
                        cfg[key] = v
                        parse_errors.append(f"{label}: value {v} out of range [{lo}, {hi}]")
                        self._set_error_style(w)
                        continue

                cfg[key] = v

            elif isinstance(w, QPlainTextEdit):
                txt = w.toPlainText()
                val, err = self._parse_json_list_24(txt)
                if err:
                    cfg[key] = None
                    parse_errors.append(f"{label}: {err}")
                    self._set_error_style(w)
                    continue
                cfg[key] = val

            elif isinstance(w, QCheckBox):
                cfg[key] = bool(w.isChecked())

            elif isinstance(w, QComboBox):
                cfg[key] = str(w.currentText())

            else:
                cfg[key] = None

        self.last_parse_errors = parse_errors[:]
        return cfg, parse_errors

    def get_config_dict(self) -> Dict[str, Any]:
        cfg, _ = self.get_config_dict_with_errors()
        return cfg

    def set_config_dict(self, cfg: Dict[str, Any]) -> None:
        for key, val in cfg.items():
            w = self.widgets.get(key)
            if w is None:
                continue

            try:
                if isinstance(w, QSpinBox):
                    w.setValue(int(float(val)))
                elif isinstance(w, QDoubleSpinBox):
                    fv = float(val)
                    if not np.isfinite(fv):
                        fv = 0.0
                    fv = max(w.minimum(), min(w.maximum(), fv))
                    w.setValue(float(fv))
                elif isinstance(w, QLineEdit):
                    w.setText(str(val))
                elif isinstance(w, QPlainTextEdit):
                    if val is None:
                        w.setPlainText("")
                    else:
                        try:
                            w.setPlainText(json.dumps(val, indent=2))
                        except Exception:
                            w.setPlainText(str(val))
                elif isinstance(w, QCheckBox):
                    w.setChecked(bool(val))
                elif isinstance(w, QComboBox):
                    w.setCurrentText(str(val))
                self._clear_error_style(w)
            except Exception:
                pass

    def save_config_json(self) -> None:
        cfg, parse_errors = self.get_config_dict_with_errors()
        if parse_errors:
            QMessageBox.critical(
                self,
                "Cannot save",
                "Fix these input errors first:\n\n- " + "\n- ".join(parse_errors),
            )
            return

        default_path = str(_project_root_from_here() / f"config_{_now_stamp()}.json")
        path, _ = QFileDialog.getSaveFileName(self, "Save config JSON", default_path, "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            QMessageBox.information(self, "Saved", f"Saved config:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Save failed", str(e))

    def load_config_json(self) -> None:
        start = str(_project_root_from_here())
        path, _ = QFileDialog.getOpenFileName(self, "Load config JSON", start, "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if not isinstance(cfg, dict):
                raise ValueError("JSON must contain an object/dict of parameters.")
            self._preset_apply_guard = True
            try:
                self.set_config_dict(cfg)
            finally:
                self._preset_apply_guard = False
            QMessageBox.information(self, "Loaded", f"Loaded config:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Load failed", str(e))


# --------------------------------------------------------------------------------------
# Results Viewer (plot tree + RIGHT-SIDE viewer with Plotly HTML preferred)
# --------------------------------------------------------------------------------------
class ResultsViewer(QWidget):
    rerun_requested = pyqtSignal(dict)  # config dict

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)

        self.lbl_summary = QLabel("No run loaded.")
        self.lbl_summary.setWordWrap(True)
        layout.addWidget(self.lbl_summary)

        top_btns = QHBoxLayout()
        self.btn_rerun_exact = QPushButton("Re-run exact (load config)")
        self.btn_compare_runs = QPushButton("Compare runs…")
        self.btn_open_run = QPushButton("Open run folder")
        self.btn_open_plots = QPushButton("Open plots folder")
        top_btns.addWidget(self.btn_rerun_exact)
        top_btns.addWidget(self.btn_compare_runs)
        top_btns.addStretch(1)
        top_btns.addWidget(self.btn_open_run)
        top_btns.addWidget(self.btn_open_plots)
        layout.addLayout(top_btns)

        layout.addWidget(QLabel("Plots (select a plot to display it on the right):"))

        self.split = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(self.split, stretch=1)

        # Left: plot list with search + category filter
        left = QWidget()
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(0, 0, 0, 0)

        filter_row = QHBoxLayout()
        self.plot_search = QLineEdit()
        self.plot_search.setPlaceholderText("Search plots...")
        self.plot_category = QComboBox()
        self.plot_category.addItem("All categories")
        filter_row.addWidget(QLabel("Filter:"))
        filter_row.addWidget(self.plot_search, stretch=1)
        filter_row.addWidget(self.plot_category)
        left_l.addLayout(filter_row)

        self.tree_plots = QTreeWidget()
        self.tree_plots.setHeaderLabels(["Plots"])
        self.tree_plots.setColumnCount(1)
        self.tree_plots.setIndentation(16)
        self.tree_plots.setUniformRowHeights(True)
        left_l.addWidget(self.tree_plots, stretch=1)

        self.split.addWidget(left)

        # Right: stacked viewer
        right = QWidget()
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(0, 0, 0, 0)

        helper = QHBoxLayout()
        self.lbl_view_mode = QLabel("")
        self.lbl_view_mode.setStyleSheet("color: #666;")
        self.btn_open_plot_file = QPushButton("Open plot file")
        helper.addWidget(self.lbl_view_mode)
        helper.addStretch(1)
        helper.addWidget(self.btn_open_plot_file)
        right_l.addLayout(helper)

        self.viewer_stack = QStackedWidget()
        right_l.addWidget(self.viewer_stack, stretch=1)

        # Stack page 0: Plotly HTML viewer (if available)
        self.web_view: Optional[Any] = None
        self.web_unavailable_label: Optional[QLabel] = None
        if _HAS_WEBENGINE and QWebEngineView is not None:
            self.web_view = QWebEngineView()
            self.viewer_stack.addWidget(self.web_view)
        else:
            self.web_unavailable_label = QLabel(
                "Interactive HTML viewer unavailable.\n"
                "Install PyQt6-WebEngine to enable Plotly interactivity.\n\n"
                "Falling back to Matplotlib/PNG viewer."
            )
            self.web_unavailable_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.web_unavailable_label.setStyleSheet("color:#555;")
            self.viewer_stack.addWidget(self.web_unavailable_label)

        # Stack page 1: Matplotlib viewer (fallback)
        self.mpl_host = QWidget()
        mpl_l = QVBoxLayout(self.mpl_host)
        mpl_l.setContentsMargins(0, 0, 0, 0)

        self._fig = Figure()
        self._canvas = FigureCanvas(self._fig)
        self._toolbar = NavigationToolbar(self._canvas, self)

        mpl_l.addWidget(self._toolbar)
        mpl_l.addWidget(self._canvas, stretch=1)

        self.viewer_stack.addWidget(self.mpl_host)

        self.plot_meta = QLabel("")
        self.plot_meta.setWordWrap(True)
        self.plot_meta.setStyleSheet("color: #555;")
        right_l.addWidget(self.plot_meta)

        self.split.addWidget(right)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 3)

        self.run_bundle: Optional[RunBundle] = None
        self._last_openable_path: Optional[Path] = None

        self.tree_plots.itemSelectionChanged.connect(self._on_tree_selection_changed)
        self.btn_open_plot_file.clicked.connect(self._open_current_plot_file)

        self.btn_open_run.clicked.connect(self._open_run_folder)
        self.btn_open_plots.clicked.connect(self._open_plots_folder)
        self.btn_rerun_exact.clicked.connect(self._rerun_exact)
        self.btn_compare_runs.clicked.connect(self._compare_runs)

        self.plot_search.textChanged.connect(self._apply_plot_filters)
        self.plot_category.currentTextChanged.connect(lambda _: self._apply_plot_filters())

    def set_run(self, run: RunBundle) -> None:
        self.run_bundle = run

        s = run.summary
        lines = [
            "Summary",
            f"- Total cost: {s.total_cost}",
            f"- Avg outage proxy: {s.avg_outage_proxy}",
            f"- DL violation rate: {s.dl_violation_rate}",
            f"- UL violation rate: {s.ul_violation_rate}",
            f"- PD_est mean: {s.pd_est_mean}",
            f"- PD_est max: {s.pd_est_max}",
            "",
            f"Run folder: {run.run_dir}",
        ]
        self.lbl_summary.setText("\n".join(lines))

        self._load_plot_tree()
        self._select_first_plot()

    def _select_first_plot(self) -> None:
        # select first available leaf item
        root = self.tree_plots.invisibleRootItem()
        for i in range(root.childCount()):
            cat = root.child(i)
            for j in range(cat.childCount()):
                leaf = cat.child(j)
                self.tree_plots.setCurrentItem(leaf)
                return

    def _rerun_exact(self) -> None:
        if not self.run_bundle or not self.run_bundle.run_dir:
            QMessageBox.information(self, "No run", "No run is loaded.")
            return

        run_dir = Path(self.run_bundle.run_dir)
        params_path = run_dir / "params.json"
        if not params_path.exists():
            QMessageBox.critical(self, "Missing params.json", f"Not found:\n{params_path}")
            return

        cfg = _read_json_file(params_path)
        if not cfg:
            QMessageBox.critical(self, "Invalid params.json", "params.json could not be read as a config dict.")
            return

        self.rerun_requested.emit(cfg)

    def _compare_runs(self) -> None:
        rr = _runs_root()
        rr.mkdir(parents=True, exist_ok=True)

        def is_run_dir(p: Path) -> bool:
            if (p / "params.json").exists() and ((p / "timeseries.npz").exists() or (p / "arrays.npz").exists()):
                return True
            return False

        run_dirs: List[Path] = []
        for day in sorted([p for p in rr.iterdir() if p.is_dir()], reverse=True):
            if is_run_dir(day):
                run_dirs.append(day)
                continue
            for run in sorted([p for p in day.iterdir() if p.is_dir()], reverse=True):
                if is_run_dir(run):
                    run_dirs.append(run)

        if len(run_dirs) < 2:
            QMessageBox.information(self, "Not enough runs", "Need at least 2 runs in runs/ to compare.")
            return

        dlg = CompareRunsDialog(run_dirs, parent=self)
        dlg.exec()

    def _read_plots_manifest(self, run_dir: Path) -> Tuple[List[dict], List[str]]:
        manifest_path = run_dir / "plots.json"
        if manifest_path.exists():
            try:
                j = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(j, dict) and isinstance(j.get("plots"), list):
                    items = [x for x in j["plots"] if isinstance(x, dict)]
                    return items, []
            except Exception:
                pass
        return [], list_saved_plots(run_dir)

    def _load_plot_tree(self) -> None:
        self.tree_plots.clear()
        self.plot_category.blockSignals(True)
        self.plot_category.clear()
        self.plot_category.addItem("All categories")
        self.plot_category.blockSignals(False)

        if not self.run_bundle or not self.run_bundle.run_dir:
            return

        run_dir = Path(self.run_bundle.run_dir)
        plots_dir = run_dir / "plots"

        items, legacy_pngs = self._read_plots_manifest(run_dir)

        grouped: Dict[str, List[Dict[str, Any]]] = {}

        if items:
            for it in items:
                cat = str(it.get("category", "Uncategorized")).strip() or "Uncategorized"
                grouped.setdefault(cat, []).append(it)
        elif legacy_pngs:
            grouped.setdefault("Legacy", [])
            for p in legacy_pngs:
                pp = Path(p)
                grouped["Legacy"].append(
                    {"id": "", "title": pp.stem, "primary_png": pp.name, "primary_html": "", "category": "Legacy", "description": ""}
                )
        else:
            if plots_dir.exists():
                grouped.setdefault("Uncategorized", [])
                for pp in sorted(plots_dir.rglob("*.png")):
                    rel = str(pp.relative_to(plots_dir))
                    grouped["Uncategorized"].append(
                        {"id": "", "title": pp.stem, "primary_png": rel, "primary_html": "", "category": "Uncategorized", "description": ""}
                    )

        # Populate category filter
        cats = sorted(grouped.keys())
        self.plot_category.blockSignals(True)
        for c in cats:
            self.plot_category.addItem(c)
        self.plot_category.blockSignals(False)

        # Build tree
        for cat in cats:
            cat_item = QTreeWidgetItem([cat])
            cat_item.setData(0, Qt.ItemDataRole.UserRole, {"is_category": True, "category": cat})
            self.tree_plots.addTopLevelItem(cat_item)

            # sort plots by title
            plots = grouped[cat]
            plots_sorted = sorted(plots, key=lambda d: str(d.get("title", d.get("id", ""))).lower())

            for it in plots_sorted:
                pid = str(it.get("id", "")).strip()
                title = str(it.get("title", pid)).strip() or pid or "Plot"
                primary_png = str(it.get("primary_png", "")).strip()
                primary_html = str(it.get("primary_html", "")).strip()
                desc = str(it.get("description", "")).strip()

                leaf = QTreeWidgetItem([title])
                leaf.setData(
                    0,
                    Qt.ItemDataRole.UserRole,
                    {
                        "is_category": False,
                        "plot_id": pid,
                        "primary_png": primary_png,
                        "primary_html": primary_html,
                        "title": title,
                        "description": desc,
                        "category": cat,
                    },
                )
                cat_item.addChild(leaf)

            cat_item.setExpanded(True)

        self._apply_plot_filters()

    def _apply_plot_filters(self) -> None:
        query = (self.plot_search.text() or "").strip().lower()
        selected_cat = str(self.plot_category.currentText() or "All categories")

        root = self.tree_plots.invisibleRootItem()
        for i in range(root.childCount()):
            cat_item = root.child(i)
            cat_name = cat_item.text(0)

            cat_visible = True
            if selected_cat != "All categories" and cat_name != selected_cat:
                cat_visible = False

            any_child_visible = False
            for j in range(cat_item.childCount()):
                leaf = cat_item.child(j)
                payload = leaf.data(0, Qt.ItemDataRole.UserRole) or {}
                title = str(payload.get("title", leaf.text(0))).lower()
                desc = str(payload.get("description", "")).lower()

                match = True
                if query:
                    match = (query in title) or (query in desc)

                visible = cat_visible and match
                leaf.setHidden(not visible)
                if visible:
                    any_child_visible = True

            # hide category if none of its children are visible
            cat_item.setHidden(not any_child_visible)

    def _on_tree_selection_changed(self) -> None:
        item = self.tree_plots.currentItem()
        if not item:
            return
        payload = item.data(0, Qt.ItemDataRole.UserRole) or {}
        if payload.get("is_category", False):
            return
        self._render_selected_plot(payload)

    def _replace_figure(self, new_fig: Figure) -> None:
        """
        Replace the figure shown in the embedded canvas safely.
        """
        self._fig = new_fig

        lay = self.mpl_host.layout()
        if lay is None:
            lay = QVBoxLayout(self.mpl_host)

        lay.removeWidget(self._toolbar)
        lay.removeWidget(self._canvas)
        self._toolbar.deleteLater()
        self._canvas.deleteLater()

        self._canvas = FigureCanvas(self._fig)
        self._toolbar = NavigationToolbar(self._canvas, self)

        lay.insertWidget(0, self._toolbar)
        lay.insertWidget(1, self._canvas, stretch=1)

        self._canvas.draw()

    def _show_html(self, html_path: Path, title: str) -> bool:
        if not _HAS_WEBENGINE or self.web_view is None:
            return False
        try:
            if not html_path.exists():
                return False
            self.web_view.setUrl(QUrl.fromLocalFile(str(html_path)))
            self.viewer_stack.setCurrentWidget(self.web_view)
            self.lbl_view_mode.setText("Viewer: interactive (HTML)")
            self._last_openable_path = html_path
            self.plot_meta.setText(f"Plot: {title}    (HTML: {html_path.name})")
            return True
        except Exception:
            return False

    def _show_mpl_figure(self, fig: Figure, title: str, plot_id: str) -> None:
        self._replace_figure(fig)
        self.viewer_stack.setCurrentWidget(self.mpl_host)
        self.lbl_view_mode.setText("Viewer: Matplotlib (embedded)")
        self._last_openable_path = None
        self.plot_meta.setText(f"Plot: {title}    (id={plot_id or 'png-only'})")

    def _show_png_in_mpl(self, png_path: Path, title: str) -> None:
        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title(title)
        ax.set_axis_off()

        try:
            if png_path.exists():
                import matplotlib.image as mpimg

                img = mpimg.imread(str(png_path))
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, f"Missing PNG: {png_path.name}", ha="center", va="center", transform=ax.transAxes)
        except Exception as e:
            ax.text(0.5, 0.5, f"Failed to open plot:\n{e}", ha="center", va="center", transform=ax.transAxes)

        self.viewer_stack.setCurrentWidget(self.mpl_host)
        self.lbl_view_mode.setText("Viewer: PNG (embedded)")
        self._last_openable_path = png_path if png_path.exists() else None
        self._replace_figure(fig)
        self.plot_meta.setText(f"Plot: {title}    (PNG: {png_path.name})")

    def _render_selected_plot(self, payload: Dict[str, Any]) -> None:
        if not self.run_bundle or not self.run_bundle.run_dir:
            return

        plot_id = str(payload.get("plot_id", "")).strip()
        primary_png = str(payload.get("primary_png", "")).strip()
        primary_html = str(payload.get("primary_html", "")).strip()
        title = str(payload.get("title", "")).strip() or "Plot"

        run_dir = Path(self.run_bundle.run_dir)
        plots_dir = run_dir / "plots"

        html_path = plots_dir / primary_html if primary_html else None
        if html_path and html_path.exists():
            if self._show_html(html_path, title):
                return

        if plot_id and primary_html and _HAS_BUILD_PLOTLY_HTML and build_plotly_html is not None:
            try:
                out_html = plots_dir / primary_html
                ok = build_plotly_html(self.run_bundle, plot_id, out_html)  # type: ignore
                if ok and out_html.exists():
                    if self._show_html(out_html, title):
                        return
            except Exception:
                pass

        if plot_id:
            try:
                fig = build_interactive_figure(self.run_bundle, plot_id)
                if fig is not None:
                    self._show_mpl_figure(fig, title, plot_id)
                    return
            except Exception:
                pass

        if primary_png:
            png_path = plots_dir / primary_png
            self._show_png_in_mpl(png_path, title)
            return

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Plot unavailable", ha="center", va="center", transform=ax.transAxes)
        self._show_mpl_figure(fig, title, plot_id)

    def _open_current_plot_file(self) -> None:
        if self._last_openable_path and self._last_openable_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_openable_path)))

    def _open_run_folder(self) -> None:
        if self.run_bundle and self.run_bundle.run_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.run_bundle.run_dir))

    def _open_plots_folder(self) -> None:
        if self.run_bundle and self.run_bundle.run_dir:
            p = str(Path(self.run_bundle.run_dir) / "plots")
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))


# --------------------------------------------------------------------------------------
# Artifacts Viewer (Markdown-rendered report + pretty JSON)
# --------------------------------------------------------------------------------------
class ArtifactsViewer(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)

        self.header = QLabel("No run loaded.")
        self.header.setWordWrap(True)
        root.addWidget(self.header)

        btns = QHBoxLayout()
        self.btn_open_run = QPushButton("Open run folder")
        self.btn_open_plots = QPushButton("Open plots folder")
        btns.addWidget(self.btn_open_run)
        btns.addWidget(self.btn_open_plots)
        btns.addStretch(1)
        root.addLayout(btns)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, stretch=1)

        self.report_view = QTextBrowser()
        self.report_view.setOpenExternalLinks(True)
        self.tabs.addTab(self.report_view, "report.md")

        self.summary_view = self._make_mono_view()
        self.tabs.addTab(self.summary_view, "summary.json")

        self.params_view = self._make_mono_view()
        self.tabs.addTab(self.params_view, "params.json")

        self.preflight_view = self._make_mono_view()
        self.tabs.addTab(self.preflight_view, "preflight.json")

        self.meta_view = self._make_mono_view()
        self.tabs.addTab(self.meta_view, "meta.json")

        self.opt_summary_view = self._make_mono_view()
        self.tabs.addTab(self.opt_summary_view, "optimizer_summary.json")

        self.opt_trials_view = self._make_mono_view()
        self.tabs.addTab(self.opt_trials_view, "optimizer_trials.json")

        self.ts_csv_view = self._make_mono_view()
        self.tabs.addTab(self.ts_csv_view, "timeseries.csv (preview)")

        self.npz_keys_view = self._make_mono_view()
        self.tabs.addTab(self.npz_keys_view, "NPZ keys")

        self.run_bundle: Optional[RunBundle] = None

        self.btn_open_run.clicked.connect(self._open_run_folder)
        self.btn_open_plots.clicked.connect(self._open_plots_folder)

    def _make_mono_view(self) -> QPlainTextEdit:
        w = QPlainTextEdit()
        w.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        w.setFont(mono)
        return w

    def set_run(self, run: RunBundle) -> None:
        self.run_bundle = run
        if not run.run_dir:
            self.header.setText("No run loaded.")
            return

        run_dir = Path(run.run_dir)
        self.header.setText(f"Run: {run_dir}")

        report_md = _read_text_file(run_dir / "report.md")
        self.report_view.setHtml(_markdown_to_html(report_md))

        self.summary_view.setPlainText(self._pretty_json(run_dir / "summary.json"))
        self.params_view.setPlainText(self._pretty_json(run_dir / "params.json"))
        self.preflight_view.setPlainText(self._pretty_json(run_dir / "preflight.json"))
        self.meta_view.setPlainText(self._pretty_json(run_dir / "meta.json"))
        self.opt_summary_view.setPlainText(self._pretty_json(run_dir / "optimizer_summary.json"))
        self.opt_trials_view.setPlainText(self._pretty_json(run_dir / "optimizer_trials.json"))

        self.ts_csv_view.setPlainText(self._csv_preview(run_dir / "timeseries.csv", max_lines=300))
        self.npz_keys_view.setPlainText(self._npz_keys_summary(run_dir))

    def _pretty_json(self, path: Path) -> str:
        if not path.exists():
            return f"(missing) {path.name}"
        try:
            j = json.loads(path.read_text(encoding="utf-8"))
            return json.dumps(j, indent=2, ensure_ascii=False, sort_keys=True)
        except Exception as e:
            raw = _read_text_file(path)
            if raw:
                return raw
            return f"(failed to read) {path.name}: {e}"

    def _csv_preview(self, path: Path, max_lines: int = 200) -> str:
        if not path.exists():
            return f"(missing) {path.name}"
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) > max_lines:
                return "\n".join(lines[:max_lines]) + "\n\n[... truncated ...]"
            return "\n".join(lines)
        except Exception as e:
            return f"(failed to read) {path.name}: {e}"

    def _npz_keys_summary(self, run_dir: Path) -> str:
        lines: List[str] = []
        for name in ["timeseries.npz", "diagnostics.npz", "aggregates.npz", "arrays.npz"]:
            p = run_dir / name
            if not p.exists():
                continue
            try:
                with np.load(str(p), allow_pickle=False) as z:
                    keys = sorted(list(z.keys()))
                lines.append(f"{name}:")
                for k in keys:
                    lines.append(f"  - {k}")
                lines.append("")
            except Exception as e:
                lines.append(f"{name}: (failed to read keys) {e}")
                lines.append("")
        if not lines:
            return "No NPZ files found."
        return "\n".join(lines).rstrip()

    def _open_run_folder(self) -> None:
        if self.run_bundle and self.run_bundle.run_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.run_bundle.run_dir))

    def _open_plots_folder(self) -> None:
        if self.run_bundle and self.run_bundle.run_dir:
            p = str(Path(self.run_bundle.run_dir) / "plots")
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))


# --------------------------------------------------------------------------------------
# Run History panel
# --------------------------------------------------------------------------------------
class RunHistory(QWidget):
    run_selected = pyqtSignal(Path)  # run_dir

    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Run History (runs/)"))

        self.list_runs = QListWidget()
        root.addWidget(self.list_runs, stretch=1)

        row = QHBoxLayout()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_open = QPushButton("Open folder")
        self.btn_load = QPushButton("Load selected")
        row.addWidget(self.btn_refresh)
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_load)
        row.addStretch(1)
        root.addLayout(row)

        self.btn_refresh.clicked.connect(self.refresh)
        self.btn_open.clicked.connect(self.open_selected_folder)
        self.btn_load.clicked.connect(self.emit_load_selected)

        self.list_runs.itemDoubleClicked.connect(lambda _: self.emit_load_selected())
        self.refresh()

    def _is_run_dir(self, p: Path) -> bool:
        if (p / "params.json").exists() and (p / "timeseries.npz").exists():
            return True
        if (p / "params.json").exists() and (p / "arrays.npz").exists():
            return True
        return False

    def _find_run_dirs(self, runs_root: Path) -> List[Path]:
        out: List[Path] = []
        if not runs_root.exists():
            return out

        for day in sorted([p for p in runs_root.iterdir() if p.is_dir()], reverse=True):
            if self._is_run_dir(day):
                out.append(day)
                continue

            for run in sorted([p for p in day.iterdir() if p.is_dir()], reverse=True):
                if self._is_run_dir(run):
                    out.append(run)

        return out

    def refresh(self) -> None:
        self.list_runs.clear()
        rr = _runs_root()
        rr.mkdir(parents=True, exist_ok=True)

        run_dirs = self._find_run_dirs(rr)

        for d in run_dirs:
            try:
                rel = d.relative_to(rr)
                display = str(rel)
            except Exception:
                display = d.name

            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, str(d))
            self.list_runs.addItem(item)

        if run_dirs:
            self.list_runs.setCurrentRow(0)

    def _selected_dir(self) -> Optional[Path]:
        item = self.list_runs.currentItem()
        if not item:
            return None
        p = item.data(Qt.ItemDataRole.UserRole)
        if not p:
            return None
        return Path(str(p))

    def open_selected_folder(self) -> None:
        d = self._selected_dir()
        if d and d.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def emit_load_selected(self) -> None:
        d = self._selected_dir()
        if d and d.exists():
            self.run_selected.emit(d)


# --------------------------------------------------------------------------------------
# Main Window
# --------------------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Thesis Simulator (PyQt6)")

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, stretch=1)

        self.param_editor = ParamEditor()
        self.tabs.addTab(self.param_editor, "Parameters")

        run_tab = QWidget()
        run_layout = QVBoxLayout(run_tab)

        controls = QHBoxLayout()
        self.btn_validate = QPushButton("Validate parameters")
        self.btn_run = QPushButton("Run simulation")
        self.btn_cancel = QPushButton("Cancel run")
        self.btn_cancel.setEnabled(False)

        self.btn_compare = QPushButton("Compare runs…")
        controls.addWidget(self.btn_validate)
        controls.addWidget(self.btn_run)
        controls.addWidget(self.btn_cancel)
        controls.addWidget(self.btn_compare)
        controls.addStretch(1)
        run_layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        run_layout.addWidget(self.progress)

        split = QSplitter(Qt.Orientation.Horizontal)
        run_layout.addWidget(split, stretch=1)

        log_panel = QWidget()
        log_layout = QVBoxLayout(log_panel)
        log_layout.addWidget(QLabel("Log"))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        log_layout.addWidget(self.log, stretch=1)

        self.history = RunHistory()

        split.addWidget(log_panel)
        split.addWidget(self.history)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 1)

        self.tabs.addTab(run_tab, "Run & Log")

        self.results = ResultsViewer()
        self.tabs.addTab(self.results, "Results (Plots)")

        self.artifacts = ArtifactsViewer()
        self.tabs.addTab(self.artifacts, "Artifacts")

        self._thread: Optional[QThread] = None
        self._worker: Optional[SimWorker] = None
        self._last_logged_pct: int = -1

        self.btn_validate.clicked.connect(self.on_validate)
        self.btn_run.clicked.connect(self.on_run)
        self.btn_cancel.clicked.connect(self.on_cancel)
        self.btn_compare.clicked.connect(self._compare_runs_from_main)

        self.history.run_selected.connect(self.on_load_run_dir)
        self.results.rerun_requested.connect(self._on_rerun_requested)

        mode_w = self.param_editor.widgets.get("mode")
        if isinstance(mode_w, QComboBox):
            mode_w.currentTextChanged.connect(lambda _=None: self._refresh_run_button_label_from_editor())

        self._append_log("Ready.")
        self._append_log(f"Project root: {str(_project_root_from_here())}")
        self._append_log(f"Runs root:    {str(_runs_root())}")
        self._append_log(f"Presets root: {str(_presets_root())}")

        if not _HAS_WEBENGINE:
            self._append_log("Note: PyQt6-WebEngine not available -> HTML interactivity disabled.")

        self._refresh_run_button_label_from_editor()

    def _append_log(self, msg: str) -> None:
        self.log.append(msg)

    def _set_running_ui(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_validate.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_compare.setEnabled(not running)

    def _refresh_run_button_label_from_editor(self) -> None:
        try:
            cfg = self.param_editor.get_config_dict()
            mode = str(cfg.get("mode", "single")).strip().lower()
        except Exception:
            mode = "single"
        self.btn_run.setText("Run optimizer" if mode == "optimize" else "Run simulation")

    def _compare_runs_from_main(self) -> None:
        self.results._compare_runs()

    def _on_rerun_requested(self, cfg_dict: dict) -> None:
        try:
            self.param_editor._preset_apply_guard = True
            try:
                self.param_editor.set_config_dict(cfg_dict)
            finally:
                self.param_editor._preset_apply_guard = False
            self._append_log("Loaded run config into editor (Re-run exact).")
            self.tabs.setCurrentIndex(0)
            self._refresh_run_button_label_from_editor()
            QMessageBox.information(self, "Loaded", "Loaded this run's params.json into the editor.")
        except Exception as e:
            QMessageBox.critical(self, "Failed", f"Could not load run config into editor:\n{e}")

    def on_validate(self) -> None:
        self._refresh_run_button_label_from_editor()

        cfg_dict, parse_errors = self.param_editor.get_config_dict_with_errors()
        if parse_errors:
            self._append_log("Validation results:")
            self._append_log(f"- Input parse errors ({len(parse_errors)}):")
            for e in parse_errors:
                self._append_log(f"  • {e}")
            QMessageBox.critical(self, "Input error", "Some parameters are invalid. Fix the red-bordered fields.")
            return

        preflight = validate_config(cfg_dict)

        errs = preflight.get("errors", [])
        warns = preflight.get("warnings", [])
        notes = preflight.get("notes", [])

        self._append_log("Validation results:")
        if errs:
            self._append_log(f"- Errors ({len(errs)}):")
            for e in errs:
                self._append_log(f"  • {e}")
        else:
            self._append_log("- Errors: none")

        if warns:
            self._append_log(f"- Warnings ({len(warns)}):")
            for w in warns:
                self._append_log(f"  • {w}")
        else:
            self._append_log("- Warnings: none")

        if notes:
            self._append_log(f"- Notes ({len(notes)}):")
            for n in notes:
                self._append_log(f"  • {n}")

        if errs:
            QMessageBox.critical(self, "Validation failed", "Fix parameter errors before running.")
        else:
            QMessageBox.information(self, "Validation OK", "Parameters look valid (warnings may still exist).")

    def on_run(self) -> None:
        if self._thread is not None:
            QMessageBox.warning(self, "Busy", "A simulation is already running.")
            return

        cfg_dict, parse_errors = self.param_editor.get_config_dict_with_errors()
        self._refresh_run_button_label_from_editor()

        if parse_errors:
            QMessageBox.critical(self, "Cannot run", "Fix these input errors first:\n\n- " + "\n- ".join(parse_errors))
            self._append_log("Run aborted due to input parse errors.")
            for e in parse_errors:
                self._append_log(f"  • {e}")
            return

        preflight = validate_config(cfg_dict)
        errs = preflight.get("errors", [])
        if errs:
            QMessageBox.critical(self, "Cannot run", "Validation has errors. Fix them first.")
            self._append_log("Run aborted due to validation errors.")
            for e in errs:
                self._append_log(f"  • {e}")
            return

        # Normalize aliases / backward-compatible keys before building SimConfig
        try:
            from config_schema import normalize_config_aliases  # local import keeps startup/import graph simple
            cfg_dict = normalize_config_aliases(dict(cfg_dict))
        except Exception as e:
            QMessageBox.critical(self, "Config error", f"Failed to normalize config aliases: {e}")
            return

        try:
            cfg = SimConfig.from_dict(cfg_dict)
        except Exception as e:
            QMessageBox.critical(self, "Config error", f"Failed to build SimConfig: {e}")
            return

        mode = str(getattr(cfg, "mode", "single")).strip().lower()
        trials = _safe_int(getattr(cfg, "optimizer_trials", 0), 0)

        self.progress.setValue(0)
        self._last_logged_pct = -1

        if mode == "optimize":
            self._append_log(f"Starting optimizer run… (trials={trials if trials > 0 else 'default'})")
        else:
            self._append_log("Starting simulation…")

        self.tabs.setCurrentIndex(1)
        self._set_running_ui(True)

        self._thread = QThread()
        self._worker = SimWorker(cfg=cfg, preflight=preflight)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)

        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(lambda *_: self._thread.quit() if self._thread else None)
        self._worker.cancelled.connect(lambda *_: self._thread.quit() if self._thread else None)

        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.finished.connect(lambda: self._worker.deleteLater() if self._worker else None)

        self._thread.start()

    def on_cancel(self) -> None:
        if self._worker is None:
            return
        self._append_log("Cancel requested…")
        self._worker.request_cancel()
        self.btn_cancel.setEnabled(False)

    def _on_progress(self, current: int, total: int, msg: str) -> None:
        if total <= 0:
            self.progress.setValue(0)
            self._append_log(msg)
            return

        pct = int(100.0 * (current / total))
        pct = max(0, min(100, pct))
        self.progress.setValue(pct)

        important = any(k in (msg or "").lower() for k in ["trial", "optimizer", "complete", "failed", "final", "saving"])
        if important or self._last_logged_pct < 0 or abs(pct - self._last_logged_pct) >= 5:
            self._append_log(f"[{pct:3d}%] {msg}")
            self._last_logged_pct = pct

    def _cleanup_thread_refs(self) -> None:
        self._thread = None
        self._worker = None

    def _on_finished(self, run_bundle_obj: object) -> None:
        self._set_running_ui(False)
        self.progress.setValue(100)

        run_bundle: RunBundle = run_bundle_obj  # type: ignore
        self._append_log("Run finished.")
        self._append_log(f"Saved run to: {run_bundle.run_dir}")

        try:
            generated = generate_all_plots(run_bundle)
            self._append_log(f"Plots generated: {len(generated) if isinstance(generated, list) else 'n/a'}")
        except Exception as e:
            self._append_log(f"Plot generation failed: {type(e).__name__}: {e}")

        self.history.refresh()
        self.results.set_run(run_bundle)
        self.artifacts.set_run(run_bundle)

        self.tabs.setCurrentIndex(2)
        QMessageBox.information(self, "Run complete", "Simulation finished and results saved.")
        self._cleanup_thread_refs()

    def _on_cancelled(self, msg: str) -> None:
        self._set_running_ui(False)
        self.progress.setValue(0)
        self._append_log(msg)
        QMessageBox.information(self, "Cancelled", msg)
        self._cleanup_thread_refs()

    def _on_failed(self, err: str, tb: str) -> None:
        self._set_running_ui(False)
        self.progress.setValue(0)
        self._append_log(f"Run failed: {err}")
        self._append_log("Traceback:\n" + tb)

        dlg = QMessageBox(self)
        dlg.setIcon(QMessageBox.Icon.Critical)
        dlg.setWindowTitle("Run failed")
        dlg.setText(err)
        dlg.setDetailedText(tb)
        dlg.exec()

        self._cleanup_thread_refs()

    def on_load_run_dir(self, run_dir: Path) -> None:
        if self._thread is not None:
            QMessageBox.warning(self, "Busy", "Cannot load a run while simulation is running.")
            return

        try:
            rb = load_run_bundle(run_dir)
        except Exception as e:
            QMessageBox.critical(self, "Load failed", f"Could not load run folder:\n{e}")
            return

        self._append_log(f"Loaded run folder: {str(run_dir)}")
        self.results.set_run(rb)
        self.artifacts.set_run(rb)
        self.tabs.setCurrentIndex(2)

    def closeEvent(self, event):
        try:
            if self._worker is not None:
                self._worker.request_cancel()
        except Exception:
            pass
        try:
            if self._thread is not None:
                self._thread.quit()
                self._thread.wait(1500)
        except Exception:
            pass
        super().closeEvent(event)


def launch_app() -> None:
    app = QApplication([])
    w = MainWindow()
    w.resize(1550, 980)
    w.show()
    app.exec()


if __name__ == "__main__":
    launch_app()
