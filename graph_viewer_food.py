#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Food Encounter Graph Viewer v6 (Tk + Matplotlib) — Richards analysis results.

v6 (2026-11-19, Figure Arranger port from worm_graph_viewer_v1):
  - Experiments: "Open folder…" finds every food bootstrap output folder
    inside the folder you pick (a folder whose CSVs, or whose bootstrap_model/,
    model_single/, model_double/, off_food_baselines/ subfolders, hold the
    Richards output files).  "Add folder…" adds more at any time.  Files are
    recognised by their columns exactly as v5's "Load CSVs (Auto-Detect)";
    when a folder has several candidates, bootstrap_model/ wins.  Each
    experiment loads the first time it is shown and stays cached.  Every tab
    has its own Exp dropdown; the top-bar Exp sets all tabs at once.
  - Controls live in rows at the top of each tab (no left sidebar, no
    Configure popup): data / order, tab options + colours, axes / size.
    Trace lines: one row for all groups plus "Per group…" for single groups.
  - Colour by: Group palette / Sex (lab colours) / Treatment / Genotype, plus
    a Colours… dialog for the series on the plot.  Group colours, order and
    visibility are shared by every tab and experiment.
  - Groups: every genotype in the data is listed (v5 showed only wt and
    tph-1); wt, tph-1 still come first.
  - Export data (XLSX/CSV) on every tab: exactly what the plot shows.
  - SVG export with named layers ("H : wt : fed · violin", "… · mean").
  - Figure Arranger tab (figure_tools/ in the suite root): uniform panel
    sizes, templates rebuilt for any experiment, per-panel data export,
    layered SVG / PDF / PNG.  Without figure_tools the viewer still works.
Computed values (trace means / SEM / CIs, fit-curve overlays, violin means /
percentile CIs) are unchanged from v5.
"""

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

# ── figure_tools (suite root): arranger, editable SVG, data export ───────────
_FT_DIR = Path(__file__).resolve().parent.parent / "figure_tools"
try:
    if _FT_DIR.is_dir() and str(_FT_DIR) not in sys.path:
        sys.path.insert(0, str(_FT_DIR))
    from svg_export import save_editable_svg
    from plot_data import write_plot_export, XLSX_OK
    from sex_colors import HERM_COLOR, MALE_COLOR, tint
    from figure_arranger import FigureArranger
    FT_OK, _FT_ERR = True, ""
except Exception as _e:                      # viewer works without them
    FT_OK, _FT_ERR = False, f"{type(_e).__name__}: {_e}"
    save_editable_svg = write_plot_export = FigureArranger = None
    XLSX_OK = False
    HERM_COLOR, MALE_COLOR = "#BE1E2D", "#2E3192"

    def tint(c, f):
        return c
    print(f"[food viewer] figure_tools unavailable ({_FT_ERR}) — "
          "Figure Arranger and data export are off.")

# ─────────────────────────────────────────────────────────────────────────────
# GraphPad Prism–style rcParams
# ─────────────────────────────────────────────────────────────────────────────
_PRISM_RC = {
    "figure.facecolor":     "none",
    "axes.facecolor":       "white",
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "axes.linewidth":       1.5,
    "axes.labelsize":       12,
    "axes.labelweight":     "normal",
    "axes.titlesize":       13,
    "axes.titleweight":     "bold",
    "xtick.direction":      "out",
    "ytick.direction":      "out",
    "xtick.major.width":    1.5,
    "ytick.major.width":    1.5,
    "xtick.minor.width":    1.0,
    "ytick.minor.width":    1.0,
    "xtick.major.size":     5,
    "ytick.major.size":     5,
    "xtick.labelsize":      10,
    "ytick.labelsize":      10,
    "lines.linewidth":      2.0,
    "lines.solid_capstyle": "round",
    "font.family":          "sans-serif",
    "font.sans-serif":      ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
    "legend.frameon":       False,
    "legend.fontsize":      9,
    "axes.grid":            False,
    "pdf.fonttype":         42,
    "svg.fonttype":         "none",
    "savefig.dpi":          300,
    "savefig.facecolor":    "none",
    "figure.dpi":           100,
}
plt.rcParams.update(_PRISM_RC)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
FIXED_SEX_ORDER       = ["h", "m"]
FIXED_GENOTYPE_ORDER  = ["wt", "tph-1"]
FIXED_TREATMENT_ORDER = ["fed", "30min", "3hr"]

DEFAULT_PALETTE = [
    # Hermaphrodites: fed, 30min, 3hr
    "#DB7373", "#DD4848", "#A00000",
    # Males: fed, 30min, 3hr
    "#2166AC", "#0000FF", "#000099",
    # Extras
    "#33A02C", "#8B3FA8", "#FF7F00", "#1B9EBF", "#E69F00", "#CC79A7",
]

# Colour by Treatment / Genotype
CATEGORY_PALETTE = [
    "#E8303A", "#2166AC", "#33A02C", "#8B3FA8", "#FF7F00", "#1B9EBF",
    "#F0699B", "#B15928", "#56B4E9", "#009E73", "#E69F00", "#CC79A7",
]

# Named colours offered in the Colours… dropdowns
NAMED_COLORS = {
    "Lab herm red":  HERM_COLOR,
    "Lab male blue": MALE_COLOR,
    "Herm fed":      "#DB7373",
    "Herm 30min":    "#DD4848",
    "Herm 3hr":      "#A00000",
    "Male fed":      "#2166AC",
    "Male 30min":    "#0000FF",
    "Male 3hr":      "#000099",
    "Green":         "#33A02C",
    "Purple":        "#8B3FA8",
    "Orange":        "#FF7F00",
    "Teal":          "#1B9EBF",
    "Amber":         "#E69F00",
    "Mauve":         "#CC79A7",
    "Grey":          "#888888",
    "Black":         "#000000",
}

COLOR_MODES = ["Group palette", "Sex (lab colours)", "Treatment", "Genotype"]
_SEX_TREAT_TINT = [0.0, 0.35, 0.6, 0.75]    # Sex mode: lighter per treatment

ORDER_PRESETS = ["Sex › Genotype › Treatment", "Sex › Treatment › Genotype",
                 "Treatment › Sex › Genotype", "Genotype › Sex › Treatment", "Custom"]

FIT_PARAMS = ["y_initial", "y_final", "A", "B", "M", "r_squared",
              "food_detection_score", "food_encounter_score"]

TRACE_X_MIN = -30
TRACE_X_MAX  =  30
SEM_ALPHA    = 0.28

TAB_NAMES = ["Encounter Traces", "Fit Parameters", "OFF Baseline", "OFF Traces"]
TAB_KINDS = ("trace", "violin", "violin", "trace")   # Figure Arranger size standard

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _wheel_units(event):
    """Scroll units for a <MouseWheel> event, on any platform.

    Windows reports multiples of 120 per notch; macOS reports small values
    (about 1-10), which int(delta / 120) truncates to 0 so nothing scrolls.
    """
    d = event.delta
    if d == 0:
        return 0
    if abs(d) >= 120:
        return int(-d / 120)
    return -1 if d > 0 else 1


def group_label(sex, genotype, treatment):
    return f"{sex.upper()} : {genotype} : {treatment}"

def safe_float(x, default=np.nan):
    try:    return float(x)
    except: return default

def logistic_curve(t, y_initial, y_final, B, M):
    A = y_final - y_initial
    with np.errstate(over="ignore", invalid="ignore"):
        denom = np.clip(1.0 + np.exp(-B * (t - M)), 1e-10, 1e10)
        raw   = y_initial + A / denom
    return np.where(np.isfinite(raw), raw, np.nan)

def mean_bootstrap_curve(t, group_params):
    """Vectorized: evaluate logistic for all bootstrap rows at once."""
    yi = group_params["y_initial"].values[:, None]
    yf = group_params["y_final"].values[:, None]
    B  = group_params["B"].values[:, None]
    M  = group_params["M"].values[:, None]
    A  = yf - yi
    with np.errstate(over="ignore", invalid="ignore"):
        denom  = np.clip(1.0 + np.exp(-B * (t[None, :] - M)), 1e-10, 1e10)
        curves = yi + A / denom
    curves = np.where(np.isfinite(curves), curves, np.nan)
    return np.nanmean(curves, axis=0)


def build_overlay_cache(fit_params: pd.DataFrame, t_fine: np.ndarray) -> dict:
    """Pre-compute mean + CI/SEM bands of bootstrap curves per group.
    Called once at load time.
    Each cache entry: (mean_curve, lo_ci, hi_ci, lo_sem, hi_sem)
      CI  = 2.5/97.5 percentile across replicate curves
      SEM = mean ± std(curves) / sqrt(N)
    """
    cache = {}
    if fit_params is None:
        return cache
    needed = {"y_initial", "y_final", "B", "M"}
    if not needed.issubset(fit_params.columns):
        return cache
    fp = fit_params.copy()
    if "converged" in fp.columns:
        fp = fp[fp["converged"].astype(str).str.strip().str.lower() == "true"]
    fp = fp.dropna(subset=["y_initial", "y_final", "B", "M"])
    for (sex, genotype, treatment), sub in fp.groupby(["sex", "strain_genotype", "treatment"]):
        if sub.empty:
            continue
        # Evaluate every bootstrap replicate's curve  (n_reps × n_timepoints)
        yi = sub["y_initial"].values[:, None]
        yf = sub["y_final"].values[:, None]
        B  = sub["B"].values[:, None]
        M  = sub["M"].values[:, None]
        A  = yf - yi
        with np.errstate(over="ignore", invalid="ignore"):
            denom  = np.clip(1.0 + np.exp(-B * (t_fine[None, :] - M)), 1e-10, 1e10)
            curves = yi + A / denom
        curves   = np.where(np.isfinite(curves), curves, np.nan)
        mean_c   = np.nanmean(curves, axis=0)
        if not np.any(np.isfinite(mean_c)):
            continue
        lo_ci    = np.nanpercentile(curves, 2.5,  axis=0)
        hi_ci    = np.nanpercentile(curves, 97.5, axis=0)
        n        = np.sum(np.isfinite(curves), axis=0)
        std_c    = np.nanstd(curves, axis=0, ddof=1)
        sem_c    = np.where(n > 1, std_c / np.sqrt(n), np.nan)
        lo_sem   = mean_c - sem_c
        hi_sem   = mean_c + sem_c
        cache[(str(sex), str(genotype), str(treatment))] = (
            mean_c, lo_ci, hi_ci, lo_sem, hi_sem
        )
    return cache


def compute_trace_stats(df: pd.DataFrame,
                        smooth_sigma: float = 0.0) -> Dict[Tuple, Tuple]:
    """
    Pre-compute (t, mu, lo, hi) for every (sex, genotype, treatment) group.
    For individual traces: mean +/- SEM across animals.
    For bootstrap traces: mean + 2.5/97.5 percentile CI across replicate means.
    smooth_sigma > 0 applies Gaussian smoothing to mu/lo/hi.
    """
    cache = {}
    has_animal   = {"assay_num", "track_num"}.issubset(df.columns)
    is_bootstrap = "bootstrap_replicate" in df.columns

    work = df.copy()
    work["time_rel"] = pd.to_numeric(work["time_rel"], errors="coerce")
    work["speed"]    = pd.to_numeric(work["speed"],    errors="coerce")
    work = work.dropna(subset=["time_rel", "speed"])
    work = work[(work["time_rel"] >= TRACE_X_MIN) & (work["time_rel"] <= TRACE_X_MAX)]

    for (sex, genotype, treatment), sub in work.groupby(["sex", "strain_genotype", "treatment"]):
        if has_animal:
            sub = sub.copy()
            sub["_aid"] = sub["assay_num"].astype(str) + "|" + sub["track_num"].astype(str)
            per_a = sub.groupby(["_aid", "time_rel"])["speed"].mean().reset_index()
            agg   = per_a.groupby("time_rel")["speed"].agg(["mean", "sem"]).sort_index()
            t  = agg.index.values
            mu = agg["mean"].values
            lo = mu - np.nan_to_num(agg["sem"].values)
            hi = mu + np.nan_to_num(agg["sem"].values)
        elif is_bootstrap:
            per_rep = sub.groupby(["bootstrap_replicate", "time_rel"])["speed"].mean().reset_index()
            grp = per_rep.groupby("time_rel")["speed"]
            t  = grp.mean().index.values
            mu = grp.mean().values
            lo = grp.quantile(0.025).values
            hi = grp.quantile(0.975).values
        else:
            agg = sub.groupby("time_rel")["speed"].agg(["mean", "sem"]).sort_index()
            t  = agg.index.values
            mu = agg["mean"].values
            lo = mu - np.nan_to_num(agg["sem"].values)
            hi = mu + np.nan_to_num(agg["sem"].values)

        if smooth_sigma > 0:
            mu = gaussian_filter1d(mu, sigma=smooth_sigma)
            lo = gaussian_filter1d(lo, sigma=smooth_sigma)
            hi = gaussian_filter1d(hi, sigma=smooth_sigma)

        cache[(str(sex), str(genotype), str(treatment))] = (t, mu, lo, hi)
    return cache


def _postprocess_svg(svg_bytes: bytes) -> bytes:
    """
    Post-process matplotlib SVG for PowerPoint / LibreOffice import:
      1. Remove patch_1/patch_2 background rects -> truly transparent.
      2. Clear residual white fills.
      3. Unwrap <g id="figure_1"> so the import is ungroupable.
    """
    import xml.etree.ElementTree as ET
    import io as _io
    SVG_NS = "http://www.w3.org/2000/svg"
    for prefix, uri in [("", SVG_NS),
                        ("xlink",    "http://www.w3.org/1999/xlink"),
                        ("inkscape", "http://www.inkscape.org/namespaces/inkscape"),
                        ("rdf",      "http://www.w3.org/1999/02/22-rdf-syntax-ns#"),
                        ("dc",       "http://purl.org/dc/elements/1.1/"),
                        ("cc",       "http://creativecommons.org/ns#")]:
        ET.register_namespace(prefix, uri)
    root = ET.fromstring(svg_bytes)

    def _rm_bg(parent):
        for child in list(parent):
            if child.get("id", "") in ("patch_1", "patch_2"):
                parent.remove(child)
            else:
                _rm_bg(child)
    _rm_bg(root)

    for el in root.iter():
        s = el.get("style", "")
        if s:
            for w in ("fill: #ffffff", "fill:#ffffff", "fill: white", "fill:white"):
                s = s.replace(w, "fill: none")
            el.set("style", s)

    for child in list(root):
        if child.get("id") == "figure_1":
            idx = list(root).index(child)
            root.remove(child)
            for i, gc in enumerate(child):
                root.insert(idx + i, gc)
            break

    buf = _io.BytesIO()
    ET.ElementTree(root).write(buf, xml_declaration=True, encoding="utf-8")
    return buf.getvalue()


def _gid_errorbar(eb, name: str):
    """Name every part of an errorbar (point, caps, bars) for the SVG layers."""
    try:
        data_line, caplines, barcols = eb.lines
        if data_line is not None:
            data_line.set_gid(f"{name} · point")
        for c in caplines:
            c.set_gid(f"{name} · cap")
        for b in barcols:
            b.set_gid(f"{name} · bar")
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Simple Tk-native colour picker (no system dialog — avoids macOS crash)
# ─────────────────────────────────────────────────────────────────────────────
_PICKER_SWATCHES = [
    "#FF0000","#CC0000","#990000","#FF6600","#FF9900","#FFCC00","#FFFF00","#CCCC00",
    "#00FF00","#00CC00","#009900","#006600","#33A02C","#00FF99","#00CCAA","#009966",
    "#0000FF","#0000CC","#000099","#2166AC","#1B9EBF","#00CCFF","#00FFFF","#0099CC",
    "#FF00FF","#CC00CC","#990099","#8B3FA8","#CC79A7","#F0699B","#FF6699","#FF99CC",
    "#663300","#996633","#B15928","#CC9966","#FF7F00","#FFAA00","#E69F00","#FFCC66",
    "#000000","#333333","#666666","#999999","#BBBBBB","#CCCCCC","#DDDDDD","#FFFFFF",
    "#DB7373","#DD4848","#A00000","#C0392B","#E74C3C","#922B21","#7B241C","#641E16",
]

def _ask_color(parent, initial_color: str = "#888888", title: str = "Choose colour") -> str | None:
    result = [None]
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.resizable(False, False)
    dlg.grab_set()

    COLS = 8
    grid = ttk.Frame(dlg, padding=8)
    grid.pack()
    current_hex = [initial_color.upper()]

    def _pick(hex_col):
        current_hex[0] = hex_col.upper()
        hex_e.delete(0, tk.END)
        hex_e.insert(0, current_hex[0])
        preview_lbl.config(bg=current_hex[0])

    for i, col in enumerate(_PICKER_SWATCHES):
        r, c = divmod(i, COLS)
        tk.Button(grid, bg=col, width=2, relief="flat", bd=1, activebackground=col,
                  command=lambda h=col: _pick(h)).grid(row=r, column=c, padx=1, pady=1,
                                                       ipadx=2, ipady=4)

    bot = ttk.Frame(dlg, padding=(8, 0, 8, 8))
    bot.pack(fill=tk.X)
    ttk.Label(bot, text="Hex:").pack(side=tk.LEFT)
    hex_e = ttk.Entry(bot, width=9)
    hex_e.insert(0, current_hex[0])
    hex_e.pack(side=tk.LEFT, padx=(2, 6))
    preview_lbl = tk.Label(bot, bg=initial_color, width=4, relief="sunken", bd=2)
    preview_lbl.pack(side=tk.LEFT, padx=(0, 6))

    def _hex_changed(*_):
        val = hex_e.get().strip()
        if not val.startswith("#"):
            val = "#" + val
        try:
            dlg.winfo_rgb(val)
            current_hex[0] = val.upper()
            preview_lbl.config(bg=current_hex[0])
        except Exception:
            pass
    hex_e.bind("<KeyRelease>", _hex_changed)

    def _ok():
        result[0] = current_hex[0]
        dlg.destroy()
    ttk.Button(bot, text="OK",     command=_ok).pack(side=tk.RIGHT, padx=(4, 0))
    ttk.Button(bot, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT)
    dlg.wait_window()
    return result[0]


def _color_name(hex_color: str) -> str:
    for name, c in NAMED_COLORS.items():
        if c.lower() == str(hex_color).lower():
            return name
    return str(hex_color).upper()


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class GroupConfig:
    sex:       str
    genotype:  str
    treatment: str
    visible:   bool = True
    color:     str  = "#888888"        # "Group palette" colour
    override:  Optional[str] = None    # picked in Colours… (wins over Colour by)
    # Per-group trace lines
    show_raw_mean: bool = True
    show_raw_sem:  bool = True
    show_fit_line: bool = True
    show_fit_ci:   bool = False

    @property
    def key(self): return (self.sex, self.genotype, self.treatment)

    @property
    def label(self): return group_label(self.sex, self.genotype, self.treatment)


DATA_KINDS = ("original_traces", "bootstrap_traces", "fit_params",
              "off_baseline_boot", "off_baseline_ind", "off_traces")
KIND_LABELS = {"original_traces": "orig traces", "bootstrap_traces": "boot traces",
               "fit_params": "fit params", "off_baseline_boot": "OFF boot",
               "off_baseline_ind": "OFF ind", "off_traces": "OFF traces"}


@dataclass
class Experiment:
    """One food bootstrap output folder."""
    name: str
    path: Path
    files: Dict[str, Path] = field(default_factory=dict)       # kind -> CSV
    data: Dict[str, pd.DataFrame] = field(default_factory=dict)
    loaded: bool = False
    error: str = ""
    on_cache: Dict[float, Dict] = field(default_factory=dict)  # sigma -> stats
    off_cache: Dict[float, Dict] = field(default_factory=dict)
    overlay_cache: Optional[Dict] = None


def classify_csv(cols, filepath) -> Optional[str]:
    """Which Richards output a CSV is, from its columns (v5 Auto-Detect rules)."""
    cols  = set(cols)
    fname = str(filepath).lower()
    if {"y_initial", "y_final", "B", "M", "r_squared", "bootstrap_replicate"}.issubset(cols):
        return "fit_params"
    if {"time_rel", "speed", "treatment", "sex", "strain_genotype"}.issubset(cols):
        if "off" in fname and any(k in fname for k in ("window", "trace", "windowed")):
            return "off_traces"
        if {"assay_num", "track_num"}.issubset(cols):
            return "original_traces"
        if "bootstrap_replicate" in cols:
            return "bootstrap_traces"
        if "original" in fname:
            return "original_traces"
        return "bootstrap_traces"
    if {"baseline_speed", "treatment", "sex", "strain_genotype"}.issubset(cols):
        if "bootstrap_replicate" in cols or "sample_size" in cols:
            return "off_baseline_boot"
        if {"assay_num", "track_num"}.issubset(cols):
            return "off_baseline_ind"
        return "off_baseline_boot" if "bootstrap" in fname else "off_baseline_ind"
    return None


# Subfolders the bootstrap script writes; searched in this order (first file
# of each kind wins, so bootstrap_model/ beats model_single/ etc.)
KNOWN_SUBDIRS = ("bootstrap_model", "model_single", "model_double", "off_food_baselines")
_SEARCH = ("bootstrap_model", ".", "model_single", "model_double", "off_food_baselines")
_SKIP_DIRS = {"behavioral_context", "permutation_data", "diagnostics", "__pycache__"}


def experiment_sources(d: Path) -> Dict[str, Path]:
    """kind -> CSV for the Richards outputs in folder d (header-only reads)."""
    found: Dict[str, Path] = {}
    for sub in _SEARCH:
        dd = d if sub == "." else d / sub
        if not dd.is_dir():
            continue
        for f in sorted(dd.glob("*.csv")):
            if f.name.startswith("."):          # macOS "._" AppleDouble files
                continue
            try:
                cols = pd.read_csv(f, nrows=0).columns
            except Exception:
                continue
            kind = classify_csv(cols, f)
            if kind and kind not in found:
                found[kind] = f
    return found


def discover_experiments(root: Path, max_depth: int = 6) -> List[Tuple[Path, Dict[str, Path]]]:
    """Every output folder at or below root, with its files."""
    root = Path(root).resolve()
    out = []
    for dirpath, dirnames, _files in os.walk(root):
        d = Path(dirpath)
        depth = len(d.relative_to(root).parts)
        dirnames[:] = sorted(x for x in dirnames
                             if not x.startswith(".") and x not in _SKIP_DIRS)
        if depth >= max_depth:
            dirnames[:] = []
        src = experiment_sources(d)
        if src:
            out.append((d, src))
            dirnames[:] = [x for x in dirnames if x not in KNOWN_SUBDIRS]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main application
# ─────────────────────────────────────────────────────────────────────────────
class RichardsViewerApp:
    _DEFAULT_MIN_SPACING = 0.8

    # Figure Arranger host interface
    xlsx_ok = XLSX_OK
    recolor_on_load = False      # keep the colours chosen here

    def __init__(self, root: tk.Tk):
        self._in_refresh = False
        self._loading = False
        self.root = root
        self.root.title("Food Encounter Graph Viewer v6")
        self.root.geometry("1450x920")

        self.experiments: Dict[str, Experiment] = {}
        self.groups: Dict[Tuple, GroupConfig] = {}
        self.custom_order: List[Tuple] = []
        self._plot_export: Dict[int, Optional[dict]] = {}
        self._overlay_t = np.linspace(-30, 30, 400)

        n = len(TAB_NAMES)
        self.global_exp_var = tk.StringVar()
        self.tab_exp  = [tk.StringVar() for _ in range(n)]
        self.tab_sex  = [tk.StringVar(value="All") for _ in range(n)]
        self.tab_geno = [tk.StringVar(value="All") for _ in range(n)]
        self.tab_trt  = [tk.StringVar(value="All") for _ in range(n)]
        self.order_var  = tk.StringVar(value=ORDER_PRESETS[0])
        self.color_mode = tk.StringVar(value=COLOR_MODES[0])

        # Trace lines (applied to all groups; "Per group…" for single groups)
        self.show_raw_mean    = tk.BooleanVar(value=True)
        self.show_raw_sem     = tk.BooleanVar(value=True)
        self.show_overlay     = tk.BooleanVar(value=True)
        self.show_overlay_ci  = tk.BooleanVar(value=False)
        self.overlay_ci_mode  = tk.StringVar(value="ci")   # "ci" or "sem"
        self.smooth_sigma     = tk.StringVar(value="0")
        self.show_legend      = tk.BooleanVar(value=True)
        self.show_xlabel      = tk.BooleanVar(value=True)

        # Violins
        self.param_var      = tk.StringVar(value="y_initial")
        self.off_source     = tk.StringVar(value="bootstrap")
        self.violin_auto_w  = tk.BooleanVar(value=True)
        self.violin_w       = tk.StringVar(value="0.5")
        self.violin_auto_bw = tk.BooleanVar(value=False)
        self.violin_bw      = tk.StringVar(value="0.3")
        self.min_spacing    = tk.StringVar(value=str(self._DEFAULT_MIN_SPACING))

        # Axes / titles / fonts / size (per tab)
        self.y_auto = [tk.BooleanVar(value=True) for _ in range(n)]
        self.y_min  = [tk.StringVar(value="0") for _ in range(n)]
        self.y_max  = [tk.StringVar(value="0.35") for _ in range(n)]
        self.tab_titles = [tk.StringVar() for _ in range(n)]
        self.ytick_step = [tk.StringVar() for _ in range(n)]
        self.xtick_step = [tk.StringVar() for _ in range(n)]
        self.ydecimal_n = [tk.StringVar() for _ in range(n)]
        self.fig_w = [tk.StringVar(value="10") for _ in range(n)]
        self.fig_h = [tk.StringVar(value="6") for _ in range(n)]
        self.font_auto     = tk.BooleanVar(value=True)
        self.font_title_sz = tk.StringVar(value="13")
        self.font_label_sz = tk.StringVar(value="12")
        self.font_tick_sz  = tk.StringVar(value="10")

        self._colors_win = self._arrange_win = self._lines_win = None
        self.arranger = None

        self._build_ui()
        self.refresh()

    # ─────────────────────────────────────────────────────────────────────────
    # UI construction
    # ─────────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=(6, 6, 6, 0))
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(top, text="Open folder…",
                   command=lambda: self.open_folder(add=False)).pack(side=tk.LEFT)
        ttk.Button(top, text="Add folder…",
                   command=lambda: self.open_folder(add=True)).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Button(top, text="Load CSVs…",
                   command=self.load_csvs).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(top, text="Exp (all tabs):").pack(side=tk.LEFT)
        self.global_exp_cb = ttk.Combobox(top, textvariable=self.global_exp_var,
                                          state="readonly", width=34, values=[])
        self.global_exp_cb.pack(side=tk.LEFT, padx=(2, 10))
        self.global_exp_cb.bind("<<ComboboxSelected>>", lambda _: self._on_global_exp())
        self.exp_status = ttk.Label(top, text="Open a folder: every food bootstrap output "
                                              "folder inside it becomes an experiment.",
                                    foreground="gray", font=("", 9))
        self.exp_status.pack(side=tk.LEFT, fill=tk.X, expand=True)
        if not FT_OK:
            ttk.Label(self.root, foreground="red", font=("", 9),
                      text=f"figure_tools could not be loaded ({_FT_ERR}) — Figure Arranger "
                           "and Export data are off; everything else works.").pack(
                side=tk.TOP, anchor="w", padx=6)
        body = ttk.Frame(self.root, padding=6)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._build_tabs(body)

    # small widget helpers ----------------------------------------------------
    def _lbl(self, parent, text, padx=(0, 0)):
        ttk.Label(parent, text=text).pack(side=tk.LEFT, padx=padx)

    def _entry(self, parent, var, width=5, label=None, cmd=None, padx=(2, 6)):
        if label:
            ttk.Label(parent, text=label).pack(side=tk.LEFT)
        e = ttk.Entry(parent, textvariable=var, width=width)
        e.pack(side=tk.LEFT, padx=padx)
        # redraw while typing, as v5 / v3 did (size boxes use Apply instead)
        for ev in ("<Return>", "<FocusOut>", "<KeyRelease>"):
            e.bind(ev, lambda _e: (cmd or self.refresh)())
        return e

    def _check(self, parent, text, var, cmd=None, padx=(0, 8)):
        ttk.Checkbutton(parent, text=text, variable=var,
                        command=cmd or self.refresh).pack(side=tk.LEFT, padx=padx)

    def _combo(self, parent, var, values, width, label=None, cmd=None):
        if label:
            ttk.Label(parent, text=label).pack(side=tk.LEFT)
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width)
        cb.pack(side=tk.LEFT, padx=(2, 8))
        cb.bind("<<ComboboxSelected>>", lambda _e: (cmd or self.refresh)())
        return cb

    def _sep(self, parent):
        ttk.Separator(parent, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=2)

    def _build_tabs(self, parent):
        self.nb = ttk.Notebook(parent)
        self.nb.pack(fill=tk.BOTH, expand=True)
        self.tab_frames = [ttk.Frame(self.nb) for _ in TAB_NAMES]
        for f, name in zip(self.tab_frames, TAB_NAMES):
            self.nb.add(f, text=name)
        self.tab_arranger = ttk.Frame(self.nb)
        self.nb.add(self.tab_arranger, text="Figure Arranger")
        self.nb.bind("<<NotebookTabChanged>>", lambda _: self._on_tab_change())

        self._tab_exp_cbs, self._sex_cbs, self._geno_cbs, self._trt_cbs = {}, {}, {}, {}
        self._tab_send_lbls = {}
        self._fig_margins, self._fig_canvas = {}, {}
        self._fig_workspace, self._fig_win_id = {}, {}

        violin_m = dict(left=0.15, right=0.97, top=0.93, bottom=0.32)
        trace_m  = dict(left=0.15, right=0.97, top=0.92, bottom=0.12)
        margins = [trace_m, violin_m, violin_m, trace_m]
        rows = [self._row_traces, self._row_fit, self._row_offbase, self._row_traces]
        self.figs, self.axes, self.canvases = [], [], []
        for idx, tab in enumerate(self.tab_frames):
            ctrl = ttk.Frame(tab)
            ctrl.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 2))
            self._row_data(ctrl, idx)
            rows[idx](ctrl, idx)
            fig, ax, canvas = self._make_tab(tab, idx, dict(margins[idx]))
            self.figs.append(fig); self.axes.append(ax); self.canvases.append(canvas)
        self.fig_tr, self.fig_fit, self.fig_ob, self.fig_ot = self.figs
        self.ax_tr, self.ax_fit, self.ax_ob, self.ax_ot = self.axes
        self.canvas_tr, self.canvas_fit, self.canvas_ob, self.canvas_ot = self.canvases

        if FT_OK:
            try:
                self.arranger = FigureArranger(self.tab_arranger, self)
                self._bind_wheel(self.arranger.cv)
            except Exception as e:
                self.arranger = None
                ttk.Label(self.tab_arranger, foreground="red",
                          text=f"Figure Arranger failed to start: {e}").pack(padx=20, pady=20)
        else:
            ttk.Label(self.tab_arranger, foreground="red",
                      text=f"Figure Arranger unavailable — figure_tools could not be loaded "
                           f"({_FT_ERR}).").pack(padx=20, pady=20)

    @staticmethod
    def _bind_wheel(cv):
        def _y(e):
            cv.yview_scroll(-1 if getattr(e, "num", 0) == 4 else 1 if getattr(e, "num", 0) == 5
                            else _wheel_units(e), "units")
        def _x(e):
            cv.xview_scroll(_wheel_units(e), "units")
        cv.bind("<MouseWheel>", _y)
        cv.bind("<Shift-MouseWheel>", _x)
        cv.bind("<Button-4>", _y)
        cv.bind("<Button-5>", _y)

    # ── control rows ────────────────────────────────────────────────────────
    def _row_data(self, ctrl, idx):
        """Row 1 (every tab): which data, and in which order."""
        row = ttk.Frame(ctrl); row.pack(fill=tk.X, pady=(0, 2))
        self._tab_exp_cbs[idx] = self._combo(row, self.tab_exp[idx], [], 26, "Exp:",
                                             cmd=self.refresh)
        self._sex_cbs[idx]  = self._combo(row, self.tab_sex[idx],  ["All"], 6,  "Sex:")
        self._geno_cbs[idx] = self._combo(row, self.tab_geno[idx], ["All"], 12, "Genotype:")
        self._trt_cbs[idx]  = self._combo(row, self.tab_trt[idx],  ["All"], 8,  "Treatment:")
        self._sep(row)
        self._combo(row, self.order_var, ORDER_PRESETS, 24, "Order:", cmd=self._on_order_preset)
        ttk.Button(row, text="Arrange / show…", command=self._open_arrange).pack(side=tk.LEFT)

    def _colour_widgets(self, row):
        self._sep(row)
        self._combo(row, self.color_mode, COLOR_MODES, 16, "Colour by:", cmd=self._on_color_mode)
        ttk.Button(row, text="Colours…", command=self._open_colors).pack(side=tk.LEFT)

    def _axes_row(self, ctrl, idx, x_step=False):
        row = ttk.Frame(ctrl); row.pack(fill=tk.X)
        self._lbl(row, "Y:")
        self._check(row, "Auto", self.y_auto[idx], padx=(2, 4))
        self._entry(row, self.y_min[idx], 6, "min")
        self._entry(row, self.y_max[idx], 6, "max")
        self._entry(row, self.ytick_step[idx], 5, "Y step")
        if x_step:
            self._entry(row, self.xtick_step[idx], 5, "X step")
        self._entry(row, self.ydecimal_n[idx], 3, "decimals")
        self._sep(row)
        self._entry(row, self.tab_titles[idx], 16, "Title")
        self._sep(row)
        self._check(row, "Auto fonts", self.font_auto, padx=(0, 4))
        self._entry(row, self.font_title_sz, 3, "T", padx=(1, 3))
        self._entry(row, self.font_label_sz, 3, "L", padx=(1, 3))
        self._entry(row, self.font_tick_sz, 3, "K", padx=(1, 3))
        self._sep(row)
        self._entry(row, self.fig_w[idx], 5, "W", cmd=lambda: None, padx=(1, 3))
        self._entry(row, self.fig_h[idx], 5, "H (in)", cmd=lambda: None, padx=(1, 3))
        ttk.Button(row, text="Apply", style="Toolbutton",
                   command=lambda i=idx: self._apply_fig_size(i)).pack(side=tk.LEFT)
        ttk.Button(row, text="All tabs", style="Toolbutton",
                   command=lambda i=idx: self._apply_fig_size_all(i)).pack(side=tk.LEFT)

    def _row_traces(self, ctrl, idx):
        row = ttk.Frame(ctrl); row.pack(fill=tk.X, pady=(0, 2))
        self._lbl(row, "Lines (all groups):", padx=(0, 4))
        self._check(row, "Trace", self.show_raw_mean, cmd=self._apply_lines_all, padx=(0, 4))
        self._check(row, "SEM / CI", self.show_raw_sem, cmd=self._apply_lines_all, padx=(0, 4))
        if idx == 0:
            self._check(row, "Model fit", self.show_overlay, cmd=self._apply_lines_all, padx=(0, 4))
            self._check(row, "Fit band", self.show_overlay_ci, cmd=self._apply_lines_all,
                        padx=(0, 2))
            for txt, val in (("95% CI", "ci"), ("SEM", "sem")):
                ttk.Radiobutton(row, text=txt, variable=self.overlay_ci_mode, value=val,
                                command=self.refresh).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(row, text="Per group…", command=self._open_lines).pack(side=tk.LEFT, padx=(4, 0))
        self._sep(row)
        self._entry(row, self.smooth_sigma, 4, "Smoothing σ")
        self._check(row, "Legend", self.show_legend)
        self._check(row, "X labels", self.show_xlabel)
        self._colour_widgets(row)
        self._axes_row(ctrl, idx, x_step=True)

    def _violin_widgets(self, row):
        self._sep(row)
        self._lbl(row, "Violin W")
        self._entry(row, self.violin_w, 4, padx=(2, 2))
        self._check(row, "Auto", self.violin_auto_w, padx=(0, 6))
        self._lbl(row, "BW")
        self._entry(row, self.violin_bw, 4, padx=(2, 2))
        self._check(row, "Scott", self.violin_auto_bw, padx=(0, 6))
        self._entry(row, self.min_spacing, 4, "Min spacing (in)")
        self._check(row, "X labels", self.show_xlabel)

    def _row_fit(self, ctrl, idx):
        row = ttk.Frame(ctrl); row.pack(fill=tk.X, pady=(0, 2))
        self._combo(row, self.param_var, FIT_PARAMS, 20, "Parameter:")
        self._violin_widgets(row)
        self._colour_widgets(row)
        self._axes_row(ctrl, idx)

    def _row_offbase(self, ctrl, idx):
        row = ttk.Frame(ctrl); row.pack(fill=tk.X, pady=(0, 2))
        self._lbl(row, "Source:", padx=(0, 2))
        for txt, val in (("Bootstrap", "bootstrap"), ("Individual", "individual")):
            ttk.Radiobutton(row, text=txt, variable=self.off_source, value=val,
                            command=self.refresh).pack(side=tk.LEFT, padx=(0, 4))
        self._violin_widgets(row)
        self._colour_widgets(row)
        self._axes_row(ctrl, idx)

    def _make_tab(self, tab, idx, margins, default_w=10, default_h=6):
        workspace_bg = "#ffffff"
        bar = ttk.Frame(tab)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        send_f = ttk.Frame(bar)
        send_f.pack(side=tk.RIGHT, padx=(4, 2))
        ttk.Button(send_f, text="Send to Figure Arranger →",
                   command=self._send_to_arranger,
                   state="normal" if FT_OK else "disabled").pack(side=tk.RIGHT)
        ttk.Button(send_f, text="Export data (XLSX/CSV)…",
                   command=self._export_plot_data,
                   state="normal" if FT_OK else "disabled").pack(side=tk.RIGHT, padx=(0, 4))
        ttk.Button(send_f, text="Export figure (SVG/PDF/PNG)…",
                   command=self._export_figure).pack(side=tk.RIGHT, padx=(0, 4))
        lbl = ttk.Label(send_f, text="", foreground="gray", font=("", 8))
        lbl.pack(side=tk.RIGHT, padx=(0, 6))
        self._tab_send_lbls[idx] = lbl

        workspace = tk.Canvas(tab, bg=workspace_bg, highlightthickness=0)
        workspace.pack(fill=tk.BOTH, expand=True, side=tk.TOP)
        fig = Figure(figsize=(default_w, default_h), facecolor="none")
        ax = fig.add_subplot(111)
        ax.set_facecolor("none")
        fig.subplots_adjust(**margins)
        mpl_canvas = FigureCanvasTkAgg(fig, master=workspace)
        widget = mpl_canvas.get_tk_widget()
        px_w, px_h = int(default_w * fig.dpi), int(default_h * fig.dpi)
        widget.config(width=px_w, height=px_h, bg=workspace_bg)
        win_id = workspace.create_window(0, 0, window=widget, anchor="nw")

        def _center(event, ws=workspace, wid=win_id, fw=px_w, fh=px_h):
            ws.coords(wid, max(0, (event.width - fw) // 2), max(0, (event.height - fh) // 2))
        workspace.bind("<Configure>", _center)
        NavigationToolbar2Tk(mpl_canvas, bar).pack(side=tk.LEFT)

        self._fig_margins[fig] = margins
        self._fig_canvas[fig] = mpl_canvas
        self._fig_workspace[fig] = workspace
        self._fig_win_id[fig] = win_id
        ax.text(0.5, 0.5, "Open a folder to begin", ha="center", va="center",
                fontsize=16, color="gray", transform=ax.transAxes)
        return fig, ax, mpl_canvas

    # ─────────────────────────────────────────────────────────────────────────
    # Experiments
    # ─────────────────────────────────────────────────────────────────────────
    def open_folder(self, add: bool = False):
        d = filedialog.askdirectory(
            title="Add a folder of experiments" if add else
                  "Open a folder (every food bootstrap output folder inside it is an experiment)")
        if not d:
            return
        root = Path(d).resolve()
        self.root.config(cursor="watch"); self.root.update_idletasks()
        try:
            found = discover_experiments(root)
        finally:
            self.root.config(cursor="")
        if not found:
            messagebox.showerror("No experiments found",
                                 f"No Richards output CSVs (fit parameters, windowed speed, "
                                 f"OFF-food baselines) in\n{root}\nor its subfolders.")
            return
        if not add:
            self.experiments.clear()
            self._plot_export.clear()
        have = {e.path.resolve() for e in self.experiments.values()}
        new = []
        for p, src in found:
            if p.resolve() in have:
                continue
            rel = p.relative_to(root) if p.is_relative_to(root) else Path(p.name)
            if str(rel) == ".":
                name = (f"{root.parent.name}/{root.name}" if root.name in KNOWN_SUBDIRS
                        else root.name)
            else:
                name = rel.as_posix()
            base, k = name, 2
            while name in self.experiments:
                name = f"{base} ({k})"; k += 1
            self.experiments[name] = Experiment(name, p, files=src)
            new.append(name)
        self._update_exp_lists()
        if new:
            first = new[0]
            if not add or not self.global_exp_var.get():
                self.global_exp_var.set(first)
                for v in self.tab_exp:
                    v.set(first)
            self._exp(first)
        self.refresh()
        self._set_status(f"{len(new)} experiment(s) {'added' if add else 'found'} in {root} "
                         f"— {len(self.experiments)} open.")

    MANUAL_EXP = "Loaded CSVs"

    def load_csvs(self):
        """v5 'Load CSVs (Auto-Detect)': pick any Richards output CSVs (from
        any folders); each is recognised by its columns and goes into the
        'Loaded CSVs' experiment (a later file of the same type replaces the
        earlier one, as in v5)."""
        files = filedialog.askopenfilenames(
            title="Select Richards output CSVs",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not files:
            return
        name = self.MANUAL_EXP
        e = self.experiments.get(name)
        if e is None:
            e = self.experiments[name] = Experiment(name, Path(files[0]).parent)
        got, bad = [], []
        for fp in files:
            try:
                cols = pd.read_csv(fp, nrows=0).columns
            except Exception as ex:
                messagebox.showerror("Load error", f"Could not read:\n{fp}\n\n{ex}")
                continue
            kind = classify_csv(cols, fp)
            if kind is None:
                bad.append(fp)
                continue
            e.files[kind] = Path(fp)
            got.append(KIND_LABELS[kind])
        for fp in bad:
            messagebox.showwarning("Unrecognized",
                                   f"Could not classify CSV (unexpected columns):\n{fp}")
        if not got:
            return
        # reload this experiment with the new file set
        e.loaded, e.error, e.data = False, "", {}
        e.on_cache, e.off_cache, e.overlay_cache = {}, {}, None
        self._plot_export.clear()
        self._update_exp_lists()
        self.global_exp_var.set(name)
        for v in self.tab_exp:
            v.set(name)
        self._exp(name)
        self.refresh()
        messagebox.showinfo("Loaded", "Loaded:\n" + "\n".join(f"  \u2022 {x}" for x in got))

    def _exp(self, name: str) -> Optional[Experiment]:
        """The experiment, loaded on first use (then cached)."""
        e = self.experiments.get(name)
        if e is None or e.loaded or e.error:
            return e if (e is not None and e.loaded) else None
        self.root.config(cursor="watch"); self.root.update_idletasks()
        try:
            for kind, fp in e.files.items():
                df = pd.read_csv(fp)
                e.data[kind] = df
                self._populate_groups(df)
            e.loaded = True
        except Exception as ex:
            e.error = str(ex)
            messagebox.showerror("Load failed", f"{name}\n\n{ex}")
        finally:
            self.root.config(cursor="")
        return e if e.loaded else None

    def _on_traces(self, e: Experiment):
        """Encounter traces: original (per animal) if present, else bootstrap."""
        if "original_traces" in e.data:
            return e.data["original_traces"], "original_traces"
        if "bootstrap_traces" in e.data:
            return e.data["bootstrap_traces"], "bootstrap_traces"
        return None, None

    def _stats(self, e: Experiment, which: str) -> Dict:
        sigma = self._get_smooth_sigma()
        cache = e.on_cache if which == "on" else e.off_cache
        if sigma not in cache:
            df = self._on_traces(e)[0] if which == "on" else e.data.get("off_traces")
            self.root.config(cursor="watch"); self.root.update_idletasks()
            try:
                cache[sigma] = compute_trace_stats(df, smooth_sigma=sigma) if df is not None else {}
            finally:
                self.root.config(cursor="")
        return cache[sigma]

    def _overlay(self, e: Experiment) -> Dict:
        if e.overlay_cache is None:
            e.overlay_cache = build_overlay_cache(e.data.get("fit_params"), self._overlay_t)
        return e.overlay_cache

    def _tab_experiment(self, idx: int) -> Optional[Experiment]:
        return self._exp(self.tab_exp[idx].get())

    def _update_exp_lists(self):
        names = list(self.experiments)
        self.global_exp_cb.configure(values=names)
        for cb in self._tab_exp_cbs.values():
            cb.configure(values=names)

    def _on_global_exp(self):
        for v in self.tab_exp:
            v.set(self.global_exp_var.get())
        self.refresh()

    def _set_status(self, extra: str = ""):
        idx = self._active_idx()
        name = self.tab_exp[idx].get() if idx < len(TAB_NAMES) else self.global_exp_var.get()
        e = self.experiments.get(name)
        if e is None:
            txt = extra or ("Open a folder: every food bootstrap output folder inside it "
                            "becomes an experiment.")
        elif e.error:
            txt = f"{name}: failed to load — {e.error}"
        else:
            have = " · ".join(f"{KIND_LABELS[k]} {'✓' if k in e.files else '✗'}" for k in DATA_KINDS)
            txt = f"{len(self.experiments)} experiment(s) · {name}: {have} — {e.path}"
            if extra:
                txt = extra + "   " + txt
        self.exp_status.configure(text=txt, foreground="black" if e else "gray")

    # Figure Arranger host interface ----------------------------------------
    def experiment_names(self) -> List[str]:
        return list(self.experiments)

    def current_experiment(self) -> str:
        idx = self._active_idx()
        return self.tab_exp[idx].get() if idx < len(TAB_NAMES) else self.global_exp_var.get()

    @staticmethod
    def export_dpi() -> int:
        return 300

    # ─────────────────────────────────────────────────────────────────────────
    # Groups: registry, order, visibility, colours, lines
    # ─────────────────────────────────────────────────────────────────────────
    def _populate_groups(self, df: pd.DataFrame):
        if not {"sex", "strain_genotype", "treatment"}.issubset(df.columns):
            return
        for _, row in df[["sex", "strain_genotype", "treatment"]].drop_duplicates().iterrows():
            key = (str(row["sex"]), str(row["strain_genotype"]), str(row["treatment"]))
            if key not in self.groups:
                idx = len(self.groups) % len(DEFAULT_PALETTE)
                self.groups[key] = GroupConfig(
                    *key, visible=True, color=DEFAULT_PALETTE[idx],
                    show_raw_mean=self.show_raw_mean.get(),
                    show_raw_sem=self.show_raw_sem.get(),
                    show_fit_line=self.show_overlay.get(),
                    show_fit_ci=self.show_overlay_ci.get())
        self._update_filter_lists()

    def _present_keys(self) -> List[Tuple]:
        keys = set()
        for e in self.experiments.values():
            for df in e.data.values():
                if {"sex", "strain_genotype", "treatment"}.issubset(df.columns):
                    keys.update(tuple(map(str, k)) for k in
                                df[["sex", "strain_genotype", "treatment"]].drop_duplicates().values)
        return [k for k in self.groups if k in keys]

    @staticmethod
    def _sex_i(s):
        return FIXED_SEX_ORDER.index(s) if s in FIXED_SEX_ORDER else len(FIXED_SEX_ORDER)

    @staticmethod
    def _trt_k(t):
        return (FIXED_TREATMENT_ORDER.index(t) if t in FIXED_TREATMENT_ORDER
                else len(FIXED_TREATMENT_ORDER), t.lower())

    @staticmethod
    def _geno_k(g):
        return (FIXED_GENOTYPE_ORDER.index(g) if g in FIXED_GENOTYPE_ORDER
                else len(FIXED_GENOTYPE_ORDER), g.lower())

    def _preset_sorted(self, keys, preset=None):
        p = preset or self.order_var.get()
        if p.startswith("Sex › Treatment"):
            f = lambda k: (self._sex_i(k[0]), self._trt_k(k[2]), self._geno_k(k[1]))
        elif p.startswith("Treatment"):
            f = lambda k: (self._trt_k(k[2]), self._sex_i(k[0]), self._geno_k(k[1]))
        elif p.startswith("Genotype"):
            f = lambda k: (self._geno_k(k[1]), self._sex_i(k[0]), self._trt_k(k[2]))
        else:      # v5 order: sex › genotype › treatment
            f = lambda k: (self._sex_i(k[0]), self._geno_k(k[1]), self._trt_k(k[2]))
        return sorted(keys, key=f)

    def _ordered_keys(self) -> List[Tuple]:
        keys = self._present_keys()
        if self.order_var.get() == "Custom" and self.custom_order:
            first = [k for k in self.custom_order if k in keys]
            rest = self._preset_sorted([k for k in keys if k not in first], ORDER_PRESETS[0])
            return first + rest
        return self._preset_sorted(keys)

    def _visible_groups(self, idx: int) -> List[GroupConfig]:
        sx, gn, tr = self.tab_sex[idx].get(), self.tab_geno[idx].get(), self.tab_trt[idx].get()
        out = []
        for k in self._ordered_keys():
            gc = self.groups[k]
            if not gc.visible:
                continue
            if (sx != "All" and gc.sex != sx) or (gn != "All" and gc.genotype != gn) \
                    or (tr != "All" and gc.treatment != tr):
                continue
            out.append(gc)
        return out

    def _update_filter_lists(self):
        keys = self._present_keys()
        sexes = sorted({k[0] for k in keys}, key=self._sex_i)
        genos = sorted({k[1] for k in keys}, key=self._geno_k)
        trts = sorted({k[2] for k in keys}, key=self._trt_k)
        for cbs, vals in ((self._sex_cbs, sexes), (self._geno_cbs, genos), (self._trt_cbs, trts)):
            for cb in cbs.values():
                cb.configure(values=["All"] + vals)

    def _on_order_preset(self):
        if self.order_var.get() == "Custom" and not self.custom_order:
            self.custom_order = self._preset_sorted(self._present_keys(), ORDER_PRESETS[0])
        self._refresh_arrange()
        self.refresh()

    def _gcolor(self, gc: GroupConfig) -> str:
        if gc.override:
            return gc.override
        mode = self.color_mode.get()
        keys = self._present_keys()
        if mode.startswith("Sex"):
            base = HERM_COLOR if gc.sex.lower().startswith("h") else \
                MALE_COLOR if gc.sex.lower().startswith("m") else "#888888"
            trts = sorted({k[2] for k in keys}, key=self._trt_k)
            ti = trts.index(gc.treatment) if gc.treatment in trts else 0
            return tint(base, _SEX_TREAT_TINT[min(ti, len(_SEX_TREAT_TINT) - 1)])
        if mode == "Treatment":
            trts = sorted({k[2] for k in keys}, key=self._trt_k)
            i = trts.index(gc.treatment) if gc.treatment in trts else 0
            return CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)]
        if mode == "Genotype":
            genos = sorted({k[1] for k in keys}, key=self._geno_k)
            i = genos.index(gc.genotype) if gc.genotype in genos else 0
            return CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)]
        return gc.color

    def _on_color_mode(self):
        self._refresh_colors_dialog()
        self.refresh()

    def _apply_lines_all(self):
        """The 'Lines (all groups)' checkboxes: set every group (v5 'Apply to
        all groups'); SEM needs Trace and Fit band needs Model fit."""
        rm, rs = self.show_raw_mean.get(), self.show_raw_sem.get()
        fl, fc = self.show_overlay.get(), self.show_overlay_ci.get()
        for gc in self.groups.values():
            gc.show_raw_mean = rm
            gc.show_raw_sem = rs and rm
            gc.show_fit_line = fl
            gc.show_fit_ci = fc and fl
        self.show_raw_sem.set(rs and rm)
        self.show_overlay_ci.set(fc and fl)
        self._refresh_lines()
        self.refresh()

    # Colours… dialog ---------------------------------------------------------
    def _open_colors(self):
        win = self._colors_win
        if win is not None and win.winfo_exists():
            win.lift(); win.focus_force(); self._refresh_colors_dialog()
            return
        win = tk.Toplevel(self.root)
        win.title("Colours")
        win.resizable(False, True)
        self._colors_win = win
        cv = tk.Canvas(win, highlightthickness=0, width=420, height=420)
        sb = ttk.Scrollbar(win, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._colors_body = ttk.Frame(cv, padding=10)
        cv.create_window((0, 0), window=self._colors_body, anchor="nw")

        def _fit(_e=None):
            cv.configure(scrollregion=cv.bbox("all"))
            cv.configure(width=self._colors_body.winfo_reqwidth(),
                         height=min(self._colors_body.winfo_reqheight(), 560))
        self._colors_body.bind("<Configure>", _fit)
        self._bind_wheel(cv)
        self._refresh_colors_dialog()

    def _refresh_colors_dialog(self):
        win = self._colors_win
        if win is None or not win.winfo_exists():
            return
        body = self._colors_body
        for w in body.winfo_children():
            w.destroy()
        idx = self._active_idx()
        groups = self._visible_groups(idx) if idx < len(TAB_NAMES) else \
            [self.groups[k] for k in self._ordered_keys()]
        where = TAB_NAMES[idx] if idx < len(TAB_NAMES) else "all groups"
        ttk.Label(body, text=f"Colours — {where}", font=("", 10, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(body, text=f"Default = Colour by ({self.color_mode.get()}). "
                             "A choice here applies on every tab.",
                  foreground="gray", font=("", 8)).grid(row=1, column=0, columnspan=3,
                                                        sticky="w", pady=(0, 6))
        if not groups:
            ttk.Label(body, text="Nothing plotted yet.", foreground="gray").grid(
                row=2, column=0, columnspan=3, sticky="w")
        names = ["Default"] + list(NAMED_COLORS) + ["Custom…"]
        for r, gc in enumerate(groups, start=2):
            cur = self._gcolor(gc)
            ttk.Label(body, text=gc.label).grid(row=r, column=0, sticky="w", padx=(0, 10), pady=2)
            tk.Label(body, bg=cur, width=3, relief="raised", bd=1).grid(row=r, column=1, padx=(0, 6))
            v = tk.StringVar(value="Default" if gc.override is None else _color_name(cur))
            cb = ttk.Combobox(body, textvariable=v, values=names, state="readonly", width=16)
            cb.grid(row=r, column=2, sticky="w", pady=2)
            cb.bind("<<ComboboxSelected>>", lambda _e, g=gc, vv=v: self._on_color_choice(g, vv))
        btns = ttk.Frame(body)
        btns.grid(row=len(groups) + 2, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="Reset these",
                   command=lambda: self._reset_colors(groups)).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Close", command=win.destroy).pack(side=tk.LEFT)

    def _on_color_choice(self, gc: GroupConfig, var: tk.StringVar):
        choice = var.get()
        if choice == "Default":
            gc.override = None
        elif choice.startswith("Custom"):
            c = _ask_color(self.root, initial_color=self._gcolor(gc), title=f"Colour — {gc.label}")
            if not c:
                self._refresh_colors_dialog()
                return
            gc.override = c
        elif choice in NAMED_COLORS:
            gc.override = NAMED_COLORS[choice]
        self._refresh_colors_dialog()
        self.refresh()

    def _reset_colors(self, groups):
        for gc in groups:
            gc.override = None
        self._refresh_colors_dialog()
        self.refresh()

    # Arrange / show dialog ---------------------------------------------------
    def _open_arrange(self):
        win = self._arrange_win
        if win is not None and win.winfo_exists():
            win.lift(); win.focus_force(); self._refresh_arrange()
            return
        win = tk.Toplevel(self.root)
        win.title("Group order and visibility")
        self._arrange_win = win
        ttk.Label(win, text="Order applies to every tab.  Double-click (or Show / hide)\n"
                            "to hide a group.  Reordering switches Order to Custom.",
                  foreground="gray", font=("", 8), justify="left").pack(padx=10, pady=(8, 4),
                                                                        anchor="w")
        self._arr_lb = tk.Listbox(win, height=16, width=40, exportselection=False, font=("", 10))
        self._arr_lb.pack(padx=10, fill=tk.BOTH, expand=True)
        self._arr_lb.bind("<Double-Button-1>", lambda _e: self._arrange_toggle())
        bf = ttk.Frame(win); bf.pack(padx=10, pady=8, fill=tk.X)
        for txt, fn in (("▲", lambda: self._arrange_move(-1)), ("▼", lambda: self._arrange_move(1)),
                        ("Show / hide", self._arrange_toggle),
                        ("All", lambda: self._arrange_all(True)),
                        ("None", lambda: self._arrange_all(False))):
            ttk.Button(bf, text=txt, command=fn, style="Toolbutton").pack(side=tk.LEFT, padx=1)
        ttk.Button(bf, text="Close", command=win.destroy).pack(side=tk.RIGHT)
        self._refresh_arrange()

    def _refresh_arrange(self, sel: Optional[int] = None):
        win = self._arrange_win
        if win is None or not win.winfo_exists():
            return
        self._arr_keys = self._ordered_keys()
        self._arr_lb.delete(0, tk.END)
        for k in self._arr_keys:
            gc = self.groups[k]
            self._arr_lb.insert(tk.END, f"{'✓' if gc.visible else '✗'}  {gc.label}")
            if not gc.visible:
                self._arr_lb.itemconfig(tk.END, foreground="gray")
        if sel is not None and 0 <= sel < len(self._arr_keys):
            self._arr_lb.selection_set(sel); self._arr_lb.see(sel)

    def _arrange_move(self, d: int):
        cur = self._arr_lb.curselection()
        if not cur:
            return
        i, keys = cur[0], list(self._arr_keys)
        j = i + d
        if not 0 <= j < len(keys):
            return
        keys[i], keys[j] = keys[j], keys[i]
        self.custom_order = keys
        self.order_var.set("Custom")
        self._refresh_arrange(j)
        self.refresh()

    def _arrange_toggle(self):
        cur = self._arr_lb.curselection()
        if not cur:
            return
        gc = self.groups[self._arr_keys[cur[0]]]
        gc.visible = not gc.visible
        self._refresh_arrange(cur[0])
        self.refresh()

    def _arrange_all(self, state: bool):
        for k in self._present_keys():
            self.groups[k].visible = state
        self._refresh_arrange()
        self.refresh()

    # Per-group lines dialog (v5 Configure sub-rows) ----------------------------
    def _open_lines(self):
        win = self._lines_win
        if win is not None and win.winfo_exists():
            win.lift(); win.focus_force(); self._refresh_lines()
            return
        win = tk.Toplevel(self.root)
        win.title("Trace lines per group")
        self._lines_win = win
        self._lines_body = ttk.Frame(win, padding=10)
        self._lines_body.pack(fill=tk.BOTH, expand=True)
        self._refresh_lines()

    def _refresh_lines(self):
        win = self._lines_win
        if win is None or not win.winfo_exists():
            return
        body = self._lines_body
        for w in body.winfo_children():
            w.destroy()
        heads = ("Group", "Trace", "SEM / CI", "Model fit", "Fit band")
        for c, h in enumerate(heads):
            ttk.Label(body, text=h, font=("", 9, "bold")).grid(row=0, column=c, sticky="w", padx=4)
        fields = ("show_raw_mean", "show_raw_sem", "show_fit_line", "show_fit_ci")
        for r, k in enumerate(self._ordered_keys(), start=1):
            gc = self.groups[k]
            ttk.Label(body, text=gc.label).grid(row=r, column=0, sticky="w", padx=4)
            for c, f in enumerate(fields, start=1):
                v = tk.BooleanVar(value=getattr(gc, f))
                dep_off = (f == "show_raw_sem" and not gc.show_raw_mean) or \
                          (f == "show_fit_ci" and not gc.show_fit_line)
                ttk.Checkbutton(body, variable=v, state="disabled" if dep_off else "normal",
                                command=lambda g=gc, ff=f, vv=v: self._on_line(g, ff, vv)).grid(
                    row=r, column=c, padx=4)
        ttk.Button(body, text="Close", command=win.destroy).grid(
            row=len(self.groups) + 2, column=0, columnspan=5, sticky="e", pady=(8, 0))

    def _on_line(self, gc, f, var):
        setattr(gc, f, bool(var.get()))
        if f == "show_raw_mean" and not gc.show_raw_mean:
            gc.show_raw_sem = False
        if f == "show_fit_line" and not gc.show_fit_line:
            gc.show_fit_ci = False
        self._refresh_lines()
        self.refresh()

    # ─────────────────────────────────────────────────────────────────────────
    # Shared plot helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _get_smooth_sigma(self) -> float:
        try:    return max(0.0, float(self.smooth_sigma.get()))
        except: return 0.0

    def _apply_ylim(self, ax, idx):
        if self.y_auto[idx].get():
            return
        lo = safe_float(self.y_min[idx].get(), np.nan)
        hi = safe_float(self.y_max[idx].get(), np.nan)
        if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
            ax.set_ylim(lo, hi)

    def _apply_ticks(self, ax, tab_idx: int):
        """Blank or 0 = matplotlib auto.  Positive number = use it."""
        import matplotlib.ticker as ticker
        import math

        # Y locator
        y_step = safe_float(self.ytick_step[tab_idx].get(), 0.0)
        if y_step > 0:
            ax.yaxis.set_major_locator(ticker.MultipleLocator(y_step))
        else:
            ax.yaxis.set_major_locator(ticker.AutoLocator())

        # Y decimal formatter
        # If the user typed a decimal count, use it exactly.
        # If blank AND a y_step is set, infer the required decimal places from
        # the step so ticks like 0.05 never round to duplicate labels like 0.1, 0.1.
        # If blank AND no step, use ScalarFormatter (matplotlib auto).
        dp_str = self.ydecimal_n[tab_idx].get().strip()
        if dp_str:
            try:
                nd = max(0, int(dp_str))
                ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(f"%.{nd}f"))
            except (ValueError, TypeError):
                ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
                ax.yaxis.get_major_formatter().set_useOffset(False)
        elif y_step > 0:
            # Auto-infer decimals from step: 0.05 → 2dp, 0.1 → 1dp, 0.25 → 2dp
            nd = max(0, math.ceil(-math.log10(y_step + 1e-12)))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(f"%.{nd}f"))
        else:
            ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
            ax.yaxis.get_major_formatter().set_useOffset(False)

        # X locator (trace tabs only — violin tabs manage integer x-ticks)
        if tab_idx in (0, 3):
            x_step = safe_float(self.xtick_step[tab_idx].get(), 0.0)
            if x_step > 0:
                ax.xaxis.set_major_locator(ticker.MultipleLocator(x_step))
            else:
                ax.xaxis.set_major_locator(ticker.AutoLocator())

    def _get_font_sizes(self, fig):
        """Return (title_sz, label_sz, tick_sz).
        Auto: proportional to figure height.  Manual: reads entry vars.
        _in_refresh is True here so the .set() calls don't recurse."""
        if self.font_auto.get():
            h  = fig.get_figheight()
            ts = max(10, round(h * 2.1))
            ls = max(9,  round(h * 1.8))
            ks = max(8,  round(h * 1.5))
            self.font_title_sz.set(str(ts))
            self.font_label_sz.set(str(ls))
            self.font_tick_sz.set(str(ks))
            return ts, ls, ks
        def _i(v, default):
            try:    return max(5, int(float(v.get())))
            except: return default
        return (_i(self.font_title_sz, 13),
                _i(self.font_label_sz, 12),
                _i(self.font_tick_sz,  10))

    def _get_tab_title(self, tab_idx, auto_title: str) -> str:
        override = self.tab_titles[tab_idx].get().strip()
        return override if override else auto_title

    def _apply_prism_spines(self, ax):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_linewidth(1.5)
        ax.tick_params(axis="both", which="major", direction="out", width=1.5, length=5)
        ax.tick_params(axis="both", which="minor", direction="out", width=1.0, length=3)

    def _apply_display(self, ax, fig, has_legend=False):
        self._apply_prism_spines(ax)
        ts, ls, ks = self._get_font_sizes(fig)
        ax.tick_params(axis="both", labelsize=ks)
        ax.xaxis.label.set_fontsize(ls)
        ax.yaxis.label.set_fontsize(ls)
        ax.title.set_fontsize(ts)
        if not self.show_xlabel.get():
            ax.set_xticklabels([])
            ax.set_xlabel("")
        if has_legend:
            legend_fs = max(7, ks - 1)
            if self.show_legend.get():
                # str() cast: matplotlib 3.7+ returns Text object from get_label()
                labeled = [a for a in ax.get_children()
                           if hasattr(a, "get_label") and
                           not str(a.get_label()).startswith("_")]
                if labeled:
                    ax.legend(fontsize=legend_fs)
            else:
                leg = ax.get_legend()
                if leg: leg.remove()

    def _empty(self, idx, msg, size=11):
        ax = self.axes[idx]
        ax._arr_kind = None
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=size, color="gray",
                transform=ax.transAxes)
        self._plot_export[idx] = None
        self.canvases[idx].draw_idle()

    def _no_exp(self, idx):
        return self._empty(idx, "Open a folder to begin" if not self.experiments
                           else "Pick an experiment (Exp)", 16)

    def _meta(self, idx, e: Experiment, extra) -> list:
        return ([("Tab", TAB_NAMES[idx]),
                 ("Exported", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")),
                 ("Experiment", e.name), ("Folder", str(e.path)),
                 ("Sex filter", self.tab_sex[idx].get()),
                 ("Genotype filter", self.tab_geno[idx].get()),
                 ("Treatment filter", self.tab_trt[idx].get()),
                 ("Group order", self.order_var.get())] + list(extra))

    @staticmethod
    def _gmask(df, gc):
        return ((df["sex"].astype(str) == gc.sex) &
                (df["strain_genotype"].astype(str) == gc.genotype) &
                (df["treatment"].astype(str) == gc.treatment))

    # ─────────────────────────────────────────────────────────────────────────
    # Figure size
    # ─────────────────────────────────────────────────────────────────────────
    def _active_idx(self) -> int:
        try:
            return self.nb.index(self.nb.select())
        except Exception:
            return 0

    def _on_tab_change(self):
        idx = self._active_idx()
        if idx >= len(TAB_NAMES):
            if self.arranger is not None:
                self.arranger.redraw()
        else:
            self.refresh()
        self._refresh_colors_dialog()
        self._set_status()

    def _resize_fig(self, fig, w, h):
        """Resize figure (inches) + widget (pixels) + recenter on workspace."""
        dpi = fig.dpi
        fig.set_size_inches(w, h)
        margins = self._fig_margins.get(fig, {})
        if margins:
            fig.subplots_adjust(**margins)
        px_w, px_h = int(w * dpi), int(h * dpi)
        canvas = self._fig_canvas.get(fig)
        workspace = self._fig_workspace.get(fig)
        win_id = self._fig_win_id.get(fig)
        if canvas is not None:
            canvas.get_tk_widget().config(width=px_w, height=px_h)
            if workspace is not None and win_id is not None:
                workspace.bind("<Configure>",
                    lambda e, wid=win_id, fw=px_w, fh=px_h, ws=workspace:
                        ws.coords(wid, max(0, (e.width - fw) // 2), max(0, (e.height - fh) // 2)))
                def _do_center(ws=workspace, wid=win_id, fw=px_w, fh=px_h):
                    ws_w, ws_h = ws.winfo_width(), ws.winfo_height()
                    if ws_w > 1 and ws_h > 1:
                        ws.coords(wid, max(0, (ws_w - fw) // 2), max(0, (ws_h - fh) // 2))
                    else:
                        ws.after(50, _do_center)
                _do_center()
            canvas.draw()

    def _square_h(self, fig, w) -> float:
        """Compute H so axes AREA is square given W and this figure's margins."""
        m    = self._fig_margins.get(fig, {})
        ax_w = m.get("right", 0.97) - m.get("left",   0.15)
        ax_h = m.get("top",   0.93) - m.get("bottom", 0.12)
        return w * ax_w / ax_h if ax_h > 0 else w

    def _resolve_h(self, fig, w, h_entered) -> float:
        """If W and H are within 0.01" compensate margins for a square axes area."""
        if abs(w - h_entered) < 0.01:
            return self._square_h(fig, w)
        return h_entered

    def _size_from_vars(self, idx):
        w = safe_float(self.fig_w[idx].get(), 10.0)
        h = safe_float(self.fig_h[idx].get(), 6.0)
        if w > 0 and h > 0 and (abs(self.figs[idx].get_figwidth() - w) > 0.005 or
                                abs(self.figs[idx].get_figheight() - h) > 0.005):
            self._resize_fig(self.figs[idx], w, h)

    def _apply_fig_size(self, idx):
        w = safe_float(self.fig_w[idx].get(), 10.0)
        h = self._resolve_h(self.figs[idx], w, safe_float(self.fig_h[idx].get(), 6.0))
        if w > 0 and h > 0:
            self.fig_h[idx].set(f"{h:.2f}")
            self._resize_fig(self.figs[idx], w, h)
            self.refresh()

    def _apply_fig_size_all(self, idx):
        w = safe_float(self.fig_w[idx].get(), 10.0)
        h_raw = safe_float(self.fig_h[idx].get(), 6.0)
        if w > 0:
            for i, fig in enumerate(self.figs):
                h = self._resolve_h(fig, w, h_raw)
                self.fig_w[i].set(f"{w:g}"); self.fig_h[i].set(f"{h:.2f}")
                self._resize_fig(fig, w, h)
            self.refresh()

    # ─────────────────────────────────────────────────────────────────────────
    # Violin helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _get_violin_width(self, n):
        if self.violin_auto_w.get():
            return 0.80
        return float(np.clip(safe_float(self.violin_w.get(), 0.5), 0.05, 1.5))

    def _get_violin_bw(self):
        if self.violin_auto_bw.get():
            return "scott"
        return float(np.clip(safe_float(self.violin_bw.get(), 0.3), 0.05, 2.0))

    def _auto_size_violin_fig(self, fig, n: int, vw: float):
        """Expand figure only if violins would be too crowded."""
        min_spacing  = float(np.clip(safe_float(self.min_spacing.get(),
                                                self._DEFAULT_MIN_SPACING), 0.1, 10.0))
        min_w_needed = (n * min_spacing) / 0.87
        if fig.get_figwidth() < min_w_needed:
            self._resize_fig(fig, min_w_needed, fig.get_figheight())

    def _draw_violin(self, ax, fig, data_list, labels, colors):
        n  = len(data_list)
        vw = self._get_violin_width(n)
        self._auto_size_violin_fig(fig, n, vw)

        parts = ax.violinplot(data_list, showmeans=False, showextrema=False,
                              widths=vw, bw_method=self._get_violin_bw())
        for i, col in enumerate(colors):
            parts["bodies"][i].set_facecolor(col)
            parts["bodies"][i].set_alpha(0.80)
            parts["bodies"][i].set_edgecolor("none")
            parts["bodies"][i].set_gid(f"{labels[i]} · violin")

        ax.set_xlim(0.5, n + 0.5)
        means  = [np.mean(d) for d in data_list]
        # Bootstrap 95% CI via percentiles.
        # Do NOT divide by sqrt(N) — replicates are not independent.
        lo_err = [means[i] - np.percentile(d, 2.5)  for i, d in enumerate(data_list)]
        hi_err = [np.percentile(d, 97.5) - means[i] for i, d in enumerate(data_list)]
        for i in range(n):           # one errorbar per group = one layer per group
            eb = ax.errorbar([i + 1], [means[i]], yerr=[[lo_err[i]], [hi_err[i]]], fmt="o",
                             color="black", markersize=6, markerfacecolor="black",
                             markeredgecolor="black", linewidth=1.8, capsize=5,
                             capthick=1.8, zorder=5, label="_nolegend_")
            _gid_errorbar(eb, f"{labels[i]} · mean ± 95% CI")
        ax.set_xticks(range(1, n + 1))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax._arr_kind = "violin"
        return means, lo_err, hi_err

    def _violin_export(self, groups, data_list, means, lo_err, hi_err, colors, values_tbl):
        summ = pd.DataFrame([{
            "Group": gc.label, "sex": gc.sex, "strain_genotype": gc.genotype,
            "treatment": gc.treatment, "x position": i + 1, "n": len(d), "mean": m,
            "CI 2.5%": m - lo, "CI 97.5%": m + hi, "median": float(np.median(d)), "colour": c}
            for i, (gc, d, m, lo, hi, c) in
            enumerate(zip(groups, data_list, means, lo_err, hi_err, colors))])
        return {"Values": pd.concat(values_tbl, ignore_index=True), "Summary": summ}

    @staticmethod
    def _values_tbl(gc, sub, value_col, values, id_cols):
        t = sub[[c for c in id_cols if c in sub.columns]].copy().reset_index(drop=True)
        t[value_col] = values
        t.insert(0, "treatment", gc.treatment); t.insert(0, "strain_genotype", gc.genotype)
        t.insert(0, "sex", gc.sex); t.insert(0, "Group", gc.label)
        return t

    # ─────────────────────────────────────────────────────────────────────────
    # Tab 0 — Encounter traces
    # ─────────────────────────────────────────────────────────────────────────
    def _trace_rows(self, gc, t, mu, lo, hi):
        return pd.DataFrame({"Group": gc.label, "sex": gc.sex, "strain_genotype": gc.genotype,
                             "treatment": gc.treatment, "time_rel (s)": t, "mean": mu,
                             "band low": lo, "band high": hi,
                             "band shown": bool(gc.show_raw_sem and gc.show_raw_mean)})

    def _plot_traces(self):
        idx, ax = 0, self.ax_tr
        ax.clear()
        e = self._tab_experiment(idx)
        if e is None:
            return self._no_exp(idx)
        on_df, kind = self._on_traces(e)
        if on_df is None:
            return self._empty(idx, "No windowed_speed_data(_original).csv in this experiment")
        cache = self._stats(e, "on")

        using_orig = kind == "original_traces"
        ci_label   = "mean ± SEM" if using_orig else "mean ± 95% CI (bootstrap)"
        ov_ci_mode = self.overlay_ci_mode.get()   # global: "ci" or "sem"

        plotted_gcs, rows = [], []
        for gc in self._visible_groups(idx):
            entry = cache.get(gc.key)
            if entry is None:
                continue
            col = self._gcolor(gc)
            t, mu, lo, hi = entry
            if gc.show_raw_sem and gc.show_raw_mean:
                rb = ax.fill_between(t, lo, hi, color=col, alpha=SEM_ALPHA,
                                     linewidth=0.6, edgecolor=col, antialiased=True)
                rb.set_gid(f"{gc.label} · {'SEM' if using_orig else '95% CI'} ribbon")
            if gc.show_raw_mean:
                ln, = ax.plot(t, mu, color=col, linewidth=2.0, label=gc.label)
                ln.set_gid(f"{gc.label} · mean")
                rows.append(self._trace_rows(gc, t, mu, lo, hi))
            plotted_gcs.append(gc)
        if not plotted_gcs:
            return self._empty(idx, "No trace data for selected groups")

        overlay = self._overlay(e)
        fit_rows = []
        if overlay:
            for gc in plotted_gcs:
                if not gc.show_fit_line:
                    continue
                ov_entry = overlay.get(gc.key)
                if ov_entry is None:
                    continue
                col = self._gcolor(gc)
                mean_c, lo_ci, hi_ci, lo_sem, hi_sem = ov_entry
                lo_band = lo_ci if ov_ci_mode == "ci" else lo_sem
                hi_band = hi_ci if ov_ci_mode == "ci" else hi_sem
                if gc.show_fit_ci:
                    fb = ax.fill_between(self._overlay_t, lo_band, hi_band,
                                         color=col, alpha=SEM_ALPHA * 0.55,
                                         linewidth=0, antialiased=True)
                    fb.set_gid(f"{gc.label} · fit {'95% CI' if ov_ci_mode == 'ci' else 'SEM'} band")
                fl, = ax.plot(self._overlay_t, mean_c, color=col, linestyle="--",
                              linewidth=2.0, alpha=0.85, label=f"{gc.label}  (fit)")
                fl.set_gid(f"{gc.label} · fit")
                fit_rows.append(pd.DataFrame({
                    "Group": gc.label, "t (s)": self._overlay_t, "fit mean": mean_c,
                    "fit band low": lo_band, "fit band high": hi_band,
                    "band shown": bool(gc.show_fit_ci)}))

        vl = ax.axvline(0, color="#444444", linestyle=":", linewidth=1.2, alpha=0.6)
        vl.set_gid("food encounter (t = 0)")
        ax.set_xlim(TRACE_X_MIN, TRACE_X_MAX)
        ax.set_title(self._get_tab_title(idx, f"Encounter-centred speed  ({ci_label})"))
        ax.set_xlabel("Time relative to food encounter (s)")
        ax.set_ylabel("Speed (mm/s)")
        self._apply_ylim(ax, idx)
        self._apply_ticks(ax, idx)
        self._apply_display(ax, self.fig_tr, has_legend=True)
        ax._arr_kind = "trace"
        self.canvas_tr.draw_idle()

        sheets = {}
        if rows:
            sheets["Traces"] = pd.concat(rows, ignore_index=True)
        if fit_rows:
            sheets["Fit curves"] = pd.concat(fit_rows, ignore_index=True)
        fp = e.files.get("fit_params")
        self._plot_export[idx] = {"sheets": sheets, "meta": self._meta(idx, e, [
            ("Trace file", str(e.files.get(kind))),
            ("Line / band", "mean ± SEM across animals" if using_orig
             else "mean, 2.5 / 97.5 percentiles across bootstrap replicate means"),
            ("Smoothing σ", f"{self._get_smooth_sigma():g}"),
            ("Fit curves", (f"mean of converged bootstrap logistic fits ({fp}); band = "
                            + ("2.5 / 97.5 percentiles of curves" if ov_ci_mode == "ci"
                               else "± SEM (std / √N) of curves")) if fit_rows else "off")])}

    # ─────────────────────────────────────────────────────────────────────────
    # Tab 1 — Fit parameters violin
    # ─────────────────────────────────────────────────────────────────────────
    def _plot_fit_violin(self):
        idx, ax = 1, self.ax_fit
        ax.clear()
        e = self._tab_experiment(idx)
        if e is None:
            return self._no_exp(idx)
        df = e.data.get("fit_params")
        if df is None:
            return self._empty(idx, "No richards_fit_parameters.csv (bootstrap) in this experiment")
        param = self.param_var.get()
        if param not in df.columns:
            return self._empty(idx, f"Column '{param}' not found in fit parameters CSV")

        # Scores are ratios where lower = more slowing; invert so the plotted
        # quantity is "slowing increase" (0 = no slowing, 1 = fully stopped).
        INVERT_SCORES = {"food_detection_score", "food_encounter_score"}
        invert = param in INVERT_SCORES

        groups, data_list, labels, colors, tbl = [], [], [], [], []
        for gc in self._visible_groups(idx):
            sub = df[self._gmask(df, gc)].dropna(subset=[param])
            vals = sub[param].values
            if len(vals) == 0:
                continue
            if invert:
                vals = 1.0 - vals
            groups.append(gc); data_list.append(vals)
            labels.append(gc.label); colors.append(self._gcolor(gc))
            tbl.append(self._values_tbl(gc, sub, ("1 - " + param) if invert else param, vals,
                                        ("bootstrap_replicate", "converged")))
        if not data_list:
            return self._empty(idx, "No fit data for selected groups")

        means, lo_err, hi_err = self._draw_violin(ax, self.fig_fit, data_list, labels, colors)

        score_labels = {
            "food_detection_score": "1 − detection score  (slowing at detection)",
            "food_encounter_score": "1 − encounter score  (slowing at encounter)",
        }
        ax.set_title(self._get_tab_title(idx, f"Fit parameter — {param}"))
        ax.set_ylabel(score_labels.get(param, param))
        self._apply_ylim(ax, idx)
        self._apply_ticks(ax, idx)
        self._apply_display(ax, self.fig_fit, has_legend=False)
        self.canvas_fit.draw_idle()

        self._plot_export[idx] = {
            "sheets": self._violin_export(groups, data_list, means, lo_err, hi_err, colors, tbl),
            "meta": self._meta(idx, e, [
                ("File", str(e.files.get("fit_params"))),
                ("Parameter", param + ("  (plotted as 1 − score)" if invert else "")),
                ("Point / error bar", "mean ± 95% CI (2.5 / 97.5 percentiles of bootstrap replicates)"),
                ("Violin width", "auto (0.80)" if self.violin_auto_w.get() else self.violin_w.get()),
                ("KDE bandwidth", "Scott" if self.violin_auto_bw.get() else self.violin_bw.get())])}

    # ─────────────────────────────────────────────────────────────────────────
    # Tab 2 — OFF baseline violin
    # ─────────────────────────────────────────────────────────────────────────
    def _plot_off_baseline(self):
        idx, ax = 2, self.ax_ob
        ax.clear()
        e = self._tab_experiment(idx)
        if e is None:
            return self._no_exp(idx)
        source = self.off_source.get()
        kind = "off_baseline_boot" if source == "bootstrap" else "off_baseline_ind"
        df = e.data.get(kind)
        if df is None:
            fname = ("off_food_bootstrap_baselines.csv" if source == "bootstrap"
                     else "off_food_individual_baselines.csv")
            return self._empty(idx, f"No {fname} in this experiment")
        if not {"baseline_speed", "sex", "treatment", "strain_genotype"}.issubset(df.columns):
            return self._empty(idx, "OFF baseline CSV missing required columns")

        work = df.copy()
        work["baseline_speed"] = pd.to_numeric(work["baseline_speed"], errors="coerce")
        work = work.dropna(subset=["baseline_speed"])

        groups, data_list, labels, colors, tbl = [], [], [], [], []
        for gc in self._visible_groups(idx):
            sub = work[self._gmask(work, gc)]
            vals = sub["baseline_speed"].values
            if len(vals) == 0:
                continue
            groups.append(gc); data_list.append(vals)
            labels.append(gc.label); colors.append(self._gcolor(gc))
            tbl.append(self._values_tbl(gc, sub, "baseline_speed", vals,
                                        ("bootstrap_replicate", "sample_size", "assay_num",
                                         "track_num")))
        if not data_list:
            return self._empty(idx, "No OFF baseline data for selected groups")

        means, lo_err, hi_err = self._draw_violin(ax, self.fig_ob, data_list, labels, colors)
        ax.set_title(self._get_tab_title(idx, f"OFF-food baseline speed  ({source})"))
        ax.set_ylabel("baseline_speed  (mm/s)")
        self._apply_ylim(ax, idx)
        self._apply_ticks(ax, idx)
        self._apply_display(ax, self.fig_ob, has_legend=False)
        self.canvas_ob.draw_idle()

        self._plot_export[idx] = {
            "sheets": self._violin_export(groups, data_list, means, lo_err, hi_err, colors, tbl),
            "meta": self._meta(idx, e, [
                ("File", str(e.files.get(kind))), ("Source", source),
                ("Point / error bar", "mean ± 95% CI (2.5 / 97.5 percentiles of values)"),
                ("Violin width", "auto (0.80)" if self.violin_auto_w.get() else self.violin_w.get()),
                ("KDE bandwidth", "Scott" if self.violin_auto_bw.get() else self.violin_bw.get())])}

    # ─────────────────────────────────────────────────────────────────────────
    # Tab 3 — OFF food windowed traces
    # ─────────────────────────────────────────────────────────────────────────
    def _plot_off_traces(self):
        idx, ax = 3, self.ax_ot
        ax.clear()
        e = self._tab_experiment(idx)
        if e is None:
            return self._no_exp(idx)
        if "off_traces" not in e.data:
            return self._empty(idx, "No off_food_windowed_speed_data.csv in this experiment\n"
                                    "(written by the bootstrap script in bootstrap mode)")
        cache = self._stats(e, "off")

        rows, plotted = [], 0
        for gc in self._visible_groups(idx):
            entry = cache.get(gc.key)
            if entry is None:
                continue
            col = self._gcolor(gc)
            t, mu, lo, hi = entry
            if gc.show_raw_sem and gc.show_raw_mean:
                rb = ax.fill_between(t, lo, hi, color=col, alpha=SEM_ALPHA,
                                     linewidth=0.6, edgecolor=col, antialiased=True)
                rb.set_gid(f"{gc.label} · 95% CI ribbon")
            if gc.show_raw_mean:
                ln, = ax.plot(t, mu, color=col, linewidth=2.0, label=gc.label)
                ln.set_gid(f"{gc.label} · mean")
                rows.append(self._trace_rows(gc, t, mu, lo, hi))
            plotted += 1
        if not plotted:
            return self._empty(idx, "No OFF trace data for selected groups")

        vl = ax.axvline(0, color="#444444", linestyle=":", linewidth=1.2, alpha=0.6)
        vl.set_gid("encounter (t = 0)")
        ax.set_title(self._get_tab_title(idx, "OFF-food traces  (mean ± 95% CI)"))
        ax.set_xlabel("Time relative to encounter (s)")
        ax.set_ylabel("Speed (mm/s)")
        self._apply_ylim(ax, idx)
        self._apply_ticks(ax, idx)
        self._apply_display(ax, self.fig_ot, has_legend=True)
        ax._arr_kind = "trace"
        self.canvas_ot.draw_idle()

        self._plot_export[idx] = {
            "sheets": {"Traces": pd.concat(rows, ignore_index=True)} if rows else {},
            "meta": self._meta(idx, e, [
                ("File", str(e.files.get("off_traces"))),
                ("Line / band", "mean, 2.5 / 97.5 percentiles across bootstrap replicate means"
                 if "bootstrap_replicate" in e.data["off_traces"].columns
                 else "mean ± SEM"),
                ("Smoothing σ", f"{self._get_smooth_sigma():g}")])}

    # ─────────────────────────────────────────────────────────────────────────
    # Refresh dispatcher
    # ─────────────────────────────────────────────────────────────────────────
    _PLOTTERS = ("_plot_traces", "_plot_fit_violin", "_plot_off_baseline", "_plot_off_traces")

    def _plot_tab(self, idx: int):
        getattr(self, self._PLOTTERS[idx])()
        w, h = self.figs[idx].get_size_inches()      # violins may have widened it
        self.fig_w[idx].set(f"{w:.2f}".rstrip("0").rstrip("."))
        self.fig_h[idx].set(f"{h:.2f}".rstrip("0").rstrip("."))

    def refresh(self):
        if self._loading or self._in_refresh or not hasattr(self, "figs"):
            return
        self._in_refresh = True
        try:
            idx = self._active_idx()
            if idx < len(TAB_NAMES):
                self._plot_tab(idx)
                self._set_status()
        finally:
            self._in_refresh = False
        self._refresh_colors_dialog()

    # ─────────────────────────────────────────────────────────────────────────
    # Export: figure, data
    # ─────────────────────────────────────────────────────────────────────────
    def _export_figure(self):
        idx = self._active_idx()
        if idx >= len(TAB_NAMES):
            return
        fig = self.figs[idx]
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_",
                      f"{TAB_NAMES[idx]}_{self.tab_exp[idx].get()}").strip("_")
        fp = filedialog.asksaveasfilename(
            defaultextension=".svg", initialfile=stem,
            filetypes=[("SVG (vector, named layers)", "*.svg"), ("PDF", "*.pdf"),
                       ("PNG", "*.png"), ("All files", "*.*")])
        if not fp:
            return
        # tight_layout before save so labels always fit regardless of figure size
        saved_margins = self._fig_margins.get(fig, {})
        fig.tight_layout(pad=0.6)
        try:
            if os.path.splitext(fp)[1].lower() == ".svg":
                if save_editable_svg is not None:
                    svg = save_editable_svg(fig, None, transparent=True)
                else:
                    import io as _io
                    buf = _io.BytesIO()
                    fig.savefig(buf, format="svg", transparent=True)
                    svg = buf.getvalue()
                with open(fp, "wb") as fh:
                    fh.write(_postprocess_svg(svg))
            else:
                # v5 saved PNG at 150 dpi; the arranger and opto use 300
                fig.savefig(fp, dpi=self.export_dpi(), transparent=True)
        except Exception as ex:
            messagebox.showerror("Export failed", str(ex))
            return
        finally:
            if saved_margins:      # restore fixed margins so the interactive view is unchanged
                fig.subplots_adjust(**saved_margins)
            self.canvases[idx].draw_idle()
        messagebox.showinfo("Exported", f"Saved:\n{fp}")

    def _export_plot_data(self):
        idx = self._active_idx()
        rec = self._plot_export.get(idx) if idx < len(TAB_NAMES) else None
        if not rec or all(df is None or df.empty for df in rec["sheets"].values()):
            messagebox.showwarning("Nothing to export",
                                   "This tab has no plotted data yet.\nDraw the graph first.")
            return
        exp = dict(rec["meta"]).get("Experiment", "")
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{TAB_NAMES[idx]}_{exp}").strip("_")
        stem = f"{stem}_{pd.Timestamp.now():%Y-%m-%d}"
        types = ([("Excel workbook", "*.xlsx")] if XLSX_OK else []) + \
                [("CSV (one file per sheet)", "*.csv")]
        fp = filedialog.asksaveasfilename(defaultextension=".xlsx" if XLSX_OK else ".csv",
                                          filetypes=types, initialfile=stem,
                                          title="Export plotted data")
        if not fp:
            return
        try:
            written, sheets = write_plot_export(rec, fp)
        except Exception as ex:
            messagebox.showerror("Export failed", str(ex))
            return
        n_main = len(next(iter(sheets.values())))
        messagebox.showinfo("Exported", f"Saved {n_main:,} data rows ({len(sheets)} sheet(s)):\n"
                            + "\n".join(written[:6]) + ("\n…" if len(written) > 6 else ""))

    # ─────────────────────────────────────────────────────────────────────────
    # Figure Arranger: recipes, templates, figure data
    # ─────────────────────────────────────────────────────────────────────────
    _TPL_SKIP = {"global_exp_var"}
    _G_FIELDS = ("visible", "color", "override",
                 "show_raw_mean", "show_raw_sem", "show_fit_line", "show_fit_ci")

    def _var_items(self):
        for name, val in vars(self).items():
            if name in self._TPL_SKIP:
                continue
            if isinstance(val, tk.Variable):
                yield name, None, val
            elif isinstance(val, list) and val and all(isinstance(v, tk.Variable) for v in val):
                for k, v in enumerate(val):
                    yield name, k, v

    @staticmethod
    def _k2s(k):
        return "|".join(k)

    def _snapshot_settings(self) -> dict:
        snap = {}
        for name, k, v in self._var_items():
            try:
                snap[name if k is None else f"{name}[{k}]"] = v.get()
            except tk.TclError:
                pass
        return {"vars": snap,
                "groups": {self._k2s(k): [getattr(gc, f) for f in self._G_FIELDS]
                           for k, gc in self.groups.items()},
                "custom_order": [self._k2s(k) for k in self.custom_order]}

    def _restore_settings(self, snap: dict):
        vals = snap.get("vars", {})
        for name, k, v in self._var_items():
            key = name if k is None else f"{name}[{k}]"
            if key in vals:
                try:
                    v.set(vals[key])
                except tk.TclError:
                    pass
        for ks, st in snap.get("groups", {}).items():
            key = tuple(ks.split("|"))
            if len(key) != 3:
                continue
            gc = self.groups.get(key)
            if gc is None:                 # not loaded yet: keep its look for later
                gc = self.groups[key] = GroupConfig(*key)
            for f, v in zip(self._G_FIELDS, st):
                setattr(gc, f, v)
        if "custom_order" in snap:
            self.custom_order = [tuple(s.split("|")) for s in snap["custom_order"]]

    def _tab_recipe(self, idx: int) -> dict:
        return {"tab": idx, "tab_name": TAB_NAMES[idx], "exp": self.tab_exp[idx].get(),
                **self._snapshot_settings()}

    def _panel_tab_name(self, idx: int, exp: str) -> str:
        return f"{TAB_NAMES[idx]} [{exp}]" if exp else TAB_NAMES[idx]

    def _send_to_arranger(self):
        idx = self._active_idx()
        if self.arranger is None or idx >= len(TAB_NAMES):
            return
        lbl = self._tab_send_lbls.get(idx)
        if not self._plot_export.get(idx):
            msg, col = "Nothing to send — draw the graph first.", "#b05000"
        else:
            try:
                n_plot, n_leg = self.arranger.add_from_figure(
                    self.figs[idx], self._panel_tab_name(idx, self.tab_exp[idx].get()),
                    recipe=self._tab_recipe(idx))
            except Exception as ex:
                messagebox.showerror("Send failed", str(ex))
                return
            extra = f" + {n_leg} legend" if n_leg else ""
            msg, col = f"✓ {n_plot} panel(s) sent{extra} — see Figure Arranger tab", "black"
        if lbl is not None:
            lbl.configure(text=msg, foreground=col)

    def _replay(self, r: dict, exp: str) -> Optional[int]:
        idx = r.get("tab")
        if idx is None or not (0 <= idx < len(TAB_NAMES)):
            return None
        self._restore_settings(r)
        self.tab_exp[idx].set(exp)
        self._size_from_vars(idx)
        self._plot_export[idx] = None
        self._plot_tab(idx)
        return idx

    def _restore_user(self, mine: dict):
        self._restore_settings(mine)
        for i in range(len(TAB_NAMES)):
            self._size_from_vars(i)
            self._plot_tab(i)

    def build_figure(self, recipes, exp: str, place, done=None):
        """Draw each recipe's tab for `exp` and hand the figure to
        place(recipe, fig, tab_name).  The user's own settings are restored."""
        mine = self._snapshot_settings()
        skipped = []
        self._loading = True
        try:
            for r in recipes:
                idx = self._replay(r, exp)
                if idx is None:
                    skipped.append(r.get("tab_name", "?")); continue
                if not self._plot_export.get(idx):
                    skipped.append(f"{TAB_NAMES[idx]} (no data in {exp})"); continue
                place(r, self.figs[idx], self._panel_tab_name(idx, exp))
        finally:
            self._restore_user(mine)
            self._loading = False
        if done:
            done(skipped)

    def export_figure_data(self, items, base: str, ext: str, done=None):
        """Arranger 'Export figure data': each panel's tab redrawn exactly as
        the panel was made, written to <base>_<letter>_<panel><ext>."""
        mine = self._snapshot_settings()
        log = []
        self._loading = True
        try:
            for letter, pname, r in items:
                exp = r.get("built_exp") or r.get("exp", "")
                idx = self._replay(r, exp)
                rec = self._plot_export.get(idx) if idx is not None else None
                if idx is None:
                    log.append((letter, pname, "", "skipped: unknown tab")); continue
                if not rec:
                    log.append((letter, pname, "", f"skipped: nothing plotted for {exp}")); continue
                rec = {"sheets": rec["sheets"],
                       "meta": [("Figure panel", f"{letter} — {pname}")] + list(rec["meta"])}
                tag = re.sub(r"[^A-Za-z0-9]+", "_", pname).strip("_")[:60]
                try:
                    written, _ = write_plot_export(rec, f"{base}_{letter}_{tag}{ext}")
                    log.append((letter, pname, "; ".join(os.path.basename(w) for w in written), "ok"))
                except Exception as ex:
                    log.append((letter, pname, "", f"failed: {ex}"))
        finally:
            self._restore_user(mine)
            self._loading = False
        try:
            pd.DataFrame(log, columns=["Panel", "Name", "Files", "Status"]).to_csv(
                f"{base}__index.csv", index=False)
        except OSError:
            pass
        if done:
            done(log)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    root = tk.Tk()
    RichardsViewerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
