"""The SPOT app: served live by `popidd-spot` (see popidd_spot.cli) and imported by `popidd-spot report`.

`panel serve` runs this file once per browser session, so its module-level state belongs to one session.
"""

from __future__ import annotations

import base64
import html
import io
import logging
import os
import re
import sys
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping

import holoviews as hv
import hvplot.pandas  # noqa: F401
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import BoxZoomTool, ColorBar, CustomJSTickFormatter, FixedTicker, Range1d
from holoviews import dim
from matplotlib import colormaps, colors as mcolors
from scipy.stats import t as student_t
from scipy.ndimage import gaussian_filter
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from popidd_spot import __version__
from popidd_spot.cli import INPUT_ENV, OUTPUT_DIR_ENV


# =============================================================================
# INITIALISATION
# =============================================================================

pn.extension("tabulator", "filedropper", design="bootstrap", theme="default")

# True when SPOT runs inside the browser (Pyodide; see web/), where there is no server and no local disk:
# datasets come from the sidebar upload and exports are handed to the browser as downloads.
IN_BROWSER = sys.platform == "emscripten"
if IN_BROWSER:
    # HoloViews draws with WebGL by default, and under Pyodide the WebGL glyphs never appear (axes and colour
    # bars do); the canvas backend draws everything.
    hv.renderer("bokeh").webgl = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)


def get_total_memory_gb() -> int:
    if hasattr(os, "sysconf"):
        try:
            return max(1, int((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) // 1024**3))
        except (ValueError, OSError, AttributeError):
            pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return max(1, int(stat.ullTotalPhys // 1024**3))
    except Exception:
        return 4


# =============================================================================
# CONSTANTS & CONFIGURATION
# =============================================================================

# ---------------------------------------------------------------------------
# File Paths
# ---------------------------------------------------------------------------
# Defaults, relative to the folder SPOT is started from: with no CSV given, SPOT loads the first CSV in
# input/ and saves exports to report/.
DATA_DIR = Path("input")
REPORT_DIR = Path("report")
# The `popidd-spot` command (popidd_spot.cli) passes its options through the environment variables INPUT_ENV,
# a CSV file (whose exports then go to a report/ folder next to it), and OUTPUT_DIR_ENV, a folder for exports.
REPORT_PREFIX = "SPOTqc-report_"
DATA_PREFIX = "SPOTqc-data_"
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "spot-mark.svg"


# ---------------------------------------------------------------------------
# Branding
# ---------------------------------------------------------------------------
SITE_URL = "https://github.com/IntegratedPathologyUnit-ICR/popidd-spot"
APP_NAME = "SPOT"
APP_SUBTITLE = "Spatial Profiling Overview Tool"
BRAND_YELLOW = "#F4C430"  # header background (saffron)
BRAND_NAVY = "#0F2F42"  # header text and logo tile (8.5:1 contrast on the yellow)

# Tab names (also used for the matching sidebar sections and in-app hints)
TAB_SUMMARY = "Summary"
TAB_QC_METRICS = "QC Metrics"
TAB_PSEUDO_IF = "Pseudo-IF"
TAB_IF_PHENOTYPES = "IF Phenotypes"


# ---------------------------------------------------------------------------
# UI / Layout
# ---------------------------------------------------------------------------
ACCENT_COLOR = "teal"

PLOT_MIN_HEIGHT = 360
PLOT_TALL_MIN_HEIGHT = 460
PLOT_PANEL_MIN_WIDTH = 420
TABLE_PAGE_SIZE = 25
FLEX_GAP_DEFAULT = "12px"
FLEX_GAP_WIDE = "16px"

PLOT_TOOLS = ["hover", "box_select", "lasso_select", "reset"]

CARD_STYLES = {
    "box-shadow": "rgba(50,50,93,.25) 0 6px 12px -2px, rgba(0,0,0,.30) 0 3px 7px -3px",
    "border-radius": "4px",
    "padding": "10px",
}


# ---------------------------------------------------------------------------
# Spatial Plotting
# ---------------------------------------------------------------------------
SPATIAL_X_COL = "CenterX_global_px"
SPATIAL_Y_COL = "CenterY_global_px"
DEFAULT_SPATIAL_COLOR_BY = "Mean.DAPI"
SPATIAL_PLOT_GRIDSIZE = 768
SPATIAL_FRAME_SIZE = 480  # longest side (px) of each side-by-side spatial plot frame
SPATIAL_SINGLE_FRAME_SIZE = 640  # longest side (px) of a standalone spatial plot frame
MAX_LIVE_SPATIAL_POINTS = get_total_memory_gb() * 100_000
MAX_SPATIAL_CATEGORIES = 20

SPATIAL_CATEGORY_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#3182bd", "#31a354", "#756bb1", "#636363", "#e6550d",
]


# ---------------------------------------------------------------------------
# Pseudo-IF tab (composite of the morphology-marker channels)
# ---------------------------------------------------------------------------
# The composite is rebuilt from per-cell mean channel intensities (Mean.* columns)
# at cell centroids; it is not the raw image. Each cell is drawn as a Gaussian blob
# with sigma = its typical radius, and channels are blended additively on black.
IMAGE_QC_RESOLUTIONS = (512, 1024, 2048)  # pixels along the longer side
IMAGE_QC_DEFAULT_RESOLUTION = 1024
IMAGE_QC_PERCENTILES = (1.0, 99.5)  # per-channel display range (of cell intensities)
IMAGE_QC_MIN_SIGMA = 0.6  # blob sigma floor, in output pixels
IMAGE_QC_FRAME_SIZE = 800  # on-screen size (px) of the longer side of the image frame

# Default (colour, gain, visible) per channel, matched case-insensitively on the name after "Mean.".
# Follows Bruker's CosMx CellComposite convention: PanCK green, CD45/GFAP red, CD68/CK8_18 yellow,
# DAPI blue. Like CellComposite, the membrane stain (B2M/CD298) is hidden by default: it stains every
# cell and, with one value per cell and no sub-cellular detail, mostly duplicates DAPI. It is preset to
# magenta for when it is switched on. Alternative names cover other CosMx kits and export naming.
_MEMBRANE = ("#ff00ff", 1.0, False)
IMAGE_CHANNEL_DEFAULTS = {
    "dapi": ("#0000ff", 1.0, True),
    "dna": ("#0000ff", 1.0, True),
    "panck": ("#00ff00", 1.0, True),
    "cd45": ("#ff0000", 1.0, True),
    "gfap": ("#ff0000", 1.0, True),
    "cd68": ("#ffff00", 1.0, True),
    "ck8_18": ("#ffff00", 1.0, True),
    "cd68_ck8_18": ("#ffff00", 1.0, True),
    "membrane": _MEMBRANE,
    "cd298": _MEMBRANE,
    "b2m": _MEMBRANE,
    "cd298_b2m": _MEMBRANE,
}
# Unrecognised channels (shown by default): colours not used by the convention above.
IMAGE_CHANNEL_FALLBACK_COLORS = ("#00ffff", "#ff8000", "#ffffff", "#8000ff", "#ff0080")


# ---------------------------------------------------------------------------
# QC Thresholds
# ---------------------------------------------------------------------------
# All QC checks rely only on columns present in every AtoMx metadata flat file
# (nCount_RNA, nFeature_RNA, nCount_negprobes, nCount_falsecode,
# unassignedTranscripts, Area.um2, fov, slide_ID). Any check whose columns are
# missing is skipped and reported as such.


@dataclass(frozen=True)
class QCThresholds:
    """QC thresholds for one panel class.

    Cell-level checks mirror the AtoMx RNA QC module; a cell failing any of them is flagged.
    FOV-level "fail" checks flag the FOV; FOV-level "warn" checks are reported but do not flag.
    """

    preset: str
    # Cell-level (fail). A threshold of 0 disables that check.
    cell_min_counts: float = 20  # flag if nCount_RNA < value
    cell_max_prop_negative: float = 0.1  # flag if nCount_negprobes / (nCount_RNA + nCount_negprobes) > value
    cell_min_complexity: float = 1.0  # flag if nCount_RNA / nFeature_RNA <= value
    cell_area_grubbs_alpha: float = 0.01  # flag high log10(Area.um2) outliers per slide: one-sided Grubbs' test at this alpha
    # FOV-level (fail)
    fov_counts_metric: str = "mean"  # per-FOV summary of nCount_RNA per cell: "mean" or "median"
    fov_min_counts: float = 100  # flag FOV if its per-cell mean/median nCount_RNA < value
    fov_color_center: float = 100  # FOV map colour midpoint (display range: center/2 .. center*3)
    # FOV-level (warn)
    fov_relative_z: float = 2.5  # warn if log10 FOV mean counts/cell < slide mean - z * SD
    fov_max_unassigned: float = 0.5  # warn if fraction of FOV transcripts outside cells > value
    fov_falsecode_fold: float = 3.0  # warn if FOV false-code rate > value x slide median FOV rate


FOV_COUNTS_METRICS = ("mean", "median")

# 1K: AtoMx RNA QC defaults; reproduces AtoMx flags exactly on AtoMx-processed exports.
# WTX: FOV rule calibrated in-house on 8 WTX samples. Complexity is disabled because on
#      a ~19k-gene panel low-count cells routinely have one transcript per gene.
# 6K: Bruker's recommended 50-count cell floor; other values follow AtoMx defaults.
QC_PRESETS: dict[str, QCThresholds] = {
    "1K": QCThresholds(preset="1K"),
    "6K": QCThresholds(preset="6K", cell_min_counts=50),
    "WTX": QCThresholds(
        preset="WTX",
        cell_min_complexity=0,
        fov_counts_metric="median",
        fov_min_counts=42,
        fov_color_center=56,
    ),
    "Unknown": QCThresholds(preset="Unknown"),
}

QC_PRESET_NOTES = {
    "1K": "AtoMx RNA QC defaults (verified to reproduce AtoMx flags).",
    "6K": "Bruker's 50-count cell floor; other checks use AtoMx defaults. Tested on 6K exports.",
    "WTX": "FOV rule calibrated in-house on 8 WTX samples; complexity check disabled for the ~19k-gene panel.",
    "Unknown": "Panel not recognised; using 1K defaults.",
}

# Ordered (preset, substrings) matched case-insensitively against the Panel column.
PANEL_PATTERNS = (
    ("WTX", ("whole transcriptome",)),
    ("6K", ("6k", "discovery")),
    ("1K", ("universal cell characterization", "1k", "1000", "immuno-oncology", "neuroscience", "inflammation")),
)

QC_THRESHOLD_LABELS = {
    "cell_min_counts": "Cell: min transcripts (nCount_RNA)",
    "cell_max_prop_negative": "Cell: max neg-probe proportion",
    "cell_min_complexity": "Cell: min complexity (nCount/nFeature), flag if ≤ (0 = off)",
    "cell_area_grubbs_alpha": "Cell: area outlier, Grubbs' test α (log area, per slide)",
    "fov_min_counts": "FOV: min transcripts per cell (mean/median as selected)",
    "fov_color_center": "FOV map: colour midpoint",
    "fov_relative_z": "FOV (warn): SDs below slide average (log10 mean counts)",
    "fov_max_unassigned": "FOV (warn): max unassigned transcript fraction",
    "fov_falsecode_fold": "FOV (warn): max false-code rate (× slide median)",
}

# Per-cell flag columns: (column, short label)
CELL_QC_CHECKS = (
    ("qc_cell_low_counts", "Low transcript count"),
    ("qc_cell_high_negprobe", "High neg-probe proportion"),
    ("qc_cell_low_complexity", "Low complexity"),
    ("qc_cell_area_outlier", "Area outlier"),
)
# Per-FOV flag columns broadcast to cells: (column, short label, severity)
FOV_QC_CHECKS = (
    ("qc_fov_low_counts", "Low transcripts/cell", "fail"),
    ("qc_fov_low_relative", "Low counts vs rest of slide", "warn"),
    ("qc_fov_high_unassigned", "High unassigned transcripts", "warn"),
    ("qc_fov_high_falsecode", "High false-code rate", "warn"),
)

# Run metadata shown in the report header: (label, alias key)
RUN_INFO_FIELDS = (
    ("Run / tissue", "run_name"),
    ("Slide ID", "slide"),
    ("Panel", "panel"),
    ("Assay", "assay_type"),
    ("Assay version", "version"),
    ("Segmentation", "segmentation"),
)


# ---------------------------------------------------------------------------
# Clustering Defaults (MiniBatchKMeans)
# ---------------------------------------------------------------------------
# k = 4 matches what the five standard CosMx morphology markers can separate: PanCK-high (epithelial),
# CD45-high (lymphoid), CD68-high (myeloid) and marker-low (mostly stromal) cells.
KMEANS_N_CLUSTERS_DEFAULT = 4
KMEANS_N_CLUSTERS_MIN = 2
KMEANS_N_CLUSTERS_MAX = 50
KMEANS_N_CLUSTERS_STEP = 1

N_CPU_CORES = os.cpu_count() or 1
KMEANS_BATCH_SIZE_MIN = 1_024
KMEANS_BATCH_SIZE_MAX = 65_536
KMEANS_BATCH_SIZE_STEP = 1_024
KMEANS_BATCH_SIZE_DEFAULT = max(8_192, 256 * N_CPU_CORES)
KMEANS_BATCH_SIZE_DEFAULT = min(KMEANS_BATCH_SIZE_DEFAULT, 65_536)

KMEANS_MAX_ITER_DEFAULT = 100
# Independent MiniBatchKMeans runs (seeds 42, 43, ...); the run with the lowest inertia on all cells is kept.
# A single run can settle in a poorer local optimum that depends on the seed.
KMEANS_N_INIT_DEFAULT = 5
KMEANS_MAX_ITER_MIN = 20
KMEANS_MAX_ITER_MAX = 300
KMEANS_MAX_ITER_STEP = 10


# ---------------------------------------------------------------------------
# Column Name Aliases
# ---------------------------------------------------------------------------
ALIASES = {
    "fov": ("fov", "FOV", "field_of_view", "fieldofview"),
    "cell_id": ("cell_id", "cellid"),
    "ncount_rna": ("nCount_RNA", "ncountrna", "count_rna"),
    "nfeature_rna": ("nFeature_RNA", "nfeaturerna", "feature_rna"),
    "ncount_negprobes": ("nCount_negprobes", "ncountnegprobes", "count_negprobes"),
    "ncount_falsecode": ("nCount_falsecode", "ncountfalsecode", "count_falsecode"),
    "unassigned": ("unassignedTranscripts", "unassigned_transcripts"),
    "area": ("Area.um2", "area_um2", "areaum2", "area"),
    "slide": ("slide_ID", "slideid", "slide"),
    "run_name": ("Run_Tissue_name", "runtissuename", "run_name"),
    "panel": ("Panel",),
    "assay_type": ("assay_type", "assaytype"),
    "version": ("version",),
    "segmentation": ("cellSegmentationSetName", "cellsegmentationsetname"),
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def empty_df() -> pd.DataFrame:
    """Return an empty pandas DataFrame."""
    return pd.DataFrame()


def ensure_df(df: pd.DataFrame | None) -> pd.DataFrame:
    """Return df if valid, otherwise an empty DataFrame."""
    return df if df is not None and not df.empty else empty_df()


def safe_numeric(series: pd.Series) -> pd.Series:
    """Convert a series to numeric, coercing errors to NaN."""
    return pd.to_numeric(series, errors="coerce")


def normalize_colname(name: str) -> str:
    """Normalize a column name to a consistent lowercase alphanumeric format."""
    return "".join(ch for ch in str(name).strip().lower() if ch.isalnum())


@lru_cache(maxsize=64)
def _column_lookup(df_id: int, columns: tuple[str, ...]) -> dict[str, str]:
    return {normalize_colname(c): c for c in columns}


def find_column(df: pd.DataFrame | None, *aliases: str) -> str | None:
    if df is None or df.empty:
        return None
    lookup = _column_lookup(id(df), tuple(map(str, df.columns)))
    for alias in aliases:
        hit = lookup.get(normalize_colname(alias))
        if hit is not None:
            return hit
    return None


def col(df: pd.DataFrame | None, key: str) -> str | None:
    return find_column(df, *ALIASES[key])


def has_cols(df: pd.DataFrame | None, *cols: str) -> bool:
    return df is not None and not df.empty and all(c in df.columns for c in cols)


def panel_message(text: str, alert_type: str | None = None) -> pn.viewable.Viewable:
    """Create a status message pane (alert or markdown)."""
    if alert_type:
        return pn.pane.Alert(text, alert_type=alert_type, sizing_mode="stretch_width")
    return pn.pane.Markdown(text, sizing_mode="stretch_width")


def plot_kwargs(**extra) -> dict:
    """Return default plot keyword arguments with optional overrides."""
    return {"responsive": True, "shared_axes": False, **extra}


def is_supported_color_column(series: pd.Series) -> bool:
    """Check if a series can be used for coloring plots."""
    return (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    )


def classify_color_column(series: pd.Series) -> str:
    """Classify a column as 'numeric' or 'categorical' for plotting purposes."""
    return "numeric" if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) else "categorical"


def get_marker_columns(
    df: pd.DataFrame | None,
    include_max: bool = False
) -> list[str]:
    """Extract Mean.* marker columns (and optionally Max.*) for analysis.

    Args:
        df: Input DataFrame.
        include_max: If True, also include Max.* columns (for PCA/clustering).

    Returns:
        Sorted list of marker column names, with Mean.DAPI first if present.
    """
    if df is None or df.empty:
        return []

    mean_cols = [c for c in df.columns if c.startswith("Mean.")]
    if not mean_cols:
        return []

    # Ensure Mean.DAPI is always first
    if "Mean.DAPI" in mean_cols:
        mean_cols = ["Mean.DAPI"] + sorted(c for c in mean_cols if c != "Mean.DAPI")
    else:
        mean_cols = sorted(mean_cols)

    if not include_max:
        return mean_cols

    max_cols = sorted(c for c in df.columns if c.startswith("Max."))
    return mean_cols + max_cols


def prepare_marker_matrix_for_analysis(
    df: pd.DataFrame | None,
    marker_cols: list[str],
) -> tuple[np.ndarray, pd.Index, list[str]]:
    """Return complete-case numeric marker matrix, source row index, and valid marker columns."""
    if df is None or df.empty or not marker_cols:
        return np.empty((0, 0), dtype=np.float32), pd.Index([]), []

    marker_cols = [c for c in marker_cols if c in df.columns]
    if len(marker_cols) < 2:
        return np.empty((0, 0), dtype=np.float32), pd.Index([]), []

    work = df.loc[:, marker_cols]

    numeric_parts = []
    for c in marker_cols:
        s = work[c]
        if pd.api.types.is_numeric_dtype(s):
            numeric_parts.append(s.astype("float32"))  # copy-on-write (pandas 3) copies only if needed
        else:
            numeric_parts.append(pd.to_numeric(s, errors="coerce").astype("float32"))

    numeric_df = pd.concat(numeric_parts, axis=1)
    numeric_df.columns = marker_cols

    # Strict complete-case filtering: drop any row with any missing marker value.
    numeric_df = numeric_df.dropna(axis=0, how="any")

    if numeric_df.empty:
        return np.empty((0, 0), dtype=np.float32), pd.Index([]), []

    return numeric_df.to_numpy(dtype=np.float32, copy=False), numeric_df.index, marker_cols


def configured_input() -> Path:
    """The CSV file or folder of CSVs to load at start: the one `popidd-spot` was given, else input/."""
    return Path(os.environ.get(INPUT_ENV) or DATA_DIR).expanduser()


def get_first_csv_path(data_dir: Path | None = None) -> Path | None:
    """The CSV to load at start: the configured file itself, or the first CSV in the configured folder."""
    data_dir = configured_input() if data_dir is None else data_dir
    if data_dir.is_file():
        return data_dir
    if not data_dir.is_dir():
        return None
    files = sorted(p for p in data_dir.glob("*.csv") if p.is_file())
    return files[0] if files else None


def initial_report_dir() -> Path:
    """Where exports go: a report/ folder next to a CSV that was given by path, otherwise report/ here."""
    data_path = configured_input()
    return data_path.parent / REPORT_DIR if data_path.is_file() else REPORT_DIR


def get_initial_filename() -> str:
    """Get the filename of the CSV loaded at start, or a default message."""
    path = get_first_csv_path()
    return path.name if path else "No dataset loaded"


# =============================================================================
# STATE MANAGEMENT
# =============================================================================


class DataState(param.Parameterized):
    """Global application state holding the current dataset and metadata."""
    data = param.Parameter(default=pd.DataFrame())
    filename = param.String(default=get_initial_filename())
    report_dir = param.Parameter(default=REPORT_DIR, doc="Folder the current dataset's exports are saved to")
    pending_filename = param.String(default="")
    data_revision = param.Integer(default=0)
    status_message = param.String(default="")
    status_level = param.ObjectSelector(default="info", objects=["info", "success", "warning", "danger"])
    qc_thresholds = param.Parameter(default=QC_PRESETS["Unknown"])
    detected_panel = param.String(default="Unknown")
    qc_notes = param.List(default=[])


state = DataState()


def clear_data_caches() -> None:
    """Clear all cached computations that depend on the current dataset."""
    cached_fov_summary.cache_clear()
    cached_filtered_df.cache_clear()
    cached_cell_stats.cache_clear()
    _column_lookup.cache_clear()
    cached_channel_grids.cache_clear()


def set_status(message: str = "", level: str = "info") -> None:
    """Update the application status message and level."""
    state.status_message = message
    state.status_level = level


def set_data(df: pd.DataFrame | None, filename: str, report_dir: Path | None = None) -> None:
    """Set the current dataset and increment the revision counter.

    Args:
        df: The DataFrame to set as current data (or None for empty).
        filename: The name of the file this data came from.
        report_dir: Where to save its exports, when new data is loaded (None keeps the current folder).
    """
    clear_data_caches()
    state.data = df if df is not None else empty_df()
    state.filename = filename
    if report_dir is not None:
        state.report_dir = Path(report_dir)
    state.data_revision += 1


def read_csv_from_source(source: bytes | bytearray | str | os.PathLike | io.IOBase | None) -> pd.DataFrame:
    if source is None:
        return empty_df()
    if isinstance(source, (bytes, bytearray)):
        return pd.read_csv(io.BytesIO(source)) if source else empty_df()
    if isinstance(source, str):
        if os.path.exists(source):
            return pd.read_csv(source)
        return pd.read_csv(io.StringIO(source)) if source.strip() else empty_df()
    if hasattr(source, "read"):
        return pd.read_csv(source)
    return pd.read_csv(source)


# =============================================================================
# QC ENGINE
# =============================================================================


def first_value(df: pd.DataFrame | None, key: str) -> str | None:
    """Return the first non-empty value of an aliased column as a stripped string."""
    c = col(df, key)
    if c is None:
        return None
    vals = df[c].dropna().astype(str).str.strip()
    vals = vals[vals != ""]
    return vals.iloc[0] if not vals.empty else None


def detect_panel(df: pd.DataFrame | None) -> str:
    """Classify the panel from the AtoMx `Panel` column into a QC preset name."""
    panel = (first_value(df, "panel") or "").lower()
    for preset, patterns in PANEL_PATTERNS:
        if any(p in panel for p in patterns):
            return preset
    return "Unknown"


def n_slides(df: pd.DataFrame | None) -> int:
    slide_col = col(df, "slide")
    return int(df[slide_col].nunique(dropna=True)) if slide_col else 1


def fov_group_cols(df: pd.DataFrame | None) -> list[str]:
    """Columns identifying a unique FOV. FOV numbers restart per slide, so include the slide when there is more than one."""
    fov_col = col(df, "fov")
    if fov_col is None:
        return []
    slide_col = col(df, "slide")
    return [slide_col, fov_col] if slide_col and n_slides(df) > 1 else [fov_col]


def _fov_index(df: pd.DataFrame, keys: list[str]) -> pd.Index:
    return pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else pd.Index(df[keys[0]])


def compute_fov_metrics(df: pd.DataFrame | None) -> pd.DataFrame:
    """Per-FOV QC metrics, indexed by the FOV key column(s). Only base AtoMx columns are used."""
    keys = fov_group_cols(df)
    ncount_col = col(df, "ncount_rna")
    if not keys or ncount_col is None:
        return empty_df()

    work = pd.DataFrame({k: df[k] for k in keys})
    work["rna"] = safe_numeric(df[ncount_col])
    optional = {
        "features": col(df, "nfeature_rna"),
        "neg": col(df, "ncount_negprobes"),
        "fc": col(df, "ncount_falsecode"),
        "unassigned": col(df, "unassigned"),
        "area": col(df, "area"),
        "x": SPATIAL_X_COL if SPATIAL_X_COL in df.columns else None,
        "y": SPATIAL_Y_COL if SPATIAL_Y_COL in df.columns else None,
    }
    for name, c in optional.items():
        if c is not None:
            work[name] = safe_numeric(df[c])

    g = work.groupby(keys, dropna=False, sort=True)
    out = pd.DataFrame({"n_cells": g.size(), "mean_counts": g["rna"].mean(), "median_counts": g["rna"].median()})
    if "features" in work:
        out["median_features"] = g["features"].median()
    if "area" in work:
        out["median_area"] = g["area"].median()
    rna_sum = g["rna"].sum()
    if "neg" in work:
        neg_sum = g["neg"].sum()
        out["negprobe_prop"] = (neg_sum / (rna_sum + neg_sum)).replace([np.inf, -np.inf], np.nan)
    if "fc" in work:
        out["falsecode_rate"] = (g["fc"].sum() / rna_sum).replace([np.inf, -np.inf], np.nan)
    if "unassigned" in work:
        # AtoMx stores this as a per-FOV constant on every cell.
        out["unassigned_frac"] = g["unassigned"].first()
    if "x" in work and "y" in work:
        out["x"] = g["x"].mean()
        out["y"] = g["y"].mean()
    return out


def check_enabled(value: float | None) -> bool:
    """A threshold of 0 (or None) disables the corresponding check."""
    return value is not None and value > 0


def grubbs_high_outliers(values: np.ndarray, alpha: float, chunk: int = 1024) -> np.ndarray:
    """Iterative one-sided (high) Grubbs' test: boolean mask of the values removed as outliers.

    The largest value is removed while it is a significant outlier at `alpha`, then the test is
    repeated on the rest, as AtoMx's cell area check does on log10(area). Equivalent to the
    remove-and-retest loop, but computed in one pass over the sorted values. NaNs are never flagged.
    """
    x = np.asarray(values, dtype=float)
    out = np.zeros(len(x), dtype=bool)
    ok = np.flatnonzero(np.isfinite(x))
    if len(ok) < 3:
        return out
    order = ok[np.argsort(x[ok], kind="stable")[::-1]]  # largest first
    v = x[order] - x[ok].mean()  # centred for numerical stability
    n_k = np.arange(len(v), 2, -1)  # sample size before each removal (down to 3)
    rest_sum = np.cumsum(v[::-1])[::-1][: len(n_k)]  # sum of the values still in the sample
    rest_sq = np.cumsum((v * v)[::-1])[::-1][: len(n_k)]
    mean = rest_sum / n_k
    var = np.maximum(rest_sq - n_k * mean**2, 0) / (n_k - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (v[: len(n_k)] - mean) / np.sqrt(var)
    n_out = len(n_k)
    for start in range(0, len(n_k), chunk):  # critical values only as far as needed
        n = n_k[start:start + chunk]
        t = student_t.ppf(1 - alpha / n, n - 2)
        g_crit = (n - 1) / np.sqrt(n) * np.sqrt(t**2 / (n - 2 + t**2))
        stop = np.flatnonzero(~(g[start:start + chunk] > g_crit))  # not significant (or zero variance)
        if stop.size:
            n_out = start + int(stop[0])
            break
    out[order[:n_out]] = True
    return out


def apply_qc(df: pd.DataFrame | None, thr: QCThresholds) -> tuple[pd.DataFrame, list[str]]:
    """Add per-cell and per-FOV QC flag columns. Returns (dataframe, notes about skipped checks)."""
    if df is None or df.empty:
        return (empty_df() if df is None else df), []

    out = df.drop(columns=[c for c in df.columns if c.startswith("qc_")])
    notes: list[str] = []
    zeros = np.zeros(len(out), dtype=np.int8)

    ncount_col = col(out, "ncount_rna")
    nfeat_col = col(out, "nfeature_rna")
    neg_col = col(out, "ncount_negprobes")
    area_col = col(out, "area")
    rna = safe_numeric(out[ncount_col]) if ncount_col else None

    # --- Cell-level checks ---
    if rna is not None:
        out["qc_cell_low_counts"] = (rna < thr.cell_min_counts).astype(np.int8)
    else:
        out["qc_cell_low_counts"] = zeros
        notes.append("Cell transcript-count check skipped: no `nCount_RNA` column.")

    if not check_enabled(thr.cell_max_prop_negative):
        out["qc_cell_high_negprobe"] = zeros
    elif rna is not None and neg_col:
        neg = safe_numeric(out[neg_col])
        prop_neg = neg / (rna + neg)
        out["qc_cell_high_negprobe"] = (prop_neg > thr.cell_max_prop_negative).astype(np.int8)
    else:
        out["qc_cell_high_negprobe"] = zeros
        notes.append("Neg-probe check skipped: no `nCount_negprobes` column.")

    if not check_enabled(thr.cell_min_complexity):
        out["qc_cell_low_complexity"] = zeros
    elif rna is not None and nfeat_col:
        complexity = rna / safe_numeric(out[nfeat_col])
        out["qc_cell_low_complexity"] = (complexity <= thr.cell_min_complexity).astype(np.int8)
    else:
        out["qc_cell_low_complexity"] = zeros
        notes.append("Complexity check skipped: no `nFeature_RNA` column.")

    if not check_enabled(thr.cell_area_grubbs_alpha):
        out["qc_cell_area_outlier"] = zeros
    elif area_col:
        log_area = np.log10(safe_numeric(out[area_col]).where(lambda s: s > 0)).to_numpy(dtype=float)
        area_flag = np.zeros(len(out), dtype=np.int8)
        slide_col = col(out, "slide")
        groups = out.groupby(slide_col, sort=False).indices.values() if slide_col else [np.arange(len(out))]
        for idx in groups:  # like AtoMx, the test runs on each slide separately
            area_flag[idx] = grubbs_high_outliers(log_area[idx], thr.cell_area_grubbs_alpha)
        out["qc_cell_area_outlier"] = area_flag
    else:
        out["qc_cell_area_outlier"] = zeros
        notes.append("Area outlier check skipped: no `Area.um2` column.")

    out["qc_flagged_cell"] = out[[c for c, _ in CELL_QC_CHECKS]].max(axis=1).astype(np.int8)

    # --- FOV-level checks ---
    keys = fov_group_cols(out)
    metrics = compute_fov_metrics(out)
    if metrics.empty:
        for c, _, _ in FOV_QC_CHECKS:
            out[c] = zeros
        out["qc_flagged_fov"] = zeros
        notes.append("FOV checks skipped: no `fov` or `nCount_RNA` column.")
        return out, notes

    fov_flags = pd.DataFrame(index=metrics.index)
    metric_col = f"{thr.fov_counts_metric}_counts"
    fov_flags["qc_fov_low_counts"] = metrics[metric_col] < thr.fov_min_counts

    # Relative check: FOV mean counts/cell (log10) far below the rest of its own slide.
    if check_enabled(thr.fov_relative_z) and len(metrics) >= 3:
        log_mean = np.log10(metrics["mean_counts"].where(lambda s: s > 0))
        grouped = log_mean.groupby(level=0) if len(keys) > 1 else None
        mu = grouped.transform("mean") if grouped is not None else log_mean.mean()
        sd = grouped.transform("std") if grouped is not None else log_mean.std()
        fov_flags["qc_fov_low_relative"] = (log_mean - mu) < -thr.fov_relative_z * sd
    else:
        fov_flags["qc_fov_low_relative"] = False

    if not check_enabled(thr.fov_max_unassigned):
        fov_flags["qc_fov_high_unassigned"] = False
    elif "unassigned_frac" in metrics:
        fov_flags["qc_fov_high_unassigned"] = metrics["unassigned_frac"] > thr.fov_max_unassigned
    else:
        fov_flags["qc_fov_high_unassigned"] = False
        notes.append("Unassigned-transcript check skipped: no `unassignedTranscripts` column.")
    if not check_enabled(thr.fov_falsecode_fold):
        fov_flags["qc_fov_high_falsecode"] = False
    elif "falsecode_rate" in metrics:
        fc = metrics["falsecode_rate"]
        if len(keys) > 1:  # compare to the median of each FOV's own slide
            slide_median = fc.groupby(level=0).transform("median")
        else:
            slide_median = fc.median()
        fov_flags["qc_fov_high_falsecode"] = fc > thr.fov_falsecode_fold * slide_median
    else:
        fov_flags["qc_fov_high_falsecode"] = False
        notes.append("False-code check skipped: no `nCount_falsecode` column.")

    idx = _fov_index(out, keys)
    for c, _, _ in FOV_QC_CHECKS:
        out[c] = fov_flags[c].reindex(idx).fillna(False).to_numpy().astype(np.int8)
    fail_cols = [c for c, _, sev in FOV_QC_CHECKS if sev == "fail"]
    out["qc_flagged_fov"] = out[fail_cols].max(axis=1).astype(np.int8)
    return out, notes


def prepare_dataset(df: pd.DataFrame, thr: QCThresholds | None = None) -> pd.DataFrame:
    """Detect the panel, choose thresholds (preset unless given) and apply QC. Updates QC state."""
    detected = detect_panel(df)
    thr = thr or QC_PRESETS[detected]
    out, notes = apply_qc(df, thr)
    slides = n_slides(df)
    if slides > 1:
        notes.insert(
            0,
            f"This file contains {slides} slides. SPOT expects one slide per file: FOVs are separated by slide for QC, "
            "but spatial plots and the FOV filter will overlay slides.",
        )
    if detected == "Unknown":
        notes.append("Panel not recognised; 1K QC defaults were used.")
    state.detected_panel = detected
    state.qc_thresholds = thr
    state.qc_notes = notes
    sync_qc_widgets(thr)
    return out


def load_default_data() -> tuple[pd.DataFrame, str]:
    path = get_first_csv_path()
    if path is None:
        if IN_BROWSER:
            set_status("Upload a CSV in the sidebar to begin. Your data stays local and nothing is uploaded "
                       "to a server.", "info")
        else:
            set_status(f"No CSV files found in `{configured_input()}`. Select a dataset from the sidebar to begin.",
                       "warning")
        return empty_df(), "No dataset loaded"
    try:
        df = prepare_dataset(read_csv_from_source(path))
        set_status(f"Loaded default dataset: `{path.name}`", "success")
        return df, path.name
    except Exception as exc:
        LOGGER.exception("Failed to load default dataset")
        set_status(f"Failed to load default dataset `{path}`: {exc}", "danger")
        return empty_df(), "No dataset loaded"


def get_source_data() -> pd.DataFrame:
    return state.data if state.data is not None else empty_df()


def get_colorby_options(df: pd.DataFrame | None) -> list[str]:
    if df is None or df.empty:
        return [DEFAULT_SPATIAL_COLOR_BY]
    excluded = {SPATIAL_X_COL, SPATIAL_Y_COL}
    cols = [c for c in df.columns if c not in excluded and is_supported_color_column(df[c])]
    ordered = ([DEFAULT_SPATIAL_COLOR_BY] if DEFAULT_SPATIAL_COLOR_BY in cols else []) + [
        c for c in cols if c != DEFAULT_SPATIAL_COLOR_BY
    ]
    for qc_col in ("qc_flagged_fov", "qc_flagged_cell"):
        if qc_col in df.columns and qc_col not in ordered:
            ordered.append(qc_col)
    return ordered or [DEFAULT_SPATIAL_COLOR_BY]


def majority_code(values) -> float:
    """Return the most common integer value from an array, or NaN if empty."""
    arr = np.asarray(values)
    if arr.size == 0:
        return np.nan
    arr = arr[~pd.isna(arr)]
    if arr.size == 0:
        return np.nan
    uniq, counts = np.unique(arr.astype(int), return_counts=True)
    return float(uniq[np.argmax(counts)])


# =============================================================================
# UI WIDGETS
# =============================================================================

# --- File Loading ---
file_dropper = pn.widgets.FileDropper(multiple=False, max_files=1, chunk_size=10_000_000, layout="compact")
load_button = pn.widgets.Button(name="Load selected dataset", button_type="primary", icon="file-import", disabled=True)

# --- Filtering ---
fov_select = pn.widgets.Select(name="Field of View (FOV)", value="All", options=["All"])
color_by_select = pn.widgets.Select(
    name="Colour spatial plot by",
    value=DEFAULT_SPATIAL_COLOR_BY,
    options=[DEFAULT_SPATIAL_COLOR_BY],
)

# --- Export ---
export_html_button = pn.widgets.Button(name="Export HTML Report", button_type="success", icon="download")
export_csv_button = pn.widgets.Button(name="Export Data (CSV)", button_type="success", icon="download")

# --- Clustering Parameters ---
kmeans_n_clusters_slider = pn.widgets.IntSlider(
    name="MiniBatchKMeans: n_clusters",
    start=KMEANS_N_CLUSTERS_MIN,
    end=KMEANS_N_CLUSTERS_MAX,
    value=KMEANS_N_CLUSTERS_DEFAULT,
    step=KMEANS_N_CLUSTERS_STEP,
)

kmeans_batch_size_slider = pn.widgets.IntSlider(
    name="MiniBatchKMeans: batch_size",
    start=KMEANS_BATCH_SIZE_MIN,
    end=KMEANS_BATCH_SIZE_MAX,
    value=KMEANS_BATCH_SIZE_DEFAULT,
    step=KMEANS_BATCH_SIZE_STEP,
)

kmeans_max_iter_slider = pn.widgets.IntSlider(
    name="MiniBatchKMeans: max_iter",
    start=KMEANS_MAX_ITER_MIN,
    end=KMEANS_MAX_ITER_MAX,
    value=KMEANS_MAX_ITER_DEFAULT,
    step=KMEANS_MAX_ITER_STEP,
)


# --- QC Thresholds ---
qc_preset_select = pn.widgets.Select(name="QC preset (panel)", options=list(QC_PRESETS), value="Unknown")
def _make_qc_widget(field: str, label: str):
    default = getattr(QC_PRESETS["Unknown"], field)
    if field == "fov_counts_metric":
        return pn.widgets.Select(name="FOV: per-cell summary for FOV rule", options=list(FOV_COUNTS_METRICS), value=default)
    step = 0.005 if field.endswith("_alpha") else 0.1
    return pn.widgets.FloatInput(name=label, value=float(default), start=0, end=1 if field.endswith("_alpha") else None, step=step)


# Ordered as shown in the sidebar; the metric selector sits just before the FOV threshold.
_QC_WIDGET_FIELDS = {**{k: v for k, v in QC_THRESHOLD_LABELS.items() if k.startswith("cell_")},
                     "fov_counts_metric": "", **{k: v for k, v in QC_THRESHOLD_LABELS.items() if k.startswith("fov_")}}
qc_threshold_inputs: dict[str, pn.widgets.Widget] = {f: _make_qc_widget(f, label) for f, label in _QC_WIDGET_FIELDS.items()}
apply_qc_button = pn.widgets.Button(name="Apply QC thresholds", button_type="primary", icon="checks")


def _set_qc_widgets(thr: QCThresholds) -> None:
    for field, widget in qc_threshold_inputs.items():
        value = getattr(thr, field)
        widget.value = value if isinstance(value, str) else float(value)


def sync_qc_widgets(thr: QCThresholds) -> None:
    """Show the given thresholds in the sidebar widgets."""
    qc_preset_select.value = thr.preset
    _set_qc_widgets(thr)


def on_qc_preset_changed(event) -> None:
    """Choosing a preset loads its values into the inputs (applied on button click)."""
    preset = QC_PRESETS.get(event.new)
    if preset is not None:
        _set_qc_widgets(preset)


def thresholds_from_widgets() -> QCThresholds:
    base = QC_PRESETS.get(qc_preset_select.value, QC_PRESETS["Unknown"])
    values = {}
    for field, widget in qc_threshold_inputs.items():
        if widget.value is None:
            continue
        values[field] = widget.value if field == "fov_counts_metric" else float(widget.value)
    return replace(base, **values)


def apply_qc_thresholds(event=None) -> None:
    if state.data is None or state.data.empty:
        set_status("No data loaded.", "warning")
        return
    try:
        set_data(prepare_dataset(state.data, thresholds_from_widgets()), state.filename)
        set_status("QC thresholds applied.", "success")
    except Exception as exc:
        LOGGER.exception("Error applying QC thresholds")
        set_status(f"Error applying QC thresholds: {exc}", "danger")


qc_preset_select.param.watch(on_qc_preset_changed, "value")
apply_qc_button.on_click(apply_qc_thresholds)


# --- Pseudo-IF channels ---
class ImageChannelSettings(param.Parameterized):
    """Display settings per marker channel: list of {name, color, visible, gain}."""

    channels = param.List(default=[])


image_settings = ImageChannelSettings()
image_resolution_select = pn.widgets.Select(
    name="Image resolution (pixels, long side)",
    options=list(IMAGE_QC_RESOLUTIONS),
    value=IMAGE_QC_DEFAULT_RESOLUTION,
)
image_channel_controls = pn.Column(sizing_mode="stretch_width", margin=0)


def channel_label(marker_col: str) -> str:
    return marker_col.split(".", 1)[1] if "." in marker_col else marker_col


def default_channel_settings(marker_cols: list[str]) -> list[dict]:
    """Sensible mIF-style defaults; unrecognised channels get distinct fallback colours."""
    settings, fallback_i = [], 0
    for m in marker_cols:
        color, gain, visible = IMAGE_CHANNEL_DEFAULTS.get(channel_label(m).lower(), (None, 1.0, True))
        if color is None:
            color = IMAGE_CHANNEL_FALLBACK_COLORS[fallback_i % len(IMAGE_CHANNEL_FALLBACK_COLORS)]
            fallback_i += 1
        settings.append({"name": m, "color": color, "visible": visible, "gain": gain})
    return settings


def _update_channel(name: str, key: str, value) -> None:
    image_settings.channels = [dict(c, **{key: value}) if c["name"] == name else c for c in image_settings.channels]


def _channel_control(setting: dict) -> pn.Column:
    name = setting["name"]
    visible = pn.widgets.Checkbox(name=channel_label(name), value=setting["visible"], width=110, margin=(12, 5, 0, 5))
    color = pn.widgets.ColorPicker(value=setting["color"], width=60, margin=(0, 5))
    gain = pn.widgets.FloatSlider(
        name="Brightness", start=0, end=3, step=0.1, value=setting["gain"], sizing_mode="stretch_width", margin=(0, 5)
    )
    visible.param.watch(lambda e: _update_channel(name, "visible", e.new), "value")
    color.param.watch(lambda e: _update_channel(name, "color", e.new), "value")
    gain.param.watch(lambda e: _update_channel(name, "gain", e.new), "value")
    return pn.Column(pn.Row(visible, color, margin=0), gain, sizing_mode="stretch_width", margin=(0, 0, 8, 0))


def sync_image_channel_widgets(*_) -> None:
    """Rebuild the channel controls when a dataset with a different set of channels is loaded."""
    markers = get_marker_columns(state.data)
    if markers == [c["name"] for c in image_settings.channels]:
        return  # same channels: keep the user's choices
    settings = default_channel_settings(markers)
    image_channel_controls.objects = [_channel_control(s) for s in settings] or [
        pn.pane.Markdown("No marker intensity (`Mean.*`) columns in this dataset.")
    ]
    image_settings.channels = settings


def reset_image_channels(event=None) -> None:
    image_settings.channels = []
    sync_image_channel_widgets()


reset_channels_button = pn.widgets.Button(name="Reset channel defaults", icon="refresh", button_type="light")
reset_channels_button.on_click(reset_image_channels)


def get_uploaded_csv() -> tuple[str | None, str | bytes | None]:
    uploads = file_dropper.value or {}
    if len(uploads) != 1:
        return None, None
    filename, content = next(iter(uploads.items()))
    filename = str(filename)
    return (filename, content) if filename.lower().endswith(".csv") else (None, None)


def on_file_selected(event) -> None:
    filename, _ = get_uploaded_csv()
    state.pending_filename = filename or ""
    load_button.disabled = filename is None
    if filename:
        set_status(f"Uploaded `{filename}`. Click **Load selected dataset** to apply it.", "info")
    elif file_dropper.value:
        set_status("Please upload exactly one CSV file.", "warning")
    else:
        set_status("", "info")


def load_selected_dataset(event=None) -> None:
    filename, content = get_uploaded_csv()
    if filename is None or content is None:
        set_status("Please upload exactly one CSV file first.", "warning")
        return
    try:
        # The browser sends the file's contents, not where it is, so its exports go to report/ here.
        set_data(prepare_dataset(read_csv_from_source(content)), filename, report_dir=REPORT_DIR)
        set_status(f"Loaded `{filename}` successfully.", "success")
    except Exception as exc:
        LOGGER.exception("Error loading uploaded CSV")
        set_status(f"Error loading `{filename}`: {exc}", "danger")


file_dropper.param.watch(on_file_selected, "value")
load_button.on_click(load_selected_dataset)


def has_analysis_results(df: pd.DataFrame | None) -> bool:
    return (
        df is not None
        and not df.empty
        and "PC1" in df.columns
        and "PC2" in df.columns
        and "cluster" in df.columns
        and "pca_variance_explained" in df.attrs
    )


# --- Clustering ---
apply_clustering_button = pn.widgets.Button(
    name="Apply Clustering",
    button_type="primary",
    icon="play",
    disabled=False,
)
clustering_status_pane = pn.pane.Alert("", alert_type="info", visible=False, sizing_mode="stretch_width")


def set_clustering_status(message: str, level: str = "info") -> None:
    """Status shown both in the sidebar and in the IF Phenotypes tab, next to the Apply button."""
    set_status(message, level)
    clustering_status_pane.object = message
    clustering_status_pane.alert_type = level
    clustering_status_pane.visible = bool(message)


# =============================================================================
# DATA PROCESSING FUNCTIONS
# =============================================================================


def apply_clustering_to_state(event=None) -> None:
    """Compute PCA/clustering once on full state.data and merge results back."""
    if state.data is None or state.data.empty:
        set_clustering_status("No data loaded. Cannot compute clustering.", "warning")
        return

    n_clusters = kmeans_n_clusters_slider.value
    batch_size = kmeans_batch_size_slider.value
    max_iter = kmeans_max_iter_slider.value

    try:
        apply_clustering_button.disabled = True
        set_clustering_status("Computing PCA and MiniBatchKMeans clustering...", "info")

        enriched_df = compute_pca_clustering(
            state.data,
            n_clusters=n_clusters,
            batch_size=batch_size,
            max_iter=max_iter,
        )

        set_data(enriched_df, state.filename)

        found_clusters = enriched_df.attrs.get("n_clusters", 0)
        n_used = enriched_df.attrs.get("n_complete_case_cells", None)
        n_excluded = enriched_df.attrs.get("n_excluded_incomplete_cells", None)

        if n_used is not None and n_excluded is not None:
            set_clustering_status(
                f"Clustering complete. Generated {found_clusters} clusters using "
                f"{n_used:,} complete-case cells; excluded {n_excluded:,} incomplete cells.",
                "success",
            )
        else:
            set_clustering_status(f"Clustering complete. Generated {found_clusters} clusters.", "success")

    except Exception as exc:
        LOGGER.exception("Error applying clustering")
        set_clustering_status(f"Error during clustering: {exc}", "danger")

    finally:
        apply_clustering_button.disabled = False


apply_clustering_button.on_click(apply_clustering_to_state)

clustering_card = pn.Card(
    pn.pane.Markdown(
        "Exploratory MiniBatchKMeans clustering of PCA-reduced immunofluorescence (morphology-marker) intensities. "
        "Defaults:\n\n"
        f"- `n_clusters={KMEANS_N_CLUSTERS_DEFAULT}` matches what the standard CosMx markers separate: PanCK-high "
        "(epithelial), CD45-high (lymphoid), CD68-high (myeloid) and marker-low (mostly stromal) cells. "
        "Raise it to split these further.\n"
        f"- `batch_size={KMEANS_BATCH_SIZE_DEFAULT:,}` gives stable mini-batch updates while remaining memory efficient.\n"
        f"- `max_iter={KMEANS_MAX_ITER_DEFAULT}` is a practical speed/convergence trade-off for interactive use.\n"
        f"- The best of {KMEANS_N_INIT_DEFAULT} runs (lowest inertia on all cells) is kept, so results do not depend on a single random start.",
        sizing_mode="stretch_width",
    ),
    pn.FlexBox(
        kmeans_n_clusters_slider, kmeans_batch_size_slider, kmeans_max_iter_slider,
        flex_wrap="wrap", sizing_mode="stretch_width",
    ),
    apply_clustering_button,
    title="Clustering parameters",
    collapsed=False,
    sizing_mode="stretch_width",
)


def sync_clustering_card(*_) -> None:
    """Expanded while there are no results (so the tab starts with 'run'), collapsed once there are."""
    has_results = has_analysis_results(state.data)
    clustering_card.collapsed = has_results
    if not has_results:
        clustering_status_pane.visible = False


def compute_fov_summary(df: pd.DataFrame | None) -> pd.DataFrame:
    """FOV-level QC table: metrics, flagged-cell counts and QC status per FOV."""
    metrics = compute_fov_metrics(df)
    if metrics.empty:
        return empty_df()

    keys = fov_group_cols(df)
    table = pd.DataFrame(index=metrics.index)
    table["nCell"] = metrics["n_cells"]
    table["Mean nCount_RNA"] = metrics["mean_counts"].round(1)
    table["Median nCount_RNA"] = metrics["median_counts"]
    for src, name, digits in (
        ("median_features", "Median nFeature_RNA", 1),
        ("median_area", "Median Area.um2", 1),
        ("negprobe_prop", "NegProbe proportion", 5),
        ("falsecode_rate", "FalseCode rate", 5),
        ("unassigned_frac", "Unassigned fraction", 3),
    ):
        if src in metrics:
            table[name] = metrics[src].round(digits)

    if "qc_flagged_cell" in df.columns:
        flagged = safe_numeric(df["qc_flagged_cell"]).groupby([df[k] for k in keys], dropna=False).sum()
        table["Flagged cells"] = flagged.reindex(table.index).fillna(0).astype(int)

    fov_checks = [c for c, _, _ in FOV_QC_CHECKS if c in df.columns]
    if fov_checks:
        flags = df[keys + fov_checks].groupby(keys, dropna=False).max().reindex(table.index).fillna(0)
        labels = {c: (label, sev) for c, label, sev in FOV_QC_CHECKS}

        def status(row) -> tuple[str, str]:
            failed = [labels[c][0] for c in fov_checks if row[c] and labels[c][1] == "fail"]
            warned = [labels[c][0] for c in fov_checks if row[c] and labels[c][1] == "warn"]
            level = "Fail" if failed else "Warn" if warned else "Pass"
            return level, "; ".join(failed + warned)

        statuses = flags.apply(status, axis=1, result_type="expand")
        table["QC status"] = statuses[0]
        table["QC reasons"] = statuses[1]

    table = table.reset_index()
    fov_col = col(df, "fov")
    rename = {fov_col: "fov"}
    if len(keys) > 1:
        rename[keys[0]] = "slide_ID"
    return table.rename(columns=rename)


# =============================================================================
# CACHED COMPUTATIONS
# =============================================================================


@lru_cache(maxsize=64)
def cached_fov_summary(data_revision: int) -> pd.DataFrame:
    """Cached FOV summary computation, keyed by data revision."""
    return compute_fov_summary(state.data)


def get_fov_options(summary: pd.DataFrame | None) -> list[str]:
    if summary is None or summary.empty or "fov" not in summary.columns:
        return ["All"]
    vals = summary["fov"].dropna().unique()
    nums = pd.to_numeric(pd.Series(vals), errors="coerce")
    if nums.notna().all():
        ordered = sorted(nums.astype(int).astype(str).tolist(), key=lambda x: int(x))
    else:
        ordered = sorted(map(str, vals))
    return ["All", *ordered]


def update_fov_options(*_) -> None:
    options = get_fov_options(cached_fov_summary(state.data_revision))
    fov_select.options = options
    if fov_select.value not in options:
        fov_select.value = "All"


def update_colorby_options(*_) -> None:
    options = get_colorby_options(state.data)
    color_by_select.options = options
    if color_by_select.value not in options:
        color_by_select.value = options[0]


def filter_data_by_fov(df: pd.DataFrame | None, fov: str) -> pd.DataFrame:
    if df is None or df.empty:
        return empty_df()
    fov_col = col(df, "fov")
    if fov == "All" or fov_col is None:
        return df
    numeric = pd.to_numeric(df[fov_col], errors="coerce")
    try:
        matched = df[numeric == int(fov)]
        if not matched.empty:
            return matched
    except Exception:
        pass
    return df[df[fov_col].astype(str) == str(fov)]


@lru_cache(maxsize=128)
def cached_filtered_df(data_revision: int, fov: str) -> pd.DataFrame:
    """Cached filtered DataFrame by FOV, keyed by data revision and FOV."""
    return filter_data_by_fov(state.data, fov)


@lru_cache(maxsize=128)
def cached_cell_stats(data_revision: int, fov: str) -> dict[str, float | int | None]:
    """Cached cell statistics, keyed by data revision and FOV."""
    df = cached_filtered_df(data_revision, fov)
    if df is None or df.empty:
        return {}

    def stat(key: str, fn: Callable[[pd.Series], float], default=None):
        column = col(df, key)
        if column is None:
            return default
        s = safe_numeric(df[column]).dropna()
        return fn(s) if not s.empty else default

    return {
        "cell_count": len(df),
        "avg_rna": stat("ncount_rna", pd.Series.mean),
        "median_rna": stat("ncount_rna", pd.Series.median),
        "min_rna": stat("ncount_rna", pd.Series.min),
        "max_rna": stat("ncount_rna", pd.Series.max),
        "med_features": stat("nfeature_rna", pd.Series.median),
        "avg_area": stat("area", pd.Series.mean),
    }



def compute_channel_grids(df: pd.DataFrame | None, resolution: int) -> dict | None:
    """Rasterise per-cell Mean.* intensities into one smoothed image per channel.

    Each channel is scaled to the IMAGE_QC_PERCENTILES range of its cell values, binned at
    cell centroids, and smoothed with normalised convolution (local mean x cell
    coverage), so each cell appears as a blob of roughly its own size and empty space stays black.
    The local mean is weighted by cell area, as down-sampling a real image would be (larger cells
    cover more pixels).
    """
    markers = get_marker_columns(df)
    if not markers or not has_cols(df, SPATIAL_X_COL, SPATIAL_Y_COL):
        return None
    x = safe_numeric(df[SPATIAL_X_COL]).to_numpy(float)
    y = safe_numeric(df[SPATIAL_Y_COL]).to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return None
    x, y = x[ok], y[ok]

    # Cell areas (px) from the base `Area` column: typical radius for blob size, and per-cell weights
    # (relative to the median, so values stay ~1). Missing areas fall back to equal weights.
    radius_px = None
    weights = np.ones_like(x)
    if "Area" in df.columns:
        area = safe_numeric(df["Area"]).to_numpy(float)[ok]
        valid = np.isfinite(area) & (area > 0)
        if valid.any():
            median_area = float(np.median(area[valid]))
            radius_px = float(np.sqrt(median_area / np.pi))
            weights = np.where(valid, area / median_area, 1.0)
    pad = radius_px or 0.0
    x0, x1, y0, y1 = x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad
    bin_px = max(x1 - x0, y1 - y0, 1.0) / resolution
    nx, ny = max(1, int(np.ceil((x1 - x0) / bin_px))), max(1, int(np.ceil((y1 - y0) / bin_px)))
    ix = np.clip(((x - x0) / bin_px).astype(int), 0, nx - 1)
    iy = np.clip(((y - y0) / bin_px).astype(int), 0, ny - 1)
    flat = iy * nx + ix

    sigma = max(IMAGE_QC_MIN_SIGMA, (radius_px or 0.0) / bin_px)

    def smoothed(w=None) -> np.ndarray:
        return gaussian_filter(np.bincount(flat, weights=w, minlength=nx * ny).reshape(ny, nx).astype(np.float32), sigma)

    count = smoothed()
    coverage = np.clip(count * 2 * np.pi * sigma**2, 0, 1)  # where cells are (unweighted)
    weight_sum = smoothed(weights)
    has_cells = weight_sum > 1e-9

    grids = {}
    for m in markers:
        v = safe_numeric(df[m]).to_numpy(float)[ok]
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            continue
        lo, hi = np.percentile(finite, IMAGE_QC_PERCENTILES)
        scaled = np.nan_to_num(np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(v))
        summed = smoothed(weights * scaled)
        local_mean = np.divide(summed, weight_sum, out=np.zeros_like(summed), where=has_cells)
        grids[m] = (local_mean * coverage).astype(np.float32)
    if not grids:
        return None
    return {"grids": grids, "bounds": (x0, y0, x0 + nx * bin_px, y0 + ny * bin_px), "n_cells": int(ok.sum())}


@lru_cache(maxsize=8)
def cached_channel_grids(data_revision: int, fov: str, resolution: int) -> dict | None:
    """Channel images, keyed by data revision, FOV and resolution (recolouring reuses them)."""
    return compute_channel_grids(cached_filtered_df(data_revision, fov), int(resolution))


def compute_pca_clustering(
    df: pd.DataFrame,
    n_clusters: int = KMEANS_N_CLUSTERS_DEFAULT,
    batch_size: int = KMEANS_BATCH_SIZE_DEFAULT,
    max_iter: int = KMEANS_MAX_ITER_DEFAULT,
) -> pd.DataFrame:
    """Compute PCA and fast MiniBatchKMeans clustering on complete-case marker data.

    Uses the per-cell mean intensity of the immunofluorescence (morphology-marker) channels (Mean.* columns,
    whose names vary by export), log1p-transformed and standardised. Clusters
    reflect IF marker intensity, not transcriptomic cell types.

    Args:
        df: Input DataFrame with marker columns.
        n_clusters: Number of clusters for MiniBatchKMeans.
        batch_size: Batch size for MiniBatchKMeans.
        max_iter: Maximum iterations for MiniBatchKMeans.

    Returns:
        DataFrame with added PCA and clustering columns, with metadata in df.attrs.
    """
    if df is None or df.empty:
        return empty_df()

    # Mean.* only: Max.* is highly correlated with Mean.* and would double-weight each channel.
    marker_cols = get_marker_columns(df, include_max=False)
    if not marker_cols or len(marker_cols) < 2:
        return df

    X_raw, marker_indices, marker_cols = prepare_marker_matrix_for_analysis(df, marker_cols)
    n_rows, n_features = X_raw.shape

    if n_rows < 2 or n_features < 2:
        return df

    n_components = min(5, n_features, n_rows)
    n_clusters = max(2, min(int(n_clusters), n_rows))
    batch_size = max(256, min(int(batch_size), n_rows))

    try:
        set_status(
            f"Using {n_rows:,} complete-case cells across {n_features:,} markers for PCA/clustering...",
            "info",
        )

        # Fluorescence intensities are strongly right-skewed; log1p before scaling.
        X_log = np.log1p(np.clip(X_raw, 0, None))
        scaler = StandardScaler(copy=False)
        X_scaled = scaler.fit_transform(X_log).astype(np.float32, copy=False)

        set_status("Computing PCA...", "info")

        pca = PCA(
            n_components=n_components,
            svd_solver="randomized" if min(X_scaled.shape) > 500 else "auto",
            random_state=42,
        )
        pc_scores = pca.fit_transform(X_scaled).astype(np.float32, copy=False)

        set_status("Clustering PCA scores with MiniBatchKMeans...", "info")

        # MiniBatchKMeans picks among its own n_init starts by inertia on one mini-batch, which is
        # noisy; fit independent runs and keep the one with the lowest inertia on all cells.
        best_inertia, cluster_labels = np.inf, None
        for run in range(KMEANS_N_INIT_DEFAULT):
            clusterer = MiniBatchKMeans(
                n_clusters=n_clusters,
                batch_size=batch_size,
                max_iter=max_iter,
                n_init=1,
                random_state=42 + run,
                reassignment_ratio=0.01,
            )
            labels = clusterer.fit_predict(pc_scores)
            inertia = -clusterer.score(pc_scores)
            if inertia < best_inertia:
                best_inertia, cluster_labels = inertia, labels

        result = df.copy()

        result["cluster"] = np.nan

        for i in range(5):
            result[f"PC{i + 1}"] = np.nan

        result.loc[marker_indices, "cluster"] = cluster_labels

        for i in range(n_components):
            result.loc[marker_indices, f"PC{i + 1}"] = pc_scores[:, i]

        loadings = pd.DataFrame(
            pca.components_.T,
            index=marker_cols,
            columns=[f"PC{i + 1} Loading" for i in range(n_components)],
        )

        result.attrs["pca_model"] = pca
        result.attrs["pca_variance_explained"] = pca.explained_variance_ratio_
        result.attrs["pca_loadings"] = loadings

        result.attrs["cluster_algorithm"] = "MiniBatchKMeans"
        result.attrs["n_clusters"] = int(n_clusters)
        result.attrs["kmeans_n_clusters"] = int(n_clusters)
        result.attrs["kmeans_batch_size"] = int(batch_size)
        result.attrs["kmeans_max_iter"] = int(max_iter)
        result.attrs["kmeans_n_init"] = int(KMEANS_N_INIT_DEFAULT)
        result.attrs["kmeans_inertia"] = float(best_inertia)
        result.attrs["n_complete_case_cells"] = int(n_rows)
        result.attrs["n_excluded_incomplete_cells"] = int(len(df) - n_rows)


        return result

    except Exception as e:
        LOGGER.exception("Error in PCA/clustering computation: %s", e)
        return df

state.param.watch(update_fov_options, "data_revision")
state.param.watch(update_colorby_options, "data_revision")
state.param.watch(sync_image_channel_widgets, "data_revision")
state.param.watch(sync_clustering_card, "data_revision")

_default_df, _default_name = load_default_data()
set_data(_default_df, _default_name, report_dir=initial_report_dir())
update_fov_options()
update_colorby_options()
sync_image_channel_widgets()
sync_clustering_card()

filtered_df = pn.bind(cached_filtered_df, state.param.data_revision, fov_select)
cell_stats = pn.bind(cached_cell_stats, state.param.data_revision, fov_select)


# =============================================================================
# LAYOUT HELPERS
# =============================================================================


def responsive_flexbox(*children, gap: str = FLEX_GAP_DEFAULT, justify: str = "flex-start") -> pn.FlexBox:
    """Create a responsive flexbox container for child components."""

    return pn.FlexBox(
        *children,
        flex_wrap="wrap",
        sizing_mode="stretch_width",
        styles={"gap": gap, "align-items": "stretch", "justify-content": justify, "width": "100%"},
    )


def flex_item(*objects, min_width: int, grow: int = 1, height: int | None = None, allow_shrink_below_min: bool = False) -> pn.Column:
    """Create a flexbox item with specified sizing constraints."""
    kwargs = {
        "sizing_mode": "stretch_width",
        "min_width": min_width,
        "styles": {"flex": f"{grow} 1 {min_width}px", "min-width": "0" if allow_shrink_below_min else f"{min_width}px"},
    }
    if height is not None:
        kwargs["height"] = height
    return pn.Column(*objects, **kwargs)


def plot_box(
    plot,
    *,
    min_height: int = PLOT_MIN_HEIGHT,
    min_width: int = 320,
    max_width: int | None = None,
    title: str | None = None,
    square: bool = False,
    aspect_ratio: float | None = None,
    linked_axes: bool = False,
    ) -> pn.Column:
    header = pn.pane.Markdown(f"#### {title}", margin=(0, 0, 6, 0)) if title else pn.Spacer(height=0)
    styles = {"overflow": "visible", "box-sizing": "border-box", "width": "100%"}
    if max_width is not None:
        styles["max-width"] = f"{max_width}px"
    if square or aspect_ratio is not None:
        pane = pn.pane.HoloViews(
        plot,
        sizing_mode="scale_width",
        min_width=min_width,
        min_height=min_height,
        margin=0,
        linked_axes=linked_axes,
        )
        return pn.Column(
        header,
        pane,
        min_height=min_height + (32 if title else 0),
        min_width=min_width,
        sizing_mode="stretch_width",
        styles=styles,
        )
    pane = pn.pane.HoloViews(plot, sizing_mode="stretch_width", min_height=min_height, linked_axes=linked_axes)
    return pn.Column(header, pane, min_height=min_height + (32 if title else 0), min_width=min_width, sizing_mode="stretch_width", styles=styles)


def apply_4_3_aspect_hook(plot, element):
    fig = plot.state
    fig.sizing_mode = "scale_width"
    fig.aspect_ratio = 4 / 3
    fig.match_aspect = True


def create_shared_range_hook(x_range, y_range):
    def _hook(plot, element):
        fig = plot.state
        fig.x_range = x_range
        fig.y_range = y_range
    return _hook


def spatial_frame_opts(x_range, y_range, longest: int) -> dict:
    """Fixed frame size with the same data units per screen pixel in x and y (no stretching).

    Bokeh's figure-level aspect_ratio includes axes/toolbar/colorbar, and match_aspect is ignored
    with the fixed ranges used here, so the frame (plot area) is sized explicitly instead.
    """
    frame_w, frame_h = image_frame_size(x_range.end - x_range.start, y_range.end - y_range.start, longest)
    return {"frame_width": frame_w, "frame_height": frame_h, "responsive": False}


def spatial_tools(*extra) -> list:
    """Navigation tools for spatial plots; box zoom keeps the x/y scale equal."""
    return [*extra, "pan", "wheel_zoom", BoxZoomTool(match_aspect=True), "reset", "save"]


def fixed_plot_box(plot, title: str | None = None) -> pn.Column:
    """Card-free wrapper that keeps a plot at its own fixed size (no scale_width stretching)."""
    header = pn.pane.Markdown(f"#### {title}", margin=(0, 0, 6, 0)) if title else pn.Spacer(height=0)
    return pn.Column(header, pn.pane.HoloViews(plot, sizing_mode="fixed", linked_axes=False, margin=0), margin=0)


def compute_shared_spatial_ranges(df: pd.DataFrame | None, pad_frac: float = 0.02):
    if df is None or df.empty or not has_cols(df, SPATIAL_X_COL, SPATIAL_Y_COL):
        return None, None
    x = safe_numeric(df[SPATIAL_X_COL]).dropna()
    y = safe_numeric(df[SPATIAL_Y_COL]).dropna()
    if x.empty or y.empty:
        return None, None
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    xpad = max((xmax - xmin) * pad_frac, 1.0)
    ypad = max((ymax - ymin) * pad_frac, 1.0)
    return Range1d(xmin - xpad, xmax + xpad), Range1d(ymin - ypad, ymax + ypad)


def maybe_sample_spatial(df: pd.DataFrame | None, enabled: bool) -> pd.DataFrame:
    if df is None or df.empty:
        return empty_df()
    if not enabled or len(df) <= MAX_LIVE_SPATIAL_POINTS:
        return df
    LOGGER.info("Downsampling spatial data from %s to %s rows.", len(df), MAX_LIVE_SPATIAL_POINTS)
    return df.sample(n=MAX_LIVE_SPATIAL_POINTS, random_state=42)


def indicator_card(value, label: str, fmt: str = "{:,.0f}", min_width: int = 220) -> pn.Column:
    display = "—" if value is None else fmt.format(value) if isinstance(value, (int, float, np.number)) else str(value)
    html_body = f"""
    <div style="text-align:center;height:100%;display:flex;flex-direction:column;justify-content:center;">
        <div style="font-size:clamp(11px,1.5vw,14px);color:#999;margin-bottom:8px;font-weight:500;">{html.escape(label)}</div>
        <div style="font-size:clamp(18px,4vw,32px);font-weight:bold;color:#333;">{html.escape(display)}</div>
    </div>
    """
    return flex_item(
        pn.pane.HTML(html_body, sizing_mode="stretch_both", styles={**CARD_STYLES, "height": "100%", "min-height": "100px", "box-sizing": "border-box"}),
        min_width=min_width,
        height=110,
    )


def qc_flag_status_card(value: int, label: str, percentage: float, color: str, min_width: int = 220) -> pn.Column:
    html_body = f"""
    <div style="background-color:{color};border-radius:8px;padding:20px;text-align:center;color:white;min-height:100px;height:100%;
                display:flex;flex-direction:column;justify-content:center;box-shadow:0 2px 8px rgba(0,0,0,.15);box-sizing:border-box;">
        <div style="font-size:13px;margin-bottom:8px;opacity:.95;font-weight:500;">{html.escape(label)}</div>
        <div style="font-size:32px;font-weight:bold;">{value:,}</div>
        <div style="font-size:13px;margin-top:8px;opacity:.90;">({percentage:.1f}%)</div>
    </div>
    """
    return flex_item(pn.pane.HTML(html_body, sizing_mode="stretch_both"), min_width=min_width, height=130)


# =============================================================================
# PLOT BUILDERS
# =============================================================================


def hist_plot_raw(df: pd.DataFrame | None, column: str, title: str, bins: int = 50, xlim: tuple[float, float] | None = None):
    if not has_cols(df, column):
        return None
    data = safe_numeric(df[column]).dropna()
    if xlim is not None:
        data = data[(data >= xlim[0]) & (data <= xlim[1])]
    if data.empty:
        return None
    return data.hvplot.hist(bins=bins, xlabel=column, ylabel="Number of Cells", color=ACCENT_COLOR, **plot_kwargs())


def scatter_plot_raw(df: pd.DataFrame | None, x: str, y: str):
    if not has_cols(df, x, y):
        return None
    plot_df = df.loc[:, [x, y]].apply(safe_numeric).dropna()
    if plot_df.empty:
        return None
    return plot_df.hvplot.scatter(x=x, y=y, xlabel=x, ylabel=y, color=ACCENT_COLOR, tools=PLOT_TOOLS, **plot_kwargs())


def metrics_jointplot_raw(df: pd.DataFrame | None, x: str, y: str, hue: str):
    if not has_cols(df, x, y, hue):
        return None
    plot_df = df.loc[:, [x, y, hue]].copy()
    for c in (x, y, hue):
        plot_df[c] = safe_numeric(plot_df[c])
    plot_df = plot_df.dropna()
    if plot_df.empty:
        return None
    return plot_df.hvplot.hexbin(
        x=x,
        y=y,
        C=hue,
        reduce_function=np.mean,
        clabel=f"Mean {hue}",
        gridsize=SPATIAL_PLOT_GRIDSIZE,
        min_count=1,
        cmap="viridis",
        colorbar=True,
        xlabel=x,
        ylabel=y,
        tools=PLOT_TOOLS,
        **plot_kwargs(),
    ).opts(toolbar="above", active_tools=["wheel_zoom"], responsive=True, data_aspect=4 / 3, hooks=[apply_4_3_aspect_hook]).clone()


@lru_cache(maxsize=16)
def sample_matplotlib_palette(name: str = "RdYlGn", n: int = 256) -> tuple[str, ...]:
    cmap = colormaps[name].resampled(n)
    return tuple(mcolors.to_hex(cmap(i)) for i in range(cmap.N))


def normalize_values_with_center(values: pd.Series, *, vmin: float, vcenter: float, vmax: float) -> pd.Series:
    s = pd.to_numeric(values, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    if not all(np.isfinite(v) for v in (vmin, vcenter, vmax)):
        return out
    if vmax <= vmin:
        out.loc[s.notna()] = 0.5
        return out
    lower, upper = s <= vcenter, s > vcenter
    out.loc[lower] = 0.5 * (s.loc[lower] - vmin) / (vcenter - vmin) if vcenter > vmin else 0.5
    out.loc[upper] = 0.5 + 0.5 * (s.loc[upper] - vcenter) / (vmax - vcenter) if vmax > vcenter else 0.5
    return out.clip(0, 1)


def fov_colorbar_title(metric: str) -> str:
    return f"{metric.capitalize()} transcripts/cell (FOV)"


def update_fov_scatter_colorbar_labels(plot, element):
    fig, data = plot.state, element.data
    if data is None or len(data) == 0 or not {"color_vmin", "color_vmax", "color_vcenter"}.issubset(data):
        return
    try:
        vmin = float(pd.to_numeric(pd.Series(data["color_vmin"]), errors="coerce").dropna().iloc[0])
        vmax = float(pd.to_numeric(pd.Series(data["color_vmax"]), errors="coerce").dropna().iloc[0])
        vcenter = float(pd.to_numeric(pd.Series(data["color_vcenter"]), errors="coerce").dropna().iloc[0])
    except Exception:
        return
    colorbars = fig.select(dict(type=ColorBar))
    if vmax <= vmin:
        ticks, code = [0.5], f'return "{vmin:.1f}";'
    else:
        lower_mid, upper_mid = vmin + 0.5 * (vcenter - vmin), vcenter + 0.5 * (vmax - vcenter)
        ticks = [0, 0.25, 0.5, 0.75, 1]
        code = f"""
        const t = Math.round(tick * 100) / 100;
        if (t === 0.00) return "{vmin:.1f}";
        if (t === 0.25) return "{lower_mid:.1f}";
        if (t === 0.50) return "{vcenter:.1f}";
        if (t === 0.75) return "{upper_mid:.1f}";
        if (t === 1.00) return "{vmax:.1f}";
        return "";
        """
    for cb in colorbars:
        cb.ticker = FixedTicker(ticks=ticks)
        cb.formatter = CustomJSTickFormatter(code=code)
        cb.title = fov_colorbar_title(state.qc_thresholds.fov_counts_metric)


def build_fov_scatter_plot(df: pd.DataFrame | None, ranges: tuple | None = None, frame_size: int = SPATIAL_FRAME_SIZE):
    """FOV map coloured by mean/median transcripts per cell (as used by the FOV QC rule); size = neg-probe proportion."""
    if df is None or df.empty:
        return None
    metrics = compute_fov_metrics(df)
    if metrics.empty or "x" not in metrics:
        return None

    fov_data = metrics.reset_index()
    fov_col = col(df, "fov")
    fov_data = fov_data.rename(columns={fov_col: "fov", "x": "spatial_fov_x", "y": "spatial_fov_y"})
    thr = state.qc_thresholds
    metric_col = f"{thr.fov_counts_metric}_counts"
    fov_data = fov_data.dropna(subset=["spatial_fov_x", "spatial_fov_y", metric_col])
    if fov_data.empty:
        return None

    if "negprobe_prop" in fov_data:
        fov_data["negprobe_prop"] = fov_data["negprobe_prop"].fillna(0)
    else:
        fov_data["negprobe_prop"] = 0.0
    for optional in ("unassigned_frac", "falsecode_rate"):
        if optional not in fov_data:
            fov_data[optional] = np.nan

    center = float(thr.fov_color_center) if thr.fov_color_center > 0 else float(fov_data[metric_col].median())
    vmin, vmax = center / 2, center * 3
    rmin, rmax = fov_data["negprobe_prop"].min(), fov_data["negprobe_prop"].max()
    rrng = rmax - rmin if rmax > rmin else 1.0
    fov_data["bubble_size"] = 10 + 10 * (fov_data["negprobe_prop"] - rmin) / rrng
    fov_data["color_vmin"] = vmin
    fov_data["color_vmax"] = vmax
    fov_data["color_vcenter"] = center
    fov_data["counts_twoslope"] = normalize_values_with_center(
        fov_data[metric_col].clip(vmin, vmax), vmin=vmin, vcenter=center, vmax=vmax
    )

    points = hv.Points(
        fov_data,
        kdims=["spatial_fov_x", "spatial_fov_y"],
        vdims=[
            "fov", "n_cells", "mean_counts", "median_counts", "negprobe_prop", "unassigned_frac", "falsecode_rate",
            "counts_twoslope", "bubble_size", "color_vmin", "color_vmax", "color_vcenter",
        ],
    )
    x_range, y_range = ranges if ranges is not None else compute_shared_spatial_ranges(df)
    if x_range is None:
        return None
    hooks = [update_fov_scatter_colorbar_labels, create_shared_range_hook(x_range, y_range)]
    return points.opts(
        color="counts_twoslope",
        marker="square",
        size=dim("bubble_size"),
        cmap=list(sample_matplotlib_palette("RdYlGn", 256)),
        clim=(0, 1),
        colorbar=True,
        colorbar_opts={"title": fov_colorbar_title(thr.fov_counts_metric)},
        alpha=1.0,
        line_color=None,
        xlabel="Mean FOV X Position (pixels)",
        ylabel="Mean FOV Y Position (pixels)",
        tools=spatial_tools("hover", "box_select", "lasso_select"),
        default_tools=[],
        toolbar="above",
        active_tools=["wheel_zoom"],
        framewise=True,
        **spatial_frame_opts(x_range, y_range, frame_size),
        title="FOV Spatial Plot",
        hooks=hooks,
    )


def build_spatial_plot(
    df: pd.DataFrame | None,
    color_by: str = DEFAULT_SPATIAL_COLOR_BY,
    sample: bool = False,
    ranges: tuple | None = None,
    frame_size: int = SPATIAL_FRAME_SIZE,
):
    if not has_cols(df, SPATIAL_X_COL, SPATIAL_Y_COL):
        return panel_message("No spatial data available.")
    if color_by not in df.columns:
        return panel_message(f"Column `{color_by}` is not available.")

    source_len = len(df)
    plot_df = maybe_sample_spatial(df, enabled=sample).loc[:, [SPATIAL_X_COL, SPATIAL_Y_COL, color_by]].copy()
    plot_df[SPATIAL_X_COL] = safe_numeric(plot_df[SPATIAL_X_COL])
    plot_df[SPATIAL_Y_COL] = safe_numeric(plot_df[SPATIAL_Y_COL])
    plot_df = plot_df.dropna(subset=[SPATIAL_X_COL, SPATIAL_Y_COL])
    if plot_df.empty:
        return panel_message("No usable spatial coordinates available.")

    sample_note = f" (sampled {len(plot_df):,} / {source_len:,} cells)" if sample and len(plot_df) < source_len else ""
    mode = classify_color_column(df[color_by])

    if mode == "numeric":
        plot_df[color_by] = safe_numeric(plot_df[color_by])
        plot_df = plot_df.dropna(subset=[color_by])
        if plot_df.empty:
            return panel_message(f"No usable numeric values in `{color_by}`.")
        main = plot_df.hvplot.hexbin(
            x=SPATIAL_X_COL,
            y=SPATIAL_Y_COL,
            C=color_by,
            reduce_function=np.mean,
            clabel=f"Mean {color_by}",
            gridsize=SPATIAL_PLOT_GRIDSIZE,
            min_count=1,
            cmap="viridis",
            colorbar=True,
            xlabel="X Position (pixels)",
            ylabel="Y Position (pixels)",
            title=f"Cell Spatial Plot — mean {color_by}{sample_note}",
            tools=spatial_tools("hover"),
            **plot_kwargs(),
        )
    else:
        cat = plot_df[color_by].astype("string").fillna("Missing")
        if cat.nunique() > MAX_SPATIAL_CATEGORIES:
            top = set(cat.value_counts().nlargest(MAX_SPATIAL_CATEGORIES - 1).index)
            cat = cat.where(cat.isin(top), "Other")
        categories = list(cat.dropna().unique())
        if not categories:
            return panel_message(f"No usable categorical values in `{color_by}`.")
        plot_df["_color_code"] = cat.map({name: i for i, name in enumerate(categories)}).astype(float)
        main = plot_df.hvplot.hexbin(
            x=SPATIAL_X_COL,
            y=SPATIAL_Y_COL,
            C="_color_code",
            reduce_function=majority_code,
            clabel=f"Majority {color_by}",
            gridsize=SPATIAL_PLOT_GRIDSIZE,
            min_count=1,
            cmap=SPATIAL_CATEGORY_COLORS[: len(categories)],
            colorbar=False,
            xlabel="X Position (pixels)",
            ylabel="Y Position (pixels)",
            title=f"Cell Spatial Plot — majority {color_by}{sample_note}",
            tools=spatial_tools("hover"),
            **plot_kwargs(),
        )

    x_range, y_range = ranges if ranges is not None else compute_shared_spatial_ranges(plot_df)
    return main.opts(
        toolbar="above",
        active_tools=["wheel_zoom"],
        default_tools=[],
        shared_axes=True,
        hooks=[create_shared_range_hook(x_range, y_range)],
        **spatial_frame_opts(x_range, y_range, frame_size),
    ).clone()


def plot_variance_explained_raw(df: pd.DataFrame | None):
    """Build raw variance-explained plot for the first available PCs."""
    if df is None or df.empty or "pca_variance_explained" not in df.attrs:
        return None

    variance = df.attrs.get("pca_variance_explained", np.array([]))
    if len(variance) < 1:
        return None

    n_components = min(5, len(variance))
    variance_n = variance[:n_components]
    cumsum_variance = np.cumsum(variance_n)

    plot_data = pd.DataFrame({
        "PC": [f"PC{i + 1}" for i in range(n_components)],
        "Variance %": variance_n * 100,
        "Cumulative %": cumsum_variance * 100,
    })

    return plot_data.hvplot.bar(
        x="PC",
        y="Variance %",
        color=ACCENT_COLOR,
        ylabel="Variance Explained (%)",
        xlabel="Principal Component",
        **plot_kwargs(),
    )



def marker_channel_sort_key(name: str) -> tuple[str, int, str]:
    name = str(name)
    prefix, marker = name.split(".", 1) if "." in name else ("", name)

    prefix_priority = {
        "Mean": 0,
        "Max": 1,
    }

    return (
        marker.lower(),
        prefix_priority.get(prefix, 99),
        name.lower(),
    )


def plot_pca_loadings_heatmap_raw(df: pd.DataFrame | None):
    """Build raw heatmap for the first available PC loadings."""
    if df is None or df.empty:
        return None

    loadings_df = df.attrs.get("pca_loadings")

    if loadings_df is None:
        pca_model = df.attrs.get("pca_model")
        if pca_model is None:
            return None

        marker_cols = get_marker_columns(df)
        if not marker_cols:
            return None

        loadings_df = pd.DataFrame(
        pca_model.components_.T,
        index=marker_cols,
        columns=[f"PC{i + 1} Loading" for i in range(pca_model.components_.shape[0])],
        )

    desired_cols = [f"PC{i} Loading" for i in range(1, 6)]
    cols = [c for c in desired_cols if c in loadings_df.columns]

    if not cols:
        return None

    ordered_markers = sorted(loadings_df.index.astype(str), key=marker_channel_sort_key)
    loadings_df = loadings_df.loc[ordered_markers, cols]

    component_order = [c.replace(" Loading", "") for c in cols]

    hmap_data = loadings_df.reset_index().melt(
        id_vars="index",
        var_name="Component",
        value_name="Loading",
    )

    hmap_data.columns = ["Marker", "Component", "Loading"]
    hmap_data["Component"] = hmap_data["Component"].str.replace(" Loading", "", regex=False)

    hmap = hv.HeatMap(
        hmap_data,
        kdims=[
        hv.Dimension("Marker", values=ordered_markers),
        hv.Dimension("Component", values=component_order),
        ],
        vdims=["Loading"],
    )

    xrotation = 90 if len(ordered_markers) > 20 else 60 if len(ordered_markers) > 12 else 45

    return hmap.opts(
        cmap="RdBu_r",
        colorbar=True,
        xlabel="Marker",
        xrotation=xrotation,
        ylabel="Principal Component",
        toolbar="above",
        responsive=True,
    )


def apply_square_frame_hook(plot, element):
    fig = plot.state
    fig.sizing_mode = "scale_width"
    fig.aspect_ratio = 1

def plot_pca_scatter_raw(df: pd.DataFrame | None):
    """Build raw PC1 vs PC2 scatter plot, coloured by cluster."""
    cluster_col = "cluster"

    if (
        df is None
        or df.empty
        or "PC1" not in df.columns
        or "PC2" not in df.columns
        or cluster_col not in df.columns
    ):
        return None

    plot_df = df.loc[:, ["PC1", "PC2", cluster_col]].copy()
    plot_df = plot_df.dropna()

    if plot_df.empty:
        return None

    plot_df["cluster_label"] = plot_df[cluster_col].astype(int).astype(str)

    return plot_df.hvplot.scatter(
        x="PC1",
        y="PC2",
        alpha=0.48,
        c="cluster_label",
        cmap=SPATIAL_CATEGORY_COLORS,
        xlabel="PC1",
        ylabel="PC2",
        tools=PLOT_TOOLS,
        legend="right",
        rasterize=False,
        **plot_kwargs(),
    ).opts(
        toolbar="above",
        active_tools=["wheel_zoom"],
        responsive=True,
        hooks=[apply_square_frame_hook],
    )


def build_spatial_plot_by_cluster(df: pd.DataFrame | None) -> object:
    """Build spatial plot coloured by majority cluster labels."""
    if df is None or df.empty:
        return panel_message("No cluster data available. Run clustering with the parameters at the top of this tab.")

    cluster_col = "cluster"

    if cluster_col not in df.columns:
        return panel_message("No cluster data available. Run clustering with the parameters at the top of this tab.")

    if not has_cols(df, SPATIAL_X_COL, SPATIAL_Y_COL):
        return panel_message("No spatial coordinates available.")

    plot_df = df.loc[:, [SPATIAL_X_COL, SPATIAL_Y_COL, cluster_col]].copy()
    plot_df = plot_df.dropna(subset=[cluster_col])

    if plot_df.empty:
        return panel_message("No clustered complete-case cells available for this FOV.")

    cluster_labels = safe_numeric(plot_df[cluster_col]).astype("Int64").astype(str)
    plot_df["cluster_label"] = pd.Categorical(cluster_labels)

    return build_spatial_plot(
        plot_df,
        color_by="cluster_label",
        sample=False,
        frame_size=SPATIAL_SINGLE_FRAME_SIZE,
    )

def fov_level_flags(df: pd.DataFrame | None) -> pd.DataFrame:
    """One row per FOV with the FOV-level QC flag columns."""
    keys = fov_group_cols(df)
    cols = [c for c, _, _ in FOV_QC_CHECKS if c in df.columns] + (["qc_flagged_fov"] if "qc_flagged_fov" in df.columns else [])
    if not keys or not cols:
        return empty_df()
    return df[keys + cols].groupby(keys, dropna=False).max().fillna(0)


def compute_fov_cell_qc_flags(df: pd.DataFrame | None) -> dict[str, int]:
    result = {"flagged_fovs": 0, "warned_fovs": 0, "total_fovs": 0, "flagged_cells": 0, "total_cells": 0}
    if df is None or df.empty:
        return result
    fov_flags = fov_level_flags(df)
    if not fov_flags.empty:
        result["total_fovs"] = len(fov_flags)
        if "qc_flagged_fov" in fov_flags:
            result["flagged_fovs"] = int(fov_flags["qc_flagged_fov"].sum())
        warn_cols = [c for c, _, sev in FOV_QC_CHECKS if sev == "warn" and c in fov_flags]
        if warn_cols:
            result["warned_fovs"] = int(fov_flags[warn_cols].max(axis=1).sum())
    if "qc_flagged_cell" in df.columns:
        result["total_cells"] = len(df)
        result["flagged_cells"] = int(safe_numeric(df["qc_flagged_cell"]).fillna(0).sum())
    return result


def get_qc_flag_color(ratio: float, flag_type: str) -> str:
    limits = (0.2, 0.5) if flag_type == "fov" else (0.1, 0.3)
    return "#22c55e" if ratio < limits[0] else "#f97316" if ratio < limits[1] else "#ef4444"


def create_qc_flag_status_display(df: pd.DataFrame | None):
    flags = compute_fov_cell_qc_flags(df)
    total_fovs = flags["total_fovs"]
    fov_ratio = flags["flagged_fovs"] / total_fovs if total_fovs else 0
    warn_ratio = flags["warned_fovs"] / total_fovs if total_fovs else 0
    cell_ratio = flags["flagged_cells"] / flags["total_cells"] if flags["total_cells"] else 0
    return responsive_flexbox(
        qc_flag_status_card(flags["flagged_fovs"], "Failed FOVs", fov_ratio * 100, get_qc_flag_color(fov_ratio, "fov")),
        qc_flag_status_card(
            flags["warned_fovs"], "FOVs with warnings", warn_ratio * 100,
            "#22c55e" if warn_ratio == 0 else "#f59e0b",
        ),
        qc_flag_status_card(flags["flagged_cells"], "Flagged Cells", cell_ratio * 100, get_qc_flag_color(cell_ratio, "cell")),
    )


def create_qc_flag_cards(df: pd.DataFrame | None):
    return create_qc_flag_status_display(df)


def format_threshold(value: float) -> str:
    return f"{value:g}"


def format_rule(rule: str, value: float) -> str:
    return f"{rule} {format_threshold(value)}" if check_enabled(value) else "off"


def build_qc_checks_table(df: pd.DataFrame | None, thr: QCThresholds) -> pn.viewable.Viewable:
    """Table of every QC check: rule, threshold used, and how many cells/FOVs it flagged."""
    if df is None or df.empty:
        return panel_message("No data available.")
    thresholds = {
        "qc_cell_low_counts": ("nCount_RNA <", thr.cell_min_counts),
        "qc_cell_high_negprobe": ("neg / (RNA + neg) >", thr.cell_max_prop_negative),
        "qc_cell_low_complexity": ("nCount / nFeature ≤", thr.cell_min_complexity),
        "qc_cell_area_outlier": ("log area high outlier, one-sided Grubbs' test per slide, α =", thr.cell_area_grubbs_alpha),
        "qc_fov_low_counts": (f"{thr.fov_counts_metric} nCount_RNA per cell <", thr.fov_min_counts),
        "qc_fov_low_relative": ("log10 mean counts/cell < slide mean − z·SD, z =", thr.fov_relative_z),
        "qc_fov_high_unassigned": ("unassigned transcript fraction >", thr.fov_max_unassigned),
        "qc_fov_high_falsecode": ("false-code rate > slide median ×", thr.fov_falsecode_fold),
    }
    skipped = " ".join(state.qc_notes)
    rows = []
    n_cells = len(df)
    for c, label in CELL_QC_CHECKS:
        rule, value = thresholds[c]
        n = int(safe_numeric(df[c]).sum()) if c in df.columns else 0
        rows.append(("Cell", "Fail", label, format_rule(rule, value), n, n_cells))
    fov_flags = fov_level_flags(df)
    n_fovs = len(fov_flags)
    for c, label, sev in FOV_QC_CHECKS:
        rule, value = thresholds[c]
        n = int(fov_flags[c].sum()) if c in fov_flags else 0
        rows.append(("FOV", sev.capitalize(), label, format_rule(rule, value), n, n_fovs))

    def row_html(level, sev, label, rule, n, total) -> str:
        pct = f"{100 * n / total:.1f}%" if total else "—"
        return (
            f"<tr><td>{level}</td><td>{sev}</td><td>{html.escape(label)}</td>"
            f"<td><code>{html.escape(rule)}</code></td><td style='text-align:right'>{n:,}</td>"
            f"<td style='text-align:right'>{pct}</td></tr>"
        )

    table = (
        "<table class='spot-qc-table'><thead><tr><th>Level</th><th>Severity</th><th>Check</th><th>Rule</th>"
        "<th style='text-align:right'>Flagged</th><th style='text-align:right'>%</th></tr></thead><tbody>"
        + "".join(row_html(*r) for r in rows)
        + "</tbody></table>"
    )
    style = (
        "<style>.spot-qc-table{border-collapse:collapse;width:100%;font-size:13px}"
        ".spot-qc-table th,.spot-qc-table td{padding:4px 8px;border-bottom:1px solid #e5e7eb;text-align:left}"
        ".spot-qc-table th{color:#6b7280;font-weight:600}</style>"
    )
    return pn.Column(
        pn.pane.HTML(style + table, sizing_mode="stretch_width", styles=CARD_STYLES),
        pn.pane.Markdown(
            "Cells failing any cell-level check are flagged. FOVs failing a *Fail* check are flagged; "
            "*Warn* checks are reported only."
            + (f"\n\n**Note:** {skipped}" if skipped else ""),
            sizing_mode="stretch_width",
        ),
        sizing_mode="stretch_width",
    )


def build_run_info(df: pd.DataFrame | None, filename: str, thr: QCThresholds, detected_panel: str, notes: list[str]):
    """Header card identifying the run and the QC preset used."""
    if df is None or df.empty:
        return panel_message("No dataset loaded.")
    items = [("File", filename)]
    for label, key in RUN_INFO_FIELDS:
        value = first_value(df, key)
        if key == "slide" and n_slides(df) > 1:
            value = ", ".join(map(str, sorted(df[col(df, "slide")].dropna().astype(str).str.strip().unique())))
        items.append((label, value or "—"))
    fov_col = col(df, "fov")
    n_fovs = len(compute_fov_metrics(df)) if fov_col else 0
    items.append(("Cells / FOVs", f"{len(df):,} / {n_fovs:,}"))
    is_custom = asdict(thr) != asdict(QC_PRESETS.get(thr.preset, thr))
    preset_desc = f"{thr.preset}{' (custom thresholds)' if is_custom else ''}"
    if thr.preset != detected_panel:
        preset_desc += f" — detected panel: {detected_panel}"
    items.append(("QC preset", f"{preset_desc}. {QC_PRESET_NOTES.get(thr.preset, '')}"))
    if has_analysis_results(df):
        a = df.attrs
        analysis = (f"{a.get('cluster_algorithm', 'MiniBatchKMeans')}, {a.get('kmeans_n_clusters')} clusters "
                    f"(see the {TAB_IF_PHENOTYPES} tab)")
    else:
        analysis = f"Not run (optional; reports only include the {TAB_IF_PHENOTYPES} tab when it is)"
    items.append(("IF phenotypes", analysis))
    items.append(("Report generated", f"{datetime.now():%Y-%m-%d %H:%M} with SPOT {__version__}"))

    rows = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in items
    )
    style = (
        "<style>.spot-run-info{border-collapse:collapse;font-size:13px;width:100%}"
        ".spot-run-info th{color:#6b7280;font-weight:600;text-align:left;padding:3px 12px 3px 0;white-space:nowrap;vertical-align:top}"
        ".spot-run-info td{padding:3px 0}</style>"
    )
    parts = [pn.pane.HTML(style + f"<table class='spot-run-info'>{rows}</table>", sizing_mode="stretch_width", styles=CARD_STYLES)]
    multi_slide = [n for n in notes if "slides" in n]
    if multi_slide:
        parts.append(pn.pane.Alert(multi_slide[0], alert_type="warning", sizing_mode="stretch_width"))
    return pn.Column(*parts, sizing_mode="stretch_width")


def create_indicators(stats: dict[str, float | int | None]):
    if not stats:
        return panel_message("No data available.")
    return responsive_flexbox(
        indicator_card(stats.get("cell_count"), "Total Cells"),
        indicator_card(stats.get("median_rna"), "Med. Transcripts/Cell"),
        indicator_card(stats.get("med_features"), "Med. Genes/Cell"),
        indicator_card(stats.get("avg_area"), "Avg. Cell Area (µm²)", "{:,.1f}"),
    )


def build_empty_tabulator() -> pn.widgets.Tabulator:
    return pn.widgets.Tabulator(empty_df(), sizing_mode="stretch_width", pagination="local", page_size=TABLE_PAGE_SIZE)


def build_qc_metrics_table(df: pd.DataFrame | None) -> pn.widgets.Tabulator:
    summary = compute_fov_summary(df)
    if summary.empty or "fov" not in summary.columns:
        return build_empty_tabulator()
    return pn.widgets.Tabulator(
        summary.drop_duplicates().set_index("fov").sort_index(),
        sizing_mode="stretch_width",
        pagination="local",
        page_size=TABLE_PAGE_SIZE,
    )


def create_status_pane(message: str, level: str):
    return pn.Spacer(height=0) if not message else pn.pane.Alert(message, alert_type=level, sizing_mode="stretch_width")


def build_boxed_histogram(df, column, title, *, bins=50, xlim=None, min_height=PLOT_MIN_HEIGHT):
    plot = hist_plot_raw(df, column, title, bins=bins, xlim=xlim)
    return panel_message(f"No {title.lower() or column} data available.") if plot is None else plot_box(plot, min_height=min_height, title=title)


def build_boxed_scatter(df, x, y, title, *, min_height=PLOT_MIN_HEIGHT):
    plot = scatter_plot_raw(df, x, y)
    return panel_message("No comparison data available.") if plot is None else plot_box(plot, min_height=min_height, title=title)


def build_boxed_metrics_plot(df, x, y, hue, title, *, min_height=PLOT_TALL_MIN_HEIGHT):
    plot = metrics_jointplot_raw(df, x, y, hue)
    return panel_message("No metrics data available.") if plot is None else plot_box(plot, min_height=min_height, max_width=800, title=title)


def build_boxed_spatial_cluster_plot(df: pd.DataFrame | None):
    plot = build_spatial_plot_by_cluster(df)

    if isinstance(plot, pn.viewable.Viewable):
        return plot

    return fixed_plot_box(plot, title="Spatial Cluster Map")


def build_linked_spatial_views(df: pd.DataFrame | None, color_by: str, *, report_mode: bool):
    if df is None or df.empty:
        return panel_message("No spatial data available.")
    # Both plots share the same ranges (linked pan/zoom) and the same fixed, undistorted frame.
    ranges = compute_shared_spatial_ranges(df)
    if ranges[0] is None:
        return panel_message("No spatial data available.")
    fov_plot = build_fov_scatter_plot(df, ranges=ranges)
    spatial = build_spatial_plot(df, color_by=color_by, sample=not report_mode, ranges=ranges)
    if fov_plot is None or spatial is None:
        return panel_message("No spatial data available.")
    spatial_box = spatial if isinstance(spatial, pn.viewable.Viewable) else fixed_plot_box(spatial)
    return responsive_flexbox(fixed_plot_box(fov_plot), spatial_box, gap=FLEX_GAP_WIDE)


def hex_to_rgb(color: str) -> np.ndarray:
    return np.array(mcolors.to_rgb(color), dtype=np.float32)


def composite_channels(grids: dict[str, np.ndarray], channels: list[dict]) -> np.ndarray:
    """Additive blend of the visible channels in their colours, clipped to [0, 1]."""
    shape = next(iter(grids.values())).shape
    rgb = np.zeros((*shape, 3), dtype=np.float32)
    for ch in channels:
        if ch["visible"] and ch["name"] in grids and ch["gain"] > 0:
            rgb += np.clip(grids[ch["name"]] * ch["gain"], 0, 1)[..., None] * hex_to_rgb(ch["color"])
    return np.clip(rgb, 0, 1)


def channel_legend(channels: list[dict], grids: dict) -> pn.pane.HTML:
    chips = []
    for c in channels:
        if not (c["visible"] and c["name"] in grids and c["gain"] > 0):
            continue
        swatch = (
            f"<span style='width:14px;height:14px;border-radius:3px;background:{html.escape(c['color'])};"
            "box-shadow:0 0 0 1px rgba(0,0,0,.25)'></span>"
        )
        gain = "" if c["gain"] == 1 else f" <span style='color:#999'>×{c['gain']:g}</span>"
        chips.append(
            "<span style='display:inline-flex;align-items:center;gap:6px;margin:0 14px 4px 0'>"
            f"{swatch}{html.escape(channel_label(c['name']))}{gain}</span>"
        )
    body = "".join(chips) or "No channels selected."
    return pn.pane.HTML(f"<div style='font-size:13px'>{body}</div>", sizing_mode="stretch_width")


def image_frame_size(width: float, height: float, longest: int = IMAGE_QC_FRAME_SIZE) -> tuple[int, int]:
    """Frame (plot area) size in screen pixels with exactly the data's width:height ratio."""
    if width <= 0 or height <= 0:
        return longest, longest
    if width >= height:
        return longest, max(1, round(longest * height / width))
    return max(1, round(longest * width / height)), longest


def build_image_qc_composite(
    data_revision: int, fov: str, channels: list[dict], resolution: int, *, report_mode: bool = False
) -> pn.viewable.Viewable:
    """Single pseudo-multiplex-IF image of all marker channels."""
    data = cached_channel_grids(data_revision, fov, int(resolution))
    if data is None:
        return panel_message("No marker intensity (`Mean.*`) or spatial coordinate columns available.")
    grids = data["grids"]
    channels = [c for c in channels if c["name"] in grids] or default_channel_settings(list(grids))
    rgb = composite_channels(grids, channels)
    x0, y0, x1, y1 = data["bounds"]
    # Fixed frame size in the data's exact width:height ratio, so one data unit is the same number
    # of screen pixels in x and y (no stretching). Bokeh's figure-level aspect_ratio would include
    # axes and toolbar, and match_aspect has no effect with the fixed ranges HoloViews sets.
    frame_w, frame_h = image_frame_size(x1 - x0, y1 - y0)
    image = hv.RGB(np.flipud(rgb), bounds=(x0, y0, x1, y1)).opts(
        xlabel="X Position (pixels)",
        ylabel="Y Position (pixels)",
        tools=["pan", "wheel_zoom", BoxZoomTool(match_aspect=True), "reset", "save"],
        default_tools=[],
        active_tools=["wheel_zoom"],
        toolbar="above",
        bgcolor="black",
        frame_width=frame_w,
        frame_height=frame_h,
        responsive=False,
    )
    hidden = [channel_label(c["name"]) for c in channels if not c["visible"] or c["gain"] <= 0]
    channels_hint = (
        "Colours, brightness and visibility can be changed in the live app "
        f"(**{TAB_PSEUDO_IF} → Channels** in its sidebar)."
        if report_mode
        else f"Change colours, brightness and visibility under **{TAB_PSEUDO_IF} → Channels** in the sidebar."
    )
    note = pn.pane.Markdown(
        f"Pseudo-image rebuilt from per-cell **mean** channel intensities at {data['n_cells']:,} cell centroids, "
        f"not the raw image. Each channel is scaled to the {IMAGE_QC_PERCENTILES[0]:g}–{IMAGE_QC_PERCENTILES[1]:g}th "
        "percentile of its cell intensities."
        + (f" Hidden channels: {', '.join(hidden)}." if hidden else "")
        + f" {channels_hint}",
        sizing_mode="stretch_width",
        styles={"color": "#6b7280", "font-size": "12px"},
    )
    return pn.Column(
        channel_legend(channels, grids),
        pn.pane.HoloViews(image, sizing_mode="fixed", linked_axes=False, margin=0),
        note,
        sizing_mode="stretch_width",
    )


def build_boxed_variance_explained_plot(df: pd.DataFrame | None):
    plot = plot_variance_explained_raw(df)

    if plot is None:
        return panel_message("No PCA variance data available. Run clustering with the parameters at the top of this tab.")

    return plot_box(
        plot,
        title="",
        min_height=PLOT_MIN_HEIGHT,
        min_width=PLOT_PANEL_MIN_WIDTH,
    )

def build_boxed_pca_loadings_heatmap(df: pd.DataFrame | None):
    plot = plot_pca_loadings_heatmap_raw(df)

    if plot is None:
        return panel_message("No PCA loading data available. Run clustering with the parameters at the top of this tab.")

    n_markers = 0
    loadings_df = df.attrs.get("pca_loadings") if df is not None else None
    if loadings_df is not None:
        n_markers = len(loadings_df)

    return plot_box(
        plot,
        title="",
        min_height=max(PLOT_MIN_HEIGHT, 160 + n_markers * 14),
        min_width=PLOT_PANEL_MIN_WIDTH,
        max_width=800,
    )

def build_boxed_pca_scatter(df: pd.DataFrame | None):
    plot = plot_pca_scatter_raw(df)

    if plot is None:
        return panel_message("No valid complete-case PCA/cluster data available. Run clustering with the parameters at the top of this tab.")

    return plot_box(
        plot,
        title="",
        min_height=PLOT_MIN_HEIGHT,
        max_width=800,
        aspect_ratio=1
    )

def make_component_bindings(report_mode: bool = False) -> dict[str, object]:
    """Create reactive bindings for all UI components.

    Args:
        report_mode: If True, creates static bindings for HTML export.

    Returns:
        Dictionary mapping view names to bound components.
    """
    return {
        "status_pane": pn.bind(create_status_pane, state.param.status_message,
            state.param.status_level),
        "run_info": pn.bind(
            lambda _rev, filename: build_run_info(
                state.data, filename, state.qc_thresholds, state.detected_panel, state.qc_notes
            ),
            state.param.data_revision, state.param.filename,
        ),
        "qc_checks": pn.bind(lambda df: build_qc_checks_table(df, state.qc_thresholds), filtered_df),
        "indicators": pn.bind(create_indicators, cell_stats),
        "qc_flag_cards": pn.bind(create_qc_flag_cards, filtered_df),
        "linked_spatial_views": pn.bind(build_linked_spatial_views, filtered_df,
            color_by_select, report_mode=report_mode),
        "qc_metrics_tbl": pn.bind(build_qc_metrics_table, filtered_df),
        "negprobes_hist": pn.bind(build_boxed_histogram, filtered_df,
            "nCount_negprobes", ""),
        "rna_vs_negprobes": pn.bind(build_boxed_scatter, filtered_df,
            "nCount_RNA", "nCount_negprobes", ""),
        "metrics_jointplot": pn.bind(build_boxed_metrics_plot, filtered_df,
            "nCount_RNA", "nFeature_RNA", "Area.um2", ""),
        "rna_hist": pn.bind(build_boxed_histogram, filtered_df, "nCount_RNA", ""),
        "feature_hist": pn.bind(build_boxed_histogram, filtered_df, "nFeature_RNA", ""),
        "area_hist": pn.bind(build_boxed_histogram, filtered_df, "Area.um2", ""),
        "image_qc_spatial": pn.bind(build_image_qc_composite, state.param.data_revision, fov_select,
            image_settings.param.channels, image_resolution_select, report_mode=report_mode),
        "variance_explained_plot": pn.bind(build_boxed_variance_explained_plot, filtered_df),
        "pca_loadings_heatmap": pn.bind(build_boxed_pca_loadings_heatmap, filtered_df),
        "pca_scatter": pn.bind(build_boxed_pca_scatter, filtered_df),
        "spatial_clusters": pn.bind(build_boxed_spatial_cluster_plot, filtered_df),
        "analysis_run_summary": pn.bind(lambda _rev: analysis_run_summary(state.data), state.param.data_revision),
    }


# =============================================================================
# TAB LAYOUTS
# =============================================================================


def build_summary_tab(views: Mapping[str, object]) -> pn.Column:
    # Run Information sits left of QC Checks when there is room, and above it when the
    # window is too narrow and the row wraps.
    checks_and_info = responsive_flexbox(
        flex_item(pn.pane.Markdown("### Run Information"), views["run_info"], min_width=380, grow=2),
        flex_item(pn.pane.Markdown("### QC Checks"), views["qc_checks"], min_width=600, grow=3),
        gap=FLEX_GAP_WIDE,
    )
    return pn.Column(
        pn.pane.Markdown("### Key QC Metrics"),
        views["indicators"],
        views["qc_flag_cards"],
        pn.pane.Markdown("### Spatial Sample Plots"),
        views["linked_spatial_views"],
        checks_and_info,
        sizing_mode="stretch_both",
        styles={"overflow-y": "auto"},
    )


def build_qc_metrics_tab(views: Mapping[str, object]) -> pn.Column:
    return pn.Column(
        pn.pane.Markdown("### Cell Metrics"),
        responsive_flexbox(
        flex_item(views["metrics_jointplot"], min_width=PLOT_PANEL_MIN_WIDTH),
        responsive_flexbox(
            flex_item(views["area_hist"], min_width=120),
            flex_item(views["rna_hist"], min_width=120),
            flex_item(views["feature_hist"], min_width=120),
            gap=FLEX_GAP_DEFAULT),
        gap=FLEX_GAP_WIDE,
        ),
        pn.pane.Markdown("### Negative Probes"),
        responsive_flexbox(
        flex_item(views["negprobes_hist"], min_width=300),
        flex_item(views["rna_vs_negprobes"], min_width=300),
        gap=FLEX_GAP_WIDE,
        ),
        pn.pane.Markdown("### FOV-level Metrics Table"),
        responsive_flexbox(flex_item(views["qc_metrics_tbl"], min_width=800), gap=FLEX_GAP_WIDE),
        sizing_mode="stretch_both",
        styles={"overflow-y": "auto"},
    )


def build_pseudo_if_tab(views: Mapping[str, object]) -> pn.Column:
    return pn.Column(
        pn.pane.Markdown("### Pseudo-IF Composite of the Morphology Markers"),
        views["image_qc_spatial"],
        sizing_mode="stretch_both",
        styles={"overflow-y": "auto"},
    )


def analysis_run_summary(df: pd.DataFrame | None) -> pn.viewable.Viewable:
    """One line recording how the clusters shown were produced (kept in static reports)."""
    if not has_analysis_results(df):
        return pn.Spacer(height=0)
    a = df.attrs
    used, excluded = a.get("n_complete_case_cells"), a.get("n_excluded_incomplete_cells")
    cells = f" Cells used: {used:,}; excluded (missing marker values): {excluded:,}." if used is not None else ""
    return pn.pane.Markdown(
        f"**Clustering run:** {a.get('cluster_algorithm', 'MiniBatchKMeans')} with "
        f"`n_clusters={a.get('kmeans_n_clusters')}`, `batch_size={a.get('kmeans_batch_size', 0):,}`, "
        f"`max_iter={a.get('kmeans_max_iter')}`, best of `n_init={a.get('kmeans_n_init', 1)}` runs.{cells}",
        sizing_mode="stretch_width",
    )


def build_if_phenotypes_tab(views: Mapping[str, object], report_mode: bool = False) -> pn.Column:
    # Controls only in the live app: a static report cannot run anything.
    controls = [] if report_mode else [clustering_card, clustering_status_pane]
    return pn.Column(
        pn.pane.Markdown("### IF Phenotypes: PCA &amp; Clustering of Marker Intensities"),
        pn.pane.Alert(
            "**Exploratory only.** Clusters are computed from the per-cell mean intensity of the immunofluorescence "
            "(morphology-marker) channels (`Mean.*` columns), not from gene expression: they are marker-defined "
            "phenotypes, **not transcriptomic cell types**. "
            "Intensities are log1p-transformed and standardised before PCA and MiniBatchKMeans; the number of "
            "clusters is user-chosen. Cells with missing marker values are excluded.",
            alert_type="warning",
            sizing_mode="stretch_width",
        ),
        *controls,
        views["analysis_run_summary"],
        pn.pane.Markdown("#### Principal Component Analysis"),
        responsive_flexbox(
        flex_item(
            pn.Column(
            views["variance_explained_plot"],
            views["pca_loadings_heatmap"],
            sizing_mode="stretch_width",
            styles={
                "gap": FLEX_GAP_DEFAULT,
                "display": "flex",
                "flex-direction": "column",
                "width": "100%",
            },
            ),
            min_width=PLOT_PANEL_MIN_WIDTH,
            grow=1,
            allow_shrink_below_min=True,
        ),
        flex_item(
            views["pca_scatter"],
            min_width=PLOT_PANEL_MIN_WIDTH,
            grow=1,
            allow_shrink_below_min=True,
        ),
        gap=FLEX_GAP_WIDE,
        ),
        pn.pane.Markdown("#### Cluster Distribution in Spatial Coordinates"),
        responsive_flexbox(
        flex_item(
            views["spatial_clusters"],
            min_width=PLOT_PANEL_MIN_WIDTH,
        ),
        gap=FLEX_GAP_WIDE,
        ),
        sizing_mode="stretch_both",
        styles={"overflow-y": "auto"},
    )


def create_tabs(views: Mapping[str, object], report_mode: bool = False) -> pn.Tabs:
    tabs = [
        (TAB_SUMMARY, build_summary_tab(views)),
        (TAB_QC_METRICS, build_qc_metrics_tab(views)),
        (TAB_PSEUDO_IF, build_pseudo_if_tab(views)),
    ]
    # Static reports only include the analysis tab when clustering was actually run
    # (the Run Information table says so when it was not).
    if not report_mode or has_analysis_results(state.data):
        tabs.append((TAB_IF_PHENOTYPES, build_if_phenotypes_tab(views, report_mode=report_mode)))
    return pn.Tabs(
        *tabs,
        dynamic=False,
        styles=CARD_STYLES,
        sizing_mode="stretch_both",
        margin=10,
    )


# =============================================================================
# APP INITIALISATION
# =============================================================================


def loaded_filename_pane():
    return pn.bind(lambda filename: pn.pane.Markdown(f"**Loaded:** {filename}", styles={"color": "gray", "font-size": "12px"}), state.param.filename)


def pending_filename_pane():
    return pn.bind(
        lambda filename: pn.pane.Markdown(f"**Selected:** {filename}", styles={"color": "#555", "font-size": "12px"}) if filename else pn.Spacer(height=0),
        state.param.pending_filename,
    )


def title_pane():
    return pn.bind(lambda filename: pn.pane.Markdown(f"## Loaded Object: {filename}"), state.param.filename)


def logo_data_uri() -> str | None:
    """The logo as a data URI, so static reports stay a single self-contained file."""
    try:
        return "data:image/svg+xml;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    except OSError:
        LOGGER.warning("Logo not found at %s; header shown without it.", LOGO_PATH)
        return None


def brand_header(report_mode: bool) -> pn.pane.HTML:
    """Logo, 'SPOT' with the full name underneath, and a LIVE / STATIC REPORT badge."""
    logo = logo_data_uri()
    logo_html = f"<img src='{logo}' alt='' style='height:44px;width:44px;display:block'>" if logo else ""
    badge = "STATIC REPORT" if report_mode else "LIVE"
    return pn.pane.HTML(
        f"""
        <div style="display:flex;align-items:center;gap:12px;color:{BRAND_NAVY}">
          <a href="{SITE_URL}" target="_blank" rel="noopener"
             style="display:flex;align-items:center;gap:10px;color:inherit;text-decoration:none">
            {logo_html}
            <span style="display:flex;flex-direction:column;line-height:1">
              <span style="font-size:28px;font-weight:800;letter-spacing:0.02em">{APP_NAME}</span>
              <span style="font-size:12.5px;font-weight:500;margin-top:3px">{APP_SUBTITLE}</span>
            </span>
          </a>
          <span style="background:{BRAND_NAVY};color:{BRAND_YELLOW};font-size:11px;font-weight:700;
                       letter-spacing:0.06em;padding:3px 9px;border-radius:999px;align-self:center">{badge}</span>
        </div>
        """,
        margin=(4, 0),
    )


# The template's own title links are replaced by brand_header; the burger icon is
# redrawn in navy because the default white one is hard to see on the yellow header.
HEADER_CSS = f"""
#header .app-header {{ display: none; }}
#header.navbar {{
  --bs-navbar-toggler-icon-bg: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 30 30'%3E%3Cpath stroke='%23{BRAND_NAVY[1:]}' stroke-width='2' stroke-linecap='round' d='M4 7h22M4 15h22M4 23h22'/%3E%3C/svg%3E");
}}
"""


def styled_template(report_mode: bool, **kwargs) -> pn.template.BootstrapTemplate:
    template = pn.template.BootstrapTemplate(
        title=f"{APP_NAME} — {APP_SUBTITLE}",  # browser tab title; the visible header is brand_header
        header=[brand_header(report_mode)],
        header_background=BRAND_YELLOW,
        header_color=BRAND_NAVY,
        # The spinner shows when the live app is computing; a static report never is, so it has none.
        busy_indicator=None if report_mode else pn.indicators.LoadingSpinner(
            width=20, height=20, color="dark", bgcolor="dark"
        ),
        # A local file path: Panel embeds it, so static reports keep the icon too.
        **({"favicon": str(LOGO_PATH)} if LOGO_PATH.is_file() else {}),
        **kwargs,
    )
    template.config.raw_css.append(HEADER_CSS)
    return template


def create_template(report_mode: bool = False) -> pn.template.BootstrapTemplate:
    """Create the main Panel BootstrapTemplate for the application.

    Args:
        report_mode: If True, creates a static template for HTML export.

    Returns:
        Configured BootstrapTemplate instance.
    """
    views = make_component_bindings(report_mode=report_mode)
    tabs = create_tabs(views, report_mode=report_mode)

    main = [pn.Column(title_pane(), tabs, sizing_mode="stretch_both")]
    if report_mode:
        return styled_template(report_mode=True, main=main)

    sidebar_items = [
        pn.pane.Markdown("### Load Data"),
        pn.pane.Markdown("Upload one `.csv` file (large files supported):"),
        file_dropper,
        pending_filename_pane(),
        load_button,
        loaded_filename_pane(),
        views["status_pane"],
        pn.pane.Markdown(f"### {TAB_SUMMARY}"),
        pn.Card(
            fov_select,
            pn.pane.Markdown(
                "The FOV filter applies to every tab.",
                styles={"color": "#6b7280", "font-size": "12px"},
                margin=(0, 10),
            ),
            color_by_select,
            title="Filters",
            collapsed=True,
            sizing_mode="stretch_width",
        ),
        pn.Card(
            pn.pane.Markdown(
                "The preset is chosen from the `Panel` column on load. Edit values and click **Apply** to recompute flags."
            ),
            qc_preset_select,
            *qc_threshold_inputs.values(),
            apply_qc_button,
            title="QC Thresholds",
            collapsed=True,
            sizing_mode="stretch_width",
        ),
        pn.pane.Markdown(f"### {TAB_PSEUDO_IF}"),
        pn.Card(
            pn.pane.Markdown(
                "Colour, brightness and visibility of each channel in the composite. Changes apply immediately."
            ),
            image_resolution_select,
            image_channel_controls,
            reset_channels_button,
            title="Channels",
            collapsed=True,
            sizing_mode="stretch_width",
        ),
        pn.pane.Markdown("### Export"),
        export_html_button,
        export_csv_button,
    ]

    return styled_template(report_mode=False, sidebar=sidebar_items, collapsed_sidebar=True, main=main)


# =============================================================================
# EXPORT FUNCTIONS
# =============================================================================


def output_label() -> str:
    """File-name-safe label for exports: the run/tissue name, falling back to the input file name."""
    label = first_value(state.data, "run_name") or Path(str(state.filename)).stem
    return re.sub(r"[^A-Za-z0-9.-]+", "_", label).strip("_.") or "dataset"


def report_dir() -> Path:
    """Folder exports are saved to: the --output-dir given to `popidd-spot`, else the current dataset's folder."""
    override = os.environ.get(OUTPUT_DIR_ENV)
    return Path(override).expanduser() if override else Path(state.report_dir)


def default_report_path() -> Path:
    return report_dir() / f"{REPORT_PREFIX}{output_label()}.html"


def default_data_path() -> Path:
    return report_dir() / f"{DATA_PREFIX}{output_label()}.csv"


def save_as_html(filename: str | os.PathLike | None = None) -> Path:
    """Save the current dashboard as a static HTML file (default: <report folder>/SPOTqc-report_<run name>.html)."""
    output = Path(filename) if filename is not None else default_report_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    report_template = create_template(report_mode=True)
    try:
        report_template.save(str(output), resources="cdn", title=f"{APP_NAME} report — {output_label()}")
    finally:
        report_doc = report_template._documents[-1] if report_template._documents else None
        if report_doc is not None:
            session_context = SimpleNamespace(_document=report_doc)
            for obj, _ in report_template._render_items.values():
                if report_doc in getattr(obj, "_documents", {}):
                    with suppress(KeyError):
                        obj._server_destroy(session_context)
            with suppress(KeyError):
                report_template._server_destroy(session_context)
    LOGGER.info("Dashboard saved to %s", output)
    return output


def save_data_as_csv(filename: str | os.PathLike | None = None) -> Path:
    """Save the current dataset, including QC flag (and any clustering) columns, as a CSV file.

    Args:
        filename: Optional output path. Defaults to <report folder>/SPOTqc-data_<run name>.csv.

    Returns:
        The Path where the data was saved.
    """
    output = Path(filename) if filename is not None else default_data_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    df = get_source_data()
    if df is not None and not df.empty:
        df.to_csv(output, index=False)
        LOGGER.info("Data saved to %s", output)
        set_status(f"Data exported to `{output}`", "success")
    else:
        LOGGER.warning("No data to export")
        set_status("No data to export", "warning")
    return output


def browser_download(path: Path, mime_type: str) -> None:
    """In the browser, hand a file from Pyodide's in-memory file system to the user as a download."""
    import js  # Pyodide's bridge to the page; only exists in the browser
    from pyodide.ffi import create_once_callable, to_js

    blob = js.Blob.new(to_js([path.read_bytes()]), to_js({"type": mime_type}, dict_converter=js.Object.fromEntries))
    url = js.URL.createObjectURL(blob)
    link = js.document.createElement("a")
    link.href, link.download = url, path.name
    js.document.body.appendChild(link)
    link.click()
    link.remove()
    js.setTimeout(create_once_callable(lambda: js.URL.revokeObjectURL(url)), 60_000)
    path.unlink(missing_ok=True)  # the download has its own copy; free the browser's memory


def on_export_html_clicked(event) -> None:
    try:
        output = save_as_html()
        if IN_BROWSER:
            browser_download(output, "text/html")
            set_status(f"HTML report downloaded as `{output.name}`", "success")
        else:
            set_status(f"HTML report exported to `{output}`", "success")
    except Exception as exc:
        LOGGER.exception("Error exporting HTML")
        set_status(f"Error exporting HTML: {exc}", "danger")


def on_export_csv_clicked(event) -> None:
    try:
        output = save_data_as_csv()
        if IN_BROWSER and output.is_file():
            browser_download(output, "text/csv")
            set_status(f"Data downloaded as `{output.name}`", "success")
    except Exception as exc:
        LOGGER.exception("Error exporting CSV")
        set_status(f"Error exporting CSV: {exc}", "danger")


export_html_button.on_click(on_export_html_clicked)
export_csv_button.on_click(on_export_csv_clicked)

app = create_template(report_mode=False).servable()


def run_default_analysis_for_report() -> None:
    """Run PCA/clustering with default parameters before generating a static report."""
    df = get_source_data()

    if df is None or df.empty:
        set_status("No data loaded. Static report will not include PCA/clustering analysis.", "warning")
        return

    if has_analysis_results(df):
        return

    set_status("Running default PCA/clustering analysis for static HTML report...", "info")

    enriched_df = compute_pca_clustering(
        df,
        n_clusters=KMEANS_N_CLUSTERS_DEFAULT,
        batch_size=KMEANS_BATCH_SIZE_DEFAULT,
        max_iter=KMEANS_MAX_ITER_DEFAULT,
    )

    set_data(enriched_df, state.filename)

    found_clusters = enriched_df.attrs.get("n_clusters", 0)
    n_used = enriched_df.attrs.get("n_complete_case_cells", None)
    n_excluded = enriched_df.attrs.get("n_excluded_incomplete_cells", None)

    if n_used is not None and n_excluded is not None:
        set_status(
            f"Static report analysis complete. Generated {found_clusters} clusters using "
            f"{n_used:,} complete-case cells; excluded {n_excluded:,} incomplete cells.",
            "success",
        )
    else:
        set_status(
            f"Static report analysis complete. Generated {found_clusters} clusters.",
            "success",
        )


def generate_report(*, with_analysis: bool = False, export_csv: bool = False) -> list[Path]:
    """Save a static HTML report of the dataset loaded at start (and its data, with export_csv).

    Used by `popidd-spot report`. Returns the files saved; raises SystemExit(1) if no data could be loaded.
    """
    if state.data is None or state.data.empty:
        LOGGER.error(state.status_message or "No data loaded; nothing to export.")
        raise SystemExit(1)
    if with_analysis:
        run_default_analysis_for_report()
    saved = [save_as_html()]
    if export_csv:
        saved.append(save_data_as_csv())
    return saved
