"""The sample dataset (input/sample_input_data.csv), loaded the way `popidd-spot report` loads it, and its report."""

import pandas as pd

from popidd_spot import __version__
from popidd_spot.cli import INPUT_ENV, OUTPUT_DIR_ENV

# QC flag counts on the sample data (a 1K tonsil run, 34,589 cells in 9 FOVs) from SPOT 0.4.0, the same as
# SPOT on main before packaging (Python 3.10, pandas 2). If a deliberate change to the QC alters them,
# check the new counts and update them here.
SAMPLE_QC_COUNTS = {
    "qc_cell_low_counts": 515,
    "qc_cell_high_negprobe": 1,
    "qc_cell_low_complexity": 132,
    "qc_cell_area_outlier": 8,
    "qc_flagged_cell": 531,
    "qc_fov_low_counts": 0,
    "qc_fov_low_relative": 0,
    "qc_fov_high_unassigned": 0,
    "qc_fov_high_falsecode": 0,
    "qc_flagged_fov": 0,
}


def test_sample_is_loaded_at_import(app, sample_csv):
    assert app.state.filename == sample_csv.name
    assert len(app.state.data) == 34_589
    assert app.state.detected_panel == "1K"
    assert app.state.qc_thresholds == app.QC_PRESETS["1K"]
    assert app.state.report_dir == sample_csv.parent / "report"  # a CSV given by path: next to it


def test_sample_qc_counts(app):
    assert {c: int(app.state.data[c].sum()) for c in SAMPLE_QC_COUNTS} == SAMPLE_QC_COUNTS


def test_sample_fov_metrics(app):
    metrics = app.compute_fov_metrics(app.state.data)
    assert len(metrics) == 9
    assert metrics["n_cells"].sum() == 34_589
    assert {"mean_counts", "median_counts", "negprobe_prop", "falsecode_rate", "unassigned_frac"} <= set(metrics)


def test_where_exports_go(app, sample_csv, tmp_path, monkeypatch):
    monkeypatch.setenv(INPUT_ENV, str(sample_csv))
    assert app.initial_report_dir() == sample_csv.parent / "report"
    monkeypatch.setenv(INPUT_ENV, str(tmp_path))  # a folder (input/ by default): report/ where SPOT is started
    assert app.initial_report_dir() == app.REPORT_DIR
    monkeypatch.delenv(INPUT_ENV)
    assert app.configured_input() == app.DATA_DIR

    monkeypatch.delenv(OUTPUT_DIR_ENV, raising=False)
    assert app.report_dir() == app.state.report_dir
    monkeypatch.setenv(OUTPUT_DIR_ENV, str(tmp_path))  # --output-dir
    assert app.report_dir() == tmp_path


def test_first_csv_in_a_folder(app, tmp_path):
    assert app.get_first_csv_path(tmp_path) is None
    for name in ("b.csv", "a.csv", "c.txt"):
        (tmp_path / name).write_text("x\n")
    assert app.get_first_csv_path(tmp_path) == tmp_path / "a.csv"
    assert app.get_first_csv_path(tmp_path / "b.csv") == tmp_path / "b.csv"
    assert app.get_first_csv_path(tmp_path / "missing") is None


def test_output_label(app):
    assert app.output_label() == "Training_Tonsil"  # from Run_Tissue_name


# Runs last in this file: the analysis adds cluster and PC columns to the loaded data.
def test_generate_report_with_analysis_and_csv(app, tmp_path, monkeypatch):
    monkeypatch.setenv(OUTPUT_DIR_ENV, str(tmp_path))
    saved = app.generate_report(with_analysis=True, export_csv=True)

    assert saved == [tmp_path / "SPOTqc-report_Training_Tonsil.html", tmp_path / "SPOTqc-data_Training_Tonsil.csv"]
    html = saved[0].read_text(encoding="utf-8")
    assert f"with SPOT {__version__}" in html  # Run information
    assert "Training Tonsil" in html
    assert app.TAB_IF_PHENOTYPES in html
    assert "loadingspinner.css" not in html  # the live app's busy spinner has no place in a static report
    assert app.app.busy_indicator is not None  # ... but the live app keeps it

    data = pd.read_csv(saved[1], low_memory=False)
    assert len(data) == 34_589
    assert {c: int(data[c].sum()) for c in SAMPLE_QC_COUNTS} == SAMPLE_QC_COUNTS
    assert data["cluster"].nunique() == app.KMEANS_N_CLUSTERS_DEFAULT
    assert {f"PC{i}" for i in range(1, 6)} <= set(data.columns)
