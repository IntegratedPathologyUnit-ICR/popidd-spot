"""The QC engine: panel detection, Grubbs' area test and each cell and FOV check, on small hand-built tables."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t


# ---------------------------------------------------------------------------
# Panel detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "panel, preset",
    [
        ("(1.0) (1.0) Human RNA Universal Cell Characterization; (1.0) (1.0) Human RNA Universal Cell "
         "Characterization Add-On", "1K"),  # the sample data's Panel
        ("Mouse Neuroscience", "1K"),
        ("Human 6K Discovery", "6K"),
        ("Human Whole Transcriptome", "WTX"),
        ("Something else", "Unknown"),
        ("", "Unknown"),
    ],
)
def test_detect_panel(app, panel, preset):
    assert app.detect_panel(pd.DataFrame({"Panel": [panel]})) == preset


def test_detect_panel_without_panel_column(app):
    assert app.detect_panel(pd.DataFrame({"nCount_RNA": [1]})) == "Unknown"


# ---------------------------------------------------------------------------
# Grubbs' test (cell area)
# ---------------------------------------------------------------------------

def grubbs_reference(values, alpha):
    """Textbook iterative one-sided Grubbs' test: remove the largest value while significant, then retest."""
    x = np.asarray(values, dtype=float)
    flagged = np.zeros(len(x), dtype=bool)
    idx = np.flatnonzero(np.isfinite(x))
    while len(idx) >= 3:
        v, n = x[idx], len(idx)
        sd = v.std(ddof=1)
        if sd == 0:
            break
        j = int(np.argmax(v))
        g = (v[j] - v.mean()) / sd
        t = student_t.ppf(1 - alpha / n, n - 2)
        if not g > (n - 1) / np.sqrt(n) * np.sqrt(t**2 / (n - 2 + t**2)):
            break
        flagged[idx[j]] = True
        idx = np.delete(idx, j)
    return flagged


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n, n_outliers", [(20, 1), (300, 5), (2500, 40)])  # 2500 crosses the 1024-value chunks
@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_grubbs_matches_remove_and_retest(app, seed, n, n_outliers, alpha):
    rng = np.random.default_rng(seed)
    values = rng.normal(2.0, 0.2, n)  # log10(area) of ordinary cells
    order = rng.permutation(n)  # disjoint positions for the outliers and the NaNs
    values[order[:n_outliers]] += rng.uniform(1.0, 2.0, n_outliers)  # large cells, 5-10 SDs above
    values[order[n_outliers:n_outliers + max(1, n // 100)]] = np.nan  # missing areas
    expected = grubbs_reference(values, alpha)
    np.testing.assert_array_equal(app.grubbs_high_outliers(values, alpha), expected)
    assert expected.sum() > 0  # the test data does contain outliers


def test_grubbs_edge_cases(app):
    def flagged(values):
        return np.flatnonzero(app.grubbs_high_outliers(np.array(values, dtype=float), 0.01)).tolist()

    assert flagged([1.0, 100.0]) == []  # fewer than 3 values: no test
    assert flagged([np.nan, 1.0, 100.0]) == []  # NaNs are ignored, never counted or flagged
    assert flagged([2.0] * 50) == []  # zero variance
    assert flagged([2.0] * 30 + [-5.0]) == []  # one-sided: low outliers are not flagged
    assert flagged([2.0, 2.1, 1.9] * 10 + [9.0, np.nan]) == [30]


# ---------------------------------------------------------------------------
# Cell-level checks
# ---------------------------------------------------------------------------

def test_cell_checks_and_their_boundaries(app):
    df = pd.DataFrame({
        "nCount_RNA":       [19, 20, 50, 51, 90, 90],
        "nFeature_RNA":     [10, 10, 50, 50, 30, 30],
        "nCount_negprobes": [0,  0,  0,  0,  10, 11],
    })
    out, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    # nCount_RNA < 20
    assert out["qc_cell_low_counts"].tolist() == [1, 0, 0, 0, 0, 0]
    # nCount_RNA / nFeature_RNA <= 1 (50/50 = 1 is flagged, 51/50 is not)
    assert out["qc_cell_low_complexity"].tolist() == [0, 0, 1, 0, 0, 0]
    # neg / (RNA + neg) > 0.1 (10/100 = 0.1 is not flagged, 11/101 is)
    assert out["qc_cell_high_negprobe"].tolist() == [0, 0, 0, 0, 0, 1]
    assert out["qc_flagged_cell"].tolist() == [1, 0, 1, 0, 0, 1]


def test_6k_preset_uses_a_50_count_floor(app):
    df = pd.DataFrame({"nCount_RNA": [49, 50]})
    out, _ = app.apply_qc(df, app.QC_PRESETS["6K"])
    assert out["qc_cell_low_counts"].tolist() == [1, 0]


def test_threshold_zero_turns_a_check_off(app):
    df = pd.DataFrame({
        "nCount_RNA": [10, 10, 10] * 10 + [10],
        "nFeature_RNA": [10] * 31,
        "nCount_negprobes": [10] * 31,
        "Area.um2": [50.0, 55.0, 60.0] * 10 + [5000.0],
    })
    on, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    assert on[["qc_cell_high_negprobe", "qc_cell_low_complexity", "qc_cell_area_outlier"]].to_numpy().sum() > 0
    off_thr = replace(app.QC_PRESETS["1K"], cell_max_prop_negative=0, cell_min_complexity=0, cell_area_grubbs_alpha=0)
    off, notes = app.apply_qc(df, off_thr)
    for c in ("qc_cell_high_negprobe", "qc_cell_low_complexity", "qc_cell_area_outlier"):
        assert off[c].sum() == 0, c
    assert off["qc_cell_low_counts"].sum() == 31  # still on
    assert not any("skipped" in n and "FOV" not in n for n in notes)  # turned off, not skipped


def test_area_outliers_are_tested_per_slide(app):
    rng = np.random.default_rng(0)
    small = 10 * 10 ** rng.normal(0, 0.02, 50)  # slide 1: cells of ~10 um2
    large = 40 * 10 ** rng.normal(0, 0.02, 50)  # slide 2: cells of ~40 um2
    df = pd.DataFrame({
        "nCount_RNA": 100,
        "slide_ID": [1] * 51 + [2] * 50,
        "Area.um2": np.r_[small, 40.0, large],  # a 40 um2 cell is an outlier on slide 1 only
    })
    out, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    assert np.flatnonzero(out["qc_cell_area_outlier"]).tolist() == [50]


def test_missing_columns_skip_checks_with_a_note(app):
    out, notes = app.apply_qc(pd.DataFrame({"nCount_RNA": [5, 50]}), app.QC_PRESETS["1K"])
    text = " ".join(notes)
    for column in ("nCount_negprobes", "nFeature_RNA", "Area.um2", "fov"):
        assert column in text, column
    flag_cols = [c for c in out.columns if c.startswith("qc_")]
    assert out[flag_cols].drop(columns=["qc_cell_low_counts", "qc_flagged_cell"]).to_numpy().sum() == 0
    assert out["qc_flagged_cell"].tolist() == [1, 0]


def test_apply_qc_replaces_existing_flag_columns(app):
    df = pd.DataFrame({"nCount_RNA": [50], "qc_old_flag": [1]})
    out, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    assert "qc_old_flag" not in out


# ---------------------------------------------------------------------------
# FOV-level checks
# ---------------------------------------------------------------------------

def fov_table(counts_by_fov: dict, **per_fov: dict) -> pd.DataFrame:
    """Cells with the given nCount_RNA values per FOV; per_fov adds columns holding one value per FOV."""
    rows = []
    for fov, counts in counts_by_fov.items():
        for count in counts:
            rows.append({"fov": fov, "nCount_RNA": count, **{name: values[fov] for name, values in per_fov.items()}})
    return pd.DataFrame(rows)


def flags_by_fov(out: pd.DataFrame, column: str) -> dict:
    return out.groupby("fov")[column].max().to_dict()


def test_fov_low_counts_mean_or_median(app):
    # FOV 2: mean 340 but median 10
    df = fov_table({1: [200, 200, 200], 2: [10, 10, 1000], 3: [50, 60, 70]})
    one_k, _ = app.apply_qc(df, app.QC_PRESETS["1K"])  # mean < 100
    assert flags_by_fov(one_k, "qc_fov_low_counts") == {1: 0, 2: 0, 3: 1}
    wtx, _ = app.apply_qc(df, app.QC_PRESETS["WTX"])  # median < 42
    assert flags_by_fov(wtx, "qc_fov_low_counts") == {1: 0, 2: 1, 3: 0}
    assert flags_by_fov(wtx, "qc_flagged_fov") == {1: 0, 2: 1, 3: 0}


def test_fov_numbers_restart_on_each_slide(app):
    df = pd.DataFrame({
        "slide_ID": [1, 1, 2, 2],
        "fov": [1, 1, 1, 1],
        "nCount_RNA": [20, 20, 300, 300],
    })
    out, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    assert out["qc_fov_low_counts"].tolist() == [1, 1, 0, 0]  # a single FOV key would merge the two slides


def test_fov_low_relative_is_a_warning(app):
    # Ten FOVs with mean 200 counts/cell and one with 120: log10 means 2.30 vs 2.08, about 3 SDs below.
    df = fov_table({**{fov: [200, 200] for fov in range(1, 11)}, 11: [120, 120]})
    out, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    assert flags_by_fov(out, "qc_fov_low_relative") == {fov: int(fov == 11) for fov in range(1, 12)}
    assert out["qc_flagged_fov"].sum() == 0  # warn checks do not flag the FOV
    off, _ = app.apply_qc(df, replace(app.QC_PRESETS["1K"], fov_relative_z=0))
    assert off["qc_fov_low_relative"].sum() == 0


def test_fov_high_unassigned_is_a_warning(app):
    df = fov_table({1: [200], 2: [200], 3: [200]}, unassignedTranscripts={1: 0.2, 2: 0.5, 3: 0.6})
    out, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    assert flags_by_fov(out, "qc_fov_high_unassigned") == {1: 0, 2: 0, 3: 1}  # > 0.5
    assert out["qc_flagged_fov"].sum() == 0


def test_fov_high_falsecode_is_a_warning(app):
    # False-code rates per FOV: 0.01, 0.01, 0.01 (the median), 0.02 (2x: not flagged) and 0.05 (5x: > 3x)
    df = fov_table({fov: [100] for fov in range(1, 6)}, nCount_falsecode={1: 1, 2: 1, 3: 1, 4: 2, 5: 5})
    out, _ = app.apply_qc(df, app.QC_PRESETS["1K"])
    assert flags_by_fov(out, "qc_fov_high_falsecode") == {1: 0, 2: 0, 3: 0, 4: 0, 5: 1}
    assert out["qc_flagged_fov"].sum() == 0
