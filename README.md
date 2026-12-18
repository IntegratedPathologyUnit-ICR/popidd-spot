# <img src="https://raw.githubusercontent.com/IntegratedPathologyUnit-ICR/popidd-spot/main/popidd_spot/assets/spot-mark.svg" alt="SPOT logo" width="48" align="center"> POPIDD-SPOT: Spatial Profiling Overview Tool

POPIDD-SPOT lets you perform spot checks for spatial transcriptomics datasets and generate shareable reports.

[![PyPI](https://img.shields.io/pypi/v/popidd-spot)](https://pypi.org/project/popidd-spot/) [![Python versions](https://img.shields.io/pypi/pyversions/popidd-spot)](https://pypi.org/project/popidd-spot/) [![CI](https://github.com/IntegratedPathologyUnit-ICR/popidd-spot/actions/workflows/test.yaml/badge.svg)](https://github.com/IntegratedPathologyUnit-ICR/popidd-spot/actions/workflows/test.yaml) [![Coverage](https://codecov.io/gh/IntegratedPathologyUnit-ICR/popidd-spot/graph/badge.svg)](https://codecov.io/gh/IntegratedPathologyUnit-ICR/popidd-spot) [![Run in your browser](https://img.shields.io/badge/run-in%20your%20browser-F4C430)](https://integratedpathologyunit-icr.github.io/popidd-spot/) [![DOI](https://zenodo.org/badge/1204882998.svg)](https://zenodo.org/search?q=%22IntegratedPathologyUnit-ICR%2Fpopidd-spot%22)

![SPOT live app showing the Summary tab for a tonsil dataset, with the sidebar open.](https://raw.githubusercontent.com/IntegratedPathologyUnit-ICR/popidd-spot/main/assets/img/SPOT_overview.png)

## Requirements

### `uv` installation

- Open terminal
  - Windows Powershell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - WLS/macOS/Linux shell: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Close and open a new terminal

### Data

CSV metadata file in the format of the metadata flat files exported by AtoMx.
Refer to the sample file for an example or the [Downloading Metadata section](#downloading-metadata)  

## Usage

### Running SPOT

SPOT runs with `uvx`, which comes with `uv`: there is nothing else to install. Open a terminal in the
folder with your data (on Windows, right-click the folder in File Explorer and choose *Open in Terminal*),
then:

| To | Run |
| -- | --- |
| Explore a dataset in the live app | `uvx popidd-spot my_export.csv` |
| Open the live app and load a file from its sidebar | `uvx popidd-spot` |
| Save a shareable HTML report | `uvx popidd-spot report my_export.csv` |
| See all options | `uvx popidd-spot --help`, `uvx popidd-spot report --help` |

The first run downloads SPOT and the packages it needs, which takes a minute or two; later runs start
straight away. `uvx` keeps using the version it downloaded first: run `uvx popidd-spot@latest` to update,
or `uvx popidd-spot@0.4.0` to use a given version. Reports record the SPOT version that made them. If you
use SPOT often, `uv tool install popidd-spot` installs it once, and the command is then just `popidd-spot`.

Reports and exported data are saved in a *report* folder next to the CSV. With no CSV given, SPOT uses the
first CSV in an *input* folder where it is started, and saves to a *report* folder there. `--output-dir`
saves them elsewhere.

- The live app opens in your web browser. Press `Ctrl+C` in the terminal to stop it.
  - The sidebar can be used to, among others, load a file into POPIDD-SPOT.
  - The app has four tabs:
    - **Summary**: key metrics, QC flags and spatial plots, then the run information next to the QC checks used.
    - **QC Metrics**: cell-level distributions, negative probes and the per-FOV metrics table.
    - **Pseudo-IF**: a composite of the immunofluorescence (morphology marker) channels, rebuilt from
    per-cell mean intensities (not the raw image). Channel colours, brightness and visibility
    can be changed under *Pseudo-IF → Channels* in the sidebar.
    - **IF Phenotypes**: exploratory PCA and clustering of the IF marker intensities
    (not gene expression), with its own parameters and run button (live app only). The default
    of 4 clusters separates PanCK-high, CD45-high, CD68-high and marker-low cells.
- `popidd-spot report` saves an HTML report with limited interactivity, for sharing:
  - The report is saved as *report/SPOTqc-report_\<run name\>.html*, where the run name is the
  `Run_Tissue_name` from the metadata (or the input file name if that is missing).
  - Optional flags (can be combined):
    - `--export-csv` also saves the data with the QC flag columns added as
    *report/SPOTqc-data_\<run name\>.csv*.
    - `--with-analysis` also runs the exploratory IF marker clustering and
    includes the IF Phenotypes tab (and the cluster/PC columns in the exported CSV).
    Without it, the report's Run Information notes that the analysis was not run.
  - Example: `uvx popidd-spot report my_export.csv --export-csv --with-analysis`
- The export buttons in the live app use the same file names and folder. A file loaded from the
  sidebar is exported to a *report* folder where SPOT was started, as the browser does not tell
  SPOT where the file is.

### SPOT in your browser, with nothing to install

The live app also runs entirely inside your web browser at
<https://integratedpathologyunit-icr.github.io/popidd-spot/>. Upload a CSV from the sidebar; the export
buttons download the report and data. **Your data never leaves your computer**: the page runs SPOT's own
Python code in the browser (with [Pyodide](https://pyodide.org)), and nothing is sent to a server.

- The first visit downloads Python and SPOT's packages, which takes about 30 s; browsers cache them for later visits.
- It is the same SPOT, with the same QC and results, as the version on PyPI (the site is updated with each release).
- It has been tested with 345,000 cells (a 186 MB CSV): loading and QC take about 20 s and the clustering
  about a minute. The page pauses while it computes. Browsers limit how much memory a page may use, so much
  larger datasets are better run with `uvx`.

### Development

Clone the repository, then run SPOT from it with `uv run popidd-spot` (and `uv run popidd-spot report`):
`uv run` installs the dependencies pinned in *uv.lock* and SPOT itself, in editable mode, so changes to
*popidd_spot/* take effect on the next run. The older `uv run panel serve spot.py` and
`uv run python spot.py` still work in 0.4.0, but are deprecated.

- Tests: `uv run pytest` (about 20 s; `-m "not slow"` skips the end-to-end run of the command). With coverage:
  `uv run coverage run -m pytest && uv run coverage report`.
- Lint and file checks run on each commit once the hooks are installed with `uv run pre-commit install`
  (once per clone), or by hand with `uv run pre-commit run --all-files`.
- The sample data's QC flag counts are pinned in *tests/test_sample.py*: a change to the QC that alters
  them fails the tests until the new counts are checked and updated there.
- Browser app: `uv run python web/build.py` builds the in-browser site into *_site/*; try it with
  `python -m http.server -d _site` and <http://localhost:8000>. CI's "Browser app" job builds it and uses it in
  headless Chromium (*.github/scripts/browser_test.py*), and each release deploys it to GitHub Pages. Pyodide
  ships its own builds of numpy, scipy, scikit-learn and matplotlib, so SPOT's minimum versions of those must
  not go above Pyodide's (see *pyproject.toml*).
- Releasing: bump the version in a branch with `uv version --bump minor` (or `patch`, `major`), open a pull
  request and merge it. Merging a version that has no `v<version>` tag yet publishes it to PyPI, tags it and
  creates a GitHub Release; merges that do not bump the version publish nothing. See
  *.github/workflows/release.yaml* for the one-time setup, including the `PYPI_RELEASES` switch.

### QC checks

QC thresholds are chosen automatically from the `Panel` column (1K, 6K or WTX presets)
and can be edited in the live app's sidebar. The checks used and their thresholds are
listed in every report. Only columns present in every AtoMx metadata export are used;
any check whose columns are missing is skipped and noted in the report.

| Level | Check | 1K | 6K | WTX |
| ----- | ----- | -- | -- | --- |
| Cell | Low transcript count | `nCount_RNA < 20` | `< 50` | `< 20` |
| Cell | High negative-probe proportion | `neg / (RNA + neg) > 0.1` | same | same |
| Cell | Low complexity | `nCount_RNA / nFeature_RNA ≤ 1` | same | off |
| Cell | Area outlier | `log10(area)` high outlier, one-sided Grubbs' test per slide, `α = 0.01` | same | same |
| FOV (fail) | Low transcripts per cell | mean `< 100` | mean `< 100` | median `< 42` |
| FOV (warn) | Low counts vs rest of slide | log10 mean counts/cell `< slide mean − 2.5 SD` | same | same |
| FOV (warn) | High unassigned-transcript fraction | `> 0.5` | same | same |
| FOV (warn) | High false-code rate | `> 3 × slide median` | same | same |

- **1K** uses AtoMx's RNA QC defaults and reproduces AtoMx's own flags exactly, including
  the area check (an iterative one-sided Grubbs' test on log10 cell area, run per slide).
- **WTX** uses an FOV rule calibrated in-house on 8 WTX samples. The complexity check is
  off because, on a ~19k-gene panel, low-count cells routinely have one transcript per gene.
- **6K** uses Bruker's recommended 50-count cell floor; the other checks use AtoMx's defaults.
  It has been tested on 6K exports.

Cells failing any cell check are flagged, and FOVs failing a *fail* check are flagged.
*Warn* checks are reported only. SPOT flags; it never removes data. Setting a threshold
to 0 in the sidebar turns that check off.

### Downloading Metadata

- Log in into AtoMx and open the study to be exported ![alt text](https://raw.githubusercontent.com/IntegratedPathologyUnit-ICR/popidd-spot/main/assets/img/AtoMx_export.png)
- Click on the EXPORT button and select the data to be exported
  - To use SPOT, you only need to export the metadata
    - Do so by toggling the *Export cell metadata flat csv file* box under the *FlatCSV Files* section ![alt text](https://raw.githubusercontent.com/IntegratedPathologyUnit-ICR/popidd-spot/main/assets/img/AtoMx_md.png)
  - However, all data including the raw results can also be exported, but this may be done only once.
- After some time, depending on the amount of data being exported, you can click on Show Export Details to see the relevant export information, including username (xxxxx@icr.ac.uk), export server (eu.export.atomx.nanostring.eu), and project name. ![alt text](https://raw.githubusercontent.com/IntegratedPathologyUnit-ICR/popidd-spot/main/assets/img/AtoMx_sftp.png)
  - **Note that these details may vary!**
- Open a terminal on the folder where metadata will be downloaded
- Run `sftp xxxxx@icr.ac.uk@eu.export.atomx.nanostring.eu`
	- Where xxxxx@icr.ac.uk is the AtoMx user name from the account where the study data was exported
	- You will be asked for your password, type it in the terminal and press enter
- The terminal line will change to sftp, confirm that the data has been saved to the export server by typing `ls`
	- You should see here the name of your study YYYYYY
- Type in `get -r YYYYYY`, where YYYYYY is the name of the study as shown in the previous step
	- This will download all of the exported data to the folder where the terminal was originally opened from
- The .csv files will be compressed into the .gz format.
	- Some applications will support that format, but if you have issues decompressing the file and are on a Unix-like operating system, simply open a new terminal where the .gz file is and then run `gunzip -d ZZZZZ.csv.gz`, where ZZZZZ is the name of the metadata file.

## Citing SPOT

If you use SPOT in your work, please cite it: GitHub's *Cite this repository* button, on the right of the
repository page, gives the citation in APA and BibTeX formats, from [CITATION.cff](CITATION.cff).

## Licence

popidd-spot is licensed under the [GNU General Public License v3.0 or later](LICENSE).
