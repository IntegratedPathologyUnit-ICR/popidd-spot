[![PyPI version](https://badge.fury.io/py/popidd-spot.svg?icon=si%3Apython)](https://badge.fury.io/py/popidd-spot)
# <img src="https://raw.githubusercontent.com/IntegratedPathologyUnit-ICR/popidd-spot/main/assets/branding/spot-mark.svg" alt="SPOT logo" width="48" align="center"> POPIDD-SPOT: Spatial Profiling Overview Tool

POPIDD-SPOT let's you perform spot checks for spatial transcriptomics datasets and generate shareable reports.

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

- Ensure *input* folder is empty before adding the data to it
- Serve a live app for exploration:
  - Run live with `uv run panel serve spot.py`
  - The side toolbar can be used to, among others, load a file into POPIDD-SPOT.
  - The app has four tabs:
    - **Summary**: key metrics, QC flags and spatial plots, then the run information next to the QC checks used.
    - **QC Metrics**: cell-level distributions, negative probes and the per-FOV metrics table.
    - **Pseudo-IF**: a composite of the immunofluorescence (morphology marker) channels, rebuilt from
    per-cell mean intensities (not the raw image). Channel colours, brightness and visibility
    can be changed under *Pseudo-IF → Channels* in the sidebar.
    - **IF Phenotypes**: exploratory PCA and clustering of the IF marker intensities
    (not gene expression), with its own parameters and run button (live app only). The default
    of 4 clusters separates PanCK-high, CD45-high, CD68-high and marker-low cells.
- Export an HTML report with limited interactibility for sharing:
  - Create reports with `uv run python spot.py`
  - A report for the first file in the input folder (if multiple are present) will
  be saved as *report/SPOTqc-report_\<run name\>.html*, where the run name is the
  `Run_Tissue_name` from the metadata (or the input file name if that is missing).
  - Optional flags (can be combined):
    - `--export-csv` also saves the data with the QC flag columns added as
    *report/SPOTqc-data_\<run name\>.csv*.
    - `--with-analysis` also runs the exploratory IF marker clustering and
    includes the IF Phenotypes tab (and the cluster/PC columns in the exported CSV).
    Without it, the report's Run Information notes that the analysis was not run.
  - Example: `uv run python spot.py --export-csv --with-analysis`
- The export buttons in the live app use the same file names.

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