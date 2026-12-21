# DeepRecover

Research materials for post-fire forest recovery in Southwest China (R0) and Southeast Australia (R4). This repository separates ranking, calibration, future-conditioned selection and transfer. Start with [the Phase 5 report](reports/phase5_report.md), [the design record](docs/SPEC.md), [the release dictionary](data/release/DATA_DICTIONARY.md) and [source terms](data/release/LICENSE_NOTES.md). This is an analysis handoff, with draft citation metadata and no blanket grant of redistribution rights.

## Environment

Reference machine: Windows x64, Python 3.11, 16 logical CPUs, 32 GB RAM, NVIDIA RTX 5080 with 16 GB VRAM and PyTorch 2.9.1+cu128. Use a compatible NVIDIA driver for training and Arial for figures. Use PowerShell from the repository root. The environment lock records the observed conda builds and Python distributions. The wheel URL is Windows-specific. Commands below assume conda and Git on PATH. For an archive without Git, only the full retraining path requires creating a local Git repository and committing the source first for revision logging.

~~~powershell
conda env create -f environment.lock.yml
conda activate deeprecover
python -m pip check
$env:PYTHONPATH="$PWD"
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:MPLCONFIGDIR="$PWD\.local\mpl"
$env:TORCH_HOME="$PWD\.local\torch"
$env:PYCOX_DATA_DIR="$PWD\.local\pycox"
$env:CUDA_CACHE_PATH="$PWD\.local\cuda"
$env:TEMP=$env:TMP="$PWD\.local\tmp"
New-Item -Force -ItemType Directory .local/tmp,.local/mpl,data/raw,data/processed,data/interim,logs,runs,figures,reports | Out-Null
~~~

## Offline reproduction from the ZIP

Use a fresh extraction of paper/DeepRecover-reproduction.zip. Large data, frozen predictions and model metadata are included in the ZIP and excluded from Git. The archive omits Git history, local environments, credentials, raw imagery and full training checkpoints. After environment setup run:

~~~powershell
& ./scripts/phase5_offline.ps1
~~~

This verifies SHA-256 before restoring processed inputs. It uses saved Phase 4 predictions, runs the local-label experiments, censoring simulations, corrected spatial comparison, all paper figures and tables, scalar ledger and tests. The frozen data-flow table, earlier phases' reported results and attribution summaries are included. Allow several minutes and about 10 GB free space for recalibrated matrices. The release directory alone contains processed data, not the frozen predictions. For figures alone, run any script under scripts/paper, for example python scripts/paper/fig7.py. Fig 9 is named fig_p2_censoring. The S figures use figS1.py through figS5.py. LaTeX fragments require booktabs and graphicx.

## Full path from satellite archives

Only run these commands in a separate clean source checkout, starting with no cached run folders or restored data. Existing successful run markers cause training scripts to skip fits. The offline ZIP contains partial run artifacts for scoring, not a resumable training directory. Never mix the two paths. All downloads require an authorized Earth Engine account, a registered project and sufficient quotas. Enter the project in the process environment, never in a tracked file. No Earth Engine calls are needed for Phase 5.

~~~powershell
earthengine authenticate
$env:GEE_PROJECT=Read-Host 'Authorized Earth Engine project'
python scripts/00_check.py
python scripts/01_gee_candidates.py
python scripts/02_gee_timeseries.py
python scripts/03_build_cohort.py
python -m src.data.census
python scripts/15_census.py
python scripts/15_screen.py
python scripts/15_select.py R4
python scripts/02_gee_timeseries.py R4
python scripts/15_cohorts.py R4
python -m src.data.p2
python scripts/20_external.py
python scripts/20_rq.py
~~~

The census must precede the tile summary. Screening uses the historical top two regions. Only R4 needs full extraction for this paper. Source years are 2001–2025. The original candidate flow is based on the first qualifying fire, not every burned month. Verify counts and hashes before proceeding. Upstream catalogue revisions, row ordering or platform differences can change the cohort. The R0 fold hash in configs/phase3.yaml guards against accidental re-splitting. Stop on command failure. Confirm logs and complete run markers before scoring.

~~~powershell
foreach ($k in 0..7) {
    foreach ($fold in @(0,1,2,3,4,'time')) {
        python scripts/20_fit.py "${k}:P0:${fold}"
    }
}
foreach ($k in 2,4) {
    foreach ($p in 'P1','P2') {
        foreach ($fold in 0..4) { python scripts/20_fit.py "${k}:${p}:${fold}" }
    }
}
python scripts/21_evaluate.py
python scripts/30_prepare.py
python scripts/31_train.py A2:6:P0 DDH:6:P0 A1:6:P0 A3:6:P0 A4:6:P0 A5:6:P0 A6:6:P0 A7:6:P0 A8:6:P0 A2:6:P1 A2:6:P2
python scripts/31_train.py B1:3:P0 B7:3:P0 A2:3:P0 DDH:3:P0 B1:12:P0 B7:12:P0 A2:12:P0 DDH:12:P0
python scripts/32_eval.py
python scripts/40_prepare.py
python scripts/41_train.py fix:B7:P0 fix:B6:P0
foreach ($m in 'B4','B6','B7','DDH','A2','A6','A8') {
    python scripts/41_train.py "time:${m}:P0" "zero:${m}:P0" "au:${m}:P0"
}
python scripts/41_train.py au:B4:P1 au:B4:P2 au:A2:P1 au:A2:P2
python scripts/46_weather.py
python scripts/42_ig.py A2 A6 DDH
python scripts/43_nonparam.py
python scripts/44_eval.py
python scripts/45_ig_summary.py
python scripts/47_audit.py
~~~

Allow hours for training on the reference GPU, longer for sequential fits. Observed concurrent wall times were about 41 minutes for Phase 3 and 92 minutes for Phase 4. Raw download time varies with quota and bandwidth and can span days. Optical gaps and weather gaps are retained. Calibration rows are drawn only from the target population after freezing the panel.

~~~powershell
python scripts/50_recal.py
python scripts/51_flow.py
# Optional online refresh of the included Natural Earth map context
# python scripts/52_boundaries.py
python scripts/53_censor.py
python scripts/54_spatial.py
python scripts/55_tables.py
python scripts/56_release.py
python scripts/57_numbers.py
python scripts/58_audit.py
Get-ChildItem scripts/paper/fig*.py | ForEach-Object { python $_.FullName }
python -m pytest -q
python scripts/59_report.py
~~~

Recalibrated survival matrices are stored as runs/p5/{region}_{model}/{pct}_{seed}_{method}.npy in held-out row order, columns 1–36. Start with the selection file, restrict R0 to its temporal test rows, then exclude the calibration fire IDs from recal_splits.csv. Failed slopes have status records and no matrix. Zero-shot and local references reuse the saved predictions. Fit coefficients and scaled cumulative baseline hazards are in fits.json. Calibration proportions refer to fires, not pixels. The intervals across 20 repeats describe label sampling variation, not population confidence intervals.

paper/numbers.json is a list keyed by metric and analysis setting. Rows are one-based data records excluding the CSV header. ci95 is for inferential intervals, repeat_quantiles for empirical repeat ranges. Scripts 51 and 54 audit the earlier flow and spatial scores. Script 58 verifies every recalibrated matrix and records runs. Script 59 writes the report. From a prepared Git checkout, scripts/pack.py builds a local archive from tracked files plus explicitly listed release data and frozen artifacts. Check legal terms and complete CITATION.cff before any public distribution.
