# UK Wheat Yield Forecasting — Reproducible Pipeline

A modular, documented pipeline for the UK wheat yield forecasting study.
It reimplements the corrected Colab pipeline as five clean stages, all of
which run end-to-end from a single consolidated notebook
(`uk_wheat_pipeline_full.ipynb`) — in Colab, locally, or **in Docker**.

```
uk_wheat_pipeline/
├── uk_wheat_pipeline_full.ipynb           # single Colab notebook: setup + stages 01–05
├── uk_wheat_pipeline_leakage_free.ipynb   # leakage-free pipeline (composable functions)
├── config.py                              # every path, URL, seed and hyperparameter
├── pyproject.toml                         # project metadata (single source of truth)
├── Dockerfile                             # container for reproducible runs
├── docker-compose.yml                     # compose config with volume mounts
├── run_leakage_free.py                    # leakage-free rerun script (main entry point)
├── scripts_make_fig2.py                   # generate Figure 2 (RMSE by horizon)
├── src/                                   # shared, documented code
│   ├── metrics.py                # RMSE, MAE, Diebold–Mariano (HLN-corrected)
│   ├── cv.py                     # expanding-window CV + baselines
│   ├── models.py                 # 8 model factories + ML tuning + predict_interval/oracle hooks
│   ├── features.py               # exogenous forecasting (ARIMA 1,0,0)
│   ├── weather.py                # seasonal phenological-window aggregation
│   └── plotting.py               # chart style (all charts render inline)
└── data/                         # committed (≈360K) so the repo runs offline
    ├── raw/                      # frozen Met Office series + manifest
    ├── processed/                # modelling table (single downstream input)
    ├── expected/                 # canonical outputs for verification
    ├── thesis_reference/         # archived original thesis numbers
    └── outputs/                  # result CSVs + decision guide + charts
```

## Quick Start (Docker)

```bash
# Build the image
docker build -t uk-wheat-forecast .

# Run the leakage-free pipeline (tunes on 1980–2000, evaluates 2001–2024)
docker run --rm -v $(pwd)/data:/app/data uk-wheat-forecast python run_leakage_free.py

# Generate Figure 2
docker run --rm -v $(pwd)/data:/app/data uk-wheat-forecast python scripts_make_fig2.py

# Or use docker-compose (persists data, keeps container for interactive use)
docker-compose up --build
docker-compose run --rm wheat-forecast python run_leakage_free.py
```

## Run on Google Colab

The whole pipeline runs in Google Colab with a single notebook:

> [Open `uk_wheat_pipeline_full.ipynb` in Colab](https://colab.research.google.com/github/Dickuta/msc-uk-wheat-forecast/blob/master/uk_wheat_pipeline_full.ipynb)

From the Colab menu choose **Runtime → Run all**. It clones this repository,
installs the pinned `requirements.txt` dependencies (auto-restarting the
runtime once so numpy loads cleanly), then executes the five stages in order.
Everything the pipeline needs — including the frozen raw Met Office files in
`data/raw/` — is committed to the repo, so **no network downloads are required**
once cloned; stage 01 detects the frozen copies and skips the download.

Expect roughly 10–20 minutes on a standard Colab CPU runtime (stage 05 runs the
full expanding-window CV across 8 models).

## Run the Leakage-Free Notebook

The notebook `uk_wheat_pipeline_leakage_free.ipynb` mirrors the `run_leakage_free.py` script with **composable, inspectable stages**. Run it in Colab, VSCode, Jupyter, or Docker:

```bash
# In Docker (with Jupyter)
docker run --rm -p 8888:8888 -v $(pwd):/app -v $(pwd)/data:/app/data \
  uk-wheat-forecast jupyter notebook --ip=0.0.0.0 --no-browser --allow-root
# Then open uk_wheat_pipeline_leakage_free.ipynb
```

Each cell runs one pipeline stage with progress output:
1. **Environment setup** (Colab/local detection, repo clone)
2. **Dependencies** (uv/pip, pyproject.toml)
3. **Data verification** (checks committed bundle)
4. **Load & prepare initial window** (1980–2000)
5. **Tune models** (leakage-free: RF, XGBoost, hybrid on initial window only)
6. **Baselines** (Climatology, Naive RandomWalk)
7. **Expanding-window CV** (8 models, 2001–2024)
8. **DM tests** (HLN-corrected, 28 pairs × 4 horizons × 2 losses)
9. **Oracle & climatology** (5 exog models)
10. **Save results** (writes all CSVs)
11. **Generate Figure 2**
12. **Verify against canonical outputs**

## Local Run (without Docker)

```bash
# Install dependencies (Python 3.12+ required for numpy==2.5.1)
pip install -e ".[dev]"

# Run the leakage-free pipeline
python run_leakage_free.py

# Generate Figure 2
python scripts_make_fig2.py

# Or run the notebook
jupyter notebook uk_wheat_pipeline_leakage_free.ipynb
```

## Pipeline Outputs

The leakage-free rerun (`run_leakage_free.py`) produces:

| File | Description |
|------|-------------|
| `data/outputs/model_comparison_results_corrected.csv` | RMSE/MAE per model × horizon (10 models: 8 core + Climatology + Naive_RandomWalk) |
| `data/outputs/model_details_results_corrected.csv` | Per-test-year predictions (720 rows) |
| `data/outputs/dm_test_results.csv` | Diebold–Mariano tests (224 rows, HLN-corrected, both MSE & MAE) |
| `data/outputs/oracle_exogenous_results.csv` | Oracle vs climatology vs standard RMSE comparison |
| `data/outputs/Figure2_RMSE_horizons_corrected.png/.pdf` | Main results figure |

## How it works (Leakage-Free Protocol)

| Step | Description |
|------|-------------|
| **Initial window** | 1980–2000 (21 years) used for **all hyperparameter tuning** |
| **Tuning** | RF, XGBoost, hybrid XGBoost tuned via TimeSeriesSplit CV on initial window only |
| **Fixed params** | Best params frozen; no retuning during expanding-window evaluation |
| **Evaluation** | Expanding-window CV 2001–2024 (origins 2000→2023) |
| **Exogenous forecasts** | ARIMA(1,0,0) per covariate; climatology = training-window mean |
| **Oracle** | Observed future covariates (upper bound on information) |
| **DM tests** | HLN-corrected, both MSE & MAE, all 28 pairs × 4 horizons |

This addresses **Reviewer 2's critical leakage concern** (tuning on full 1980–2024 series).

## Dependencies

`pyproject.toml` pins exact versions used for thesis results
(including `numpy==2.5.1` which requires **Python ≥3.12**).
Install with `pip install -e ".[dev]"` or `uv pip install -e ".[dev]"`.

## Data Provenance

| Stage | Reads from | Writes to |
|-------|------------|-----------|
| 01 | Met Office UK Climate Series (or `data/raw/`) | `data/raw/` + `manifest.csv` |
| 02 | `data/raw/` + canonical blocks | modelling table |
| 03 | modelling table | inline charts |
| 04 | modelling table | feature demos |
| 05 | modelling table | result CSVs + charts |

* **Weather** — Met Office UK Climate Series (HadUK-Grid 1 km), OGL
* **Yield / policy dummies** — DEFRA/USDA national series + constructed indicators
* **Canonical vs UK-mean weather** — thesis uses warmer England-focused extraction; UK-mean rebuild quantified for transparency

## Reproducing Thesis Numbers

1. Run stages 01 → 05 in the notebook, **or** run `python run_leakage_free.py`
2. Final verification diffs outputs against `data/expected/`
3. Prints `ALL CHECKS PASSED` when every number matches
4. To regenerate `dm_test_results.csv` run full pipeline or: `python -c "import run_leakage_free as rlf; details = pd.read_csv('data/outputs/model_details_results_corrected.csv'); dm = rlf.run_dm_tests(details, rlf.config.MODEL_ORDER); dm.to_csv('data/outputs/dm_test_results.csv', index=False)"`

## Known Limitations & Disclosures

* **Leakage-free tuning is the recommended path.** `config.NESTED_TUNING=True` (default) tunes RF/XGBoost/hybrid on initial 1980–2000 window only, then fixed-parameter expanding-window evaluation 2001–2024. Legacy full-series tuning (`NESTED_TUNING=False`) retained only for reproducibility — explicitly leaky/optimistic.
* **Canonical vs UK-mean weather.** Thesis numbers use England-focused extraction not rebuildable from public UK-mean series. Canonical table kept as ground truth; difference quantified.
* **Hybrid oracle behaviour.** ARIMA+XGBoost RMSE increases under oracle (true weather) due to XGBoost extrapolation on out-of-distribution covariates — not a bug, a diagnostic of distribution shift.
* **Event dummy handling.** `cap_1992`, `cap_2005`, `ukraine_2022` forecast as last training value (persistence) in all exogenous paths; climatology averages them (fractional). Documented in methods.

## Directory Structure for Docker

```
# Host                          # Container
./data/                    →    /app/data/      (persistent, mounted)
./                         →    /app/           (source code, mounted)
```

Data outputs persist in `./data/outputs/` on the host.