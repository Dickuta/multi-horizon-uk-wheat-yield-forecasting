# UK Wheat Yield Forecasting - Reproducible Pipeline

Reproducible, leakage-free pipeline for UK national wheat yield forecasting (1980-2024).
The repo supports both a script interface (`run_leakage_free.py`) and a standalone notebook
(`run_leakage_free.ipynb`), with corrected outputs stored in `data/outputs/`.

```
uk_wheat_pipeline/
├── run_leakage_free.ipynb                 # standalone leakage-free notebook (tables/figures displayed inline)
├── run_leakage_free.py                    # leakage-free rerun script (main entry point)
├── config.py                              # paths, constants, and model/covariate configuration
├── pyproject.toml                         # project metadata/dependencies (single source of truth)
├── Dockerfile                             # container for reproducible runs
├── docker-compose.yml                     # compose config with volume mounts
├── scripts_make_fig2.py                   # generate Figure 2 (RMSE by horizon)
├── scripts_run_initial_window_leakage_free.py # initial-window rerun helper script
├── journal-update/                        # updated manuscript draft + supervisor feedback review
├── src/                                   # shared code
│   ├── metrics.py                         # RMSE, MAE, Diebold-Mariano (HLN-corrected)
│   ├── cv.py                              # expanding-window CV + baselines
│   ├── models.py                          # model factories/tuning + predict_interval/oracle hooks
│   ├── features.py                        # exogenous forecasting (ARIMA/climatology/oracle helpers)
│   ├── weather.py                         # seasonal phenological-window aggregation
│   └── plotting.py                        # chart style
└── data/
    ├── raw/                               # frozen Met Office source files + manifest
    ├── processed/                         # modelling table (single downstream input)
    ├── expected/                          # canonical/reference outputs for verification
    ├── thesis_reference/                  # archived original thesis numbers
    └── outputs/                           # corrected result CSVs, tables, figures, manuscript draft
```

## Quick Start (Docker)

```bash
# Build the image
docker build -t uk-wheat-forecast .

# Run the leakage-free pipeline (tunes on 1980-2000, evaluates 2001-2024)
docker run --rm -v $(pwd)/data:/app/data uk-wheat-forecast python run_leakage_free.py

# Generate Figure 2
docker run --rm -v $(pwd)/data:/app/data uk-wheat-forecast python scripts_make_fig2.py

# Or use docker-compose
docker-compose up --build
docker-compose run --rm wheat-forecast python run_leakage_free.py
```

## Run the Notebook

`run_leakage_free.ipynb` is the standalone notebook interface. It does not import `run_leakage_free.py`; it uses `config.py` and `src/` directly.

- Run cells in order to execute the leakage-free pipeline and regenerate outputs.
- The final display cell renders paper Tables 1-9 and supporting tables inline from `data/outputs/`.
- Figure 2 is generated/displayed by the Figure 2 cell (uses `scripts_make_fig2.py` and `data/outputs/Figure2_RMSE_horizons_corrected.png`).

## Run with Jupyter (Docker)

```bash
docker run --rm -p 8888:8888 -v $(pwd):/app -v $(pwd)/data:/app/data \
  uk-wheat-forecast jupyter notebook --ip=0.0.0.0 --no-browser --allow-root
# Then open run_leakage_free.ipynb
```

## Local Run (without Docker)

```bash
# Install dependencies (Python 3.12+)
pip install -e ".[dev]"
# or: uv sync --dev

# Run the leakage-free pipeline
python run_leakage_free.py

# Generate Figure 2
python scripts_make_fig2.py
```

## Pipeline Outputs

The leakage-free pipeline (`run_leakage_free.py` / `run_leakage_free.ipynb`) produces:

| File | Description |
|------|-------------|
| `data/outputs/model_comparison_results_corrected.csv` | RMSE/MAE per model x horizon (10 model rows incl. baselines) |
| `data/outputs/model_details_results_corrected.csv` | Per-test-year predictions |
| `data/outputs/dm_test_results.csv` | Diebold-Mariano tests (HLN-corrected, MSE & MAE, Bonferroni) |
| `data/outputs/oracle_exogenous_results.csv` | Std/Clim/Oracle covariate-condition RMSE comparison |
| `data/outputs/weather_forecast_skill_arima_vs_climatology.csv` | Direct covariate-forecast skill (ARIMA vs climatology) |
| `data/outputs/table1_seasonal_weather_windows.csv` ... `table9_*.csv` | Manuscript-ready table exports |
| `data/outputs/Figure2_RMSE_horizons_corrected.png/.pdf` | RMSE by horizon figure |
| `journal-update/Journal_version_REVISION_DRAFT_corrected.md` | Corrected manuscript draft (red-marked changes) |
| `journal-update/supervisor-feedback.md` | Supervisor feedback with review/corrections |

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

This addresses the leakage concern by ensuring no 2001-2024 test data is used for tuning/early stopping/residual generation.

## Dependencies

`pyproject.toml` pins exact versions used for thesis results
(including `numpy==2.5.1` which requires **Python ≥3.12**).
Install with `pip install -e ".[dev]"` or `uv pip install -e ".[dev]"`.

## Data Provenance

| Input | Source | Notes |
|---|---|---|
| Yield | DEFRA national wheat yield series | `data/processed/uk_wheat_yield_1980_2024.csv` |
| Weather | Met Office UK climate series (frozen raw files) | Seasonal harvest-year windows in processed modelling table |
| Event dummies | Constructed (`cap_1992`, `cap_2005`, `ukraine_2022`) | One-year pulse indicators |

* Weather: Met Office UK climate series (frozen raw files in `data/raw/`)
* Yield: DEFRA national wheat yield series
* Policy/shock indicators: constructed event dummies (`cap_1992`, `cap_2005`, `ukraine_2022`)

## Reproducing Corrected Results

1. Run `python run_leakage_free.py` (or execute `run_leakage_free.ipynb`).
2. Confirm outputs in `data/outputs/` (comparison/details/DM/oracle/weather-skill/table CSVs).
3. Open/run the notebook display cell to render Tables 1-9 inline.
4. Use `journal-update/Journal_version_REVISION_DRAFT_corrected.md` as the corrected manuscript draft.`

## Known Limitations & Disclosures

* **Leakage-free protocol (reported).** RF/XGBoost/hybrid XGBoost stage are tuned on the initial 1980-2000 window only, then fixed for 2001-2024 expanding-window evaluation.
* **Event dummy handling.** `cap_1992`, `cap_2005`, `ukraine_2022` are one-year pulse indicators and are carried forward as last-known training values in ARIMA/climatology/oracle covariate paths.
* **Weather windows.** Seasonal windows are harvest-year aligned (autumn/winter include prior-calendar-year months) and are defined in `config.SEASON_WINDOWS`.
* **Hybrid oracle behaviour.** ARIMA+XGBoost can worsen under observed future weather due to residual-stage distribution shift/extrapolation; this is a diagnostic result, not a bug.
* **Statistical significance.** Use DM + Bonferroni outputs before claiming model superiority; leading-model differences are not statistically significant.

## Directory Structure for Docker

```
# Host                          # Container
./data/                    →    /app/data/      (persistent, mounted)
./                         →    /app/           (source code, mounted)
```

Data outputs persist in `./data/outputs/` on the host.