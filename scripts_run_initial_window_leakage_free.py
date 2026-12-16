"""Leakage-free initial-window rerun (top-down entry point).

This script mirrors the stage-05 pipeline flow of
``uk_wheat_pipeline_full.ipynb`` (setup -> baselines -> statistical models
-> ML models -> results -> DM tests -> oracle experiment -> Ljung-Box),
with one protocol change: ML hyperparameters are tuned once on the initial
training window only (1980-2000) and then held fixed, instead of on the
full series.

Pipeline mapping (notebook section -> function here)
----------------------------------------------------
    §5.1  Setup                    -> load_modelling_table()
    §5.3  Baselines                -> run_baselines()
    §5.4  Statistical models       -> run_statistical_models()
    §5.5  ML models                -> run_ml_models()  (tuning inside, via
                                      tune_initial_window())
    §5.6  Results                  -> assemble_results()  (validate + concat;
                                      no plots -- headless CSV script)
    §5.7  DM tests                 -> compute_dm_tests()
    §5.9  Oracle experiment        -> run_oracle_experiment()
                                      + build_oracle_table()
    §5.10 Ljung-Box diagnostics    -> compute_ljung_box_diagnostics()

Deliberately omitted notebook-only stages: §5.6/§5.7 plots (visualisation),
§5.8 prediction-interval coverage (separate experiment, unchanged in the
notebook), §5.11 verification against ``data/expected/`` (those canonical
numbers come from the legacy full-series tuning, so a leakage-free rerun
differs from them by design), and §5.12-5.13 decision guide/summary
(notebook deliverables). Stages 01-04 (data acquisition, modelling table,
EDA, features) are upstream notebook stages; this script starts from the
modelling table they produce.

Protocol
--------
* Tune RandomForest / XGBoost / ARIMA+XGBoost hyperparameters once, on the
  initial training window only (``year <= config.INITIAL_TRAIN_END``, i.e.
  1980-2000), with time-series CV inside that window.
* Keep those parameters fixed for the expanding-window evaluation
  (first test year 2001, horizons 1-4 years). No test/future data is used
  for tuning, covariate forecasting, or residual generation.
* Re-run the exogenous models with (a) oracle covariates (observed future
  weather; event dummies persist their last training value) and
  (b) climatology covariates (training-window mean; event dummies persist).

Run from the repository root:

    python scripts_run_initial_window_leakage_free.py

Writes the files in ``config.OUTPUT_FILES`` (comparison, details,
DM tests, oracle/climatology, Ljung-Box). Prophet is slow (changepoint
selection by rolling CV per origin); progress lines are printed with
``flush=True`` so a long Prophet stage is visible in the VS Code
terminal, not a hang.
"""
import logging
import traceback
import warnings
from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")
# Prophet's Stan backend otherwise floods stdout with one INFO line per fit.
# cmdstanpy resets its logger level on import, so setLevel() alone is not
# enough -- disable its logging explicitly (best-effort: older versions).
for _name in ("cmdstanpy", "prophet"):
    logging.getLogger(_name).setLevel(logging.WARNING)
try:
    import cmdstanpy

    cmdstanpy.disable_logging()
except Exception:  # pragma: no cover - cmdstanpy API differs by version
    pass

import config
from src.cv import ExpandingWindowCV, evaluate_baseline
from src.features import forecast_exogenous_climatology, oracle_forecast_factory
from src.metrics import diebold_mariano, mae, rmse
from src.models import (
    arima_factory,
    arimax_factory,
    fit_best_arima,
    make_hybrid_factory,
    make_rf_factory,
    make_xgb_factory,
    persistence_factory,
    prophet_factory,
    reset_fit_cache,
    sarima_factory,
    tune_rf,
    tune_xgb,
)

EXPECTED_DETAIL_ROWS = 90  # h1:24 + h2:23 + h3:22 + h4:21 test years
BASELINE_MODELS = ("Climatology", "Naive_RandomWalk")

ModelSpec = tuple[str, Callable]  # (display name, factory)


@dataclass(frozen=True)
class TunedParams:
    """Hyperparameters tuned once on the initial window, then held fixed."""

    rf_params: dict
    xgb_params: dict
    xgb_hybrid_params: dict


# --------------------------------------------------------------------------- #
# §5.1 Setup: load + validate the modelling table
# --------------------------------------------------------------------------- #
def load_modelling_table(path=config.MODEL_TABLE_FILE) -> pd.DataFrame:
    """Load the modelling table and check it can support the protocol."""
    data = pd.read_csv(path)
    required = ["year", "yield_t_ha", *config.COVARIATE_COLS]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Modelling table is missing columns: {missing}")
    if data["year"].min() > config.INITIAL_TRAIN_END:
        raise ValueError("Modelling table starts after INITIAL_TRAIN_END")
    return data


# --------------------------------------------------------------------------- #
# §5.3 Baselines
# --------------------------------------------------------------------------- #
def _climatology(train_df: pd.DataFrame) -> float:
    return train_df["yield_t_ha"].mean()


def _random_walk(train_df: pd.DataFrame) -> float:
    return train_df["yield_t_ha"].iloc[-1]


def run_baselines(data: pd.DataFrame) -> pd.DataFrame:
    """Climatology and naive random-walk summaries for every horizon."""
    baselines = {"Climatology": _climatology, "Naive_RandomWalk": _random_walk}
    rows = []
    for horizon in config.HORIZONS:
        for name, fn in baselines.items():
            y_true, y_pred = evaluate_baseline(data, horizon, fn, config.INITIAL_TRAIN_END)
            rows.append(
                {
                    "model": name,
                    "horizon": horizon,
                    "rmse": rmse(y_true, y_pred),
                    "mae": mae(y_true, y_pred),
                    "n_test": len(y_true),
                    "avg_train_time_s": 0.0,
                    "avg_peak_memory_mb": 0.0,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Shared evaluation helper (used by §5.4 and §5.5)
# --------------------------------------------------------------------------- #
def _write_partial(summaries: list[pd.DataFrame], details: list[pd.DataFrame]) -> None:
    """Checkpoint partial results so a crash mid-run keeps finished models."""
    pd.concat(summaries, ignore_index=True).to_csv(
        config.OUTPUT_DIR / "model_comparison_results_corrected_partial.csv", index=False
    )
    if details:
        pd.concat(details, ignore_index=True).to_csv(
            config.OUTPUT_DIR / "model_details_results_corrected_partial.csv", index=False
        )


def _evaluate_specs(
    data: pd.DataFrame,
    specs: list[ModelSpec],
    summaries: list[pd.DataFrame],
    details: list[pd.DataFrame],
    stage_label: str,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Append expanding-window CV results for ``specs`` to the shared lists.

    Raises ``RuntimeError`` naming every failed model, after attempting all
    of them (so one failure does not hide the state of the others).
    """
    failures: list[str] = []
    for name, factory in specs:
        print(f"Running {name} ...", flush=True)
        try:
            cv = ExpandingWindowCV(data, factory, name)
            summaries.append(cv.evaluate())
            d = pd.DataFrame(cv.results)
            details.append(d)
            _write_partial(summaries, details)
            print(f"{name} done ({len(d)} rows)", flush=True)
        except Exception:
            failures.append(name)
            print(f"{name} FAILED", flush=True)
            traceback.print_exc()

    if failures:
        raise RuntimeError(f"{stage_label} failed for: {failures}")
    return summaries, details


# --------------------------------------------------------------------------- #
# §5.4 Statistical models
# --------------------------------------------------------------------------- #
def make_statistical_models() -> list[ModelSpec]:
    """The five statistical model families (notebook §5.4 list)."""
    return [
        ("Persistence", persistence_factory),
        ("ARIMA", arima_factory),
        ("SARIMA", sarima_factory),
        ("ARIMAX", arimax_factory),
        ("Prophet", prophet_factory),
    ]


def run_statistical_models(
    data: pd.DataFrame,
    summaries: list[pd.DataFrame],
    details: list[pd.DataFrame],
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Evaluate the statistical models, appending to the shared lists."""
    return _evaluate_specs(data, make_statistical_models(), summaries, details, "Statistical models")


# --------------------------------------------------------------------------- #
# §5.5 ML models (initial-window tuning happens inside this stage)
# --------------------------------------------------------------------------- #
def _initial_window(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Covariate matrix and target for years <= INITIAL_TRAIN_END only."""
    train0 = data[data["year"] <= config.INITIAL_TRAIN_END]
    return train0[config.COVARIATE_COLS].values, train0["yield_t_ha"].values


def _hybrid_residuals(y0: np.ndarray) -> np.ndarray:
    """In-sample ARIMA residuals on the initial window (hybrid target)."""
    arima0 = fit_best_arima(y0, range(0, 4), range(0, 2), range(0, 4))
    fitted0 = np.asarray(arima0.fittedvalues, dtype=float)
    if len(fitted0) != len(y0):
        raise ValueError(f"ARIMA fittedvalues length {len(fitted0)} != y0 length {len(y0)}")
    return y0 - fitted0


def tune_initial_window(data: pd.DataFrame) -> TunedParams:
    """Tune RF / XGBoost / hybrid XGBoost on the initial window only."""
    X0, y0 = _initial_window(data)
    train_years = data.loc[data["year"] <= config.INITIAL_TRAIN_END, "year"]
    tscv = TimeSeriesSplit(n_splits=config.TSCV_N_SPLITS)

    print(f"Tuning on initial window {train_years.min()}-{train_years.max()} ...", flush=True)
    params = TunedParams(
        rf_params=tune_rf(X0, y0, tscv),
        xgb_hybrid_params=tune_xgb(X0, _hybrid_residuals(y0), tscv),
        xgb_params=tune_xgb(X0, y0, tscv),
    )
    print("Tuning done.", flush=True)
    return params


def make_ml_models(params: TunedParams) -> list[ModelSpec]:
    """The three ML models with fixed, pre-tuned hyperparameters."""
    return [
        ("RandomForest", make_rf_factory(params.rf_params)),
        ("XGBoost", make_xgb_factory(params.xgb_params)),
        ("ARIMA+XGBoost", make_hybrid_factory(params.xgb_hybrid_params)),
    ]


def run_ml_models(
    data: pd.DataFrame,
    summaries: list[pd.DataFrame],
    details: list[pd.DataFrame],
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], TunedParams]:
    """Tune on the initial window, then evaluate the ML models.

    Mirrors notebook §5.5 ``run_ml_models`` (which returns the tuned
    parameters for reuse in §5.9), but always uses the leakage-free
    initial-window tuning branch.
    """
    params = tune_initial_window(data)
    summaries, details = _evaluate_specs(
        data, make_ml_models(params), summaries, details, "ML models"
    )
    return summaries, details, params


# --------------------------------------------------------------------------- #
# §5.6 Results assembly (validation + concatenation; plotting is notebook-only)
# --------------------------------------------------------------------------- #
def validate_main_results(
    comparison: pd.DataFrame, details_df: pd.DataFrame, model_names: list[str]
) -> None:
    """Check the main tables cover every expected model/row before writing."""
    present = set(comparison["model"])
    expected = set(BASELINE_MODELS) | set(model_names)
    if present != expected:
        raise RuntimeError(f"Comparison models {sorted(present)} != expected {sorted(expected)}")
    counts = details_df.groupby("model").size()
    bad = counts[counts != EXPECTED_DETAIL_ROWS]
    if len(bad):
        raise RuntimeError(f"Unexpected detail row counts:\n{bad}")


def assemble_results(
    summaries: list[pd.DataFrame],
    details: list[pd.DataFrame],
    model_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate the per-model tables and validate them (notebook §5.6)."""
    comparison = pd.concat(summaries, ignore_index=True)
    details_df = pd.concat(details, ignore_index=True)
    validate_main_results(comparison, details_df, model_names)
    return comparison, details_df


# --------------------------------------------------------------------------- #
# §5.7 Diebold-Mariano tests
# --------------------------------------------------------------------------- #
def _dm_rows_for_horizon(details_h: pd.DataFrame, horizon: int, models_list: list[str]) -> list[dict]:
    """All pairwise DM rows (MSE + MAE) for one horizon."""
    pivot_h = details_h.pivot(index="test_year", columns="model", values="y_pred")
    actuals = details_h.groupby("test_year")["y_true"].first()
    merged = pivot_h.join(actuals.rename("actual"))
    rows = []
    for i, m1 in enumerate(models_list):
        for m2 in models_list[i + 1:]:
            sub = merged[["actual", m1, m2]].dropna()
            if len(sub) < 5:
                continue
            for loss in ("MSE", "MAE"):
                stat, pval = diebold_mariano(
                    sub["actual"].values, sub[m1].values, sub[m2].values, loss=loss, h=horizon
                )
                rows.append(
                    {
                        "horizon": horizon,
                        "model_1": m1,
                        "model_2": m2,
                        "loss": loss,
                        "dm_stat": stat,
                        "p_value": pval,
                        "n": len(sub),
                        "sig_0_05": bool(pval < 0.05),
                    }
                )
    return rows


def compute_dm_tests(details_df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Diebold-Mariano table over the eight main models, per horizon."""
    rows: list[dict] = []
    for horizon in config.HORIZONS:
        details_h = details_df[details_df["horizon"] == horizon]
        present = set(details_h["model"])
        models_list = [
            m for m in config.MODEL_ORDER if m in present and m not in BASELINE_MODELS
        ]
        rows.extend(_dm_rows_for_horizon(details_h, horizon, models_list))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# §5.9 Oracle + climatology exogenous experiment
# --------------------------------------------------------------------------- #
def make_exog_models(params: TunedParams) -> list[ModelSpec]:
    """Covariate-driven models used in the oracle/climatology experiment."""
    return [
        ("ARIMAX", arimax_factory),
        ("RandomForest", make_rf_factory(params.rf_params)),
        ("XGBoost", make_xgb_factory(params.xgb_params)),
        ("ARIMA+XGBoost", make_hybrid_factory(params.xgb_hybrid_params)),
        ("Prophet", prophet_factory),
    ]


def _evaluate_with_covariates(data, factory, name, covariate_fc) -> pd.DataFrame:
    """One expanding-window run with a specific future-covariate function."""
    return ExpandingWindowCV(
        data, partial(factory, oracle_fc=covariate_fc), name
    ).evaluate()


def run_oracle_experiment(
    data: pd.DataFrame, params: TunedParams
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Re-run the exogenous models under oracle and climatology covariates.

    No ``reset_fit_cache()`` here: fits are reused from §5.4/§5.5 (they do
    not depend on ``oracle_fc``); only prediction-time covariates change.
    Returns ``(oracle_summaries, climatology_summaries)``.
    """
    oracle_fc = oracle_forecast_factory(data, covariate_cols=config.COVARIATE_COLS)
    oracle_summaries: list[pd.DataFrame] = []
    clim_summaries: list[pd.DataFrame] = []
    failures: list[str] = []

    for name, factory in make_exog_models(params):
        print(f"Oracle/climatology: {name} ...", flush=True)
        try:
            oracle_summaries.append(_evaluate_with_covariates(data, factory, name, oracle_fc))
            print(f"  {name} oracle done", flush=True)
            clim_summaries.append(
                _evaluate_with_covariates(data, factory, name, forecast_exogenous_climatology)
            )
            print(f"  {name} climatology done", flush=True)
        except Exception:
            failures.append(f"oracle/clim:{name}")
            print(f"oracle/clim FAILED {name}", flush=True)
            traceback.print_exc()

    if failures:
        raise RuntimeError(f"Oracle/climatology stage failed for: {failures}")
    if not oracle_summaries or not clim_summaries:
        raise RuntimeError("Oracle/climatology stage produced no summaries")
    return oracle_summaries, clim_summaries


def _combined_rmse(summaries: list[pd.DataFrame], column: str) -> pd.DataFrame:
    """Stack per-model summaries into a (model, horizon, <column>) table."""
    return pd.concat(summaries, ignore_index=True).rename(
        columns={"rmse": column}
    )[["model", "horizon", column]]


def _add_arima_rows(table: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    """ARIMA uses no covariates: its oracle/climatology RMSEs equal standard."""
    arima_rows = comparison.loc[
        comparison["model"] == "ARIMA", ["model", "horizon", "rmse"]
    ].copy()
    arima_rows["climatology_rmse"] = arima_rows["rmse"]
    arima_rows["oracle_rmse"] = arima_rows["rmse"]
    arima_rows["oracle_improvement_pct"] = 0.0
    arima_rows["climatology_improvement_pct"] = 0.0
    return pd.concat([table, arima_rows[table.columns]], ignore_index=True)


def build_oracle_table(
    comparison: pd.DataFrame,
    oracle_summaries: list[pd.DataFrame],
    clim_summaries: list[pd.DataFrame],
) -> pd.DataFrame:
    """Assemble the 24-row (6 models x 4 horizons) oracle/climatology table."""
    exog_names = list(dict.fromkeys(
        model for s in oracle_summaries for model in s["model"].unique()
    ))
    merged = (
        comparison[comparison["model"].isin(exog_names)]
        .merge(_combined_rmse(oracle_summaries, "oracle_rmse"), on=["model", "horizon"], how="left")
        .merge(_combined_rmse(clim_summaries, "climatology_rmse"), on=["model", "horizon"], how="left")
    )
    merged["oracle_improvement_pct"] = (
        (merged["rmse"] - merged["oracle_rmse"]) / merged["rmse"] * 100
    ).round(2)
    merged["climatology_improvement_pct"] = (
        (merged["rmse"] - merged["climatology_rmse"]) / merged["rmse"] * 100
    ).round(2)
    columns = [
        "model", "horizon", "rmse", "climatology_rmse", "oracle_rmse",
        "oracle_improvement_pct", "climatology_improvement_pct",
    ]
    result = _add_arima_rows(merged[columns], comparison)
    if result.duplicated(subset=["model", "horizon"]).any() or result["oracle_rmse"].isna().any():
        raise RuntimeError("Oracle result table has duplicate keys or missing oracle RMSEs")
    return result


# --------------------------------------------------------------------------- #
# §5.10 ARIMA residual diagnostics (Ljung-Box)
# --------------------------------------------------------------------------- #
def compute_ljung_box_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    """Ljung-Box (lag 5) on ARIMA residuals across every expanding window.

    Uses ``src.models.arima_factory`` (identical AICc selection to the main
    comparison, fits reused from cache) and the same residual definition as
    the hybrid (``y - fittedvalues``). Mirrors notebook §5.10.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    rows = []
    for train_end in range(config.INITIAL_TRAIN_END, int(data["year"].max())):
        train_df = data[data["year"] <= train_end]
        predictor = arima_factory(train_df, None)
        y = train_df["yield_t_ha"].values
        resid = y - predictor.fitted.fittedvalues
        lb = acorr_ljungbox(resid, lags=5, return_df=True)
        p5 = float(lb["lb_pvalue"].iloc[-1])
        rows.append(
            {
                "origin": train_end,
                "order": str(tuple(predictor.fitted.model.order)),
                "n_train": len(y),
                "lb_stat_lag5": round(float(lb["lb_stat"].iloc[-1]), 4),
                "lb_pvalue_lag5": round(p5, 4),
                "significant_005": bool(p5 < 0.05),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Orchestration: notebook Stage-05 flow (§5.1 -> §5.3 -> ... -> §5.10)
# --------------------------------------------------------------------------- #
def main() -> None:
    """Run the full leakage-free pipeline, stage by stage (§5.1-§5.10)."""
    np.random.seed(config.SEED)

    # §5.1 Setup
    data = load_modelling_table()
    # Reset the fit cache ONCE here (as the notebook does), so the main and
    # oracle phases share fits instead of expensively refitting Prophet.
    reset_fit_cache()

    # §5.3 Baselines -> §5.4 Statistical models -> §5.5 ML models (tunes inside)
    summaries: list[pd.DataFrame] = [run_baselines(data)]
    details: list[pd.DataFrame] = []
    summaries, details = run_statistical_models(data, summaries, details)
    summaries, details, params = run_ml_models(data, summaries, details)

    # §5.6 Assemble, validate, write the main tables
    model_names = [n for n, _ in make_statistical_models()] + [n for n, _ in make_ml_models(params)]
    comparison, details_df = assemble_results(summaries, details, model_names)
    comparison.to_csv(config.OUTPUT_FILES["comparison"], index=False)
    details_df.to_csv(config.OUTPUT_FILES["details"], index=False)
    print(
        f"Wrote {config.OUTPUT_FILES['comparison'].name} and "
        f"{config.OUTPUT_FILES['details'].name}",
        flush=True,
    )

    # §5.7 Diebold-Mariano tests
    dm_df = compute_dm_tests(details_df)
    dm_df.to_csv(config.OUTPUT_FILES["dm_tests"], index=False)
    print(f"DM done ({len(dm_df)} rows) -> {config.OUTPUT_FILES['dm_tests'].name}", flush=True)

    # §5.9 Oracle / climatology experiment
    oracle_summaries, clim_summaries = run_oracle_experiment(data, params)
    oracle_table = build_oracle_table(comparison, oracle_summaries, clim_summaries)
    oracle_table.to_csv(config.OUTPUT_FILES["oracle"], index=False)
    print(
        f"Oracle/climatology done ({len(oracle_table)} rows) -> "
        f"{config.OUTPUT_FILES['oracle'].name}",
        flush=True,
    )

    # §5.10 Ljung-Box residual diagnostics
    lb_df = compute_ljung_box_diagnostics(data)
    lb_df.to_csv(config.OUTPUT_FILES["arima_residual_ljungbox"], index=False)
    print(
        f"Ljung-Box done ({len(lb_df)} windows, median p = "
        f"{lb_df['lb_pvalue_lag5'].median():.2f}) -> "
        f"{config.OUTPUT_FILES['arima_residual_ljungbox'].name}",
        flush=True,
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
