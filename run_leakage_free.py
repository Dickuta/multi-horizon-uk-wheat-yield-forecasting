#!/usr/bin/env python
"""
Leakage-free initial-window rerun for UK wheat yield forecasting.

Tunes RF/XGBoost/hybrid on 1980–2000 window only, then runs expanding-window
evaluation 2001–2024. Includes baselines, DM tests, oracle & climatology experiments.
"""

from __future__ import annotations

import traceback
import warnings
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import config
from src.cv import ExpandingWindowCV, evaluate_baseline
from src.features import forecast_exogenous_climatology, oracle_forecast_factory
from src.metrics import rmse, mae, diebold_mariano
from src.models import (
    reset_fit_cache,
    persistence_factory,
    arima_factory,
    sarima_factory,
    arimax_factory,
    prophet_factory,
    make_rf_factory,
    make_xgb_factory,
    make_hybrid_factory,
    tune_rf,
    tune_xgb,
    fit_best_arima,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data loading & preparation
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """Load the modelling table."""
    return pd.read_csv(config.MODEL_TABLE_FILE)


def prepare_initial_window(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, TimeSeriesSplit]:
    """
    Extract initial training window (1980–INITIAL_TRAIN_END) for hyperparameter tuning.
    
    Returns:
        X0: Covariate matrix for initial window
        y0: Target vector for initial window
        tscv: TimeSeriesSplit for cross-validation
    """
    train0 = data[data["year"] <= config.INITIAL_TRAIN_END].copy()
    X0 = train0[config.COVARIATE_COLS].values
    y0 = train0["yield_t_ha"].values
    tscv = TimeSeriesSplit(n_splits=config.TSCV_N_SPLITS)
    return X0, y0, tscv


# ---------------------------------------------------------------------------
# Hyperparameter tuning (leakage-free: initial window only)
# ---------------------------------------------------------------------------

def tune_models(X0: np.ndarray, y0: np.ndarray, tscv: TimeSeriesSplit, verbose: bool = True) -> dict[str, Any]:
    """
    Tune all ML models on the initial training window only.
    
    This is the key leakage-free step: no test data (2001–2024) is used for tuning.
    """
    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)
    
    log("[3/7] Tuning models (initial window only — leakage-free)...")
    log("   Estimated time: 2–5 minutes.")
    
    rf_params = tune_rf(X0, y0, tscv)
    
    # Fit ARIMA on initial window for hybrid residuals
    arima0 = fit_best_arima(y0, range(0, 4), range(0, 2), range(0, 4))
    resid0 = y0 - arima0.fittedvalues
    
    xgb_hybrid_params = tune_xgb(X0, np.asarray(resid0), tscv)
    xgb_params = tune_xgb(X0, y0, tscv)
    
    log("   Tuning complete.")
    
    return {
        "rf_params": rf_params,
        "xgb_params": xgb_params,
        "xgb_hybrid_params": xgb_hybrid_params,
    }


# ---------------------------------------------------------------------------
# Baseline evaluation
# ---------------------------------------------------------------------------

def run_baselines(data: pd.DataFrame) -> pd.DataFrame:
    """Evaluate Climatology and Naive RandomWalk baselines for all horizons."""
    rows = []
    for horizon in config.HORIZONS:
        for name, fn in [
            ("Climatology", lambda tr: tr["yield_t_ha"].mean()),
            ("Naive_RandomWalk", lambda tr: tr["yield_t_ha"].iloc[-1]),
        ]:
            y_true, y_pred = evaluate_baseline(data, horizon, fn, config.INITIAL_TRAIN_END)
            rows.append({
                "model": name,
                "horizon": horizon,
                "rmse": rmse(y_true, y_pred),
                "mae": mae(y_true, y_pred),
                "n_test": len(y_true),
                "avg_train_time_s": 0.0,
                "avg_peak_memory_mb": 0.0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main model evaluation (expanding-window CV)
# ---------------------------------------------------------------------------

def build_model_factories(tuned_params: dict[str, Any]) -> list[tuple[str, Any]]:
    """Create model factories with tuned hyperparameters."""
    return [
        ("Persistence", persistence_factory),
        ("ARIMA", arima_factory),
        ("SARIMA", sarima_factory),
        ("ARIMAX", arimax_factory),
        ("RandomForest", make_rf_factory(tuned_params["rf_params"])),
        ("XGBoost", make_xgb_factory(tuned_params["xgb_params"])),
        ("ARIMA+XGBoost", make_hybrid_factory(tuned_params["xgb_hybrid_params"])),
        ("Prophet", prophet_factory),
    ]


def evaluate_model(name: str, factory: Any, data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Evaluate a single model with expanding-window CV."""
    try:
        reset_fit_cache()
        cv = ExpandingWindowCV(data, factory, name)
        summary = cv.evaluate()
        details = pd.DataFrame(cv.results)
        print(f"{name} done, {len(details)} rows", flush=True)
        return summary, details
    except Exception:
        print(f"{name} FAILED", flush=True)
        traceback.print_exc()
        return None


def run_all_models(data: pd.DataFrame, baselines_df: pd.DataFrame, tuned_params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run expanding-window CV for all models and combine with baselines."""
    summaries = [baselines_df]
    details_list = []
    
    factories = build_model_factories(tuned_params)
    
    for name, factory in factories:
        result = evaluate_model(name, factory, data)
        if result is not None:
            summary, details = result
            summaries.append(summary)
            details_list.append(details)
            
            # Write partial results for progress tracking
            pd.concat(summaries, ignore_index=True).to_csv(
                config.OUTPUT_DIR / "model_comparison_results_corrected_partial.csv", index=False
            )
            pd.concat(details_list, ignore_index=True).to_csv(
                config.OUTPUT_DIR / "model_details_results_corrected_partial.csv", index=False
            )
    
    comparison = pd.concat(summaries, ignore_index=True)
    details_df = pd.concat(details_list, ignore_index=True)
    return comparison, details_df


# ---------------------------------------------------------------------------
# Diebold-Mariano tests
# ---------------------------------------------------------------------------

def run_dm_tests(details_df: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    """Compute Diebold-Mariano tests for all model pairs at each horizon."""
    dm_rows = []
    
    for horizon in config.HORIZONS:
        # Pivot predictions: rows=test_year, cols=model
        pivot_h = details_df[details_df["horizon"] == horizon].pivot(
            index="test_year", columns="model", values="y_pred"
        )
        actuals = details_df[details_df["horizon"] == horizon].groupby("test_year")["y_true"].first()
        merged = pivot_h.join(actuals.rename("actual"))
        
        # Only test models that exist and exclude baselines
        models_list = [m for m in model_order if m in merged.columns and m not in ("Naive_RandomWalk", "Climatology")]
        
        for i, m1 in enumerate(models_list):
            for m2 in models_list[i + 1:]:
                sub = merged[["actual", m1, m2]].dropna()
                if len(sub) < 5:
                    continue
                for loss in ["MSE", "MAE"]:
                    stat, pval = diebold_mariano(
                        sub["actual"].values, sub[m1].values, sub[m2].values, loss=loss, h=horizon
                    )
                    dm_rows.append({
                        "horizon": horizon,
                        "model_1": m1,
                        "model_2": m2,
                        "loss": loss,
                        "dm_stat": stat,
                        "p_value": pval,
                        "n": len(sub),
                        "sig_0_05": bool(pval < 0.05),
                    })
    
    return pd.DataFrame(dm_rows)


# ---------------------------------------------------------------------------
# Oracle & Climatology experiments
# ---------------------------------------------------------------------------

def run_oracle_climatology(
    data: pd.DataFrame,
    comparison: pd.DataFrame,
    tuned_params: dict[str, Any],
) -> pd.DataFrame:
    """Run oracle (true future covariates) and climatology (historical mean) experiments."""
    oracle_fc = oracle_forecast_factory(data, covariate_cols=config.COVARIATE_COLS)
    clim_fc = forecast_exogenous_climatology
    
    exog_specs = [
        ("ARIMAX", arimax_factory),
        ("RandomForest", make_rf_factory(tuned_params["rf_params"])),
        ("XGBoost", make_xgb_factory(tuned_params["xgb_params"])),
        ("ARIMA+XGBoost", make_hybrid_factory(tuned_params["xgb_hybrid_params"])),
        ("Prophet", prophet_factory),
    ]
    
    oracle_summaries = []
    clim_summaries = []
    
    for name, factory in exog_specs:
        try:
            reset_fit_cache()
            oracle_summaries.append(ExpandingWindowCV(data, partial(factory, oracle_fc=oracle_fc), name).evaluate())
            reset_fit_cache()
            clim_summaries.append(ExpandingWindowCV(data, partial(factory, oracle_fc=clim_fc), name).evaluate())
            print(f"oracle/clim {name}", flush=True)
        except Exception:
            print(f"oracle/clim FAILED {name}", flush=True)
            traceback.print_exc()
    
    if not oracle_summaries:
        return pd.DataFrame()
    
    # Combine oracle results
    oracle_combined = pd.concat(oracle_summaries, ignore_index=True).rename(
        columns={"rmse": "oracle_rmse"}
    )[["model", "horizon", "oracle_rmse"]]
    
    clim_combined = pd.concat(clim_summaries, ignore_index=True).rename(
        columns={"rmse": "climatology_rmse"}
    )[["model", "horizon", "climatology_rmse"]]
    
    # Merge with main comparison
    merged = comparison.merge(oracle_combined, on=["model", "horizon"], how="left").merge(
        clim_combined, on=["model", "horizon"], how="left"
    )
    
    merged["oracle_improvement_pct"] = (
        (merged["rmse"] - merged["oracle_rmse"]) / merged["rmse"] * 100
    ).round(2)
    merged["climatology_improvement_pct"] = (
        (merged["rmse"] - merged["climatology_rmse"]) / merged["rmse"] * 100
    ).round(2)
    
    out = merged[["model", "horizon", "rmse", "climatology_rmse", "oracle_rmse",
                  "oracle_improvement_pct", "climatology_improvement_pct"]]
    
    # Add ARIMA (no exogenous covariates) with zero improvement
    rows = out.to_dict("records")
    for _, row in comparison[comparison["model"] == "ARIMA"][["model", "horizon", "rmse"]].iterrows():
        rows.append({
            "model": "ARIMA",
            "horizon": int(row["horizon"]),
            "rmse": row["rmse"],
            "climatology_rmse": row["rmse"],
            "oracle_rmse": row["rmse"],
            "oracle_improvement_pct": 0.0,
            "climatology_improvement_pct": 0.0,
        })
    
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def save_results(
    comparison: pd.DataFrame,
    details_df: pd.DataFrame,
    dm_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
) -> None:
    """Save all results to configured output files."""
    comparison.to_csv(config.OUTPUT_FILES["comparison"], index=False)
    details_df.to_csv(config.OUTPUT_FILES["details"], index=False)
    dm_df.to_csv(config.OUTPUT_FILES["dm_tests"], index=False)
    if not oracle_df.empty:
        oracle_df.to_csv(config.OUTPUT_FILES["oracle"], index=False)
    print("DONE", flush=True)


def main(
    skip_tuning: bool = False,
    skip_dm: bool = False,
    skip_oracle: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run the complete leakage-free pipeline.
    
    Args:
        skip_tuning: Use cached tuned params if available (for re-runs)
        skip_dm: Skip Diebold-Mariano tests
        skip_oracle: Skip oracle/climatology experiments
        verbose: Print progress messages
    
    Returns:
        Tuple of (comparison, details, dm_tests, oracle_climatology) DataFrames
    """
    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)
    
    log("[1/7] Loading data...")
    data = load_data()
    log(f"   Loaded {len(data)} rows (years {data['year'].min()}–{data['year'].max()})")
    
    log("[2/7] Preparing initial window (1980–2000)...")
    X0, y0, tscv = prepare_initial_window(data)
    log(f"   X0={X0.shape}, y0={y0.shape}, {tscv.n_splits} CV splits")
    
    if not skip_tuning:
        log("[3/7] Tuning models (initial window only — leakage-free)...")
        log("   Estimated time: 2–5 minutes.")
        tuned_params = tune_models(X0, y0, tscv, verbose=verbose)
        log("   Tuning complete.")
    else:
        raise NotImplementedError("skip_tuning not yet implemented")
    
    log("[4/7] Running baselines (Climatology, Naive RandomWalk)...")
    baselines_df = run_baselines(data)
    log(f"   {len(baselines_df)} baseline rows generated.")
    
    log("[5/7] Running expanding-window CV for 8 models (2001–2024)...")
    log("   Estimated time: 10–20 minutes. Partial results saved to disk.")
    comparison, details_df = run_all_models(data, baselines_df, tuned_params)
    log(f"   {len(comparison)} model×horizon results.")
    
    if not skip_dm:
        log("[6/7] Running Diebold–Mariano tests (28 pairs × 4 horizons × 2 losses)...")
        dm_df = run_dm_tests(details_df, config.MODEL_ORDER)
        log(f"   {len(dm_df)} comparisons computed.")
    else:
        dm_df = pd.DataFrame()
        log("   Skipped.")
    
    if not skip_oracle:
        log("[7/7] Running oracle & climatology experiments...")
        oracle_df = run_oracle_climatology(data, comparison, tuned_params)
        log(f"   {len(oracle_df)} rows generated.")
    else:
        oracle_df = pd.DataFrame()
        log("   Skipped.")
    
    log("Saving results to data/outputs/...")
    save_results(comparison, details_df, dm_df, oracle_df)
    log("Pipeline completed successfully.")
    
    return comparison, details_df, dm_df, oracle_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Leakage-free UK wheat yield forecasting pipeline (MSc thesis). "
                    "Tunes RF/XGBoost/hybrid on 1980–2000 initial window, "
                    "then fixed-parameter expanding-window evaluation 2001–2024."
    )
    parser.add_argument("--skip-dm", action="store_true",
                        help="Skip Diebold–Mariano significance tests")
    parser.add_argument("--skip-oracle", action="store_true",
                        help="Skip oracle/climatology exogenous experiments")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress progress output (for scripting)")
    args = parser.parse_args()
    
    main(skip_dm=args.skip_dm, skip_oracle=args.skip_oracle, verbose=not args.quiet)