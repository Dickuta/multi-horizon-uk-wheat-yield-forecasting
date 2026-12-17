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
from src.features import forecast_exogenous, forecast_exogenous_climatology, oracle_forecast_factory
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
    """Compute Diebold-Mariano tests for all model pairs at each horizon.

    Reports HLN-corrected two-sided p-values for both squared-error (MSE) and
    absolute-error (MAE) loss. Bonferroni correction is applied within each
    (horizon, loss) family (all pairwise model comparisons in that family).
    """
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

    dm_df = pd.DataFrame(dm_rows)
    if dm_df.empty:
        return dm_df

    # Bonferroni adjustment within each (horizon, loss) family.
    dm_df["n_tests_family"] = dm_df.groupby(["horizon", "loss"])["p_value"].transform("size")
    dm_df["p_value_bonferroni"] = (dm_df["p_value"] * dm_df["n_tests_family"]).clip(upper=1.0)
    dm_df["sig_bonferroni_0_05"] = dm_df["p_value_bonferroni"] < 0.05
    return dm_df


# ---------------------------------------------------------------------------
# Oracle & Climatology experiments
# ---------------------------------------------------------------------------

def run_oracle_climatology(
    data: pd.DataFrame,
    comparison: pd.DataFrame,
    tuned_params: dict[str, Any],
) -> pd.DataFrame:
    """Run oracle and climatology exogenous-covariate experiments.

    Conditions (all leakage-free w.r.t. yield):
    - Std  (rmse): ARIMA(1,0,0) weather forecast / last-known event dummy (default).
    - Clim (climatology_rmse): historical training-window mean for weather,
      last-known event dummy.
    - Oracle (oracle_rmse): observed future weather actuals when available,
      last-known event dummy (event dummies are not weather-oracle inputs).

    Includes Prophet (completed climatology condition). ARIMA is included as a
    no-exogenous reference row (all three conditions identical).
    """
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
                  "oracle_improvement_pct", "climatology_improvement_pct"]].copy()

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


def run_weather_forecast_skill(data: pd.DataFrame) -> pd.DataFrame:
    """Compare ARIMA(1,0,0) vs climatology on weather-forecast errors directly.

    This addresses the reviewer request to compare the two covariate-forecast
    methods on their own weather errors (not only downstream yield RMSE).
    Event dummies are excluded (they are regime indicators, not weather).
    """
    weather_cols = [c for c in config.COVARIATE_COLS if c not in ("cap_1992", "cap_2005", "ukraine_2022")]
    rows = []
    for horizon in config.HORIZONS:
        for col in weather_cols:
            y_true = []
            y_arima = []
            y_clim = []
            for train_end in range(config.INITIAL_TRAIN_END, int(data["year"].max())):
                test_year = train_end + horizon
                test = data[data["year"] == test_year]
                if len(test) == 0:
                    continue
                train_df = data[data["year"] <= train_end]
                arima_fc = forecast_exogenous(train_df, [col], horizon)
                clim_fc = forecast_exogenous_climatology(train_df, [col], horizon)
                y_true.append(float(test[col].iloc[0]))
                y_arima.append(float(arima_fc[col][-1]))
                y_clim.append(float(clim_fc[col][-1]))
            rows.append({
                "horizon": horizon,
                "covariate": col,
                "n": len(y_true),
                "arima_rmse": rmse(y_true, y_arima),
                "climatology_rmse": rmse(y_true, y_clim),
                "arima_mae": mae(y_true, y_arima),
                "climatology_mae": mae(y_true, y_clim),
            })
    df = pd.DataFrame(rows)
    df["rmse_improvement_pct_vs_clim"] = ((df["climatology_rmse"] - df["arima_rmse"]) / df["climatology_rmse"] * 100).round(3)
    return df


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def export_paper_tables(
    comparison: pd.DataFrame,
    details_df: pd.DataFrame,
    dm_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
) -> None:
    """Export manuscript-ready table CSVs (Tables 3,5,6,7,8,9 helpers)."""
    out = config.OUTPUT_DIR

    # Table 3: expanding-window design
    rows = []
    for h in config.HORIZONS:
        rows.append({
            "horizon": h,
            "train_start_year": int(config.TRAIN_START),
            "initial_train_end_year": int(config.INITIAL_TRAIN_END),
            "first_test_year": int(config.INITIAL_TRAIN_END + h),
            "last_test_year": int(config.DATA_END_YEAR),
            "n_test_years": int(config.DATA_END_YEAR - (config.INITIAL_TRAIN_END + h) + 1),
            "models_evaluated": int(comparison[comparison["horizon"] == h]["model"].nunique()) if not comparison.empty else None,
        })
    pd.DataFrame(rows).to_csv(out / "table3_expanding_window_by_horizon.csv", index=False)

    # Table 5: RMSE pivot (exclude Naive_RandomWalk duplicate baseline in main table)
    main = comparison[comparison["model"] != "Naive_RandomWalk"].copy()
    rmse_pivot = main.pivot(index="model", columns="horizon", values="rmse").reset_index()
    rmse_pivot = rmse_pivot.rename(columns={h: f"h={h} RMSE (t/ha)" for h in config.HORIZONS})
    rmse_pivot.to_csv(out / "table5_rmse_by_model_horizon.csv", index=False)

    # Table 6: MAE h=1/h=4
    mae = main[main["horizon"].isin([1, 4])].pivot(index="model", columns="horizon", values="mae").reset_index()
    mae = mae.rename(columns={1: "h=1 MAE (t/ha)", 4: "h=4 MAE (t/ha)"})
    mae.to_csv(out / "table6_mae_h1_h4.csv", index=False)

    if not dm_df.empty:
        mse = dm_df[dm_df["loss"] == "MSE"].copy()
        # Table 7 summary
        summary_rows = []
        for h in config.HORIZONS:
            sub = mse[mse["horizon"] == h]
            if sub.empty:
                continue
            summary_rows.append({
                "Horizon": f"h={h}",
                "Test observations": int(sub["n"].iloc[0]),
                "Pairwise comparisons (MSE)": int(len(sub)),
                "p < 0.05": int(sub["sig_0_05"].sum()),
                "Bonferroni-significant": int(sub["sig_bonferroni_0_05"].sum()),
            })
        pd.DataFrame(summary_rows).to_csv(out / "table7_dm_significant_counts_summary.csv", index=False)
        # Table 7 per-model counts
        models = [m for m in config.MODEL_ORDER if m not in ("Naive_RandomWalk", "Climatology")]
        count_rows = []
        for model in models:
            row = {"model": model}
            for h in config.HORIZONS:
                sub = mse[(mse["horizon"] == h) & ((mse["model_1"] == model) | (mse["model_2"] == model))]
                row[f"h={h} significant (MSE, p<0.05)"] = int(sub["sig_0_05"].sum())
            count_rows.append(row)
        pd.DataFrame(count_rows).to_csv(out / "table7_dm_significant_counts_mse.csv", index=False)

    # Table 9 formatted
    if not oracle_df.empty:
        t9 = oracle_df.rename(columns={
            "rmse": "Std_RMSE (forecasted covariates)",
            "climatology_rmse": "Clim_RMSE (historical mean covariates)",
            "oracle_rmse": "Obs_RMSE (observed future covariates)",
        })
        cols = ["model", "horizon", "Std_RMSE (forecasted covariates)", "Clim_RMSE (historical mean covariates)", "Obs_RMSE (observed future covariates)"]
        t9[[c for c in cols if c in t9.columns]].to_csv(out / "table9_std_clim_obs_covariates.csv", index=False)

    # Table 8: pass-through from existing PI coverage file if present
    pi_src = out / "pi_coverage_results_corrected.csv"
    if pi_src.exists():
        pi = pd.read_csv(pi_src)
        keep = [c for c in ["model", "horizon", "pi_coverage_95", "avg_pi_width", "avg_interval_score", "n_test"] if c in pi.columns]
        pi[keep].to_csv(out / "table8_pi_coverage_width_95.csv", index=False)


def save_results(
    comparison: pd.DataFrame,
    details_df: pd.DataFrame,
    dm_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
    weather_skill_df: pd.DataFrame | None = None,
) -> None:
    """Save all results to configured output files."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(config.OUTPUT_FILES["comparison"], index=False)
    details_df.to_csv(config.OUTPUT_FILES["details"], index=False)
    dm_df.to_csv(config.OUTPUT_FILES["dm_tests"], index=False)
    if not oracle_df.empty:
        oracle_df.to_csv(config.OUTPUT_FILES["oracle"], index=False)
    if weather_skill_df is not None and not weather_skill_df.empty:
        weather_skill_df.to_csv(config.OUTPUT_DIR / "weather_forecast_skill_arima_vs_climatology.csv", index=False)

    # Table-named exports (for manuscript mapping)
    comparison.to_csv(config.OUTPUT_DIR / "table5_model_comparison_rmse_mae.csv", index=False)
    details_df.to_csv(config.OUTPUT_DIR / "table6_model_details_predictions.csv", index=False)
    dm_df.to_csv(config.OUTPUT_DIR / "table7_dm_tests_hln_bonferroni.csv", index=False)
    if not oracle_df.empty:
        oracle_df.to_csv(config.OUTPUT_DIR / "table9_oracle_climatology_covariates.csv", index=False)
    if weather_skill_df is not None and not weather_skill_df.empty:
        weather_skill_df.to_csv(config.OUTPUT_DIR / "table_covariate_forecast_skill_arima_vs_climatology.csv", index=False)

    export_paper_tables(comparison, details_df, dm_df, oracle_df)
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

    log("[+] Computing weather-forecast skill (ARIMA vs climatology) on covariates...")
    weather_skill_df = run_weather_forecast_skill(data)
    log(f"   {len(weather_skill_df)} covariate×horizon rows generated.")
    
    log("Saving results to data/outputs/...")
    save_results(comparison, details_df, dm_df, oracle_df, weather_skill_df=weather_skill_df)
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