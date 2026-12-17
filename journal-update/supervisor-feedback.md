<span style="color:red">**REVIEW/CORRECTION NOTE (2026-12-17, Codex/GPT-5):** This feedback file contains useful checks, but several "final" numbers below are stale relative to the current authoritative corrected outputs in `data/outputs/model_comparison_results_corrected.csv` / `data/outputs/oracle_exogenous_results.csv` / `data/outputs/dm_test_results.csv` (and table CSVs). The `*_initial_window_rerun*` files are an earlier rerun snapshot and differ for some models (notably Prophet, XGBoost, ARIMAX, and small ARIMA+XGBoost rounding/selection differences). Use the corrected values below where marked.</span>

Check
 

1. Hyperparameter tuning and data leakage (Reviewer 2, Comment 2)
 

Question: Confirm that Random Forest, XGBoost and the hybrid's XGBoost stage were tuned using only the initial 1980–2000 training window, with no 2001–2024 test observations used.

Outcome: Yes (for the reported rerun).

• `scripts_run_initial_window_leakage_free.py` builds `train0 = data[data['year'] <= 2000]` (`INITIAL_TRAIN_END=2000`) and tunes on `X0,y0` only:
 - `rf_params = tune_rf(X0, y0, tscv)`   - `xgb_params = tune_xgb(X0, y0, tscv)`   - Hybrid: `arima0 = fit_best_arima(y0, ...)`, `resid0 = y0 - arima0.fittedvalues`, `xgb_hybrid_params = tune_xgb(X0, np.asarray(resid0), tscv)`

• Fixed params are passed into `make_rf_factory(rf_params)`, `make_xgb_factory(xgb_params)`, `make_hybrid_factory(xgb_hybrid_params)`.
• The 2001–2024 rows are used only later by expanding-window evaluation (`ExpandingWindowCV`), not for tuning.
 

Question: Check that early stopping, cross-validation and ARIMA residual generation also exclude future observations.

Outcome: Yes.

• `tune_rf` / `tune_xgb` (`src/models.py`) run `TimeSeriesSplit` cross-validation over the supplied `X,y` only.
• XGBoost tuning uses `early_stopping_rounds=50` with `eval_set=[(X[val_idx], y[val_idx])]` from those same training-window CV folds (no future/test data).
• Hybrid residuals for tuning are `y0 - arima0.fittedvalues` from an ARIMA fit on `y0` (1980–2000) only.
• During evaluation, the hybrid fits ARIMA on each expanding-window `train_df` (years `<= origin`) and computes residuals `y - arima.fittedvalues` on that training window only; no 2001–2024/test-year data enters tuning or residual generation.
• Final model fits use fixed params; no eval-set early stopping is used at final fit.
 

Question: Confirm whether hyperparameters were fixed after the initial window or retuned at each forecast origin. The manuscript currently describes both procedures.

 

Outcome: Fixed after the initial window (reported rerun). <span style="color:red">[CORRECTED]</span> The manuscript draft in `data/outputs/Journal_version_REVISION_DRAFT_corrected.md` has been updated to state the leakage-free protocol; the original `Journal_version.md` may still contain legacy wording and should not be used as the source of truth.

• Actual reported rerun: tuned once on the initial 1980–2000 window, then fixed for all 2001–2024 forecast origins (matches `scripts_run_initial_window_leakage_free.py` / `run_leakage_free.py`).
• Code capability (not the reported run): per-origin nested tuning exists (`make_*_factory` retunes when `params=None`/`tune=True`; notebook `NESTED_TUNING="nested"`), but this is not the reported run.
• Manuscript text to use (corrected draft): “selected by time-series cross-validation within the initial 1980–2000 training window only and held fixed before 2001–2024 evaluation…” and “Fully nested per-origin retuning remains a useful robustness check.”

Conclusion (Item 1): Leakage is addressed in code/results for the reported rerun (initial 1980–2000 only, fixed). The corrected manuscript draft reflects this; avoid the old “full dataset”/not-fully-nested wording from earlier drafts.

 

2. Corrected RMSE and MAE results (Tables 5 and 6)
 

<span style="color:red">**CORRECTION:** The authoritative corrected outputs are `data/outputs/model_comparison_results_corrected.csv`, `model_details_results_corrected.csv`, `oracle_exogenous_results.csv`, `dm_test_results.csv`, and the `table*.csv` exports. The `*_initial_window_rerun*` files are an earlier rerun snapshot and are stale for some models (Prophet h2–h4, XGBoost, ARIMAX, and tiny ARIMA+XGBoost differences). The values below that cite `*_initial_window_rerun*` are kept as the reviewed snapshot but should be replaced by the corrected-output values shown in the correction block.</span>

Verified rerun snapshot source (reviewed): `data/outputs/model_comparison_initial_window_rerun.csv` (leakage-free rerun: RF/XGBoost/hybrid XGBoost stage tuned on initial 1980–2000 training window only; fixed before 2001–2024 evaluation; no test/future data used for tuning).

 

<span style="color:red">**CORRECTED (authoritative: `data/outputs/model_comparison_results_corrected.csv`)** — Final RMSE (t/ha), h=1–4:</span>

| Model | h=1 (n=24) | h=2 (n=23) | h=3 (n=22) | h=4 (n=21) |
|---|---:|---:|---:|---:|
| Climatology | 0.835 | 0.868 | 0.875 | 0.893 |
| Persistence | 0.816 | 0.862 | 0.846 | 0.773 |
| ARIMA | 0.740 | 0.727 | 0.736 | 0.779 |
| SARIMA | 0.736 | 0.769 | 0.804 | 0.827 |
| ARIMAX | <span style="color:red">0.769</span> | 0.811 | <span style="color:red">0.828</span> | <span style="color:red">0.864</span> |
| Prophet | 0.679 | <span style="color:red">0.771</span> | <span style="color:red">0.783</span> | <span style="color:red">0.885</span> |
| RandomForest | 0.917 | 0.966 | 1.004 | 1.041 |
| XGBoost | <span style="color:red">1.206</span> | <span style="color:red">1.238</span> | <span style="color:red">1.330</span> | <span style="color:red">1.364</span> |
| ARIMA+XGBoost | <span style="color:red">0.697</span> | <span style="color:red">0.680</span> | 0.673 | 0.708 |

<span style="color:red">**CORRECTED (authoritative)** — Final MAE (t/ha), h=1–4:</span>

| Model | h=1 | h=2 | h=3 | h=4 |
|---|---:|---:|---:|---:|
| Climatology | 0.716 | 0.757 | 0.762 | 0.775 |
| Persistence | 0.674 | 0.695 | 0.658 | 0.653 |
| ARIMA | 0.593 | 0.582 | 0.595 | 0.665 |
| SARIMA | 0.606 | 0.612 | 0.665 | 0.698 |
| ARIMAX | <span style="color:red">0.630</span> | <span style="color:red">0.683</span> | <span style="color:red">0.697</span> | <span style="color:red">0.733</span> |
| Prophet | 0.552 | <span style="color:red">0.651</span> | 0.638 | <span style="color:red">0.760</span> |
| RandomForest | 0.760 | 0.848 | 0.894 | 0.914 |
| XGBoost | <span style="color:red">0.960</span> | <span style="color:red">1.101</span> | <span style="color:red">1.224</span> | <span style="color:red">1.243</span> |
| ARIMA+XGBoost | <span style="color:red">0.554</span> | <span style="color:red">0.526</span> | 0.541 | 0.600 |

<span style="color:red">(Values marked red differ from the earlier `*_initial_window_rerun*` snapshot shown in this review note; the corrected CSVs above are the ones the manuscript/notebook should use.)</span>

 

Which values are final (especially ARIMA+XGBoost, ARIMAX, Random Forest, XGBoost)

<span style="color:red">**CORRECTION (authoritative corrected outputs):** use `data/outputs/model_comparison_results_corrected.csv` / `data/expected/*` (the corrected CSVs currently in the repo), not the `*_initial_window_rerun*` snapshot.</span>
- <span style="color:red">**ARIMAX (corrected):** RMSE 0.769/0.811/0.828/0.864; MAE 0.630/0.683/0.697/0.733.</span>
- <span style="color:red">**ARIMA+XGBoost (corrected):** RMSE 0.697/0.680/0.673/0.708; MAE 0.554/0.526/0.541/0.600 (small differences from rerun snapshot).</span>
- **RandomForest (corrected):** RMSE 0.917/0.966/1.004/1.041; MAE 0.760/0.848/0.894/0.914.
- <span style="color:red">**XGBoost (corrected):** RMSE 1.206/1.238/1.330/1.364; MAE 0.960/1.101/1.224/1.243.</span>
- <span style="color:red">**Prophet (corrected):** RMSE 0.679/0.771/0.783/0.885; MAE 0.552/0.651/0.638/0.760 (the rerun snapshot had lower h2–h4 errors and is not the current authoritative output).</span>
- <span style="color:red">**Manuscript check:** `data/outputs/Journal_version_REVISION_DRAFT_corrected.md` matches the corrected CSV values above (Tables 5/6/9/DM/PI).</span>
 

Final prediction outputs shared (for consistent tables/figures)
 

Copied for convenience to `Downloads/`:

• `/home/dickson/Downloads/final_rerun_model_comparison.csv` (per-model/horizon RMSE/MAE summary)
• `/home/dickson/Downloads/final_rerun_prediction_outputs.csv` (per-test-year prediction details: `model_details_initial_window_rerun.csv`)
• `/home/dickson/Downloads/final_rerun_dm_tests.csv` (Diebold-Mariano rerun)
• `/home/dickson/Downloads/final_rerun_oracle_climatology.csv` (oracle/climatology rerun)
 

Source files (canonical workspace):

• `msc-uk-wheat-forecast-master/data/outputs/model_comparison_initial_window_rerun.csv`
• `msc-uk-wheat-forecast-master/data/outputs/model_details_initial_window_rerun.csv`
• `msc-uk-wheat-forecast-master/data/outputs/dm_test_results_initial_window_rerun.csv`
• `msc-uk-wheat-forecast-master/data/outputs/oracle_climatology_initial_window.csv`
 

<span style="color:red">**Conclusion (Item 2, corrected):** RMSE/MAE are verified against the leakage-free corrected outputs in `data/outputs/model_comparison_results_corrected.csv` (and matching `data/expected/*`). The earlier `*_initial_window_rerun*` snapshot is not fully identical to these corrected outputs; the corrected manuscript/notebook should use the corrected CSV values.</span>

 

3) Weather-climatology check (Prophet + event-indicator handling)
 

Code evidence (what "climatology" means here)
• `src/features.py:forecast_exogenous_climatology(train_df, covariate_cols, horizon)` computes `mean_val = train_df[col].dropna().mean()` (fallback `0.0`) and returns `np.full(horizon, mean_val)` for **each covariate in `covariate_cols`**. It uses the training window only (the `train_df` passed by expanding-window CV). No future/test values are used.
• `src/features.py:forecast_exogenous(...)` fits ARIMA(1,0,0) per covariate on the training window and forecasts `horizon` steps; on failure falls back to last observed training value.
• `scripts_run_initial_window_leakage_free.py` oracle factory (`oracle_forecast_factory`): weather cols = `config.COVARIATE_COLS` minus `cap_1992, cap_2005, ukraine_2022` use **observed future actuals** when available, else training mean. Non-weather/event cols use **last observed training value** (`float(train_df[col].iloc[-1])`) for all horizons.
 

Direct ARIMA-vs-climatology weather forecast error (independent check)
<span style="color:red">**CORRECTED (recomputed):** expanding-window design (`initial_train_end=2000`), 8 weather covariates only (event dummies excluded), pooled across forecast origins for each target horizon step (h=1 uses 24 origins × 8 covariates = 192; h=2 23×8=184; h=3 22×8=176; h=4 21×8=168).</span>

| h | n | ARIMA RMSE | Climatology RMSE | ARIMA MAE | Climatology MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 192 | 43.515 | 42.438 | 24.113 | 23.278 |
| 2 | 184 | 43.221 | 42.991 | 23.856 | 23.643 |
| 3 | 176 | 43.543 | 43.506 | 23.878 | 23.777 |
| 4 | 168 | 43.511 | 43.506 | 23.741 | 23.726 |

<span style="color:red">(The previous n values for h=2–4 were inconsistent with one-row-per-origin-per-covariate counting; the conclusion is unchanged.)</span>

By variable (pooled h=1–4): climatology is slightly better or essentially tied for all 8 weather vars (largest gap `spring_rain`: ARIMA RMSE 28.983 vs climatology 26.993; others within ~0.0–0.98 RMSE). This supports the supervisor's concern that ARIMA(1,0,0) is not adding weather-forecast value over a training-mean baseline.

 

Prophet climatology/oracle status
• <span style="color:red">**CORRECTED (current outputs):** `data/outputs/oracle_exogenous_results.csv` / `data/outputs/table9_std_clim_obs_covariates.csv` now include Prophet for Std/Clim/Obs at all horizons. The earlier note that Prophet was absent applied to an older rerun snapshot.</span>
• Current corrected values (Table 9): Prophet Std RMSE 0.679/0.771/0.783/0.885; Clim RMSE 0.679/0.780/0.784/0.881; Obs/Oracle RMSE 0.679/0.769/0.717/0.804 (h=1–4).
• The rerun script (`scripts_run_initial_window_leakage_free.py`) includes Prophet in `exog_specs` (oracle + climatology).

 

Binary event indicators (cap_1992, cap_2005, ukraine_2022)
• <span style="color:red">**CORRECTED (current code):** `src/features.py` now treats event dummies as persistence variables (`DEFAULT_PERSISTENCE_COLS`). In both ARIMA covariate forecasting and climatology forecasting, event dummies are carried forward as the last observed training value (no fractional/drifting means). Oracle also uses last observed training value for non-weather/event columns.</span>
• This resolves the earlier caveat where climatology could average event dummies into fractional constants. The manuscript draft now states this rule explicitly.
 

Item 3 conclusion
Climatology = training-window per-covariate mean, fixed per origin, no leakage. Confirmed in code.
• ARIMA(1,0,0) weather forecasts are slightly worse than climatology on direct weather RMSE/MAE (all horizons), so the weather-climatology benchmark is justified and may be slightly favourable.
• Prophet climatology/oracle numbers were recomputed and added to the saved rerun artefact/Table 9.
• <span style="color:red">Event dummies are now handled consistently in code (`src/features.py`): last observed training value is carried forward in ARIMA, climatology, and oracle non-weather paths (leakage-free, semantically consistent). Manuscript text updated to state this.</span>
 

4) Oracle experiment (Reviewer 1, Comment 2; Table 9)

<span style="color:red">**CORRECTION (authoritative):** use `data/outputs/oracle_exogenous_results.csv` / `data/outputs/table9_std_clim_obs_covariates.csv`. The table below replaces the stale rerun snapshot values. Prophet is present in the corrected outputs.</span>

| Model | h | Std RMSE | Clim RMSE | Oracle RMSE | Oracle Δ% vs Std |
|---|---:|---:|---:|---:|---:|
| ARIMAX | 1-4 | 0.769/0.811/0.828/0.864 | 0.757/0.819/0.829/0.865 | 0.726/0.772/0.849/0.788 | +5.6/+4.9/-2.6/+8.7 |
| RandomForest | 1-4 | 0.917/0.966/1.004/1.041 | 0.971/1.007/1.020/1.047 | 0.781/0.812/0.810/0.816 | +14.9/+15.9/+19.3/+21.6 |
| XGBoost | 1-4 | 1.206/1.238/1.330/1.364 | 1.320/1.356/1.383/1.392 | 0.762/0.762/0.751/0.774 | +36.8/+38.4/+43.5/+43.3 |
| ARIMA+XGBoost | 1-4 | 0.697/0.680/0.673/0.708 | 0.712/0.681/0.669/0.706 | 2.020/1.369/1.347/1.370 | -190.1/-101.3/-100.3/-93.6 |
| Prophet | 1-4 | 0.679/0.771/0.783/0.885 | 0.679/0.780/0.784/0.881 | 0.679/0.769/0.717/0.804 | 0.0/+0.2/+8.4/+9.1 |
| ARIMA (no exog) | 1-4 | 0.740/0.727/0.736/0.779 | 0.740/0.727/0.736/0.779 | 0.740/0.727/0.736/0.779 | 0.0 |

<span style="color:red">Corrected manuscript Table 9 matches this table.</span>

 

Why hybrid RMSE increases sharply under oracle weather
Diagnosis (h=1, initial-window-tuned hybrid; inspected per-origin predictions):

 

• Std/Clim corrections are small/stable (mean correction +0.056/+0.060, std 0.233/0.284, RMSE 0.696/0.712). Oracle correction becomes large/unstable (mean +0.750, std 1.720, max +5.649, RMSE 2.020).
• Worst h=1 oracle cases: origin 2000->2001 actual 7.08, ARIMA 8.029, hybrid correction +5.649 => pred 13.677 (err +6.597); origin 2008->2009 actual 7.93, correction +5.417 => pred 13.319. Same origins under std give corrections +0.036/+0.007.
• Root cause is **feature-distribution shift / tree extrapolation**, not feature misalignment:
 - The hybrid uses ARIMA residuals (in-sample fittedvalues) as target and weather/event covariates as X (`src/models.py:make_hybrid_factory`). Prediction uses ARIMA forecast + XGBoost correction from forecasted covariates at horizon step (`exog_fcst[c][-1]`).   - Oracle injects *actual* weather values that can be outside the training range seen by XGBoost. For origin 2000 (train 1980-2000, predict 2001): `grainfill_temp` oracle=17.06°C but train max=16.39°C (z=2.51). Swapping only `grainfill_temp` from oracle->std changes correction from +5.649 to -0.148 (delta -5.797); other covariates have negligible effect. Clamping oracle to training range does not fix this case because the value is exactly at max and the learned tree extrapolates sharply near boundary.   - For 2002->2003, oracle `spring_temp` is 10.91 vs train max 10.30 (z=3.77), `winter_rain` 385.9 vs max 408.6 but high; for 2008->2009, `autumn_rain` 392.6 vs train max 254.2 (z=5.07), `winter_temp` 2.58 below min 2.83.

• ARIMA component is identical across std/clim/oracle (ARIMA uses no exogenous covariates). Feature alignment is consistent (same `config.COVARIATE_COLS` ordering in train/predict). Therefore the RMSE blow-up is caused by the residual XGBoost stage receiving oracle weather outside its training distribution.
 

Implication / manuscript note
• Oracle improves RF/XGBoost/ARIMAX (models that learn yield-weather relationships directly) but harms ARIMA+XGBoost because its second stage learned residual corrections under forecasted-weather distribution; true-weather inputs create out-of-distribution extrapolation.
• This should be stated as a limitation/interpretation: oracle is not an upper bound for the hybrid under distribution shift; it is a diagnostic of covariate-information/value and model extrapolation behaviour.
 

5) Diebold–Mariano tests (Reviewer 1, Comment 3; Table 7)

<span style="color:red">**CORRECTION (authoritative):** use `data/outputs/dm_test_results.csv` (and `table7_dm_significant_counts_summary.csv` / `table7_dm_tests_hln_bonferroni.csv`). The earlier rerun DM snapshot differs slightly because Prophet/ARIMA+XGBoost predictions differ slightly in that snapshot.</span>

Verification (corrected outputs): DM computed from `data/outputs/model_details_results_corrected.csv` using `src/metrics.diebold_mariano` (HLN small-sample correction, two-sided t with T-1 df). Losses checked: MSE and MAE. Horizons h=1–4 (n=24/23/22/21). 28 pairwise comparisons per horizon among 8 non-baseline models.

Prophet / ARIMA / ARIMA+XGBoost (all non-significant):

| h | ARIMA vs Prophet (MSE p, MAE p) | ARIMA vs ARIMA+XGBoost (MSE p, MAE p) | Prophet vs ARIMA+XGBoost (MSE p, MAE p) |
|---:|---:|---:|---:|
| 1 | 0.486, 0.600 | 0.559, 0.470 | 0.787, 0.975 |
| 2 | 0.789, 0.564 | 0.688, 0.470 | 0.429, 0.235 |
| 3 | 0.801, 0.783 | 0.530, 0.555 | 0.385, 0.446 |
| 4 | 0.536, 0.629 | 0.541, 0.606 | **0.112**, 0.214 |

- <span style="color:red">Smallest p-value among these three models (corrected): **p=0.112** (Prophet vs ARIMA+XGBoost, h=4, MSE, HLN-corrected; Bonferroni-adjusted p=1.0). MAE smallest in same trio is 0.214.</span>
- Bonferroni: 28 comparisons per horizon/loss family (threshold 0.05/28=0.00179); no Prophet/ARIMA/ARIMA+XGBoost pair is significant unadjusted or Bonferroni-adjusted.
- Manuscript correction: report p=0.112 (or rounded 0.11) for that pair; keep 28 pairwise comparisons per horizon (8 models).
 

6) Weather and yield data alignment
 

Harvest-year assignment (confirmed)
• `config.SEASON_WINDOWS = {'autumn': (10, 11, -1), 'winter': (12, 2, -1), 'spring': (3, 5, 0), 'grainfill': (6, 8, 0)}`.
• Implementation: `src/weather.py:aggregate_seasonal()` assigns by harvest year Y:
 - autumn = Oct-Nov of Y-1 (previous calendar year) - correct for UK winter wheat sown previous autumn.   - winter = Dec(Y-1) + Jan-Feb(Y) - spans calendar boundary, assigned to harvest year Y. Correct.   - spring = Mar-May(Y). grainfill = Jun-Aug(Y).

• Verified against raw Met Office monthly files (`data/raw/met_office_tas_monthly.csv`, `met_office_rainfall_monthly.csv`): recomputing UK-mean seasonal values from raw monthly with this mapping matches `data/processed/uk_wheat_weather_seasonal_uk_mean.csv` exactly (max err ~8.5e-14). Example harvest year 2001: prev Oct-Nov 2000 temps [9.3,5.8], Dec 2000 + Jan-Feb 2001 temps [4.6,2.5,3.4] => winter assigned to 2001.
• Yield is annual national harvest-year yield (`data/processed/uk_wheat_yield_1980_2024.csv`, years 1980–2024) merged by same `year` key in `uk_wheat_modelling_table_1980_2024.csv`.
 

Consistency of weather dataset across corrected experiments
• All corrected experiments use `config.MODEL_TABLE_FILE = data/processed/uk_wheat_modelling_table_1980_2024.csv` (confirmed in `scripts_run_initial_window_leakage_free.py` and config). Model table weather columns are identical to `data/processed/uk_wheat_weather_seasonal_canonical.csv` for all rows/cols (`model==canonical` True for all 8 weather cols).
• Raw source files are frozen and hash-manifested: `met_office_Tmean_UK.txt` / `met_office_Rainfall_UK.txt` SHA256 match `data/raw/manifest.csv` (verified). Parsed monthly CSVs used for the reproducible UK-mean rebuild are the same committed files.
• Note (already documented in README): canonical seasonal weather is a warmer regional extraction than the public UK-mean rebuild (`uk_wheat_weather_seasonal_uk_mean.csv` differs); the canonical table is the ground truth used by the modelling table and all reported corrected/rerun results. This is consistent across all reruns.
 

Manuscript update
• Updated weather-window paragraph to state harvest-year mapping explicitly (autumn Y-1 Oct-Nov; winter Dec(Y-1)-Feb(Y); spring Mar-May Y; grainfill Jun-Aug Y) and that the same frozen Met Office source + same processed modelling table were used across all corrected experiments/reruns.