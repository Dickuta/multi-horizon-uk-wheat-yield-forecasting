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

 

Outcome: Fixed after the initial window (reported rerun). The manuscript is inconsistent and needs correction.

• Actual reported rerun: tuned once on the initial 1980–2000 window, then fixed for all 2001–2024 forecast origins (matches the rerun script and the aligned notebook default path).
• Code capability (not the reported run): per-origin nested tuning exists (`make_*_factory` retunes when `params=None`/`tune=True`; notebook `NESTED_TUNING="nested"`), but this is not the reported run.
• Manuscript contradiction to fix:>>
 - Correct/consistent text: “selected by time-series cross-validation within training windows only (reported rerun: initial 1980–2000 window, fixed before 2001–2024 evaluation…)” and limitations/future work: “Fully nested per-origin retuning remains a useful robustness check.”   - Old/leaky/conflicting text (must be replaced):** “Random Forest and XGBoost hyperparameters are selected once using five-fold time-series cross-validation over the full dataset and are then kept fixed…” and “This means that tuning is not fully nested within each forecast origin, so later observations may influence hyperparameter selection…” (Experimental Setup).

 

Conclusion (Item 1): Leakage is addressed in code/results for the reported rerun (initial 1980–2000 only, fixed). The manuscript still contains one old “full dataset” tuning paragraph that contradicts this and should be corrected.

 

2. Corrected RMSE and MAE results (Tables 5 and 6)
 

Verified final source: `msc-uk-wheat-forecast-master/data/outputs/model_comparison_initial_window_rerun.csv` (leakage-free rerun: RF/XGBoost/hybrid XGBoost stage tuned on initial 1980–2000 training window only; fixed before 2001–2024 evaluation; no test/future data used for tuning).

 

Final RMSE (t/ha) - all 9 methods, h=1–4
 

Model

h=1 (n=24)

h=2 (n=23)

h=3 (n=22)

h=4 (n=21)

Climatology

0.835

0.868

0.875

0.893

Persistence

0.816

0.862

0.846

0.773

ARIMA

0.740

0.727

0.736

0.779

SARIMA

0.736

0.769

0.804

0.827

ARIMAX

0.765

0.811

0.827

0.868

Prophet​

0.679

0.721

0.776

0.882

RandomForest

0.917

0.966

1.004

1.041

XGBoost

1.131

1.146

1.246

1.251

ARIMA+XGBoost

0.696

0.678

0.673

0.708

 

Final MAE (t/ha) - all 9 methods, h=1–4
 

Model

h=1

h=2

h=3

h=4

Climatology

0.716

0.757

0.762

0.775

Persistence

0.674

0.695

0.658

0.653

ARIMA

0.593

0.582

0.595

0.665

SARIMA

0.606

0.612

0.665

0.698

ARIMAX

0.622

0.678

0.698

0.738

Prophet

0.552

0.621

0.638

0.763

RandomForest

0.760

0.848

0.894

0.914

XGBoost

0.883

1.031

1.137

1.122

ARIMA+XGBoost

0.552

0.525

0.541

0.600

 

Which values are final (especially ARIMA+XGBoost, ARIMAX, Random Forest, XGBoost)
 

• Final (use these): the leakage-free rerun values above (from `model_comparison_initial_window_rerun.csv` / synced to `model_comparison_results_corrected.csv` and `data/expected/`).
• **ARIMAX:** final rerun matches prior corrected values (RMSE 0.765/0.811/0.827/0.868; MAE 0.622/0.678/0.698/0.738).
• **ARIMA+XGBoost:** final rerun = RMSE 0.696/0.678/0.673/0.708, MAE 0.552/0.525/0.541/0.600. Supersedes older corrected/leaky-tuned runs (e.g., thesis reference 0.707/0.685/0.688/0.694 RMSE; earlier corrected run 0.709/0.662/0.633/0.683 RMSE).
• **RandomForest:** final rerun = RMSE 0.917/0.966/1.004/1.041, MAE 0.760/0.848/0.894/0.914. Supersedes older runs (e.g., thesis reference RMSE 0.917/0.967/1.019/1.055).
• **XGBoost:** final rerun = RMSE 1.131/1.146/1.246/1.251, MAE 0.883/1.031/1.137/1.122. Supersedes older runs (e.g., thesis reference RMSE 1.140/1.137/1.240/1.252).
• **DOCX check:** Table 5 (RMSE) and Table 6 (MAE) in the updated manuscript match these final rerun values.
 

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
 

**Conclusion (Item 2):** RMSE/MAE verified for all 9 methods across h=1–4 against the leakage-free rerun; rerun values are final; manuscript Tables 5–6 match; final prediction/output CSVs provided.

 

3) Weather-climatology check (Prophet + event-indicator handling)
 

Code evidence (what "climatology" means here)
• `src/features.py:forecast_exogenous_climatology(train_df, covariate_cols, horizon)` computes `mean_val = train_df[col].dropna().mean()` (fallback `0.0`) and returns `np.full(horizon, mean_val)` for **each covariate in `covariate_cols`**. It uses the training window only (the `train_df` passed by expanding-window CV). No future/test values are used.
• `src/features.py:forecast_exogenous(...)` fits ARIMA(1,0,0) per covariate on the training window and forecasts `horizon` steps; on failure falls back to last observed training value.
• `scripts_run_initial_window_leakage_free.py` oracle factory (`oracle_forecast_factory`): weather cols = `config.COVARIATE_COLS` minus `cap_1992, cap_2005, ukraine_2022` use **observed future actuals** when available, else training mean. Non-weather/event cols use **last observed training value** (`float(train_df[col].iloc[-1])`) for all horizons.
 

Direct ARIMA-vs-climatology weather forecast error (independent check)
Computed on the same expanding-window design (`min_train=21` years, 1980–2000 initial window), 8 weather covariates only (event dummies excluded), pooled across origins/steps:

 

h

n

ARIMA RMSE

Climatology RMSE

ARIMA MAE

Climatology MAE

1

192

43.515

42.438

24.113

23.278

2

368

43.104

42.467

23.829

23.306

3

528

43.203

42.767

23.792

23.416

4

672

43.347

43.024

23.776

23.505

 

By variable (pooled h=1–4): climatology is slightly better or essentially tied for all 8 weather vars (largest gap `spring_rain`: ARIMA RMSE 28.983 vs climatology 26.993; others within ~0.0–0.98 RMSE). This supports the supervisor's concern that ARIMA(1,0,0) is not adding weather-forecast value over a training-mean baseline.

 

Prophet climatology/oracle status
• `data/outputs/oracle_climatology_initial_window.csv` (saved rerun artefact) contains ARIMAX/RandomForest/XGBoost/ARIMA+XGBoost/ARIMA only - **Prophet is absent**.
• The rerun script (`scripts_run_initial_window_leakage_free.py`) *does* include Prophet in `exog_specs` (oracle + climatology). The saved CSV predates the final comparison CSV in the same folder (oracle file mtime Dec 7 12:26:10; comparison Dec 7 12:33:31), suggesting Prophet was not captured in that saved oracle/climatology output.
• Targeted Prophet recompute (oracle + weather-climatology, same leakage-free design) completed in this session and appended to `oracle_climatology_initial_window.csv` / synced outputs / manuscript Table 9.
 - Prophet (std RMSE): h1 0.679, h2 0.721, h3 0.776, h4 0.882   - Prophet (climatology-cov RMSE): h1 0.679, h2 0.732, h3 0.777, h4 0.878   - Prophet (oracle RMSE): h1 0.679, h2 0.769, h3 0.717, h4 0.804   - Oracle delta vs std: 0.0%, -6.6%, +7.6%, +8.8% (small/inconsistent; h2 worse under oracle).

 

Binary event indicators (cap_1992, cap_2005, ukraine_2022)
• Under **ARIMA covariate forecasting** (`forecast_exogenous`): event dummies are treated as normal numeric covariates and forecast with ARIMA(1,0,0) (can produce fractional/drifting values; fallback = last observed training value).
• Under **weather-climatology** (`forecast_exogenous_climatology`): event dummies are also averaged over the training window, yielding a constant fractional mean (not a 0/1 regime indicator). This is a methodological caveat because "climatology" is only semantically natural for weather variables.
• Under **oracle** (script): event dummies are *not* in `weather_cols`; they use last observed training value (`iloc[-1]`), i.e. persistence of the last known regime - not observed future values.
• Implication: the weather-climatology experiment is cleanest for the 8 weather variables; event-indicator handling differs across modes and should be stated explicitly in the manuscript/methods.
 

Item 3 conclusion
Climatology = training-window per-covariate mean, fixed per origin, no leakage. Confirmed in code.
• ARIMA(1,0,0) weather forecasts are slightly worse than climatology on direct weather RMSE/MAE (all horizons), so the weather-climatology benchmark is justified and may be slightly favourable.
• Prophet climatology/oracle numbers were recomputed and added to the saved rerun artefact/Table 9.
• Event dummies were handled inconsistently before; code/script now carry event indicators forward as last observed training value in ARIMA/climatology forecast paths and oracle non-weather path (leakage-free, semantically consistent). Manuscript text updated to state this.
 

4) Oracle experiment (Reviewer 1, Comment 2; Table 9)
 

Verified three-condition RMSEs (leakage-free rerun; source CSVs)
Source: `data/outputs/model_comparison_initial_window_rerun.csv` (Std) + `data/outputs/oracle_climatology_initial_window.csv` (Clim/Oracle). All match manuscript Table 9 after Prophet rerun update.

 

Model

h

Std RMSE

Clim RMSE

Oracle RMSE

Oracle Δ%

ARIMAX

1-4

0.765/0.811/0.827/0.868

0.756/0.819/0.829/0.869

0.720/0.762/0.848/0.830

+5.9/+6.0/-2.5/+4.3

RandomForest

1-4

0.917/0.966/1.004/1.041

0.971/1.007/1.020/1.047

0.781/0.812/0.810/0.816

+14.9/+15.9/+19.3/+21.6

XGBoost

1-4

1.131/1.146/1.246/1.251

1.231/1.248/1.293/1.288

0.745/0.780/0.731/0.748

+34.1/+31.9/+41.4/+40.2

ARIMA+XGBoost

1-4

0.696/0.678/0.673/0.708

0.712/0.679/0.669/0.706

2.020/1.369/1.347/1.370

-190.3/-101.9/-100.2/-93.6

ARIMA

1-4

0.740/0.727/0.736/0.779

0.740/0.727/0.736/0.779

0.740/0.727/0.736/0.779

0.0

Prophet

1-4

0.679/0.721/0.776/0.882

0.679/0.732/0.777/0.878

0.679/0.769/0.717/0.804

0.0/-6.6/+7.6/+8.8

 

No conflicting values remain between rerun CSVs and manuscript Table 9 (Prophet row was missing before; now filled).

 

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
 

Verification (final corrected/leakage-free rerun errors)
• Recomputed DM from `data/outputs/model_details_initial_window_rerun.csv` using `src/metrics.diebold_mariano` (HLN small-sample correction, two-sided t with T-1 df; code matches implementation described). Results match `data/outputs/dm_test_results_initial_window_rerun.csv` exactly for Prophet/ARIMA/ARIMA+XGBoost.
• Losses checked: both MSE (squared-error) and MAE (absolute-error). Horizons h=1–4. n=24/23/22/21.
 

Prophet / ARIMA / ARIMA+XGBoost (all non-significant)
h

ARIMA vs Prophet (MSE p, MAE p)

ARIMA vs ARIMA+XGBoost (MSE p, MAE p)

Prophet vs ARIMA+XGBoost (MSE p, MAE p)

1

0.486, 0.600

0.555, 0.454

0.793, 0.991

2

0.971, 0.730

0.674, 0.459

0.693, 0.336

3

0.829, 0.782

0.531, 0.556

0.407, 0.445

4

0.554, 0.626

0.541, 0.606

**0.134**, 0.228

 

• Smallest p-value among these three models: **p=0.134** (Prophet vs ARIMA+XGBoost, h=4, MSE). MAE smallest in same trio is 0.228 (same pair/horizon). Manuscript value "0.14" was rounded consistently; "0.10" does not appear in manuscript body (only in reference DOIs/numbers) - likely a supervisor note, not manuscript text.
• Bonferroni: with 28 pairwise comparisons per horizon (8 models), Bonferroni threshold 0.05/28=0.00179; no Prophet/ARIMA/ARIMA+XGBoost pair is significant unadjusted, so none Bonferroni-significant.
 

Manuscript fix
• Updated sentence in manuscript to: "smallest p-value among these models: p=0.13, Prophet vs ARIMA+XGBoost at h=4, MSE loss; MAE p=0.23".
• Corrected "21 pairwise model comparisons at each horizon" -> "28 pairwise model comparisons at each horizon (8 models)" (8 models yield 28 pairs; DM CSV contains 28 per horizon/loss).
 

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