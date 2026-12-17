# Multi-Horizon UK Wheat Yield Forecasting Under Future Covariate Uncertainty

Dickson Okuta, Nicholas H. M. Caldwell, Salman Ahmed  
University of Suffolk, Ipswich, IP4 1QJ, United Kingdom

<span style="color:red">[REVISION DRAFT — corrected manuscript. Corrections/updated entries are shown in red. Values/tables are aligned to the leakage-free pipeline outputs in `data/outputs/` (generated 2026-12-17).]</span>

## Abstract

Forecasting wheat yield several years ahead is difficult because future weather conditions are unknown when the forecast is made. This problem is especially important for national annual datasets, where only a small number of observations are available. This study compares <span style="color:red">nine forecasting approaches (seven statistical/machine-learning/hybrid models plus two simple baselines)</span> for UK wheat yield using 45 annual observations from 1980–2024. The models are evaluated using an expanding-window design at forecast horizons of one to four years. Future covariates are forecast in the main experiment and replaced with observed values in a separate oracle experiment. <span style="color:red">A climatology covariate baseline (training-window mean) is also evaluated as a no-skill weather reference. Hyperparameters for the tree-based models were selected using time-series cross-validation within the initial training window only (1980–2000) and were then held fixed before the 2001–2024 evaluation, preventing test-year leakage. Tables/figures in this draft are generated from `data/outputs/` (including `table1_*`–`table9_*` and `Figure2_RMSE_horizons_corrected.png`).</span>

Forecast performance changes with horizon. Prophet records the lowest RMSE at h = 1 (<span style="color:red">0.679</span> t/ha), while ARIMA+XGBoost records the lowest <span style="color:red">point-estimate</span> RMSE from h = 2 to h = 4 (<span style="color:red">0.680–0.708</span> t/ha). ARIMA remains comparatively stable across all four horizons, whereas standalone Random Forest and XGBoost produce larger errors. <span style="color:red">However, Diebold–Mariano tests (HLN small-sample correction) show no statistically significant pairwise differences among the leading models (Prophet, ARIMA, and ARIMA+XGBoost) at the 5% level, so horizon-specific RMSE rankings should be interpreted as descriptive rather than as statistically established superiority.</span> The oracle experiment shows that observed future covariates substantially improve the standalone tree models but worsen the ARIMA+XGBoost hybrid. <span style="color:red">This indicates that the hybrid’s multi-year advantage is conditional on imperfect covariate forecasts rather than robust performance under known future weather.</span> No single model is therefore preferred across all forecasting settings.

**Keywords:** Crop Yield Forecasting, Time-Series Forecasting, Machine Learning, Hybrid Modelling, Expanding-Window Cross-Validation, UK Wheat Production

## 1. Introduction

Wheat is one of the main cereal crops grown in the United Kingdom, and reliable yield forecasts are useful for production planning, food supply and agricultural decision-making. National wheat yield can vary considerably between years because of weather conditions, changes in farming practice and wider market or policy conditions. Recent UK harvests illustrate this variability, with yield falling from around 8.6 t/ha in 2022 to 7.3 t/ha in 2024 [7, 8]. Forecasting these changes several years ahead is therefore difficult.

The problem becomes harder at national annual scale. An annual series provides only one observation per year, so even several decades of data produce a relatively small sample. The 1980–2024 series used in this study contains only 45 observations. This limits the amount of information available for model estimation and increases the risk that flexible models learn patterns that do not hold outside the training period. More complex methods should therefore not be assumed to outperform simpler time-series models in this setting.

Several forecasting approaches have been used in agricultural applications. ARIMA and related models describe yield mainly through its own past behaviour, whereas ARIMAX adds external variables such as weather. Prophet models changes in trend, while Random Forest and XGBoost can learn nonlinear relationships between yield and environmental predictors. Hybrid methods combine these ideas by using a statistical model for the main time-series structure and a machine-learning model for the remaining errors. Previous studies have reported useful results from each of these approaches, but their findings are difficult to compare because they differ in crop, spatial scale, sample size, predictor set, forecast horizon and validation design [27, 2, 21].

A further problem arises when a forecasting model uses weather or other external variables. At the time a future yield forecast is made, the corresponding future weather is not yet known. Using realised weather values in evaluation can therefore give a model information that would not be available in practice. Operational forecasting requires those future inputs to be forecast as well, adding another source of uncertainty. Recent work using seasonal climate information has shown that the quality of future weather information can materially affect wheat-yield prediction: skilfully downscaled seasonal forecasts improve early-season yield skill over climatology [15], dynamical forecasts reduce RMSE by 6–16% relative to persistence where skill is high [3], and integrating seasonal climate output into machine-learning yield models improves error over observed-data-only designs [28].

Forecast horizon may also change the relative performance of the models themselves. A method that performs well one year ahead may not remain competitive three or four years ahead. However, many comparisons focus on a single horizon or report an average measure that can hide this change. Model evaluation also needs simple reference forecasts, because a more complicated method is useful only if it improves on reasonable baselines under the same information conditions. Statistical testing and prediction intervals provide additional evidence beyond the minimum point error alone.

These issues leave two questions unresolved for UK national wheat-yield forecasting. First, how does the relative performance of statistical, machine-learning and hybrid models change across forecast horizons from one to four years? Second, how much does the performance of models that use external predictors depend on the availability of future covariate information?

To address these questions, this study compares <span style="color:red">persistence, climatology, ARIMA, SARIMA, ARIMAX, Prophet, Random Forest, XGBoost and an ARIMA+XGBoost residual hybrid</span> using UK annual wheat yield from 1980–2024. All models are evaluated using the same expanding-window temporal design at forecast horizons h = 1–4. Future covariates are forecast in the main experiment so that realised future information is not used. A separate oracle experiment then replaces these forecasts with the observed covariate values to measure how strongly model performance changes when future-input uncertainty is removed. <span style="color:red">A climatology covariate forecast (training-window historical mean) is also used as a no-skill weather reference.</span> Forecasts are compared using RMSE and MAE, supported by Diebold–Mariano tests and prediction-interval evaluation where available.

## 2. Related Work

Crop-yield forecasting has been studied using statistical, machine-learning and deep-learning methods. Reviews by Van Klompenburg et al. [27] and Benos et al. [2] show that weather, soil and remote-sensing variables are commonly used, while tree-based models and neural networks are among the most frequently tested approaches. However, results vary strongly between studies because crops, countries, spatial scales, sample sizes and validation procedures are different. Performance reported on large regional or field-level datasets therefore cannot be assumed to hold for a short national annual series.

Spatial scale is particularly important. Paudel et al. [21] compared machine-learning methods across 35 European crop-country cases and found clearer gains at regional level than at national level. In the UK, Hall et al. [11] showed that meteorological information can support nonlinear winter-wheat forecasting using NARMAX models. More recent datasets such as CYCleSS combine field-level yield with weather, soil and satellite information [6]. These studies show the value of detailed spatial information, but this information is not available in the same form for a single UK national yield series.

Classical time-series models remain useful when the number of observations is small. ARIMA models use past values and forecast errors to represent the behaviour of the target series [5, 13]. ARIMAX extends this structure by adding external predictors, while Prophet models trend changes through estimated changepoints [26]. These methods use fewer parameters than many machine-learning models and can therefore be suitable when only a few decades of annual data are available.

Machine-learning models can represent nonlinear relationships between yield and environmental variables, but they usually need enough data to estimate those relationships reliably. Random Forest and gradient-boosted trees are widely used in crop-yield studies [27, 2]. However, evidence from smaller or more constrained datasets does not always favour the more flexible model. For example, Morales and Villalobos [19] found that Random Forest performed well under chronological evaluation, but its gain over a simple baseline remained limited. Sabo et al. [23] also reported that conventional machine-learning methods could match or outperform deeper models in data-constrained settings. These findings suggest that model complexity alone does not guarantee better forecasts.

Hybrid models try to combine the strengths of statistical and machine-learning approaches. The two-stage framework proposed by Zhang [29] first models the linear component of a series and then applies a second model to the remaining residuals. Similar approaches have been used in agriculture. Pandit et al. [20] compared ARIMAX-based hybrids for crop-yield forecasting in India and found that ARIMAX-LSTM outperformed the individual models in their setting. Hybrid gains have also been reported in agricultural price forecasting [22]. These studies suggest that a second-stage learner can improve a statistical forecast, but they do not show that the same gain will occur in a short UK national yield series.

A separate issue is the treatment of future weather. Models that use weather information need values for the forecast period, but those values are not known when the forecast is made. Zachow et al. [28] showed that wheat-yield forecasts can depend strongly on the quality and timing of seasonal climate information. This means that a model evaluated with observed future weather may appear more accurate than the same model used under realistic forecasting conditions. The problem becomes more important as the forecast horizon increases because more future inputs must be estimated.

Forecast evaluation also affects the conclusions that can be drawn. Random train-test splits do not represent the way forecasts are produced through time, so chronological or expanding-window evaluation is more appropriate for time-series forecasting [25, 4]. Simple baselines are also needed because complex models should be judged against forecasts that can be produced with little modelling effort. Point metrics alone are not sufficient when differences are small; forecast comparison tests such as the Diebold-Mariano test [9] and prediction-interval evaluation provide additional information about whether an apparent improvement is reliable.

Three policy/shock variables are included as <span style="color:red">one-year pulse indicators (=1 in the event year, 0 otherwise) to represent transition-year disruptions in the annual series (n=45), rather than as permanent regime shifts. This encoding is used because the series already contains trend and the small sample limits identification of multiple persistent breaks; post-reform step dummies are a plausible alternative and are noted as a limitation/sensitivity direction.</span> `cap_1992` marks the MacSharry reform implementation year, which reduced cereal support and introduced area-based payments and set-aside requirements [17]. `cap_2005` marks the Single Payment Scheme decoupling year, which separated income support from production decisions [17, 24].

<span style="color:red">The 2022 Russia–Ukraine war disrupted Black Sea grain exports and increased natural gas–linked fertiliser costs; UK ammonium nitrate prices roughly trebled in the 18 months to June 2022 (AHDB, 2022; House of Commons Library, 2022). In response, the overall nitrogen application rate for all crops and grass in Great Britain fell by 16% year-on-year in 2022 (Defra, 2023; AHDB, 2024).</span> The first two events are institutional policy changes; the third is an input-cost shock. All three can shift yield independently of weather, so a model that ignores them risks attributing policy effects to climate.

These policy shifts sit alongside a slower climatic shift: linear trends over 1980–2024 imply warming of about 0.18 °C per decade in autumn, 0.26 °C in winter, 0.21 °C in spring and 0.31 °C at grain fill, and the 2021–2024 mean is 0.7–1.5 °C warmer than 1980–2000 in every window, with spring rainfall about 21% higher. Yields are higher than in 1980–2000, but the trend has flattened from about +0.99 t/ha per decade before 2000 to about +0.15 t/ha per decade after it, with a simple segmented trend placing a break in the mid-1990s and 2021–2024 yields about 2.25 t/ha below the extrapolated pre-2000 path. This flattening coincides with warming but is confounded with decoupling, input costs and varietal change, so it cannot be attributed to climate with 45 national observations [1]; it nevertheless means the weather-yield relationship may be non-stationary [14, 16].

## 3. Dataset

The study uses annual UK wheat yield from 1980 to 2024, giving 45 consecutive observations. Yield is measured in tonnes per hectare (t/ha) and is taken from DEFRA’s national cereal-yield series [7, 8]. The series contains no missing years or duplicate observations. The forecasting target is national annual yield; regional and farm-level prediction are outside the scope of this study.

Weather is represented by eight seasonal variables: temperature and rainfall for autumn, winter, spring and grain fill. Monthly observations are grouped into four periods that broadly match important stages of winter-wheat development. Temperature is represented by the mean monthly temperature within each period, while rainfall is summed over the same months. Table 1 summarises the four seasonal windows.

**Table 1: Seasonal weather windows used to construct the forecasting covariates.**

| Period | Months | Weather variables | Crop stage |
|---|---|---|---|
| Autumn | Oct–Nov | Mean temperature, total rainfall | Establishment |
| Winter | Dec–Feb | Mean temperature, total rainfall | Vernalisation and winter growth |
| Spring | Mar–May | Mean temperature, total rainfall | Stem and ear development |
| Grain fill | Jun–Aug | Mean temperature, total rainfall | Grain development and harvest |

*<span style="color:red">Note: Seasonal windows are assigned to the harvest year: autumn = Oct–Nov(Y−1), winter = Dec(Y−1)–Feb(Y), spring = Mar–May(Y), grain fill = Jun–Aug(Y). Exported as `data/outputs/table1_seasonal_weather_windows.csv`.</span>*

The weather series used for the reported model results is the modelling dataset used by the pipeline. <span style="color:red">Seasonal windows are assigned to the harvest year: autumn = Oct–Nov(Y−1), winter = Dec(Y−1)–Feb(Y), spring = Mar–May(Y), grain fill = Jun–Aug(Y). The same processed modelling table is used consistently across baselines, model evaluation, DM tests, oracle/climatology experiments, and covariate-forecast skill checks.</span>

Three binary event indicators are also included: the 1992 MacSharry reform, the 2005 Single Payment Scheme and the 2022 Russia–Ukraine shock. Each indicator takes the value 1 in the event year and 0 otherwise. These variables are used only as forecasting inputs and are not treated as estimates of the causal effect of the events.

The final modelling table contains 45 annual observations from 1980–2024, one time index, one wheat-yield target and 11 independent predictors (Table 2).

**Table 2: Column-level description of the UK wheat modelling table (45 rows, 1980–2024).**

| Column | Unit / type | Description | Source |
|---|---|---|---|
| year | integer | Harvest year, 1980–2024; time index, not a predictor. | - |
| yield_t_ha | t/ha | Target: national annual UK wheat yield. | DEFRA [7] |
| autumn_temp | °C | Mean Oct–Nov monthly mean temperature; establishment/rooting before winter dormancy. | Met Office [18] |
| autumn_rain | mm | Total Oct–Nov rainfall; establishment/rooting before winter dormancy. | Met Office [18] |
| winter_temp | °C | Mean Dec–Feb monthly mean temperature; vernalisation and winter survival. | Met Office [18] |
| winter_rain | mm | Total Dec–Feb rainfall; vernalisation and winter survival. | Met Office [18] |
| spring_temp | °C | Mean Mar–May monthly mean temperature; tiller survival, ear number and floret fertility. | Met Office [18] |
| spring_rain | mm | Total Mar–May rainfall; tiller survival, ear number and floret fertility. | Met Office [18] |
| grainfill_temp | °C | Mean Jun–Aug monthly mean temperature; grain weight and protein development. | Met Office [18] |
| grainfill_rain | mm | Total Jun–Aug rainfall; grain weight, protein development and harvest conditions. | Met Office [18] |
| cap_1992 | binary | 1 in 1992 (MacSharry reform implementation year), else 0. | Constructed |
| cap_2005 | binary | 1 in 2005 (Single Payment Scheme decoupling year), else 0. | Constructed |
| ukraine_2022 | binary | 1 in 2022 (Russia–Ukraine fertiliser/input-cost shock year), else 0. | Constructed |

*<span style="color:red">Note: Event indicators are one-year pulse indicators (1 in the event year, 0 otherwise) used as forecasting inputs, not causal effect estimates. This table is also exported as `data/outputs/table2_modelling_table_columns.csv`.</span>*

## 4. Methodology

The methodology has three main parts: minimal data preprocessing, expanding-window evaluation across four forecast horizons, and common accuracy and uncertainty measures for comparing the models.

### 4.1 Data preprocessing and temporal alignment

Preprocessing was minimal because the merged dataset contained no missing values or duplicate years. Yield, weather and event variables were joined by year, with no interpolation, imputation or outlier removal. Wheat yield was kept in its original unit of t/ha so that forecast errors remained directly interpretable.

The annual yield series was tested for stationarity before fitting the ARIMA-based models. The Augmented Dickey–Fuller test rejected the unit-root null under both constant and constant-plus-trend specifications (p < 0.01). The differencing order was therefore set to d = 0. No external feature scaling was applied.

A key part of the design is the treatment of future covariates. Weather and other exogenous variables are not assumed to be known beyond the forecast origin. Instead, each future covariate is forecast using a separate univariate ARIMA(1,0,0) model fitted only to the available training data. <span style="color:red">As a no-skill reference, a climatology covariate forecast (training-window historical mean) is also evaluated. Binary event indicators (`cap_1992`, `cap_2005`, `ukraine_2022`) are carried forward using the last observed training value (persistence) in ARIMA, climatology, and oracle covariate constructions, because they are regime indicators rather than weather variables.</span> This rule is applied from h = 1 through h = 4, so the main experiment does not use realised future weather. Observed future covariates are used only in a separate oracle experiment.

### 4.2 Expanding-window evaluation

Model performance is evaluated using an expanding-window design. The first training window contains observations from 1980 to 2000. The training set then grows by one year at each forecast origin, while future observations remain outside the training data. Forecasts are produced at horizons h = 1, h = 2, h = 3 and h = 4. Because fewer target years are available at longer horizons, the number of out-of-sample forecasts decreases from 24 at h = 1 to 23 at h = 2, 22 at h = 3 and 21 at h = 4. All models are evaluated on the same target years within each horizon.

**Table 3: Expanding-window evaluation by forecast horizon.** <span style="color:red">(Corrected to show full evaluation design.)</span>

| Forecast horizon | Train start | Initial train end | First test year | Last test year | Number of test years | Models evaluated |
|---:|---:|---:|---:|---:|---:|---:|
| h = 1 | 1980 | 2000 | 2001 | 2024 | 24 | <span style="color:red">10</span> |
| h = 2 | 1980 | 2000 | 2002 | 2024 | 23 | <span style="color:red">10</span> |
| h = 3 | 1980 | 2000 | 2003 | 2024 | 22 | <span style="color:red">10</span> |
| h = 4 | 1980 | 2000 | 2004 | 2024 | 21 | <span style="color:red">10</span> |

*<span style="color:red">Note: Expanding-window CV uses 1980–2000 as the initial training window and evaluates forecasts for 2001–2024 test years. `n_test` decreases at longer horizons because fewer target years are available. "Models evaluated" counts model outputs per horizon in the comparison file (including baselines). Exported as `data/outputs/table3_expanding_window_by_horizon.csv`.</span>*

### 4.3 Evaluation measures

Point forecast accuracy is assessed mainly using root mean squared error (RMSE) and mean absolute error (MAE). RMSE gives greater weight to large forecast errors, while MAE gives the average absolute difference between predicted and observed yield. Both are reported in t/ha.

<span style="color:red">For each horizon, let \(y_i\) denote observed yield, \(\hat{y}_i\) the forecast, and \(n\) the number of out-of-sample forecasts:</span>

<span style="color:red">\(\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}\), \(\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|\).</span>

Pairwise forecast differences are assessed using the Diebold–Mariano test with the Harvey–Leybourne–Newbold (HLN) small-sample correction. <span style="color:red">Tests are carried out using both squared-error (MSE) and absolute-error (MAE) loss, for 28 pairwise model comparisons at each horizon (8 evaluated non-baseline models). Results are reported at the 5% level and after Bonferroni correction within each (horizon, loss) family.</span> The tests are interpreted cautiously because the number of forecast errors is small and multi-step forecasts overlap for h > 1.

For models that produce prediction intervals, forecast uncertainty is assessed using 95% interval coverage and average interval width. Coverage measures how often the observed yield falls inside the forecast interval, while width shows how broad the interval is.

## 5. Experimental Setup

<span style="color:red">Nine forecasting approaches</span> are compared in the main manuscript: persistence and climatology baselines, plus ARIMA, SARIMA, ARIMAX, Prophet, Random Forest, XGBoost and an ARIMA+XGBoost residual hybrid. <span style="color:red">(The pipeline output also includes a Naive RandomWalk baseline; it is numerically identical to persistence in this point-forecast setup and is omitted from the main tables.)</span> All methods are evaluated on the same forecast origins and target years within each horizon.

**Table 4: Forecasting models and their main specifications.** <span style="color:red">(Corrected for leakage-free tuning and covariate handling.)</span>

| Model | Type | Covariates | Model selection / tuning | PI |
|---|---|---|---|---|
| Persistence | Baseline | None | Last observed yield | No |
| Climatology | Baseline | None | Training-window historical mean | No |
| ARIMA | Univariate | None | AICc, p,q ∈ [0,3], d=0 | Yes |
| SARIMA | Univariate seasonal | None | AICc seasonal search | Yes |
| ARIMAX | Multivariate | 11 exogenous (forecasted/climatology/oracle as specified) | ARIMA component selected by AICc | Yes |
| Prophet | Additive trend | All 11 covariates | Changepoint prior selected on training window | Yes |
| Random Forest | Tree ensemble | All 11 covariates | <span style="color:red">TS-CV tuned on initial 1980–2000 window only; fixed for 2001–2024 evaluation</span> | No |
| XGBoost | Boosted trees | All 11 covariates | <span style="color:red">TS-CV + early stopping on initial 1980–2000 window only; fixed for 2001–2024 evaluation</span> | No |
| ARIMA+XGBoost | Residual hybrid | Stage 2: all 11 covariates | <span style="color:red">ARIMA on training window; XGBoost residual stage tuned on initial 1980–2000 window only; fixed for 2001–2024 evaluation</span> | No |

*<span style="color:red">Note: The codebase also evaluates a Naive RandomWalk baseline (same point forecast as persistence in this implementation) in `data/outputs/model_comparison_results_corrected.csv`; it is excluded from the main paper comparison but retained in the output for transparency. Exported as `data/outputs/table4_model_specifications.csv`.</span>*

For ARIMA, the differencing order is fixed at d = 0, while p and q are selected from 0–3 using AICc. ARIMAX uses an ARIMA component together with exogenous predictors. Prophet uses a piecewise-linear trend and exogenous variables; annual seasonality is disabled because the series is annual.

Random Forest uses 500 trees, while XGBoost is fitted with up to 500 boosting rounds and early stopping. <span style="color:red">Random Forest and XGBoost hyperparameters were selected once using time-series cross-validation on the initial 1980–2000 training window only (no 2001–2024 observations used). The selected parameters were then held fixed for the expanding-window evaluation. The XGBoost stage of the hybrid was tuned in the same way using ARIMA residuals computed from the 1980–2000 training window only. This removes the full-series tuning leakage flagged in review. Per-origin nested retuning remains a possible robustness check but is not the reported run.</span>

The ARIMA+XGBoost hybrid is fitted in two stages. ARIMA first produces the yield forecast. XGBoost is then trained to predict the ARIMA residuals using the 11 exogenous variables. The final forecast is

$$\hat{y}^{hybrid}_{t+h} = \hat{y}^{ARIMA}_{t+h} + \hat{e}^{XGB}_{t+h}.$$

Prediction intervals are not reported for the hybrid because the second-stage correction changes the forecast-error distribution of the ARIMA component.

For all models that use exogenous variables, the main experiment uses forecasted future covariates rather than observed future values. <span style="color:red">The climatology covariate forecast uses the training-window historical mean for weather covariates and last-known values for event dummies. The oracle experiment uses observed future weather values when available (and last-known values for event dummies) and is diagnostic only.</span>

## 6. Results

The comparison provides a clear horizon-dependent pattern. Models that perform well one year ahead do not necessarily retain that advantage at longer horizons, and greater model complexity does not consistently improve forecast accuracy. <span style="color:red">All results below are from the corrected leakage-free rerun (tree-based models tuned on 1980–2000 only, fixed for 2001–2024 evaluation). Figure 2 (RMSE by horizon) is exported as `data/outputs/Figure2_RMSE_horizons_corrected.png`/`.pdf`.</span>

### 6.1 Forecast accuracy across horizons

Table 5 shows that model performance changes with forecast horizon. Prophet has the lowest RMSE at h = 1 (<span style="color:red">0.679</span> t/ha). <span style="color:red">ARIMA+XGBoost records the lowest point-estimate RMSE from h = 2 to h = 4, with RMSE values of 0.680, 0.673 and 0.708 t/ha, respectively.</span> ARIMA remains relatively stable across the four horizons, with RMSE between <span style="color:red">0.727 and 0.779</span> t/ha.

The simple baselines also become more competitive at longer horizons. At h = 1, Prophet, ARIMA+XGBoost, ARIMA, SARIMA and ARIMAX perform better than persistence (<span style="color:red">0.816</span> t/ha) and climatology (<span style="color:red">0.835</span> t/ha). At h = 4, persistence reaches <span style="color:red">0.773</span> t/ha and performs <span style="color:red">slightly better than ARIMA (0.779 t/ha)</span>, as well as SARIMA, ARIMAX and Prophet. <span style="color:red">(The Naive RandomWalk baseline yields the same point forecast as persistence in this implementation and is reported in the CSV output but not duplicated in the main table.)</span> Random Forest and XGBoost perform worse than both baselines at every horizon.

**Table 5: RMSE (t/ha) by model and forecast horizon.** <span style="color:red">(Corrected leakage-free values; lowest value at each horizon in **bold**.)</span>

| Model | h=1 (n=24) | h=2 (n=23) | h=3 (n=22) | h=4 (n=21) |
|---|---:|---:|---:|---:|
| Climatology | 0.835 | 0.868 | 0.875 | 0.893 |
| Persistence | 0.816 | 0.862 | 0.846 | 0.773 |
| ARIMA | 0.740 | 0.727 | 0.736 | 0.779 |
| SARIMA | 0.736 | 0.769 | 0.804 | 0.827 |
| ARIMAX | <span style="color:red">0.769</span> | <span style="color:red">0.811</span> | <span style="color:red">0.828</span> | <span style="color:red">0.864</span> |
| Prophet | **0.679** | <span style="color:red">0.771</span> | <span style="color:red">0.783</span> | <span style="color:red">0.885</span> |
| Random Forest | <span style="color:red">0.917</span> | <span style="color:red">0.966</span> | <span style="color:red">1.004</span> | <span style="color:red">1.041</span> |
| XGBoost | <span style="color:red">1.206</span> | <span style="color:red">1.238</span> | <span style="color:red">1.330</span> | <span style="color:red">1.364</span> |
| ARIMA+XGBoost | <span style="color:red">0.697</span> | **<span style="color:red">0.680</span>** | **<span style="color:red">0.673</span>** | **<span style="color:red">0.708</span>** |

*<span style="color:red">Note: Values marked in red are corrected after leakage-free initial-window tuning (RF/XGBoost/hybrid XGBoost stage tuned on 1980–2000 only; fixed before 2001–2024 evaluation). Cells in bold are the minimum RMSE at each horizon. The qualitative pattern is unchanged, but corrected values should be used in all manuscript tables/text. Exported as `data/outputs/table5_rmse_by_model_horizon.csv`.</span>*

MAE supports the same general pattern. <span style="color:red">Table 6 now reports MAE for all horizons (h=1–4), addressing the selective-reporting review comment.</span> Prophet has the lowest MAE at h = 1 (<span style="color:red">0.552</span> t/ha), closely followed by ARIMA+XGBoost (<span style="color:red">0.554</span> t/ha). At h = 4, ARIMA+XGBoost has the lowest MAE (<span style="color:red">0.600</span> t/ha), followed by persistence (<span style="color:red">0.653</span> t/ha) and ARIMA (<span style="color:red">0.665</span> t/ha).

**Table 6: MAE (t/ha) by model and forecast horizon.** <span style="color:red">(Corrected; lowest value at each horizon in **bold**. Includes all horizons h=1–4.)</span>

*<span style="color:red">Note: Cells in bold are the minimum MAE at each horizon. Lowest MAE: Prophet at h=1 (0.552); ARIMA+XGBoost at h=2 (0.526), h=3 (0.541), h=4 (0.600). Exported as `data/outputs/table6_mae_h1_h4.csv` (h=1/h=4) with full all-horizon values in `model_comparison_results_corrected.csv`.</span>*

| Model | h=1 | h=2 | h=3 | h=4 |
|---|---:|---:|---:|---:|
| Climatology | 0.716 | 0.757 | 0.762 | 0.775 |
| Persistence | 0.674 | 0.695 | 0.658 | 0.653 |
| ARIMA | 0.593 | 0.582 | 0.595 | 0.665 |
| SARIMA | 0.606 | 0.612 | 0.665 | 0.698 |
| ARIMAX | <span style="color:red">0.630</span> | <span style="color:red">0.683</span> | <span style="color:red">0.697</span> | <span style="color:red">0.733</span> |
| Prophet | **0.552** | <span style="color:red">0.651</span> | <span style="color:red">0.638</span> | <span style="color:red">0.760</span> |
| Random Forest | <span style="color:red">0.760</span> | <span style="color:red">0.848</span> | <span style="color:red">0.894</span> | <span style="color:red">0.914</span> |
| XGBoost | <span style="color:red">0.960</span> | <span style="color:red">1.101</span> | <span style="color:red">1.224</span> | <span style="color:red">1.243</span> |
| ARIMA+XGBoost | <span style="color:red">0.554</span> | **<span style="color:red">0.526</span>** | **<span style="color:red">0.541</span>** | **<span style="color:red">0.600</span>** |

### 6.2 Statistical comparison and prediction intervals

The RMSE differences do not mean that the leading models are statistically different. <span style="color:red">Table 7 summarises the Diebold–Mariano tests (HLN-corrected, squared-error loss; 28 pairwise comparisons per horizon among the 8 evaluated non-baseline models).</span> <span style="color:red">At h = 1, 7 of 28 MSE comparisons are significant at the 5% level, but only 1 remains significant after Bonferroni correction. After Bonferroni correction, 5 comparisons remain significant at h = 2, 10 at h = 3, and 7 at h = 4.</span> Most significant differences involve Random Forest or XGBoost, which also have the largest forecast errors.

<span style="color:red">Crucially, none of the comparisons among Prophet, ARIMA and ARIMA+XGBoost is significant at the uncorrected 5% level. The smallest p-value among these three models is 0.112 (Prophet vs ARIMA+XGBoost, h = 4, MSE, HLN-corrected; Bonferroni-adjusted p = 1.00). The ranking of the leading models should therefore be treated as a numerical/descriptive difference rather than evidence of statistical superiority.</span>

**Table 7: Number of significant pairwise Diebold–Mariano comparisons using squared-error loss.** <span style="color:red">(Corrected.)</span>

| Horizon | Test observations | Pairwise comparisons (MSE) | p < 0.05 | Bonferroni-significant |
|---:|---:|---:|---:|---:|
| h = 1 | 24 | <span style="color:red">28</span> | <span style="color:red">7</span> | <span style="color:red">1</span> |
| h = 2 | 23 | <span style="color:red">28</span> | <span style="color:red">11</span> | <span style="color:red">5</span> |
| h = 3 | 22 | <span style="color:red">28</span> | <span style="color:red">13</span> | <span style="color:red">10</span> |
| h = 4 | 21 | <span style="color:red">28</span> | <span style="color:red">7</span> | <span style="color:red">7</span> |

*<span style="color:red">Note: DM tests were computed on final corrected forecast errors (HLN small-sample correction; two-sided). 28 pairwise comparisons per horizon among 8 evaluated non-baseline models. Bonferroni correction is applied within each (horizon, loss) family. Both MSE and MAE loss results are saved in `table7_dm_tests_hln_bonferroni.csv`; the compact summary is exported as `table7_dm_significant_counts_summary.csv` and per-model counts as `table7_dm_significant_counts_mse.csv`. Some ARIMA-family pairwise differences appear at h=3/h=4 under MSE, but the top-ranked models (Prophet, ARIMA+XGBoost, ARIMA) are not statistically distinguishable.</span>*

Prediction intervals give a different view of forecast reliability. Table 8 shows 95% interval coverage and average width for ARIMA, SARIMA, ARIMAX and Prophet. No model reaches 95% coverage at every horizon. SARIMA comes closest at the longer horizons, with 95.5% coverage at h = 3 and 95.2% at h = 4. ARIMA also reaches 95.5% at h = 3. Prophet has narrower intervals, but its coverage is lower, falling from 75.0% at h = 1 to 61.9% at h = 4.

**Table 8: Coverage and average width of 95% prediction intervals.** <span style="color:red">(From corrected PI outputs.)</span>

*<span style="color:red">Note: Prediction intervals are reported for ARIMA, SARIMA, ARIMAX and Prophet (models that expose interval forecasts). Lower interval score is better. Exported as `data/outputs/table8_pi_coverage_width_95.csv`.</span>*

| Model | Horizon | Coverage (%) | Avg width (t/ha) | Avg interval score | n |
|---|---:|---:|---:|---:|---:|
| ARIMA | 1 | 79.2% | 2.110 | 3.974 | 24 |
| ARIMA | 2 | 87.0% | 2.265 | 4.650 | 23 |
| ARIMA | 3 | 95.5% | 2.470 | 3.750 | 22 |
| ARIMA | 4 | 90.5% | 2.570 | 3.551 | 21 |
| SARIMA | 1 | 83.3% | 2.300 | 3.323 | 24 |
| SARIMA | 2 | 91.3% | 2.720 | 4.000 | 23 |
| SARIMA | 3 | 95.5% | 2.869 | 3.908 | 22 |
| SARIMA | 4 | 95.2% | 2.928 | 3.409 | 21 |
| ARIMAX | 1 | 79.2% | 2.210 | 4.162 | 24 |
| ARIMAX | 2 | 91.3% | 2.547 | 4.299 | 23 |
| ARIMAX | 3 | 90.9% | 2.651 | 4.032 | 22 |
| ARIMAX | 4 | 85.7% | 2.685 | 4.263 | 21 |
| Prophet | 1 | 75.0% | 1.576 | 4.954 | 24 |
| Prophet | 2 | 73.9% | 1.597 | 5.175 | 23 |
| Prophet | 3 | 72.7% | 1.584 | 6.114 | 22 |
| Prophet | 4 | 61.9% | 1.586 | 7.938 | 21 |

### 6.3 Effect of future covariate information

The main experiment uses forecasted future covariates because the actual future weather is not known when a forecast is made. The oracle experiment replaces these forecasts with observed future values. <span style="color:red">A climatology covariate baseline (training-window mean for weather; last-known event dummy) is also included as a no-skill reference.</span>

Random Forest and XGBoost improve strongly when observed future covariates are used. <span style="color:red">At h = 4, Random Forest improves from 1.041 to 0.816 t/ha, while XGBoost improves from 1.364 to 0.774 t/ha.</span> These results show that errors in future covariate forecasts are an important part of the poor performance of the standalone tree models.

The hybrid behaves very differently. <span style="color:red">Its RMSE increases from 0.697 to 2.020 t/ha at h = 1 when observed covariates are used. At h = 4, RMSE increases from 0.708 to 1.370 t/ha.</span> The hybrid therefore performs better with forecasted/climatology covariates than with observed covariates. <span style="color:red">This indicates that its apparent multi-year advantage is conditional on imperfect covariate inputs and on the residual-correction structure, not on robust skill under known future weather.</span>

**Table 9: RMSE (t/ha) using forecasted covariates (Std), climatology-mean covariates (Clim), and observed future covariates (Obs/Oracle).** <span style="color:red">(Corrected.)</span>

*<span style="color:red">Note: Std = ARIMA(1,0,0) weather forecast / last-known event dummy. Clim = training-window historical mean for weather / last-known event dummy (no-skill reference). Obs/Oracle = observed future weather when available / last-known event dummy. ARIMA has no exogenous covariates. Exported as `data/outputs/table9_std_clim_obs_covariates.csv`.</span>*

| Model | Horizon | Std RMSE (forecasted covariates) | Clim RMSE (historical-mean covariates) | Obs RMSE (observed future covariates) |
|---|---:|---:|---:|---:|
| ARIMAX | 1 | <span style="color:red">0.769</span> | <span style="color:red">0.757</span> | <span style="color:red">0.726</span> |
| ARIMAX | 2 | <span style="color:red">0.811</span> | <span style="color:red">0.819</span> | <span style="color:red">0.772</span> |
| ARIMAX | 3 | <span style="color:red">0.828</span> | <span style="color:red">0.829</span> | <span style="color:red">0.849</span> |
| ARIMAX | 4 | <span style="color:red">0.864</span> | <span style="color:red">0.865</span> | <span style="color:red">0.788</span> |
| Random Forest | 1 | <span style="color:red">0.917</span> | <span style="color:red">0.971</span> | <span style="color:red">0.781</span> |
| Random Forest | 2 | <span style="color:red">0.966</span> | <span style="color:red">1.007</span> | <span style="color:red">0.812</span> |
| Random Forest | 3 | <span style="color:red">1.004</span> | <span style="color:red">1.020</span> | <span style="color:red">0.810</span> |
| Random Forest | 4 | <span style="color:red">1.041</span> | <span style="color:red">1.047</span> | <span style="color:red">0.816</span> |
| XGBoost | 1 | <span style="color:red">1.206</span> | <span style="color:red">1.320</span> | <span style="color:red">0.762</span> |
| XGBoost | 2 | <span style="color:red">1.238</span> | <span style="color:red">1.356</span> | <span style="color:red">0.762</span> |
| XGBoost | 3 | <span style="color:red">1.330</span> | <span style="color:red">1.383</span> | <span style="color:red">0.751</span> |
| XGBoost | 4 | <span style="color:red">1.364</span> | <span style="color:red">1.392</span> | <span style="color:red">0.774</span> |
| ARIMA+XGBoost | 1 | <span style="color:red">0.697</span> | <span style="color:red">0.712</span> | <span style="color:red">2.020</span> |
| ARIMA+XGBoost | 2 | <span style="color:red">0.680</span> | <span style="color:red">0.681</span> | <span style="color:red">1.369</span> |
| ARIMA+XGBoost | 3 | <span style="color:red">0.673</span> | <span style="color:red">0.669</span> | <span style="color:red">1.347</span> |
| ARIMA+XGBoost | 4 | <span style="color:red">0.708</span> | <span style="color:red">0.706</span> | <span style="color:red">1.370</span> |
| Prophet | 1 | <span style="color:red">0.679</span> | <span style="color:red">0.679</span> | <span style="color:red">0.679</span> |
| Prophet | 2 | <span style="color:red">0.771</span> | <span style="color:red">0.780</span> | <span style="color:red">0.769</span> |
| Prophet | 3 | <span style="color:red">0.783</span> | <span style="color:red">0.784</span> | <span style="color:red">0.717</span> |
| Prophet | 4 | <span style="color:red">0.885</span> | <span style="color:red">0.881</span> | <span style="color:red">0.804</span> |
| ARIMA (no exog) | 1 | 0.740 | 0.740 | 0.740 |
| ARIMA (no exog) | 2 | 0.727 | 0.727 | 0.727 |
| ARIMA (no exog) | 3 | 0.736 | 0.736 | 0.736 |
| ARIMA (no exog) | 4 | 0.779 | 0.779 | 0.779 |

<span style="color:red">Direct weather-covariate forecast skill was also checked (ARIMA(1,0,0) vs climatology, RMSE/MAE on covariate forecasts). ARIMA was better on only 9 of 32 covariate×horizon RMSE cases; mean RMSE improvement vs climatology was negative at all horizons (-3.31%, -0.64%, -0.66%, -0.22% for h=1–4). This supports using climatology as a no-skill reference and shows that ARIMA covariate forecasts are not uniformly superior. The direct comparison is exported as `data/outputs/weather_forecast_skill_arima_vs_climatology.csv`.</span>

## 7. Discussion

The main finding is that model performance changes with forecast horizon. Prophet records the lowest RMSE at h = 1, but its error increases as the horizon becomes longer. In contrast, ARIMA+XGBoost records the lowest point-estimate RMSE from h = 2 to h = 4. ARIMA also remains relatively stable across the four horizons. This means that model choice cannot be based on one forecast horizon alone.

<span style="color:red">However, the Diebold–Mariano tests show that the differences among Prophet, ARIMA and ARIMA+XGBoost are not statistically significant. The observed rankings should therefore be interpreted as descriptive differences in this dataset rather than as evidence of general superiority.</span>

The relatively strong performance of ARIMA is important given the small sample. The dataset contains only 45 annual observations, which gives flexible models little information from which to estimate complex relationships. Random Forest and XGBoost perform worse than the simpler baselines at every horizon under the main forecasting setting. This does not imply that tree-based models are unsuitable for crop-yield forecasting in general; it shows that they offer no advantage in this particular small-sample setting.

The oracle experiment helps explain part of this behaviour. When forecasted future covariates are replaced with observed values, both Random Forest and XGBoost improve substantially. This shows that their poor performance is partly related to uncertainty in future inputs. <span style="color:red">The climatology covariate baseline gives a similar message: for RF/XGBoost, climatology weather is similar to or worse than ARIMA-projected weather, while oracle weather is much better, confirming that future-weather knowledge is the main bottleneck.</span>

The hybrid result requires caution. ARIMA+XGBoost performs well when forecasted covariates are used, but its error increases sharply when those covariates are replaced with observed values. <span style="color:red">Because the XGBoost stage learns to correct ARIMA residuals using training-window covariates, and because standalone XGBoost is unstable in this small sample, oracle weather can induce a harmful covariate-distribution shift at prediction time. The hybrid’s gain is therefore conditional on the operational covariate-forecast setting and should not be presented as robust skill under known future weather.</span>

Prediction intervals also change the interpretation of point forecasts. Prophet has the lowest RMSE at h = 1, but its interval coverage is only 75.0% and falls to 61.9% at h = 4. ARIMA and SARIMA produce wider intervals but generally achieve better coverage. Point accuracy and interval calibration should therefore be considered together.

<span style="color:red">Limitations (updated): the national series is short (45 years; 21–24 test errors per horizon), so DM tests have limited power and h>1 errors overlap. Event indicators are one-year pulses and cannot represent longer policy effects. The reported rerun fixes tree hyperparameters after initial-window tuning (leakage-free) rather than using fully nested per-origin retuning; nested retuning is a robustness check. The results apply to national annual wheat yield and may not transfer to regional/field-scale settings. The paper Tables 1–9 are reproducible from the saved CSVs in `data/outputs/` and the display cell in `run_leakage_free.ipynb`.</span>

## 8. Conclusion and Future Work

This study compared statistical, machine-learning and hybrid approaches for forecasting UK annual wheat yield across horizons of one to four years. <span style="color:red">The corrected leakage-free results show that model performance depends on forecast horizon.</span> Prophet records the lowest RMSE at h = 1 (0.679 t/ha), while ARIMA+XGBoost records the lowest <span style="color:red">point-estimate</span> RMSE from h = 2 to h = 4 (<span style="color:red">0.680–0.708</span> t/ha). ARIMA remains comparatively stable across all four horizons.

<span style="color:red">The numerical ranking of the leading models should be treated cautiously. Diebold–Mariano tests do not show significant differences among Prophet, ARIMA and ARIMA+XGBoost. Prediction intervals also show that low point error does not always mean better uncertainty estimates: Prophet has the lowest one-year RMSE but lower interval coverage than ARIMA-family models.</span>

The oracle/climatology experiments show that future covariate uncertainty is an important part of the forecasting problem. Observed future covariates improve Random Forest and XGBoost substantially, but they make the ARIMA+XGBoost hybrid considerably worse. <span style="color:red">The hybrid’s advantage therefore depends on imperfect operational covariate inputs and is not robust under known future weather.</span>

No single model is preferred for every forecasting setting. Prophet performs best numerically at the shortest horizon, the hybrid performs best numerically at longer horizons, and ARIMA offers stable performance without depending on future weather forecasts. Model choice should therefore consider forecast horizon, uncertainty in future inputs, baseline performance, and prediction-interval quality rather than point error alone.

Future work should include fully nested per-origin retuning as a robustness check, lagged-yield predictors in standalone machine-learning models, alternative weather-forecast methods, and regional/county-level aggregation.

## References (additions for corrected text)

<span style="color:red">AHDB. (2022). GB fertiliser prices. Agriculture and Horticulture Development Board. https://ahdb.org.uk/GB-fertiliser-prices (accessed 7 Dec 2026).</span>  
<span style="color:red">AHDB. (2024, March 25). Where does the UK import fertiliser from? Agriculture and Horticulture Development Board. https://ahdb.org.uk/news/where-does-the-uk-import-fertiliser-from</span>  
<span style="color:red">Defra. (2023, July 27). British Survey of Fertiliser Practice 2022. UK Government. https://www.gov.uk/government/statistics/british-survey-of-fertiliser-practice-2022</span>  
<span style="color:red">House of Commons Library. (2022, July 18). The effect of the war in Ukraine on UK farming and food production (CDP-2022-0147). UK Parliament. https://researchbriefings.files.parliament.uk/documents/CDP-2022-0147/CDP-2022-0147.pdf</span>

*(Retain original references [1]–[29] and renumber/add these as needed in the final journal format.)*
