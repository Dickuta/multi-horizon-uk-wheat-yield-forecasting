"""
features.py

Feature engineering helpers shared by the model stage.

The only exogenous-feature engineering used in the corrected pipeline is the
multi-step-ahead forecast of every covariate with a plain ARIMA(1, 0, 0)
model fitted on the training window. This mirrors operational practice: to
forecast yield for year Y+h the model must first obtain the weather of that
year, so those values are projected from the covariates' own history.
"""

import warnings

import numpy as np


DEFAULT_PERSISTENCE_COLS = {"cap_1992", "cap_2005", "ukraine_2022"}


def forecast_exogenous(train_df, covariate_cols, horizon, persistence_cols=None):
    """Forecast every covariate for ``horizon`` steps ahead.

    Weather/continuous covariates are projected with ARIMA(1,0,0) fitted on the
    training window only. Binary event indicators use the last observed training
    value carried forward, avoiding nonsensical fractional ARIMA values for
    regime dummies. No future/test values are used.
    """
    from statsmodels.tsa.arima.model import ARIMA

    persistence_cols = DEFAULT_PERSISTENCE_COLS if persistence_cols is None else set(persistence_cols)
    forecasts = {}
    for col in covariate_cols:
        y = train_df[col].dropna().values
        if col in persistence_cols:
            # Event indicators: persist last known regime (leakage-free).
            last = float(y[-1]) if len(y) else 0.0
            forecasts[col] = np.full(horizon, last)
            continue
        if len(y) < 5:
            forecasts[col] = np.full(horizon, float(np.mean(y)) if len(y) else 0.0)
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ARIMA(y, order=(1, 0, 0))
                fitted = model.fit()
            pred = fitted.forecast(steps=horizon)
            vals = pred.values if hasattr(pred, "values") else np.asarray(pred)
            forecasts[col] = vals.ravel()
        except Exception:
            # Degenerate series -> flat forecast at the training mean.
            forecasts[col] = np.full(horizon, float(np.mean(y)))
    return forecasts


def forecast_exogenous_climatology(train_df, covariate_cols, horizon, persistence_cols=None):
    """Forecast covariates by the training-window mean (weather climatology).

    Weather/continuous covariates use the historical mean observed in the
    training window only (no future/test values). Binary event indicators use
    the last observed training value carried forward, since a mean is not a
    meaningful regime forecast for dummies.
    """
    persistence_cols = DEFAULT_PERSISTENCE_COLS if persistence_cols is None else set(persistence_cols)
    forecasts = {}
    for col in covariate_cols:
        y = train_df[col].dropna().values
        if col in persistence_cols:
            last = float(y[-1]) if len(y) else 0.0
            forecasts[col] = np.full(horizon, last)
            continue
        mean_val = float(np.mean(y)) if len(y) else 0.0
        forecasts[col] = np.full(horizon, mean_val)
    return forecasts


def oracle_forecast_factory(data, covariate_cols=None, persistence_cols=None):
    """Return an oracle exogenous-forecast function.

    Weather/continuous covariates use observed future actuals when available in
    ``data`` (oracle knowledge) and fall back to the training-window mean when a
    future year is missing. Binary event indicators persist the last observed
    training value (no future leakage) because they are known regime indicators,
    not weather forecasts.
    """
    import config

    if covariate_cols is None:
        covariate_cols = config.COVARIATE_COLS
    persistence_cols = DEFAULT_PERSISTENCE_COLS if persistence_cols is None else set(persistence_cols)
    weather_cols = [c for c in covariate_cols if c not in persistence_cols]

    def oracle_fc(train_df, cov_cols, horizon):
        last_year = int(train_df["year"].max())
        forecasts = {}
        for col in cov_cols:
            if col in weather_cols:
                vals = []
                for step in range(1, horizon + 1):
                    target = last_year + step
                    row = data[data["year"] == target]
                    if len(row):
                        vals.append(float(row[col].iloc[0]))
                    else:
                        vals.append(float(train_df[col].dropna().mean()))
                forecasts[col] = np.array(vals)
            else:
                y = train_df[col].dropna().values
                forecasts[col] = np.full(horizon, float(y[-1]) if len(y) else 0.0)
        return forecasts

    return oracle_fc
