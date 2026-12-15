import warnings, numpy as np, pandas as pd, os, traceback
warnings.filterwarnings('ignore')
import config
from src.cv import ExpandingWindowCV, evaluate_baseline
from src.features import forecast_exogenous_climatology, oracle_forecast_factory
from src.metrics import rmse, mae, diebold_mariano
from src.models import (
    reset_fit_cache, persistence_factory, arima_factory, sarima_factory, arimax_factory,
    prophet_factory, make_rf_factory, make_xgb_factory, make_hybrid_factory,
    tune_rf, tune_xgb, fit_best_arima
)
from functools import partial
from sklearn.model_selection import TimeSeriesSplit
# Leakage-free protocol: tune once on the initial training window only
# (1980-INITIAL_TRAIN_END), then keep params fixed for 2001-2024 evaluation.
data = pd.read_csv(config.MODEL_TABLE_FILE)
model_order = config.MODEL_ORDER
outdir = config.OUTPUT_DIR
train0 = data[data['year'] <= config.INITIAL_TRAIN_END].copy()
X0 = train0[config.COVARIATE_COLS].values
y0 = train0['yield_t_ha'].values
tscv = TimeSeriesSplit(n_splits=config.TSCV_N_SPLITS)
print('tuning...', flush=True)
rf_params = tune_rf(X0, y0, tscv)
arima0 = fit_best_arima(y0, range(0,4), range(0,2), range(0,4))
resid0 = y0 - arima0.fittedvalues
xgb_hybrid_params = tune_xgb(X0, np.asarray(resid0), tscv)
xgb_params = tune_xgb(X0, y0, tscv)
print('tuned', flush=True)
summaries=[]; details=[]
rows=[]
for horizon in config.HORIZONS:
    for name, fn in [('Climatology', lambda tr: tr['yield_t_ha'].mean()), ('Naive_RandomWalk', lambda tr: tr['yield_t_ha'].iloc[-1])]:
        y_true,y_pred = evaluate_baseline(data, horizon, fn, config.INITIAL_TRAIN_END)
        rows.append({'model':name,'horizon':horizon,'rmse':rmse(y_true,y_pred),'mae':mae(y_true,y_pred),'n_test':len(y_true),'avg_train_time_s':0.0,'avg_peak_memory_mb':0.0})
summaries.append(pd.DataFrame(rows))
models = [
    ('Persistence', persistence_factory),
    ('ARIMA', arima_factory),
    ('SARIMA', sarima_factory),
    ('ARIMAX', arimax_factory),
    ('RandomForest', make_rf_factory(rf_params)),
    ('XGBoost', make_xgb_factory(xgb_params)),
    ('ARIMA+XGBoost', make_hybrid_factory(xgb_hybrid_params)),
    ('Prophet', prophet_factory),
]
for name, factory in models:
    try:
        reset_fit_cache()
        cv = ExpandingWindowCV(data, factory, name)
        s=cv.evaluate(); d=pd.DataFrame(cv.results)
        summaries.append(s); details.append(d)
        pd.concat(summaries, ignore_index=True).to_csv(outdir/'model_comparison_results_corrected_partial.csv', index=False)
        pd.concat(details, ignore_index=True).to_csv(outdir/'model_details_results_corrected_partial.csv', index=False)
        print(name,'done', len(d), flush=True)
    except Exception:
        print(name,'FAILED', flush=True)
        traceback.print_exc()
comparison=pd.concat(summaries, ignore_index=True)
details_df=pd.concat(details, ignore_index=True)
comparison.to_csv(config.OUTPUT_FILES['comparison'], index=False)
details_df.to_csv(config.OUTPUT_FILES['details'], index=False)
# DM
dm_rows=[]
for horizon in config.HORIZONS:
    pivot_h = details_df[details_df['horizon']==horizon].pivot(index='test_year', columns='model', values='y_pred')
    actuals = details_df[details_df['horizon']==horizon].groupby('test_year')['y_true'].first()
    merged=pivot_h.join(actuals.rename('actual'))
    models_list=[m for m in model_order if m in merged.columns and m not in ('Naive_RandomWalk','Climatology')]
    for i,m1 in enumerate(models_list):
        for m2 in models_list[i+1:]:
            sub=merged[['actual',m1,m2]].dropna()
            if len(sub)<5: continue
            for loss in ['MSE','MAE']:
                stat,pval = diebold_mariano(sub['actual'].values, sub[m1].values, sub[m2].values, loss=loss, h=horizon)
                dm_rows.append({'horizon':horizon,'model_1':m1,'model_2':m2,'loss':loss,'dm_stat':stat,'p_value':pval,'n':len(sub),'sig_0_05':bool(pval < 0.05)})
pd.DataFrame(dm_rows).to_csv(config.OUTPUT_FILES['dm_tests'], index=False)
print('dm done', flush=True)
# oracle+clim
oracle_fc = oracle_forecast_factory(data, covariate_cols=config.COVARIATE_COLS)
clim_fc = forecast_exogenous_climatology
exog_specs = [('ARIMAX', arimax_factory), ('RandomForest', make_rf_factory(rf_params)), ('XGBoost', make_xgb_factory(xgb_params)), ('ARIMA+XGBoost', make_hybrid_factory(xgb_hybrid_params)), ('Prophet', prophet_factory)]
oracle_summaries=[]; clim_summaries=[]
for name, factory in exog_specs:
    try:
        reset_fit_cache(); oracle_summaries.append(ExpandingWindowCV(data, partial(factory, oracle_fc=oracle_fc), name).evaluate())
        reset_fit_cache(); clim_summaries.append(ExpandingWindowCV(data, partial(factory, oracle_fc=clim_fc), name).evaluate())
        print('oracle/clim', name, flush=True)
    except Exception:
        print('oracle/clim FAILED', name, flush=True); traceback.print_exc()
if oracle_summaries:
    oracle_combined=pd.concat(oracle_summaries,ignore_index=True).rename(columns={'rmse':'oracle_rmse'})[['model','horizon','oracle_rmse']]
    clim_combined=pd.concat(clim_summaries,ignore_index=True).rename(columns={'rmse':'climatology_rmse'})[['model','horizon','climatology_rmse']]
    merged = comparison.merge(oracle_combined, on=['model','horizon'], how='left').merge(clim_combined, on=['model','horizon'], how='left')
    merged['oracle_improvement_pct']=((merged['rmse']-merged['oracle_rmse'])/merged['rmse']*100).round(2)
    merged['climatology_improvement_pct']=((merged['rmse']-merged['climatology_rmse'])/merged['rmse']*100).round(2)
    out=merged[['model','horizon','rmse','climatology_rmse','oracle_rmse','oracle_improvement_pct','climatology_improvement_pct']]
    rows=out.to_dict('records')
    for _,row in comparison[comparison['model']=='ARIMA'][['model','horizon','rmse']].iterrows():
        rows.append({'model':'ARIMA','horizon':int(row['horizon']),'rmse':row['rmse'],'climatology_rmse':row['rmse'],'oracle_rmse':row['rmse'],'oracle_improvement_pct':0.0,'climatology_improvement_pct':0.0})
    pd.DataFrame(rows).to_csv(config.OUTPUT_FILES['oracle'], index=False)
print('DONE', flush=True)
