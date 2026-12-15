import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config

# Prefer leakage-free rerun output (used in revised manuscript); fall back to default.
candidates = [
    config.OUTPUT_DIR / 'model_comparison_initial_window_rerun.csv',
    config.OUTPUT_FILES['comparison'],
]
src = next((p for p in candidates if p.exists()), candidates[-1])
df = pd.read_csv(src)
df = df[df['model'] != 'Naive_RandomWalk'].copy()

horizons = [1, 2, 3, 4]
order = ['ARIMA', 'SARIMA', 'Prophet', 'ARIMA+XGBoost', 'ARIMAX', 'RandomForest', 'XGBoost', 'Persistence']
labels = {'RandomForest': 'Random Forest', 'ARIMA+XGBoost': 'ARIMA+XGBoost'}
styles = {
    'ARIMA':         dict(color='#1f77b4', marker='o', ls='-'),
    'SARIMA':        dict(color='#ff7f0e', marker='s', ls='-'),
    'ARIMAX':        dict(color='#2ca02c', marker='^', ls='-'),
    'Prophet':       dict(color='#17becf', marker='D', ls='-'),
    'ARIMA+XGBoost': dict(color='#9467bd', marker='v', ls='-', lw=2.2),
    'RandomForest':  dict(color='#d62728', marker='x', ls='--'),
    'XGBoost':       dict(color='#8c564b', marker='+', ls='--'),
    'Persistence':   dict(color='#7f7f7f', marker='P', ls=':'),
}

fig, ax = plt.subplots(figsize=(8.5, 4.8))
for m in order:
    sub = df[df['model'] == m].sort_values('horizon')
    if sub.empty:
        continue
    s = styles[m]
    ax.plot(horizons, sub['rmse'].tolist(), label=labels.get(m, m),
            linewidth=s.get('lw', 1.6), markersize=6,
            color=s['color'], marker=s['marker'], linestyle=s['ls'])

ax.set_xlabel('Forecast horizon (years ahead)')
ax.set_ylabel('RMSE (t/ha)')
ax.set_xticks(horizons)
ax.set_xticklabels(['h = 1', 'h = 2', 'h = 3', 'h = 4'])
ax.set_ylim(0.6, 1.32)
ax.grid(True, alpha=0.25)
ax.legend(ncol=2, fontsize=8, frameon=True)
ax.set_title('RMSE by forecast horizon (corrected, leakage-free tuning)', fontsize=10)
fig.tight_layout()

out_png = config.OUTPUT_DIR / 'Figure2_RMSE_horizons_corrected.png'
out_pdf = config.OUTPUT_DIR / 'Figure2_RMSE_horizons_corrected.pdf'
fig.savefig(out_png, dpi=300, bbox_inches='tight')
fig.savefig(out_pdf, bbox_inches='tight')
print('source:', src)
print('saved', out_png)
print('saved', out_pdf)
