"""Generate publication-quality plots and summary tables for phase4_improved."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
PLOTS = HERE / 'plots'
PLOTS.mkdir(exist_ok=True)

COLORS = {
    'IVR': '#1f4e79',
    'Adaptive_IVR': '#2a9d8f',
    'QBC_KNN': '#e76f51',
    'DW_IVR_KNN': '#d62828',
    'DW_IVR_Both': '#7b2cbf',
    'iGS_GPR': '#f4a261',
    'Random': '#6c757d',
}
LABELS = {
    'IVR': 'IVR (baseline)',
    'Adaptive_IVR': 'Adaptive IVR',
    'QBC_KNN': 'QBC (GPR-KNN)',
    'DW_IVR_KNN': 'DW-IVR (KNN)',
    'DW_IVR_Both': 'DW-IVR (KNN+KRR)',
    'iGS_GPR': 'iGS-GPR',
    'Random': 'Random',
}
TARGETS = ('Outlet Temperature', 'Thermal Efficiency')


def main():
    hist = pd.read_csv(OUT / 'learning_metrics.csv')
    ep = pd.read_csv(OUT / 'endpoint_metrics_all.csv')
    locks = json.loads((OUT / 'final_lock.json').read_text())
    arms = list(COLORS.keys())

    plt.rcParams.update({'font.size': 9.5, 'axes.grid': True, 'grid.alpha': 0.25})

    # 1. Learning curves on development reserve (n=25..55) for KNN & KRR
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    panels = [
        ('Outlet Temperature', 'KNN', axes[0, 0]),
        ('Thermal Efficiency', 'KNN', axes[0, 1]),
        ('Outlet Temperature', 'Kernel Ridge', axes[1, 0]),
        ('Thermal Efficiency', 'Kernel Ridge', axes[1, 1]),
    ]
    dev = hist[hist.split == 'development']
    for target, model, ax in panels:
        sub = dev[(dev.target == target) & (dev.model == model)]
        for a in arms:
            d = sub[sub.strategy == a].sort_values('n_train')
            lw = 2.2 if a in ('IVR', 'DW_IVR_KNN', 'DW_IVR_Both', 'iGS_GPR') else 1.5
            ls = '--' if a == 'Random' else '-'
            ax.plot(d.n_train, d.r2, label=LABELS[a], color=COLORS[a], linewidth=lw, linestyle=ls, alpha=0.92)
        ax.axvline(50, color='#444444', linestyle=':', linewidth=1.0, alpha=0.7)
        ax.axvline(55, color='#111111', linestyle=':', linewidth=1.0, alpha=0.7)
        ax.set_title(f'{target} — {model} (Development Reserve, n=15)')
        ax.set_ylabel('R²')
        if ax in (axes[1, 0], axes[1, 1]):
            ax.set_xlabel('Training samples (25 initial + active learning)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOTS / 'learning_curves_dev_r2.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # 2. Mean normalized RMSE curves on development reserve
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharex=True)
    for ax, mod_list, title in [
        (axes[0], ['KNN'], 'Mean Normalized Dev RMSE — KNN (Primary)'),
        (axes[1], ['KNN', 'Kernel Ridge'], 'Mean Normalized Dev RMSE — KNN + KRR'),
    ]:
        sub = dev[dev.model.isin(mod_list)]
        for a in arms:
            d = sub[sub.strategy == a].groupby('n_train', as_index=False)['normalized_rmse'].mean().sort_values('n_train')
            lw = 2.2 if a in ('IVR', 'DW_IVR_KNN', 'DW_IVR_Both', 'iGS_GPR') else 1.5
            ls = '--' if a == 'Random' else '-'
            ax.plot(d.n_train, d.normalized_rmse, label=LABELS[a], color=COLORS[a], linewidth=lw, linestyle=ls)
        ax.axvline(50, color='#444444', linestyle=':', linewidth=1.0)
        ax.axvline(55, color='#111111', linestyle=':', linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel('Training samples')
        ax.set_ylabel('Mean normalized RMSE (lower is better)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(PLOTS / 'mean_normalized_dev_rmse.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # 3. Benchmark comparison: Baseline(25), IVR(50), Winner(50), Winner(55), IVR_75_Ref(75)
    win50 = locks['50']['winner_knn_dev_mean_nrmse']
    win55 = locks['55']['winner_knn_dev_mean_nrmse']
    configs = [
        ('Baseline', 25, 'Baseline (25)', '#8d99ae'),
        ('IVR', 50, 'Old IVR (50)', '#457b9d'),
        (win50, 50, f'Best Dev {win50} (50)', '#2a9d8f'),
        (win55, 55, f'Best Dev {win55} (55)', '#d62828'),
        ('IVR_75_Ref', 75, 'Old IVR (75)', '#1d3557'),
    ]
    metric_keys = [
        ('Outlet Temperature', 'KNN', 'Temp\nKNN'),
        ('Outlet Temperature', 'Kernel Ridge', 'Temp\nKRR'),
        ('Thermal Efficiency', 'KNN', 'Eff\nKNN'),
        ('Thermal Efficiency', 'Kernel Ridge', 'Eff\nKRR'),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True)
    x_pos = np.arange(len(metric_keys))
    width = 0.16
    for ax, split_name, title in [
        (axes[0], 'fixed_test', 'Historical Fixed Test (n=10)'),
        (axes[1], 'historical_lhs50_audit', 'Disjoint LHS-50 Audit (n=50)'),
    ]:
        for idx, (strat, n_tr, lbl, col) in enumerate(configs):
            vals = []
            for t, m, _ in metric_keys:
                q = ep[(ep.strategy == strat) & (ep.n_train == n_tr) & (ep.target == t) & (ep.model == m) & (ep.split == split_name)]
                vals.append(float(q.r2.iloc[0]) if len(q) else np.nan)
            ax.bar(x_pos + (idx - 2) * width, vals, width=width, label=lbl, color=col)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([k[2] for k in metric_keys])
        ax.set_ylim(0.35, 1.03)
        ax.set_title(title)
        ax.set_ylabel('R²')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(PLOTS / 'benchmark_comparison_r2.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # 4. Write compact wide comparison table for every arm at n=50 and n=55
    for split_name in ('development', 'fixed_test', 'historical_lhs50_audit', 'cv'):
        rows = []
        for strat, n_tr in [('Baseline', 25)] + [(a, 50) for a in arms] + [(a, 55) for a in arms] + [('IVR_75_Ref', 75)]:
            row = {'strategy': strat, 'n_train': n_tr}
            for t, m, short in [
                ('Outlet Temperature', 'GPR', 'temp_gpr'),
                ('Outlet Temperature', 'KNN', 'temp_knn'),
                ('Outlet Temperature', 'Kernel Ridge', 'temp_krr'),
                ('Thermal Efficiency', 'GPR', 'eff_gpr'),
                ('Thermal Efficiency', 'KNN', 'eff_knn'),
                ('Thermal Efficiency', 'Kernel Ridge', 'eff_krr'),
            ]:
                q = ep[(ep.strategy == strat) & (ep.n_train == n_tr) & (ep.target == t) & (ep.model == m) & (ep.split == split_name)]
                row[short] = round(float(q.r2.iloc[0]), 4) if len(q) else np.nan
            row['mean_weak_r2'] = round(np.mean([row['temp_knn'], row['temp_krr'], row['eff_knn'], row['eff_krr']]), 4)
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / f'r2_table_{split_name}.csv', index=False)

    print('Saved plots to phase4_improved/plots/ and tables to phase4_improved/results/')


if __name__ == '__main__':
    main()
