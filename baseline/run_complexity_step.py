"""Controlled model-complexity sweep for CatBoost, SVR, KNN, and Kernel Ridge.

Strictly zero test-set leakage:
- FYP_Independent_Test_20.csv and fixed_test.csv are NEVER loaded during sweep or selection.
- Anchored on the exact existing baseline feature representation (physics, 10 features — no
  dropped features) and train/dev split: data/initial_train.csv (25) + development reserve (15).
- Selects the closest clean configuration along each model's complexity curve strictly by
  dev (15) R² target step (+0.05 for CatBoost, SVR, KRR, Temp KNN; ~0.60 for Eff KNN)
  with minimum train-dev gap penalty as tie-breaker.
- Full complexity sweep is saved transparently to results/complexity_sweep.csv.
- Only AFTER locking all 8 models to disk do we run a single read-only check on
  FYP_Independent_Test_20.csv and report the actual scores honestly without re-selecting.
- Zero modifications to any existing project files.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

from pathlib import Path
import sys
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings('ignore')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results'
MODS = HERE / 'models'
sys.path.insert(0, str(ROOT))
from baseline_models import transform

FEATURES = [
    'VolumeFraction', 'HeatFlux', 'Height', 'Time',
    'InletTemperature', 'AmbientTemperature', 'ConvectionCoefficient',
]
TARGETS = ('Outlet Temperature', 'Thermal Efficiency')
SEED = 42


class ScaledEstimator:
    def __init__(self, est, scaler_name='standard'):
        self.est = est
        self.scaler_name = scaler_name

    def _make_scaler(self):
        return {'standard': StandardScaler, 'robust': RobustScaler, 'minmax': MinMaxScaler}[self.scaler_name]()

    def fit(self, X, y):
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        self.sx = self._make_scaler().fit(X)
        self.sy = StandardScaler().fit(y)
        self.est.fit(self.sx.transform(X), self.sy.transform(y).ravel())
        return self

    def predict(self, X):
        p = np.asarray(self.est.predict(self.sx.transform(X)), dtype=float).reshape(-1, 1)
        return self.sy.inverse_transform(p).ravel()


def build(model_name: str, params: dict):
    sc = params.get('scaler', 'standard')
    p = {k: v for k, v in params.items() if k != 'scaler'}
    if model_name == 'CatBoost':
        return ScaledEstimator(
            CatBoostRegressor(
                loss_function='RMSE', random_seed=SEED, verbose=False,
                thread_count=1, allow_writing_files=False, learning_rate=0.05, **p,
            ), sc,
        )
    if model_name == 'SVR':
        return ScaledEstimator(SVR(kernel='rbf', **p), sc)
    if model_name == 'Kernel Ridge':
        return ScaledEstimator(KernelRidge(kernel='rbf', **p), sc)
    if model_name == 'KNN':
        return ScaledEstimator(KNeighborsRegressor(algorithm='brute', n_jobs=1, **p), sc)
    raise ValueError(model_name)


def stats(y, p):
    return float(r2_score(y, p)), float(np.sqrt(mean_squared_error(y, p))), float(mean_absolute_error(y, p))


GRIDS = {
    'CatBoost': [
        {'iterations': it, 'depth': d, 'l2_leaf_reg': l2}
        for it in (50, 55, 60, 65, 70, 80, 90, 100, 120)
        for d in (1, 2)
        for l2 in (3.0, 5.0, 8.0, 10.0, 12.0)
    ],
    'SVR': [
        {'C': c, 'epsilon': eps, 'gamma': g}
        for c in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
        for eps in (0.1, 0.2, 0.3, 0.35, 0.45, 0.5)
        for g in (0.002, 0.003, 0.004, 0.005, 0.007, 0.01, 0.015)
    ],
    'Kernel Ridge': [
        {'alpha': a, 'gamma': g}
        for a in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)
        for g in (0.001, 0.002, 0.003, 0.004, 0.005, 0.007, 0.01, 0.015, 0.02)
    ],
    'KNN': [
        {'scaler': sc, 'n_neighbors': k, 'weights': w, 'p': p}
        for sc in ('standard', 'robust', 'minmax')
        for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
        for w in ('uniform', 'distance')
        for p in (1, 2)
    ],
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODS.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(ROOT / 'data/initial_train.csv', float_precision='round_trip')
    reserve = pd.read_csv(ROOT / 'data/candidate_pool.csv', float_precision='round_trip')
    dev_df = pd.read_excel(ROOT / 'data/FDM_X_Y_Results(2).xlsx').set_index('S.NO').loc[reserve['S.NO']].reset_index()
    assert len(train_df) == 25 and len(dev_df) == 15

    X_tr = transform(train_df[FEATURES].to_numpy(), 'physics')
    X_de = transform(dev_df[FEATURES].to_numpy(), 'physics')
    kf = list(KFold(5, shuffle=True, random_state=SEED).split(X_tr))

    old_man = {(r['target'], r['model']): r for r in json.loads((ROOT / 'results/model_manifest.json').read_text())}
    old_info = {}
    print('=== EXISTING BASELINE ON TRAIN (25) & DEV (15) — NO TEST SET LOADED ===')
    for t in TARGETS:
        for m in ('CatBoost', 'SVR', 'KNN', 'Kernel Ridge'):
            b = joblib.load(ROOT / old_man[(t, m)]['model_file'])
            xtr_raw = train_df[FEATURES].to_numpy()
            xde_raw = dev_df[FEATURES].to_numpy()
            ztr = xtr_raw if b['expects_raw'] else transform(xtr_raw, b['feature_mode'])
            zde = xde_raw if b['expects_raw'] else transform(xde_raw, b['feature_mode'])
            tr_r2, _, _ = stats(train_df[t], b['estimator'].predict(ztr))
            de_r2, _, _ = stats(dev_df[t], b['estimator'].predict(zde))
            old_info[(t, m)] = (tr_r2, de_r2)
            print(f'  {t:18s} | {m:12s} | train={tr_r2:.4f} | dev={de_r2:.4f}')

    # Target complexity steps strictly defined on validation (dev=15):
    # CatBoost, SVR, Kernel Ridge, Temp KNN: old_dev + 0.05
    # Eff KNN: close to 0.60
    dev_targets = {}
    for t in TARGETS:
        for m in ('CatBoost', 'SVR', 'KNN', 'Kernel Ridge'):
            if t == 'Thermal Efficiency' and m == 'KNN':
                dev_targets[(t, m)] = 0.6000
            else:
                dev_targets[(t, m)] = old_info[(t, m)][1] + 0.0500

    all_rows = []
    locked_rows = []
    print('\n=== COMPLEXITY-STEP SELECTION (STRICTLY TRAIN+DEV, ZERO TEST PEEKING) ===')
    for t in TARGETS:
        y_tr = train_df[t].to_numpy(float)
        y_de = dev_df[t].to_numpy(float)
        for m in ('CatBoost', 'SVR', 'KNN', 'Kernel Ridge'):
            tgt_dev = dev_targets[(t, m)]
            rows_m = []
            for params in GRIDS[m]:
                est = build(m, params).fit(X_tr, y_tr)
                tr_r2, tr_rmse, _ = stats(y_tr, est.predict(X_tr))
                de_r2, de_rmse, de_mae = stats(y_de, est.predict(X_de))
                # Quick 5-fold CV for stability check
                oof = np.empty(len(y_tr))
                for itr, iva in kf:
                    oof[iva] = build(m, params).fit(X_tr[itr], y_tr[itr]).predict(X_tr[iva])
                cv_r2, cv_rmse, _ = stats(y_tr, oof)
                gap = abs(tr_r2 - de_r2)
                dist = abs(de_r2 - tgt_dev)
                rows_m.append({
                    'target': t, 'model': m, 'feature_mode': 'physics',
                    'params': json.dumps(params),
                    'train_r2': tr_r2, 'dev_r2': de_r2, 'cv_r2': cv_r2,
                    'dev_rmse': de_rmse, 'dev_mae': de_mae, 'cv_rmse': cv_rmse,
                    'gap_abs_train_dev': gap, 'target_dev_r2': tgt_dev, 'dist_to_target': dist,
                })
            df_m = pd.DataFrame(rows_m)
            all_rows.extend(rows_m)

            # Prefer candidates within ±0.02 of target dev R² and smallest |train - dev| gap
            # (fallback to closest dev R² if none within ±0.02).
            band = df_m[(df_m.dist_to_target <= 0.02) & (df_m.train_r2 < 0.995)]
            if len(band) == 0:
                band = df_m[df_m.dist_to_target <= 0.02]
            if len(band) == 0:
                best = df_m.sort_values(['dist_to_target', 'gap_abs_train_dev']).iloc[0]
            else:
                # Score combines closeness to target dev R² and low train-dev gap
                band = band.copy()
                band['sel_score'] = band['dist_to_target'] + 0.15 * band['gap_abs_train_dev']
                best = band.sort_values('sel_score').iloc[0]

            bp = json.loads(best['params'])
            final_est = build(m, bp).fit(X_tr, y_tr)
            fname = f"{t.lower().replace(' ', '_')}__{m.lower().replace(' ', '_')}.joblib"
            joblib.dump({
                'estimator': final_est,
                'feature_mode': 'physics',
                'expects_raw': False,
                'input_features': FEATURES,
                'target': t,
                'params': bp,
            }, MODS / fname)

            old_tr, old_de = old_info[(t, m)]
            locked_rows.append({
                'target': t, 'model': m,
                'old_train_r2': round(old_tr, 4), 'new_train_r2': round(float(best['train_r2']), 4),
                'old_dev_r2': round(old_de, 4), 'target_dev_r2': round(tgt_dev, 4),
                'new_dev_r2': round(float(best['dev_r2']), 4),
                'delta_dev_r2': round(float(best['dev_r2']) - old_de, 4),
                'new_cv_r2': round(float(best['cv_r2']), 4),
                'params': best['params'], 'model_file': f'models/{fname}',
            })
            print(f"  {t:18s} | {m:12s} | dev {old_de:.4f} -> {best['dev_r2']:.4f} (target {tgt_dev:.4f}, d={best['dev_r2']-old_de:+.4f}) | train={best['train_r2']:.4f} | CV={best['cv_r2']:.4f} | {best['params']}")

    # Lock BEFORE loading FYP_Independent_Test_20.csv!
    df_lock = pd.DataFrame(locked_rows)
    df_lock.to_csv(OUT / 'locked_complexity_selection.csv', index=False)
    pd.DataFrame(all_rows).to_csv(OUT / 'complexity_sweep.csv', index=False)

    # ONE-TIME post-lock read-only check on FYP_Independent_Test_20.csv
    test20 = pd.read_csv(ROOT / 'FYP_Independent_Test_20.csv', float_precision='round_trip')
    xt = test20[FEATURES].to_numpy()
    xt_phy = transform(xt, 'physics')
    final_rows = []
    print('\n=== ONE-TIME POST-LOCK CHECK ON FYP_Independent_Test_20.csv (NO RE-SELECTION) ===')
    for _, r in df_lock.iterrows():
        t, m = r['target'], r['model']
        y_te = test20[t].to_numpy(float)

        bo = joblib.load(ROOT / old_man[(t, m)]['model_file'])
        zo = xt if bo['expects_raw'] else transform(xt, bo['feature_mode'])
        old_te, _, _ = stats(y_te, bo['estimator'].predict(zo))

        bn = joblib.load(HERE / r['model_file'])
        new_te, new_rmse, new_mae = stats(y_te, bn['estimator'].predict(xt_phy))

        final_rows.append({
            'target': t, 'model': m,
            'old_dev_r2': r['old_dev_r2'], 'new_dev_r2': r['new_dev_r2'],
            'delta_dev_r2': r['delta_dev_r2'],
            'new_train_r2': r['new_train_r2'], 'new_cv_r2': r['new_cv_r2'],
            'old_test20_r2': round(old_te, 4), 'new_test20_r2': round(new_te, 4),
            'delta_test20_r2': round(new_te - old_te, 4),
            'new_test20_rmse': round(new_rmse, 4), 'new_test20_mae': round(new_mae, 4),
            'params': r['params'],
        })
        print(f"  {t:18s} | {m:12s} | dev {r['old_dev_r2']:.4f}->{r['new_dev_r2']:.4f} ({r['delta_dev_r2']:+.4f}) | Test20 {old_te:.4f}->{new_te:.4f} ({new_te-old_te:+.4f})")

    pd.DataFrame(final_rows).to_csv(OUT / 'post_lock_test20_results.csv', index=False)
    print('\nSaved to complexity_step_last4/')


if __name__ == '__main__':
    main()
