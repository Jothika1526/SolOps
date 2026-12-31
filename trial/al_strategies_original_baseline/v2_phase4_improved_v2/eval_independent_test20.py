"""Evaluate ALL saved Phase 4 AL strategies on FYP_Independent_Test_20.csv.

Strictly read-only on all models/datasets/existing checkpoints.
Writes results solely to phase4_improved_v2/results/independent_test20_*.csv.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'phase3_fixed_10000'))

from reproduce_final_baseline import create
from baseline_models import transform
from candidate_generation import FEATURES, LOW, HIGH

TARGETS = ('Outlet Temperature', 'Thermal Efficiency')
MODELS = ('GPR', 'KNN', 'Kernel Ridge')


def read_csv(p):
    return pd.read_csv(p, float_precision='round_trip')


def predict(bundle, x):
    e = bundle['estimator']
    z = x if bundle['expects_raw'] else transform(x, bundle['feature_mode'])
    return e.predict(z)


def fit_bundle(rec, x, y):
    e, mode, raw = create(rec)
    e.fit(x if raw else transform(x, mode), y)
    return {'estimator': e, 'feature_mode': mode, 'expects_raw': raw, 'input_features': FEATURES, 'target': rec['target']}


def stats(y, p):
    return {
        'r2': float(r2_score(y, p)),
        'rmse': float(np.sqrt(mean_squared_error(y, p))),
        'mae': float(mean_absolute_error(y, p)),
    }


def main():
    test20 = read_csv(ROOT / 'FYP_Independent_Test_20.csv')
    xt = test20[FEATURES].to_numpy()
    print(f'Loaded FYP_Independent_Test_20.csv: {len(test20)} rows')
    assert np.isfinite(xt).all() and np.isfinite(test20[list(TARGETS)].to_numpy()).all()
    assert ((xt >= LOW) & (xt <= HIGH)).all(), 'Out-of-bounds inputs in test20'

    # Zero-overlap / zero-leakage checks
    kset = lambda arr: set(map(tuple, np.round((arr - LOW) / (HIGH - LOW), 10)))
    tkeys = kset(xt)
    for name, path in [
        ('initial_train', ROOT / 'data/initial_train.csv'),
        ('candidate_pool_dev', ROOT / 'data/candidate_pool.csv'),
        ('fixed_test_10', ROOT / 'data/fixed_test.csv'),
        ('candidates_10000', ROOT / 'phase3_fixed_10000/results/candidates.csv'),
        ('ivr_reference_2048', ROOT / 'phase3_fixed_10000/results/ivr_reference.csv'),
        ('lhs50_audit', ROOT / 'phase4/prior_audit/historical_lhs50_labeled.csv'),
    ]:
        ov = len(tkeys & kset(read_csv(path)[FEATURES].to_numpy()))
        print(f'  Overlap with {name}: {ov}')
        assert ov == 0, f'Overlap detected with {name}'

    manifest = json.loads((ROOT / 'results/model_manifest.json').read_text())
    locked = {(r['target'], r['model']): r for r in manifest if r['model'] in MODELS}

    entries = []

    def eval_mods(group, strategy, n_train, mods):
        row_wide = {'group': group, 'strategy': strategy, 'n_train': n_train}
        for (t, m), b in mods.items():
            p = predict(b, xt)
            s = stats(test20[t].to_numpy(), p)
            entries.append({'group': group, 'strategy': strategy, 'n_train': n_train, 'target': t, 'model': m, **s})
            short = f"{'temp' if t == TARGETS[0] else 'eff'}_{'gpr' if m == 'GPR' else ('knn' if m == 'KNN' else 'krr')}"
            row_wide[short] = round(s['r2'], 4)
        row_wide['mean_weak_r2'] = round(float(np.mean([row_wide['temp_knn'], row_wide['temp_krr'], row_wide['eff_knn'], row_wide['eff_krr']])), 4)
        row_wide['mean_knn_r2'] = round(float(np.mean([row_wide['temp_knn'], row_wide['eff_knn']])), 4)
        row_wide['mean_krr_r2'] = round(float(np.mean([row_wide['temp_krr'], row_wide['eff_krr']])), 4)
        return row_wide

    wide = []

    # 1. Baseline (25)
    mods_base = {key: joblib.load(ROOT / locked[key]['model_file']) for key in locked}
    wide.append(eval_mods('baseline', 'Baseline', 25, mods_base))

    # 2. Original Phase 4 (50): EI, MPV, IVR, Random
    for arm in ('EI', 'MPV', 'IVR', 'Random'):
        mods = {key: joblib.load(ROOT / 'phase4/models' / f'{arm}__{key[0].lower().replace(" ","_")}__{key[1].lower().replace(" ","_")}.joblib') for key in locked}
        wide.append(eval_mods('phase4_orig', arm, 50, mods))

    # 3. phase4_improved (50 & 55)
    v1_arms = ('IVR', 'Adaptive_IVR', 'QBC_KNN', 'DW_IVR_KNN', 'DW_IVR_Both', 'iGS_GPR', 'Random')
    for n_tr in (50, 55):
        for arm in v1_arms:
            if n_tr == 50 and arm in ('IVR', 'Random'):
                continue  # already evaluated above
            mods = {key: joblib.load(ROOT / 'phase4_improved/models' / f'{arm}_{n_tr}__{key[0].lower().replace(" ","_")}__{key[1].lower().replace(" ","_")}.joblib') for key in locked}
            wide.append(eval_mods('phase4_improved', arm, n_tr, mods))

    # 4. phase4_improved_v2 (50 & 55) — refit from saved exact training CSVs with locked configs
    v2_arms = ('DW_IVR_Both_Sqrt', 'DW_IVR_Both_Div', 'DW_IVR_Both_Dens', 'iGS_IVR')
    for n_tr in (50, 55):
        for arm in v2_arms:
            tr_df = read_csv(ROOT / 'phase4_improved_v2/datasets' / f'{arm}_training_{n_tr}.csv')
            assert len(tr_df) == n_tr
            mods = {key: fit_bundle(locked[key], tr_df[FEATURES].to_numpy(), tr_df[key[0]].to_numpy()) for key in locked}
            # Sanity check against saved winner bundle if present
            sample_saved = ROOT / 'phase4_improved_v2/models' / f'{arm}_{n_tr}__outlet_temperature__knn.joblib'
            if sample_saved.exists():
                np.testing.assert_allclose(predict(mods[(TARGETS[0], 'KNN')], xt), predict(joblib.load(sample_saved), xt), rtol=1e-12, atol=1e-12)
            wide.append(eval_mods('phase4_improved_v2', arm, n_tr, mods))

    # 5. Old IVR Extension (75)
    mods_75 = {key: joblib.load(ROOT / 'phase4_extension/models' / f'IVR75__{key[0].lower().replace(" ","_")}__{key[1].lower().replace(" ","_")}.joblib') for key in locked}
    wide.append(eval_mods('phase4_ext_ref', 'IVR_75_Ref', 75, mods_75))

    df_long = pd.DataFrame(entries)
    df_wide = pd.DataFrame(wide)
    df_long.to_csv(OUT / 'independent_test20_metrics_long.csv', index=False)
    df_wide.to_csv(OUT / 'independent_test20_r2_wide.csv', index=False)

    print('\n=== ALL STRATEGIES ON FYP_Independent_Test_20.csv (sorted by mean_weak_r2) ===')
    cols = ['strategy', 'n_train', 'temp_gpr', 'temp_knn', 'temp_krr', 'eff_gpr', 'eff_knn', 'eff_krr', 'mean_weak_r2']
    print(df_wide[cols].sort_values('mean_weak_r2', ascending=False).to_string(index=False))


if __name__ == '__main__':
    main()
