"""Phase 4 Improved v2: 4 leak-free hybrid acquisitions (25 -> 50 / 55 samples).

Tests whether exponent balancing, input diversity, information density (Settles & Craven 2008),
or combining IVR with iGS improves KNN and KRR beyond DW_IVR_Both and baseline IVR.

Strict rules preserved:
- Identical initial 25 rows, locked models/hyperparameters/features, 10,000 LHS pool, approved FDM.
- Winner selection & locking strictly on the 15-row development reserve (zero test leakage).
- Written exclusively to phase4_improved_v2/; no existing files modified.

Arms:
1. IVR              : Baseline GPR Integrated Variance Reduction (reference)
2. DW_IVR_Both      : Previous winner: norm(IVR) * norm(mean GPR-{KNN,KRR} disagreement)
3. DW_IVR_Both_Sqrt : norm(IVR) * sqrt(norm(mean GPR-{KNN,KRR} disagreement))
4. DW_IVR_Both_Div  : norm(IVR) * norm(dis_both) * norm(min dist to labeled inputs)
5. DW_IVR_Both_Dens : norm(IVR) * norm(dis_both) * norm(unlabeled pool KNN density, k=20)
6. iGS_IVR          : norm(IVR) * norm(min dist to labeled inputs) * norm(min dist to labeled outputs)
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

from pathlib import Path
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results'
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'phase3_fixed_10000'))
sys.path.insert(2, str(ROOT / 'phase4_improved'))

from run_improved_phase4 import (
    sha256, read_csv, calc_stats, predict_bundle, fit_bundle, scale_max,
    TARGETS, KEYS, MODELS, FDM_PATH, FDM_SHA, FDM_SETTINGS, PATIENCE, REL_TOL, MARGIN,
)
from scoring import ivr
from candidate_generation import FEATURES, LOW, HIGH
import importlib.util

ARMS = (
    'DW_IVR_Both_Sqrt',
    'DW_IVR_Both_Div',
    'DW_IVR_Both_Dens',
    'iGS_IVR',
)
MAX_BUDGET = 30
CHECKPOINTS = (25, 30)


def dump_json(obj, name: str):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float) + '\n')


def main():
    t_start = time.perf_counter()
    for d in ('results', 'models', 'datasets'):
        (HERE / d).mkdir(parents=True, exist_ok=True)

    assert sha256(FDM_PATH) == FDM_SHA
    spec = importlib.util.spec_from_file_location('verified_fdm', FDM_PATH)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)

    train0 = read_csv(ROOT / 'data/initial_train.csv')
    reserve = read_csv(ROOT / 'data/candidate_pool.csv')
    dev = pd.read_excel(ROOT / 'data/FDM_X_Y_Results(2).xlsx').set_index('S.NO').loc[reserve['S.NO']].reset_index()
    cand_df = read_csv(ROOT / 'phase3_fixed_10000/results/candidates.csv')
    ref_x = read_csv(ROOT / 'phase3_fixed_10000/results/ivr_reference.csv')[FEATURES].to_numpy()
    pool_x = cand_df[FEATURES].to_numpy()
    pool_ids = cand_df['candidate_id'].to_numpy(int)
    pool_u = (pool_x - LOW) / (HIGH - LOW)

    # Unlabeled information density on the 10,000 LHS pool (k=20 nearest neighbors, zero label leakage)
    nn = NearestNeighbors(n_neighbors=21, metric='euclidean').fit(pool_u)
    dists, _ = nn.kneighbors(pool_u)
    mean_d = dists[:, 1:].mean(axis=1)
    pool_density = scale_max(1.0 / np.maximum(mean_d, 1e-12))

    manifest = json.loads((ROOT / 'results/model_manifest.json').read_text())
    locked = {(r['target'], r['model']): r for r in manifest if r['model'] in MODELS}
    initial_bundles = {}
    for key, r in locked.items():
        fpath = ROOT / r['model_file']
        assert sha256(fpath) == r['sha256']
        initial_bundles[key] = joblib.load(fpath)

    sd = {t: float(train0[t].std(ddof=0)) for t in TARGETS}
    sd_by_key = {k: sd[t] for k, t in zip(KEYS, TARGETS)}

    states = {a: train0.copy() for a in ARMS}
    bundles = {a: initial_bundles.copy() for a in ARMS}
    used = {a: set() for a in ARMS}
    saved_ep = {}
    hist = []
    labels = []
    cache = {}

    def assess(arm, step, data, split, mods, n_train):
        xx = data[FEATURES].to_numpy()
        for (t, m), b in mods.items():
            z = calc_stats(data[t].to_numpy(), predict_bundle(b, xx))
            hist.append({
                'strategy': arm, 'iteration': step, 'n_train': n_train,
                'target': t, 'model': m, 'split': split, **z,
                'normalized_rmse': z['rmse'] / sd[t],
            })

    for arm in ARMS:
        assess(arm, 0, states[arm], 'train', bundles[arm], 25)
        assess(arm, 0, dev, 'development', bundles[arm], 25)

    for step in range(1, MAX_BUDGET + 1):
        for arm in ARMS:
            tr = states[arm]
            mods = bundles[arm]
            avail = np.array([i for i in range(len(pool_x)) if i not in used[arm]], dtype=int)
            xx = pool_x[avail]
            uu = pool_u[avail]
            dens_a = pool_density[avail]

            dx_min = None
            if arm in ('DW_IVR_Both_Div', 'iGS_IVR'):
                tr_u = (tr[FEATURES].to_numpy() - LOW) / (HIGH - LOW)
                dx_min = scale_max(cdist(uu, tr_u, metric='euclidean').min(axis=1))

            comp = {}
            for k, t in zip(KEYS, TARGETS):
                b_gpr = mods[(t, 'GPR')]
                est_gpr = b_gpr['estimator']
                mu_gpr, _ = predict_bundle(b_gpr, xx, return_std=True)
                ivr_v, _ = ivr(est_gpr, xx, ref_x)
                ivr_n = scale_max(ivr_v)

                if arm == 'IVR':
                    v = ivr_v
                elif arm in ('DW_IVR_Both', 'DW_IVR_Both_Sqrt', 'DW_IVR_Both_Div', 'DW_IVR_Both_Dens'):
                    y_knn = predict_bundle(mods[(t, 'KNN')], xx)
                    y_krr = predict_bundle(mods[(t, 'Kernel Ridge')], xx)
                    dis_n = scale_max(0.5 * (np.abs(mu_gpr - y_knn) + np.abs(mu_gpr - y_krr)) / sd_by_key[k])
                    if arm == 'DW_IVR_Both':
                        v = ivr_n * dis_n
                    elif arm == 'DW_IVR_Both_Sqrt':
                        v = ivr_n * np.sqrt(dis_n)
                    elif arm == 'DW_IVR_Both_Div':
                        v = ivr_n * dis_n * dx_min
                    else:
                        v = ivr_n * dis_n * dens_a
                elif arm == 'iGS_IVR':
                    tr_y = tr[t].to_numpy()
                    dy_n = scale_max(np.min(np.abs(mu_gpr[:, None] - tr_y[None, :]), axis=1) / sd_by_key[k])
                    v = ivr_n * dx_min * dy_n
                else:
                    raise ValueError(arm)
                comp[k] = v

            joint = 0.5 * (comp['temperature'] + comp['efficiency'])
            j = int(np.argmax(joint))
            idx = int(avail[j])
            used[arm].add(idx)

            inputs = dict(zip(FEATURES, pool_x[idx].tolist()))
            if idx not in cache:
                tf = time.perf_counter()
                truth = solver.run_fdm(inputs, **FDM_SETTINGS)
                fdm_sec = time.perf_counter() - tf
                cache[idx] = (truth, fdm_sec)
                src = 'new_exact_FDM'
            else:
                truth, _ = cache[idx]
                fdm_sec = 0.0
                src = 'same_run_exact_FDM_cache'

            y_new = {
                TARGETS[0]: float(truth['FDM Final Average Temperature']),
                TARGETS[1]: float(truth['FDM Thermal Efficiency']),
            }
            labels.append({
                'strategy': arm, 'iteration': step, 'n_train_after': 25 + step,
                'candidate_id': int(pool_ids[idx]), 'score': float(joint[j]),
                **inputs, **y_new, 'label_source': src, 'fdm_seconds': fdm_sec,
            })
            tr = pd.concat([tr, pd.DataFrame([{'S.NO': f'{arm}-{step:02d}', **inputs, **y_new}])], ignore_index=True)
            mods = {key: fit_bundle(r, tr[FEATURES].to_numpy(), tr[key[0]].to_numpy()) for key, r in locked.items()}
            states[arm] = tr
            bundles[arm] = mods
            assess(arm, step, tr, 'train', mods, len(tr))
            assess(arm, step, dev, 'development', mods, len(tr))

            if step in CHECKPOINTS:
                n_cp = 25 + step
                saved_ep[(arm, step)] = (tr.copy(), mods.copy())
                tr.to_csv(HERE / 'datasets' / f'{arm}_training_{n_cp}.csv', index=False)

        if step % 3 == 0 or step in (1, 25, 30):
            dev_df = pd.DataFrame([r for r in hist if r['iteration'] == step and r['split'] == 'development' and r['model'] == 'KNN'])
            s = ' | '.join(f"{a}:{dev_df[dev_df.strategy == a].normalized_rmse.mean():.4f}" for a in ARMS)
            print(f'Round {step:02d}/30 (n={25+step}) -> {s} | unique FDM={len(cache)} | {time.perf_counter()-t_start:.0f}s', flush=True)

    pd.DataFrame(labels).to_csv(OUT / 'selected_fdm_samples.csv', index=False)
    pd.DataFrame(hist).to_csv(OUT / 'learning_metrics.csv', index=False)

    # Lock winners strictly on development reserve BEFORE test/audit evaluation
    h_df = pd.DataFrame(hist)
    z_knn = h_df[(h_df.split == 'development') & (h_df.model == 'KNN')]
    z_both = h_df[(h_df.split == 'development') & (h_df.model.isin(['KNN', 'Kernel Ridge']))]
    locks = {}
    for cp in CHECKPOINTS:
        rows = []
        for a in ARMS:
            sk = z_knn[(z_knn.strategy == a) & (z_knn.iteration > 0) & (z_knn.iteration <= cp)]
            ek = z_knn[(z_knn.strategy == a) & (z_knn.iteration == cp)]
            sb = z_both[(z_both.strategy == a) & (z_both.iteration > 0) & (z_both.iteration <= cp)]
            rows.append({
                'strategy': a, 'n_train': 25 + cp,
                'knn_mean_nrmse': float(sk.normalized_rmse.mean()),
                'knn_endpoint_nrmse': float(ek.normalized_rmse.mean()),
                'knn_temp_r2': float(ek[ek.target == TARGETS[0]].r2.iloc[0]),
                'knn_eff_r2': float(ek[ek.target == TARGETS[1]].r2.iloc[0]),
                'knn_krr_mean_nrmse': float(sb.normalized_rmse.mean()),
            })
        rk = pd.DataFrame(rows).sort_values(['knn_mean_nrmse', 'knn_endpoint_nrmse']).reset_index(drop=True)
        rk.insert(0, 'rank', np.arange(1, len(ARMS) + 1))
        rk.to_csv(OUT / f'strategy_ranking_dev_{25+cp}.csv', index=False)
        locks[str(25 + cp)] = {'winner': str(rk.strategy.iloc[0]), 'test_labels_used_for_selection': False}
        print(f'\n=== DEV RANKING n={25+cp} ===\n{rk.to_string(index=False)}')

    dump_json(locks, 'final_lock.json')

    # Post-lock evaluation across all splits
    test_df = read_csv(ROOT / 'data/fixed_test.csv')
    audit_df = read_csv(ROOT / 'phase4/prior_audit/historical_lhs50_labeled.csv')
    ep_rows = []
    for cp in CHECKPOINTS:
        for arm in ARMS:
            tr_df, mods = saved_ep[(arm, cp)]
            for sp_name, df in [('development', dev), ('fixed_test', test_df), ('historical_lhs50_audit', audit_df)]:
                xx = df[FEATURES].to_numpy()
                for (t, m), b in mods.items():
                    z = calc_stats(df[t].to_numpy(), predict_bundle(b, xx))
                    ep_rows.append({'strategy': arm, 'n_train': 25 + cp, 'target': t, 'model': m, 'split': sp_name, **z})
            # 5-fold CV
            xx_tr = tr_df[FEATURES].to_numpy()
            for key in locked:
                t, m = key
                yy = tr_df[t].to_numpy()
                oof = np.empty(len(yy))
                for itr, iva in KFold(5, shuffle=True, random_state=42).split(xx_tr):
                    oof[iva] = predict_bundle(fit_bundle(locked[key], xx_tr[itr], yy[itr]), xx_tr[iva])
                ep_rows.append({'strategy': arm, 'n_train': 25 + cp, 'target': t, 'model': m, 'split': 'cv', **calc_stats(yy, oof)})
            if arm == locks[str(25 + cp)]['winner']:
                for (t, m), b in mods.items():
                    joblib.dump(b, HERE / 'models' / f'{arm}_{25+cp}__{t.lower().replace(" ","_")}__{m.lower().replace(" ","_")}.joblib')

    ep_df = pd.DataFrame(ep_rows)
    ep_df.to_csv(OUT / 'endpoint_metrics_all.csv', index=False)

    # Compact wide tables
    for sp_name in ('development', 'fixed_test', 'historical_lhs50_audit', 'cv'):
        rows = []
        for cp in CHECKPOINTS:
            n_tr = 25 + cp
            for arm in ARMS:
                row = {'strategy': arm, 'n_train': n_tr}
                for t, m, short in [
                    ('Outlet Temperature', 'GPR', 'temp_gpr'),
                    ('Outlet Temperature', 'KNN', 'temp_knn'),
                    ('Outlet Temperature', 'Kernel Ridge', 'temp_krr'),
                    ('Thermal Efficiency', 'GPR', 'eff_gpr'),
                    ('Thermal Efficiency', 'KNN', 'eff_knn'),
                    ('Thermal Efficiency', 'Kernel Ridge', 'eff_krr'),
                ]:
                    q = ep_df[(ep_df.strategy == arm) & (ep_df.n_train == n_tr) & (ep_df.target == t) & (ep_df.model == m) & (ep_df.split == sp_name)]
                    row[short] = round(float(q.r2.iloc[0]), 4)
                row['mean_weak_r2'] = round(np.mean([row['temp_knn'], row['temp_krr'], row['eff_knn'], row['eff_krr']]), 4)
                rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / f'r2_table_{sp_name}.csv', index=False)

    print(f'\nDONE in {time.perf_counter()-t_start:.1f}s | unique FDM calls={len(cache)} | cache reuses={len(labels)-len(cache)}')


if __name__ == '__main__':
    main()
