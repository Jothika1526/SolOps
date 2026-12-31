"""Full Active Learning comparison (14 strategies, n=25 -> 50 & 55) on FYP_LHS_Candidate_20000.csv.

Uses:
- Updated last-4 models from FYP_Updated_Last4_Models/ (CatBoost, SVR, KNN, Kernel Ridge)
- Frozen GPR teacher from models/
- New 20,000-row candidate pool: FYP_LHS_Candidate_20000.csv
- Exact 2,048 IVR reference design: phase3_fixed_10000/results/ivr_reference.csv
- Approved FDM solver: fdm/FDM_Aluminium_X_Y_With_Runtime(1).py (fresh in-run cache keyed by candidate_id)
- Selection & locking STRICTLY on development reserve (n=15) before loading FYP_Independent_Test_20.csv
- Test evaluation STRICTLY on FYP_Independent_Test_20.csv
- Isolated output folder: phase4_20k/ (zero existing files modified)
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

from pathlib import Path
import sys
import time
import json
import hashlib
import warnings
import importlib.util
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor

warnings.filterwarnings('ignore')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results'
MODS = HERE / 'models'
DATA_OUT = HERE / 'datasets'

sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'phase3_fixed_10000'))
sys.path.insert(2, str(ROOT / 'FYP_Updated_Last4_Models/code'))

from baseline_models import transform
from reproduce_final_baseline import create as create_orig
from model_wrappers import ScaledEstimator
from scoring import ivr
from acquisition import expected_improvement
from candidate_generation import FEATURES, LOW, HIGH

TARGETS = ('Outlet Temperature', 'Thermal Efficiency')
KEYS = ('temperature', 'efficiency')
ARMS = (
    'IVR',
    'MPV',
    'EI',
    'EIGF',
    'GSy',
    'iGS_GPR',
    'QBC_KNN',
    'DW_IVR_KNN',
    'DW_IVR_Both',
    'DW_IVR_Both_Sqrt',
    'DW_IVR_Both_Dens',
    'DW_IVR_Both_Div',
    'iGS_IVR',
    'Random',
)
MAX_BUDGET = 30
CHECKPOINTS = (25, 30)
SEED = 20261223
FDM_SETTINGS = {
    'transmissivity': 0.9, 'solver': 'banded', 'conductivity': 'linear',
    'efficiency_basis': 'transmitted', 'volume_unit': 'fraction',
}
FDM_PATH = ROOT / 'fdm/FDM_Aluminium_X_Y_With_Runtime(1).py'
FDM_SHA = '20979e01ac267b777254fb17950485897991ce46253c910f9ccc54dd03cceb2e'


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, float_precision='round_trip')


def scale_max(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    mx = float(np.max(a))
    return a / mx if np.isfinite(mx) and mx > 0.0 else np.zeros_like(a)


def calc_stats(y, p) -> dict:
    return {
        'r2': float(r2_score(y, p)),
        'rmse': float(np.sqrt(mean_squared_error(y, p))),
        'mae': float(mean_absolute_error(y, p)),
    }


def make_new_model(model_name: str, params: dict):
    sc = params.get('scaler', 'standard')
    p = {k: v for k, v in params.items() if k != 'scaler'}
    if model_name == 'CatBoost':
        return ScaledEstimator(
            CatBoostRegressor(
                loss_function='RMSE', random_seed=42, verbose=False,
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


def fit_bundle(specs: dict, key, x_raw, x_phy, y):
    t, m = key
    if m == 'GPR':
        est, mode, raw = create_orig(specs[key])
        est.fit(x_raw if raw else transform(x_raw, mode), y)
        return {'estimator': est, 'feature_mode': mode, 'expects_raw': raw, 'target': t}
    est = make_new_model(m, specs[key]).fit(x_phy, y)
    return {'estimator': est, 'feature_mode': 'physics', 'expects_raw': False, 'target': t}


def predict_bundle(b, x_raw, x_phy, return_std=False):
    z = x_raw if b['expects_raw'] else (x_phy if b['feature_mode'] == 'physics' else transform(x_raw, b['feature_mode']))
    return b['estimator'].predict(z, return_std=True) if return_std else b['estimator'].predict(z)


def main():
    t0 = time.perf_counter()
    for d in (OUT, MODS, DATA_OUT):
        d.mkdir(parents=True, exist_ok=True)

    assert sha256(FDM_PATH) == FDM_SHA, 'FDM solver SHA mismatch'
    spec = importlib.util.spec_from_file_location('verified_fdm', FDM_PATH)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)

    # Load datasets
    train0 = read_csv(ROOT / 'data/initial_train.csv')
    reserve = read_csv(ROOT / 'data/candidate_pool.csv')
    fixed10 = read_csv(ROOT / 'data/fixed_test.csv')
    dev = pd.read_excel(ROOT / 'data/FDM_X_Y_Results(2).xlsx').set_index('S.NO').loc[reserve['S.NO']].reset_index()
    cand_path = ROOT / 'FYP_LHS_Candidate_20000.csv'
    cand_df = read_csv(cand_path)
    ref_x = read_csv(ROOT / 'phase3_fixed_10000/results/ivr_reference.csv')[FEATURES].to_numpy()
    pool_x = cand_df[FEATURES].to_numpy()
    pool_ids = cand_df['candidate_id'].to_numpy(int)
    assert len(pool_x) == 20000 and len(np.unique(pool_x, axis=0)) == 20000
    assert np.isfinite(pool_x).all()
    assert ((pool_x >= LOW) & (pool_x <= HIGH)).all(), 'Out-of-bounds candidate in 20k pool'

    # Zero-overlap check against all datasets (read-only check on Test20 inputs ONLY, no labels read!)
    kset = lambda arr: set(map(tuple, np.round((arr - LOW) / (HIGH - LOW), 10)))
    pkeys = kset(pool_x)
    t20_inputs = read_csv(ROOT / 'FYP_Independent_Test_20.csv')[FEATURES].to_numpy()
    for nm, arr in [
        ('initial_train_25', train0[FEATURES].to_numpy()),
        ('dev_reserve_15', dev[FEATURES].to_numpy()),
        ('fixed_test_10', fixed10[FEATURES].to_numpy()),
        ('independent_test_20', t20_inputs),
        ('ivr_reference_2048', ref_x),
    ]:
        ov = len(pkeys & kset(arr))
        print(f'Overlap 20k pool vs {nm}: {ov}', flush=True)
        assert ov == 0, f'Overlap found with {nm}'

    pool_phy = transform(pool_x, 'physics')
    pool_u = (pool_x - LOW) / (HIGH - LOW)

    print('Computing unlabeled k=20 density on 20,000 LHS pool...', flush=True)
    nn = NearestNeighbors(n_neighbors=21, metric='euclidean', n_jobs=1).fit(pool_u)
    dists, _ = nn.kneighbors(pool_u)
    pool_density = scale_max(1.0 / np.maximum(dists[:, 1:].mean(axis=1), 1e-12))

    # Load frozen GPR + updated last-4 specs
    orig_man = {(r['target'], r['model']): r for r in json.loads((ROOT / 'results/model_manifest.json').read_text())}
    new_sel = pd.read_csv(ROOT / 'FYP_Updated_Last4_Models/results/locked_complexity_selection.csv')
    specs = {}
    initial_bundles = {}
    for t in TARGETS:
        specs[(t, 'GPR')] = orig_man[(t, 'GPR')]
        initial_bundles[(t, 'GPR')] = joblib.load(ROOT / orig_man[(t, 'GPR')]['model_file'])
    for _, r in new_sel.iterrows():
        t, m = r['target'], r['model']
        specs[(t, m)] = json.loads(r['params'])
        fname = f"{t.lower().replace(' ', '_')}__{m.lower().replace(' ', '_')}.joblib"
        initial_bundles[(t, m)] = joblib.load(ROOT / 'FYP_Updated_Last4_Models/models' / fname)

    dev_raw = dev[FEATURES].to_numpy()
    dev_phy = transform(dev_raw, 'physics')
    sd = {t: float(train0[t].std(ddof=0)) for t in TARGETS}
    sd_k = {k: sd[t] for k, t in zip(KEYS, TARGETS)}
    al_keys = [(t, m) for t in TARGETS for m in ('GPR', 'KNN', 'Kernel Ridge')]

    # Precompute Round-1 GPR predictions, IVR, KNN, KRR ONCE across all 20,000 candidates (huge speedup!)
    print('Precomputing Round-1 teacher/student predictions on 20,000 pool...', flush=True)
    r1_cache = {}
    for k, t in zip(KEYS, TARGETS):
        mu0, std0 = predict_bundle(initial_bundles[(t, 'GPR')], pool_x, pool_phy, return_std=True)
        ivr0, _ = ivr(initial_bundles[(t, 'GPR')]['estimator'], pool_x, ref_x, chunk=512)
        yk0 = predict_bundle(initial_bundles[(t, 'KNN')], pool_x, pool_phy)
        yr0 = predict_bundle(initial_bundles[(t, 'Kernel Ridge')], pool_x, pool_phy)
        r1_cache[k] = (mu0, std0, ivr0, yk0, yr0)

    states = {a: train0.copy() for a in ARMS}
    bundles = {a: {k: initial_bundles[k] for k in al_keys} for a in ARMS}
    used = {a: set() for a in ARMS}
    saved_ep = {}
    hist = []
    ledger = []
    fdm_cache = {}  # candidate_id -> (temp, eff) strictly fresh for 20k pool!
    new_fdm_calls = 0
    cache_hits = 0
    random_order = np.random.default_rng(SEED).permutation(len(pool_x))

    def assess_dev(arm, step, mods, n_train):
        for (t, m), b in mods.items():
            z = calc_stats(dev[t].to_numpy(), predict_bundle(b, dev_raw, dev_phy))
            hist.append({
                'strategy': arm, 'iteration': step, 'n_train': n_train,
                'target': t, 'model': m, 'split': 'development', **z,
                'normalized_rmse': z['rmse'] / sd[t],
            })

    for arm in ARMS:
        assess_dev(arm, 0, bundles[arm], 25)

    for step in range(1, MAX_BUDGET + 1):
        t_step = time.perf_counter()
        for arm in ARMS:
            t_arm = time.perf_counter()
            tr = states[arm]
            mods = bundles[arm]
            avail = np.array([i for i in range(len(pool_x)) if i not in used[arm]], dtype=int)
            xx = pool_x[avail]
            xp = pool_phy[avail]
            uu = pool_u[avail]
            dens_a = pool_density[avail]

            if arm == 'Random':
                idx = int(random_order[step - 1])
                score_val = np.nan
            else:
                tr_u = (tr[FEATURES].to_numpy() - LOW) / (HIGH - LOW)
                dx_min = None
                nearest_i = None
                if arm in ('iGS_GPR', 'DW_IVR_Both_Div', 'iGS_IVR'):
                    dx_min = scale_max(cdist(uu, tr_u, metric='euclidean').min(axis=1))
                elif arm == 'EIGF':
                    nearest_i = np.argmin(cdist(uu, tr_u, metric='euclidean'), axis=1)

                comp = {}
                for k, t in zip(KEYS, TARGETS):
                    bg = mods[(t, 'GPR')]
                    eg = bg['estimator']
                    tr_y = tr[t].to_numpy()

                    if step == 1:
                        mu, std, ivr_raw, yk, yr = r1_cache[k]
                    else:
                        mu, std = predict_bundle(bg, xx, xp, return_std=True)
                        ivr_raw = None
                        yk = None
                        yr = None

                    if arm == 'IVR':
                        v = ivr_raw if step == 1 else ivr(eg, xx, ref_x, chunk=512)[0]
                    elif arm == 'MPV':
                        v = (std / float(eg.sy.scale_[0])) ** 2
                    elif arm == 'EI':
                        v = expected_improvement(mu, std ** 2, float(tr_y.max())) / float(eg.sy.scale_[0])
                    elif arm == 'EIGF':
                        v = ((mu - tr_y[nearest_i]) / sd_k[k]) ** 2 + (std / sd_k[k]) ** 2
                    elif arm == 'GSy':
                        v = scale_max(np.min(np.abs(mu[:, None] - tr_y[None, :]), axis=1) / sd_k[k])
                    elif arm == 'iGS_GPR':
                        dy_n = scale_max(np.min(np.abs(mu[:, None] - tr_y[None, :]), axis=1) / sd_k[k])
                        v = dx_min * dy_n
                    elif arm == 'QBC_KNN':
                        yk_v = yk if step == 1 else predict_bundle(mods[(t, 'KNN')], xx, xp)
                        v = np.abs(mu - yk_v) / sd_k[k]
                    elif arm == 'DW_IVR_KNN':
                        ivr_n = scale_max(ivr_raw if step == 1 else ivr(eg, xx, ref_x, chunk=512)[0])
                        yk_v = yk if step == 1 else predict_bundle(mods[(t, 'KNN')], xx, xp)
                        v = ivr_n * scale_max(np.abs(mu - yk_v) / sd_k[k])
                    elif arm in ('DW_IVR_Both', 'DW_IVR_Both_Sqrt', 'DW_IVR_Both_Dens', 'DW_IVR_Both_Div'):
                        ivr_n = scale_max(ivr_raw if step == 1 else ivr(eg, xx, ref_x, chunk=512)[0])
                        yk_v = yk if step == 1 else predict_bundle(mods[(t, 'KNN')], xx, xp)
                        yr_v = yr if step == 1 else predict_bundle(mods[(t, 'Kernel Ridge')], xx, xp)
                        dis_n = scale_max(0.5 * (np.abs(mu - yk_v) + np.abs(mu - yr_v)) / sd_k[k])
                        if arm == 'DW_IVR_Both':
                            v = ivr_n * dis_n
                        elif arm == 'DW_IVR_Both_Sqrt':
                            v = ivr_n * np.sqrt(dis_n)
                        elif arm == 'DW_IVR_Both_Dens':
                            v = ivr_n * dis_n * dens_a
                        else:
                            v = ivr_n * dis_n * dx_min
                    elif arm == 'iGS_IVR':
                        ivr_n = scale_max(ivr_raw if step == 1 else ivr(eg, xx, ref_x, chunk=512)[0])
                        dy_n = scale_max(np.min(np.abs(mu[:, None] - tr_y[None, :]), axis=1) / sd_k[k])
                        v = ivr_n * dx_min * dy_n
                    else:
                        raise ValueError(arm)
                    comp[k] = v

                joint = 0.5 * (comp['temperature'] + comp['efficiency'])
                j = int(np.argmax(joint))
                idx = int(avail[j])
                score_val = float(joint[j])

            used[arm].add(idx)
            cid = int(pool_ids[idx])
            inputs = dict(zip(FEATURES, pool_x[idx].tolist()))
            if cid in fdm_cache:
                yt_t, yt_e = fdm_cache[cid]
                src = 'same_run_exact_FDM_cache'
                cache_hits += 1
            else:
                truth = solver.run_fdm(inputs, **FDM_SETTINGS)
                yt_t = float(truth['FDM Final Average Temperature'])
                yt_e = float(truth['FDM Thermal Efficiency'])
                fdm_cache[cid] = (yt_t, yt_e)
                src = 'new_exact_FDM'
                new_fdm_calls += 1

            tr = pd.concat([tr, pd.DataFrame([{'S.NO': f'{arm}-{step:02d}', **inputs, TARGETS[0]: yt_t, TARGETS[1]: yt_e}])], ignore_index=True)
            tr_raw = tr[FEATURES].to_numpy()
            tr_phy = transform(tr_raw, 'physics')
            mods = {key: fit_bundle(specs, key, tr_raw, tr_phy, tr[key[0]].to_numpy()) for key in al_keys}
            states[arm] = tr
            bundles[arm] = mods
            ledger.append({'strategy': arm, 'iteration': step, 'n_train': len(tr), 'candidate_id': cid, 'score': score_val, 'source': src, **inputs, TARGETS[0]: yt_t, TARGETS[1]: yt_e})
            assess_dev(arm, step, mods, len(tr))

            if time.perf_counter() - t_arm > 15.0:
                print(f'  [slow] R{step:02d} {arm}: {time.perf_counter()-t_arm:.1f}s ({src})', flush=True)

            if step in CHECKPOINTS:
                n_cp = 25 + step
                tr.to_csv(DATA_OUT / f'{arm}_training_{n_cp}.csv', index=False)
                full_mods = dict(mods)
                for key in [(t, m) for t in TARGETS for m in ('CatBoost', 'SVR')]:
                    full_mods[key] = fit_bundle(specs, key, tr_raw, tr_phy, tr[key[0]].to_numpy())
                saved_ep[(arm, step)] = (tr.copy(), full_mods)

        dev_k = pd.DataFrame([r for r in hist if r['iteration'] == step and r['model'] == 'KNN'])
        top3 = dev_k.groupby('strategy')['normalized_rmse'].mean().sort_values().head(3)
        tstr = ' | '.join(f'{a}:{v:.4f}' for a, v in top3.items())
        print(f'R{step:02d}/30 (n={25+step}) [{time.perf_counter()-t_step:.1f}s, tot {time.perf_counter()-t0:.0f}s] new={new_fdm_calls} hit={cache_hits} | {tstr}', flush=True)
        if step in (10, 20, 25, 30):
            pd.DataFrame(ledger).to_csv(OUT / 'acquisition_ledger.csv', index=False)
            pd.DataFrame(hist).to_csv(OUT / 'dev_learning_metrics.csv', index=False)

    # Lock winners STRICTLY on development reserve (n=15) BEFORE reading Test20 labels!
    h_df = pd.DataFrame(hist)
    z_knn = h_df[h_df.model == 'KNN']
    locks = {}
    for cp in CHECKPOINTS:
        n_cp = 25 + cp
        rows_r = []
        for a in ARMS:
            sk = z_knn[(z_knn.strategy == a) & (z_knn.iteration > 0) & (z_knn.iteration <= cp)]
            ek = z_knn[(z_knn.strategy == a) & (z_knn.iteration == cp)]
            rows_r.append({
                'strategy': a, 'n_train': n_cp,
                'knn_mean_nrmse': float(sk.normalized_rmse.mean()),
                'knn_endpoint_nrmse': float(ek.normalized_rmse.mean()),
                'knn_dev_temp_r2': float(ek[ek.target == TARGETS[0]].r2.iloc[0]),
                'knn_dev_eff_r2': float(ek[ek.target == TARGETS[1]].r2.iloc[0]),
            })
        rk = pd.DataFrame(rows_r).sort_values(['knn_mean_nrmse', 'knn_endpoint_nrmse']).reset_index(drop=True)
        rk.insert(0, 'rank', np.arange(1, len(ARMS) + 1))
        rk.to_csv(OUT / f'dev_ranking_{n_cp}.csv', index=False)
        locks[str(n_cp)] = {'winner_dev_knn_nrmse': str(rk.strategy.iloc[0]), 'test_labels_used': False}
        print(f'\n=== DEV RANKING n={n_cp} (ZERO TEST LEAKAGE) ===\n{rk.to_string(index=False)}')

    (OUT / 'final_lock.json').write_text(json.dumps({
        'pool_file': 'FYP_LHS_Candidate_20000.csv',
        'pool_sha256': sha256(cand_path),
        'pool_size': 20000,
        'new_fdm_calls': new_fdm_calls,
        'same_run_cache_hits': cache_hits,
        'locks': locks,
    }, indent=2) + '\n')

    # ONE-TIME evaluation ONLY on FYP_Independent_Test_20.csv!
    test20 = read_csv(ROOT / 'FYP_Independent_Test_20.csv')
    xt_raw = test20[FEATURES].to_numpy()
    xt_phy = transform(xt_raw, 'physics')

    wide_rows = []
    long_rows = []

    def score_test20(arm, n_tr, mods):
        row = {'strategy': arm, 'added': n_tr - 25, 'n_train': n_tr}
        for (t, m), b in mods.items():
            s = calc_stats(test20[t].to_numpy(), predict_bundle(b, xt_raw, xt_phy))
            long_rows.append({'strategy': arm, 'n_train': n_tr, 'target': t, 'model': m, **s})
            short = f"{'temp' if t == TARGETS[0] else 'eff'}_{ {'GPR':'gpr','KNN':'knn','Kernel Ridge':'krr','CatBoost':'cat','SVR':'svr'}[m] }"
            row[short] = round(s['r2'], 4)
        row['avg_knn'] = round(float(np.mean([row['temp_knn'], row['eff_knn']])), 4)
        row['avg_krr'] = round(float(np.mean([row['temp_krr'], row['eff_krr']])), 4)
        row['avg_knn_krr'] = round(float(np.mean([row['temp_knn'], row['temp_krr'], row['eff_knn'], row['eff_krr']])), 4)
        row['avg_last4'] = round(float(np.mean([row['temp_cat'], row['temp_svr'], row['temp_knn'], row['temp_krr'], row['eff_cat'], row['eff_svr'], row['eff_knn'], row['eff_krr']])), 4)
        wide_rows.append(row)

    score_test20('Baseline', 25, initial_bundles)
    for cp in CHECKPOINTS:
        n_cp = 25 + cp
        for arm in ARMS:
            score_test20(arm, n_cp, saved_ep[(arm, cp)][1])
            if arm == locks[str(n_cp)]['winner_dev_knn_nrmse']:
                for (t, m), b in saved_ep[(arm, cp)][1].items():
                    joblib.dump(b, MODS / f'{arm}_{n_cp}__{t.lower().replace(" ","_")}__{m.lower().replace(" ","_")}.joblib')

    df_w = pd.DataFrame(wide_rows)
    df_l = pd.DataFrame(long_rows)
    df_w.to_csv(OUT / 'test20_20k_wide.csv', index=False)
    df_l.to_csv(OUT / 'test20_20k_long.csv', index=False)

    cols = ['strategy', 'n_train', 'temp_gpr', 'temp_cat', 'temp_svr', 'temp_knn', 'temp_krr', 'eff_gpr', 'eff_cat', 'eff_svr', 'eff_knn', 'eff_krr', 'avg_knn_krr', 'avg_last4']
    print('\n=== 20K POOL: FYP_Independent_Test_20.csv (n=50, sorted by avg_knn_krr) ===')
    print(df_w[df_w.n_train.isin([25, 50])][cols].sort_values('avg_knn_krr', ascending=False).to_string(index=False))
    print('\n=== 20K POOL: FYP_Independent_Test_20.csv (n=55, sorted by avg_knn_krr) ===')
    print(df_w[df_w.n_train.isin([25, 55])][cols].sort_values('avg_knn_krr', ascending=False).to_string(index=False))
    print(f'\nDONE in {time.perf_counter()-t0:.1f}s | new_FDM_calls={new_fdm_calls} | cache_hits={cache_hits}')


if __name__ == '__main__':
    main()
