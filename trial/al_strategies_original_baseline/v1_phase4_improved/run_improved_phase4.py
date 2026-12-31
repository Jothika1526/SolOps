"""Equal-budget improved Phase 4 active learning (25 -> 50 / 55 samples).

Strictly preserves:
- Initial 25 training samples (data/initial_train.csv)
- Existing locked baseline models, features, scalers, and hyperparameters (GPR, KNN, KRR)
- Existing 10,000 LHS candidate pool (phase3_fixed_10000/results/candidates.csv)
- Existing 2,048 IVR reference design (phase3_fixed_10000/results/ivr_reference.csv)
- Approved FDM solver (fdm/FDM_Aluminium_X_Y_With_Runtime(1).py)
- Zero test-set leakage: selection and locking strictly use the 15-row development reserve.
- All outputs written solely to phase4_improved/; prior checkpoints are never modified.

Arms compared from the identical 25-row baseline up to 30 additions (n = 55):
1. IVR          : Baseline equal-weight GPR Integrated Variance Reduction (Cohn et al., 1996)
2. Adaptive_IVR : GPR IVR with training-only 5-fold CV-error adaptive target weighting
3. QBC_KNN      : Teacher-student disagreement |mu_GPR - y_KNN| / sd (Burbidge et al., 2007)
4. DW_IVR_KNN   : Normalized IVR x normalized |mu_GPR - y_KNN| / sd
5. DW_IVR_Both  : Normalized IVR x normalized mean(|mu_GPR - y_KNN|, |mu_GPR - y_KRR|) / sd
6. iGS_GPR      : Improved Greedy Sampling using input & GPR-predicted output distance (Wu et al., 2019)
7. Random       : Seeded random control (seed 20261223, matching original Phase 4)
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

from pathlib import Path
import sys
import time
import json
import hashlib
import importlib.util
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results'
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'phase3_fixed_10000'))

from reproduce_final_baseline import create
from baseline_models import transform
from scoring import ivr
from candidate_generation import FEATURES, LOW, HIGH

ARMS = (
    'IVR',
    'Adaptive_IVR',
    'QBC_KNN',
    'DW_IVR_KNN',
    'DW_IVR_Both',
    'iGS_GPR',
    'Random',
)
TARGETS = ('Outlet Temperature', 'Thermal Efficiency')
KEYS = ('temperature', 'efficiency')
MODELS = ('GPR', 'KNN', 'Kernel Ridge')

MAX_BUDGET = 30
CHECKPOINTS = (25, 30)
SEED = 20261223
PATIENCE = 5
REL_TOL = 0.01
MARGIN = 0.02

FDM_SETTINGS = {
    'transmissivity': 0.9,
    'solver': 'banded',
    'conductivity': 'linear',
    'efficiency_basis': 'transmitted',
    'volume_unit': 'fraction',
}
FDM_PATH = ROOT / 'fdm/FDM_Aluminium_X_Y_With_Runtime(1).py'
FDM_SHA = '20979e01ac267b777254fb17950485897991ce46253c910f9ccc54dd03cceb2e'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, float_precision='round_trip', **kw)


def calc_stats(y, pred) -> dict:
    return {
        'r2': float(r2_score(y, pred)),
        'rmse': float(np.sqrt(mean_squared_error(y, pred))),
        'mae': float(mean_absolute_error(y, pred)),
    }


def predict_bundle(bundle, x, return_std=False):
    est = bundle['estimator']
    z = x if bundle['expects_raw'] else transform(x, bundle['feature_mode'])
    return est.predict(z, return_std=True) if return_std else est.predict(z)


def fit_bundle(record, x, y):
    est, mode, raw = create(record)
    est.fit(x if raw else transform(x, mode), y)
    return {
        'estimator': est,
        'feature_mode': mode,
        'expects_raw': raw,
        'input_features': FEATURES,
        'target': record['target'],
    }


def scale_max(arr: np.ndarray) -> np.ndarray:
    """Scale non-negative vector to [0, 1] by its pool maximum without magic constants."""
    arr = np.asarray(arr, dtype=float)
    mx = float(np.max(arr))
    if not np.isfinite(mx) or mx <= 0.0:
        return np.zeros_like(arr)
    return arr / mx


def training_cv_weights(tr: pd.DataFrame, locked: dict, sd: dict) -> dict:
    """Adaptive target weights from training-only 5-fold CV normalized RMSE of KNN."""
    xx = tr[FEATURES].to_numpy()
    nrmse = {}
    for k, t in zip(KEYS, TARGETS):
        yy = tr[t].to_numpy()
        oof = np.empty(len(yy))
        rec = locked[(t, 'KNN')]
        for idx_tr, idx_va in KFold(5, shuffle=True, random_state=42).split(xx):
            oof[idx_va] = predict_bundle(fit_bundle(rec, xx[idx_tr], yy[idx_tr]), xx[idx_va])
        nrmse[k] = float(np.sqrt(mean_squared_error(yy, oof))) / sd[t]
    total = nrmse['temperature'] + nrmse['efficiency']
    if not np.isfinite(total) or total <= 0.0:
        return {'temperature': 0.5, 'efficiency': 0.5}
    return {k: nrmse[k] / total for k in KEYS}


def dump_json(obj, name: str):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float) + '\n')


def save_csv(rows, name: str):
    pd.DataFrame(rows).to_csv(OUT / name, index=False)


def main():
    t_start = time.perf_counter()
    for d in ('results', 'models', 'datasets', 'scores', 'plots'):
        (HERE / d).mkdir(parents=True, exist_ok=True)

    # 1. Integrity checks (read-only on existing artifacts)
    assert sha256(FDM_PATH) == FDM_SHA, 'FDM solver SHA mismatch'
    prior = json.loads((ROOT / 'phase4/prior_audit/hybrid_protocol.json').read_text())
    assert prior['fdm_sha256'] == FDM_SHA
    assert prior['dataset_sha256'] == sha256(ROOT / 'data/FDM_X_Y_Results(2).xlsx')
    assert prior['fdm_settings'] == FDM_SETTINGS
    valid_audit = read_csv(ROOT / 'phase4/prior_audit/fdm_validation_metrics.csv')
    assert valid_audit['pass'].all() and valid_audit['max_abs_error'].max() < 1e-8

    spec = importlib.util.spec_from_file_location('verified_fdm', FDM_PATH)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    assert solver.INPUT_COLUMNS == FEATURES

    train0 = read_csv(ROOT / 'data/initial_train.csv')
    reserve = read_csv(ROOT / 'data/candidate_pool.csv')
    fixed_x = read_csv(ROOT / 'data/fixed_test.csv', usecols=['S.NO', *FEATURES])
    assert len(train0) == 25 and len(reserve) == 15 and len(fixed_x) == 10

    dev = pd.read_excel(ROOT / 'data/FDM_X_Y_Results(2).xlsx').set_index('S.NO').loc[reserve['S.NO']].reset_index()
    assert set(train0['S.NO']).isdisjoint(dev['S.NO'])
    assert set(fixed_x['S.NO']).isdisjoint(dev['S.NO'])
    assert set(fixed_x['S.NO']).isdisjoint(train0['S.NO'])
    assert np.allclose(dev[FEATURES], reserve[FEATURES], atol=1e-12, rtol=0)

    cand_df = read_csv(ROOT / 'phase3_fixed_10000/results/candidates.csv')
    ref_x = read_csv(ROOT / 'phase3_fixed_10000/results/ivr_reference.csv')[FEATURES].to_numpy()
    pool_x = cand_df[FEATURES].to_numpy()
    pool_ids = cand_df['candidate_id'].to_numpy(int)
    pool_u = (pool_x - LOW) / (HIGH - LOW)
    assert len(pool_x) == 10000 and len(np.unique(pool_x, axis=0)) == 10000 and len(ref_x) == 2048
    assert ((pool_x >= LOW) & (pool_x <= HIGH)).all()

    original_x = np.vstack([train0[FEATURES], reserve[FEATURES], fixed_x[FEATURES]])
    key_set = lambda arr: set(map(tuple, np.round((arr - LOW) / (HIGH - LOW), 12)))
    assert not (key_set(original_x) & key_set(pool_x)), 'Pool overlaps original 50 rows'

    manifest = json.loads((ROOT / 'results/model_manifest.json').read_text())
    locked = {(r['target'], r['model']): r for r in manifest if r['model'] in MODELS}
    initial_bundles = {}
    for key, r in locked.items():
        fpath = ROOT / r['model_file']
        assert sha256(fpath) == r['sha256'], f'Model SHA mismatch: {fpath}'
        initial_bundles[key] = joblib.load(fpath)

    base_metrics = read_csv(ROOT / 'results/baseline_metrics.csv')
    for (t, m), b in initial_bundles.items():
        obs = calc_stats(train0[t], predict_bundle(b, train0[FEATURES].to_numpy()))
        expected = base_metrics[(base_metrics.target == t) & (base_metrics.model == m)].train_r2.iloc[0]
        np.testing.assert_allclose(obs['r2'], expected, rtol=1e-8)

    sd = {t: float(train0[t].std(ddof=0)) for t in TARGETS}
    sd_by_key = {k: sd[t] for k, t in zip(KEYS, TARGETS)}
    gpr_dev_ref = {t: calc_stats(dev[t], predict_bundle(initial_bundles[(t, 'GPR')], dev[FEATURES].to_numpy()))['r2'] for t in TARGETS}
    match_thresholds = {t: float(np.sqrt((1.0 - gpr_dev_ref[t] + MARGIN) * np.var(dev[t]))) for t in TARGETS}

    protocol = {
        'experiment': 'phase4_improved',
        'initial_train': 25,
        'development': 15,
        'fixed_test': 10,
        'pool_size': 10000,
        'pool_seed': 101,
        'reference_size': 2048,
        'reference_seed': 90817,
        'random_seed': SEED,
        'max_additions_per_strategy': MAX_BUDGET,
        'checkpoints': list(CHECKPOINTS),
        'final_training_sizes': [25 + c for c in CHECKPOINTS],
        'strategies': list(ARMS),
        'acquisition_teacher': 'GPR',
        'primary_learning_model': 'KNN',
        'secondary_learning_model': 'Kernel Ridge',
        'selection_rule': (
            'Minimize mean normalized KNN development RMSE across rounds 1..C (for checkpoint C in [25, 30]) '
            'and both targets; tie-break by endpoint normalized RMSE then fixed arm order. '
            'Zero fixed_test or historical_lhs50_audit labels used for selection or stopping.'
        ),
        'normalization_train0_std': sd,
        'reference_gpr_dev_r2': gpr_dev_ref,
        'match_margin': MARGIN,
        'match_rmse_thresholds': match_thresholds,
        'patience': PATIENCE,
        'relative_tolerance': REL_TOL,
        'fdm_sha256': FDM_SHA,
        'fdm_settings': FDM_SETTINGS,
        'source_workbook_sha256': sha256(ROOT / 'data/FDM_X_Y_Results(2).xlsx'),
        'baseline_manifest_sha256': sha256(ROOT / 'results/model_manifest.json'),
        'pool_sha256': sha256(ROOT / 'phase3_fixed_10000/results/candidates.csv'),
        'literature_basis': {
            'IVR': 'Cohn, Ghahramani & Jordan (1996), JAIR 4:129-145, arXiv:cs/9603104; Ellis et al. (2020), Stat. Med., doi:10.1002/sim.8679',
            'Adaptive_IVR': 'IVR with training-only 5-fold CV-error adaptive multi-output weights (zero dev/test leakage)',
            'QBC_KNN': 'Burbidge, Rowland & King (2007), IDEAL 2007, LNCS 4881:209-218, doi:10.1007/978-3-540-77226-2_22',
            'DW_IVR_KNN': 'Hybrid ALC/IVR weighted by GPR-KNN disagreement (Lee et al., 2023, doi:10.1115/1.4056567; Burbidge et al., 2007)',
            'DW_IVR_Both': 'Hybrid ALC/IVR weighted by average GPR-{KNN, KRR} disagreement',
            'iGS_GPR': 'Wu, Lin & Huang (2019), Information Sciences 474:90-105, doi:10.1016/j.ins.2018.09.060',
        },
        'disclosure': (
            'Existing baseline models (including capacity-limited KNN) are kept unchanged per project constraint. '
            'Evaluation reuses existing development (15), fixed_test (10), and historical_lhs50_audit (50) sets '
            'with zero extra test FDM calls.'
        ),
    }
    dump_json(protocol, 'protocol.json')

    # 2. Initialize arm states
    states = {a: train0.copy() for a in ARMS}
    bundles = {a: initial_bundles.copy() for a in ARMS}
    used = {a: set() for a in ARMS}
    saved_ep = {}  # (arm, checkpoint) -> (tr_df, mods_dict)

    hist = []
    labels = []
    stop_rows = []
    weights_log = []
    cache = {}
    random_order = np.random.default_rng(SEED).permutation(len(pool_x))

    def assess(arm, step, data, split, mods, n_train):
        xx = data[FEATURES].to_numpy()
        for (t, m), b in mods.items():
            pred = predict_bundle(b, xx)
            y = data[t].to_numpy()
            z = calc_stats(y, pred)
            hist.append({
                'strategy': arm,
                'iteration': step,
                'n_train': n_train,
                'target': t,
                'model': m,
                'split': split,
                **z,
                'normalized_rmse': z['rmse'] / sd[t],
            })

    def record_step(arm, step):
        tr = states[arm]
        mods = bundles[arm]
        assess(arm, step, tr, 'train', mods, len(tr))
        assess(arm, step, dev, 'development', mods, len(tr))
        if step >= PATIENCE:
            z_all = pd.DataFrame([
                r for r in hist
                if r['strategy'] == arm and r['split'] == 'development' and r['model'] == 'KNN'
            ])
            row = {'strategy': arm, 'iteration': step, 'n_train': len(tr)}
            for k, t in zip(KEYS, TARGETS):
                v = z_all[z_all.target == t]
                cur = float(v[v.iteration == step].rmse.iloc[0])
                before = float(v[v.iteration <= step - PATIENCE].rmse.min())
                now = float(v.rmse.min())
                rel_imp = (before - now) / max(before, 1e-15)
                row.update({
                    f'{k}_match': cur <= match_thresholds[t],
                    f'{k}_plateau': rel_imp < REL_TOL,
                    f'{k}_rmse': cur,
                    f'{k}_relative_improvement': rel_imp,
                })
            row['both_match'] = row['temperature_match'] and row['efficiency_match']
            row['both_plateau'] = row['temperature_plateau'] and row['efficiency_plateau']
            stop_rows.append(row)

    for arm in ARMS:
        record_step(arm, 0)

    # 3. Sequential active learning loop (rounds 1..30)
    for step in range(1, MAX_BUDGET + 1):
        for arm in ARMS:
            tr = states[arm]
            mods = bundles[arm]
            avail = np.array([i for i in range(len(pool_x)) if i not in used[arm]], dtype=int)
            xx = pool_x[avail]
            uu = pool_u[avail]
            ts = time.perf_counter()

            comp = {}
            mu = {}
            ss = {}
            w = {'temperature': 0.5, 'efficiency': 0.5}

            if arm == 'Random':
                idx = int(random_order[step - 1])
                j = 0
                best_score = np.nan
                for k, t in zip(KEYS, TARGETS):
                    mu[k], ss[k] = predict_bundle(mods[(t, 'GPR')], pool_x[idx:idx + 1], return_std=True)
            else:
                if arm == 'Adaptive_IVR':
                    w = training_cv_weights(tr, locked, sd)
                weights_log.append({
                    'strategy': arm,
                    'iteration': step,
                    'w_temperature': w['temperature'],
                    'w_efficiency': w['efficiency'],
                })

                # Precompute min input distance for iGS_GPR
                if arm == 'iGS_GPR':
                    tr_u = (tr[FEATURES].to_numpy() - LOW) / (HIGH - LOW)
                    dx_min = cdist(uu, tr_u, metric='euclidean').min(axis=1)

                for k, t in zip(KEYS, TARGETS):
                    b_gpr = mods[(t, 'GPR')]
                    est_gpr = b_gpr['estimator']
                    mu[k], ss[k] = predict_bundle(b_gpr, xx, return_std=True)

                    if arm in ('IVR', 'Adaptive_IVR'):
                        v, var_std = ivr(est_gpr, xx, ref_x)
                        scale = float(est_gpr.sy.scale_[0])
                        np.testing.assert_allclose(var_std, (ss[k] / scale) ** 2, rtol=1e-7, atol=1e-9)
                    elif arm == 'QBC_KNN':
                        y_knn = predict_bundle(mods[(t, 'KNN')], xx)
                        v = np.abs(mu[k] - y_knn) / sd_by_key[k]
                    elif arm == 'DW_IVR_KNN':
                        ivr_v, _ = ivr(est_gpr, xx, ref_x)
                        y_knn = predict_bundle(mods[(t, 'KNN')], xx)
                        dis = np.abs(mu[k] - y_knn) / sd_by_key[k]
                        v = scale_max(ivr_v) * scale_max(dis)
                    elif arm == 'DW_IVR_Both':
                        ivr_v, _ = ivr(est_gpr, xx, ref_x)
                        y_knn = predict_bundle(mods[(t, 'KNN')], xx)
                        y_krr = predict_bundle(mods[(t, 'Kernel Ridge')], xx)
                        dis_both = 0.5 * (np.abs(mu[k] - y_knn) + np.abs(mu[k] - y_krr)) / sd_by_key[k]
                        v = scale_max(ivr_v) * scale_max(dis_both)
                    elif arm == 'iGS_GPR':
                        tr_y = tr[t].to_numpy()
                        dy_min = np.min(np.abs(mu[k][:, None] - tr_y[None, :]), axis=1) / sd_by_key[k]
                        v = scale_max(dx_min) * scale_max(dy_min)
                    else:
                        raise ValueError(f'Unknown arm: {arm}')

                    assert np.isfinite(v).all() and (v >= 0).all(), f'Invalid scores in {arm}/{k}'
                    comp[k] = v

                joint = w['temperature'] * comp['temperature'] + w['efficiency'] * comp['efficiency']
                j = int(np.argmax(joint))
                idx = int(avail[j])
                best_score = float(joint[j])

                # Save score archive only at key checkpoints to keep repo compact
                if step in (1, 10, 20, 25, 30):
                    np.savez_compressed(
                        HERE / 'scores' / f'{arm}_{step:02d}.npz',
                        candidate_id=pool_ids[avail],
                        joint=joint,
                        temperature_score=comp['temperature'],
                        efficiency_score=comp['efficiency'],
                    )

            score_sec = time.perf_counter() - ts
            assert idx not in used[arm]
            used[arm].add(idx)

            inputs = dict(zip(FEATURES, pool_x[idx].tolist()))
            if idx not in cache:
                tf = time.perf_counter()
                truth = solver.run_fdm(inputs, **FDM_SETTINGS)
                fdm_sec = time.perf_counter() - tf
                cache[idx] = (truth, fdm_sec)
                source = 'new_exact_FDM'
            else:
                truth, _ = cache[idx]
                fdm_sec = 0.0
                source = 'same_run_exact_FDM_cache'

            y_new = {
                TARGETS[0]: float(truth['FDM Final Average Temperature']),
                TARGETS[1]: float(truth['FDM Thermal Efficiency']),
            }
            assert np.isfinite(list(y_new.values())).all() and 0.0 <= y_new[TARGETS[1]] <= 100.0001

            row = {
                'strategy': arm,
                'iteration': step,
                'n_train_after': 25 + step,
                'candidate_id': int(pool_ids[idx]),
                'score': best_score,
                'w_temperature': w['temperature'],
                'w_efficiency': w['efficiency'],
                **inputs,
                **y_new,
                'label_source': source,
                'fdm_seconds': fdm_sec,
                'scoring_seconds': score_sec,
                'fdm_energy_residual_J': float(truth['FDM Energy Balance Residual (J)']),
            }
            for k, t in zip(KEYS, TARGETS):
                row[f'{k}_pred_mean_before'] = float(mu[k][j])
                row[f'{k}_pred_std_before'] = float(ss[k][j])
                row[f'{k}_abs_prediction_error'] = abs(float(mu[k][j]) - y_new[t])

            tr = pd.concat([tr, pd.DataFrame([{'S.NO': f'{arm}-{step:02d}', **inputs, **y_new}])], ignore_index=True)
            assert len(tr) == 25 + step and not tr[FEATURES].duplicated().any()

            t_fit = time.perf_counter()
            mods = {key: fit_bundle(r, tr[FEATURES].to_numpy(), tr[key[0]].to_numpy()) for key, r in locked.items()}
            row['retraining_seconds'] = time.perf_counter() - t_fit

            states[arm] = tr
            bundles[arm] = mods
            labels.append(row)
            record_step(arm, step)

            if step in CHECKPOINTS:
                n_cp = 25 + step
                saved_ep[(arm, step)] = (tr.copy(), mods.copy())
                tr.to_csv(HERE / 'datasets' / f'{arm}_training_{n_cp}.csv', index=False)

        if step in (1, 5, 10, 15, 20, 25, 30):
            save_csv(labels, 'selected_fdm_samples.csv')
            save_csv(hist, 'learning_metrics_progress.csv')
            # Print compact progress line
            dev_df = pd.DataFrame([r for r in hist if r['iteration'] == step and r['split'] == 'development' and r['model'] == 'KNN'])
            summary = ' | '.join(
                f"{a}:{dev_df[dev_df.strategy == a].normalized_rmse.mean():.4f}"
                for a in ARMS
            )
            print(f'Round {step:02d}/30 (n={25+step}) KNN dev nRMSE -> {summary} | unique FDM={len(cache)}', flush=True)

    assert len(labels) == len(ARMS) * MAX_BUDGET
    save_csv(labels, 'selected_fdm_samples.csv')
    save_csv(stop_rows, 'stopping_diagnostics.csv')
    save_csv(weights_log, 'adaptive_weights.csv')

    # 4. Strict winner selection & locking on development reserve ONLY (before touching test/audit!)
    h_df = pd.DataFrame(hist)
    z_knn = h_df[(h_df.split == 'development') & (h_df.model == 'KNN')]
    z_both = h_df[(h_df.split == 'development') & (h_df.model.isin(['KNN', 'Kernel Ridge']))]

    locks = {}
    ranking_all = []
    for cp in CHECKPOINTS:
        rows_rank = []
        for a in ARMS:
            sub_k = z_knn[(z_knn.strategy == a) & (z_knn.iteration > 0) & (z_knn.iteration <= cp)]
            ep_k = z_knn[(z_knn.strategy == a) & (z_knn.iteration == cp)]
            sub_b = z_both[(z_both.strategy == a) & (z_both.iteration > 0) & (z_both.iteration <= cp)]
            ep_b = z_both[(z_both.strategy == a) & (z_both.iteration == cp)]
            rows_rank.append({
                'checkpoint_additions': cp,
                'n_train': 25 + cp,
                'strategy': a,
                'knn_mean_nrmse': float(sub_k.normalized_rmse.mean()),
                'knn_endpoint_nrmse': float(ep_k.normalized_rmse.mean()),
                'knn_endpoint_temp_r2': float(ep_k[ep_k.target == TARGETS[0]].r2.iloc[0]),
                'knn_endpoint_eff_r2': float(ep_k[ep_k.target == TARGETS[1]].r2.iloc[0]),
                'knn_krr_mean_nrmse': float(sub_b.normalized_rmse.mean()),
                'knn_krr_endpoint_nrmse': float(ep_b.normalized_rmse.mean()),
                'strategy_order': ARMS.index(a),
            })
        rk = pd.DataFrame(rows_rank).sort_values(
            ['knn_mean_nrmse', 'knn_endpoint_nrmse', 'strategy_order']
        ).reset_index(drop=True)
        rk.insert(0, 'rank', np.arange(1, len(ARMS) + 1))
        ranking_all.append(rk)
        rk.to_csv(OUT / f'strategy_ranking_dev_{25 + cp}.csv', index=False)
        locks[str(25 + cp)] = {
            'winner_knn_dev_mean_nrmse': str(rk.strategy.iloc[0]),
            'winner_knn_dev_endpoint_nrmse': str(rk.sort_values(['knn_endpoint_nrmse', 'strategy_order']).strategy.iloc[0]),
            'winner_knn_krr_dev_mean_nrmse': str(rk.sort_values(['knn_krr_mean_nrmse', 'strategy_order']).strategy.iloc[0]),
            'winner_knn_krr_dev_endpoint_nrmse': str(rk.sort_values(['knn_krr_endpoint_nrmse', 'strategy_order']).strategy.iloc[0]),
            'test_labels_used_for_selection': False,
        }

    dump_json(locks, 'final_lock.json')
    print('\n=== LOCKED BEFORE TEST EVALUATION (dev reserve only) ===', flush=True)
    for cp_n, info in locks.items():
        print(f'n={cp_n}: {info}', flush=True)

    # 5. Post-lock evaluation on fixed_test (n=10), historical_lhs50_audit (n=50), and 5-fold CV
    test_df = read_csv(ROOT / 'data/fixed_test.csv')
    audit_df = read_csv(ROOT / 'phase4/prior_audit/historical_lhs50_labeled.csv')
    assert len(audit_df) == 50
    assert not (key_set(audit_df[FEATURES].to_numpy()) & key_set(np.vstack([original_x, pool_x, ref_x])))

    endpoint_rows = []
    cv_rows = []

    def eval_endpoint(arm_name, step, n_train, tr_df, mods):
        for split_name, df in [
            ('train', tr_df),
            ('development', dev),
            ('fixed_test', test_df),
            ('historical_lhs50_audit', audit_df),
        ]:
            xx = df[FEATURES].to_numpy()
            for (t, m), b in mods.items():
                z = calc_stats(df[t].to_numpy(), predict_bundle(b, xx))
                endpoint_rows.append({
                    'strategy': arm_name,
                    'additions': step,
                    'n_train': n_train,
                    'target': t,
                    'model': m,
                    'split': split_name,
                    **z,
                    'normalized_rmse': z['rmse'] / sd[t],
                })
        # 5-fold CV on the arm's own training set
        xx_tr = tr_df[FEATURES].to_numpy()
        for key, b in mods.items():
            t, m = key
            yy = tr_df[t].to_numpy()
            oof = np.empty(len(yy))
            for i_tr, i_va in KFold(5, shuffle=True, random_state=42).split(xx_tr):
                oof[i_va] = predict_bundle(fit_bundle(locked[key], xx_tr[i_tr], yy[i_tr]), xx_tr[i_va])
            z = calc_stats(yy, oof)
            cv_rows.append({
                'strategy': arm_name,
                'additions': step,
                'n_train': n_train,
                'target': t,
                'model': m,
                'split': 'cv',
                **z,
                'normalized_rmse': z['rmse'] / sd[t],
            })

    eval_endpoint('Baseline', 0, 25, train0, initial_bundles)
    for cp in CHECKPOINTS:
        for arm in ARMS:
            tr_df, mods = saved_ep[(arm, cp)]
            eval_endpoint(arm, cp, 25 + cp, tr_df, mods)
            # Save endpoint model bundles
            for (t, m), b in mods.items():
                fname = f'{arm}_{25+cp}__{t.lower().replace(" ", "_")}__{m.lower().replace(" ", "_")}.joblib'
                joblib.dump(b, HERE / 'models' / fname)

    # Save winner datasets cleanly
    for cp in CHECKPOINTS:
        n_cp = 25 + cp
        win_arm = locks[str(n_cp)]['winner_knn_dev_mean_nrmse']
        saved_ep[(win_arm, cp)][0].to_csv(HERE / 'datasets' / f'selected_strategy_training_{n_cp}.csv', index=False)

    # Cross-check IVR reproduction at n=50 against original phase4/results/endpoint_comparison.csv
    orig_ep = read_csv(ROOT / 'phase4/results/endpoint_comparison.csv')
    ep_df = pd.DataFrame(endpoint_rows)
    for t in TARGETS:
        for m in MODELS:
            for sp in ('development', 'fixed_test', 'historical_lhs50_audit'):
                new_r2 = float(ep_df[(ep_df.strategy == 'IVR') & (ep_df.n_train == 50) & (ep_df.target == t) & (ep_df.model == m) & (ep_df.split == sp)].r2.iloc[0])
                old_r2 = float(orig_ep[(orig_ep.strategy == 'IVR') & (orig_ep.target == t) & (orig_ep.model == m) & (orig_ep.split == sp)].r2.iloc[0])
                assert abs(new_r2 - old_r2) < 1e-6, f'IVR mismatch {t}/{m}/{sp}: {new_r2} vs {old_r2}'
    print('\nVerified: IVR n=50 matches archived phase4/results/endpoint_comparison.csv within 1e-6!', flush=True)

    # Merge 75-sample IVR extension benchmark for honest reference
    ext_ep = read_csv(ROOT / 'phase4_extension/results/endpoint_metrics.csv')
    ext_ep['strategy'] = 'IVR_75_Ref'
    ext_ep['additions'] = 50
    ext_ep['n_train'] = 75
    ext_ep['normalized_rmse'] = [r.rmse / sd[r.target] for r in ext_ep.itertuples()]

    all_ep = pd.concat([ep_df, pd.DataFrame(cv_rows), ext_ep], ignore_index=True)
    all_ep.to_csv(OUT / 'endpoint_metrics_all.csv', index=False)
    save_csv(hist, 'learning_metrics.csv')
    pd.DataFrame(cv_rows).to_csv(OUT / 'cv_metrics.csv', index=False)

    # Summary JSON
    summary = {
        'complete': True,
        'arms': list(ARMS),
        'max_additions': MAX_BUDGET,
        'checkpoints': [25 + c for c in CHECKPOINTS],
        'total_acquisition_events': len(labels),
        'unique_new_fdm_calls': len(cache),
        'same_run_cache_reuses': len(labels) - len(cache),
        'new_test_fdm_calls': 0,
        'ivr_n50_matches_original': True,
        'locks': locks,
        'runtime_seconds': time.perf_counter() - t_start,
    }
    dump_json(summary, 'run_summary.json')

    print('\n=== CHECKPOINT RANKING n=50 (dev reserve only) ===')
    print(ranking_all[0].drop(columns=['strategy_order']).to_string(index=False))
    print('\n=== CHECKPOINT RANKING n=55 (dev reserve only) ===')
    print(ranking_all[1].drop(columns=['strategy_order']).to_string(index=False))
    print(f'\nDONE in {summary["runtime_seconds"]:.1f}s | unique FDM calls={len(cache)} | cache reuses={len(labels)-len(cache)}', flush=True)


if __name__ == '__main__':
    main()
