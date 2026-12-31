"""Run DW_IVR_Both_Dens Active Learning (30k LHS pool, n=25 -> 50 -> 55) on NEW_SUBMIT/baseline_models/.

- Loads ALL 8 models' exact locked specs directly from NEW_SUBMIT/baseline_models/results/baseline_metrics.csv.
- Ground-truth simulator: fdm/FDM_Aluminium_X_Y_With_Runtime(1).py (30 exact FDM calls).
- Fast exact BLAS-accelerated IVR verified against sklearn's GPR return_std on Round 1.
- Evaluates ALL 8 models x 2 targets at n=25 (before AL), n=50 (+25), and n=55 (+30)
  strictly on untouched FYP_Independent_Test_20.csv.
- Self-contained inside NEW_SUBMIT/active_learning/.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from pathlib import Path
import sys
import time
import json
import hashlib
import shutil
import warnings
import importlib.util
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_PKG = ROOT / "baseline"
OUT = HERE / "results"
DATA_OUT = HERE / "datasets"
MOD50 = HERE / "models/n50"
MOD55 = HERE / "models/n55"

# Clean previous outputs so folder contains only this final run
for old in (OUT, DATA_OUT, HERE / "models"):
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)
for d in (OUT, DATA_OUT, MOD50, MOD55):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(BASE_PKG))
sys.path.insert(2, str(HERE))

import model_wrappers  # noqa: F401
from model_wrappers import ScaledEstimator
from baseline_models import transform
from reproduce_final_baseline import create as create_orig
from candidate_generation import FEATURES, LOW, HIGH

TARGETS = ("Outlet Temperature", "Thermal Efficiency")
KEYS = ("temperature", "efficiency")
ORDER = ("GPR", "FFNN", "XGBoost", "Random Forest", "CatBoost", "SVR", "KNN", "Kernel Ridge")
MAX_BUDGET = 30
CHECKPOINTS = (25, 30)
CHUNK = 2048
SEED = 42
FDM_SETTINGS = {
    "transmissivity": 0.9,
    "solver": "banded",
    "conductivity": "linear",
    "efficiency_basis": "transmitted",
    "volume_unit": "fraction",
}
FDM_PATH = ROOT / "fdm/FDM_Aluminium_X_Y_With_Runtime(1).py"
FDM_SHA = "20979e01ac267b777254fb17950485897991ce46253c910f9ccc54dd03cceb2e"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scale_max(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    mx = float(np.max(a))
    return a / mx if np.isfinite(mx) and mx > 0.0 else np.zeros_like(a)


def calc(y, p) -> dict:
    return {
        "r2": float(r2_score(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
    }


def ivr_fast_rbf(ttr_est, x_in: np.ndarray, ref_in: np.ndarray, chunk: int = 2048):
    """Exact BLAS-accelerated IVR for ConstantKernel * isotropic RBF GPR."""
    sx = ttr_est.regressor_.named_steps["scale"]
    g = ttr_est.regressor_.named_steps["model"]
    c = float(g.kernel_.k1.constant_value)
    ls = float(g.kernel_.k2.length_scale)
    inv_2l2 = 0.5 / (ls * ls)
    alpha = float(g.alpha) if np.ndim(g.alpha) == 0 else float(np.mean(g.alpha))

    zr = sx.transform(ref_in)
    zx = sx.transform(x_in)
    xtr = g.X_train_
    zr2 = np.sum(zr * zr, axis=1)
    zx2 = np.sum(zx * zx, axis=1)
    tr2 = np.sum(xtr * xtr, axis=1)

    K_tr_r = c * np.exp(-inv_2l2 * np.maximum(tr2[:, None] + zr2[None, :] - 2.0 * (xtr @ zr.T), 0.0))
    K_tr_x = c * np.exp(-inv_2l2 * np.maximum(tr2[:, None] + zx2[None, :] - 2.0 * (xtr @ zx.T), 0.0))
    vr = solve_triangular(g.L_, K_tr_r, lower=True, check_finite=False)
    vx = solve_triangular(g.L_, K_tr_x, lower=True, check_finite=False)
    var = np.maximum(c - np.einsum("ij,ij->j", vx, vx), 0.0)

    scores = np.empty(len(x_in), dtype=float)
    for lo in range(0, len(x_in), chunk):
        hi = min(lo + chunk, len(x_in))
        d2 = np.maximum(zr2[:, None] + zx2[None, lo:hi] - 2.0 * (zr @ zx[lo:hi].T), 0.0)
        cross = c * np.exp(-inv_2l2 * d2) - (vr.T @ vx[:, lo:hi])
        denom = var[lo:hi] + alpha
        num = np.mean(cross * cross, axis=0)
        scores[lo:hi] = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0.0)
    return scores, var


def make_ttr(model_name: str, p: dict):
    if model_name == "GPR":
        ls = float(p["length_scale"])
        k = ConstantKernel(1.0, (0.03, 100.0)) * (
            RBF(ls, length_scale_bounds="fixed") if p["kind"] == "rbf"
            else Matern(ls, length_scale_bounds="fixed", nu=2.5)
        )
        m = GaussianProcessRegressor(kernel=k, alpha=float(p["alpha"]), normalize_y=False, n_restarts_optimizer=0, random_state=SEED)
    elif model_name == "FFNN":
        m = MLPRegressor(
            solver="lbfgs", activation="tanh",
            hidden_layer_sizes=tuple(p["hidden_layer_sizes"]),
            alpha=float(p["alpha"]), max_iter=600, random_state=SEED,
        )
    elif model_name == "XGBoost":
        m = XGBRegressor(
            objective="reg:squarederror", random_state=SEED, n_jobs=1, verbosity=0,
            learning_rate=0.05, subsample=0.9,
            n_estimators=int(p["n_estimators"]),
            max_depth=int(p["max_depth"]),
            min_child_weight=float(p["min_child_weight"]),
            reg_lambda=float(p["reg_lambda"]),
        )
    else:
        raise ValueError(model_name)
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("model", m)]),
        transformer=StandardScaler(),
    )


def make_last4(model_name: str, params: dict):
    sc = params.get("scaler", "standard")
    p = {k: v for k, v in params.items() if k != "scaler"}
    if model_name == "CatBoost":
        return ScaledEstimator(
            CatBoostRegressor(
                loss_function="RMSE", random_seed=SEED, verbose=False,
                thread_count=1, allow_writing_files=False, learning_rate=0.05, **p,
            ), sc,
        )
    if model_name == "SVR":
        return ScaledEstimator(SVR(kernel="rbf", **p), sc)
    if model_name == "Kernel Ridge":
        return ScaledEstimator(KernelRidge(kernel="rbf", **p), sc)
    if model_name == "KNN":
        return ScaledEstimator(KNeighborsRegressor(algorithm="brute", n_jobs=1, **p), sc)
    raise ValueError(model_name)


def fit_bundle(specs: dict, key, x_raw: np.ndarray, x_phy: np.ndarray, y: np.ndarray):
    t, m = key
    status, mode, p = specs[key]
    if m in ("GPR", "FFNN") or (m == "XGBoost" and "NEW_SUBMIT" in status):
        z = x_raw if mode == "raw" else x_phy
        est = make_ttr(m, p).fit(z, y)
        return {"estimator": est, "feature_mode": mode, "expects_raw": mode == "raw", "target": t}
    if m in ("XGBoost", "Random Forest"):
        est, mode_o, raw_o = create_orig(p)
        est.fit(x_raw if raw_o else transform(x_raw, mode_o), y)
        return {"estimator": est, "feature_mode": mode_o, "expects_raw": raw_o, "target": t}
    est = make_last4(m, p).fit(x_phy, y)
    return {"estimator": est, "feature_mode": "physics", "expects_raw": False, "target": t}


def predict_bundle(b, x_raw: np.ndarray, x_phy: np.ndarray):
    z = x_raw if b["expects_raw"] else (x_phy if b["feature_mode"] == "physics" else transform(x_raw, b["feature_mode"]))
    return b["estimator"].predict(z)


def main():
    t0 = time.perf_counter()
    assert sha256(FDM_PATH) == FDM_SHA, "FDM solver SHA mismatch"
    spec = importlib.util.spec_from_file_location("verified_fdm", FDM_PATH)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)

    tr = pd.read_csv(ROOT / "data/initial_train.csv", float_precision="round_trip")
    reserve = pd.read_csv(ROOT / "data/candidate_pool.csv", float_precision="round_trip")
    dev = pd.read_excel(ROOT / "data/FDM_X_Y_Results(2).xlsx").set_index("S.NO").loc[reserve["S.NO"]].reset_index()
    cand_df = pd.read_csv(ROOT / "data/FYP_LHS_Candidate_30000.csv", float_precision="round_trip")
    ref_raw = pd.read_csv(ROOT / "data/ivr_reference.csv", float_precision="round_trip")[FEATURES].to_numpy(float)
    ref_phy = transform(ref_raw, "physics")
    pool_raw = cand_df[FEATURES].to_numpy(float)
    pool_phy = transform(pool_raw, "physics")
    pool_ids = cand_df["candidate_id"].to_numpy(int)
    pool_u = (pool_raw - LOW) / (HIGH - LOW)

    print("Computing k=20 density on 30,000 LHS pool...", flush=True)
    nn = NearestNeighbors(n_neighbors=21, metric="euclidean", n_jobs=1).fit(pool_u)
    dists, _ = nn.kneighbors(pool_u)
    pool_density = scale_max(1.0 / np.maximum(dists[:, 1:].mean(axis=1), 1e-12))

    # Load ALL 8 models' exact locked specs from NEW_SUBMIT/baseline_models/
    base_metrics = pd.read_csv(BASE_PKG / "results/baseline_metrics.csv")
    orig_man = {(r["target"], r["model"]): r for r in json.loads((BASE_PKG / "results/model_manifest.json").read_text())}
    specs = {}
    for _, r in base_metrics.iterrows():
        t, m, status, mode = r["target"], r["model"], r["status"], r["feature_mode"]
        if status == "Original":
            specs[(t, m)] = (status, mode, orig_man[(t, m)])
        else:
            specs[(t, m)] = (status, mode, json.loads(r["params"]))

    init_bundles = {}
    for t in TARGETS:
        for m in ORDER:
            fname = f"{t.lower().replace(' ', '_')}__{m.lower().replace(' ', '_')}.joblib"
            init_bundles[(t, m)] = joblib.load(BASE_PKG / "models" / fname)

    # Verify fast BLAS IVR math against sklearn GPR return_std
    for k, t in zip(KEYS, TARGETS):
        bg = init_bundles[(t, "GPR")]
        zr_in = ref_raw if bg["expects_raw"] else ref_phy
        zx_in = (pool_raw if bg["expects_raw"] else pool_phy)[:64]
        _, var_chk = ivr_fast_rbf(bg["estimator"], zx_in, zr_in, chunk=64)
        _, std_chk = bg["estimator"].regressor_.predict(zx_in, return_std=True)
        np.testing.assert_allclose(var_chk, std_chk ** 2, rtol=1e-5, atol=1e-8)
    print("Fast exact BLAS IVR verified against GPR return_std!", flush=True)

    al_keys = [(t, m) for t in TARGETS for m in ("GPR", "KNN", "Kernel Ridge")]
    mods = {k: init_bundles[k] for k in al_keys}
    sd_k = {k: float(tr[t].std(ddof=0)) for k, t in zip(KEYS, TARGETS)}
    dev_raw = dev[FEATURES].to_numpy(float)
    dev_phy = transform(dev_raw, "physics")
    used = set()
    ledger = []
    dev_hist = []
    saved = {}

    for step in range(1, MAX_BUDGET + 1):
        ts = time.perf_counter()
        avail = np.array([i for i in range(len(pool_raw)) if i not in used], dtype=int)
        xx, xp, dens_a = pool_raw[avail], pool_phy[avail], pool_density[avail]

        comp = {}
        for k, t in zip(KEYS, TARGETS):
            bg = mods[(t, "GPR")]
            z_in = xx if bg["expects_raw"] else xp
            r_in = ref_raw if bg["expects_raw"] else ref_phy
            mu = bg["estimator"].predict(z_in)
            ivr_n = scale_max(ivr_fast_rbf(bg["estimator"], z_in, r_in, chunk=CHUNK)[0])
            yk = predict_bundle(mods[(t, "KNN")], xx, xp)
            yr = predict_bundle(mods[(t, "Kernel Ridge")], xx, xp)
            dis_n = scale_max(0.5 * (np.abs(mu - yk) + np.abs(mu - yr)) / sd_k[k])
            comp[k] = ivr_n * dis_n * dens_a

        joint = 0.5 * (comp["temperature"] + comp["efficiency"])
        j = int(np.argmax(joint))
        idx = int(avail[j])
        used.add(idx)

        cid = int(pool_ids[idx])
        inputs = dict(zip(FEATURES, pool_raw[idx].tolist()))
        truth = solver.run_fdm(inputs, **FDM_SETTINGS)
        yt_t = float(truth["FDM Final Average Temperature"])
        yt_e = float(truth["FDM Thermal Efficiency"])

        tr = pd.concat(
            [tr, pd.DataFrame([{"S.NO": f"DW_IVR_Both_Dens-{step:02d}", **inputs, TARGETS[0]: yt_t, TARGETS[1]: yt_e}])],
            ignore_index=True,
        )
        tr_raw = tr[FEATURES].to_numpy(float)
        tr_phy = transform(tr_raw, "physics")
        mods = {k: fit_bundle(specs, k, tr_raw, tr_phy, tr[k[0]].to_numpy(float)) for k in al_keys}

        ledger.append({"iteration": step, "n_train": len(tr), "candidate_id": cid, "score": float(joint[j]), **inputs, TARGETS[0]: yt_t, TARGETS[1]: yt_e})
        for (t, m), b in mods.items():
            dv = calc(dev[t].to_numpy(float), predict_bundle(b, dev_raw, dev_phy))
            dev_hist.append({"iteration": step, "n_train": len(tr), "target": t, "model": m, **dv})

        print(f"R{step:02d}/{MAX_BUDGET} (n={len(tr)}) [{time.perf_counter()-ts:.1f}s] cand={cid} T={yt_t:.3f} Eff={yt_e:.3f}", flush=True)

        if step in CHECKPOINTS:
            n_cp = 25 + step
            tr.to_csv(DATA_OUT / f"DW_IVR_Both_Dens_training_{n_cp}.csv", index=False)
            out_m = MOD50 if n_cp == 50 else MOD55
            for t in TARGETS:
                y_all = tr[t].to_numpy(float)
                for m in ORDER:
                    b = mods[(t, m)] if (t, m) in mods else fit_bundle(specs, (t, m), tr_raw, tr_phy, y_all)
                    fname = f"{t.lower().replace(' ', '_')}__{m.lower().replace(' ', '_')}.joblib"
                    joblib.dump(b, out_m / fname)
                    saved[(n_cp, t, m)] = out_m / fname

    pd.DataFrame(ledger).to_csv(OUT / "acquisition_ledger.csv", index=False)
    pd.DataFrame(dev_hist).to_csv(OUT / "dev_learning_metrics.csv", index=False)

    # Evaluate ALL 8 models x 2 targets strictly on untouched FYP_Independent_Test_20.csv
    test20 = pd.read_csv(ROOT / "data/FYP_Independent_Test_20.csv", float_precision="round_trip")
    xt_raw = test20[FEATURES].to_numpy(float)
    xt_phy = transform(xt_raw, "physics")

    rows = []
    manifest = []
    for t in TARGETS:
        yt = test20[t].to_numpy(float)
        for m in ORDER:
            b25 = calc(yt, predict_bundle(init_bundles[(t, m)], xt_raw, xt_phy))
            m50 = calc(yt, predict_bundle(joblib.load(saved[(50, t, m)]), xt_raw, xt_phy))
            m55 = calc(yt, predict_bundle(joblib.load(saved[(55, t, m)]), xt_raw, xt_phy))
            rows.append({
                "target": t, "model": m,
                "before_al_25_r2": round(b25["r2"], 4),
                "after_al_50_r2": round(m50["r2"], 4),
                "after_al_55_r2": round(m55["r2"], 4),
                "gain_25_to_50": round(m50["r2"] - b25["r2"], 4),
                "gain_25_to_55": round(m55["r2"] - b25["r2"], 4),
                "rmse_25": round(b25["rmse"], 4),
                "rmse_50": round(m50["rmse"], 4),
                "rmse_55": round(m55["rmse"], 4),
                "mae_55": round(m55["mae"], 4),
            })
            for n_cp in (50, 55):
                p = saved[(n_cp, t, m)]
                manifest.append({"n_train": n_cp, "target": t, "model": m, "model_file": f"models/n{n_cp}/{p.name}", "sha256": sha256(p)})

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(OUT / "al_test20_comparison.csv", index=False)
    (OUT / "al_model_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n=== ALL DONE in {time.perf_counter()-t0:.1f}s ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
