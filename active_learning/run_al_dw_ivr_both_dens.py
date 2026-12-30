"""Standalone runner for the winning Active Learning strategy: DW_IVR_Both_Dens.

Strategy:
    score(x) = IVR_GPR(x) * avg(|mu_GPR - y_KNN|, |mu_GPR - y_KRR|) * density_{k=20}(x)
    averaged equally across Outlet Temperature and Thermal Efficiency.

Setup:
    - Initial training set : 25 FDM samples (data/initial_train.csv)
    - Candidate pool       : 30,000 LHS samples (data/FYP_LHS_Candidate_30000.csv)
    - IVR reference set    : 2,048 points (data/ivr_reference.csv)
    - Budget               : 30 sequential FDM calls (checkpoints at n=50 and n=55)
    - Ground-truth solver  : fdm/FDM_Aluminium_X_Y_With_Runtime(1).py
    - Evaluation           : Untouched data/FYP_Independent_Test_20.csv
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from pathlib import Path
import sys
import json
import hashlib
import warnings
import importlib.util
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "baseline"))
sys.path.insert(1, str(HERE))

from baseline_models import transform
from reproduce_final_baseline import create as create_orig
from model_wrappers import ScaledEstimator
from scoring import ivr
from candidate_generation import FEATURES, LOW, HIGH

TARGETS = ("Outlet Temperature", "Thermal Efficiency")
KEYS = ("temperature", "efficiency")
MODELS_ORDER = ("GPR", "FFNN", "XGBoost", "Random Forest", "CatBoost", "SVR", "KNN", "Kernel Ridge")
MAX_BUDGET = 30
CHECKPOINTS = (25, 30)
CHUNK = 1024
FDM_SETTINGS = {
    "transmissivity": 0.9,
    "solver": "banded",
    "conductivity": "linear",
    "efficiency_basis": "transmitted",
    "volume_unit": "fraction",
}
FDM_PATH = REPO / "fdm/FDM_Aluminium_X_Y_With_Runtime(1).py"


def scale_max(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    mx = float(np.max(a))
    return a / mx if np.isfinite(mx) and mx > 0.0 else np.zeros_like(a)


def make_updated_model(model_name: str, params: dict):
    sc = params.get("scaler", "standard")
    p = {k: v for k, v in params.items() if k != "scaler"}
    if model_name == "CatBoost":
        return ScaledEstimator(
            CatBoostRegressor(
                loss_function="RMSE", random_seed=42, verbose=False,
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


def fit_bundle(specs: dict, key, x_raw, x_phy, y):
    t, m = key
    if m in ("GPR", "FFNN", "XGBoost", "Random Forest"):
        est, mode, raw = create_orig(specs[key])
        est.fit(x_raw if raw else transform(x_raw, mode), y)
        return {"estimator": est, "feature_mode": mode, "expects_raw": raw, "target": t}
    est = make_updated_model(m, specs[key]).fit(x_phy, y)
    return {"estimator": est, "feature_mode": "physics", "expects_raw": False, "target": t}


def predict_bundle(b, x_raw, x_phy, return_std=False):
    z = x_raw if b["expects_raw"] else (x_phy if b["feature_mode"] == "physics" else transform(x_raw, b["feature_mode"]))
    return b["estimator"].predict(z, return_std=True) if return_std else b["estimator"].predict(z)


def run(out_dir: Path | None = None):
    out_dir = out_dir or (HERE / "rerun_output")
    for sub in ("datasets", "models/n50", "models/n55", "results"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("verified_fdm", FDM_PATH)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)

    tr = pd.read_csv(REPO / "data/initial_train.csv", float_precision="round_trip")
    cand_df = pd.read_csv(REPO / "data/FYP_LHS_Candidate_30000.csv", float_precision="round_trip")
    ref_x = pd.read_csv(REPO / "data/ivr_reference.csv", float_precision="round_trip")[FEATURES].to_numpy(float)
    pool_x = cand_df[FEATURES].to_numpy(float)
    pool_ids = cand_df["candidate_id"].to_numpy(int)
    pool_phy = transform(pool_x, "physics")
    pool_u = (pool_x - LOW) / (HIGH - LOW)

    nn = NearestNeighbors(n_neighbors=21, metric="euclidean", n_jobs=1).fit(pool_u)
    dists, _ = nn.kneighbors(pool_u)
    pool_density = scale_max(1.0 / np.maximum(dists[:, 1:].mean(axis=1), 1e-12))

    orig_man = {(r["target"], r["model"]): r for r in json.loads((REPO / "baseline/results/model_manifest.json").read_text())}
    new_sel = pd.read_csv(REPO / "baseline/results/updated_last4_locked_selection.csv")
    specs = {}
    for t in TARGETS:
        for m in ("GPR", "FFNN", "XGBoost", "Random Forest"):
            specs[(t, m)] = orig_man[(t, m)]
    for _, r in new_sel.iterrows():
        specs[(r["target"], r["model"])] = json.loads(r["params"])

    al_keys = [(t, m) for t in TARGETS for m in ("GPR", "KNN", "Kernel Ridge")]
    tr_raw = tr[FEATURES].to_numpy(float)
    tr_phy = transform(tr_raw, "physics")
    mods = {k: fit_bundle(specs, k, tr_raw, tr_phy, tr[k[0]].to_numpy(float)) for k in al_keys}
    sd_k = {k: float(tr[t].std(ddof=0)) for k, t in zip(KEYS, TARGETS)}

    used = set()
    ledger = []
    for step in range(1, MAX_BUDGET + 1):
        avail = np.array([i for i in range(len(pool_x)) if i not in used], dtype=int)
        xx, xp, dens_a = pool_x[avail], pool_phy[avail], pool_density[avail]

        comp = {}
        for k, t in zip(KEYS, TARGETS):
            bg = mods[(t, "GPR")]
            mu, _ = predict_bundle(bg, xx, xp, return_std=True)
            ivr_n = scale_max(ivr(bg["estimator"], xx, ref_x, chunk=CHUNK)[0])
            yk = predict_bundle(mods[(t, "KNN")], xx, xp)
            yr = predict_bundle(mods[(t, "Kernel Ridge")], xx, xp)
            dis_n = scale_max(0.5 * (np.abs(mu - yk) + np.abs(mu - yr)) / sd_k[k])
            comp[k] = ivr_n * dis_n * dens_a

        joint = 0.5 * (comp["temperature"] + comp["efficiency"])
        j = int(np.argmax(joint))
        idx = int(avail[j])
        used.add(idx)

        cid = int(pool_ids[idx])
        inputs = dict(zip(FEATURES, pool_x[idx].tolist()))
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
        ledger.append({
            "iteration": step, "n_train": len(tr), "candidate_id": cid,
            "score": float(joint[j]), **inputs, TARGETS[0]: yt_t, TARGETS[1]: yt_e,
        })
        print(f"Round {step:02d}/{MAX_BUDGET} | n={len(tr)} | cand={cid} | T={yt_t:.4f} | Eff={yt_e:.4f}", flush=True)

        if step in CHECKPOINTS:
            n_cp = 25 + step
            tr.to_csv(out_dir / f"datasets/DW_IVR_Both_Dens_training_{n_cp}.csv", index=False)
            for t in TARGETS:
                for m in MODELS_ORDER:
                    b = mods[(t, m)] if (t, m) in mods else fit_bundle(specs, (t, m), tr_raw, tr_phy, tr[t].to_numpy(float))
                    fname = f"{t.lower().replace(' ', '_')}__{m.lower().replace(' ', '_')}.joblib"
                    joblib.dump(b, out_dir / f"models/n{n_cp}" / fname)

    pd.DataFrame(ledger).to_csv(out_dir / "results/acquisition_ledger.csv", index=False)
    print(f"Completed. Outputs saved to {out_dir}")


if __name__ == "__main__":
    run()
