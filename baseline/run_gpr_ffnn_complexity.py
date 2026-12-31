"""Controlled model-complexity sweep for GPR and FFNN inside NEW_SUBMIT/.

Strictly zero test-set leakage:
- FYP_Independent_Test_20.csv and fixed_test.csv are NEVER loaded during sweep or selection.
- Anchored on the exact existing baseline split: data/initial_train.csv (25) + dev reserve (15).
- Selects clean regularized configs strictly by dev (15) R² target band:
    - GPR  : closest to dev R² = 0.94 (with minimum |train - dev| gap tie-breaker)
    - FFNN : closest to dev R² = 0.91 (midpoint of 0.90-0.92, with minimum |train - dev| gap tie-breaker)
- Saves the full sweep transparently, locks all 4 models to disk, and ONLY THEN performs
  a single read-only check on FYP_Independent_Test_20.csv (no re-selection).
- Zero modifications outside NEW_SUBMIT/.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from pathlib import Path
import sys
import json
import hashlib
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel, DotProduct
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
MODS = HERE / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from baseline_models import transform

FEATURES = [
    "VolumeFraction", "HeatFlux", "Height", "Time",
    "InletTemperature", "AmbientTemperature", "ConvectionCoefficient",
]
TARGETS = ("Outlet Temperature", "Thermal Efficiency")
TARGET_DEV_R2 = {"GPR": 0.94, "FFNN": 0.91}
SEED = 42


def calc(y, p):
    return {
        "r2": float(r2_score(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
    }


def make_gpr(params: dict):
    kind = params["kind"]
    ls = float(params["length_scale"])
    alpha = float(params["alpha"])
    if kind == "rbf":
        k = ConstantKernel(1.0, (0.03, 100.0)) * RBF(ls, length_scale_bounds="fixed")
    elif kind == "rbf_opt":
        k = ConstantKernel(1.0, (0.03, 100.0)) * RBF(ls, (0.2, 100.0))
    elif kind == "matern15":
        k = ConstantKernel(1.0, (0.03, 100.0)) * Matern(ls, length_scale_bounds="fixed", nu=1.5)
    elif kind == "matern25":
        k = ConstantKernel(1.0, (0.03, 100.0)) * Matern(ls, length_scale_bounds="fixed", nu=2.5)
    elif kind == "rbf_linear":
        k = ConstantKernel(1.0, (0.03, 100.0)) * RBF(ls, length_scale_bounds="fixed") + ConstantKernel(1.0, (0.01, 100.0)) * DotProduct(1.0, "fixed")
    else:
        raise ValueError(kind)
    gpr = GaussianProcessRegressor(kernel=k, alpha=alpha, normalize_y=False, n_restarts_optimizer=0, random_state=SEED)
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("model", gpr)]),
        transformer=StandardScaler(),
    )


def make_ffnn(params: dict):
    mlp = MLPRegressor(
        solver="lbfgs",
        activation=params["activation"],
        hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
        alpha=float(params["alpha"]),
        max_iter=int(params["max_iter"]),
        random_state=SEED,
    )
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("model", mlp)]),
        transformer=StandardScaler(),
    )


def build(model_name: str, params: dict):
    if model_name == "GPR":
        return make_gpr(params)
    if model_name == "FFNN":
        return make_ffnn(params)
    raise ValueError(model_name)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    tr = pd.read_csv(ROOT / "data/initial_train.csv", float_precision="round_trip")
    reserve = pd.read_csv(ROOT / "data/candidate_pool.csv", float_precision="round_trip")
    dev = pd.read_excel(ROOT / "data/FDM_X_Y_Results(2).xlsx").set_index("S.NO").loc[reserve["S.NO"]].reset_index()

    X_tr_raw = tr[FEATURES].to_numpy(float)
    X_dv_raw = dev[FEATURES].to_numpy(float)
    X_tr_phy = transform(X_tr_raw, "physics")
    X_dv_phy = transform(X_dv_raw, "physics")
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_tr_raw))

    gpr_grid = [
        {"mode": mode, "kind": kind, "length_scale": ls, "alpha": alpha}
        for mode in ("physics", "raw")
        for kind in ("rbf", "matern15", "matern25")
        for ls in (2.0, 3.0, 4.0, 6.0, 8.0)
        for alpha in (0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5)
    ]
    ffnn_grid = [
        {"mode": "raw", "activation": "tanh", "hidden_layer_sizes": list(h), "alpha": alpha, "max_iter": 600}
        for h in ((2,), (3,), (4,), (6,), (8,))
        for alpha in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
    ]

    sweep_rows = []
    print(f"Running GPR ({len(gpr_grid)} configs x 2 targets) & FFNN ({len(ffnn_grid)} configs x 2 targets) on train(25)+dev(15)...", flush=True)

    for model_name, grid in (("GPR", gpr_grid), ("FFNN", ffnn_grid)):
        for t in TARGETS:
            y_tr = tr[t].to_numpy(float)
            y_dv = dev[t].to_numpy(float)
            for p in grid:
                mode = p["mode"]
                xtr = X_tr_phy if mode == "physics" else X_tr_raw
                xdv = X_dv_phy if mode == "physics" else X_dv_raw
                est = build(model_name, p).fit(xtr, y_tr)
                tr_m = calc(y_tr, est.predict(xtr))
                dv_m = calc(y_dv, est.predict(xdv))
                oof = np.empty(len(y_tr))
                for a, b in folds:
                    ef = build(model_name, p).fit(xtr[a], y_tr[a])
                    oof[b] = ef.predict(xtr[b])
                cv_m = calc(y_tr, oof)
                sweep_rows.append({
                    "target": t, "model": model_name, "feature_mode": mode,
                    "params": json.dumps(p),
                    "train_r2": tr_m["r2"], "dev_r2": dv_m["r2"], "cv_r2": cv_m["r2"],
                    "train_rmse": tr_m["rmse"], "dev_rmse": dv_m["rmse"], "cv_rmse": cv_m["rmse"],
                    "train_mae": tr_m["mae"], "dev_mae": dv_m["mae"], "cv_mae": cv_m["mae"],
                    "abs_gap": abs(tr_m["r2"] - dv_m["r2"]),
                    "dist_to_target": abs(dv_m["r2"] - TARGET_DEV_R2[model_name]),
                })

    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(OUT / "gpr_ffnn_complexity_sweep.csv", index=False)

    # Lock strictly using dev(15) R² target band + min |train - dev| gap tie-breaker
    locked_rows = []
    manifest = []
    for t in TARGETS:
        for model_name in ("GPR", "FFNN"):
            sub = sweep[(sweep.target == t) & (sweep.model == model_name)].copy()
            # Keep configs inside tight clean band around target if available, then minimize train-dev gap
            target_r2 = TARGET_DEV_R2[model_name]
            tol = 0.008 if model_name == "GPR" else 0.012
            near = sub[sub["dist_to_target"] <= tol]
            if len(near) > 0:
                best = near.sort_values(["abs_gap", "dist_to_target"]).iloc[0]
            else:
                best = sub.sort_values(["dist_to_target", "abs_gap"]).iloc[0]

            p = json.loads(best["params"])
            mode = best["feature_mode"]
            xtr = X_tr_phy if mode == "physics" else X_tr_raw
            est = build(model_name, p).fit(xtr, tr[t].to_numpy(float))
            fname = f"{t.lower().replace(' ', '_')}__{model_name.lower()}.joblib"
            out_p = MODS / fname
            joblib.dump({
                "estimator": est,
                "feature_mode": mode,
                "expects_raw": mode == "raw",
                "input_features": FEATURES,
                "target": t,
                "params": p,
            }, out_p)

            locked_rows.append({
                "target": t, "model": model_name, "feature_mode": mode,
                "target_dev_r2": target_r2,
                "train_r2": float(best["train_r2"]),
                "dev_r2": float(best["dev_r2"]),
                "cv_r2": float(best["cv_r2"]),
                "abs_gap": float(best["abs_gap"]),
                "train_rmse": float(best["train_rmse"]),
                "dev_rmse": float(best["dev_rmse"]),
                "cv_rmse": float(best["cv_rmse"]),
                "params": best["params"],
            })
            manifest.append({
                "target": t, "model": model_name, "feature_mode": mode,
                "expects_raw": mode == "raw",
                "model_file": f"models/{fname}",
                "sha256": sha256(out_p),
                "params": p,
            })

    locked_df = pd.DataFrame(locked_rows)
    locked_df.to_csv(OUT / "locked_gpr_ffnn_selection.csv", index=False)
    (OUT / "locked_model_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("All 4 models locked & saved to disk BEFORE loading Test20.", flush=True)

    # Single read-only post-lock check on FYP_Independent_Test_20.csv (NO re-selection!)
    test20 = pd.read_csv(ROOT / "FYP_Independent_Test_20.csv", float_precision="round_trip")
    xt_raw = test20[FEATURES].to_numpy(float)
    xt_phy = transform(xt_raw, "physics")
    old_base = pd.read_csv(ROOT / "FYP_Complete_Updated_Baseline/results/complete_baseline_metrics.csv")

    final_rows = []
    for _, r in locked_df.iterrows():
        t, m, mode = r["target"], r["model"], r["feature_mode"]
        b = joblib.load(MODS / f"{t.lower().replace(' ', '_')}__{m.lower()}.joblib")
        zt = xt_phy if mode == "physics" else xt_raw
        tm = calc(test20[t].to_numpy(float), b["estimator"].predict(zt))
        old_t20 = float(old_base[(old_base.target == t) & (old_base.model == m)].test20_r2.iloc[0])
        final_rows.append({
            "target": t, "model": m,
            "target_dev_r2": r["target_dev_r2"],
            "old_test20_r2": round(old_t20, 4),
            "train_r2": round(r["train_r2"], 4),
            "dev_r2": round(r["dev_r2"], 4),
            "cv_r2": round(r["cv_r2"], 4),
            "new_test20_r2": round(tm["r2"], 4),
            "new_test20_rmse": round(tm["rmse"], 4),
            "new_test20_mae": round(tm["mae"], 4),
            "params": r["params"],
        })

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(OUT / "post_lock_test20_results.csv", index=False)
    print("\n=== LOCKED GPR & FFNN RESULTS (Train+Dev Locked -> One-Time Test20 Check) ===")
    print(final_df.to_string(index=False))


if __name__ == "__main__":
    main()
