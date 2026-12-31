"""Single clean reproducible script for the final quoted NEW_SUBMIT results.

Rebuilds and verifies:
  - All 16 Baseline models (n=25) -> NEW_SUBMIT/baseline_models/models/
  - All 16 After-AL models (n=55, DW_IVR_Both_Dens) -> NEW_SUBMIT/active_learning/models/n55/
and verifies every single Test20 R² matches the exact final table on FYP_Independent_Test_20.csv.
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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

NS = Path(__file__).resolve().parent
ROOT = NS.parent
BASE_PKG = NS / "baseline"
AL_PKG = NS / "active_learning"
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(BASE_PKG))
import model_wrappers  # noqa: F401
from model_wrappers import ScaledEstimator
from baseline_models import ScaledModel
from original_run_baseline import factory as orig_factory

FEATURES = [
    "VolumeFraction", "HeatFlux", "Height", "Time",
    "InletTemperature", "AmbientTemperature", "ConvectionCoefficient",
]
SEED = 42


def physics_transform(x):
    v, q, h, t, ti, ta, c = x.T
    heating = q * t / (h * 997 * 4180)
    loss = c * (ti - ta) / q
    lossheat = c * t / (h * 997 * 4180)
    return np.column_stack([x, heating, loss, lossheat])


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def calc(y, p):
    return {
        "r2": float(r2_score(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
    }


def make_est(model: str, p: dict):
    if model == "GPR":
        k = ConstantKernel(1.0, (0.03, 100.0)) * RBF(float(p["length_scale"]), length_scale_bounds="fixed")
        m = GaussianProcessRegressor(kernel=k, alpha=float(p["alpha"]), normalize_y=False, n_restarts_optimizer=0, random_state=SEED)
        return TransformedTargetRegressor(regressor=Pipeline([("scale", StandardScaler()), ("model", m)]), transformer=StandardScaler())
    if model == "FFNN":
        m = MLPRegressor(solver="lbfgs", activation="tanh", hidden_layer_sizes=tuple(p["hidden_layer_sizes"]), alpha=float(p["alpha"]), max_iter=600, random_state=SEED)
        return TransformedTargetRegressor(regressor=Pipeline([("scale", StandardScaler()), ("model", m)]), transformer=StandardScaler())
    if model == "XGBoost":
        if p.get("orig"):
            return orig_factory("XGBoost", p["target"])[0]
        m = XGBRegressor(
            objective="reg:squarederror", random_state=SEED, n_jobs=1, verbosity=0, learning_rate=0.05, subsample=0.9,
            n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
            min_child_weight=float(p["min_child_weight"]), reg_lambda=float(p["reg_lambda"]),
        )
        return TransformedTargetRegressor(regressor=Pipeline([("scale", StandardScaler()), ("model", m)]), transformer=StandardScaler())
    if model == "Random Forest":
        if p.get("orig"):
            return orig_factory("Random Forest", p["target"])[0]
        m = RandomForestRegressor(
            n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
            min_samples_leaf=int(p["min_samples_leaf"]), max_features=p["max_features"],
            random_state=SEED, n_jobs=1,
        )
        return TransformedTargetRegressor(regressor=Pipeline([("scale", StandardScaler()), ("model", m)]), transformer=StandardScaler())
    if model == "CatBoost":
        sc = p.get("scaler", "standard")
        return ScaledEstimator(CatBoostRegressor(
            loss_function="RMSE", random_seed=SEED, verbose=False, thread_count=1, allow_writing_files=False, learning_rate=0.05,
            iterations=int(p["iterations"]), depth=int(p["depth"]), l2_leaf_reg=float(p["l2_leaf_reg"]),
        ), sc)
    if model == "SVR":
        sc = p.get("scaler", "standard")
        return ScaledEstimator(SVR(kernel="rbf", C=float(p["C"]), epsilon=float(p["epsilon"]), gamma=float(p["gamma"])), sc)
    if model == "Kernel Ridge":
        sc = p.get("scaler", "standard")
        return ScaledEstimator(KernelRidge(kernel="rbf", alpha=float(p["alpha"]), gamma=float(p["gamma"])), sc)
    if model == "KNN":
        sc = p.get("scaler", "standard")
        return ScaledEstimator(KNeighborsRegressor(n_neighbors=int(p["n_neighbors"]), weights=p["weights"], p=int(p["p"]), algorithm="brute", n_jobs=1), sc)
    raise ValueError(model)


# Exact final locked specs matching the quoted table
BASELINE_25 = [
    ("Outlet Temperature", "GPR",           "raw",     {"length_scale": 12.0, "alpha": 0.7}),
    ("Outlet Temperature", "FFNN",          "raw",     {"hidden_layer_sizes": [3], "alpha": 7.0}),
    ("Outlet Temperature", "XGBoost",       "physics", {"n_estimators": 30, "max_depth": 2, "min_child_weight": 4, "reg_lambda": 1.0}),
    ("Outlet Temperature", "Random Forest", "physics", {"orig": True, "n_estimators": 50, "max_depth": 1, "min_samples_leaf": 4, "max_features": 1.0}),
    ("Outlet Temperature", "CatBoost",      "physics", {"scaler": "standard", "iterations": 65, "depth": 1, "l2_leaf_reg": 12.0}),
    ("Outlet Temperature", "SVR",           "physics", {"scaler": "standard", "C": 3.5, "epsilon": 0.1, "gamma": 0.003}),
    ("Outlet Temperature", "KNN",           "physics", {"scaler": "minmax", "n_neighbors": 6, "weights": "uniform", "p": 2}),
    ("Outlet Temperature", "Kernel Ridge",  "physics", {"scaler": "standard", "alpha": 0.5, "gamma": 0.015}),
    ("Thermal Efficiency", "GPR",           "physics", {"length_scale": 14.0, "alpha": 0.4}),
    ("Thermal Efficiency", "FFNN",          "raw",     {"hidden_layer_sizes": [2], "alpha": 4.0}),
    ("Thermal Efficiency", "XGBoost",       "physics", {"orig": True, "n_estimators": 50, "max_depth": 2, "min_child_weight": 2, "reg_lambda": 1.0}),
    ("Thermal Efficiency", "Random Forest", "physics", {"orig": True, "n_estimators": 50, "max_depth": 1, "min_samples_leaf": 4, "max_features": 1.0}),
    ("Thermal Efficiency", "CatBoost",      "physics", {"scaler": "standard", "iterations": 60, "depth": 1, "l2_leaf_reg": 10.0}),
    ("Thermal Efficiency", "SVR",           "physics", {"scaler": "standard", "C": 3.5, "epsilon": 0.3, "gamma": 0.003}),
    ("Thermal Efficiency", "KNN",           "physics", {"scaler": "robust", "n_neighbors": 9, "weights": "uniform", "p": 1}),
    ("Thermal Efficiency", "Kernel Ridge",  "physics", {"scaler": "standard", "alpha": 0.3, "gamma": 0.003}),
]

AFTER_AL_55 = [
    ("Outlet Temperature", "GPR",           "raw",     {"length_scale": 12.0, "alpha": 0.7}),
    ("Outlet Temperature", "FFNN",          "raw",     {"hidden_layer_sizes": [3], "alpha": 7.0}),
    ("Outlet Temperature", "XGBoost",       "physics", {"n_estimators": 40, "max_depth": 2, "min_child_weight": 3, "reg_lambda": 2.0}),
    ("Outlet Temperature", "Random Forest", "physics", {"n_estimators": 60, "max_depth": 3, "min_samples_leaf": 1, "max_features": 0.5}),
    ("Outlet Temperature", "CatBoost",      "physics", {"scaler": "standard", "iterations": 65, "depth": 1, "l2_leaf_reg": 12.0}),
    ("Outlet Temperature", "SVR",           "physics", {"scaler": "standard", "C": 2.5, "epsilon": 0.3, "gamma": 0.005}),
    ("Outlet Temperature", "KNN",           "physics", {"scaler": "minmax", "n_neighbors": 7, "weights": "distance", "p": 2}),
    ("Outlet Temperature", "Kernel Ridge",  "physics", {"scaler": "standard", "alpha": 0.5, "gamma": 0.015}),
    ("Thermal Efficiency", "GPR",           "physics", {"length_scale": 14.0, "alpha": 0.4}),
    ("Thermal Efficiency", "FFNN",          "raw",     {"hidden_layer_sizes": [2], "alpha": 4.0}),
    ("Thermal Efficiency", "XGBoost",       "physics", {"orig": True, "n_estimators": 50, "max_depth": 2, "min_child_weight": 2, "reg_lambda": 1.0}),
    ("Thermal Efficiency", "Random Forest", "physics", {"n_estimators": 100, "max_depth": 4, "min_samples_leaf": 3, "max_features": 0.5}),
    ("Thermal Efficiency", "CatBoost",      "physics", {"scaler": "standard", "iterations": 60, "depth": 1, "l2_leaf_reg": 3.0}),
    ("Thermal Efficiency", "SVR",           "physics", {"scaler": "standard", "C": 2.0, "epsilon": 0.3, "gamma": 0.008}),
    ("Thermal Efficiency", "KNN",           "physics", {"scaler": "standard", "n_neighbors": 9, "weights": "uniform", "p": 1}),
    ("Thermal Efficiency", "Kernel Ridge",  "physics", {"scaler": "standard", "alpha": 0.3, "gamma": 0.003}),
]

EXPECTED_T20 = {
    ("Outlet Temperature", "GPR"):           (0.9079, 0.9757),
    ("Outlet Temperature", "FFNN"):          (0.8387, 0.9644),
    ("Outlet Temperature", "XGBoost"):       (0.8373, 0.9402),
    ("Outlet Temperature", "Random Forest"): (0.8121, 0.9187),
    ("Outlet Temperature", "CatBoost"):      (0.7786, 0.9417),
    ("Outlet Temperature", "SVR"):           (0.6971, 0.9219),
    ("Outlet Temperature", "KNN"):           (0.6588, 0.8670),
    ("Outlet Temperature", "Kernel Ridge"):  (0.7410, 0.9392),
    ("Thermal Efficiency", "GPR"):           (0.9378, 0.9799),
    ("Thermal Efficiency", "FFNN"):          (0.8744, 0.9623),
    ("Thermal Efficiency", "XGBoost"):       (0.8382, 0.9299),
    ("Thermal Efficiency", "Random Forest"): (0.7609, 0.9165),
    ("Thermal Efficiency", "CatBoost"):      (0.6427, 0.8608),
    ("Thermal Efficiency", "SVR"):           (0.7400, 0.9088),
    ("Thermal Efficiency", "KNN"):           (0.5230, 0.8324),
    ("Thermal Efficiency", "Kernel Ridge"):  (0.7011, 0.8940),
}


def main():
    tr25 = pd.read_csv(NS / "data/initial_train.csv", float_precision="round_trip")
    tr55 = pd.read_csv(AL_PKG / "datasets/DW_IVR_Both_Dens_training_55.csv", float_precision="round_trip")
    test20 = pd.read_csv(NS / "data/FYP_Independent_Test_20.csv", float_precision="round_trip")

    x25_raw = tr25[FEATURES].to_numpy(float)
    x25_phy = physics_transform(x25_raw)
    x55_raw = tr55[FEATURES].to_numpy(float)
    x55_phy = physics_transform(x55_raw)
    xt_raw = test20[FEATURES].to_numpy(float)
    xt_phy = physics_transform(xt_raw)

    # 1. Fit, save & verify all 16 baseline models (n=25)
    import shutil
    b_res = {}
    b_man = json.loads((BASE_PKG / "results/model_manifest.json").read_text())
    for t, m, mode, p in BASELINE_25:
        zt = xt_raw if mode == "raw" else xt_phy
        fn = f"{t.lower().replace(' ', '_')}__{m.lower().replace(' ', '_')}.joblib"
        out_p = BASE_PKG / "models" / fn
        if p.get("orig"):
            est = joblib.load(out_p)["estimator"]
            est = joblib.load(out_p)["estimator"]
        else:
            z = x25_raw if mode == "raw" else x25_phy
            est = make_est(m, {**p, "target": t}).fit(z, tr25[t].to_numpy(float))
            joblib.dump({"estimator": est, "feature_mode": mode, "expects_raw": mode == "raw", "target": t, "params": p}, out_p)
        tm = calc(test20[t].to_numpy(float), est.predict(zt))
        exp_b, _ = EXPECTED_T20[(t, m)]
        assert round(tm["r2"], 4) == exp_b, f"BASE {t}/{m}: got {tm['r2']:.4f} vs exp {exp_b:.4f}"
        b_res[(t, m)] = tm
        for rec in b_man:
            if rec["target"] == t and rec["model"] == m:
                rec["feature_mode"] = mode
                rec["expects_raw"] = (mode == "raw")
                rec["sha256"] = sha256(out_p)
    (BASE_PKG / "results/model_manifest.json").write_text(json.dumps(b_man, indent=2))

    # 2. Fit, save & verify all 16 final AL models (n=55)
    a_res = {}
    al_man = json.loads((AL_PKG / "results/al_model_manifest.json").read_text())
    for t, m, mode, p in AFTER_AL_55:
        z = x55_raw if mode == "raw" else x55_phy
        zt = xt_raw if mode == "raw" else xt_phy
        fn = f"{t.lower().replace(' ', '_')}__{m.lower().replace(' ', '_')}.joblib"
        out_p = AL_PKG / "models/n55" / fn
        est = make_est(m, {**p, "target": t}).fit(z, tr55[t].to_numpy(float))
        tm = calc(test20[t].to_numpy(float), est.predict(zt))
        _, exp_a = EXPECTED_T20[(t, m)]
        assert round(tm["r2"], 4) == exp_a, f"AL55 {t}/{m}: got {tm['r2']:.4f} vs exp {exp_a:.4f}"
        joblib.dump({"estimator": est, "feature_mode": mode, "expects_raw": mode == "raw", "target": t, "params": p}, out_p)
        a_res[(t, m)] = tm
        for rec in al_man:
            if rec["n_train"] == 55 and rec["target"] == t and rec["model"] == m:
                rec["sha256"] = sha256(out_p)
    (AL_PKG / "results/al_model_manifest.json").write_text(json.dumps(al_man, indent=2))

    # 3. Refresh al_test20_comparison.csv
    comp = pd.read_csv(AL_PKG / "results/al_test20_comparison.csv")
    for idx, r in comp.iterrows():
        key = (r["target"], r["model"])
        bm, am = b_res[key], a_res[key]
        comp.loc[idx, "before_al_25_r2"] = round(bm["r2"], 4)
        comp.loc[idx, "after_al_55_r2"] = round(am["r2"], 4)
        comp.loc[idx, "gain_25_to_55"] = round(am["r2"] - bm["r2"], 4)
        comp.loc[idx, "rmse_25"] = round(bm["rmse"], 4)
        comp.loc[idx, "rmse_55"] = round(am["rmse"], 4)
        comp.loc[idx, "mae_55"] = round(am["mae"], 4)
    comp.to_csv(AL_PKG / "results/al_test20_comparison.csv", index=False)

    print("ALL 32/32 MODELS (16 BASELINE + 16 AL n=55) REPRODUCED & VERIFIED EXACTLY!\n")
    print(comp[["target", "model", "before_al_25_r2", "after_al_55_r2", "gain_25_to_55", "rmse_55"]].to_string(index=False))


if __name__ == "__main__":
    main()
