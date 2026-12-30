"""Verify all 32 Active Learning models (DW_IVR_Both_Dens, n=50 & n=55) on FYP_Independent_Test_20.csv."""
from pathlib import Path
import sys
import json
import hashlib
import joblib
import pandas as pd
from sklearn.metrics import r2_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "baseline"))
import model_wrappers  # noqa: F401
from baseline_models import transform

FEATURES = [
    "VolumeFraction", "HeatFlux", "Height", "Time",
    "InletTemperature", "AmbientTemperature", "ConvectionCoefficient",
]


def main():
    test20 = pd.read_csv(REPO / "data/FYP_Independent_Test_20.csv", float_precision="round_trip")
    xt = test20[FEATURES].to_numpy(float)
    xp = transform(xt, "physics")
    man = json.loads((REPO / "active_learning/results/al_model_manifest.json").read_text())
    ref = pd.read_csv(REPO / "active_learning/results/al_test20_comparison.csv")
    for rec in man:
        p = REPO / rec["model_file"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == rec["sha256"], f"SHA mismatch: {p}"
        b = joblib.load(p)
        z = xt if b["expects_raw"] else (xp if b["feature_mode"] == "physics" else transform(xt, b["feature_mode"]))
        got = round(float(r2_score(test20[rec["target"]].to_numpy(float), b["estimator"].predict(z))), 4)
        col = f"al_{rec['n_train']}_r2"
        exp = float(ref[(ref.target == rec["target"]) & (ref.model == rec["model"])][col].iloc[0])
        assert got == exp, f"R2 mismatch n={rec['n_train']} {rec['target']}/{rec['model']}: {got} vs {exp}"
        print(f"PASS | n={rec['n_train']} | {rec['target']:18s} | {rec['model']:14s} | Test20 R2 = {got:.4f}")
    print(f"ALL {len(man)}/{len(man)} ACTIVE LEARNING MODELS VERIFIED.")


if __name__ == "__main__":
    main()
