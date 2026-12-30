"""Verify all 16 complete updated baseline models (n=25) on FYP_Independent_Test_20.csv."""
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
    man = json.loads((REPO / "baseline/results/complete_model_manifest.json").read_text())
    ref = pd.read_csv(REPO / "baseline/results/complete_baseline_metrics.csv")
    for rec in man:
        p = REPO / "baseline" / rec["model_file"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == rec["sha256"], f"SHA mismatch: {p}"
        b = joblib.load(p)
        z = xt if b["expects_raw"] else transform(xt, b["feature_mode"])
        got = round(float(r2_score(test20[rec["target"]].to_numpy(float), b["estimator"].predict(z))), 4)
        exp = float(ref[(ref.target == rec["target"]) & (ref.model == rec["model"])].test20_r2.iloc[0])
        assert got == exp, f"R2 mismatch {rec['target']}/{rec['model']}: {got} vs {exp}"
        print(f"PASS | {rec['target']:18s} | {rec['model']:14s} | {rec['status']:8s} | Test20 R2 = {got:.4f}")
    print(f"ALL {len(man)}/{len(man)} BASELINE MODELS VERIFIED.")


if __name__ == "__main__":
    main()
