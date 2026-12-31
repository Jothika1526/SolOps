# SolOps

**MLOps-enabled AI surrogate framework with Active Learning for performance prediction of an aluminium–water nanofluid direct absorption solar collector.**

This repository contains the complete final baseline pipeline (8 models × 2 targets = 16 models), the Active Learning strategy (`DW_IVR_Both_Dens`, `n = 25 → 50 → 55` on a 30,000-row Latin Hypercube candidate pool), and the final reproducible script.

- **Inputs (7):** `VolumeFraction`, `HeatFlux`, `Height`, `Time`, `InletTemperature`, `AmbientTemperature`, `ConvectionCoefficient`
- **Outputs (2):** `Outlet Temperature` (°C), `Thermal Efficiency` (%)
- **Ground-truth simulator:** 1-D transient implicit FDM solver (`fdm/FDM_Aluminium_X_Y_With_Runtime(1).py`)
- **Models (8):** `GPR`, `FFNN`, `XGBoost`, `Random Forest`, `CatBoost`, `SVR`, `KNN`, `Kernel Ridge`

---

## Active Learning Strategy: `DW_IVR_Both_Dens`

At each iteration (`n = 25 → 55`, 30 sequential FDM calls), remaining candidates in the 30,000-row LHS pool are scored by:

$$\text{score}(x) = \text{IVR}_{\text{GPR}}(x) \times \frac{|\mu_{\text{GPR}}(x) - \hat{y}_{\text{KNN}}(x)| + |\mu_{\text{GPR}}(x) - \hat{y}_{\text{KRR}}(x)|}{2} \times \text{density}_{k=20}(x)$$

averaged equally across both targets (each factor scaled to `[0, 1]`):

1. **IVR (Integrated Variance Reduction):** Estimates how much adding candidate `x` reduces GPR predictive variance across a fixed 2,048-point reference set (`data/ivr_reference.csv`).
2. **Disagreement (DW):** Prioritizes regions where the student models (`KNN`, `Kernel Ridge`) disagree most with the teacher (`GPR`).
3. **Density (`k=20`):** Favors representative regions of the candidate pool over isolated outliers.

All recorded metrics and manifests are stored directly under `baseline/results/` and `active_learning/results/`.

---

## Repository Structure

```text
SolOps/
├── reproduce_final.py                         # Rebuilds & verifies all 32 final models (16 baseline + 16 AL n=55)
├── fdm/
│   └── FDM_Aluminium_X_Y_With_Runtime(1).py   # Ground-truth FDM solver
├── data/
│   ├── initial_train.csv                      # 25 initial FDM samples
│   ├── candidate_pool.csv                     # 15 development reserve rows
│   ├── fixed_test.csv                         # Historical 10-row fixed test split
│   ├── FDM_X_Y_Results(2).xlsx                # Original 50-sample FDM workbook
│   ├── maximin_order.csv                      # Split ordering
│   ├── split_manifest.csv                     # Split manifest
│   ├── FYP_Independent_Test_20.csv            # 20-sample independent test set
│   ├── FYP_LHS_Candidate_30000.csv            # 30,000-row LHS candidate pool
│   └── ivr_reference.csv                      # 2,048-point IVR reference set
├── baseline/
│   ├── baseline_models.py                     # Feature transforms (raw, physics)
│   ├── knn_capacity.py                        # CapacityKNN helper
│   ├── model_wrappers.py                      # ScaledEstimator wrapper (sklearn 1.8 / CatBoost)
│   ├── reproduce_final_baseline.py            # Original model builders
│   ├── original_run_baseline.py               # Original baseline runner
│   ├── run_complexity_step.py                 # Train+dev complexity sweep (last 4 models)
│   ├── run_gpr_ffnn_complexity.py             # Train+dev complexity sweep (GPR & FFNN)
│   ├── verify_baseline.py                     # Verifies all 16 baseline models
│   ├── models/                                # 16 saved baseline models (8 × 2 targets)
│   └── results/                               # Metrics, locked selections, manifest
├── active_learning/
│   ├── acquisition.py                         # Acquisition helpers
│   ├── candidate_generation.py                # Input domain bounds
│   ├── original_lhs_reference.m               # Bounds source reference
│   ├── scoring.py                             # IVR computation
│   ├── run_al_dw_ivr_both_dens.py             # DW_IVR_Both_Dens runner (25→50→55)
│   ├── verify_al.py                           # Verifies all 32 AL models (n=50 & n=55)
│   ├── datasets/
│   │   ├── DW_IVR_Both_Dens_training_50.csv   # 25 initial + 25 AL FDM samples
│   │   └── DW_IVR_Both_Dens_training_55.csv   # 25 initial + 30 AL FDM samples
│   ├── models/
│   │   ├── n50/                               # 16 saved models at n=50 (8 × 2 targets)
│   │   └── n55/                               # 16 saved final models at n=55 (8 × 2 targets)
│   └── results/                               # Comparison CSV, ledger, dev metrics, manifest
├── requirements.txt
└── README.md
```

---

## Quick Start & Verification

```bash
pip install -r requirements.txt

# Verify all 16 baseline models (n=25)
python baseline/verify_baseline.py

# Verify all 32 Active Learning models (n=50 and n=55)
python active_learning/verify_al.py

# Rebuild and verify all 32 final models (16 baseline + 16 AL n=55)
python reproduce_final.py

# (Optional) Re-run DW_IVR_Both_Dens from scratch using the FDM solver
python active_learning/run_al_dw_ivr_both_dens.py
```
