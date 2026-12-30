# SolOps

**MLOps-enabled AI surrogate framework with Active Learning for performance prediction of an aluminium–water nanofluid direct absorption solar collector.**

This repository contains the **complete baseline pipeline** (all 8 models × 2 targets = 16 models) and the **best Active Learning strategy (`DW_IVR_Both_Dens`)** from `n = 25 → 50 → 55` exact FDM samples on the `30,000`-row Latin Hypercube candidate pool.

- **Inputs (7):** `VolumeFraction`, `HeatFlux`, `Height`, `Time`, `InletTemperature`, `AmbientTemperature`, `ConvectionCoefficient`
- **Outputs (2):** `Outlet Temperature` (°C), `Thermal Efficiency` (%)
- **Ground-truth simulator:** 1-D transient implicit FDM solver (`fdm/FDM_Aluminium_X_Y_With_Runtime(1).py`)
- **Primary evaluation set:** Untouched 20-sample independent test set (`data/FYP_Independent_Test_20.csv`)

---

## Key Method: `DW_IVR_Both_Dens` (Best Locked AL Strategy)

At each iteration (30 sequential rounds, `n = 25 → 55`), every remaining candidate in the 30,000-row LHS pool is scored using:

$$\text{score}(x) = \text{IVR}_{\text{GPR}}(x) \times \frac{|\mu_{\text{GPR}}(x) - \hat{y}_{\text{KNN}}(x)| + |\mu_{\text{GPR}}(x) - \hat{y}_{\text{KRR}}(x)|}{2} \times \text{density}_{k=20}(x)$$

averaged equally across both targets (each factor normalized to `[0, 1]`):

1. **IVR (Integrated Variance Reduction):** Picks points that reduce GPR predictive variance across a fixed 2,048-point reference set (`data/ivr_reference.csv`).
2. **Disagreement (DW):** Focuses budget where the weaker student models (`KNN`, `Kernel Ridge`) disagree most with the strong teacher (`GPR`).
3. **Density (`k=20`):** Favors representative regions of the LHS pool to avoid wasting expensive FDM simulations on isolated outliers.

`DW_IVR_Both_Dens` ranked **#1 on the development reserve** (before loading test labels) and achieved the **highest Last-4 model average (`0.9189`)** on `FYP_Independent_Test_20.csv`. *(For reference, `DW_IVR_KNN` scored slightly higher on KNN alone: `0.9187` Temp / `0.8794` Eff; full 14-strategy table in `active_learning/results/al_30k_strategy_comparison_test20.csv`.)*

---

## Results (`FYP_Independent_Test_20.csv` — Test R²)

### Outlet Temperature

| Model | Baseline (`n=25`) | AL (`n=50`, +25) | AL (`n=55`, +30) | Gain (`25 → 55`) |
|---|---:|---:|---:|---:|
| **GPR** *(Teacher)* | 0.9912 | 0.9972 | **0.9977** | +0.0065 |
| **FFNN**\* | 0.9857 | 0.9932 | 0.9893 | +0.0036 |
| **SVR** | 0.6971 | 0.9665 | **0.9811** | +0.2840 |
| **XGBoost**\* | 0.9188 | 0.9698 | **0.9718** | +0.0530 |
| **Kernel Ridge** | 0.7410 | 0.9281 | **0.9448** | +0.2038 |
| **CatBoost** | 0.7786 | 0.9400 | **0.9407** | +0.1621 |
| **KNN** | 0.6588 | 0.8972 | **0.9175** | +0.2587 |
| **Random Forest**\* | 0.8121 | 0.7432 | 0.7370 | −0.0751 |

### Thermal Efficiency

| Model | Baseline (`n=25`) | AL (`n=50`, +25) | AL (`n=55`, +30) | Gain (`25 → 55`) |
|---|---:|---:|---:|---:|
| **GPR** *(Teacher)* | 0.9887 | 0.9947 | **0.9953** | +0.0066 |
| **FFNN**\* | 0.9792 | **0.9834** | 0.9620 | −0.0172 |
| **XGBoost**\* | 0.8382 | 0.9471 | **0.9486** | +0.1104 |
| **SVR** | 0.7400 | 0.9194 | **0.9237** | +0.1837 |
| **Kernel Ridge** | 0.7011 | 0.8958 | **0.9082** | +0.2071 |
| **CatBoost** | 0.6427 | **0.8860** | 0.8718 | +0.2291 |
| **KNN** | 0.4794 | **0.8669** | 0.8631 | +0.3837 |
| **Random Forest**\* | 0.7609 | 0.7228 | 0.7689 | +0.0080 |

*\* `FFNN`, `XGBoost`, and `Random Forest` were refitted cleanly on the frozen `DW_IVR_Both_Dens` `n=50`/`n=55` training sets using their exact original baseline specifications (`baseline/reproduce_final_baseline.py`). Note that Random Forest uses a locked `max_depth=1` stump, which limits capacity as the training domain widens.*

---

## Repository Structure

```text
SolOps/
├── fdm/
│   └── FDM_Aluminium_X_Y_With_Runtime(1).py   # Ground-truth FDM solver
├── data/
│   ├── initial_train.csv                      # 25 initial FDM samples
│   ├── candidate_pool.csv                     # 15 development reserve rows
│   ├── fixed_test.csv                         # Historical 10-row fixed test split
│   ├── FDM_X_Y_Results(2).xlsx                # Original 50-sample FDM workbook
│   ├── maximin_order.csv                      # Split ordering
│   ├── split_manifest.csv                     # Split manifest
│   ├── FYP_Independent_Test_20.csv            # Untouched 20-sample independent test set
│   ├── FYP_LHS_Candidate_30000.csv            # 30,000-row LHS candidate pool
│   └── ivr_reference.csv                      # 2,048-point IVR reference set
├── baseline/
│   ├── baseline_models.py                     # Feature transforms (raw, physics, etc.)
│   ├── knn_capacity.py                        # Original CapacityKNN helper
│   ├── model_wrappers.py                      # ScaledEstimator wrapper (sklearn 1.8 / CatBoost)
│   ├── reproduce_final_baseline.py            # Original top-4 model builders
│   ├── original_run_baseline.py               # Original baseline runner
│   ├── run_complexity_step.py                 # Train+dev locked update for last 4 models
│   ├── verify_baseline.py                     # Verifies all 16 baseline models (SHA + Test20 R²)
│   ├── models/                                # 16 saved baseline models (8 × 2 targets)
│   └── results/                               # Metrics, locked selections, manifests
├── active_learning/
│   ├── acquisition.py                         # EI / variance helpers
│   ├── candidate_generation.py                # Input domain bounds
│   ├── original_lhs_reference.m               # Bounds source reference
│   ├── scoring.py                             # IVR computation
│   ├── run_al_dw_ivr_both_dens.py             # Standalone DW_IVR_Both_Dens runner (25→50→55)
│   ├── verify_al.py                           # Verifies all 32 AL models (SHA + Test20 R²)
│   ├── datasets/
│   │   ├── DW_IVR_Both_Dens_training_50.csv   # 25 initial + 25 AL FDM samples
│   │   └── DW_IVR_Both_Dens_training_55.csv   # 25 initial + 30 AL FDM samples
│   ├── models/
│   │   ├── n50/                               # 16 saved models at n=50 (8 × 2 targets)
│   │   └── n55/                               # 16 saved models at n=55 (8 × 2 targets)
│   └── results/
│       ├── al_test20_comparison.csv           # Baseline (25) vs AL (50 & 55) on Test20
│       ├── al_30k_strategy_comparison_test20.csv  # All 14 strategies benchmark (30k pool)
│       ├── dw_ivr_both_dens_acquisition_ledger.csv # 30 selected points + FDM outputs
│       ├── dw_ivr_both_dens_dev_learning.csv  # Iteration-by-iteration dev progress
│       ├── dev_ranking_50.csv                 # Locked dev ranking (n=50)
│       ├── dev_ranking_55.csv                 # Locked dev ranking (n=55)
│       ├── final_lock.json                    # Lock record (no test labels used)
│       └── al_model_manifest.json             # SHA-256 manifest for all 32 AL models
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

# (Optional) Re-run DW_IVR_Both_Dens from scratch using the real FDM solver
python active_learning/run_al_dw_ivr_both_dens.py
```
