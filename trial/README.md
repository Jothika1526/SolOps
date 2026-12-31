# Exploratory Trials (`trial/`)

This folder archives the **exploratory Active Learning experiments** conducted prior to locking the final pipeline in the repository root (`baseline/` and `active_learning/`). Only lightweight runner scripts, locked selection JSONs, development rankings, and summary comparison CSVs are included here (large raw candidate pool CSVs and duplicate `.joblib` model binaries are excluded).

> All trials below were evaluated on the untouched 20-sample independent holdout set (`data/FYP_Independent_Test_20.csv`), with strategy selection performed on the 15-sample development reserve prior to reading test labels.

---

## Folder Structure

```text
trial/
├── README.md
├── al_strategies_original_baseline/
│   ├── v1_phase4_improved/           # Initial expanded AL benchmark (10k LHS pool, original frozen models)
│   │   ├── run_improved_phase4.py
│   │   ├── make_plots.py
│   │   ├── strategy_ranking_dev_50.csv
│   │   ├── strategy_ranking_dev_55.csv
│   │   ├── final_lock.json
│   │   └── run_summary.json
│   └── v2_phase4_improved_v2/        # Follow-up hybrid/density AL variants + independent Test20 benchmark
│       ├── run_v2.py
│       ├── eval_independent_test20.py
│       ├── independent_test20_r2_wide.csv
│       ├── strategy_ranking_dev_50.csv
│       ├── strategy_ranking_dev_55.csv
│       └── final_lock.json
└── pool_size_comparison/             # LHS pool-size scaling (10k → 20k → 30k → 50k → 100k)
    ├── summary_10k_20k_30k.csv       # Combined summary across 10k, 20k, and 30k pools
    ├── 10k/                          # 14 AL strategies on 10,000-row LHS pool
    │   ├── run_all_al.py
    │   ├── test20_all_methods_wide.csv
    │   ├── dev_ranking_50.csv
    │   ├── dev_ranking_55.csv
    │   └── final_lock.json
    ├── 20k/                          # 14 AL strategies on 20,000-row LHS pool
    │   ├── run_al_20k.py
    │   ├── test20_20k_wide.csv
    │   ├── dev_ranking_50.csv
    │   ├── dev_ranking_55.csv
    │   └── final_lock.json
    ├── 30k/                          # 14 AL strategies on 30,000-row LHS pool (selected pool)
    │   ├── run_al_30k.py
    │   ├── test20_30k_wide.csv
    │   ├── dev_ranking_50.csv
    │   ├── dev_ranking_55.csv
    │   └── final_lock.json
    ├── 50k/                          # Top 3 strategies on 50,000-row LHS pool
    │   ├── run_top3_50k.py
    │   ├── test20_50k_wide.csv
    │   ├── dev_ranking_50.csv
    │   ├── dev_ranking_55.csv
    │   └── final_lock.json
    └── 100k/                         # Top 2 strategies on 100,000-row LHS pool
        ├── run_top2_100k.py
        ├── test20_100k_wide.csv
        ├── dev_ranking_50.csv
        ├── dev_ranking_55.csv
        └── final_lock.json
```

---

## 1. AL Strategies Tested (`n = 25 → 50 / 55`)

### A. Original Frozen Baseline (`al_strategies_original_baseline/`)
Evaluated on the **10,000-row LHS pool** using the original frozen baseline models (`models/` from the initial project snapshot, before the complexity-step baseline update).

- **Phase 4 original reference strategies (`phase4_orig`):** `EI`, `MPV`, `IVR`, `Random`
- **Batch 1 (`v1_phase4_improved/`):** `Adaptive_IVR`, `QBC_KNN`, `DW_IVR_KNN`, `DW_IVR_Both`, `iGS_GPR` (plus `IVR` and `Random` extended to `n = 55`)
- **Batch 2 (`v2_phase4_improved_v2/`):** `DW_IVR_Both_Sqrt`, `DW_IVR_Both_Div`, `DW_IVR_Both_Dens`, `iGS_IVR`

**Key highlights (`independent_test20_r2_wide.csv`):**
- At `n = 50` (+25 samples): `DW_IVR_Both_Sqrt` achieved the highest weak-model average (`0.8940` across KNN & KRR; Temp KNN `0.9210`, Eff KNN `0.8974`).
- At `n = 55` (+30 samples): `DW_IVR_Both_Dens` achieved the highest weak-model average (`0.8982` across KNN & KRR; Eff KNN `0.9431`).

---

### B. Full 14-Strategy & Pool-Size Scaling (`pool_size_comparison/`)
All 5 pool sizes (`10k`, `20k`, `30k`, `50k`, `100k`) used the **same earlier updated last-4 baseline** (`CatBoost`, `SVR`, `KNN`, `Kernel Ridge` with 10 physics features) paired with the frozen `GPR` teacher, the same `2,048`-point IVR reference grid, and the exact FDM solver.

**The 14 acquisition strategies benchmarked on `10k`, `20k`, and `30k`:**

| Group | Strategy | Acquisition Idea |
|---|---|---|
| Standard / GPR-only | `IVR` | Integrated Variance Reduction over the 2,048-point reference set |
| Standard / GPR-only | `MPV` | Maximum Predictive Variance of `GPR` |
| Standard / GPR-only | `EI` | Expected Improvement (maximization) |
| Standard / GPR-only | `EIGF` | Expected Improvement for Global Fit (local response shift + variance) |
| Standard / GPR-only | `GSy` | Greedy Sampling in `GPR`-predicted output space |
| Standard / GPR-only | `iGS_GPR` | Improved Greedy Sampling (`input distance × predicted output gap`) |
| Disagreement / Hybrid | `QBC_KNN` | Pure disagreement `|μ_GPR − ŷ_KNN|` |
| Disagreement / Hybrid | `DW_IVR_KNN` | `IVR × |μ_GPR − ŷ_KNN|` |
| Disagreement / Hybrid | `DW_IVR_Both` | `IVR × avg(|μ_GPR − ŷ_KNN|, |μ_GPR − ŷ_KRR|)` |
| Disagreement / Hybrid | `DW_IVR_Both_Sqrt` | `IVR × √disagreement` |
| Disagreement / Hybrid | `DW_IVR_Both_Dens` | `IVR × disagreement × density(k=20)` |
| Disagreement / Hybrid | `DW_IVR_Both_Div` | `IVR × disagreement × min_distance_to_train` |
| Disagreement / Hybrid | `iGS_IVR` | `IVR × min_distance_to_train × min_output_gap` |
| Baseline | `Random` | Uniform random selection from the pool (fixed seed) |

*(Due to compute cost, `50k` ran the top 3 strategies: `DW_IVR_Both_Dens`, `DW_IVR_Both_Sqrt`, `DW_IVR_KNN`; `100k` ran the top 2 strategies: `DW_IVR_Both_Dens`, `DW_IVR_KNN`.)*

---

## 2. Pool-Size Scaling Summary (`n = 55`, `FYP_Independent_Test_20.csv` R²)

| LHS Pool Size | Strategies Run | Best `avg_knn_krr` Strategy (R²) | Best `avg_last4` Strategy (R²) | Source CSV |
|---|---:|---|---|---|
| **10,000** | 14 | `iGS_IVR` (`0.8981`) | `DW_IVR_Both` (`0.9110`) | `pool_size_comparison/10k/test20_all_methods_wide.csv` |
| **20,000** | 14 | `DW_IVR_Both_Sqrt` (`0.9050`) | `DW_IVR_Both_Sqrt` (`0.9124`) | `pool_size_comparison/20k/test20_20k_wide.csv` |
| **30,000** *(selected)* | 14 | `DW_IVR_KNN` (`0.9088`) | `DW_IVR_Both_Dens` (`0.9189`) | `pool_size_comparison/30k/test20_30k_wide.csv` |
| **50,000** | Top 3 | `DW_IVR_Both_Dens` (`0.9004`) | `DW_IVR_Both_Dens` (`0.9124`) | `pool_size_comparison/50k/test20_50k_wide.csv` |
| **100,000** | Top 2 | `DW_IVR_KNN` (`0.8981`) | `DW_IVR_KNN` (`0.9123`) | `pool_size_comparison/100k/test20_100k_wide.csv` |

### Why `30,000` Pool + `DW_IVR_Both_Dens` Were Selected
1. **Pool size saturates at `30,000`:** Performance improved steadily from `10k → 20k → 30k` (`avg_last4`: `0.9110 → 0.9124 → 0.9189`), then slightly plateaued/dropped at `50k` (`0.9124`) and `100k` (`0.9123`) while scoring cost increased significantly.
2. **`DW_IVR_Both_Dens` balances global coverage, error focus, and outlier rejection:** On the selected `30k` pool, it ranked **#1 on the development reserve** at both `n = 50` and `n = 55` and achieved the highest `avg_last4` (`0.9189`) on `FYP_Independent_Test_20.csv`.

---

## Notes on Re-Running Trial Scripts
These scripts are archived from the original multi-folder experiment workspace (`phase4_improved/`, `phase4_improved_v2/`, `phase4_updated_last4/`, `phase4_20k/`, `phase4_30k/`, `phase4_50k/`, `phase4_100k/`) for transparency and methodology traceability. To reproduce the **final submitted pipeline**, use the root-level scripts documented in the main [README.md](../README.md).
