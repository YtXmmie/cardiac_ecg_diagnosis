# Model Comparison Report

## Test Set Performance

| Model | Macro AUROC | Macro AUPRC | Macro F1 | Cardiomegaly | Effusion | Edema | Atelectasis | Consolidation | AUROC≥0.70? | F1≥0.30? |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.6369 | 0.1421 | 0.1532 | 0.725/0.224 | 0.735/0.214 | 0.505/0.000 | 0.676/0.220 | 0.544/0.108 | ❌ | ❌ |
| best_auroc | 0.6443 | 0.1409 | 0.1505 | 0.719/0.220 | 0.732/0.213 | 0.561/0.000 | 0.675/0.215 | 0.535/0.104 | ❌ | ❌ |
| best_f1 | 0.6474 | 0.1458 | 0.1487 | 0.729/0.223 | 0.735/0.204 | 0.550/0.000 | 0.673/0.211 | 0.550/0.105 | ❌ | ❌ |
| best_loss | 0.5688 | 0.0990 | 0.1491 | 0.589/0.207 | 0.638/0.208 | 0.517/0.013 | 0.597/0.217 | 0.503/0.101 | ❌ | ❌ |
| threshold_opt | 0.6846 | 0.1506 | 0.2084 | 0.747/0.314 | 0.788/0.321 | 0.550/0.000 | 0.748/0.304 | 0.589/0.102 | ❌ | ❌ |
| focal_loss | 0.6874 | 0.0000 | 0.1461 | 0.749/0.210 | 0.790/0.210 | 0.555/0.000 | 0.752/0.219 | 0.591/0.092 | ❌ | ❌ |


## Legend

- Format: AUROC/F1 for per-class columns
- ✅ = meets criteria (AUROC ≥ 0.70 or F1 ≥ 0.30)
- ❌ = does not meet criteria

## Decision Summary

- **Best model:** `best_f1` (`checkpoints/best_f1_contrastive.pt`)
  - Macro AUROC: 0.6474
  - Macro AUPRC: 0.1458
  - Macro F1: 0.1487
  - Overall: **FAIL** — does not meet any of the criteria.

- **Pass criteria check:**
  - Macro AUROC ≥ 0.70: **FAIL** (best = 0.6474, gap = 0.0526)
  - Macro AUPRC ≥ 0.35: **FAIL** (best = 0.1458, gap = 0.2042)
  - Macro F1 ≥ 0.30: **FAIL** (best = 0.1532 from `baseline`, gap = 0.1468)

- **Weakest classes:**
  - **Edema** consistently has the lowest AUROC (~0.50–0.56) and F1 = 0.000 on most models.
  - **Consolidation** also performs poorly, with AUROC around 0.50–0.59 and F1 around 0.10.

- **Stage B checkpoints:** `best_auroc`, `best_f1`, and `best_loss` do not outperform the final baseline by a meaningful margin on macro AUROC/F1; all remain well below the required thresholds.

## Checklist

- [x] All checkpoints evaluated
- [x] Comparison table generated
- [x] Training curves plotted (`outputs/training_curves_comparison.png`)
- [x] Best model identified: `best_f1`
- [x] Criteria check: **Not met** — best AUROC 0.6474, best F1 0.1532
