# v1.0.0 evaluation

Run: python -m retailiq.v1 --output artifacts-v1 (seed 42, 420 days, 3 stores, 8 products). Data SHA256 4ec3a0ac04dd856c09d167d4efc40180a0cd3593c5f62092024df3677bf5a7ef. Python 3.13.5, pandas 2.2.3, sklearn 1.8.0, LightGBM 4.6.0, XGBoost 3.1.3, SHAP 0.50.0.

Ridge selected on 3 chronological validation folds (MAE 5.126555). Test MAE: seasonal naive 6.203869, Croston 5.309553, Ridge 5.001057, histogram boosting 4.548650, LightGBM 4.621074, XGBoost 4.500101. Do not select XGBoost on holdout. Nominal 80% interval coverage 44.3452% — inadequate; independent calibration did not transfer to holdout.

Validation policy search: 21 combinations, target 99%, selected review 3 days and safety 3 days, validation fill 99.6594%, cost $12,122.90 across 3 folds.

| Policy | Demand | Lost units | Cost | Fill |
|---|---:|---:|---:|---:|
| Seasonal baseline | 15577 | 5 | 5453.05 | 99.97% |
| Selected fixed | 15577 | 85 | 5322.95 | 99.45% |
| Selected optimized | 15577 | 0 | 4809.30 | 100% |

11.81% simulated cost reduction vs baseline. Lead time 3 days, holding $0.05/unit/day, lost $3/unit, order $5. Opening stock seven days of prior mean. Grid search optimal only within candidate set. No actual retailer cost data.

SHAP top features: mean7, dow_sin, mean28. Raw outputs, not causal effects. Weekend-weekday paired difference -5.086 units; bootstrap interval [-5.929,-4.272], Wilcoxon p=1.192e-7. Shared store/product effects limit inference.

19 tests passed, 2 skipped locally (MLflow and Streamlit unavailable). XGBoost emitted an interpreter-shutdown destructor warning after successful tests. No real M5 or hosting verified. CI configured to install optional dependencies and check Docker health.
