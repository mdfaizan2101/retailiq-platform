# Evaluation record — 2026-12-15

Executed `python -m retailiq.cli` using synthetic seed 42 and `python -m pytest -q` in Python 3.13.5, pandas 2.2.3, scikit-learn 1.8.0. Data hash: `4ec3a0ac04dd856c09d167d4efc40180a0cd3593c5f62092024df3677bf5a7ef`.

Historical range 2024-01-01 to 2025-02-23. Holdout origin 2025-01-26. Ridge validation MAE 5.118465; boosting 5.947124; seasonal naive 5.958829. Ridge holdout WAPE 0.215748 vs baseline 0.267638; boosting 0.196231. The selected model is Ridge, not the best holdout model. Coverage of nominal 80% residual interval: 0.748512, suggesting recalibration is needed.

Inventory comparison, same initial stock (seven days of pre-holdout mean), lead time 3, review interval 7, safety days 2, holding cost $0.05/unit/day, lost sale cost $3/unit, order cost $5:

| Policy forecast | Demand | Sold | Lost | Fill rate | Cost |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | 15577 | 15572 | 5 | 99.968% | $5453.05 |
| Ridge | 15577 | 15492 | 85 | 99.454% | $5322.95 |

Lower simulated costs (2.39%) accompany reduced service. This is not an actual retailer saving. Choose policy using business service targets and validation, not the test results. Synthetic data do not establish real-world model effectiveness.

Validation evidence: 14 tests passed (13 core and one end-to-end pipeline test); Python compile check succeeded. M5 adapter fixture passed. Streamlit UI, Docker, remote CI and full M5 run not verified in this environment.
