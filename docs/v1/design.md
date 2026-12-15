# v1 design

Six candidates per fold, predictions keyed by model and fold. Selection uses validation only. Separate calibration computes horizon residual quantiles; not guaranteed conformal intervals. Final fit on all available history follows evaluation. Croston uses latest 28 observations; tree hyperparameters fixed and not claimed optimized.

Policy search evaluates equal opening inventory across three validation folds, weighted aggregate fill, and total simulated cost. If none feasible, highest fill and lowest cost wins with explicit infeasible flag. Holdout choice frozen. No global or supplier-constrained optimization.

SHAP linear explainer on standardized Ridge features, tree explainer otherwise, checked against raw predictions. If selected model is a baseline, explain LightGBM explicitly instead. Exploratory paired statistics and bootstrap are not causal.

CSV and SQLite artifacts, manifest, SHAP, grid and joblib bundle. MLflow run ID versions the artifact; no promotion registry. No authentication, private storage or live hosting configured. Full M5 requires chunked/vectorized features and scale profiling.
