# Architecture and engineering decisions

## Requirements and boundaries

Retail planners need store/product sales visibility, 28-day forecasts, uncertainty estimates, replenishment scenarios and comparative evaluation. The release is batch-oriented, read-only at the UI layer and reproducible on a laptop. Forecasting and simulation are independent modules so future API/MLOps projects can reuse them. A single local process writes artifacts; concurrent writers and private multi-tenant deployments are unsupported.

## Data contract

Daily rows: `date` (calendar day), `store`, `sku`, `category`, `units` (nonnegative integer), `price` (nonnegative; zero means missing in M5). Unique key: `(store, sku, date)`. Series must be daily, share date bounds and have stable category. No implicit missing-day imputation. M5 identifiers are preserved; the adapter uses a bounded sample to manage memory. Historical revenue equals units times known price, not profit.

## Temporal design

For origin t and horizon h=1..28, use observations <=t, including y_t, y_(t-1), y_(t-6), y_(t-13), y_(t-27), mean and standard deviation. Calendar features refer to t+h and are deterministically known. Training examples must have their entire target window <= cutoff; stride four reduces redundant training rows. Baseline repeats the latest seven observations. Validation windows start 112,84,56 days before final data date; test starts 28 days before final date. Each fold refits from history available then. Ridge standardizes features; gradient boosting disables random internal early stopping. Model selection uses validation MAE. Test is only a report; then a final model is fitted using all available dates for the next 28 days.

## Metrics and inventory

MAE = mean absolute error; RMSE emphasizes large misses; WAPE = sum absolute error / sum absolute actual (undefined for zero total). Bias is mean forecast minus actual. Residual intervals are empirically pooled across series per horizon; validation is reused for selection and calibration, so nominal coverage is not a guarantee. No aggregate interval claims. Inventory position = on-hand + outstanding orders. Review order = ceil(max(0, forecast sum across protection period minus inventory position)). Beyond the forecast horizon the last forecast is carried forward. Daily sequence: receive, order if review day, fulfill demand, record holding/lost/order costs. Terminal outstanding purchase cost is not priced; compare scenarios under identical assumptions. No supplier constraints or procurement optimization. ABC uses cumulative known-price revenue shares (80/95%); XYZ uses demand CV thresholds 0.5/1.0. These thresholds are configurable in code, not universal standards.

## Storage

The CLI writes CSV tables and equivalent SQLite tables: sales, scores, test_forecast, future_forecast, inventory, inventory_trace, segments. Manifest records source, dates, data SHA256, software versions, selection, coverage, assumptions and descriptive within-series price association. The joblib artifact is local and trusted-only. Dashboard reads artifacts rather than training during page interaction. The pipeline overwrites artifacts; use distinct output paths for separate experiments. No secrets are required.

## Next production hardening steps

Validate original M5 at scale; include known promotions/calendar events and intermittent demand models; use independent calibration and multiple holdouts; compare service-level constrained policies; introduce transaction-backed storage, access controls, audit logging, observability, scheduled training and deployment. Test dashboard accessibility, load, container and CI on target infrastructure.
