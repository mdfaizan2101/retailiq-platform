# Interview preparation

**Why time-series splits?** Random rows can expose future observations to training. Cutoff-based folds reproduce deployment conditions.

**Why direct multi-horizon models?** Forecast every future day using only origin-known information, avoiding recursive error propagation. A pooled model shares learning between horizons and series but can miss SKU-specific behavior.

**Why not choose gradient boosting?** It won the final holdout, but model selection was already made on validation. Changing based on the holdout would invalidate that independent evaluation.

**Why WAPE?** It scales absolute aggregate errors by actual units and handles individual zeros; an all-zero denominator is undefined. Compare MAE and bias too.

**How do you handle stockouts?** This release treats sales as demand, a known limitation. Real inventory data would identify censored observations and allow latent-demand estimation.

**How is the inventory policy evaluated?** Fixed forecast and initial inventory, simulated orders/receipts/sales each day. Compare costs and fill rates under equal assumptions. The simulator is not a global optimizer.

**Why SQLite?** Local repeatability and no infrastructure overhead. PostgreSQL is appropriate when multi-user concurrency, access control and managed durability are needed.

**What would you productionize next?** Full real-data backtesting, feature/forecast monitoring, service-level policy selection, versioned data and model artifacts, secure serving and CI/CD.
