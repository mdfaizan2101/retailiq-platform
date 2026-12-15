# RetailIQ | Retail demand & inventory intelligence

A reproducible, industry-oriented data science reference project for retail planners. It converts daily product/store sales into 28-day forecasts, model comparisons, ABC–XYZ segmentation and inventory policy simulations. This is a portfolio release, not a production inventory system.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev,dashboard]'
python -m pytest -q
python -m retailiq.cli
python -m streamlit run dashboard.py
```

On Linux/macOS, activate with `source .venv/bin/activate`. Open the local URL Streamlit prints (normally http://localhost:8501). No API key or login is needed. The synthetic default is seeded; artifacts are generated locally and ignored by Git. Do not expose this unauthenticated dashboard with confidential data.

## Business workflow

```mermaid
flowchart TD
    A[Synthetic sales or official M5 CSVs] --> B[Validation and normalization]
    B --> C[Origin-safe lag features]
    C --> D[Chronological model selection and holdout]
    D --> E[Refit and forecast next 28 days]
    D --> F[Inventory policy backtest]
    B --> G[Sales analytics and ABC XYZ]
    E --> H[CSV and SQLite artifacts]
    F --> H
    G --> H
    H --> I[Streamlit dashboard]
```

## Data sources

Default: 420 days, 3 synthetic stores, 8 products, seed 42; units are Poisson draws from a known seasonal/trending process. All costs and inventory parameters are simulated. Real sales: obtain the official [M5 Accuracy data](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) under its applicable terms. Place `sales_train_evaluation.csv` (or `sales_train_validation.csv`), `calendar.csv`, and `sell_prices.csv` in a local directory. Do not upload raw competition data to GitHub without checking redistribution terms.

```bash
python -m retailiq.cli --m5-dir data/m5 --max-series 48 --days 540
```

The adapter takes the first N series and last N historical days; it is not a representative sample or full competition submission. Sales and calendar/price joins are supported. Missing prices use a zero sentinel and are excluded from known-price revenue. No future prices are used in the forecast. M5 ingestion was tested on a fixture, not on the full original data. Reference: [M5 accuracy competition paper](https://doi.org/10.1016/j.ijforecast.2021.11.013).

## Forecasting methodology

A pooled direct multi-horizon model uses the last 28 observed daily sales at each origin and deterministic target-date calendar features. A weekly seasonal naive baseline is compared with standardized Ridge and histogram gradient boosting. Three chronological, non-overlapping 28-day validation windows select the lowest mean MAE; a fourth 28-day window is held out. Models are refitted on all historical data only after evaluation. Empirical 10th/90th residual quantiles per horizon from validation yield approximate 80% intervals; they are not guaranteed coverage or aggregate intervals. [Scikit-learn lagged feature example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).

### Measured synthetic benchmark (2026-12-15)

| Model | Validation MAE | Holdout MAE | Holdout RMSE | Holdout WAPE |
|---|---:|---:|---:|---:|
| Seasonal naive | 5.959 | 6.204 | 7.933 | 26.76% |
| Ridge (selected) | 5.118 | 5.001 | 6.385 | 21.57% |
| Histogram gradient boosting | 5.947 | 4.549 | 5.999 | 19.62% |

10,080 daily observations, 24 series. Empirical interval coverage: 74.85% (below 80% nominal). Do not switch model after seeing holdout performance. See `docs/results.md` for provenance and inventory tradeoffs.

## Inventory decision engine

Periodic review order-up-to policy: every R days, order the positive difference between forecast demand over lead time + review interval + safety days and current inventory position. Receive orders after a deterministic lead time. Unmet demand is lost (not backordered). Holding, lost-sale and order costs are explicit. The dashboard provides a what-if lab with adjustable parameters. This is policy simulation, not global optimization or an ERP integration.

## Project map

| File | Role |
|---|---|
| `retailiq/data.py` | Generator, schema checks and M5 adapter |
| `retailiq/forecast.py` | Features, models, metrics and prediction |
| `retailiq/inventory.py` | Policy simulation and segmentation |
| `retailiq/cli.py` | Reproducible pipeline and artifacts |
| `dashboard.py` | Interactive filters, visualizations, downloads and inventory lab |
| `sql/analytics.sql` | SQL groupings, window functions and inventory KPIs |
| `tests/` | Automated tests |
| `docs/` | Architecture, decisions, results and interview notes |
| `.github/workflows/ci.yml` | Automated test and pipeline smoke workflow |

## Docker

```bash
docker build -t retailiq .
docker run --rm -p 127.0.0.1:8501:8501 retailiq
```

The image generates a smaller synthetic demo at build time and runs as a non-root user. Docker and Streamlit runtime were not available in the build environment; these paths are configured but not runtime-verified here. GitHub Actions is configured, not yet executed remotely.

## Scope and limitations

SQLite is deliberately used instead of PostgreSQL for a zero-service local release. No cloud deployment, authentication, experiment server, full M5 benchmark, SHAP, causal inference, deep learning or constrained mathematical optimization is claimed. Daily sales are a proxy for demand and may be censored by stockouts. The source code can be extended with those capabilities when they add measurable value. Do not load untrusted joblib artifacts.
