# RetailIQ — Retail demand & inventory intelligence

**v1.0.0 | Portfolio reference implementation, not a production inventory system.**

A reproducible batch analytics platform: daily sales validation, temporal forecasting, uncertainty evaluation, service-constrained inventory policy search, SHAP, SQL and interactive reporting.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e '.[advanced,dashboard,dev,tracking,notebooks]'
python -m pytest -q
python -m retailiq.v1 --output artifacts
python -m streamlit run dashboard.py
```

Open http://localhost:8501. Default data is deterministic synthetic sales. Python 3.11 matches CI. The legacy baseline command remains available as python -m retailiq.cli.

## Architecture

```mermaid
flowchart TD
 A[Synthetic or M5 sales] --> B[Validation and origin-safe features]
 B --> C[Six forecasting candidates]
 C --> D[Three validation folds]
 D --> E[Separate calibration and holdout]
 D --> F[Service-constrained policy search]
 F --> E
 E --> G[SHAP and evaluation artifacts]
 B --> H[EDA, statistics, segmentation]
 G --> I[SQLite and CSV]
 H --> I
 I --> J[Streamlit dashboard]
 G --> K[Optional MLflow run and model artifact]
```

## Real-world data

Download the [official M5 files](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) under applicable terms into data/m5: sales_train_evaluation.csv (or validation CSV), calendar.csv, sell_prices.csv. Do not commit raw competition files without permission.

```bash
python -m retailiq.v1 --m5-dir data/m5 --max-series 48 --days 540 --output artifacts
```

The importer takes the first N series and latest N days. It is a bounded sample, not a representative or full-scale M5 benchmark. Importer fixture tested; original dataset training not executed. Unknown prices use zero sentinel; known-price revenue excludes them. Sales may be censored by stockouts.

## Measured synthetic benchmark

| Model | Validation MAE | Holdout WAPE |
|---|---:|---:|
| Seasonal naive | 5.785 | 26.76% |
| Croston-SBA | 5.405 | 22.91% |
| Ridge (selected) | 5.127 | 21.57% |
| Histogram gradient boosting | 5.910 | 19.62% |
| LightGBM | 5.727 | 19.94% |
| XGBoost | 5.804 | 19.41% |

10,080 records, 24 series, seed 42. Three chronological validation folds select minimum mean MAE; fourth calibrates residual bands; fifth is independent test. Nominal 80% intervals achieved only 44.35% holdout coverage: **undercalibrated, not a guarantee**.

Inventory policy minimizes simulated validation cost over 21 review/safety combinations subject to fill-rate target. Holdout optimized cost $4,809.30 and 100% fill vs baseline $5,453.05 and 99.97% fill. These are simulated, not real retailer savings. See [results](docs/v1/results.md).

## Experiments and deployment

```bash
python -m retailiq.v1 --tracking-uri sqlite:///mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db
jupyter notebook notebooks
docker build -t retailiq .
docker run --rm -p 127.0.0.1:8501:8501 retailiq
```

MLflow logs parameters, metrics, run ID and model bundle; central model registry is not configured. Only load trusted joblib artifacts. The dashboard is unauthenticated: use synthetic/public data only. For Streamlit Community Cloud, select streamlit_app.py; it generates a small seeded demo on startup. Hosting not provisioned.

## Repository map

- retailiq/data.py, forecast.py, inventory.py: reusable core.
- retailiq/advanced.py, v1.py: advanced models, statistics, optimization, tracking and orchestration.
- dashboard.py, streamlit_app.py: presentation and demo entrypoint.
- notebooks/: reproducible EDA and evaluation.
- sql/analytics.sql: SQLite analytics.
- tests/: unit, pipeline and integration tests.
- docs/v1/: design and results; older docs retain v0.1 evidence.

Local tests: 19 passed, 2 skipped (MLflow and Streamlit not installed). CI is configured to test those integrations and Docker health; see actual workflow status. Remaining boundaries include full M5 benchmarking, improved uncertainty calibration, real inventory data, private access control, centralized registry, production monitoring and external hosting.
