FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY retailiq ./retailiq
RUN pip install --no-cache-dir '.[dashboard,advanced]'
COPY dashboard.py ./
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser
RUN python -m retailiq.v1 --days 280 --stores 2 --skus 4
EXPOSE 8501
CMD ["streamlit","run","dashboard.py","--server.address=0.0.0.0","--server.headless=true"]
