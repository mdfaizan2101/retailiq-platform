FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY retailiq ./retailiq
RUN pip install --no-cache-dir '.[dashboard]'
COPY dashboard.py ./
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser
RUN python -m retailiq.cli --days 280 --stores 2 --skus 4
EXPOSE 8501
CMD ["streamlit","run","dashboard.py","--server.address=0.0.0.0","--server.headless=true"]
