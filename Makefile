.PHONY: install test demo dashboard
install:
	python -m pip install -e '.[dev,dashboard]'
test:
	python -m pytest -q
demo:
	python -m retailiq.cli
dashboard:
	python -m streamlit run dashboard.py
