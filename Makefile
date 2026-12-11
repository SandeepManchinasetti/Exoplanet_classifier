PYTHON ?= $(shell command -v python3.11 2>/dev/null || ls -1 ~/.pyenv/versions/3.11.*/bin/python3.11 2>/dev/null | head -n 1)
COMPOSE ?= docker compose
VENV := .venv
VENV_PY := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip
API_IMAGE := exoplanet-classifier-api
WEB_IMAGE := exoplanet-classifier-web

.DEFAULT_GOAL := help

.PHONY: help setup data eda train evaluate api web docker docker-web compose-up compose-down test lint clean

help:
	@echo "exoplanet-classifier"
	@echo ""
	@echo "  make setup        Create the virtualenv, install Python + web dependencies"
	@echo "  make data         Download KOIs, fetch Kepler light curves, build .npy views"
	@echo "  make eda          Execute notebooks/01_eda.ipynb in place"
	@echo "  make train        Train XGBoost then the dual-branch 1D CNN"
	@echo "  make evaluate     Test metrics, PR curves, confusion matrices, SHAP plots"
	@echo "  make api          Run FastAPI on http://localhost:8000"
	@echo "  make web          Run Next.js on http://localhost:3000"
	@echo "  make docker       Build the API image"
	@echo "  make docker-web   Build the web image"
	@echo "  make compose-up   docker compose up for API + web"
	@echo "  make test         Run the pytest suite"
	@echo "  make clean        Remove caches and build artefacts"

setup:
	@command -v $(PYTHON) >/dev/null 2>&1 || (echo "Python 3.11 not found; install it first." && exit 1)
	$(PYTHON) -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r requirements.txt
	cd web && npm install

data:
	$(VENV_PY) -m src.download_koi
	$(VENV_PY) -m src.download_lightcurves
	$(VENV_PY) -m src.preprocess

eda:
	$(VENV_PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

train:
	$(VENV_PY) -m src.train_xgb
	$(VENV_PY) -m src.train_cnn

evaluate:
	$(VENV_PY) -m src.evaluate

api:
	$(VENV_PY) -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

web:
	cd web && npm run dev

docker:
	docker build -f api/Dockerfile -t $(API_IMAGE) .

docker-web:
	docker build -t $(WEB_IMAGE) ./web

compose-up:
	$(COMPOSE) up --build

compose-down:
	$(COMPOSE) down

test:
	$(VENV_PY) -m pytest -q

lint:
	$(VENV_PY) -m ruff check src api tests || true
	cd web && npm run lint

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache web/.next web/.npm-cache
