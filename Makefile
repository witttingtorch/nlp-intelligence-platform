# ============================================================
# Global configuration
# ============================================================

PROJECT_NAME := nlp-intelligence-platform
PYTHON := python3
VENV := .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

ENV_FILE := .env
ENV_EXAMPLE := .env.example

.DEFAULT_GOAL := help


# ============================================================
# Help
# ============================================================

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'


# ============================================================
# Environment Setup
# ============================================================

venv: ## Create virtual environment
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip setuptools wheel

install: venv ## Install project dependencies
	$(PIP) install -r requirements.txt

env: ## Create .env from .env.example (if missing)
	@if [ ! -f $(ENV_FILE) ]; then \
		cp $(ENV_EXAMPLE) $(ENV_FILE); \
		echo "Created $(ENV_FILE)"; \
	else \
		echo "$(ENV_FILE) already exists"; \
	fi


# ============================================================
# Code Quality
# ============================================================

lint: ## Run linters (ruff + mypy)
	$(PIP) install ruff mypy
	$(VENV)/bin/ruff .
	$(VENV)/bin/mypy .

format: ## Auto-format code (ruff + black)
	$(PIP) install ruff black
	$(VENV)/bin/ruff . --fix
	$(VENV)/bin/black .

test: ## Run unit and integration tests
	$(PIP) install pytest pytest-cov
	$(VENV)/bin/pytest tests \
		--cov=. \
		--cov-report=term-missing


# ============================================================
# Training
# ============================================================

train-multitask: ## Train multitask model
	$(PY) training/train_multitask.py

hyperparam-search: ## Run hyperparameter search
	$(PY) training/hyperparam_search.py


# ============================================================
# Inference
# ============================================================

serve: ## Run inference API locally
	$(PIP) install uvicorn fastapi
	$(VENV)/bin/uvicorn inference.app:app \
		--host 0.0.0.0 \
		--port 8000 \
		--reload

batch-infer: ## Run batch inference
	$(PY) inference/batch_inference.py \
		--input data/processed/input.csv \
		--model-name $(ENCODER_MODEL_NAME)


# ============================================================
# Model Optimization
# ============================================================

export-onnx: ## Export model to ONNX
	$(PY) inference/onnx_export.py \
		--model-name $(ENCODER_MODEL_NAME) \
		--model-tag multitask \
		--validate


# ============================================================
# Docker
# ============================================================

docker-build: ## Build Docker image
	docker build -t $(PROJECT_NAME):latest .

docker-run: ## Run Docker container locally
	docker run --env-file $(ENV_FILE) \
		-p 8000:8000 \
		$(PROJECT_NAME):latest


# ============================================================
# Kubernetes
# ============================================================

k8s-deploy: ## Deploy to Kubernetes
	kubectl apply -f deployment/k8s/

k8s-delete: ## Delete Kubernetes resources
	kubectl delete -f deployment/k8s/


# ============================================================
# Cleanup
# ============================================================

clean: ## Remove caches and artifacts
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache
	rm -rf artifacts checkpoints logs

reset: clean ## Full reset (DANGEROUS)
	rm -rf $(VENV)
	rm -f $(ENV_FILE)
