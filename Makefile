# Lightweight tools live outside the model/Jupyter environment.
DEV := .venv-dev/bin
export PYTHONPATH := $(CURDIR)/src
export RUN
PYTHON ?= python3.12
JOURNAL = $(PYTHON) -m sae_steering.journal

.PHONY: sae-caa prompt-caa dashboard mlflow-sync help dev hooks check lint test doctor status smoke smoke-gemma baseline-caa steer-caa normalized-caa runs show export backup
help:
	@echo 'make dev | hooks | check | lint | test | doctor | status | smoke | smoke-gemma | baseline-caa | steer-caa | normalized-caa | prompt-caa | sae-caa'
	@echo 'make dashboard | mlflow-sync | runs | backup | show RUN=<id> | export RUN=<id>'

dev:
	UV_PROJECT_ENVIRONMENT=.venv-dev uv sync --locked --only-group dev

hooks: dev
	$(DEV)/pre-commit install

check: lint test
	git diff --check
	git diff --cached --check

lint: dev
	$(DEV)/ruff check src scripts tests
	$(DEV)/ruff format --check src scripts tests
	$(DEV)/mypy src scripts tests

test: dev
	$(DEV)/python -m pytest -q

doctor:
	@git status --short --branch
	@$(PYTHON) --version
	@uv --version
	@uv lock --check --offline
	@command -v gh >/dev/null && gh --version | head -1 || echo 'gh unavailable'
	@command -v docker >/dev/null && docker compose version || echo 'Docker Compose unavailable'
	@command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv || echo 'NVIDIA GPU unavailable'

status: doctor
	@git log -3 --oneline
	@sed -n '/^## Состояние проекта$$/,$$p' AGENTS.md
	@$(JOURNAL) list

smoke:
	$(PYTHON) scripts/check_eda.py

smoke-gemma:
	uv run --locked python -u scripts/check_gemma.py

baseline-caa:
	uv run --locked python -u scripts/baseline_caa.py

steer-caa:
	uv run --locked python -u scripts/steer_caa.py

normalized-caa:
	uv run --locked python -u scripts/normalized_caa.py

runs:
	@$(JOURNAL) list

show export:
	@$(JOURNAL) $@ "$$RUN"

backup:
	@$(JOURNAL) backup

dashboard mlflow-sync:
	uv sync --project dashboard --locked
	dashboard/.venv/bin/python scripts/dashboard.py $(if $(filter mlflow-sync,$@),--sync)

prompt-caa:
	uv run --locked python -u scripts/prompt_caa.py

sae-caa:
	uv run --locked python -u scripts/sae_caa.py
