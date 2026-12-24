# Lightweight tools live outside the model/Jupyter environment.
DEV := .venv-dev/bin
CODE := src research/scripts apps/tracking tests
export PYTHONPATH := $(CURDIR)/src
export RUN CACHE STUDY CONTROLS
PYTHON ?= python3.12
JOURNAL = $(PYTHON) -m sae_steering.tracking.cli

.PHONY: cp3-cache cp3-study cp3-controls cp3-report test-tracking sae-caa prompt-caa mlflow mlflow-sync help dev hooks check lint test doctor status smoke smoke-gemma baseline-caa steer-caa normalized-caa runs show export backup
help:
	@echo 'make cp3-cache | cp3-study CACHE=<id> | cp3-controls STUDY=<id> | cp3-report STUDY=<id> CONTROLS=<id>'
	@echo 'make dev | hooks | check | check-web | lint | test | test-tracking | doctor | status | smoke | smoke-gemma | baseline-caa | steer-caa | normalized-caa | prompt-caa | sae-caa'
	@echo 'make mlflow | mlflow-sync | runs | backup | show RUN=<id> | export RUN=<id>'

dev:
	UV_PROJECT_ENVIRONMENT=.venv-dev uv sync --locked --only-group dev

hooks: dev
	$(DEV)/pre-commit install

.PHONY: check-api
check-api:
	cd apps/api && uv sync --locked && uv run --locked ruff check . && uv run --locked ruff format --check .
	cd apps/api && uv run --locked mypy app migrations tests && uv run --locked pytest -q

.PHONY: check-web
ifneq ($(wildcard .local/node-env/bin/npm),)
check-web: export PATH := $(CURDIR)/.local/node-env/bin:$(PATH)
endif
check-web:
	@command -v npm >/dev/null || { echo 'Install Node.js 24 with npm for check-web'; exit 1; }
	cd apps/web && npm ci --no-audit --no-fund && npm test && npm run build

check: lint test check-api check-web
	git diff --check
	git diff --cached --check

lint: dev
	$(DEV)/ruff check $(CODE)
	$(DEV)/ruff format --check $(CODE)
	$(DEV)/mypy $(CODE)

test: dev
	$(DEV)/python -m pytest -q

test-tracking:
	uv run --project apps/tracking --locked --with pytest python -m pytest -q tests/tracking

doctor:
	@git status --short --branch
	@$(PYTHON) --version
	@uv --version
	@uv lock --check --offline
	@uv lock --project apps/tracking --check --offline
	@command -v gh >/dev/null && gh --version | head -1 || echo 'gh unavailable'
	@command -v docker >/dev/null && docker compose version || echo 'Docker Compose unavailable'
	@command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv || echo 'NVIDIA GPU unavailable'

status: doctor
	@git log -3 --oneline
	@sed -n '/^## Состояние проекта$$/,$$p' AGENTS.md
	@$(JOURNAL) list

smoke:
	$(PYTHON) research/scripts/check_eda.py

smoke-gemma:
	uv run --locked python -u research/scripts/check_gemma.py

baseline-caa:
	uv run --locked python -u research/scripts/baseline_caa.py

steer-caa:
	uv run --locked python -u research/scripts/steer_caa.py

normalized-caa:
	uv run --locked python -u research/scripts/normalized_caa.py

runs:
	@$(JOURNAL) list

show export:
	@$(JOURNAL) $@ "$$RUN"

backup:
	@$(JOURNAL) backup

mlflow mlflow-sync:
	uv sync --project apps/tracking --locked
	apps/tracking/.venv/bin/python apps/tracking/server.py $(if $(filter mlflow-sync,$@),--sync)

prompt-caa:
	uv run --locked python -u research/scripts/prompt_caa.py

sae-caa:
	uv run --locked python -u research/scripts/sae_caa.py

cp3-cache:
	uv run --locked python -u research/scripts/cp3_cache.py

cp3-study:
	uv run --locked python -u research/scripts/cp3_study.py "$$CACHE"

cp3-controls:
	uv run --locked python -u research/scripts/cp3_controls.py "$$STUDY"

cp3-report:
	$(PYTHON) research/scripts/cp3_report.py "$$STUDY" "$$CONTROLS"

.PHONY: inference
inference:
	install -d -m 700 apps/api/.inference
	UV_PROJECT_ENVIRONMENT=.local/forward-env flock -n apps/api/.inference/worker.lock uv run --locked --no-default-groups \
		--with fastapi==0.168.4 --with uvicorn==0.58.0 \
		uvicorn app.worker:create_worker --factory --app-dir apps/api \
		--uds apps/api/.inference/gemma.sock --no-access-log
