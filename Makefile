.PHONY: help setup check lint format test serve bench data report env-report smoke clean

# Cross-platform venv isolation: if Windows created .venv/Scripts, use .venv-linux under Linux/WSL
ifeq ($(OS),Windows_NT)
  VENV_DIR ?= .venv
else
  ifneq ($(wildcard .venv/Scripts),)
    VENV_DIR ?= .venv-linux
  else
    VENV_DIR ?= .venv
  endif
endif
export UV_PROJECT_ENVIRONMENT ?= $(VENV_DIR)

# Default target
.DEFAULT_GOAL := help

help:
	@echo "TurboServe-8G Development Makefile"
	@echo "=================================="
	@echo "Targets:"
	@echo "  make setup       Install project and dependencies via uv"
	@echo "  make check       Run lint and test checks (CPU only)"
	@echo "  make lint        Run ruff linter and format check"
	@echo "  make format      Auto-format code with ruff"
	@echo "  make test        Run test suite with pytest"
	@echo "  make env-report  Probe hardware/stack and refresh docs/environment.md"
	@echo "  make serve       Start vLLM serving engine (requires CONFIG=<path>)"
	@echo "  make smoke       Run smoke test client against running vLLM server"
	@echo "  make bench       Run benchmark harness (requires EXP=<id>)"
	@echo "  make data        Generate synthetic travel documents"
	@echo "  make report      Generate analysis charts and summary report"
	@echo "  make clean       Remove temporary caches and build artifacts"

setup:
	uv sync --all-groups

check: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest tests/ -v

env-report:
	uv run python -m scripts.env_report --out docs/environment.md

serve:
ifndef CONFIG
	$(error CONFIG is required. Usage: make serve CONFIG=configs/serve/b2.yaml)
endif
	uv run python -m app.serve --config $(CONFIG)

SMOKE_MODEL ?= Qwen/Qwen3-1.7B
SMOKE_REQUESTS ?= 100
smoke:
	uv run python -m scripts.smoke_test --url http://localhost:8000 --model $(SMOKE_MODEL) --num-requests $(SMOKE_REQUESTS)

bench:
ifndef EXP
	$(error EXP is required. Usage: make bench EXP=B2)
endif
	uv run python -m bench.run --exp $(EXP)

SEED ?= 42
data:
	uv run python -m data.generator --seed $(SEED) --out data/generated/ --num-calibration 256 --num-dev 50 --num-test 150

report:
	uv run python -m analysis.generate_report

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
